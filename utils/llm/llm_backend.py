"""
LLM inference backends — local (vLLM, HuggingFace ``transformers.pipeline``) and
remote OpenAI-compatible HTTP API (``api``) — plus model-agnostic generation helpers.

Keeps model loading, API transport, KV-cache sizing, chat-template capability
detection, sampling RNG isolation, and token counting separate from ``LLMOracle``'s
ontology-querying logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager, nullcontext
import inspect
import json
import logging
import os
import random

logger = logging.getLogger(__name__)

# Inference backends:
# - local: "vllm" (default: PagedAttention + prefix caching on GPU),
#          "hf" (HuggingFace transformers.pipeline; works on CPU/MPS and matches pre-vLLM runs).
# - remote: "api" (OpenAI-compatible HTTP API, defaulting to https://gpt.uio.no/api/v1).
LOCAL_BACKENDS = ("vllm", "hf")
API_BACKENDS = ("api",)
BACKENDS = LOCAL_BACKENDS + API_BACKENDS

# Seed offset isolating fresh repair sampling streams from the main sampling stream.
_REPAIR_SEED_OFFSET = 1_000_003

# Supported reasoning-effort levels in ascending order.
REASONING_EFFORTS = ("low", "medium", "high")


def lower_reasoning_effort(current: str | None) -> str | None:
    """Return the next lower reasoning effort after a truncated response, or ``None``
    if already at ``"low"``.  An unset effort (``None``, typically a model's ``"medium"``
    default) steps down to ``"low"``."""
    if current == "high":
        return "medium"
    if current in ("medium", None):
        return "low"
    return None

# Ollama's sampling defaults, which upstream's requests (options: num_predict only)
# ran under; the temperature is set per oracle.  Its repeat_last_n (64) window has
# no vLLM/transformers counterpart: the penalty here covers the whole prompt.
OLLAMA_SAMPLING = {"top_k": 40, "top_p": 0.9, "repetition_penalty": 1.1}


# ---------------------------------------------------------------------------
# Standalone inference & template helpers
# ---------------------------------------------------------------------------

def _config_max_len(cfg: dict) -> int | None:
    """A model config's max context length (also under a multimodal ``text_config``)."""
    text_cfg = cfg.get("text_config")
    for container in (cfg, text_cfg if isinstance(text_cfg, dict) else {}):
        for key in ("max_position_embeddings", "n_positions", "seq_length"):
            val = container.get(key)
            if isinstance(val, int) and val > 0:
                return val
    return None


def _model_native_max_len(model_name_or_path: str) -> int | None:
    """A model's max context length: from ``config.json`` in a local model folder, else
    through ``transformers.AutoConfig`` (a hub id, read from the HF cache or the hub, as
    vLLM itself does); None if neither can read it."""
    cfg_path = os.path.join(model_name_or_path, "config.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, encoding="utf-8") as f:
                return _config_max_len(json.load(f))
        except (OSError, json.JSONDecodeError):
            return None
    try:
        from transformers import AutoConfig
        return _config_max_len(AutoConfig.from_pretrained(model_name_or_path).to_dict())
    except Exception:
        return None


def _vllm_max_model_len(
    model_name_or_path: str,
    max_new_tokens: int,
    eq_max_new_tokens: int | None = None,
) -> int | None:
    """Compute a safe ``max_model_len`` cap for vLLM so 64k-128k models do not OOM
    pre-allocating KV cache on a single GPU, while never exceeding a smaller model's
    native context length (e.g. 4k/8k).  When the native length cannot be read, the
    default cap is applied anyway: for a model shorter
    than that, vLLM stops at once with a clear max_model_len error, which
    VLLM_MAX_MODEL_LEN fixes, instead of running out of memory."""
    native_max = _model_native_max_len(model_name_or_path)
    default_cap = max(16384, max(max_new_tokens, eq_max_new_tokens or 0) + 4096)
    env_val = os.getenv("VLLM_MAX_MODEL_LEN", "").strip()
    if env_val:
        cap = int(env_val)
        return min(cap, native_max) if native_max is not None else cap
    if native_max is None or native_max > default_cap:
        return default_cap
    return None


def after_think(text: str) -> str:
    """The text after the last ``</think>`` (all of *text* without one): the answer of a
    model that reasons first, whether its chat template opens ``<think>`` (``thinks``) or
    it writes ``<think>…</think>`` itself."""
    return text.rsplit("</think>", 1)[-1]


# OpenAI's harmony format (gpt-oss): the reply is a sequence of messages
# "<|channel|>NAME<|message|>BODY<|end|><|start|>assistant<|channel|>…", reasoning in
# the analysis (or commentary) channel, the answer in the final one.
_HARMONY_CHANNEL = "<|channel|>"
_HARMONY_ENDS = ("<|end|>", "<|return|>", "<|call|>", "<|start|>")


def uses_harmony(tokenizer) -> bool:
    """Whether *tokenizer* is a harmony model's (it has a ``<|channel|>`` token)."""
    try:
        return _HARMONY_CHANNEL in tokenizer.get_vocab()
    except Exception:
        return False


def harmony_to_think(text: str) -> str:
    """Rewrite a harmony reply, decoded with its special tokens, in the ``<think>`` shape
    every reader of an answer expects: ``<think>REASONING</think>`` and the final channel's
    text.  A reply cut off before the final channel keeps ``<think>`` open, which reads as
    truncated.  Text without channels is returned unchanged."""
    if _HARMONY_CHANNEL not in text:
        return text
    reasoning, final = [], []
    for segment in text.split(_HARMONY_CHANNEL)[1:]:
        header, sep, body = segment.partition("<|message|>")
        if not sep:
            continue                    # cut off inside a header
        for end in _HARMONY_ENDS:
            body = body.split(end, 1)[0]
        channel = header.strip().split()[0] if header.strip() else ""
        (final if channel == "final" else reasoning).append(body.strip())
    think = "<think>\n" + "\n\n".join(reasoning)
    if not final:
        return think
    return think + "\n</think>\n\n" + "\n\n".join(final)


def template_keeps_system(tokenizer, template_kwargs: dict | None = None) -> bool:
    """Whether *tokenizer*'s chat template puts a system message into the prompt.
    Some do not: Phi-4-reasoning's hard-codes its own system prompt and renders only
    user and assistant turns, and some (Gemma 2) raise on the system role."""
    marker = "SYSTEM-MARKER-7f3a"
    try:
        rendered = tokenizer.apply_chat_template(
            [{"role": "system", "content": marker}, {"role": "user", "content": "x"}],
            tokenize=False, add_generation_prompt=True, **(template_kwargs or {}),
        )
    except Exception:
        return False
    return marker in rendered


def model_defaults_off(model) -> dict:
    """Keyword arguments for generate() that keep the model's own generation defaults
    out of every query.  transformers 4.50-4.57 replace each setting a GenerationConfig
    leaves at the library default with the model's default (``use_model_defaults=None``):
    Olmo-3.1-32B-Think's do_sample=True and temperature 0.6 turned greedy queries into
    sampled ones, and a counterexample temperature of 1.0 into 0.6.  With
    ``use_model_defaults=False`` only the special tokens (eos, bos, pad) come from the
    model.  Versions whose generate() has no such parameter get nothing."""
    try:
        params = inspect.signature(model.generate).parameters
    except (TypeError, ValueError, AttributeError):
        return {}
    return {"use_model_defaults": False} if "use_model_defaults" in params else {}


def sampling_params(temperature: float, seed: int) -> dict | None:
    """Generation settings for sampling at *temperature* with Ollama's other
    defaults, or None (greedy) at 0.  The seed only keys the cache."""
    if temperature <= 0:
        return None
    return {"do_sample": True, "temperature": temperature, **OLLAMA_SAMPLING, "seed": seed}


# ---------------------------------------------------------------------------
# LLMBackend ABC & concrete backends
# ---------------------------------------------------------------------------

class LLMBackend(ABC):
    """Abstract interface for local LLM inference engines."""

    name: str
    tokenizer = None
    thinks: bool = False
    harmony: bool = False
    system_dropped: bool = False
    template_kwargs: dict
    _seed: int = 0

    def __init__(self, *, seed: int = 0, template_kwargs: dict | None = None) -> None:
        self._seed = seed
        self.template_kwargs = dict(template_kwargs or {})

    def _probe_template(self, tokenizer, template_kwargs: dict, model_name: str) -> None:
        # With thinking off, a hybrid's template ends with an empty <think></think>.
        self.thinks = tokenizer.apply_chat_template(
            [{"role": "user", "content": "x"}],
            tokenize=False,
            add_generation_prompt=True,
            **template_kwargs,
        ).rstrip().endswith("<think>")
        # A harmony reply is decoded with its special tokens and rewritten by harmony_to_think.
        self.harmony = uses_harmony(tokenizer)
        self.system_dropped = not template_keeps_system(tokenizer, template_kwargs)
        if self.system_dropped:
            logger.warning(
                "The chat template of %s drops or rejects system messages; "
                "system prompts are put at the top of the user message.",
                model_name,
            )

    @property
    def supports_reasoning_effort(self) -> bool:
        """Whether passing a ``reasoning_effort`` override affects generation (Harmony
        chat templates like gpt-oss, remote APIs, or backends explicitly configured with one)."""
        return self.harmony or "reasoning_effort" in self.template_kwargs

    def _effective_template_kwargs(self, reasoning_effort: str | None = None) -> dict:
        if reasoning_effort is None:
            return self.template_kwargs
        return {**self.template_kwargs, "reasoning_effort": reasoning_effort}

    @abstractmethod
    def generate(
        self,
        messages: list[dict],
        config: dict,
        *,
        fresh: bool = False,
        reasoning_effort: str | None = None,
    ) -> str:
        """Generate a response for *messages* under *config* (``max_new_tokens``,
        ``do_sample``, optional ``temperature``/``top_k``/``top_p``/``repetition_penalty``).
        ``fresh=True`` draws from an isolated sampling RNG stream (for repair questions).
        Optional ``reasoning_effort`` overrides the backend's default for this call."""

    def build_messages(self, system: str, prompt: str) -> list[dict]:
        """Format *system* and *prompt* as chat messages, folding *system* into the
        user turn when the chat template drops or rejects the system role."""
        if self.system_dropped and system:
            return [{"role": "user", "content": f"{system}\n\n{prompt}"}]
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]

    def cache_params(
        self,
        max_new_tokens: int,
        sampling: dict | None,
        *,
        reasoning_effort: str | None = None,
    ) -> dict:
        """Cache-key parameters for a generation request."""
        params = {
            "max_new_tokens": max_new_tokens,
            **(sampling or {"do_sample": False}),
            **self._effective_template_kwargs(reasoning_effort),
        }
        # Omit "backend" for "hf" to preserve cache-key compatibility with pre-vLLM caches.
        if self.name != "hf":
            params["backend"] = self.name
        return params

    def generation_config(self, params: dict) -> dict:
        """Strip cache-only keys from *params* before passing to :meth:`generate`."""
        return {
            k: v for k, v in params.items()
            if k not in ("seed", "backend", "reasoning_effort") and k not in self.template_kwargs
        }

    def is_reasoning(self, response: str) -> bool:
        """Whether *response* contains a ``<think>`` reasoning trace."""
        return self.thinks or response.lstrip().startswith("<think>")

    def is_truncated(self, response: str) -> bool:
        """Whether a reasoning response ran out of tokens before ``</think>``."""
        return self.is_reasoning(response) and "</think>" not in response

    def extract_answer(self, response: str) -> tuple[str, bool]:
        """Return ``(answer_text, truncated)``, stripping any ``<think>...</think>`` trace."""
        if not self.is_reasoning(response):
            return response, False
        if self.is_truncated(response):
            return "", True
        return after_think(response).strip(), False

    def count_tokens(self, messages: list[dict], response: str) -> dict:
        """The prompt's and the response's length in tokens; {} without a tokenizer."""
        tokenizer = self.tokenizer
        if tokenizer is None:
            return {}
        try:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, **self.template_kwargs,
            )
            # transformers 5 returns a BatchEncoding (input_ids, attention_mask), 4.x the ids;
            # len() of the mapping counted its keys: prompt_tokens was 2 for every call.
            if hasattr(prompt, "keys"):
                prompt = prompt["input_ids"]
                if prompt and isinstance(prompt[0], list):    # a batch of one
                    prompt = prompt[0]
            return {
                "prompt_tokens": len(prompt),
                "new_tokens": len(tokenizer(response, add_special_tokens=False)["input_ids"]),
            }
        except Exception:   # a count is not worth a failed run
            logger.debug("Could not count tokens", exc_info=True)
            return {}

    def close(self) -> None:
        """Release any engine resources."""


class VLLMBackend(LLMBackend):
    """Offline vLLM engine with automatic prefix caching and KV-cache context capping."""

    name = "vllm"

    def __init__(
        self,
        model_name_or_path: str,
        *,
        max_new_tokens: int,
        eq_max_new_tokens: int | None = None,
        seed: int = 0,
        template_kwargs: dict | None = None,
    ):
        try:
            from vllm import LLM
        except ImportError as exc:
            raise RuntimeError(
                "vLLM is not installed; install vllm or pass --backend hf"
            ) from exc

        super().__init__(seed=seed, template_kwargs=template_kwargs)
        gpu_util = float(os.getenv("VLLM_GPU_MEM", "0.85"))
        vllm_kwargs = {
            "model": model_name_or_path,
            "enable_prefix_caching": True,
            "gpu_memory_utilization": gpu_util,
        }
        max_model_len = _vllm_max_model_len(
            model_name_or_path, max_new_tokens, eq_max_new_tokens,
        )
        if max_model_len is not None:
            vllm_kwargs["max_model_len"] = max_model_len

        self.llm = LLM(**vllm_kwargs)
        self.tokenizer = self.llm.get_tokenizer()
        self._main_rng = random.Random(seed)
        self._repair_rng = random.Random(seed + _REPAIR_SEED_OFFSET)
        self._probe_template(self.tokenizer, self.template_kwargs, model_name_or_path)

    def generate(
        self,
        messages: list[dict],
        config: dict,
        *,
        fresh: bool = False,
        reasoning_effort: str | None = None,
    ) -> str:
        from vllm import SamplingParams

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            **self._effective_template_kwargs(reasoning_effort),
        )
        max_tokens = config["max_new_tokens"]
        # Only a harmony model's text needs its special tokens (the channel markers).
        decoding = (
            {"skip_special_tokens": False, "spaces_between_special_tokens": False}
            if self.harmony else {}
        )
        if config.get("do_sample"):
            rng = self._repair_rng if fresh else self._main_rng
            call_seed = rng.randrange(0, 2**31 - 1)
            sp = SamplingParams(
                temperature=config["temperature"],
                top_k=config.get("top_k", -1),
                top_p=config.get("top_p", 1.0),
                repetition_penalty=config.get("repetition_penalty", 1.0),
                max_tokens=max_tokens,
                seed=call_seed,
                **decoding,
            )
        else:
            sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, **decoding)
        outputs = self.llm.generate([prompt], sp, use_tqdm=False)
        text = outputs[0].outputs[0].text
        return (harmony_to_think(text) if self.harmony else text).strip()

    def close(self) -> None:
        self.llm = None


class HFBackend(LLMBackend):
    """HuggingFace ``transformers.pipeline`` backend (CPU / MPS / CUDA compatible)."""

    name = "hf"

    def __init__(
        self,
        model_name_or_path: str,
        *,
        device: str | int = "cpu",
        seed: int = 0,
        seeded: bool = False,
        template_kwargs: dict | None = None,
    ):
        from transformers import pipeline, set_seed

        super().__init__(seed=seed, template_kwargs=template_kwargs)
        self._repair_rng = None
        if seeded:
            set_seed(seed)
        self.pipe = pipeline(
            "text-generation",
            model=model_name_or_path,
            device=device,
        )
        # Models without a pad token (Mistral, Llama, …) pad with EOS anyway; passing
        # it explicitly stops generate() warning about it on every query.
        self.tokenizer = self.pipe.tokenizer
        self.pad_token_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )
        self.generate_kwargs = model_defaults_off(self.pipe.model)
        self._probe_template(self.tokenizer, self.template_kwargs, model_name_or_path)

    @classmethod
    def from_pipeline(
        cls,
        pipe,
        *,
        pad_token_id: int = 0,
        generate_kwargs: dict | None = None,
        template_kwargs: dict | None = None,
        seed: int = 0,
        thinks: bool = False,
        harmony: bool = False,
        system_dropped: bool = False,
    ) -> "HFBackend":
        """Wrap an existing pipeline or test stub without loading a model."""
        obj = cls.__new__(cls)
        obj.pipe = pipe
        obj.tokenizer = getattr(pipe, "tokenizer", None)
        obj.pad_token_id = pad_token_id
        obj.generate_kwargs = dict(generate_kwargs or {})
        obj.template_kwargs = dict(template_kwargs or {})
        obj._seed = seed
        obj._repair_rng = None
        obj.thinks = thinks
        obj.harmony = harmony
        obj.system_dropped = system_dropped
        return obj

    @contextmanager
    def _repair_stream(self):
        """With fresh repair sampling: draw from an isolated torch RNG stream (seeded
        from the backend's seed) and restore the global stream afterwards so later
        counterexample samples are unaffected."""
        import torch

        cuda = torch.cuda.is_available()
        saved = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if cuda else None)
        if self._repair_rng is None:
            torch.manual_seed(self._seed + _REPAIR_SEED_OFFSET)   # also seeds every CUDA device
        else:
            torch.set_rng_state(self._repair_rng[0])
            if cuda and self._repair_rng[1] is not None:
                torch.cuda.set_rng_state_all(self._repair_rng[1])
        try:
            yield
        finally:
            self._repair_rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if cuda else None)
            torch.set_rng_state(saved[0])
            if cuda and saved[1] is not None:
                torch.cuda.set_rng_state_all(saved[1])

    def generate(
        self,
        messages: list[dict],
        config: dict,
        *,
        fresh: bool = False,
        reasoning_effort: str | None = None,
    ) -> str:
        from transformers import GenerationConfig

        generation_config = GenerationConfig(**config, pad_token_id=self.pad_token_id)
        tk = self._effective_template_kwargs(reasoning_effort)
        template = {"tokenizer_encode_kwargs": tk} if tk else {}
        rng_ctx = self._repair_stream() if (fresh and config.get("do_sample")) else nullcontext()
        decoding = {"skip_special_tokens": False} if self.harmony else {}
        with rng_ctx:
            outputs = self.pipe(
                messages, generation_config=generation_config, **self.generate_kwargs, **template,
                **decoding,
            )
        text = outputs[0]["generated_text"][-1]["content"]
        return (harmony_to_think(text) if self.harmony else text).strip()

    def count_tokens(self, messages: list[dict], response: str) -> dict:
        if self.tokenizer is None and self.pipe is not None:
            self.tokenizer = getattr(self.pipe, "tokenizer", None)
        return super().count_tokens(messages, response)


def create_backend(
    backend: str,
    model_name_or_path: str,
    *,
    max_new_tokens: int,
    eq_max_new_tokens: int | None = None,
    device: str | int = "cpu",
    seed: int = 0,
    thinking: bool = True,
    reasoning_effort: str | None = None,
    seeded: bool = False,
    api_base: str | None = None,
    api_key: str | None = None,
    api_key_env: str | None = None,
) -> LLMBackend:
    """Create a local (``"vllm"``, ``"hf"``) or remote API (``"api"``) LLM inference backend.
    *reasoning_effort* goes to the chat template on local models (gpt-oss reads it; other
    templates ignore it) or the request payload on the API backend."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}")
    template_kwargs = {} if thinking else {"enable_thinking": False}
    if reasoning_effort is not None:
        template_kwargs["reasoning_effort"] = reasoning_effort
    if backend in API_BACKENDS:
        from utils.llm.api_backend import APIBackend

        return APIBackend(
            model_name_or_path,
            seed=seed,
            template_kwargs=template_kwargs,
            api_base=api_base,
            api_key=api_key,
            api_key_env=api_key_env,
        )
    if backend == "vllm":
        return VLLMBackend(
            model_name_or_path,
            max_new_tokens=max_new_tokens,
            eq_max_new_tokens=eq_max_new_tokens,
            seed=seed,
            template_kwargs=template_kwargs,
        )
    return HFBackend(
        model_name_or_path,
        device=device,
        seed=seed,
        seeded=seeded,
        template_kwargs=template_kwargs,
    )
