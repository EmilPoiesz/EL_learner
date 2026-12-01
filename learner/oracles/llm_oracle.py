"""
LLMOracle: an Oracle whose MQs and EQs a local language model answers.

The text it sends and reads comes from utils/el_syntax.py (EL as text),
learner/oracles/llm_prompts.py (this project's prompts) and learner/oracles/upstream.py (the
original ExactLearner-LLM's).
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Callable, Optional, TypeVar

from transformers import pipeline, GenerationConfig, set_seed

from utils.cache.cache import LLMCache
from learner.el_algorithm import (Oracle, OracleError, HRepaired, ELConcept, GCI, current_step, gci_implies,
                                  subsumed_without_axioms)
from utils.el_syntax import (IS_A_PATTERN, NAME_PATTERN, gci_names, gci_to_manchester, gci_to_nl,
                             parse_manchester_gci, parse_nl_gci, without_brackets)
from learner.oracles.hypothesis_reasoner import HypothesisReasoner
from learner.oracles import llm_prompts as prompts
from learner.oracles.llm_prompts import CHECK_DOMAINS, CHECK_QUESTIONS, CHECK_SYSTEM_PROMPTS, GENERATIONS
from learner.oracles.upstream import (OLLAMA_SAMPLING, PAPER_NL_STYLES, PAPER_SYSTEM_PROMPTS, desaturate,
                                      paper_is_true, rhs_conjuncts, upstream_gci_text,
                                      upstream_natural_language)

logger = logging.getLogger(__name__)

T = TypeVar("T")

PROMPT_STYLES = tuple(PAPER_SYSTEM_PROMPTS)

# Inference backend: "vllm" (default: PagedAttention + prefix caching on GPU) or
# "hf" (HuggingFace transformers.pipeline; works on CPU/MPS and matches pre-vLLM runs).
BACKENDS = ("vllm", "hf")

# How an EQ is asked: "judge" asks yes/no whether H is complete, then for a
# counterexample.  "combined" (one prompt: a counterexample, or "yes") was removed on
# 2026-11-26: Mistral said yes too readily, and every run since cex21 used the judge.
EQ_MODES = ("judge",)
# How the learner's own MQs are asked (Phase 1 and refinement): "paper", the paper's MQ in the
# run's prompt style; "check", exactly as the counterexample check is asked (EQSettings check,
# check_system, check_question), so that one statement gets one answer within a run.
MQ_ASKED_AS = ("paper", "check")
EQ_CHECKS = ("nl",)            # how the counterexample check is asked (EQSettings.check)
# The language of the EQ prompts and answers (EQSettings.language): "style", as the MQ
# prompt style (natural language with paper-nl-*, else Manchester syntax), or either.
EQ_LANGUAGES = ("style", "manchester", "nl")
# Generation budget of an EQ answer, at least: a counterexample is a line of text,
# which the 2 tokens of the paper's MQs would cut off.
EQ_MIN_NEW_TOKENS = 128
# LLMOracle.query_stats: per step of the algorithm and kind of query (query_kind), these counts.
QUERY_STATS = ("asked", "cached", "generated", "prompt_tokens", "new_tokens", "seconds")


_subsumed = subsumed_without_axioms   # c ⊑ d with no axioms (el_algorithm)


def _trivial(gci: GCI) -> bool:
    """Whether *gci* holds of anything, whatever H is: "Professor and Researcher
    SubClassOf Researcher", "Bird and (has_part some Wing) SubClassOf Bird"."""
    return _subsumed(gci.lhs, gci.rhs)


def query_kind(label: str) -> str:
    """The kind of a query, from its log label: "MQ (check, s4 system prompt)"
    is "MQ (check)"."""
    return re.sub(r",[^()]*\)$", ")", label)


def _config_max_len(cfg: dict) -> Optional[int]:
    """A model config's max context length (also under a multimodal ``text_config``)."""
    text_cfg = cfg.get("text_config")
    for container in (cfg, text_cfg if isinstance(text_cfg, dict) else {}):
        for key in ("max_position_embeddings", "n_positions", "seq_length"):
            val = container.get(key)
            if isinstance(val, int) and val > 0:
                return val
    return None


def _model_native_max_len(model_name_or_path: str) -> Optional[int]:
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
    eq_max_new_tokens: Optional[int] = None,
) -> Optional[int]:
    """Compute a safe ``max_model_len`` cap for vLLM so 64k-128k models do not OOM
    pre-allocating KV cache on a single GPU, while never exceeding a smaller model's
    native context length (e.g. 4k/8k).  When the native length cannot be read, the
    default cap is applied anyway (code review 2026-12-01, 29): for a model shorter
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
    """The text after the last </think> (all of *text* without one): the answer of a
    model that reasons first, whether its chat template opens <think> (``_thinks``) or
    it writes <think>…</think> itself.  The one place this cut is made."""
    return text.rsplit("</think>", 1)[-1]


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
    sampled ones, and a counterexample temperature of 1.0 into 0.6 (cex20).  With
    ``use_model_defaults=False`` only the special tokens (eos, bos, pad) come from the
    model.  Versions whose generate() has no such parameter get nothing."""
    import inspect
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


@dataclass(frozen=True)
class EQSettings:
    """
    How LLMOracle asks its equivalence queries.

    mode : str
        ``"judge"``: an EQ asks whether H is complete (yes/no), then for a
        counterexample (``"combined"`` was removed on 2026-11-26).  EQs have their
        own system message (``llm_prompts.eq_system_message``) and a budget of
        at least ``EQ_MIN_NEW_TOKENS``.
    check : str
        How a counterexample is checked before it is used (it must be O-entailed):
        ``"nl"``, by the paper's MQ in natural language, whatever the prompt style.
        Checking with an MQ in the run's own style (``"mq"``) was removed on
        2026-11-26; every run since cex21 used ``"nl"``.
    check_system : str
        The system prompt of that check (``CHECK_SYSTEM_PROMPTS``): ``"s1"``, the
        paper's simple one.  The MQs of learning keep the paper's (unless asked as the
        check).  The variants before S1 were removed on 2026-11-26.
    check_question : str
        The question of that check (``CHECK_QUESTIONS``): ``"paper"``, the paper's MQ.
    check_domain : str
        With a paper prompt style, what the check's system prompt says about the
        domain (``CHECK_DOMAINS``): ``"off"`` (default), nothing; ``"names"``, a note
        after it listing the run's concept names and roles, saying they come from one
        domain, to be read in its sense and answered from the model's knowledge of it
        (``llm_prompts.domain_note``).  Always the whole signature, also in the masked
        phase.  Added 2026-11-17: Qwen3-14B rejected true university statements by
        reading a name in its widest sense (Teacher: school teachers too).
    explain : bool
        False (default): a retry line says only why the earlier answer failed.
        True: it adds a sentence on what to do instead (``llm_prompts.explain_unusable``,
        ``explain_follows``, ``explain_rejected``): no negation, only the listed
        names, a statement and not a concept, nothing H already implies (cex28).
    explain_form : bool
        With explain: also explain '¬', inverse roles and 'Nothing'/disjointness,
        which got only a generic line before (``llm_prompts._explain_form``; cex55,
        after Qwen3-32B repeated them in cex54).  False (default) keeps the cex28 lines.
    memory : bool
        False (default): an EQ's retry prompts list only why that EQ's earlier
        answers failed.  True: they also list, from the first attempt on, the
        counterexamples the check rejected at earlier EQs.
    temperature : float
        0 (default): counterexamples are generated as the other queries are.
        Above 0: only the counterexample prompts are sampled, at this
        temperature with ``OLLAMA_SAMPLING`` and the oracle's seed; the MQs, the
        check and the judge keep the oracle's temperature.
    attempts : int
        Attempts at a usable counterexample per EQ (default 3: the first ask and
        two retries).
    language : str
        The language of both EQ prompts (H, the counterexample asked for, the
        feedback) and of the answer: ``"style"`` (default), natural language with
        a ``paper-nl-*`` prompt style and Manchester syntax otherwise;
        ``"manchester"``; or ``"nl"``, the paper's "C is a subcategory of D"
        (``el_syntax.gci_to_nl``), whatever the MQ prompt style.
    max_new_tokens : int or None
        The generation budget of the counterexample prompts only.  None
        (default): the oracle's, but at least ``EQ_MIN_NEW_TOKENS``.  The judge
        and the check keep that one: they are yes/no answers, while a reasoning
        model must think and then write a statement (cex20).
    generation : str
        How the counterexample is asked for (``llm_prompts.GENERATIONS``): only
        ``"g2b"``, examples about cars, in either language.  The variants before it
        (cex13-cex17) were removed on 2026-11-26.
    mask : int
        0 (default): off.  N > 0: a masked phase of N accepted counterexamples,
        starting after the run's first accepted one.  In it the prompts (judge
        and counterexample) show an empty H, as at the start of a fresh run, and
        leave out of scope every concept on the left side of an axiom of H (what
        H is about), so an answer using one is unusable like any name not in
        scope; the mask grows as H does.  Rejections remembered and carried
        retry lines that use a masked name are left out too.  Afterwards
        everything is as without the mask.  Only the prompts change: "follows
        from H" and the learner use the real H.  Added 2026-11-16 against
        fixation, after shuffling alone did not move animals off Bird (note
        fixation-probe).
    judge : bool
        True (default): every EQ outside the masked phase starts with the judge's
        yes/no question.  False: no judge; the EQ goes straight to the counterexample
        prompt, and only "none" (which it then needs) ends it with H complete.  Added
        2026-11-26: in cex53-54 the judge said no 157 times in 159, cost 4-14% of a
        run, and its one university "yes" (cex54 seed 2, EQ 5) ended learning early,
        while "none" covers the same answer in the counterexample prompt.
    none : bool
        False (default): the counterexample prompt asks for one statement and nothing
        else.  True (mode judge only): it also allows the one-word answer "none" when
        nothing true in O is missing from H; a "none" ends learning like the judge's
        yes.  Not offered in the masked phase, whose prompts show only part of H.
        Added 2026-11-24: in every Qwen3 run the judge said no (0 yes of 281), and at
        the end of a university run, with nothing left the model believes, it reasoned
        until the token budget ran out (cex50: 30 empty answers, about 80 minutes).
    """

    mode: str = "judge"
    judge: bool = True
    check: str = "nl"
    check_system: str = "s1"
    check_question: str = "paper"
    check_domain: str = "off"
    memory: bool = False
    explain: bool = False
    explain_form: bool = False
    mask: int = 0
    none: bool = False
    temperature: float = 0.0
    attempts: int = 3
    generation: str = "g2b"
    max_new_tokens: int | None = None
    language: str = "style"

    def __post_init__(self):
        if self.mode not in EQ_MODES:
            raise ValueError(f"mode must be one of {EQ_MODES}, not {self.mode!r}")
        if self.check not in EQ_CHECKS:
            raise ValueError(f"check must be one of {EQ_CHECKS}, not {self.check!r}")
        if self.check_system not in CHECK_SYSTEM_PROMPTS:
            raise ValueError(f"check_system must be one of {tuple(CHECK_SYSTEM_PROMPTS)}, "
                             f"not {self.check_system!r}")
        if self.check_question not in CHECK_QUESTIONS:
            raise ValueError(f"check_question must be one of {CHECK_QUESTIONS}, "
                             f"not {self.check_question!r}")
        if self.check_domain not in CHECK_DOMAINS:
            raise ValueError(f"check_domain must be one of {CHECK_DOMAINS}, "
                             f"not {self.check_domain!r}")
        if not self.judge and not self.none:
            raise ValueError("judge off needs none: without either, no EQ can end with H complete")
        if self.mask < 0:
            raise ValueError(f"mask must be at least 0, not {self.mask}")
        if self.attempts < 1:
            raise ValueError(f"attempts must be at least 1, not {self.attempts}")
        if self.language not in EQ_LANGUAGES:
            raise ValueError(f"language must be one of {EQ_LANGUAGES}, not {self.language!r}")
        if self.max_new_tokens is not None and self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, not {self.max_new_tokens}")
        if self.generation not in GENERATIONS:
            raise ValueError(f"generation must be one of {GENERATIONS}, not {self.generation!r}")
        if self.explain_form and not self.explain:
            raise ValueError("explain_form needs explain")

    def describe(self, seed: int = 0) -> str:
        """The settings that differ from the defaults, for a run's header."""
        return (self.mode
                + (f", check domain {self.check_domain}" if self.check_domain != "off" else "")
                + (", rejections remembered across EQs" if self.memory else "")
                + (", failed answers explained" if self.explain else "")
                + (" (also '¬', inverse roles, 'Nothing')" if self.explain_form else "")
                + (f", masked phase of {self.mask} counterexamples after the first (empty H shown, "
                   f"H's concepts out of scope)" if self.mask else "")
                + (", no judge" if not self.judge else "")
                + (", 'none' allowed as a counterexample answer" if self.none else "")
                + (f", counterexamples sampled at temperature {self.temperature}, seed {seed}"
                   if self.temperature > 0 else "")
                + (f", {self.attempts} attempts per EQ" if self.attempts != 3 else "")
                + (f", {self.max_new_tokens} tokens per counterexample" if self.max_new_tokens else "")
                + ({"manchester": ", EQs in Manchester syntax", "nl": ", EQs in natural language"}
                   .get(self.language, "")))


# ---------------------------------------------------------------------------
# LLMOracle
# ---------------------------------------------------------------------------

class LLMOracle(Oracle):
    """
    An Oracle backed by a local HuggingFace language model.

    O-entailment queries (MQ and EQ) are answered by prompting the model
    using Manchester syntax.  H-entailment is delegated to a
    HypothesisReasoner (Java/ELK), exactly as in ReasonerOracle.

    Parameters
    ----------
    model_name_or_path : str
        HuggingFace model identifier or local path,
        e.g. "meta-llama/Llama-3.2-1B-Instruct".
    signature : set[str] | None
        Σ_O — the set of atomic concept names in the target ontology.
        Required when ``ontology_path`` is not given; when both are given,
        ``signature`` wins (e.g. the OWL API's, ``utils.java_utils.load_ontology``).
    h_reasoner : HypothesisReasoner
        A running HypothesisReasoner instance that will be kept in sync
        with H and used to answer H-entailment queries.
    max_new_tokens : int
        Maximum tokens the LLM may generate per query.  Reasoning models
        may produce long chain-of-thought before the final yes/no; 1024 is
        a safe default.  Set lower for non-reasoning models to save time.
    device : str | int
        Device for the HuggingFace pipeline, e.g. "cpu", "cuda", or a
        CUDA device index.
    ontology_path : str | None
        Optional path to a target ontology file (.ttl or .owl).  When
        provided the oracle operates in *grounded* mode: the full set of
        parsed GCIs is placed in the system prompt so the LLM reasons
        from the given axioms rather than from its own knowledge.
        The signature and roles are also derived from the file, unless
        ``signature`` / ``roles`` are given.
    include_axioms : bool
        With ``ontology_path``: put O's axioms in the system prompt (True,
        ``--oracle axioms``) or only take the signature and roles from the file (False,
        ``--oracle signature``: the model answers from what it knows, as in the paper).
    prompt_style : str
        ``"paper-advanced"`` (default) / ``"paper-simple"``, and their natural-language
        forms ``"paper-nl-simple"`` / ``"paper-nl-advanced"``: the original ExactLearner-LLM's
        MQ setup — its system prompt, the axiom alone as the user message,
        True/False read with ``paper_is_true``, and its AxiomSimplifier: an MQ
        that H already entails is answered True without the model, and a
        conjunction on the right is asked one conjunct at a time, skipping the
        conjuncts H entails, after both sides are desaturated against H.  EQ
        prompts stay this project's (in natural language with ``paper-nl-*``,
        else in Manchester syntax); use PACOracle for the paper's equivalence
        queries.
    roles : set[str] | None
        Role names in scope.  ``None``: those in the file's parsed axioms, or
        none without ``ontology_path``.
    temperature : float
        0 (default): greedy decoding.  Above 0: sampling at this temperature
        with Ollama's other defaults (``OLLAMA_SAMPLING``), as upstream's
        requests were answered.  Each distinct query is still answered once
        per run, from the cache.
    seed : int
        With ``temperature`` > 0: seeds the sampling, and is part of the cache
        key, so runs with different seeds draw their own answers.
    eq_settings : EQSettings
        How the EQs are asked (see ``EQSettings``); the defaults otherwise.
    mq_asked_as : str
        ``"paper"`` (default): the learner's MQs (Phase 1, refinement) are the paper's MQ
        in the prompt style.  ``"check"``: they are asked exactly as the counterexample
        check is (``EQSettings``), so the model is not asked one statement in two forms
        within a run (cex19: half the accepted counterexamples were denied by the next
        refinement MQ).  Needs a paper prompt style.
    thinking : bool
        True (default): the chat template as it is.  False: ``enable_thinking=False``
        is passed to the chat template, which switches a hybrid model's reasoning
        off (Qwen3-8B/14B/32B: the template fills in an empty <think></think>, and
        the model answers at once); templates without the switch ignore it.  Part
        of the cache key.  Added 2026-11-16: with thinking on, an MQ took minutes
        and the hybrids' runs (cex35-37) ran into the time limit.
    repair_temperature : float
        0 (default): the repair step's questions (``direct_MQ``) are asked like every
        other MQ, so a question the run already asked is answered from the cache.
        Above 0: they are sampled at this temperature (``OLLAMA_SAMPLING``) and never
        read from the cache, from a random stream of their own (seeded by *seed*), so
        the rest of the run draws exactly what it would without them.  Added
        2026-11-23: in cex49 every repair question had been asked by saturation in the
        same words, and the greedy answer replayed from the cache was the yes that put
        the wrong part into H.
    truth : callable, optional
        Whether O entails a GCI (e.g. ELK over the ontology file).  Only to label
        the proposed counterexamples in the log and in ``eq_outcomes``: it is
        consulted after each decision and never changes one, so the model's
        answers alone still decide what is learned.

    A reasoning model whose chat template opens <think> (Olmo 3 Think) answers
    after its reasoning: only the text after </think> is read, and a response
    without </think> (the budget ran out while reasoning) is read as no answer,
    counted in ``truncated``.
    """

    # Set in __init__ from the chat template; class defaults for oracles built without it.
    _thinks = False
    truncated = 0
    _generate_kwargs: dict = {}   # model_defaults_off(model)
    _template_kwargs: dict = {}   # passed to the chat template ({"enable_thinking": False})
    _repair_sampling: dict | None = None   # repair_temperature > 0: how direct_MQ samples
    _repair_rng: tuple | None = None       # its own torch RNG state between repair questions
    _backend: str = "hf"                   # default for __new__ stubs in unit tests
    _vllm = None                           # vllm.LLM instance when backend == "vllm"
    _tokenizer = None                      # tokenizer for _tokens() and vLLM chat templates
    _vllm_main_rng: random.Random | None = None
    _vllm_repair_rng: random.Random | None = None
    _t0: float | None = None      # time.monotonic() when the oracle was ready (EQ timestamps)
    _failed_eqs = 0               # EQs in a row that gave no usable answer
    _mq_as_check = False          # mq_asked_as == "check"
    _truth: Callable[[GCI], bool] | None = None   # labels proposals for the log only
    eq_outcomes: Counter | None = None            # what each counterexample attempt came to
    eq_proposals: list[dict] | None = None        # per-proposal records (eq, attempt, gci, decision, true)
    query_stats: dict | None = None               # per (step, query kind), see _record

    def __init__(
        self,
        model_name_or_path: str,
        signature: set[str] | None,
        h_reasoner: HypothesisReasoner,
        max_new_tokens: int = 1024,
        device: str | int = "cpu",
        verbose: bool = False,
        ontology_path: str | None = None,
        include_axioms: bool = True,
        prompt_style: str = "paper-advanced",
        roles: set[str] | None = None,
        temperature: float = 0.0,
        seed: int = 0,
        eq_settings: EQSettings = EQSettings(),
        truth: Callable[[GCI], bool] | None = None,
        mq_asked_as: str = "paper",
        thinking: bool = True,
        repair_temperature: float = 0.0,
        backend: str = "vllm",
    ):
        super().__init__()
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}")
        self._backend = backend
        self._repair_sampling = sampling_params(repair_temperature, seed)
        self._template_kwargs = {} if thinking else {"enable_thinking": False}
        if prompt_style not in PROMPT_STYLES:
            raise ValueError(f"prompt_style must be one of {PROMPT_STYLES}, not {prompt_style!r}")
        self._prompt_style = prompt_style
        if mq_asked_as not in MQ_ASKED_AS:
            raise ValueError(f"mq_asked_as must be one of {MQ_ASKED_AS}, not {mq_asked_as!r}")
        self._mq_as_check = mq_asked_as == "check"
        self._eq = eq_settings
        self._truth = truth
        self.eq_outcomes = Counter()
        self.eq_proposals = []
        self._eq_language = (eq_settings.language if eq_settings.language != "style"
                             else "nl" if prompt_style in PAPER_NL_STYLES else "manchester")
        self._rejected: tuple[str, ...] = ()   # with memory: the check's rejections so far
        self._failed: tuple[str, ...] = ()     # why the answers of the EQs that just failed could not be used
        self._accepted = 0          # counterexamples accepted so far
        self._mask_accepted = 0     # of those, accepted in the masked phase (EQSettings.mask)
        self._scope: set[str] | None = None   # the concept names in scope, if not all (masked phase)
        self._h_reasoner = h_reasoner
        self._max_new_tokens = max_new_tokens
        self._seed = seed
        self._sampling = sampling_params(temperature, seed)
        self._verbose = verbose
        self._pipe = None
        self._vllm = None
        if backend == "vllm":
            try:
                from vllm import LLM
            except ImportError as exc:
                raise RuntimeError(
                    "vLLM is not installed; install vllm or pass --backend hf"
                ) from exc
            gpu_util = float(os.getenv("VLLM_GPU_MEM", "0.85"))
            vllm_kwargs = {
                "model": model_name_or_path,
                "enable_prefix_caching": True,
                "gpu_memory_utilization": gpu_util,
            }
            max_model_len = _vllm_max_model_len(
                model_name_or_path, max_new_tokens, eq_settings.max_new_tokens
            )
            if max_model_len is not None:
                vllm_kwargs["max_model_len"] = max_model_len
            self._vllm = LLM(**vllm_kwargs)
            tokenizer = self._vllm.get_tokenizer()
            self._tokenizer = tokenizer
            self._pad_token_id = (
                tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            )
            self._generate_kwargs = {}
            self._vllm_main_rng = random.Random(seed)
            self._vllm_repair_rng = random.Random(seed + 1_000_003)
        else:
            if self._sampling or eq_settings.temperature > 0:
                set_seed(seed)
            self._pipe = pipeline(
                "text-generation",
                model=model_name_or_path,
                device=device,
            )
            # Models without a pad token (Mistral, Llama, …) pad with EOS anyway; passing
            # it explicitly stops generate() warning about it on every query.
            tokenizer = self._pipe.tokenizer
            self._tokenizer = tokenizer
            self._pad_token_id = (
                tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            )
            self._generate_kwargs = model_defaults_off(self._pipe.model)
        # With thinking off, a hybrid's template ends with an empty <think></think>.
        self._thinks = tokenizer.apply_chat_template(
            [{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True,
            **self._template_kwargs,
        ).rstrip().endswith("<think>")
        self._system_dropped = not template_keeps_system(tokenizer, self._template_kwargs)
        if self._system_dropped:
            logger.warning("The chat template of %s drops or rejects system messages; "
                           "system prompts are put at the top of the user message.", model_name_or_path)
        self._model_name = model_name_or_path
        cache_enabled = os.getenv("LLM_CACHE_ENABLED", "1") != "0"
        cache_db = os.getenv("LLM_CACHE_DB", "llm_cache.db")
        store_prompts = os.getenv("LLM_CACHE_STORE_PROMPTS", "0") == "1"
        self._cache = LLMCache(
            enabled=cache_enabled,
            db_path=cache_db,
            store_prompts=store_prompts,
        )
        self._t0 = time.monotonic()

        if ontology_path is not None:
            from utils.owl_parser import extract_ontology
            # Axioms the parsed GCIs leave out; the axioms prompt does not show them.
            self.skipped_axioms: list[str] = []
            parsed_sig, self._O = extract_ontology(ontology_path, self.skipped_axioms)
            self._sig = set(signature) if signature is not None else parsed_sig
            self._roles: set[str] = (set(roles) if roles is not None
                                     else set().union(*(gci_names(g)[1] for g in self._O)))
        else:
            if signature is None:
                raise ValueError("Either 'signature' or 'ontology_path' must be provided.")
            self._sig = signature
            self._O: set[GCI] | None = None
            self._roles = set(roles or ())

        self._system_msg = PAPER_SYSTEM_PROMPTS[prompt_style]
        if ontology_path is not None and include_axioms:
            axioms = "\n".join(f"  {gci_to_manchester(g)}" for g in sorted(self._O, key=str))
            self._system_msg += f"\n\nOntology axioms:\n{axioms}"

        with_axioms = ontology_path is not None and include_axioms
        self._eq_system_msg = prompts.eq_system_message(self._O if with_axioms else None,
                                                        self._eq_language)

    # ------------------------------------------------------------------
    # Oracle.signature / Oracle.axioms
    # ------------------------------------------------------------------

    @property
    def axioms(self) -> set[GCI]:
        """The parsed target axioms — only available in grounded mode."""
        if self._O is None:
            raise AttributeError("axioms is only available when ontology_path was provided.")
        return self._O

    @property
    def signature(self) -> set[str]:
        return self._sig

    # ------------------------------------------------------------------
    # H-entailment — delegated to the HypothesisReasoner
    # ------------------------------------------------------------------

    def make_H_MQ(self, H: set[GCI]):
        return self._h_reasoner

    def on_H_add(self, gci: GCI) -> None:
        self._h_reasoner.add(gci)

    def on_H_replace(self, H: set[GCI]) -> None:
        """The repair step changed H (learner.repair): the H-reasoner holds *H* again."""
        self._h_reasoner.reset(H)

    def start_run(self) -> None:
        """A new run starts as on a fresh oracle (Oracle.start_run): the H-reasoner holds
        the empty H; no rejections or failed EQs to tell the model about; no accepted
        counterexamples, so the masked phase (EQSettings.mask) comes again; and empty
        records (eq_outcomes, eq_proposals, query_stats, truncated).  Kept: the answer
        cache, shared across runs on purpose, the model and its sampling RNG state."""
        super().start_run()
        self._h_reasoner.reset(set())
        self._rejected = ()
        self._failed, self._failed_eqs = (), 0
        self._accepted = self._mask_accepted = 0
        self._scope = None
        self.eq_outcomes = Counter()
        self.eq_proposals = []
        self.query_stats = None
        self.truncated = 0

    def failed_eq_repaired(self) -> None:
        """The repair step changed H with the proposals of the EQ that just failed: the
        next EQ starts as after an accepted counterexample, without the line that the
        previous EQ failed and without its reasons (one of them would call the proposal
        that found the wrong axiom unusable; cex54 animals seeds 0 and 2)."""
        self._failed, self._failed_eqs = (), 0

    def direct_MQ(self, gci: GCI) -> bool:
        """The repair step's question: *gci* asked as an MQ, in the same words and under
        the same system prompt, but without the H layer (H entails the culprit's parts,
        so with it every one would be answered yes without asking the model).  Counted
        as an MQ; a refuted statement is answered no."""
        self.count_mq()
        if any(gci_implies(gci, n) for n in self.__dict__.get("refuted", ())):
            return False
        sampling = self._repair_sampling
        with self._repair_stream():
            if self._mq_as_check:
                return self._check_style_MQ(gci, "MQ (repair, as check", use_H=False,
                                            sampling=sampling, fresh=sampling is not None)
            return self._paper_MQ(gci, label="MQ (repair)", use_H=False,
                                  sampling=sampling, fresh=sampling is not None)

    @contextmanager
    def _repair_stream(self):
        """With repair_temperature > 0: the repair questions draw from a torch random
        stream of their own (seeded by the oracle's seed), and the global stream is put
        back afterwards, so the counterexample samples of the rest of the run are the
        ones it would draw without the repair questions."""
        if self._repair_sampling is None or self._backend == "vllm":
            yield
            return
        import torch
        cuda = torch.cuda.is_available()
        saved = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if cuda else None)
        if self._repair_rng is None:
            torch.manual_seed(self._seed + 1_000_003)   # also seeds every CUDA device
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

    # ------------------------------------------------------------------
    # LLM query helper
    # ------------------------------------------------------------------

    def _query(self, prompt: str, parse: Callable[[str], T], label: str = "QUERY",
               axiom: str | None = None, system: str | None = None,
               max_new_tokens: int | None = None, sampling: dict | None = None,
               fresh: bool = False) -> T:
        """
        Ask the LLM and return ``parse(response)``.

        A response is cached only once ``parse`` accepts it, so a response that
        cannot be parsed (e.g. reasoning cut off by max_new_tokens) is never
        replayed from the cache.  Nor is a reasoning model's response cut off
        before </think>, even where ``parse`` reads "no answer" as False (the
        paper's MQ): it is that query's answer, but not one to replay.  A cached
        response that no longer parses or was cut off, left by an older version,
        is treated as a miss and regenerated.  *axiom*: the
        query's GCI, shown after the prompt in verbose output.  *system*,
        *max_new_tokens*, *sampling*: instead of the oracle's own (for EQs).
        *fresh*: never answered from the cache (the repair step's sampled questions).
        """
        shown = prompt + (f"\n[AXIOM]\n{axiom}" if axiom else "")
        system_text = self._system_msg if system is None else system
        if self.__dict__.get("_system_dropped") and system_text:
            # The template would drop the system message (Phi-4-reasoning renders only
            # user/assistant turns: cex67-69 never saw "Answer with only True or False").
            messages = [{"role": "user", "content": f"{system_text}\n\n{prompt}"}]
        else:
            messages = [
                {"role": "system", "content": system_text},
                {"role": "user",   "content": prompt},
            ]
        # Part of the cache key: a response generated under other settings is not reused.
        params = {"max_new_tokens": max_new_tokens or self._max_new_tokens,
                  **(sampling or self._sampling or {"do_sample": False}),
                  **self._template_kwargs}
        if self._backend != "hf":
            params["backend"] = self._backend

        kind = (current_step(), query_kind(label))
        # Cache lookup; the repair step's sampled questions (fresh) are generated afresh.
        cached = None if fresh else self._cache.get(self._model_name, messages, params)
        if cached is not None and self._cut_off(cached):
            logger.warning("Cached %s response was cut off while reasoning; regenerating.", label)
            cached = None
        if cached is not None:
            if self._verbose:
                print(f"\n--- {label} (CACHED) ---")
                print("[PROMPT]\n" + shown)
                print("[RESPONSE]\n" + cached)
            try:
                result = parse(self._answer(cached))
                self._record(kind, asked=1, cached=1)
                return result
            except ValueError:
                logger.warning("Cached %s response does not parse; regenerating.", label)

        # The seed only keys the cache; set_seed in __init__ seeded the generator.
        config = {k: v for k, v in params.items() if k not in ("seed", "backend") and k not in self._template_kwargs}

        start = time.perf_counter()
        if self._backend == "vllm":
            response = self._generate_vllm(messages, config, fresh=fresh)
        else:
            generation_config = GenerationConfig(**config, pad_token_id=self._pad_token_id)
            template = {"tokenizer_encode_kwargs": self._template_kwargs} if self._template_kwargs else {}
            outputs = self._pipe(messages, generation_config=generation_config, **self._generate_kwargs,
                                 **template)
            response = outputs[0]["generated_text"][-1]["content"].strip()
        seconds = time.perf_counter() - start
        self._record(kind, asked=1, generated=1, seconds=seconds, **self._tokens(messages, response))

        if self._verbose:
            print(f"\n--- {label} ---")
            print("[PROMPT]\n" + shown)
            print("[RESPONSE]\n" + response)

        answer = self._answer(response)
        if self._reasons(response) and not answer and self._verbose:
            print("[TRUNCATED: no </think>, read as no answer]")
        result = parse(answer)  # raises ValueError before anything is cached

        # Cache store (fresh repair samples never overwrite the ordinary MQ cache)
        if not fresh and not self._cut_off(response):
            self._cache.set(self._model_name, messages, response, params)
        return result

    def _generate_vllm(self, messages: list[dict], config: dict, fresh: bool = False) -> str:
        from vllm import SamplingParams

        tokenizer = self._tokenizer
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **self._template_kwargs,
        )
        max_tokens = config["max_new_tokens"]
        if config.get("do_sample"):
            rng = self._vllm_repair_rng if fresh else self._vllm_main_rng
            if rng is None:
                rng = random.Random(self._seed + (1_000_003 if fresh else 0))
                if fresh:
                    self._vllm_repair_rng = rng
                else:
                    self._vllm_main_rng = rng
            call_seed = rng.randrange(0, 2**31 - 1)
            sp = SamplingParams(
                temperature=config["temperature"],
                top_k=config.get("top_k", -1),
                top_p=config.get("top_p", 1.0),
                repetition_penalty=config.get("repetition_penalty", 1.0),
                max_tokens=max_tokens,
                seed=call_seed,
            )
        else:
            sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        outputs = self._vllm.generate([prompt], sp, use_tqdm=False)
        return outputs[0].outputs[0].text.strip()

    def _record(self, kind: tuple[str, str], **counts) -> None:
        """Add *counts* to ``query_stats[(step, kind)]`` (the algorithm's step,
        ``el_algorithm.step``; ``query_kind``): asked (queries), cached (answered
        from the cache), generated (model calls), prompt_tokens, new_tokens and
        seconds (of the model calls).  A query whose answer does not parse is
        still counted: it cost a model call."""
        if self.query_stats is None:
            self.query_stats = {}
        stats = self.query_stats.setdefault(kind, dict.fromkeys(QUERY_STATS, 0))
        for key, value in counts.items():
            stats[key] += value

    def _tokens(self, messages: list[dict], response: str) -> dict:
        """The prompt's and the response's length in tokens; {} without a tokenizer."""
        tokenizer = self._tokenizer if self._tokenizer is not None else getattr(self._pipe, "tokenizer", None)
        if tokenizer is None:
            return {}
        try:
            prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                   **self._template_kwargs)
            # transformers 5 returns a BatchEncoding (input_ids, attention_mask), 4.x the ids;
            # len() of the mapping counted its keys: prompt_tokens was 2 for every call.
            if hasattr(prompt, "keys"):
                prompt = prompt["input_ids"]
                if prompt and isinstance(prompt[0], list):    # a batch of one
                    prompt = prompt[0]
            return {"prompt_tokens": len(prompt),
                    "new_tokens": len(tokenizer(response, add_special_tokens=False)["input_ids"])}
        except Exception:   # a count is not worth a failed run
            logger.debug("Could not count tokens", exc_info=True)
            return {}

    # ------------------------------------------------------------------
    # Reading answers
    # ------------------------------------------------------------------

    def _reasons(self, response: str) -> bool:
        """Whether *response* comes from reasoning first: the chat template opens
        <think> (``_thinks``, Olmo 3 Think, Qwen3 Thinking-2507), or the model writes
        <think> itself (Qwen3-8B/14B/32B with thinking on: before this was read,
        cex35-37 passed the whole trace to ``paper_is_true`` and every MQ was False)."""
        return self._thinks or response.lstrip().startswith("<think>")

    def _cut_off(self, response: str) -> bool:
        """A reasoning model's *response* that ends before </think>: no answer."""
        return self._reasons(response) and "</think>" not in response

    def _answer(self, response: str) -> str:
        """The answer in *response*: all of it, or for a response that reasons in
        <think> first (``_reasons``), the text after </think>; "" when there is
        none (counted in ``truncated``)."""
        if not self._reasons(response):
            return response
        if self._cut_off(response):
            self.truncated += 1
            return ""
        return after_think(response).strip()

    @staticmethod
    def _extract_yes_no(response: str) -> str | None:
        """Return 'yes' or 'no' as the answer given in *response*, or None.

        Reasoning models think before answering, and DeepSeek-style models wrap
        that in <think>…</think>, so only the text after the last </think> is
        read.  The verdict is taken from its last non-empty line, using the
        first yes/no there ("Yes — no axiom contradicts it" is a yes).  Only
        when that line has none is the last yes/no anywhere in the text used.
        """
        text = after_think(response).lower()
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if lines:
            final = re.findall(r'\b(yes|no)\b', lines[-1])
            if final:
                return final[0]
        matches = re.findall(r'\b(yes|no)\b', text)
        return matches[-1] if matches else None

    @classmethod
    def _parse_yes_no(cls, response: str, what: str) -> bool:
        """Return True for 'yes', False for 'no'; raise OracleError otherwise
        (often reasoning cut off by max_new_tokens, which a retry would repeat)."""
        answer = cls._extract_yes_no(response)
        if answer is None:
            raise OracleError(f"Unparseable {what} response: {response!r}")
        return answer == "yes"

    @staticmethod
    def _answer_lines(response: str) -> list[str]:
        """
        The lines of *response* that may hold the counterexample, in the order
        they are tried: the last non-empty line that is not a code fence, then the
        others from the top (Mistral wrote the statement first and an explanation
        under it, jobs 4380986-2703958), each without the wrapping a model may add
        (backticks, quotes, a list dash, an "Answer:" label, a full stop).
        """
        text = after_think(response)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip() and ln.strip().strip("`")]
        if not lines:
            raise ValueError(f"no answer line in {response!r}")

        def unwrap(line: str) -> str:
            line = re.sub(r'^[-*]\s+', '', line)
            line = re.sub(r'^(answer|counterexample|gci)\s*:\s*', '', line, flags=re.IGNORECASE)
            line = line.strip().strip('`"\'').strip()
            return line.rstrip('.').strip()

        return [unwrap(line) for line in [lines[-1], *lines[:-1]]]

    def _parse_counterexample(self, response: str) -> GCI:
        """
        The GCI named in an EQ counterexample *response*, in the EQ language
        (Manchester syntax, or the natural language of ``gci_to_nl``): from the
        first of ``_answer_lines`` that gives one.  Raises ValueError, saying why
        the last line could not be used, when none does (not a statement, or a
        concept name outside Σ or a role outside the roles in scope).
        """
        lines = self._answer_lines(response)
        try:
            return self._parse_line(lines[0])
        except ValueError as error:
            for line in lines[1:]:
                try:
                    return self._parse_line(line)
                except ValueError:
                    pass
            raise error

    def _parse_line(self, line: str) -> GCI:
        """The GCI on one answer *line*: as written, else as ``_repaired_lines``
        reads it.  The error says why the line as written could not be used."""
        try:
            return self._parse_gci_in_scope(line)
        except ValueError as error:
            # Tried only after the line as written, so that a concept named A, or a
            # role used correctly, is never rewritten.
            for repaired in self._repaired_lines(line):
                try:
                    return self._parse_gci_in_scope(repaired)
                except ValueError:
                    pass
            raise error

    def _repaired_lines(self, line: str) -> list[str]:
        """Readings of an unparsable answer *line* that fix slips Mistral made
        (jobs 4380986-87, 4381253-54), most conservative first: an article before
        a name, and a role in scope used without "some" ("Bird has_part Wing",
        "Project SubClassOf employed_by University"); each also inside brackets
        around the whole line, and a tuple "(Cat, eats, Meat)" as "Cat eats Meat"
        (cex14)."""
        def add_some(text: str) -> str:
            for role in sorted(self._roles, key=len, reverse=True):
                text = re.sub(rf"(?<![\w:.\-]){re.escape(role)}\s+(?!some\b)(?=[\w(])",
                              f"{role} some ", text, flags=re.IGNORECASE)
            return text

        def add_subclass(text: str) -> str:
            # "Bird has_part some Wing", with no SubClassOf: Bird SubClassOf has_part some Wing.
            if re.search(r"\b(?:subclassof|subcategory)\b", text, flags=re.IGNORECASE):
                return text
            match = re.match(rf"^({NAME_PATTERN})\s+(?:is\s+)?({NAME_PATTERN}\s+some\s+.+)$", text,
                             flags=re.IGNORECASE)
            if not match or match.group(2).split()[0] not in self._roles:
                return text
            if self._eq_language == "nl":
                return f"{match.group(1)} is a subcategory of something that {match.group(2)}"
            return f"{match.group(1)} SubClassOf {match.group(2)}"

        # An English article before a concept name ("A Professor SubClassOf Teacher"),
        # not before a keyword or a role (then it is a concept named A), nor in
        # "is a subcategory of".
        keywords = "|".join(["subcategory", "subclassof", "and", "some", "is", "that",
                             *map(re.escape, self._roles)])

        def strip_articles(text: str) -> str:
            return re.sub(rf"(?<![\w:.\-])(?:a|an|the)\s+(?!(?:{keywords})(?![\w:.\-]))(?=[\w(])",
                          "", text, flags=re.IGNORECASE)

        def tuple_reading(text: str) -> str | None:
            parts = [p.strip() for p in text.split(",")]
            if len(parts) != 3:
                return None
            subject, relation, obj = parts
            if re.fullmatch(IS_A_PATTERN, relation, flags=re.IGNORECASE):
                is_a = "is a subcategory of" if self._eq_language == "nl" else "SubClassOf"
                return f"{subject} {is_a} {obj}"
            return add_subclass(add_some(f"{subject} {relation} {obj}"))

        candidates = []
        bases = [line, without_brackets(line)]
        if self._eq_language == "nl":
            # cex23: the model writes the template's "D that is also something that r
            # some E" as a relative clause, and adds hedges EL cannot say.
            bases += [self._nl_relative_clauses(b) for b in bases]
            bases += [self._nl_without_hedge(b) for b in bases]
        for base in dict.fromkeys(bases):
            stripped = strip_articles(base)
            candidates += [base, stripped, add_subclass(add_some(base)),
                           add_subclass(add_some(stripped)), tuple_reading(base)]
        return [c for i, c in enumerate(candidates)
                if c is not None and c != line and c not in candidates[:i]]

    def _nl_relative_clauses(self, text: str) -> str:
        """*text* with a relative clause on a concept name written as the template
        writes it: "Bird is a subcategory of Vertebrate that has_part some Wing"
        (also "that is …", "that is also …", "which …") as "… Vertebrate that is
        also something that has_part some Wing", and "something has_part some Wing"
        or "something that is has_part some Wing" as "something that has_part some
        Wing".  A role in scope may be written with spaces ("managed by" for
        managed_by).  Not after "some": in "employs some Professor that teaches some
        Course" the clause belongs to the filler, which this reading would not keep."""
        if not self._roles:
            return text
        # "is managed by some" → "is managed_by some".  In a fixed order, longest first (then
        # by name): over the set itself, the order changed with Python's hash seed, and with
        # overlapping roles (has_part, part_of) so did the rewrite (code review 2026-11-26).
        for role in sorted(self._roles, key=lambda r: (-len(r), r)):
            if "_" in role:
                text = re.sub(rf"(?<![\w:.\-]){'[ _]'.join(map(re.escape, role.split('_')))}(?![\w:.\-])",
                              role, text, flags=re.IGNORECASE)
        roles = "|".join(map(re.escape, sorted(self._roles, key=len, reverse=True)))
        role_ahead = rf"(?=(?:{roles})(?![\w:.\-]))"
        text = re.sub(rf"\bsomething\s+(?:that\s+)?(?:is\s+)?{role_ahead}", "something that ", text,
                      flags=re.IGNORECASE)

        def clause(m: re.Match) -> str:
            if m.group(1) or m.group(2).lower() == "something":
                return m.group(0)
            return f"{m.group(2)} that is also something that "

        return re.sub(rf"(\bsome\s+)?({NAME_PATTERN})\s+(?:that|which)\s+(?:is\s+(?:also\s+)?)?{role_ahead}",
                      clause, text, flags=re.IGNORECASE)

    @staticmethod
    def _nl_without_hedge(text: str) -> str:
        """*text* with its right-hand side cut before a hedge or an explanation:
        ", but …", "but not necessarily …", "that is not …", "(e.g. …)", or a
        further sentence.  What is cut can only narrow D, so C ⊑ D still says no
        more than the answer did (cex23: "Teacher is a subcategory of Person that
        is not necessarily a Professor")."""
        sides = re.split(r"(\s+is an? subcategory of\s+)", text, maxsplit=1, flags=re.IGNORECASE)
        if len(sides) != 3:
            return text
        cut = re.split(r",?\s+but\b|\s*\(|\.\s|,\s*(?:and yet|since|because|for (?:example|instance)|e\.g\.)\b"
                       r"|\s+(?:who|that|which)\s+(?:is|are)\s+not\b"
                       r"|\s+(?:who|that|which)\s+(?:may|might|can|does not|do not)\b",
                       sides[2], maxsplit=1, flags=re.IGNORECASE)[0]
        return sides[0] + sides[1] + cut.strip().rstrip(".,;")

    def _parse_gci_in_scope(self, line: str) -> GCI:
        """The GCI written on *line* in the EQ language, or ValueError, saying why
        (not a statement, or names outside the scope)."""
        if self._eq_language == "nl":
            parse, form = parse_nl_gci, "'C is a subcategory of D'"
        else:
            parse, form = parse_manchester_gci, "'C SubClassOf D' in Manchester syntax"
        try:
            gci = parse(line)
        except ValueError:
            raise ValueError(f"{line!r} is not of the form {form}")
        atoms, roles = gci_names(gci)
        scope = self._sig if self._scope is None else self._scope
        unknown = sorted(atoms - scope)
        unknown_roles = sorted(roles - self._roles)
        problems = []
        if unknown:
            problems.append(f"{', '.join(unknown)} {'is not a concept name' if len(unknown) == 1 else 'are not concept names'} in scope")
        if unknown_roles:
            problems.append(f"{', '.join(unknown_roles)} {'is not an object property' if len(unknown_roles) == 1 else 'are not object properties'} in scope")
        if problems:
            raise ValueError(f"{line!r}: " + "; ".join(problems))
        return gci

    def _parse_counterexample_or_none(self, response: str) -> Optional[GCI]:
        """None when a counterexample *response* is the one word "none" (EQSettings.none),
        else its counterexample, as ``_parse_counterexample``."""
        lines = [ln for ln in after_think(response).splitlines() if ln.strip()]
        if len(lines) == 1:
            # Markdown and a label as the counterexample line may have ("**Answer:** none";
            # code review 2026-11-26, finding 19: "Answer: none" was an unusable answer).
            line = re.sub(r"[*`]", "", lines[0]).strip()
            line = re.sub(r"^(?:final\s+answer|answer|counterexample)\s*:\s*", "", line, flags=re.IGNORECASE)
            if line.strip("'\". ").lower() == "none":
                return None
        return self._parse_counterexample(response)

    # ------------------------------------------------------------------
    # Oracle interface — O-entailment via LLM
    # ------------------------------------------------------------------

    def _MQ(self, gci: GCI) -> bool:
        """
        Membership query: does O entail lhs ⊑ rhs?

        Asked as the paper's MQ (``_paper_MQ``), or as the counterexample check asks
        it (``mq_asked_as`` "check").
        """
        if self._mq_as_check:
            return self._check_style_MQ(gci, "MQ (as check")
        return self._paper_MQ(gci)

    def _paper_MQ(self, gci: GCI, nl: bool | None = None, system: str | None = None,
                  label: str = "MQ", use_H: bool = True, sampling: dict | None = None, fresh: bool = False) -> bool:
        """
        MQ as the original ExactLearner-LLM's LLMEngine with its AxiomSimplifier:
        True without asking if H entails the GCI; otherwise the right-hand
        conjuncts H does not entail are kept, both sides are desaturated (concept
        names that H makes redundant in a node are dropped), and each remaining
        right-hand conjunct is asked on its own (the axiom alone as the user
        message), stopping at the first that is not True.  *nl*: ask in natural
        language (default: as the prompt style does).  *system*: instead of the
        style's system prompt.  *sampling*, *fresh*: passed to ``_query``
        (the repair step's sampled questions).
        """
        if nl is None:
            nl = self._prompt_style in PAPER_NL_STYLES
        if not use_H:      # the repair step's question: asked as it is (direct_MQ)
            lhs, rhs = gci.lhs, gci.rhs
        else:
            if self._h_reasoner(gci):
                return True
            unknown = [c for c in rhs_conjuncts(gci.rhs) if not self._h_reasoner(GCI(gci.lhs, c))]
            rhs = ELConcept(frozenset().union(*(c.atoms for c in unknown)),
                            frozenset().union(*(c.existentials for c in unknown)))
            # Dropping a name only generalises, so equivalence is "H entails new ⊑ old".
            lhs = desaturate(gci.lhs, lambda c, old=gci.lhs: self._h_reasoner(GCI(c, old)))
            rhs = desaturate(rhs, lambda c, old=rhs: self._h_reasoner(GCI(c, old)))
        refuted = self.__dict__.get("refuted", ())
        for conjunct in rhs_conjuncts(rhs):
            part = GCI(lhs, conjunct)
            # Re-check refuted after H-desaturation (code review #3): a raw GCI like
            # A ⊓ B ⊑ ∃r.C can pass Oracle.MQ's structural check and then desaturate to
            # the exact refuted statement A ⊑ ∃r.C.
            if any(gci_implies(part, n) for n in refuted):
                return False
            text = upstream_gci_text(part)
            if nl:
                text = upstream_natural_language(text)
            # The axiom in this project's syntax, for scripts/score_mqs.py.
            if not self._query(text, parse=paper_is_true, label=label, axiom=gci_to_manchester(part),
                               system=system, sampling=sampling, fresh=fresh):
                return False
        return True

    def _EQ(self, hypothesis: set[GCI]) -> Optional[GCI]:
        """
        Equivalence query: is H equivalent to O?

        Ask yes/no whether H captures all of O (the judge; not in the masked phase),
        and if not, ask for one counterexample.  H is shown, and the
        counterexample asked for, in natural language with a ``paper-nl-*`` prompt
        style, else in Manchester syntax.

        Returns None if the LLM confirms equivalence, otherwise the counterexample.
        A counterexample is usable when it parses, uses only names in scope, does
        not already follow from H, and the LLM's own MQ accepts it (it must be
        O-entailed).  An unusable one is asked for again, up to ``attempts``
        times in all, with the reasons the earlier answers failed added to the
        prompt (with ``memory``, also the counterexamples rejected at earlier
        EQs).  Raises OracleError when the judge's answer does not parse or no
        attempt gives a usable counterexample.  After such failed EQs, every prompt of
        the next one opens with how many failed in a row (``repeated_feedback``), so a
        repeated EQ is never the same prompt.  With ``verbose``, each step's
        outcome is printed after the exchange, as ``[EQ n] ...``.
        """
        settings = self._eq
        # A timestamp per EQ: the differences give each round's time (the EQ and the
        # learning after it), for estimating the time a run needs.
        if self._t0 is None:
            self._t0 = time.monotonic()
        self._eq_log(f"started {time.strftime('%Y-%m-%d %H:%M:%S')}, "
                     f"{time.monotonic() - self._t0:.0f} s after the model was loaded, |H| = {len(hypothesis)}")
        # After failed EQs every prompt of this one says so, so that it is never the same
        # prompt again (a greedy model would give the same answer, or the cache would).
        again = [prompts.repeated_feedback(self._failed_eqs)] if self._failed_eqs else []
        # The masked phase (EQSettings.mask): the prompts show an empty H and leave the
        # concepts H is about out of scope.  The real H still decides "follows from H".
        masked = self._masked(hypothesis)
        shown = hypothesis if masked is None else set()
        sig = self._sig if masked is None else self._sig - masked
        if masked is not None:
            self._eq_log(f"masked phase, counterexample {self._mask_accepted + 1} of {settings.mask}: "
                         f"H shown empty, out of scope: {', '.join(sorted(masked))}")
        try:
            self._scope = None if masked is None else sig
            return self._EQ_view(hypothesis, shown, sig, masked or set(), again)
        finally:
            self._scope = None

    def _masked(self, hypothesis: set[GCI]) -> set[str] | None:
        """In the masked phase (EQSettings.mask), the concepts to leave out: the names
        on the left side of H's axioms; None outside it, or when nothing would be
        left in scope."""
        if not self._eq.mask or not self._accepted or self._mask_accepted >= self._eq.mask:
            return None
        masked = {name for gci in hypothesis for name in gci_names(GCI(gci.lhs, ELConcept()))[0]}
        return masked if masked and self._sig - masked else None

    def _EQ_view(self, hypothesis: set[GCI], shown: set[GCI], sig: set[str], masked: set[str],
                 again: list[str]) -> Optional[GCI]:
        """The rest of ``_EQ``, with the prompts showing *shown* as H and *sig* as the
        concept names in scope; feedback lines that name a *masked* concept are left out."""
        settings, language = self._eq, self._eq_language
        ask = dict(system=self._eq_system_msg,
                   max_new_tokens=max(self._max_new_tokens, EQ_MIN_NEW_TOKENS))
        render = gci_to_nl if language == "nl" else gci_to_manchester
        names_in = re.compile(r"\b(" + "|".join(map(re.escape, sorted(masked))) + r")\b") if masked else None
        visible = (lambda line: True) if names_in is None else (lambda line: not names_in.search(line))
        # Not in the masked phase: it would ask whether the empty H shown is complete, and
        # a yes would end learning with the real H (code review 2026-11-26; 'none' is not
        # offered there for the same reason).
        if settings.judge and not masked:
            try:
                equivalent = self._query(
                    prompts.eq_judge_prompt(sig, self._roles, shown, language, again),
                    parse=lambda r: self._parse_yes_no(r, "EQ judge"),
                    label="EQ (judge)", **ask,
                )
            except OracleError:
                self._failed_eqs += 1
                raise
            self._eq_log(f"judge: {'yes, H is complete' if equivalent else 'no'}")
            if equivalent:
                self._failed_eqs = 0
                return None
        # "none" (EQSettings.none): only where the prompt shows all of H.
        offer_none = settings.none and not masked
        build = partial(prompts.eq_counterexample_prompt, allow_none=offer_none)
        parse = self._parse_counterexample_or_none if offer_none else self._parse_counterexample
        label = "EQ (counterexample)"
        sampling = sampling_params(settings.temperature, self._seed)
        generate = {**ask, **({"max_new_tokens": settings.max_new_tokens} if settings.max_new_tokens else {})}
        reasons: list[str] = []   # why each earlier answer could not be used
        # Carried into the next EQ if this one fails (the learner may ask again with H
        # unchanged, and the same prompt would get the same cached answer); a
        # rejection only without memory, which lists it anyway.
        carry: list[str] = []
        earlier = again + [prompts.rejected_earlier_feedback(text) for text in self._rejected
                           if visible(text)]
        earlier += [prompts.unusable_feedback(r) for r in self._failed if visible(r)]
        for attempt in range(1, settings.attempts + 1):
            # Each reason once, with how often it came (a streak can be 10 attempts long):
            # a repeated line only lengthened the prompt, and without the count a repeat
            # would leave the prompt as it was, so every attempt left got the cached answer.
            feedback = earlier + [prompts.unusable_feedback(r, n) for r, n in Counter(reasons).items()]
            prompt = build(sig, self._roles, shown, feedback, language)
            try:
                counterexample = self._query(prompt, parse=parse, label=label,
                                             sampling=sampling, **generate)
            except ValueError as exc:
                reasons.append(self._explained(str(exc), prompts.explain_unusable(
                    str(exc), language, form=settings.explain_form)))
                carry.append(reasons[-1])
                self._outcome("unusable")
                self._eq_log(f"attempt {attempt}: unusable, {exc}")
                continue
            if counterexample is None:          # the "none" answer (EQSettings.none)
                self._outcome("none")
                self._eq_log(f"attempt {attempt}: none, the model names no counterexample: H is complete")
                self._failed, self._failed_eqs = (), 0
                return None
            if self._h_reasoner(counterexample):
                reasons.append(self._explained(f"'{render(counterexample)}' already follows from H",
                                               prompts.explain_follows(_trivial(counterexample))))
                carry.append(reasons[-1])
                self._outcome("follows from H")
                self._eq_log(f"attempt {attempt}: {counterexample} already follows from H")
                # For the learner's repair step (learner.repair): a proposal that follows
                # from H points at a wrong GCI in it.  Recorded only in a run with repair.
                if self.collect_followed_from_H:
                    self.__dict__.setdefault("followed_from_H", []).append(counterexample)
                # repair_at_once: repair now; if H changed, the EQ ends and the next one
                # shows the repaired H (else the attempts go on, as without the option).
                if self.repair_now is not None:
                    changed = self.repair_now()
                    # Which of the repair's exits (el_algorithm.EXIT_*, set by the learner).
                    exit_ = self.__dict__.get("repair_exit") or ("H changed" if changed else "H unchanged")
                    if changed:
                        self._outcome("repaired H")
                        self._eq_log(f"attempt {attempt}: repair exit: {exit_}; this EQ ends")
                        self._failed, self._failed_eqs = (), 0
                        raise HRepaired()
                    self._eq_log(f"attempt {attempt}: repair exit: {exit_}; the attempts go on")
                continue
            if self._check_counterexample(counterexample):
                truth = self._label(counterexample, "accepted", attempt=attempt)
                self._eq_log(f"attempt {attempt}: counterexample {counterexample}{truth}")
                self._failed, self._failed_eqs = (), 0
                if masked:
                    self._mask_accepted += 1
                self._accepted += 1
                return counterexample
            # The model named an axiom it then rejects: its answers are inconsistent.
            reasons.append(self._explained(f"asked whether '{render(counterexample)}' is true in O, you answered no",
                                           prompts.explain_rejected()))
            if not settings.memory:
                carry.append(reasons[-1])
            if settings.memory and render(counterexample) not in self._rejected:
                self._rejected += (render(counterexample),)
            # Not "label": that names this EQ's model calls in the log and the stats.
            truth = self._label(counterexample, "rejected", attempt=attempt)
            self._eq_log(f"attempt {attempt}: {counterexample} rejected by the model's own MQ{truth}")
        self._eq_log(f"no usable counterexample in {settings.attempts} attempts")
        self._failed += tuple(r for r in dict.fromkeys(carry) if r not in self._failed)
        self._failed_eqs += 1
        raise OracleError(
            f"no usable counterexample in {settings.attempts} attempts: " + "; ".join(reasons)
        )

    def _explained(self, reason: str, explanation: str) -> str:
        """*reason*, with ``explain`` followed by *explanation* (the retry line ends
        the whole with a full stop)."""
        if not self._eq.explain or not explanation:
            return reason
        return f"{reason}. {explanation.rstrip('.')}"

    def _check_counterexample(self, gci: GCI) -> bool:
        """The model's own MQ on a counterexample, as the settings' ``check`` and
        ``check_system`` say; counted as an MQ.  A proposal that implies a statement the
        repair step refuted is answered no without asking, as ``Oracle.MQ`` does.  (cex53:
        the check asked the model directly, accepted a refuted statement, the per-EQ check
        removed it again, and the identical next EQ got the same cached answer, EQs 18-30.)"""
        self.count_mq()
        if any(gci_implies(gci, n) for n in self.__dict__.get("refuted", ())):
            return False
        return self._check_style_MQ(gci, "MQ (check")

    def _check_style_MQ(self, gci: GCI, label: str, use_H: bool = True,
                        sampling: dict | None = None, fresh: bool = False) -> bool:
        """The paper's MQ as the counterexample check asks it: in natural language, under
        the check's system prompt (with ``check_domain``, the domain note after it)."""
        system, domain = self._eq.check_system, self._eq.check_domain
        base = prompts.check_system(CHECK_SYSTEM_PROMPTS[system], domain, self._sig, self._roles)
        return self._paper_MQ(
            gci, nl=True, system=base, use_H=use_H, sampling=sampling, fresh=fresh,
            label=f"{label}, {system} system prompt" + (f", {domain} domain" if domain != "off" else "") + ")")

    def _outcome(self, kind: str) -> None:
        if self.eq_outcomes is None:
            self.eq_outcomes = Counter()
        self.eq_outcomes[kind] += 1

    def _label(self, gci: GCI, decision: str, attempt: int | None = None) -> str:
        """Count a checked proposal as accepted or rejected, and, with ``truth``, as true
        or false in O; the log's " [true in O]" / " [false in O]".  Called after the
        decision, which it does not touch."""
        if self._truth is None:
            self._outcome(decision)
            return ""
        true = bool(self._truth(gci))
        self._outcome(f"{'true' if true else 'false'} {decision}")
        if self.eq_proposals is None:
            self.eq_proposals = []
        rec = {"eq": self.eq_count, "gci": str(gci), "decision": decision, "true": true}
        if attempt is not None:
            rec["attempt"] = attempt
        self.eq_proposals.append(rec)
        return " [true in O]" if true else " [false in O]"

    def _eq_log(self, outcome: str) -> None:
        if self._verbose:
            print(f"\n[EQ {self.eq_count}] {outcome}")

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._vllm = None
        try:
            self._h_reasoner.close()
        except Exception:
            logger.debug("Error closing H-reasoner", exc_info=True)

        try:
            self._cache.close()
        except Exception:
            logger.debug("Error closing cache", exc_info=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
