"""
test_llm_oracle.py (paper-reproduction branch)
==============================================
LLMOracle paper-MQ response handling, caching, thinking-model extraction,
and backend helpers without loading a real model.
"""

from __future__ import annotations

import json
import sys
import types

import pytest

from learner.el_types import ELConcept, GCI
from learner.oracles.base import step
from learner.oracles.llm_oracle import LLMOracle
from learner.prompts.paper_prompts import PAPER_SYSTEM_PROMPTS, upstream_gci_text
from utils.cache.cache import LLMCache
from utils.llm_backend import (
    HFBackend, OLLAMA_SAMPLING, _vllm_max_model_len, model_defaults_off,
    sampling_params, template_keeps_system,
)

_GCI = GCI(ELConcept({"A"}), ELConcept({"B"}))


class _StubPipe:
    """Stands in for transformers.pipeline: returns scripted responses in order."""

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls = 0
        self.prompts: list[str] = []
        self.systems: list[str] = []
        self.budgets: list[int] = []
        self.kwargs: list[dict] = []

    def __call__(self, messages, generation_config=None, **kwargs):
        self.calls += 1
        self.kwargs.append(kwargs)
        self.prompts.append(messages[-1]["content"])
        self.systems.append(messages[0]["content"])
        self.budgets.append(generation_config.max_new_tokens if generation_config else None)
        reply = self.responses.pop(0)
        return [{"generated_text": messages + [{"role": "assistant", "content": reply}]}]


def _oracle(tmp_path, responses: list[str], *, prompt_style: str = "paper-advanced",
            max_new_tokens: int = 16, temperature: float = 0.0, seed: int = 0,
            h_reasoner=None, roles: set[str] | None = None) -> LLMOracle:
    pipe = _StubPipe(responses)
    oracle = LLMOracle(
        "stub",
        {"A", "B"},
        h_reasoner or (lambda gci: False),
        roles=roles,
        prompt_style=prompt_style,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        seed=seed,
        engine=HFBackend.from_pipeline(pipe),
        cache=LLMCache(enabled=True, db_path=str(tmp_path / "cache.db")),
    )
    oracle._pipe = pipe
    return oracle


def test_1_mq_cached_and_budget_isolated(tmp_path):
    oracle = _oracle(tmp_path, ["True", "False"])
    assert oracle.MQ(_GCI) is True
    assert oracle.MQ(_GCI) is True
    assert oracle._pipe.calls == 1
    oracle._max_new_tokens = 1024
    assert oracle.MQ(_GCI) is False
    assert oracle._pipe.calls == 2


def test_2_sampling_settings_and_cache_by_seed(tmp_path):
    configs = []
    oracle = _oracle(tmp_path, ["True", "False"], temperature=0.8, seed=0)
    pipe = oracle._pipe
    oracle._engine.pipe = lambda messages, generation_config=None: (
        configs.append(generation_config), pipe(messages)
    )[1]
    assert oracle.MQ(_GCI) is True
    assert oracle.MQ(_GCI) is True          # replayed from cache for seed 0
    assert oracle._pipe.calls == 1
    oracle._sampling = sampling_params(0.8, seed=1)
    assert oracle.MQ(_GCI) is False         # seed 1 has its own cache entry
    assert oracle._pipe.calls == 2
    assert configs[0].do_sample and configs[0].temperature == 0.8
    assert (configs[0].top_k, configs[0].top_p, configs[0].repetition_penalty) == (
        OLLAMA_SAMPLING["top_k"], OLLAMA_SAMPLING["top_p"], OLLAMA_SAMPLING["repetition_penalty"],
    )


def test_3_thinking_model_answer_and_truncation_not_cached(tmp_path):
    oracle = _oracle(tmp_path, ["Let me think about whether every", "Birds are animals. </think> True"])
    oracle._engine.thinks = True
    assert oracle.MQ(_GCI) is False         # truncated: read as False, not cached
    assert oracle.MQ(_GCI) is True          # regenerated
    assert oracle.MQ(_GCI) is True          # now cached
    assert (oracle._pipe.calls, oracle.truncated) == (2, 1)

    # Stale cached cut-off reply is regenerated.
    (tmp_path / "stale").mkdir()
    stale = _oracle(tmp_path / "stale", ["Done. </think> True"])
    stale._engine.thinks = True
    messages = [{"role": "system", "content": stale._system_msg},
                {"role": "user", "content": upstream_gci_text(_GCI)}]
    stale._cache.set("stub", messages, "cut off mid-thought", {"max_new_tokens": 16, "do_sample": False})
    assert stale.MQ(_GCI) is True and stale._pipe.calls == 1


def test_4_thinking_off_reaches_template_and_keys_cache(tmp_path):
    oracle = _oracle(tmp_path, ["True", "False"])
    assert oracle.MQ(_GCI) is True
    assert oracle._pipe.kwargs == [{}]
    oracle._engine.template_kwargs = {"enable_thinking": False}
    assert oracle.MQ(_GCI) is False
    assert oracle._pipe.kwargs[1]["tokenizer_encode_kwargs"] == {"enable_thinking": False}
    assert oracle.MQ(_GCI) is False
    assert oracle._pipe.calls == 2


def test_5_model_generation_defaults_off(tmp_path):
    class Old:
        def generate(self, inputs=None, generation_config=None, use_model_defaults=None, **kwargs):
            pass

    class New:
        def generate(self, inputs=None, generation_config=None, **kwargs):
            pass

    assert model_defaults_off(Old()) == {"use_model_defaults": False}
    assert model_defaults_off(New()) == {}
    assert model_defaults_off(object()) == {}

    oracle = _oracle(tmp_path, ["True"])
    oracle._engine.generate_kwargs = model_defaults_off(Old())
    assert oracle.MQ(_GCI) is True
    assert oracle._pipe.kwargs == [{"use_model_defaults": False}]


def test_6_query_stats_and_start_run(tmp_path):
    class _Reasoner:
        def __init__(self):
            self.axioms = {_GCI}

        def __call__(self, gci):
            return False

        def reset(self, axioms):
            self.axioms = set(axioms)

    oracle = _oracle(tmp_path, ["True"], h_reasoner=_Reasoner())
    with step("saturation"):
        assert oracle.MQ(_GCI) is True
        assert oracle.MQ(_GCI) is True
    stats = oracle.query_stats[("saturation", "MQ")]
    assert (stats["asked"], stats["cached"], stats["generated"]) == (2, 1, 1)
    assert oracle.mq_by_step == {"saturation": 2}

    oracle.truncated = 1
    oracle.start_run()
    assert oracle._h_reasoner.axioms == set()
    assert (oracle.mq_count, oracle.eq_count, oracle.truncated) == (0, 0, 0)
    assert oracle.query_stats == {}


def test_7_eq_requires_pac_oracle(tmp_path):
    oracle = _oracle(tmp_path, [])
    with pytest.raises(NotImplementedError, match="PACOracle"):
        oracle.EQ(set())


def test_8_vllm_backend_and_cache_isolation(tmp_path, monkeypatch):
    calls = []

    class _FakeTok:
        pad_token_id = 0
        eos_token_id = 1

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
            text = "|".join(f"{m['role']}:{m['content']}" for m in messages)
            return [1, 2, 3] if tokenize else text

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1, 2]}

    class _FakeSamplingParams:
        def __init__(self, **kw):
            self.kw = kw

    class _FakeLLM:
        def __init__(self, model, enable_prefix_caching=False, gpu_memory_utilization=0.85,
                     max_model_len=None):
            self.model = model
            self.max_model_len = max_model_len
            self.enable_prefix_caching = enable_prefix_caching
            self._replies = ["True"]

        def get_tokenizer(self):
            return _FakeTok()

        def generate(self, prompts, sp, use_tqdm=False):
            calls.append((prompts[0], sp.kw))
            reply = self._replies.pop(0)
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text=reply)])]

    fake_vllm = types.SimpleNamespace(LLM=_FakeLLM, SamplingParams=_FakeSamplingParams)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setenv("LLM_CACHE_DB", str(tmp_path / "vllm_cache.db"))
    monkeypatch.delenv("VLLM_MAX_MODEL_LEN", raising=False)
    import utils.llm_backend as llm_backend_mod
    monkeypatch.setattr(llm_backend_mod, "_model_native_max_len", lambda name: None)

    with LLMOracle(
        model_name_or_path="stub-model",
        signature={"A", "B"},
        h_reasoner=lambda gci: False,
        max_new_tokens=32,
        seed=7,
    ) as oracle:
        assert oracle._engine.name == "vllm"
        assert oracle._engine.llm.enable_prefix_caching is True
        assert oracle.MQ(_GCI) is True
        assert oracle.MQ(_GCI) is True
        assert len(calls) == 1

    # Cache isolation: same DB under hf backend must not replay the vllm entry.
    oracle_hf = _oracle(tmp_path, ["False"], max_new_tokens=32)
    oracle_hf._model_name = "stub-model"
    oracle_hf._cache = LLMCache(enabled=True, db_path=str(tmp_path / "vllm_cache.db"))
    assert oracle_hf.MQ(_GCI) is False
    assert oracle_hf._pipe.calls == 1

    with pytest.raises(ValueError, match="backend must be one of"):
        LLMOracle("stub", {"A"}, lambda g: False, backend="invalid")


def test_9_vllm_max_model_len_safeguard(tmp_path, monkeypatch):
    monkeypatch.delenv("VLLM_MAX_MODEL_LEN", raising=False)
    d128 = tmp_path / "m128k"
    d128.mkdir()
    (d128 / "config.json").write_text(json.dumps({"max_position_embeddings": 131072}))
    assert _vllm_max_model_len(str(d128), 4096) == 16384


def test_10_system_prompt_folded_when_template_drops_it(tmp_path):
    class _Template:
        def __init__(self, system: str):
            self.system = system

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
            if self.system == "raise" and any(m["role"] == "system" for m in messages):
                raise ValueError("System role not supported")
            keep = ("system", "user") if self.system == "keep" else ("user",)
            return "".join(f"<{m['role']}>{m['content']}" for m in messages if m["role"] in keep)

    assert template_keeps_system(_Template("keep")) is True
    assert template_keeps_system(_Template("drop")) is False
    assert template_keeps_system(_Template("raise")) is False

    oracle = _oracle(tmp_path, ["True", "True"])
    assert oracle.MQ(_GCI) is True
    assert oracle._pipe.systems[0] == PAPER_SYSTEM_PROMPTS["paper-advanced"]
    oracle._engine.system_dropped = True
    assert oracle.MQ(GCI(ELConcept({"B"}), ELConcept({"A"}))) is True
    assert oracle._pipe.prompts[1] == oracle._pipe.systems[1]
    assert oracle._pipe.prompts[1].startswith(PAPER_SYSTEM_PROMPTS["paper-advanced"] + "\n\n")
