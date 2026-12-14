"""
Unit tests for the remote OpenAI-compatible API backend (``utils/llm/api_backend.py``),
config/CLI wiring, and ``LLMOracle`` integration without making network calls.
"""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

from learner.el_types import ELConcept, GCI
from learner.oracles.base import EQAnswerKind
from learner.oracles.llm_oracle import EQSettings, LLMOracle, QuerySettings
from utils.experiment import cli, config_schema
from utils.llm import api_backend
from utils.llm.api_backend import (
    APIBackend,
    APIHTTPError,
    DEFAULT_API_BASE,
    _request_json,
    list_api_models,
    resolve_api_base,
    resolve_api_key,
)
from utils.llm.llm_backend import API_BACKENDS, BACKENDS, create_backend, lower_reasoning_effort
from utils.llm.llm_cache import LLMCache

_GCI = GCI(ELConcept({"A"}), ELConcept({"B"}))


class _FakeHTTP:
    """Scripted stand-in for ``APIBackend._http_post``."""

    def __init__(self, responses: list[dict]):
        self.responses = list(responses)
        self.calls: list[tuple[str, dict, dict]] = []

    def __call__(self, url: str, headers: dict, payload: dict) -> dict:
        self.calls.append((url, dict(headers), dict(payload)))
        return self.responses.pop(0)


def test_1_resolve_base_and_key_from_env_and_dotenv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(api_backend, "_dotenv_paths", lambda: (str(tmp_path / ".env"),))
    for var in ("LLM_API_BASE", "LLM_API_KEY", "UIO_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    assert resolve_api_base() == DEFAULT_API_BASE == "https://gpt.uio.no/api/v1"
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        resolve_api_key()

    (tmp_path / ".env").write_text(
        "# comment\n"
        'export LLM_API_KEY="uio-from-dotenv"\n'
        "UIO_API_KEY='alt-key'\n"
        "LLM_API_BASE=https://gpt.uio.no/api/v1/ # trailing comment\n",
        encoding="utf-8",
    )
    assert resolve_api_base() == "https://gpt.uio.no/api/v1"
    assert resolve_api_key() == "uio-from-dotenv"
    assert resolve_api_key(api_key_env="UIO_API_KEY") == "alt-key"

    monkeypatch.setenv("LLM_API_KEY", "uio-from-env")
    assert resolve_api_key() == "uio-from-env"
    assert resolve_api_key(api_key="explicit") == "explicit"


def test_2_greedy_sampled_reasoning_and_truncation():
    http = _FakeHTTP([
        {
            "choices": [{"message": {"content": "True"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 3},
        },
        {
            "choices": [{"message": {"content": "False", "reasoning_content": "step 1"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 25, "completion_tokens": 12},
        },
        {
            "choices": [{"message": {"content": "", "reasoning_content": "still thinking"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 25, "completion_tokens": 100},
        },
    ])
    backend = APIBackend("qwen-3.8", seed=7, api_key="uio-tok", http_post=http)
    msgs = backend.build_messages("sys", "user prompt")

    r1 = backend.generate(msgs, {"max_new_tokens": 64, "do_sample": False})
    assert r1 == "True"
    assert backend.count_tokens(msgs, r1) == {"prompt_tokens": 20, "new_tokens": 3}
    url, headers, payload = http.calls[0]
    assert url == "https://gpt.uio.no/api/v1/chat/completions"
    assert headers["Authorization"] == "Bearer uio-tok"
    assert payload["max_tokens"] == 64 and payload["temperature"] == 0.0
    assert "seed" not in payload and "reasoning_effort" not in payload

    r2 = backend.generate(msgs, {"max_new_tokens": 128, "do_sample": True, "temperature": 0.9, "top_p": 0.9}, fresh=True)
    assert r2 == "<think>\nstep 1\n</think>\n\nFalse"
    assert backend.extract_answer(r2) == ("False", False)
    _, _, p2 = http.calls[1]
    assert p2["temperature"] == 0.9 and p2["top_p"] == 0.9 and isinstance(p2["seed"], int)

    r3 = backend.generate(msgs, {"max_new_tokens": 100, "do_sample": False})
    assert backend.extract_answer(r3) == ("", True)


def test_3_mixed_models_adaptive_400_and_inline_reasoning():
    seen_payloads: list[dict] = []

    def fake_http(url: str, headers: dict, payload: dict) -> dict:
        seen_payloads.append(dict(payload))
        if "max_tokens" in payload:
            raise APIHTTPError(400, url, "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens'.")
        if "temperature" in payload:
            raise APIHTTPError(400, url, "Unsupported value: 'temperature' does not support 0.7 with this model.")
        if "chat_template_kwargs" in payload:
            raise APIHTTPError(400, url, "Unrecognized request argument supplied: chat_template_kwargs")
        return {
            "choices": [{
                "message": {"content": "<|thought|>checking mammal<|/thought|>\nTrue"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 11, "completion_tokens": 9},
        }

    b = APIBackend("gemma-4", api_key="tok", template_kwargs={"enable_thinking": False}, http_post=fake_http)
    resp = b.generate([{"role": "user", "content": "hi"}], {"max_new_tokens": 64, "do_sample": True, "temperature": 0.7})
    assert resp == "<think>\nchecking mammal\n</think>\n\nTrue"
    assert b.extract_answer(resp) == ("True", False)
    assert len(seen_payloads) == 4

    # Subsequent calls remember adapted parameters -> single request
    seen_payloads.clear()
    b.generate([{"role": "user", "content": "hi"}], {"max_new_tokens": 64, "do_sample": False})
    assert len(seen_payloads) == 1
    assert "max_completion_tokens" in seen_payloads[0]
    assert "temperature" not in seen_payloads[0]
    assert "chat_template_kwargs" not in seen_payloads[0]

    # GPT-5 / o3 upfront handling + Gemma channel, Harmony, reasoning_details, hidden cutoff
    http2 = _FakeHTTP([
        {"choices": [{"message": {"content": "<|channel>thought\nstep A<channel|>False"}, "finish_reason": "stop"}]},
        {"choices": [{"message": {"content": "<|channel|>analysis<|message|>hmm<|end|><|start|>assistant<|channel|>final<|message|>True<|return|>"}, "finish_reason": "stop"}]},
        {"choices": [{"message": {"content": "True", "reasoning_details": [{"text": "part 1"}, {"summary": "part 2"}]}, "finish_reason": "stop"}]},
        {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]},
    ])
    b2 = APIBackend("gpt-5", api_key="tok", template_kwargs={"reasoning_effort": "high"}, http_post=http2)
    r_gemma = b2.generate([{"role": "user", "content": "q"}], {"max_new_tokens": 64, "do_sample": False})
    assert r_gemma == "<think>\nstep A\n</think>\n\nFalse"
    _, _, p0 = http2.calls[0]
    assert "max_completion_tokens" in p0 and "temperature" not in p0 and p0["reasoning_effort"] == "high"

    r_harm = b2.generate([{"role": "user", "content": "q"}], {"max_new_tokens": 64, "do_sample": False})
    assert b2.extract_answer(r_harm) == ("True", False) and "<think>" in r_harm

    r_det = b2.generate([{"role": "user", "content": "q"}], {"max_new_tokens": 64, "do_sample": False})
    assert r_det == "<think>\npart 1\n\npart 2\n</think>\n\nTrue"

    r_cut = b2.generate([{"role": "user", "content": "q"}], {"max_new_tokens": 64, "do_sample": False})
    assert b2.extract_answer(r_cut) == ("", True)


def test_4_http_retry_on_429_and_fail_fast_on_401(monkeypatch):
    attempts = {"n": 0}
    slept: list[float] = []

    class _FakeResp:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass
        def read(self):
            return b'{"ok": true}'

    def fake_urlopen(req, timeout=None):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise urllib.error.HTTPError(
                req.full_url, 429, "Too Many Requests", {"Retry-After": "1.5"}, io.BytesIO(b"rate limited"),
            )
        return _FakeResp()

    monkeypatch.setattr(api_backend.urllib.request, "urlopen", fake_urlopen)
    data = _request_json(
        "https://gpt.uio.no/api/v1/chat/completions",
        {"Authorization": "Bearer secret"},
        {"x": 1},
        timeout=10,
        max_retries=2,
        sleep_fn=slept.append,
    )
    assert data == {"ok": True} and attempts["n"] == 2 and slept == [1.5]

    def fail_401(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b"bad key"))

    monkeypatch.setattr(api_backend.urllib.request, "urlopen", fail_401)
    slept.clear()
    with pytest.raises(APIHTTPError, match="API HTTP 401.*bad key"):
        _request_json(
            "https://gpt.uio.no/api/v1/chat/completions",
            {"Authorization": "Bearer super-secret"},
            {"x": 1},
            timeout=10,
            max_retries=3,
            sleep_fn=slept.append,
        )
    assert slept == []


def test_5_llm_oracle_caching_isolation_and_model_listing(tmp_path):
    cache = LLMCache(enabled=True, db_path=str(tmp_path / "api_cache.db"))

    http1 = _FakeHTTP([
        {
            "choices": [{"message": {"content": "True"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 15, "completion_tokens": 2},
        },
    ])
    eng1 = APIBackend("kimi-k2.6", api_key="secret-1", http_post=http1)
    cp = eng1.cache_params(64, None)
    assert cp["backend"] == "api" and cp["api_base"] == "https://gpt.uio.no/api/v1"
    assert "secret-1" not in json.dumps(cp)
    assert "api_base" not in eng1.generation_config(cp)

    oracle1 = LLMOracle(
        "kimi-k2.6", {"A", "B"}, lambda g: False,
        settings=QuerySettings(max_new_tokens=64), engine=eng1, cache=cache,
    )
    assert oracle1.MQ(_GCI) is True
    assert oracle1.MQ(_GCI) is True  # cached
    assert len(http1.calls) == 1
    totals = next(iter(oracle1.query_stats.values()))
    assert totals["prompt_tokens"] == 15 and totals["new_tokens"] == 2 and totals["cached"] == 1

    # Different api_base must not collide in cache
    http2 = _FakeHTTP([
        {
            "choices": [{"message": {"content": "False"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 15, "completion_tokens": 2},
        },
    ])
    eng2 = APIBackend("kimi-k2.6", api_base="https://other.example/api/v1", api_key="secret-2", http_post=http2)
    oracle2 = LLMOracle(
        "kimi-k2.6", {"A", "B"}, lambda g: False,
        settings=QuerySettings(max_new_tokens=64), engine=eng2, cache=cache,
    )
    assert oracle2.MQ(_GCI) is False and len(http2.calls) == 1
    cache.close()

    # list_api_models
    seen: list[tuple[str, dict]] = []

    def fake_get(url: str, headers: dict) -> dict:
        seen.append((url, dict(headers)))
        return {"data": [{"id": "qwen-3.8"}, {"id": "gemma-4"}, {"id": "kimi-k2.6"}, {"id": "glm-5.3"}]}

    models = list_api_models(api_key="uio-key", http_get=fake_get)
    assert models == ["gemma-4", "glm-5.3", "kimi-k2.6", "qwen-3.8"]
    assert seen[0] == ("https://gpt.uio.no/api/v1/models", {"Authorization": "Bearer uio-key"})


def test_6_config_schema_cli_and_create_backend(tmp_path, monkeypatch):
    assert API_BACKENDS == ("api",)
    assert BACKENDS == ("vllm", "hf", "api")
    monkeypatch.setenv("UIO_API_KEY", "uio-secret")

    backend = create_backend("api", "glm-5.3", max_new_tokens=1024, api_key_env="UIO_API_KEY")
    assert isinstance(backend, APIBackend)
    assert backend.api_base == "https://gpt.uio.no/api/v1"

    cfg = {
        "model": "qwen-3.8",
        "ontologies": ["animals"],
        "seeds": [0],
        "oracle": {
            "kind": "signature",
            "backend": "api",
            "api_base": "https://gpt.uio.no/api/v1",
            "api_key_env": "UIO_API_KEY",
        },
    }
    cfg_path = tmp_path / "api_run.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    loaded = config_schema.load(str(cfg_path))
    argv = config_schema.to_argv(loaded)
    assert "--backend" in argv and argv[argv.index("--backend") + 1] == "api"
    assert "--api-base" in argv and argv[argv.index("--api-base") + 1] == "https://gpt.uio.no/api/v1"
    assert "--api-key-env" in argv and argv[argv.index("--api-key-env") + 1] == "UIO_API_KEY"

    args = cli.parse_args(cli.build_parser(), ["--config", str(cfg_path)])
    assert args.backend == "api" and args.model == "qwen-3.8"
    meta = cli.build_run_meta(args)
    assert meta["model"] == "qwen-3.8"
    assert meta["api_base"] == "https://gpt.uio.no/api/v1"
    assert "uio-secret" not in json.dumps(meta)


def test_7_truncation_steps_down_reasoning_effort_in_eq_and_mq(tmp_path):
    assert lower_reasoning_effort("high") == "medium"
    assert lower_reasoning_effort("medium") == "low"
    assert lower_reasoning_effort(None) == "low"
    assert lower_reasoning_effort("low") is None

    # 1) EQ starting at high: truncated -> medium -> truncated -> low -> succeeds; next EQ resets to high
    http_eq = _FakeHTTP([
        {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]},            # EQ1 att1 (high) -> trunc
        {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]},            # EQ1 att2 (medium) -> trunc
        {"choices": [{"message": {"content": "A SubClassOf B"}, "finish_reason": "stop"}]}, # EQ1 att3 (low) -> ok
        {"choices": [{"message": {"content": "True"}, "finish_reason": "stop"}]},           # MQ check (high)
        {"choices": [{"message": {"content": "none"}, "finish_reason": "stop"}]},           # EQ2 att1 (resets to high)
    ])
    eng = APIBackend("gpt-5", api_key="tok", template_kwargs={"reasoning_effort": "high"}, http_post=http_eq)
    cache = LLMCache(enabled=True, db_path=str(tmp_path / "eq_stepdown.db"))
    oracle = LLMOracle(
        "gpt-5", {"A", "B"}, lambda g: False,
        settings=QuerySettings(max_new_tokens=64, eq=EQSettings(attempts=5, none=True)),
        engine=eng, cache=cache,
    )
    ans1 = oracle.EQ(set())
    assert ans1.kind == EQAnswerKind.COUNTEREXAMPLE and ans1.counterexample == _GCI
    assert oracle.truncated == 2
    assert [c[2].get("reasoning_effort") for c in http_eq.calls[:4]] == ["high", "medium", "low", "high"]
    ans2 = oracle.EQ({_GCI})
    assert ans2.kind == EQAnswerKind.COMPLETE and ans2.counterexample is None
    assert http_eq.calls[4][2].get("reasoning_effort") == "high"  # reset for the new EQ
    cache.close()

    # 2) MQ starting at default (None): truncated -> retries immediately at low and returns True
    http_mq = _FakeHTTP([
        {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]},
        {"choices": [{"message": {"content": "True"}, "finish_reason": "stop"}]},
    ])
    eng_mq = APIBackend("gpt-5", api_key="tok", http_post=http_mq)
    cache_mq = LLMCache(enabled=True, db_path=str(tmp_path / "mq_stepdown.db"))
    oracle_mq = LLMOracle(
        "gpt-5", {"A", "B"}, lambda g: False,
        settings=QuerySettings(max_new_tokens=64), engine=eng_mq, cache=cache_mq,
    )
    assert oracle_mq.MQ(_GCI) is True
    assert oracle_mq.truncated == 1
    assert "reasoning_effort" not in http_mq.calls[0][2]
    assert http_mq.calls[1][2].get("reasoning_effort") == "low"
    cache_mq.close()

    # 3) Gateway model that rejects dynamically added reasoning_effort adapts cleanly on HTTP 400
    seen: list[dict] = []

    def fake_reject(url: str, headers: dict, payload: dict) -> dict:
        seen.append(dict(payload))
        if "reasoning_effort" in payload:
            raise APIHTTPError(400, url, "Unrecognized request argument: reasoning_effort")
        if len(seen) == 1:
            return {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}
        return {"choices": [{"message": {"content": "True"}, "finish_reason": "stop"}]}

    eng_no_eff = APIBackend("plain-model", api_key="tok", http_post=fake_reject)
    cache_no = LLMCache(enabled=True, db_path=str(tmp_path / "no_eff.db"))
    oracle_no = LLMOracle(
        "plain-model", {"A", "B"}, lambda g: False,
        settings=QuerySettings(max_new_tokens=64), engine=eng_no_eff, cache=cache_no,
    )
    assert oracle_no.MQ(_GCI) is True
    assert eng_no_eff.supports_reasoning_effort is False
    cache_no.close()
