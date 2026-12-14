"""
Remote OpenAI-compatible HTTP API backend for ``LLMOracle`` (zero external dependencies).

Defaults to UiO's gateway (``https://gpt.uio.no/api/v1``) and reads ``LLM_API_KEY``
(or a custom ``--api-key-env``) from the environment or a local gitignored ``.env`` file.
Supports mixed models behind the gateway (OpenAI, Qwen, Kimi, GLM, Gemma, …) with
automatic reasoning-trace normalization into ``<think>…</think>``, retry/backoff, and
adaptive HTTP 400 fallback for model-specific parameters.
"""

from __future__ import annotations

import argparse
import http.client
import json
import logging
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from utils.llm.llm_backend import LLMBackend, _REPAIR_SEED_OFFSET, harmony_to_think

logger = logging.getLogger(__name__)

DEFAULT_API_BASE = "https://gpt.uio.no/api/v1"
DEFAULT_API_BASE_ENV = "LLM_API_BASE"
DEFAULT_API_KEY_ENV = "LLM_API_KEY"

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})

# OpenAI reasoning / GPT-5 models require max_completion_tokens and reject temperature != 1.
_COMPLETION_TOKENS_RE = re.compile(r"^(?:[^/]+/)?(?:o1|o3|o4|gpt-5)(?:[-.]|$)", re.I)
_NO_TEMPERATURE_RE = re.compile(r"^(?:[^/]+/)?(?:o1|o3|o4|gpt-5)(?:[-.]|$)", re.I)

_GEMMA_THOUGHT_RE = re.compile(r"<\|thought\|>(.*?)<\|/thought\|>", re.S)
_GEMMA_CHANNEL_RE = re.compile(r"<\|channel>thought\s*(.*?)<channel\|>", re.S)


# ---------------------------------------------------------------------------
# .env & config resolution
# ---------------------------------------------------------------------------

def _parse_dotenv(path: str) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines from a ``.env`` file (ignoring comments and blanks)."""
    values: dict[str, str] = {}
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return values

    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].rstrip()
        values[key] = val
    return values


def _dotenv_paths() -> tuple[str, ...]:
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cwd_env = os.path.abspath(".env")
    root_env = os.path.join(repo_root, ".env")
    return (cwd_env,) if cwd_env == root_env else (cwd_env, root_env)


def _env_or_dotenv(name: str) -> str:
    """Read *name* from ``os.environ``, falling back to ``.env`` in cwd or repo root."""
    val = os.getenv(name, "").strip()
    if val:
        return val
    for path in _dotenv_paths():
        if os.path.isfile(path):
            found = _parse_dotenv(path).get(name, "").strip()
            if found:
                return found
    return ""


def resolve_api_base(api_base: str | None = None) -> str:
    """Return the normalized base URL (explicit arg > ``LLM_API_BASE`` > default)."""
    raw = (api_base or "").strip() or _env_or_dotenv(DEFAULT_API_BASE_ENV) or DEFAULT_API_BASE
    return raw.rstrip("/")


def resolve_api_key(*, api_key: str | None = None, api_key_env: str | None = None) -> str:
    """Resolve the API key from an explicit value, environment variable, or ``.env``."""
    if api_key is not None:
        return api_key
    env_name = api_key_env or DEFAULT_API_KEY_ENV
    val = _env_or_dotenv(env_name)
    if val:
        return val
    raise RuntimeError(
        f"Missing API key: set {env_name} in your environment or in a local .env file "
        f"(or pass --api-key-env)."
    )


# ---------------------------------------------------------------------------
# HTTP JSON helper with retries
# ---------------------------------------------------------------------------

class APIHTTPError(RuntimeError):
    """Non-retryable HTTP error returned by the API (carries status & sanitized body)."""

    def __init__(self, status: int, url: str, body: str = "") -> None:
        self.status = status
        self.url = url
        self.body = body
        detail = f": {body}" if body else ""
        super().__init__(f"API HTTP {status} from {url}{detail}")


def _retry_after_seconds(headers: Any) -> float | None:
    raw = headers.get("Retry-After") if headers is not None and hasattr(headers, "get") else None
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None


def _request_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any] | None = None,
    *,
    method: str = "POST",
    timeout: float = 300.0,
    max_retries: int = 5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Send an HTTP JSON request and parse the JSON object response, retrying transient failures."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req_headers = {"Accept": "application/json", **headers}
    if body is not None:
        req_headers.setdefault("Content-Type", "application/json")

    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=req_headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"API response from {url} was not valid JSON: {exc}") from exc
            if not isinstance(data, dict):
                raise RuntimeError(f"API response from {url} was not a JSON object")
            return data
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                text = exc.read().decode("utf-8", errors="replace").strip()
                err_body = text[:500] + ("…" if len(text) > 500 else "")
            except Exception:
                pass
            if exc.code in _RETRYABLE_STATUS_CODES and attempt < max_retries:
                delay = _retry_after_seconds(exc.headers)
                if delay is None:
                    delay = min(60.0, (2.0 ** attempt) + random.uniform(0.0, 0.5))
                logger.warning(
                    "HTTP %s from %s (attempt %d/%d); retrying in %.1fs: %s",
                    exc.code, url, attempt + 1, max_retries + 1, delay, err_body,
                )
                sleep_fn(delay)
                continue
            raise APIHTTPError(exc.code, url, err_body) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as exc:
            if attempt < max_retries:
                delay = min(60.0, (2.0 ** attempt) + random.uniform(0.0, 0.5))
                logger.warning(
                    "Network error calling %s (attempt %d/%d); retrying in %.1fs: %s",
                    url, attempt + 1, max_retries + 1, delay, exc,
                )
                sleep_fn(delay)
                continue
            raise RuntimeError(f"API request to {url} failed after {max_retries + 1} attempts: {exc}") from None

    raise RuntimeError(f"API request to {url} failed")  # unreachable


# ---------------------------------------------------------------------------
# Reasoning normalization
# ---------------------------------------------------------------------------

def _wrap_reasoning(reasoning: str, answer: str, *, truncated: bool) -> str:
    """Normalize separate reasoning and answer strings into ``<think>…</think>``."""
    thought, reply = reasoning.strip(), answer.strip()
    if thought:
        if truncated and not reply:
            return f"<think>\n{thought}"
        return f"<think>\n{thought}\n</think>\n\n{reply}" if reply else f"<think>\n{thought}\n</think>"
    if truncated and not reply:
        return "<think>\n[reasoning truncated at token limit]"
    return reply


def _extract_reasoning_field(msg: dict[str, Any]) -> str:
    for key in ("reasoning_content", "reasoning"):
        val = msg.get(key)
        if isinstance(val, str) and val.strip():
            return val
    details = msg.get("reasoning_details")
    if isinstance(details, list):
        parts = [
            str(item.get("text") or item.get("summary") or "").strip()
            for item in details
            if isinstance(item, dict)
        ]
        parts = [p for p in parts if p]
        if parts:
            return "\n\n".join(parts)
    return ""


def _normalize_inline_reasoning(content: str, *, truncated: bool) -> str | None:
    if "<think>" in content:
        return content.strip()
    if "<|channel|>" in content:
        return harmony_to_think(content).strip()
    for pattern, open_tok in ((_GEMMA_THOUGHT_RE, "<|thought|>"), (_GEMMA_CHANNEL_RE, "<|channel>thought")):
        if open_tok in content:
            matches = pattern.findall(content)
            if matches:
                return _wrap_reasoning("\n\n".join(matches), pattern.sub("", content), truncated=truncated)
            return _wrap_reasoning(content.split(open_tok, 1)[1], "", truncated=True)
    return None


# ---------------------------------------------------------------------------
# APIBackend
# ---------------------------------------------------------------------------

class APIBackend(LLMBackend):
    """OpenAI-compatible remote API backend (defaulting to ``https://gpt.uio.no/api/v1``)."""

    name = "api"

    def __init__(
        self,
        model: str,
        *,
        seed: int = 0,
        template_kwargs: dict | None = None,
        api_base: str | None = None,
        api_key: str | None = None,
        api_key_env: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        http_post: Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(seed=seed, template_kwargs=template_kwargs)
        self.model = model
        self.api_base = resolve_api_base(api_base)
        self._api_key = resolve_api_key(api_key=api_key, api_key_env=api_key_env)
        self.thinking = self.template_kwargs.get("enable_thinking", True)
        self.reasoning_effort: str | None = self.template_kwargs.get("reasoning_effort")
        self.timeout = float(timeout if timeout is not None else os.getenv("LLM_API_TIMEOUT", "300"))
        self.max_retries = int(max_retries if max_retries is not None else os.getenv("LLM_API_MAX_RETRIES", "5"))
        self._http_post = http_post
        self._main_rng = random.Random(seed)
        self._repair_rng = random.Random(seed + _REPAIR_SEED_OFFSET)
        self._last_usage: dict[str, int] = {}

        # Adaptive flags: updated automatically if a model rejects an optional parameter with HTTP 400.
        self._use_max_completion_tokens = bool(_COMPLETION_TOKENS_RE.match(model))
        self._omit_temperature = bool(_NO_TEMPERATURE_RE.match(model))
        self._omit_seed = False
        self._omit_chat_template_kwargs = False
        self._omit_reasoning_effort = False

    @property
    def supports_reasoning_effort(self) -> bool:
        return not self._omit_reasoning_effort

    def _next_seed(self, *, fresh: bool) -> int:
        rng = self._repair_rng if fresh else self._main_rng
        return rng.randrange(0, 2**31 - 1)

    def _build_payload(
        self,
        messages: list[dict],
        config: dict,
        *,
        fresh: bool,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        token_key = "max_completion_tokens" if self._use_max_completion_tokens else "max_tokens"
        payload[token_key] = config["max_new_tokens"]

        if not self._omit_temperature:
            if config.get("do_sample"):
                payload["temperature"] = config["temperature"]
                if "top_p" in config:
                    payload["top_p"] = config["top_p"]
                if not self._omit_seed:
                    payload["seed"] = self._next_seed(fresh=fresh)
            else:
                payload["temperature"] = 0.0

        eff = reasoning_effort if reasoning_effort is not None else self.reasoning_effort
        if eff is not None and not self._omit_reasoning_effort:
            payload["reasoning_effort"] = eff
        if not self.thinking and not self._omit_chat_template_kwargs:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return payload

    def _adapt_from_400(self, error_text: str, payload: dict[str, Any]) -> bool:
        low = error_text.lower()
        adapted = False
        if "max_tokens" in payload and (
            "max_completion_tokens" in low
            or ("max_tokens" in low and ("unsupported" in low or "not supported" in low))
        ):
            self._use_max_completion_tokens = True
            adapted = True
        if "temperature" in payload and "temperature" in low and (
            "unsupported" in low or "not supported" in low or "does not support" in low or "only the default" in low
        ):
            self._omit_temperature = True
            adapted = True
        if "seed" in payload and "seed" in low and (
            "unsupported" in low or "not supported" in low or "extra_forbidden" in low or "unrecognized" in low
        ):
            self._omit_seed = True
            adapted = True
        if "chat_template_kwargs" in payload and "chat_template_kwargs" in low:
            self._omit_chat_template_kwargs = True
            logger.warning(
                "Endpoint %s rejected chat_template_kwargs for model %s; retrying without it.",
                self.api_base, self.model,
            )
            adapted = True
        if (
            "reasoning_effort" in payload
            and self.reasoning_effort is None  # only auto-drop if added dynamically on truncation retry
            and "reasoning_effort" in low
            and ("unsupported" in low or "not supported" in low or "unrecognized" in low or "extra_forbidden" in low)
        ):
            self._omit_reasoning_effort = True
            logger.warning(
                "Endpoint %s rejected reasoning_effort for model %s; retrying without it.",
                self.api_base, self.model,
            )
            adapted = True
        return adapted

    def generate(
        self,
        messages: list[dict],
        config: dict,
        *,
        fresh: bool = False,
        reasoning_effort: str | None = None,
    ) -> str:
        self._last_usage = {}
        url = f"{self.api_base}/chat/completions"
        headers = {"Authorization": f"Bearer {self._api_key}"}

        data: dict[str, Any] | None = None
        for _ in range(5):
            payload = self._build_payload(messages, config, fresh=fresh, reasoning_effort=reasoning_effort)
            try:
                if self._http_post is not None:
                    data = self._http_post(url, headers, payload)
                else:
                    data = _request_json(
                        url, headers, payload, timeout=self.timeout, max_retries=self.max_retries,
                    )
                break
            except APIHTTPError as exc:
                if exc.status == 400 and self._adapt_from_400(exc.body, payload):
                    continue
                raise
        assert data is not None

        usage = data.get("usage")
        if isinstance(usage, dict):
            prompt_toks = usage.get("prompt_tokens")
            comp_toks = usage.get("completion_tokens")
            if isinstance(prompt_toks, int) and isinstance(comp_toks, int):
                self._last_usage = {"prompt_tokens": prompt_toks, "new_tokens": comp_toks}

        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise RuntimeError(f"API response missing choices: {data}")
        choice = choices[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        reasoning = _extract_reasoning_field(msg)
        truncated = choice.get("finish_reason") == "length"

        if not reasoning:
            inline = _normalize_inline_reasoning(str(content), truncated=truncated)
            if inline is not None:
                return inline
        return _wrap_reasoning(reasoning, str(content), truncated=truncated)

    def cache_params(
        self,
        max_new_tokens: int,
        sampling: dict | None,
        *,
        reasoning_effort: str | None = None,
    ) -> dict:
        params = super().cache_params(max_new_tokens, sampling, reasoning_effort=reasoning_effort)
        params["api_base"] = self.api_base
        return params

    def generation_config(self, params: dict) -> dict:
        cfg = super().generation_config(params)
        cfg.pop("api_base", None)
        return cfg

    def count_tokens(self, messages: list[dict], response: str) -> dict:
        """Return server-reported token usage captured during the most recent :meth:`generate`."""
        return dict(self._last_usage)


# ---------------------------------------------------------------------------
# Model discovery helper
# ---------------------------------------------------------------------------

def list_api_models(
    *,
    api_base: str | None = None,
    api_key: str | None = None,
    api_key_env: str | None = None,
    timeout: float = 30.0,
    http_get: Callable[[str, dict[str, str]], dict[str, Any]] | None = None,
) -> list[str]:
    """Query ``GET {api_base}/models`` and return sorted model IDs."""
    base = resolve_api_base(api_base)
    key = resolve_api_key(api_key=api_key, api_key_env=api_key_env)
    url = f"{base}/models"
    headers = {"Authorization": f"Bearer {key}"}
    data = (
        http_get(url, headers)
        if http_get is not None
        else _request_json(url, headers, method="GET", timeout=timeout, max_retries=2)
    )
    items = data.get("data") or []
    return sorted(str(m["id"]) for m in items if isinstance(m, dict) and m.get("id"))


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List models exposed by the remote API endpoint.")
    parser.add_argument("--api-base", default=None, help=f"Base URL (default: {DEFAULT_API_BASE})")
    parser.add_argument("--api-key-env", default=None, help=f"API key env var (default: {DEFAULT_API_KEY_ENV})")
    args = parser.parse_args(argv)
    try:
        for model_id in list_api_models(api_base=args.api_base, api_key_env=args.api_key_env):
            print(model_id)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_cli_main())
