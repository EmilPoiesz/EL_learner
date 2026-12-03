"""
Cached, instrumented LLM query client over ``LLMBackend`` and ``LLMCache``.

Handles prompt/cache key lookup, truncated-reasoning detection and regeneration,
latency and token-count telemetry (``query_stats``), verbose transcript logging,
and backend/cache lifecycle — keeping pure LLM I/O separate from ``LLMOracle``'s
MQ and EQ logic.
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Callable, TypeVar

from utils.llm.cache.cache import LLMCache
from utils.llm.llm_backend import LLMBackend

logger = logging.getLogger(__name__)

T = TypeVar("T")

QUERY_STATS = ("asked", "cached", "generated", "prompt_tokens", "new_tokens", "seconds")


def query_kind(label: str) -> str:
    """Normalize a query log label by stripping domain-note suffixes, e.g.
    ``'MQ (check, names domain)'`` -> ``'MQ (check)'`` and ``'MQ (names domain)'`` -> ``'MQ'``."""
    stripped = re.sub(r",[^()]*\)$", ")", label)
    return re.sub(r"\s*\([^()]*domain\)$", "", stripped)


def default_cache() -> LLMCache:
    """Build an ``LLMCache`` configured from ``LLM_CACHE_*`` environment variables."""
    return LLMCache(
        enabled=os.getenv("LLM_CACHE_ENABLED", "1") != "0",
        db_path=os.getenv("LLM_CACHE_DB", "llm_cache.db"),
        store_prompts=os.getenv("LLM_CACHE_STORE_PROMPTS", "0") == "1",
    )


class LLMQueryClient:
    """Cached LLM query runner with truncation handling and per-step telemetry."""

    def __init__(
        self,
        model_name: str,
        engine: LLMBackend,
        *,
        cache: LLMCache | None = None,
        step_provider: Callable[[], str] = lambda: "other",
        verbose: bool = False,
    ) -> None:
        self.model_name = model_name
        self.engine = engine
        self.cache = cache if cache is not None else default_cache()
        self._step_provider = step_provider
        self.verbose = verbose
        self.truncated: int = 0
        self.query_stats: dict[tuple[str, str], dict] = {}

    def reset_stats(self) -> None:
        """Reset per-run truncation and query telemetry counters."""
        self.truncated = 0
        self.query_stats = {}

    def query(
        self,
        prompt: str,
        parse: Callable[[str], T],
        *,
        system: str = "",
        label: str = "QUERY",
        axiom: str | None = None,
        max_new_tokens: int = 1024,
        sampling: dict | None = None,
        fresh: bool = False,
    ) -> T:
        """Query the backend, parse the response, and cache only parseable non-truncated replies."""
        engine = self.engine
        shown = prompt + (f"\n[AXIOM]\n{axiom}" if axiom else "")
        messages = engine.build_messages(system, prompt)
        params = engine.cache_params(max_new_tokens, sampling)
        kind = (self._step_provider(), query_kind(label))

        cached = None if fresh else self.cache.get(self.model_name, messages, params)
        if cached is not None and engine.is_truncated(cached):
            logger.warning("Cached %s response was cut off while reasoning; regenerating.", label)
            cached = None
        if cached is not None:
            self._print_query(label, shown, cached, cached=True)
            try:
                answer, _ = engine.extract_answer(cached)
                result = parse(answer)
                self._record(kind, asked=1, cached=1)
                return result
            except ValueError:
                logger.warning("Cached %s response does not parse; regenerating.", label)

        config = engine.generation_config(params)
        start = time.perf_counter()
        response = engine.generate(messages, config, fresh=fresh)
        seconds = time.perf_counter() - start
        self._record(kind, asked=1, generated=1, seconds=seconds, **engine.count_tokens(messages, response))
        self._print_query(label, shown, response)

        answer, cut_off = engine.extract_answer(response)
        if cut_off:
            self.truncated += 1
            if self.verbose:
                print("[TRUNCATED: no </think>, read as no answer]")
        result = parse(answer)

        if not fresh and not cut_off:
            self.cache.set(self.model_name, messages, response, params)
        return result

    def _print_query(self, label: str, shown: str, response: str, *, cached: bool = False) -> None:
        if self.verbose:
            suffix = " (CACHED)" if cached else ""
            print(f"\n--- {label}{suffix} ---")
            print("[PROMPT]\n" + shown)
            print("[RESPONSE]\n" + response)

    def _record(self, kind: tuple[str, str], **counts) -> None:
        stats = self.query_stats.setdefault(kind, dict.fromkeys(QUERY_STATS, 0))
        for key, value in counts.items():
            stats[key] += value

    def close(self) -> None:
        """Release owned backend engine and cache resources."""
        if self.engine is not None:
            self.engine.close()
        try:
            self.cache.close()
        except Exception:
            logger.debug("Error closing cache", exc_info=True)
