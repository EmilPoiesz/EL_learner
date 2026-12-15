"""
LLMOracle: an Oracle whose membership and equivalence queries are answered by
a language model (local vLLM / HuggingFace or remote OpenAI-compatible HTTP API
via ``utils/llm/llm_backend.py``), with H-entailment delegated to
``ELKReasoner`` (ELK).

Reading order: ``LLMOracle`` (init, MQ, EQ, cleanup) first, followed by its
configuration dataclasses (``MQSettings``, ``EQSettings``, ``QuerySettings``)
and internal ``_EQView``.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Optional, TypeVar

from learner.el_types import (
    ELConcept, GCI, conjoin, gci_implies, rhs_conjuncts,
    subsumed_without_axioms,
)
from learner.el_o_essentials import desaturate
from learner.oracles.base import Oracle, OracleError, current_step
from learner.prompts import llm_prompts as prompts
from learner.prompts.counterexample_parser import parse_counterexample
from learner.prompts.llm_prompts import CHECK_DOMAINS, EQ_SYSTEM_PROMPT
from utils.el.el_syntax import gci_names, gci_to_manchester
from utils.llm.llm_backend import (
    BACKENDS, LLMBackend, create_backend, lower_reasoning_effort, sampling_params,
)
from utils.llm.llm_cache import LLMCache
from utils.reasoning.elk_reasoner import ELKReasoner

logger = logging.getLogger(__name__)

T = TypeVar("T")

EQ_MIN_NEW_TOKENS = 128
QUERY_STATS = ("asked", "cached", "generated", "prompt_tokens", "new_tokens", "seconds")


def _trivial(gci: GCI) -> bool:
    """Whether *gci* holds tautologically regardless of H."""
    return subsumed_without_axioms(gci.lhs, gci.rhs)


def query_kind(label: str) -> str:
    """Normalize a query log label by stripping domain-note suffixes, e.g.
    ``'MQ (check, names domain)'`` -> ``'MQ (check)'`` and ``'MQ (names domain)'`` -> ``'MQ'``."""
    stripped = re.sub(r",[^()]*\)$", ")", label)
    return re.sub(r"\s*\([^()]*domain\)$", "", stripped)


# ------------------------------------------------------------------
# LLMOracle
# ------------------------------------------------------------------

class LLMOracle(Oracle):
    """Oracle backed by a local or remote API language model for O-entailment (MQ/EQ)
    and ELK for H-entailment."""

    def __init__(
        self,
        model_name_or_path: str,
        signature: set[str],
        h_reasoner: ELKReasoner,
        *,
        roles: set[str] | None = None,
        settings: QuerySettings | None = None,
        device: str | int = "cpu",
        backend: str = "vllm",
        thinking: bool = True,
        reasoning_effort: str | None = None,
        api_base: str | None = None,
        api_key: str | None = None,
        api_key_env: str | None = None,
        engine: LLMBackend | None = None,
        cache: LLMCache | None = None,
        verbose: bool = False,
    ):
        super().__init__()
        if engine is None and backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}")
        cfg = QuerySettings() if settings is None else settings

        self._sig = set(signature)
        self._roles = set(roles or ())
        self._mq = cfg.mq
        self._eq = cfg.eq
        self._max_new_tokens = cfg.max_new_tokens
        self._seed = cfg.seed
        self._sampling = sampling_params(cfg.temperature, cfg.seed)
        self._repair_sampling = sampling_params(cfg.mq.repair_temperature, cfg.seed)
        self._h_reasoner = h_reasoner
        self._verbose = verbose
        self._model_name = model_name_or_path
        self._eq_system_msg = EQ_SYSTEM_PROMPT
        self._init_run_state()

        self._engine = engine or create_backend(
            backend,
            model_name_or_path,
            max_new_tokens=cfg.max_new_tokens,
            eq_max_new_tokens=cfg.eq.max_new_tokens,
            device=device,
            seed=cfg.seed,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            seeded=bool(self._sampling or cfg.eq.temperature > 0),
            api_base=api_base,
            api_key=api_key,
            api_key_env=api_key_env,
        )
        self._cache = cache if cache is not None else LLMCache(
            enabled=os.getenv("LLM_CACHE_ENABLED", "1") != "0",
            db_path=os.getenv("LLM_CACHE_DB", "llm_cache.db"),
            store_prompts=os.getenv("LLM_CACHE_STORE_PROMPTS", "0") == "1",
        )
        self._loaded_at = time.monotonic()

    # ------------------------------------------------------------------
    # Oracle properties and H-entailment
    # ------------------------------------------------------------------

    @property
    def signature(self) -> set[str]:
        return self._sig

    @property
    def h_reasoner(self) -> ELKReasoner:
        return self._h_reasoner

    def _init_run_state(self) -> None:
        """Initialise (or reset) per-run counters, feedback memory, and query telemetry."""
        self.truncated = 0
        self.eq_outcomes: Counter = Counter()
        self.eq_proposals: list[dict] = []
        self.query_stats: dict = {}
        self._rejected: tuple[str, ...] = ()
        self._clear_failed_eq()
        self._accepted = 0
        self._mask_accepted = 0

    def start_run(self) -> None:
        """Reset per-run state while keeping the loaded model, RNG state, and answer cache
        (H and its reasoner start afresh with the learner's ``Hypothesis``)."""
        super().start_run()
        self._init_run_state()

    def _clear_failed_eq(self) -> None:
        """Forget failed-EQ carry-over once an EQ makes progress or ends cleanly."""
        self._failed, self._failed_eqs = (), 0

    def _MQ_without_H(self, gci: GCI) -> bool:
        """Ask *gci* on its own, without the H layer (no yes for what H entails, no
        desaturation against H): the repair step's question, sampled afresh at the
        repair temperature when one is set."""
        sampling = self._repair_sampling
        return self._ask_mq(
            gci, label=self._mq_label("repair"), use_H=False,
            sampling=sampling, fresh=sampling is not None,
        )

    # ------------------------------------------------------------------
    # LLM query & caching
    # ------------------------------------------------------------------

    def _query(self, prompt: str, parse: Callable[[str], T], label: str = "QUERY",
               axiom: str | None = None, system: str | None = None,
               max_new_tokens: int | None = None, sampling: dict | None = None,
               fresh: bool = False, update_cache: bool = False,
               reasoning_effort: str | None = None) -> T:
        """Query the backend, parse the response, and cache only parseable non-truncated replies."""
        engine = self._engine
        shown = prompt + (f"\n[AXIOM]\n{axiom}" if axiom else "")
        system_text = prompts.MQ_SYSTEM_PROMPT if system is None else system
        messages = engine.build_messages(system_text, prompt)
        budget = max_new_tokens or self._max_new_tokens
        sampling_cfg = sampling or self._sampling
        params = (
            engine.cache_params(budget, sampling_cfg, reasoning_effort=reasoning_effort)
            if reasoning_effort is not None
            else engine.cache_params(budget, sampling_cfg)
        )
        kind = (current_step(), query_kind(label))

        cached = None if fresh else self._cache.get(self._model_name, messages, params)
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
        gen_kwargs: dict = {"fresh": fresh}
        if reasoning_effort is not None:
            gen_kwargs["reasoning_effort"] = reasoning_effort
        start = time.perf_counter()
        response = engine.generate(messages, config, **gen_kwargs)
        seconds = time.perf_counter() - start
        self._record(kind, asked=1, generated=1, seconds=seconds, **engine.count_tokens(messages, response))
        self._print_query(label, shown, response)

        answer, cut_off = engine.extract_answer(response)
        if cut_off:
            self.truncated += 1
            if self._verbose:
                print("[TRUNCATED: no </think>, read as no answer]")
        result = parse(answer)

        if (not fresh or update_cache) and not cut_off:
            self._cache.set(self._model_name, messages, response, params)
        return result

    def _print_query(self, label: str, shown: str, response: str, *, cached: bool = False) -> None:
        if self._verbose:
            suffix = " (CACHED)" if cached else ""
            print(f"\n--- {label}{suffix} ---")
            print("[PROMPT]\n" + shown)
            print("[RESPONSE]\n" + response)

    def _record(self, kind: tuple[str, str], **counts) -> None:
        stats = self.query_stats.setdefault(kind, dict.fromkeys(QUERY_STATS, 0))
        for key, value in counts.items():
            stats[key] += value

    def _parse_counterexample(
        self, response: str, *, scope: set[str] | None = None, allow_none: bool = False,
    ) -> Optional[GCI]:
        """Parse an in-scope Manchester counterexample GCI (or ``None`` on ``"none"``)."""
        return parse_counterexample(
            response, self._sig if scope is None else scope, self._roles, allow_none=allow_none,
        )

    # ------------------------------------------------------------------
    # Membership queries
    # ------------------------------------------------------------------

    def _mq_label(self, kind: str | None = None) -> str:
        parts = [kind] if kind else []
        if self._mq.check_domain != "off":
            parts.append(f"{self._mq.check_domain} domain")
        return f"MQ ({', '.join(parts)})" if parts else "MQ"

    def _MQ(self, gci: GCI) -> bool:
        return self._ask_mq(gci, label=self._mq_label())

    def _ask_mq(self, gci: GCI, *, label: str, use_H: bool = True,
                sampling: dict | None = None, fresh: bool = False,
                update_cache: bool = False,
                check_refuted: bool = True,
                checked_parts: list[GCI] | None = None) -> bool:
        """Natural-language membership query with H-entailment short-circuit, desaturation,
        and right-hand conjunct splitting."""
        if not use_H:
            lhs, rhs = gci.lhs, gci.rhs
        else:
            if self._h_reasoner(gci):
                return True
            unknown = [c for c in rhs_conjuncts(gci.rhs) if not self._h_reasoner(GCI(gci.lhs, c))]
            rhs = conjoin(unknown)
            lhs = desaturate(gci.lhs, lambda c, old=gci.lhs: self._h_reasoner(GCI(c, old)))
            rhs = desaturate(rhs, lambda c, old=rhs: self._h_reasoner(GCI(c, old)))
        system = prompts.mq_system_prompt(self._mq.check_domain, self._sig, self._roles)
        gci_refuted = not check_refuted and self.is_refuted(gci)
        for conjunct in rhs_conjuncts(rhs):
            part = GCI(lhs, conjunct)
            # Re-check after desaturation: a more general lhs strengthens part, so it
            # can imply a refuted statement even when the original gci did not.
            part_refuted = self.is_refuted(part)
            if check_refuted and part_refuted:
                return False
            mq_effort: str | None = self._engine.template_kwargs.get("reasoning_effort")
            effort_override: str | None = None
            while True:
                prev_truncated = self.truncated
                answer = self._query(
                    prompts.mq_prompt(part),
                    parse=prompts.is_true,
                    label=label,
                    axiom=gci_to_manchester(part),
                    system=system,
                    sampling=sampling,
                    fresh=fresh or (not check_refuted and (part_refuted or gci_refuted)),
                    update_cache=update_cache,
                    reasoning_effort=effort_override,
                )
                if self.truncated > prev_truncated and self._engine.supports_reasoning_effort:
                    next_effort = lower_reasoning_effort(mq_effort)
                    if next_effort is not None:
                        mq_effort = effort_override = next_effort
                        if self._verbose:
                            print(f"[TRUNCATED {label}: retrying with reasoning_effort={next_effort}]")
                        continue
                break
            if not answer:
                return False
            if checked_parts is not None:
                checked_parts.append(part)
        return True

    def _check_counterexample(self, gci: GCI) -> bool:
        """Verify a proposed counterexample with a fresh natural-language MQ.

        Always bypasses the MQ cache so an explicit EQ proposal is never rejected by a
        stale cached ``False`` from earlier saturation, and updates the cache with the
        fresh answer so subsequent learning MQs stay consistent.  With
        ``eq.override_refuted``, also asks even when a proposal implies a refuted
        statement in R and releases those refutations from R on confirmation.
        """
        self.count_mq()
        if not self._eq.override_refuted:
            if self.is_refuted(gci):
                return False
            return self._ask_mq(gci, label=self._mq_label("check"), fresh=True, update_cache=True)
        parts: list[GCI] = []
        if not self._ask_mq(
            gci, label=self._mq_label("check"), fresh=True, update_cache=True,
            check_refuted=False, checked_parts=parts,
        ):
            return False
        released = self.release_refuted(gci)
        for part in parts:
            released.extend(self.release_refuted(part))
        if released:
            self._eq_log(
                f"confirmed proposal {gci} overrides refuted {[str(r) for r in released]} (released from R)"
            )
        return True

    # ------------------------------------------------------------------
    # Equivalence queries
    # ------------------------------------------------------------------

    def _EQ(self, hypothesis: set[GCI]) -> Optional[GCI]:
        """Equivalence query: return a verified counterexample GCI, or ``None`` if H is complete."""
        self._eq_log(f"started {time.strftime('%Y-%m-%d %H:%M:%S')}, "
                     f"{time.monotonic() - self._loaded_at:.0f} s after the model was loaded, |H| = {len(hypothesis)}")
        view = self._build_eq_view(hypothesis)
        attempt_reasons: list[str] = []   # retry feedback within this EQ
        carry_on_failure: list[str] = []  # carried to the next EQ only if every attempt fails
        eq_effort: str | None = self._engine.template_kwargs.get("reasoning_effort")
        effort_override: str | None = None

        for attempt in range(1, self._eq.attempts + 1):
            feedback = view.earlier + [
                prompts.unusable_feedback(r, n) for r, n in Counter(attempt_reasons).items()
            ]
            prev_truncated = self.truncated
            try:
                proposal = self._propose_counterexample(view, feedback, reasoning_effort=effort_override)
            except ValueError as exc:
                reason = self._explained(str(exc), prompts.explain_unusable(exc, allow_none=view.allow_none))
                attempt_reasons.append(reason)
                carry_on_failure.append(reason)
                self._outcome("unusable")
                self._eq_log(f"attempt {attempt}: unusable, {exc}")
                if self.truncated > prev_truncated and self._engine.supports_reasoning_effort:
                    next_effort = lower_reasoning_effort(eq_effort)
                    if next_effort is not None:
                        eq_effort = effort_override = next_effort
                        self._eq_log(
                            f"attempt {attempt}: truncated; stepping down reasoning_effort -> {next_effort}"
                        )
                continue

            if proposal is None:
                self._outcome("none")
                self._eq_log(f"attempt {attempt}: none, the model names no counterexample: H is complete")
                self._clear_failed_eq()
                return None

            if self._h_reasoner(proposal):
                reason = self._handle_follows_from_H(proposal, attempt, view.shown)
                if reason is None:
                    return None
                attempt_reasons.append(reason)
                carry_on_failure.append(reason)
                continue

            if self._check_counterexample(proposal):
                return self._accept_counterexample(proposal, attempt, masked=bool(view.masked))

            reason = self._handle_rejected(proposal, attempt)
            attempt_reasons.append(reason)
            if not self._eq.memory:
                carry_on_failure.append(reason)

        self._eq_log(f"no usable counterexample in {self._eq.attempts} attempts")
        self._failed += tuple(r for r in dict.fromkeys(carry_on_failure) if r not in self._failed)
        self._failed_eqs += 1
        raise OracleError(
            f"no usable counterexample in {self._eq.attempts} attempts: " + "; ".join(attempt_reasons)
        )

    def _masked(self, hypothesis: set[GCI]) -> set[str] | None:
        """Return concepts to hide during the initial masked phase, or None outside it."""
        if not self._eq.mask or not self._accepted or self._mask_accepted >= self._eq.mask:
            return None
        masked = {name for gci in hypothesis for name in gci_names(GCI(gci.lhs, ELConcept()))[0]}
        return masked if masked and self._sig - masked else None

    def _build_eq_view(self, hypothesis: set[GCI]) -> _EQView:
        """Build the visible hypothesis, scope, and pre-filtered feedback for one EQ."""
        masked = self._masked(hypothesis)
        if masked is not None:
            self._eq_log(f"masked phase, counterexample {self._mask_accepted + 1} of {self._eq.mask}: "
                         f"H shown empty, out of scope: {', '.join(sorted(masked))}")
            shown, sig = set(), self._sig - masked
            names_in = re.compile(r"\b(" + "|".join(map(re.escape, sorted(masked))) + r")\b")
            def visible(line: str) -> bool:
                return not names_in.search(line)
        else:
            shown, sig, masked = hypothesis, self._sig, set()
            def visible(line: str) -> bool:
                return True

        earlier = [prompts.repeated_feedback(self._failed_eqs)] if self._failed_eqs else []
        earlier += [prompts.rejected_earlier_feedback(text) for text in self._rejected if visible(text)]
        earlier += [prompts.unusable_feedback(r) for r in self._failed if visible(r)]
        return _EQView(
            shown=shown,
            sig=sig,
            masked=masked,
            allow_none=self._eq.none and not masked,
            earlier=earlier,
        )

    def _propose_counterexample(
        self,
        view: _EQView,
        feedback: list[str],
        *,
        reasoning_effort: str | None = None,
    ) -> Optional[GCI]:
        """Prompt the LLM for one counterexample (or ``None`` on ``"none"``) and parse it."""
        prompt = prompts.eq_counterexample_prompt(
            view.sig, self._roles, view.shown, feedback,
            allow_none=view.allow_none, el_rules=self._eq.el_rules,
        )
        eq_budget = max(self._max_new_tokens, self._eq.max_new_tokens or 0, EQ_MIN_NEW_TOKENS)
        return self._query(
            prompt,
            parse=lambda r: self._parse_counterexample(r, scope=view.sig, allow_none=view.allow_none),
            label="EQ (counterexample)",
            system=self._eq_system_msg,
            max_new_tokens=eq_budget,
            sampling=sampling_params(self._eq.temperature, self._seed),
            reasoning_effort=reasoning_effort,
        )

    def _find_justification(self, hypothesis: set[GCI], proposal: GCI) -> tuple[GCI, ...]:
        """Minimal subset of *hypothesis* entailing *proposal* (single axiom first, else deletion)."""
        if not hypothesis or _trivial(proposal):
            return ()
        ordered = sorted(hypothesis, key=str)
        for h in ordered:
            if gci_implies(h, proposal):
                return (h,)
        reset = getattr(self._h_reasoner, "reset", None)
        if not callable(reset):
            return ()
        try:
            reset(set())
            if self._h_reasoner(proposal):
                return ()
            J = list(ordered)
            for h in ordered:
                rest = [x for x in J if x != h]
                reset(rest)
                if self._h_reasoner(proposal):
                    J = rest
            return tuple(J)
        finally:
            reset(hypothesis)

    def _handle_follows_from_H(self, proposal: GCI, attempt: int,
                               shown_hypothesis: set[GCI] = set()) -> Optional[str]:
        """Log an H-entailed proposal, trigger mid-EQ repair if enabled, and return retry text
        (or ``None`` if repair changed H and this EQ should end cleanly)."""
        self._outcome("follows from H")
        self._eq_log(f"attempt {attempt}: {proposal} already follows from H")
        repair = self.repair_proposal(proposal)
        if repair is not None:
            if repair.changed:
                self._outcome("repaired H")
                self._eq_log(f"attempt {attempt}: repair exit: {repair.exit}; this EQ ends")
                self._clear_failed_eq()
                return None
            self._eq_log(f"attempt {attempt}: repair exit: {repair.exit}; the attempts go on")
        because: tuple[GCI, ...] = ()
        if self._eq.explain and shown_hypothesis and not _trivial(proposal):
            if repair is not None and repair.culprits:
                because = tuple(g for g in repair.culprits if g in shown_hypothesis)
            else:
                because = self._find_justification(shown_hypothesis, proposal)
        return self._explained(
            f"'{gci_to_manchester(proposal)}' already follows from H",
            prompts.explain_follows(_trivial(proposal), because=because),
        )

    def _accept_counterexample(self, proposal: GCI, attempt: int, *, masked: bool) -> GCI:
        """Record an accepted counterexample and update masked/accepted counters."""
        self._record_proposal(proposal, "accepted", attempt=attempt)
        self._eq_log(f"attempt {attempt}: counterexample {proposal}")
        self._clear_failed_eq()
        if masked:
            self._mask_accepted += 1
        self._accepted += 1
        return proposal

    def _handle_rejected(self, proposal: GCI, attempt: int) -> str:
        """Record a proposal rejected by the model's own MQ and return retry text."""
        rendered = gci_to_manchester(proposal)
        reason = self._explained(
            f"asked whether '{rendered}' is true in O, you answered no",
            prompts.explain_rejected(),
        )
        if self._eq.memory and rendered not in self._rejected:
            self._rejected += (rendered,)
        self._record_proposal(proposal, "rejected", attempt=attempt)
        self._eq_log(f"attempt {attempt}: {proposal} rejected by the model's own MQ")
        return reason

    def _explained(self, reason: str, explanation: str) -> str:
        if not self._eq.explain or not explanation:
            return reason
        return f"{reason}. {explanation.rstrip('.')}"

    def _outcome(self, kind: str) -> None:
        self.eq_outcomes[kind] += 1

    def _record_proposal(self, gci: GCI, decision: str, attempt: int | None = None) -> None:
        """Record an unlabelled proposal outcome (labelled post-learning against O)."""
        self._outcome(decision)
        rec: dict = {"eq": self.eq_count, "gci": str(gci), "decision": decision}
        if attempt is not None:
            rec["attempt"] = attempt
        self.eq_proposals.append(rec)

    def _eq_log(self, outcome: str) -> None:
        if self._verbose:
            print(f"\n[EQ {self.eq_count}] {outcome}")

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release resources owned by this oracle (backend engine and cache).
        The caller owns the lifecycle of any borrowed ``h_reasoner``."""
        if self._engine is not None:
            self._engine.close()
        try:
            self._cache.close()
        except Exception:
            logger.debug("Error closing cache", exc_info=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


# ------------------------------------------------------------------
# Query configuration and internal EQ view
# ------------------------------------------------------------------

@dataclass(frozen=True)
class MQSettings:
    """Configuration for how ``LLMOracle`` asks membership queries.

    Attributes
    ----------
    check_domain : str
        Optional domain-vocabulary note in the MQ system prompt (``"off"`` or ``"names"``).
    repair_temperature : float
        Sampling temperature for fresh uncached repair MQs (0 replays the normal cache).
    """

    check_domain: str = "off"
    repair_temperature: float = 0.0

    def __post_init__(self):
        if self.check_domain not in CHECK_DOMAINS:
            raise ValueError(f"check_domain must be one of {CHECK_DOMAINS}, not {self.check_domain!r}")
        if self.repair_temperature < 0:
            raise ValueError(f"repair_temperature must be at least 0, not {self.repair_temperature}")

    def describe(self) -> str:
        """Human-readable summary of MQ settings for run headers."""
        domain = f", {self.check_domain} domain" if self.check_domain != "off" else ""
        return f"natural language{domain}"


@dataclass(frozen=True)
class EQSettings:
    """Configuration for how ``LLMOracle`` conducts equivalence queries.

    Attributes
    ----------
    memory : bool
        Include counterexamples rejected in earlier EQs in subsequent EQ prompts.
    explain : bool
        Add corrective guidance to retry lines explaining how to fix failed answers.
    el_rules : bool
        State the EL grammar restrictions (``SubClassOf`` / ``and`` / ``some`` only)
        upfront in the counterexample prompt.
    mask : int
        Number of accepted counterexamples in the initial masked phase (0 disables it).
    none : bool
        Allow the one-word answer ``"none"`` in the counterexample prompt to end learning.
    temperature : float
        Sampling temperature for counterexample prompts only (0 inherits oracle temperature).
    attempts : int
        Maximum counterexample attempts per EQ.
    max_new_tokens : int or None
        Minimum generation token budget for counterexample prompts (effective budget is
        ``max(settings.max_new_tokens, eq.max_new_tokens or 0, EQ_MIN_NEW_TOKENS)`` so
        raising ``oracle.max_new_tokens`` automatically propagates to EQs).
    override_refuted : bool
        When True, the EQ check asks the model even if a proposal implies a refuted
        statement in R; if confirmed, those refutations are released from R.
    """

    memory: bool = False
    explain: bool = False
    el_rules: bool = False
    mask: int = 0
    none: bool = True
    temperature: float = 0.0
    attempts: int = 3
    max_new_tokens: int | None = None
    override_refuted: bool = False

    def __post_init__(self):
        if self.mask < 0:
            raise ValueError(f"mask must be at least 0, not {self.mask}")
        if self.attempts < 1:
            raise ValueError(f"attempts must be at least 1, not {self.attempts}")
        if self.temperature < 0:
            raise ValueError(f"temperature must be at least 0, not {self.temperature}")
        if self.max_new_tokens is not None and self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, not {self.max_new_tokens}")

    def describe(self, seed: int = 0) -> str:
        """Human-readable summary of non-default settings for run headers."""
        parts = ["counterexample"]
        if self.memory:
            parts.append("rejections remembered across EQs")
        if self.explain:
            parts.append("failed answers explained")
        if self.el_rules:
            parts.append("EL syntax rules stated")
        if self.mask:
            parts.append(f"masked phase of {self.mask} counterexamples after the first")
        if not self.none:
            parts.append("'none' disabled")
        if self.temperature > 0:
            parts.append(f"counterexamples sampled at temperature {self.temperature}, seed {seed}")
        if self.attempts != 3:
            parts.append(f"{self.attempts} attempts per EQ")
        if self.max_new_tokens:
            parts.append(f"{self.max_new_tokens} tokens per counterexample")
        if self.override_refuted:
            parts.append("EQ check can override and release refuted statements")
        return ", ".join(parts)


@dataclass(frozen=True)
class QuerySettings:
    """Bundled query configuration for ``LLMOracle`` (shared generation defaults + MQ/EQ)."""

    mq: MQSettings = MQSettings()
    eq: EQSettings = EQSettings()
    temperature: float = 0.0
    max_new_tokens: int = 1024
    seed: int = 0

    def __post_init__(self):
        if self.temperature < 0:
            raise ValueError(f"temperature must be at least 0, not {self.temperature}")
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, not {self.max_new_tokens}")


@dataclass(frozen=True)
class _EQView:
    """What the model sees during one equivalence query.

    Outside the masked phase this is the full hypothesis *H*, full signature, and
    all earlier feedback.  During the masked phase, *H* is shown empty, concepts
    already covered on the left of *H* are hidden from scope, ``"none"`` is
    withheld, and earlier feedback mentioning hidden concepts is filtered out.
    """

    shown: set[GCI]
    sig: set[str]
    masked: set[str]
    allow_none: bool
    earlier: list[str]
