"""
LLMOracle: an Oracle whose membership and equivalence queries are answered by
a local language model (vLLM or HuggingFace via ``utils/llm_backend.py``), with
H-entailment delegated to ``HypothesisReasoner`` (ELK).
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
    ELConcept, GCI, existential_key, gci_implies, rhs_conjuncts,
    subsumed_without_axioms,
)
from learner.oracles.base import HRepaired, Oracle, OracleError, current_step
from learner.prompts import llm_prompts as prompts
from learner.prompts.llm_prompts import CHECK_DOMAINS, CHECK_SYSTEM_PROMPT
from learner.prompts.paper_prompts import (
    PAPER_NL_STYLES, PAPER_SYSTEM_PROMPTS, paper_is_true, upstream_gci_text,
    upstream_natural_language,
)
from utils.cache.cache import LLMCache
from utils.el_syntax import gci_names, gci_to_manchester, parse_counterexample
from utils.hypothesis_reasoner import HypothesisReasoner
from utils.llm_backend import (
    BACKENDS, HFBackend, LLMBackend, VLLMBackend, _model_native_max_len,
    _vllm_max_model_len, after_think, create_backend, model_defaults_off,
    sampling_params, template_keeps_system,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

PROMPT_STYLES = tuple(PAPER_SYSTEM_PROMPTS)
MQ_ASKED_AS = ("paper", "check")
EQ_MIN_NEW_TOKENS = 128
QUERY_STATS = ("asked", "cached", "generated", "prompt_tokens", "new_tokens", "seconds")

_subsumed = subsumed_without_axioms


def _trivial(gci: GCI) -> bool:
    """Whether *gci* holds tautologically regardless of H."""
    return _subsumed(gci.lhs, gci.rhs)


def desaturate(
    concept: ELConcept,
    holds: Callable[[ELConcept], bool],
    rebuild: Callable[[ELConcept], ELConcept] = lambda c: c,
) -> ELConcept:
    """Upstream's AxiomSimplifier.desaturate on one side of an MQ: in every node, each
    concept name is removed in turn, and stays removed if ``holds(whole concept without
    it)``, which the caller makes "H entails it equivalent to the original" (the paper's
    "concept simplification for H"). Names are tried in sorted order, as the OWL API
    orders an intersection's operands; nodes root first. ``rebuild`` puts a filler back
    into the whole concept."""
    atoms, existentials = set(concept.atoms), set(concept.existentials)
    node = lambda: ELConcept(atoms, existentials)
    for name in sorted(concept.atoms):
        atoms.discard(name)
        if not holds(rebuild(node())):
            atoms.add(name)
    for role, filler in sorted(concept.existentials, key=existential_key):
        def child_rebuild(f, role=role, filler=filler):
            return rebuild(ELConcept(atoms, (existentials - {(role, filler)}) | {(role, f)}))
        simplified = desaturate(filler, holds, child_rebuild)
        existentials = (existentials - {(role, filler)}) | {(role, simplified)}
    return node()


def query_kind(label: str) -> str:
    """Normalize a query log label, e.g. ``'MQ (check, names domain)'`` -> ``'MQ (check)'``."""
    return re.sub(r",[^()]*\)$", ")", label)


@dataclass(frozen=True)
class EQSettings:
    """Configuration for how ``LLMOracle`` conducts equivalence queries.

    Attributes
    ----------
    check_domain : str
        Optional domain-vocabulary note in the check system prompt (``"off"`` or ``"names"``).
    memory : bool
        Include counterexamples rejected in earlier EQs in subsequent EQ prompts.
    explain : bool
        Add corrective guidance to retry lines explaining how to fix failed answers.
    mask : int
        Number of accepted counterexamples in the initial masked phase (0 disables it).
    none : bool
        Allow the one-word answer ``"none"`` in the counterexample prompt to end learning.
    temperature : float
        Sampling temperature for counterexample prompts only (0 inherits oracle temperature).
    attempts : int
        Maximum counterexample attempts per EQ.
    max_new_tokens : int or None
        Generation token budget for counterexample prompts only (None uses oracle budget,
        at least ``EQ_MIN_NEW_TOKENS``).
    """

    check_domain: str = "off"
    memory: bool = False
    explain: bool = False
    mask: int = 0
    none: bool = True
    temperature: float = 0.0
    attempts: int = 3
    max_new_tokens: int | None = None

    def __post_init__(self):
        if self.check_domain not in CHECK_DOMAINS:
            raise ValueError(f"check_domain must be one of {CHECK_DOMAINS}, not {self.check_domain!r}")
        if self.mask < 0:
            raise ValueError(f"mask must be at least 0, not {self.mask}")
        if self.attempts < 1:
            raise ValueError(f"attempts must be at least 1, not {self.attempts}")
        if self.max_new_tokens is not None and self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, not {self.max_new_tokens}")

    def describe(self, seed: int = 0) -> str:
        """Human-readable summary of non-default settings for run headers."""
        parts = ["counterexample"]
        if self.check_domain != "off":
            parts.append(f"check domain {self.check_domain}")
        if self.memory:
            parts.append("rejections remembered across EQs")
        if self.explain:
            parts.append("failed answers explained")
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
        return ", ".join(parts)


class LLMOracle(Oracle):
    """Oracle backed by a local language model for O-entailment (MQ/EQ) and ELK for H-entailment."""

    _engine: LLMBackend | None = None
    truncated = 0
    _repair_sampling: dict | None = None
    _t0: float | None = None
    _failed_eqs = 0
    _mq_as_check = False
    _truth: Callable[[GCI], bool] | None = None
    eq_outcomes: Counter | None = None
    eq_proposals: list[dict] | None = None
    query_stats: dict | None = None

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
        engine: LLMBackend | None = None,
    ):
        super().__init__()
        if engine is None and backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}")
        if prompt_style not in PROMPT_STYLES:
            raise ValueError(f"prompt_style must be one of {PROMPT_STYLES}, not {prompt_style!r}")
        if mq_asked_as not in MQ_ASKED_AS:
            raise ValueError(f"mq_asked_as must be one of {MQ_ASKED_AS}, not {mq_asked_as!r}")

        self._repair_sampling = sampling_params(repair_temperature, seed)
        self._prompt_style = prompt_style
        self._mq_as_check = mq_asked_as == "check"
        self._eq = eq_settings
        self._truth = truth
        self.eq_outcomes = Counter()
        self.eq_proposals = []
        self._rejected: tuple[str, ...] = ()
        self._failed: tuple[str, ...] = ()
        self._accepted = 0
        self._mask_accepted = 0
        self._scope: set[str] | None = None
        self._h_reasoner = h_reasoner
        self._max_new_tokens = max_new_tokens
        self._seed = seed
        self._sampling = sampling_params(temperature, seed)
        self._verbose = verbose
        self._engine = engine or create_backend(
            backend,
            model_name_or_path,
            max_new_tokens=max_new_tokens,
            eq_max_new_tokens=eq_settings.max_new_tokens,
            device=device,
            seed=seed,
            thinking=thinking,
            seeded=bool(self._sampling or eq_settings.temperature > 0),
        )
        self._model_name = model_name_or_path
        self._cache = LLMCache(
            enabled=os.getenv("LLM_CACHE_ENABLED", "1") != "0",
            db_path=os.getenv("LLM_CACHE_DB", "llm_cache.db"),
            store_prompts=os.getenv("LLM_CACHE_STORE_PROMPTS", "0") == "1",
        )
        self._t0 = time.monotonic()

        if ontology_path is not None:
            from utils.owl_parser import extract_ontology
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

        with_axioms = ontology_path is not None and include_axioms
        self._system_msg = PAPER_SYSTEM_PROMPTS[prompt_style]
        if with_axioms:
            axioms = "\n".join(f"  {gci_to_manchester(g)}" for g in sorted(self._O, key=str))
            self._system_msg += f"\n\nOntology axioms:\n{axioms}"
        self._eq_system_msg = prompts.eq_system_message(self._O if with_axioms else None)

    # ------------------------------------------------------------------
    # Oracle properties and H-entailment
    # ------------------------------------------------------------------

    @property
    def axioms(self) -> set[GCI]:
        """Parsed target axioms (available only when ``ontology_path`` was provided)."""
        if self._O is None:
            raise AttributeError("axioms is only available when ontology_path was provided.")
        return self._O

    @property
    def signature(self) -> set[str]:
        return self._sig

    def make_H_MQ(self, H: set[GCI]):
        return self._h_reasoner

    def on_H_add(self, gci: GCI) -> None:
        self._h_reasoner.add(gci)

    def on_H_replace(self, H: set[GCI]) -> None:
        self._h_reasoner.reset(H)

    def start_run(self) -> None:
        """Reset per-run state while keeping the loaded model, RNG state, and answer cache."""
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
        """Clear failed-EQ carry-over after repair modifies H."""
        self._failed, self._failed_eqs = (), 0

    def direct_MQ(self, gci: GCI) -> bool:
        """Ask *gci* directly without H-entailment short-circuiting (used by repair)."""
        self.count_mq()
        if any(gci_implies(gci, n) for n in self.__dict__.get("refuted", ())):
            return False
        sampling = self._repair_sampling
        if self._mq_as_check:
            return self._check_style_MQ(gci, "MQ (repair, as check", use_H=False,
                                        sampling=sampling, fresh=sampling is not None)
        return self._paper_MQ(gci, label="MQ (repair)", use_H=False,
                              sampling=sampling, fresh=sampling is not None)

    # ------------------------------------------------------------------
    # LLM query & caching
    # ------------------------------------------------------------------

    def _query(self, prompt: str, parse: Callable[[str], T], label: str = "QUERY",
               axiom: str | None = None, system: str | None = None,
               max_new_tokens: int | None = None, sampling: dict | None = None,
               fresh: bool = False) -> T:
        """Query the backend, parse the response, and cache only parseable non-truncated replies."""
        engine = self._engine
        shown = prompt + (f"\n[AXIOM]\n{axiom}" if axiom else "")
        system_text = self._system_msg if system is None else system
        if engine.system_dropped and system_text:
            messages = [{"role": "user", "content": f"{system_text}\n\n{prompt}"}]
        else:
            messages = [
                {"role": "system", "content": system_text},
                {"role": "user", "content": prompt},
            ]
        params = {"max_new_tokens": max_new_tokens or self._max_new_tokens,
                  **(sampling or self._sampling or {"do_sample": False}),
                  **engine.template_kwargs}
        if engine.name != "hf":
            params["backend"] = engine.name

        kind = (current_step(), query_kind(label))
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

        config = {k: v for k, v in params.items() if k not in ("seed", "backend") and k not in engine.template_kwargs}
        start = time.perf_counter()
        response = engine.generate(messages, config, fresh=fresh)
        seconds = time.perf_counter() - start
        self._record(kind, asked=1, generated=1, seconds=seconds, **engine.count_tokens(messages, response))

        if self._verbose:
            print(f"\n--- {label} ---")
            print("[PROMPT]\n" + shown)
            print("[RESPONSE]\n" + response)

        answer = self._answer(response)
        if self._reasons(response) and not answer and self._verbose:
            print("[TRUNCATED: no </think>, read as no answer]")
        result = parse(answer)

        if not fresh and not self._cut_off(response):
            self._cache.set(self._model_name, messages, response, params)
        return result

    def _record(self, kind: tuple[str, str], **counts) -> None:
        if self.query_stats is None:
            self.query_stats = {}
        stats = self.query_stats.setdefault(kind, dict.fromkeys(QUERY_STATS, 0))
        for key, value in counts.items():
            stats[key] += value

    # ------------------------------------------------------------------
    # Reasoning extraction & counterexample parsing
    # ------------------------------------------------------------------

    def _reasons(self, response: str) -> bool:
        """Whether *response* contains a ``<think>`` reasoning trace."""
        return (self._engine is not None and self._engine.thinks) or response.lstrip().startswith("<think>")

    def _cut_off(self, response: str) -> bool:
        """Whether a reasoning response ran out of tokens before ``</think>``."""
        return self._reasons(response) and "</think>" not in response

    def _answer(self, response: str) -> str:
        """Return the final answer text (stripping ``<think>...</think>``; ``""`` if truncated)."""
        if not self._reasons(response):
            return response
        if self._cut_off(response):
            self.truncated += 1
            return ""
        return after_think(response).strip()

    def _parse_counterexample(self, response: str, *, allow_none: bool = False) -> Optional[GCI]:
        """Parse an in-scope Manchester counterexample GCI (or ``None`` on ``"none"``)."""
        scope = self._sig if self._scope is None else self._scope
        return parse_counterexample(response, scope, self._roles, allow_none=allow_none)

    # ------------------------------------------------------------------
    # Membership & Equivalence queries
    # ------------------------------------------------------------------

    def _MQ(self, gci: GCI) -> bool:
        if self._mq_as_check:
            return self._check_style_MQ(gci, "MQ (as check")
        return self._paper_MQ(gci)

    def _paper_MQ(self, gci: GCI, nl: bool | None = None, system: str | None = None,
                  label: str = "MQ", use_H: bool = True, sampling: dict | None = None,
                  fresh: bool = False) -> bool:
        """Membership query with H-entailment short-circuit, desaturation, and RHS splitting."""
        if nl is None:
            nl = self._prompt_style in PAPER_NL_STYLES
        if not use_H:
            lhs, rhs = gci.lhs, gci.rhs
        else:
            if self._h_reasoner(gci):
                return True
            unknown = [c for c in rhs_conjuncts(gci.rhs) if not self._h_reasoner(GCI(gci.lhs, c))]
            rhs = ELConcept(frozenset().union(*(c.atoms for c in unknown)),
                            frozenset().union(*(c.existentials for c in unknown)))
            lhs = desaturate(gci.lhs, lambda c, old=gci.lhs: self._h_reasoner(GCI(c, old)))
            rhs = desaturate(rhs, lambda c, old=rhs: self._h_reasoner(GCI(c, old)))
        refuted = self.__dict__.get("refuted", ())
        for conjunct in rhs_conjuncts(rhs):
            part = GCI(lhs, conjunct)
            if any(gci_implies(part, n) for n in refuted):
                return False
            text = upstream_gci_text(part)
            if nl:
                text = upstream_natural_language(text)
            if not self._query(text, parse=paper_is_true, label=label, axiom=gci_to_manchester(part),
                               system=system, sampling=sampling, fresh=fresh):
                return False
        return True

    def _EQ(self, hypothesis: set[GCI]) -> Optional[GCI]:
        """Equivalence query: return a verified counterexample GCI, or ``None`` if H is complete."""
        settings = self._eq
        if self._t0 is None:
            self._t0 = time.monotonic()
        self._eq_log(f"started {time.strftime('%Y-%m-%d %H:%M:%S')}, "
                     f"{time.monotonic() - self._t0:.0f} s after the model was loaded, |H| = {len(hypothesis)}")
        again = [prompts.repeated_feedback(self._failed_eqs)] if self._failed_eqs else []
        masked = self._masked(hypothesis)
        shown = hypothesis if masked is None else set()
        sig = self._sig if masked is None else self._sig - masked
        if masked is not None:
            self._eq_log(f"masked phase, counterexample {self._mask_accepted + 1} of {settings.mask}: "
                         f"H shown empty, out of scope: {', '.join(sorted(masked))}")
        try:
            self._scope = None if masked is None else sig
            return self._EQ_view(shown, sig, masked or set(), again)
        finally:
            self._scope = None

    def _masked(self, hypothesis: set[GCI]) -> set[str] | None:
        """Return concepts to hide during the initial masked phase, or None outside it."""
        if not self._eq.mask or not self._accepted or self._mask_accepted >= self._eq.mask:
            return None
        masked = {name for gci in hypothesis for name in gci_names(GCI(gci.lhs, ELConcept()))[0]}
        return masked if masked and self._sig - masked else None

    def _EQ_view(self, shown: set[GCI], sig: set[str], masked: set[str],
                 again: list[str]) -> Optional[GCI]:
        """Run counterexample attempts with *shown* as the visible hypothesis and *sig* in scope."""
        settings = self._eq
        ask = dict(system=self._eq_system_msg,
                   max_new_tokens=max(self._max_new_tokens, EQ_MIN_NEW_TOKENS))
        names_in = re.compile(r"\b(" + "|".join(map(re.escape, sorted(masked))) + r")\b") if masked else None
        visible = (lambda line: True) if names_in is None else (lambda line: not names_in.search(line))
        offer_none = settings.none and not masked
        sampling = sampling_params(settings.temperature, self._seed)
        generate = {**ask, **({"max_new_tokens": settings.max_new_tokens} if settings.max_new_tokens else {})}
        reasons: list[str] = []
        carry: list[str] = []
        earlier = again + [prompts.rejected_earlier_feedback(text) for text in self._rejected if visible(text)]
        earlier += [prompts.unusable_feedback(r) for r in self._failed if visible(r)]

        for attempt in range(1, settings.attempts + 1):
            feedback = earlier + [prompts.unusable_feedback(r, n) for r, n in Counter(reasons).items()]
            prompt = prompts.eq_counterexample_prompt(sig, self._roles, shown, feedback, allow_none=offer_none)
            try:
                counterexample = self._query(
                    prompt,
                    parse=lambda r: self._parse_counterexample(r, allow_none=offer_none),
                    label="EQ (counterexample)",
                    sampling=sampling,
                    **generate,
                )
            except ValueError as exc:
                reasons.append(self._explained(str(exc), prompts.explain_unusable(str(exc))))
                carry.append(reasons[-1])
                self._outcome("unusable")
                self._eq_log(f"attempt {attempt}: unusable, {exc}")
                continue
            if counterexample is None:
                self._outcome("none")
                self._eq_log(f"attempt {attempt}: none, the model names no counterexample: H is complete")
                self._failed, self._failed_eqs = (), 0
                return None
            if self._h_reasoner(counterexample):
                reasons.append(self._explained(f"'{gci_to_manchester(counterexample)}' already follows from H",
                                               prompts.explain_follows(_trivial(counterexample))))
                carry.append(reasons[-1])
                self._outcome("follows from H")
                self._eq_log(f"attempt {attempt}: {counterexample} already follows from H")
                if self.collect_followed_from_H:
                    self.__dict__.setdefault("followed_from_H", []).append(counterexample)
                if self.repair_now is not None:
                    changed = self.repair_now()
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
            rendered = gci_to_manchester(counterexample)
            reasons.append(self._explained(f"asked whether '{rendered}' is true in O, you answered no",
                                           prompts.explain_rejected()))
            if not settings.memory:
                carry.append(reasons[-1])
            if settings.memory and rendered not in self._rejected:
                self._rejected += (rendered,)
            truth = self._label(counterexample, "rejected", attempt=attempt)
            self._eq_log(f"attempt {attempt}: {counterexample} rejected by the model's own MQ{truth}")

        self._eq_log(f"no usable counterexample in {settings.attempts} attempts")
        self._failed += tuple(r for r in dict.fromkeys(carry) if r not in self._failed)
        self._failed_eqs += 1
        raise OracleError(
            f"no usable counterexample in {settings.attempts} attempts: " + "; ".join(reasons)
        )

    def _explained(self, reason: str, explanation: str) -> str:
        if not self._eq.explain or not explanation:
            return reason
        return f"{reason}. {explanation.rstrip('.')}"

    def _check_counterexample(self, gci: GCI) -> bool:
        """Verify a proposed counterexample with a natural-language MQ (respecting refutations)."""
        self.count_mq()
        if any(gci_implies(gci, n) for n in self.__dict__.get("refuted", ())):
            return False
        return self._check_style_MQ(gci, "MQ (check")

    def _check_style_MQ(self, gci: GCI, label: str, use_H: bool = True,
                        sampling: dict | None = None, fresh: bool = False) -> bool:
        """Natural-language MQ under the simple check system prompt (with optional domain note)."""
        domain = self._eq.check_domain
        base = prompts.check_system(CHECK_SYSTEM_PROMPT, domain, self._sig, self._roles)
        return self._paper_MQ(
            gci, nl=True, system=base, use_H=use_H, sampling=sampling, fresh=fresh,
            label=f"{label}" + (f", {domain} domain" if domain != "off" else "") + ")")

    def _outcome(self, kind: str) -> None:
        if self.eq_outcomes is None:
            self.eq_outcomes = Counter()
        self.eq_outcomes[kind] += 1

    def _label(self, gci: GCI, decision: str, attempt: int | None = None) -> str:
        """Record proposal outcome (and optional ground-truth label for logging only)."""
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
        if self._engine is not None:
            self._engine.close()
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
