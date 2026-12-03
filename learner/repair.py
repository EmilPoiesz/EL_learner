"""
Hypothesis repair for unreliable teachers (``learner.repair``; not in the paper).

A teacher that answers isolated questions wrongly can still notice the mistake
when it reads H as a whole: the LLM then proposes a counterexample that already
follows from H, mostly the correct core of a wrong H axiom (e.g.
H: ``Bird ⊑ ∃lays.(Animal ⊓ Egg)``, proposed: ``Bird ⊑ ∃lays.Egg``).

Default repair pipeline (``HypothesisRepairer``):

  1. **Select culprits** (``select_culprits``): find the H axioms that entail
     the proposal (one axiom, else a minimal justification via deletion).
  2. **Dispute** (``dispute`` / ``is_denied``): ask each right-hand conjunct on
     its own (``direct_MQ``, without the teacher's knowledge of H); a denied
     ``∃r.F`` is asked part by part, and each denied part is refuted via
     ``record_refutation`` (else ``∃r.F`` itself).
  3. **Keep refutations** (``oracle.refuted``): every later MQ answers no to any
     GCI implying a refuted statement without asking.
  4. **Enforce & weaken** (``enforce`` / ``weaken``): drop conjuncts from H that
     imply a refuted statement and dispute remaining justifications until H
     entails no refuted statement (also checked at every EQ via ``check_refuted``).
  5. **Resolve proposal** (``resolve_proposal``): if H now misses the proposal
     and the teacher confirms it on its own, queue it as a counterexample.

Extensibility
-------------
``learn_el_terminology(..., repair=...)`` accepts ``False``, ``True`` (the default
``HypothesisRepairer``) or a ``HypothesisRepairer`` instance.  Future experiments can:

- Add options as constructor arguments of ``HypothesisRepairer`` (like
  ``enforce_rounds``), without changing
  ``el_algorithm.py``, ``run_and_report``, or ``utils/experiment/reporting.py``.
- Subclass ``HypothesisRepairer`` and override any single step (``is_denied``,
  ``select_culprits``, ``record_refutation``, ``weaken``, ``enforce``,
  ``resolve_proposal``, ``filter_counterexample``, etc.) and pass the instance
  directly to ``learn_el_terminology``.
- Attach extra diagnostic ``(label, text)`` pairs to ``event["notes"]`` to have
  them rendered automatically by ``utils/experiment/reporting.py:print_repairs``.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from typing import Callable, Iterator, Optional, Protocol, TypedDict

from learner.el_types import (
    ELConcept,
    GCI,
    conjoin,
    gci_implies,
    rhs_conjuncts,
)
from learner.hypothesis import Hypothesis
from learner.oracles.base import HRepaired, Oracle, OracleError, Step, step

logger = logging.getLogger(__name__)

class RepairExit(StrEnum):
    """Which way a repair leaves (its event's "exit", ``RepairResult.exit``): the learning
    loop chart's three edges out of the repair, with the reason for "H changed".  The
    values are what logs, reports and the result JSON show."""

    CONFIRMED = "α confirmed: H now misses it and the model confirms it, learned in this round"
    STILL_IMPLIED = "H changed: H still implies α, nothing to learn"
    DENIED = "H changed: H now misses α, but the model denies it"
    UNCHANGED = "H unchanged"


@dataclass(frozen=True)
class RepairResult:
    """What a repair during an EQ did (``Oracle.repair_now``): whether H changed, and
    how the (last) repair left (a ``RepairExit``)."""

    changed: bool
    exit: str


class EQStatus(StrEnum):
    """How one EQ came back to the learning loop (``Repairer.ask_eq``)."""

    COUNTEREXAMPLE = "counterexample"   # a counterexample to learn from (or a confirmed proposal)
    REPAIRED = "repaired"               # hypothesis repair changed H instead; ask again
    COMPLETE = "complete"               # H is complete
    FAILED_EQ = "failed_eq"             # no usable answer


@dataclass(frozen=True)
class EQOutcome:
    """Outcome of one EQ attempt (including any mid-EQ or post-EQ hypothesis repair)."""

    status: EQStatus
    counterexample: Optional[GCI] = None
    h_changed: bool = False
    from_repair: bool = False
    error: Optional[OracleError] = None


class RepairEvent(TypedDict, total=False):
    """Structured record appended to ``oracle.repair_log`` for each repair step."""

    eq: int
    proposal: str
    culprits: list[str]
    refuted: list[str]
    weakened: list[str]
    still_entailed: list[str]
    queued: bool
    outcome: str
    exit: str
    notes: list[tuple[str, str]]


def _new_event(eq: int, proposal: str) -> RepairEvent:
    return {
        "eq": eq,
        "proposal": proposal,
        "culprits": [],
        "refuted": [],
        "weakened": [],
    }


def _format_weakened(original: GCI, weaker: Optional[GCI]) -> str:
    return f"{original}  →  {weaker if weaker is not None else 'removed'}"


class HypothesisRepairer:
    """Pluggable hypothesis-repair engine bound to a learning run via ``attach()``.

    Subclass and override individual hook methods (``is_denied``,
    ``select_culprits``, ``record_refutation``, ``dispute``, ``weaken``,
    ``enforce``, ``resolve_proposal``, ``filter_counterexample``) to experiment
    with alternative repair policies without modifying the learning loop.

    *enforce_rounds*: the most rounds of dispute and weakening in one repair.  Each
    round refutes something new, so it ends anyway; the cap guards against a bug.
    """

    def __init__(self, enforce_rounds: int = 20) -> None:
        self.enforce_rounds = enforce_rounds
        self.oracle: Optional[Oracle] = None
        self.H: Optional[Hypothesis] = None
        self.queue: list[GCI] = []
        self._last_exit: Optional[str] = None

    # ------------------------------------------------------------------
    # Lifecycle hooks called by el_algorithm._LoopControl
    # ------------------------------------------------------------------

    def attach(self, oracle: Oracle, H: Hypothesis) -> None:
        """Bind to a learning run's oracle and H."""
        self.oracle = oracle
        self.H = H
        self.queue = []

    @contextmanager
    def session(self, oracle: Oracle, H: Hypothesis) -> Iterator[None]:
        """Context manager binding this repairer for the duration of a learning run."""
        self.attach(oracle, H)
        try:
            yield
        finally:
            self.oracle = None
            self.H = None
            self.queue = []

    def handler(self, eq: int) -> Callable[[], RepairResult]:
        """The repair handler the learner passes to EQ *eq* (``Oracle.EQ(H, repair=...)``):
        a teacher calls it, through ``Oracle.repair_now()``, when a proposal followed from H."""
        return lambda: self.repair_now(eq)

    def repair_now(self, eq: int) -> RepairResult:
        """Repair H at once from the proposals of EQ *eq* that followed from it so far:
        whether H changed, and how the (last) repair left."""
        changed = self.repair_followed(eq)
        return RepairResult(changed, self._last_exit or ("H changed" if changed else RepairExit.UNCHANGED))

    def pop_queued(self) -> Optional[GCI]:
        """Pop the next confirmed proposal waiting to be learned, or None."""
        return self.queue.pop(0) if self.queue else None

    # ------------------------------------------------------------------
    # Overridable repair primitives
    # ------------------------------------------------------------------

    def _bound(self) -> tuple[Oracle, Hypothesis]:
        if self.oracle is None or self.H is None:
            raise RuntimeError("HypothesisRepairer must be bound via attach() before use.")
        return self.oracle, self.H

    def refuted_list(self) -> list[GCI]:
        oracle, _ = self._bound()
        return oracle.refuted

    def is_denied(self, q: GCI, event: RepairEvent) -> bool:
        """Whether the teacher denies *q* when asked on its own."""
        oracle, _ = self._bound()
        return not oracle.direct_MQ(q)

    def _is_refuted(self, gci: GCI) -> bool:
        """Whether *gci* implies any statement already in ``refuted_list()``."""
        return any(gci_implies(gci, n) for n in self.refuted_list())

    def _drop_refuted_conjuncts(self, gci: GCI) -> tuple[Optional[GCI], bool]:
        """Return *(weaker_or_None, changed)* after dropping right-hand conjuncts
        that imply a refuted statement."""
        parts = rhs_conjuncts(gci.rhs)
        keep = [c for c in parts if not self._is_refuted(GCI(gci.lhs, c))]
        if len(keep) == len(parts):
            return gci, False
        return (GCI(gci.lhs, conjoin(keep)) if keep else None), True

    def record_refutation(self, q: GCI, event: RepairEvent) -> bool:
        """Record *q* as refuted.  Returns True iff *q* was newly added."""
        refuted = self.refuted_list()
        if q in refuted:
            return False
        refuted.append(q)
        event["refuted"].append(str(q))
        return True

    def select_culprits(self, gci: GCI) -> list[GCI]:
        """One H axiom that implies *gci* without other axioms, else a minimal
        subset of H that entails it (deletion, with the oracle's H-reasoner)."""
        _, H = self._bound()
        single = [h for h in sorted(H, key=str) if gci_implies(h, gci)]
        if single:
            return single[:1]
        J = sorted(H, key=str)
        for h in list(J):
            rest = [x for x in J if x != h]
            if H.entails_with(set(rest), gci):
                J = rest
        return J

    def _dispute_conjunct(self, lhs: ELConcept, conjunct: ELConcept, event: RepairEvent) -> bool:
        """Dispute one right-hand conjunct *conjunct* of *lhs*; returns whether anything
        new was refuted."""
        q = GCI(lhs, conjunct)
        if self._is_refuted(q) or not self.is_denied(q, event):
            return False
        if conjunct.existentials:
            (role, filler), = conjunct.existentials
            parts = rhs_conjuncts(filler)
            if len(parts) > 1:
                candidates = [GCI(lhs, ELConcept(existentials={(role, p)})) for p in parts]
                denied = [pq for pq in candidates if self.is_denied(pq, event)]
                if denied:
                    new = False
                    for pq in denied:
                        if self.record_refutation(pq, event):
                            new = True
                    return new
        return self.record_refutation(q, event)

    def dispute(self, culprits: list[GCI], event: RepairEvent) -> bool:
        """Ask about each right-hand conjunct of *culprits* on its own; refute
        denied ones (a denied ``∃r.F`` part by part).  Returns whether anything
        new was refuted."""
        new = False
        for h in culprits:
            for c in rhs_conjuncts(h.rhs):
                if self._dispute_conjunct(h.lhs, c, event):
                    new = True
        return new

    def weaken(self, event: RepairEvent) -> bool:
        """Drop from H every conjunct that implies a refuted statement.
        Returns whether H changed."""
        _, H = self._bound()
        axioms = set(H.axioms)
        changed = False
        for g in sorted(H.axioms, key=str):
            weaker, dropped = self._drop_refuted_conjuncts(g)
            if not dropped:
                continue
            axioms.discard(g)
            if weaker is not None:
                axioms.add(weaker)
            event["weakened"].append(_format_weakened(g, weaker))
            changed = True
        if changed:
            H.replace(axioms)
        return changed

    def enforce(self, event: RepairEvent) -> None:
        """Weaken H until it entails no refuted statement."""
        _, H = self._bound()
        cap = self.enforce_rounds
        self.weaken(event)
        for _ in range(cap):
            left = [n for n in self.refuted_list() if H.entails(n)]
            if not left:
                return
            J = self.select_culprits(left[0])
            event["culprits"] += [str(h) for h in J if str(h) not in event["culprits"]]
            if not self.dispute(J, event):
                event["still_entailed"] = [str(n) for n in left]
                logger.warning("Repair: H still entails the refuted %s; nothing in %s was denied.", left[0], J)
                return
            self.weaken(event)

        # Cap reached: record remaining refuted entailments so the outcome does not read "repaired".
        # The check at the next EQ (check_refuted) tries again.
        left = [n for n in self.refuted_list() if H.entails(n)]
        if left:
            event["still_entailed"] = [str(n) for n in left]
            logger.warning("Repair: H still entails the refuted %s after %d rounds.", left[0], cap)

    def resolve_proposal(self, alpha: GCI, event: RepairEvent) -> str:
        """Decide the repair exit for *alpha* after weakening H (queueing *alpha*
        when H misses it and the teacher confirms it on its own)."""
        oracle, H = self._bound()
        if H.entails(alpha):
            return RepairExit.STILL_IMPLIED
        if alpha in self.queue:
            return RepairExit.CONFIRMED                      # already waiting to be learned
        if oracle.direct_MQ(alpha):
            self.queue.append(alpha)
            event["queued"] = True
            return RepairExit.CONFIRMED
        return RepairExit.DENIED

    # ------------------------------------------------------------------
    # Round-level entry points
    # ------------------------------------------------------------------

    def _resolve_already_weakened(self, alpha: GCI, eq: int) -> None:
        """Handle a proposal *alpha* that H no longer entails (weakened by an earlier
        proposal in the same call): still check with direct_MQ, queue if confirmed, and log."""
        oracle, _ = self._bound()
        event = _new_event(eq, str(alpha))
        with step(Step.REPAIR):
            exit_ = self.resolve_proposal(alpha, event)
        if exit_ == RepairExit.DENIED:
            event["outcome"] = "H already weakened; denied"
        elif event.get("queued"):
            event["outcome"] = "H already weakened; confirmed and queued"
        else:
            event["outcome"] = "H already weakened; already queued"
        event["exit"] = self._last_exit = exit_
        oracle.repair_log.append(event)

    def repair_one(self, alpha: GCI, eq: int) -> bool:
        """Repair H from one proposal *alpha*.  Returns whether H changed.
        Records its exit (a ``RepairExit``) in the event, and for ``repair_now``."""
        oracle, H = self._bound()
        if not H.entails(alpha):
            self._resolve_already_weakened(alpha, eq)
            return False

        event = _new_event(eq, str(alpha))
        if H.entails_with(set(), alpha):
            # True of anything (e.g. ⊤ on the right): it points at no axiom of H, and
            # any axiom select_culprits() would name is correct for all it shows.
            event["outcome"] = "follows from the empty H, skipped"
            event["exit"] = self._last_exit = RepairExit.UNCHANGED
            oracle.repair_log.append(event)
            return False

        J = self.select_culprits(alpha)
        event["culprits"] = [str(h) for h in J]
        changed = False
        exit_ = RepairExit.UNCHANGED
        with step(Step.REPAIR):
            if self.dispute(J, event):
                self.enforce(event)
                changed = bool(event["weakened"])
                exit_ = self.resolve_proposal(alpha, event)
        event["exit"] = self._last_exit = exit_ if changed else RepairExit.UNCHANGED
        if not event["refuted"]:
            event["outcome"] = "nothing denied"
        elif event.get("still_entailed"):
            event["outcome"] = "H still entails a refuted statement"
        else:
            event["outcome"] = "repaired"
        logger.info("Repair at EQ %d: %s follows from %s; refuted %s; %s",
                    eq, alpha, event["culprits"], event["refuted"], event["outcome"])
        oracle.repair_log.append(event)
        return changed

    def repair_followed(self, eq: int) -> bool:
        """Repair H from the proposals of the last EQ that already followed from it.
        Returns whether H changed."""
        oracle, _ = self._bound()
        changed = False
        self._last_exit = None
        for alpha in dict.fromkeys(oracle.take_followed_from_H()):
            if self.repair_one(alpha, eq):
                changed = True
        return changed

    def check_refuted(self, eq: int) -> bool:
        """At every EQ: H must entail no refuted statement.  Returns whether H changed."""
        oracle, H = self._bound()
        if not any(H.entails(n) for n in self.refuted_list()):
            return False
        event = _new_event(eq, "(check at the EQ)")
        with step(Step.REPAIR):
            self.enforce(event)
        event["outcome"] = "H still entails a refuted statement" if event.get("still_entailed") else "repaired"
        logger.info("Repair check at EQ %d: refuted %s; weakened %s", eq, event["refuted"], event["weakened"])
        oracle.repair_log.append(event)
        return bool(event["weakened"])

    def filter_counterexample(self, gci: GCI, eq: int) -> Optional[GCI]:
        """*gci* without right-hand conjuncts that imply a refuted statement, as
        ``weaken`` treats an axiom of H; None when nothing is left."""
        oracle, _ = self._bound()
        weaker, dropped = self._drop_refuted_conjuncts(gci)
        if not dropped:
            return gci
        event = _new_event(eq, f"(counterexample) {gci}")
        event["weakened"] = [_format_weakened(gci, weaker)]
        event["outcome"] = "counterexample weakened"
        oracle.repair_log.append(event)
        logger.info("Counterexample %s implies a refuted statement; processed as %s.", gci, weaker)
        return weaker

    # ------------------------------------------------------------------
    # High-level EQ hooks consumed by el_algorithm._LoopControl
    # ------------------------------------------------------------------

    def prepare_round(self, eq: int, *, pending: Optional[GCI]) -> tuple[bool, Optional[GCI]]:
        """Start-of-round refutation check and queued-proposal pop."""
        h_changed = self.check_refuted(eq)
        if pending is None:
            pending = self.pop_queued()
        return h_changed, pending

    def ask_eq(self, oracle: Oracle, H: Hypothesis, eq: int) -> EQOutcome:
        """Ask the oracle one EQ with mid-EQ and post-EQ repair orchestration."""
        try:
            with step(Step.EQ):
                counterexample = oracle.EQ(H.axioms, repair=self.handler(eq))
        except HRepaired:
            queued = self.pop_queued()
            if queued is None:
                return EQOutcome(EQStatus.REPAIRED, h_changed=True)
            return EQOutcome(EQStatus.COUNTEREXAMPLE, counterexample=queued, h_changed=True, from_repair=True)
        except OracleError as exc:
            if self.repair_followed(eq):
                # No usable answer, but its proposals repaired H: not a failed EQ, for
                # the oracle either (it would tell the next EQ that this one failed).
                oracle.failed_eq_repaired()
                return EQOutcome(EQStatus.REPAIRED, h_changed=True)
            return EQOutcome(EQStatus.FAILED_EQ, error=exc)

        repaired = self.repair_followed(eq)
        if counterexample is None:
            if repaired:
                # "H is complete" was about the H before the repair: go on.
                return EQOutcome(EQStatus.REPAIRED, h_changed=True)
            return EQOutcome(EQStatus.COMPLETE)
        return EQOutcome(EQStatus.COUNTEREXAMPLE, counterexample=counterexample, h_changed=repaired)

    def repair_entailed(self, alpha: GCI, eq: int) -> tuple[bool, Optional[GCI]]:
        """Try to repair H when *alpha* already follows from H.
        Returns ``(h_changed, confirmed_replacement_or_None)``."""
        if self.repair_one(alpha, eq):
            return True, self.pop_queued()
        return False, None


class Repairer(Protocol):
    """Interface consumed by ``el_algorithm._LoopControl`` (implemented by
    ``HypothesisRepairer`` and ``NoOpRepairer``)."""

    @contextmanager
    def session(self, oracle: Oracle, H: Hypothesis) -> Iterator[None]: ...

    def prepare_round(self, eq: int, *, pending: Optional[GCI]) -> tuple[bool, Optional[GCI]]: ...
    def ask_eq(self, oracle: Oracle, H: Hypothesis, eq: int) -> EQOutcome: ...
    def filter_counterexample(self, gci: GCI, eq: int) -> Optional[GCI]: ...
    def repair_entailed(self, alpha: GCI, eq: int) -> tuple[bool, Optional[GCI]]: ...


class NoOpRepairer:
    """Null Object used when hypothesis repair is disabled.

    Eliminates ``if repairer is not None`` checks throughout ``el_algorithm.py``.
    """

    @contextmanager
    def session(self, oracle: Oracle, H: Hypothesis) -> Iterator[None]:
        yield

    def prepare_round(self, eq: int, *, pending: Optional[GCI]) -> tuple[bool, Optional[GCI]]:
        return False, pending

    def ask_eq(self, oracle: Oracle, H: Hypothesis, eq: int) -> EQOutcome:
        try:
            with step(Step.EQ):
                counterexample = oracle.EQ(H.axioms, repair=None)
        except OracleError as exc:
            return EQOutcome(EQStatus.FAILED_EQ, error=exc)
        if counterexample is None:
            return EQOutcome(EQStatus.COMPLETE)
        return EQOutcome(EQStatus.COUNTEREXAMPLE, counterexample=counterexample)

    def filter_counterexample(self, gci: GCI, eq: int) -> Optional[GCI]:
        return gci

    def repair_entailed(self, alpha: GCI, eq: int) -> tuple[bool, Optional[GCI]]:
        return False, None


NO_OP_REPAIRER = NoOpRepairer()

RepairSpec = bool | HypothesisRepairer


def build_repairer(repair: RepairSpec) -> Repairer:
    """The repairer for a run: ``False`` → none (``NO_OP_REPAIRER``), ``True`` → the
    default ``HypothesisRepairer``, an instance → that one."""
    if isinstance(repair, HypothesisRepairer):
        return repair
    if isinstance(repair, bool):
        return HypothesisRepairer() if repair else NO_OP_REPAIRER
    raise TypeError(f"repair must be a bool or a HypothesisRepairer, not {type(repair).__name__}")

