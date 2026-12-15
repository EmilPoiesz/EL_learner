"""
Hypothesis repair for unreliable teachers (``learner.repair``; not in the paper).

A teacher that answers isolated questions wrongly can still notice the mistake
when it reads H as a whole: the LLM then proposes a counterexample that already
follows from H, mostly the correct core of a wrong H axiom (e.g.
H: ``Bird ⊑ ∃lays.(Animal ⊓ Egg)``, proposed: ``Bird ⊑ ∃lays.Egg``).

Symbols (as in the flow chart; the glossary is in ``learner/__init__.py``):

  π   the teacher's proposal: a statement it names at an EQ (``proposal`` in the
      code).  Not α, which stays the O-essential that a round of Algorithm 1 adds to H.
  ρ   a refuted statement: the teacher denied it when asked on its own.
  𝑅   the refuted list (``Oracle.refuted``): every later MQ answers no to a GCI that
      implies some ρ ∈ 𝑅.

When repair runs (``learning_loop_controller.LearningLoopController`` calls the ``Repairer``)
-----------------------------------------------------------------------
Each entry point takes the current H and the teacher (which keeps 𝑅), makes the two
consistent, and returns what it did with its event.  The repairer keeps nothing
between calls; the learning loop keeps the events (``LearningResult.repairs``).

=====================================  ==========================  =============================
When                                   Entry point                 Makes consistent
=====================================  ==========================  =============================
during an EQ: the teacher's proposal   ``repair_from_proposal``    H with the teacher's own
π already follows from H               (the EQ's repair callback)  answers (the pipeline below)
the EQ's counterexample already        ``repair_from_proposal``    the same, for a teacher that
follows from H                                                     does not use the callback
each counterexample, new or reused     ``weaken_counterexample``   the counterexample with 𝑅
before each EQ (only with              ``lift_refutations``        𝑅 with the run's counts: a
refutations_to_persist above 1)                                    refutation below it is lifted
=====================================  ==========================  =============================

The repair pipeline from a proposal π (``repair_from_proposal``):

  1. **Select culprits** (``select_culprits``): find the axioms of H that entail π
     (one axiom, else a minimal justification via deletion).
  2. **Dispute** (``dispute`` / ``is_denied``): ask each right-hand conjunct on its
     own (``MQ_without_H``: an LLM teacher's MQ answers yes to whatever H entails, so
     a wrong axiom of H cannot be disputed through it); a denied ``∃r.F`` is asked
     part by part, and each denied part is refuted via ``record_refutation`` (else
     ``∃r.F`` itself).
  3. **Keep refutations** (``oracle.refuted``, 𝑅): every later MQ answers no to any
     GCI implying a refuted statement without asking.
  4. **Enforce & weaken** (``enforce`` / ``weaken``): drop conjuncts from H that
     imply a refuted statement and dispute remaining justifications until H
     entails no refuted statement.
  5. **Resolve the proposal** (``resolve_proposal``): if H now misses π and the
     teacher confirms it on its own, hand it back (``RepairResult.confirmed``): it is
     this EQ's counterexample, learned in the same round.

The file reads top-down: ``HypothesisRepairer`` (its entry points, then the steps in
the order above), the repairer of a run without repair and how a run picks one, and
last what the entry points return.

Extensibility
-------------
``LearnerSettings(repair=...)`` takes ``False``, ``True`` (the default
``HypothesisRepairer``) or a ``HypothesisRepairer`` instance.  Future experiments can:

- Add options as constructor arguments of ``HypothesisRepairer`` (like
  ``enforce_rounds``), without changing
  ``el_algorithm.py``, ``run_and_report``, or ``utils/experiment/reporting.py``.
- Subclass ``HypothesisRepairer`` and override any single step (``is_denied``,
  ``select_culprits``, ``record_refutation``, ``weaken``, ``enforce``,
  ``resolve_proposal``, ``weaken_counterexample``, etc.) and pass the instance as
  ``LearnerSettings(repair=...)``.
- Attach extra diagnostic ``(label, text)`` pairs to ``event["notes"]`` to have
  them rendered automatically by ``utils/experiment/reporting.py:print_repairs``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import Optional, Protocol, TypedDict

from learner.el_types import (
    ELConcept,
    GCI,
    conjoin,
    gci_implies,
    rhs_conjuncts,
)
from learner.hypothesis import Hypothesis
from learner.oracles.base import Oracle, Step, step

logger = logging.getLogger(__name__)


class HypothesisRepairer:
    """The repair policy: its settings and the steps of a repair.  It keeps nothing
    between calls: each entry point (``repair_from_proposal``, ``weaken_counterexample``)
    takes the H to repair and the teacher, and returns its event, so one repairer serves
    any number of runs.

    Subclass and override individual steps (``is_denied``, ``select_culprits``,
    ``record_refutation``, ``dispute``, ``weaken``, ``enforce``, ``resolve_proposal``,
    ``weaken_counterexample``) to experiment with other repair policies without
    changing the learning loop.

    *enforce_rounds*: the most rounds of dispute and weakening in one repair.  Each
    round refutes something new, so it ends anyway; the cap guards against a bug.

    *refutations_to_persist* (k): how often a statement must be refuted before its
    refutation lasts the rest of the run.  With 1 (the default) every refutation does.
    Above 1, a refutation of a statement refuted fewer than k times so far is lifted
    before the next EQ (``lift_refutations``), so the statement can be asked, and
    refuted, again: one wrong "no" does not block it for good.
    """

    enabled = True                      # a run with repair: each EQ gets the repair callback

    def __init__(self, enforce_rounds: int = 20, refutations_to_persist: int = 1,
                 prune_fillers: bool = False) -> None:
        if refutations_to_persist < 1:
            raise ValueError(f"refutations_to_persist must be at least 1, not {refutations_to_persist}")
        self.enforce_rounds = enforce_rounds
        self.refutations_to_persist = refutations_to_persist
        self.prune_fillers = prune_fillers

    # ------------------------------------------------------------------
    # Entry points (called by learning_loop_controller.LearningLoopController)
    # ------------------------------------------------------------------

    def repair_from_proposal(self, H: Hypothesis, proposal: GCI, oracle: Oracle, eq: int) -> RepairResult:
        """Repair *H* from one *proposal* π that follows from it (the pipeline in the module
        docstring), asking *oracle*: whether H changed, the repair's exit (also in its event),
        π itself when the teacher confirmed it (exit ``CONFIRMED``): this EQ's
        counterexample, learned in this round; and the event.  Both triggers come here: the
        teacher's call during its EQ (the EQ's repair callback) and an EQ counterexample H
        already entails."""
        if not H.entails(proposal):
            return RepairResult(False, RepairExit.UNCHANGED)

        event = _new_event(eq, str(proposal))
        if H.entails_with(set(), proposal):
            # True of anything (e.g. ⊤ on the right): it points at no axiom of H, and
            # any axiom select_culprits() would name is correct for all it shows.
            event["outcome"] = "follows from the empty H, skipped"
            event["exit"] = RepairExit.UNCHANGED
            return RepairResult(False, RepairExit.UNCHANGED, event=event)

        J = self.select_culprits(H, proposal)
        event["culprits"] = [str(h) for h in J]
        version = H.version
        changed = False
        exit_ = RepairExit.UNCHANGED
        with step(Step.REPAIR):
            if self.dispute(J, oracle, event):
                self.enforce(H, oracle, event)
                changed = H.version != version
                if changed:
                    exit_ = self.resolve_proposal(H, proposal, oracle, event)
        event["exit"] = exit_
        if not event["refuted"]:
            event["outcome"] = "nothing denied"
        elif event.get("still_entailed"):
            event["outcome"] = "H still entails a refuted statement"
        else:
            event["outcome"] = "repaired"
        logger.info("Repair at EQ %d: %s follows from %s; refuted %s; %s",
                    eq, proposal, event["culprits"], event["refuted"], event["outcome"])
        return RepairResult(
            changed,
            exit_,
            proposal if exit_ == RepairExit.CONFIRMED else None,
            event,
            culprits=tuple(J),
        )

    def weaken_counterexample(self, gci: GCI, oracle: Oracle,
                              eq: int) -> tuple[Optional[GCI], Optional[RepairEvent]]:
        """*gci* without right-hand conjuncts that imply a refuted statement, as ``weaken``
        treats an axiom of H (None when nothing is left), with the event when it dropped
        any (else *gci* as it is, and None)."""
        weaker, dropped = self._drop_refuted_conjuncts(gci, oracle)
        if not dropped:
            return gci, None
        event = _new_event(eq, f"(counterexample) {gci}")
        event["weakened"] = [_format_weakened(gci, weaker)]
        event["outcome"] = "counterexample weakened"
        logger.info("Counterexample %s implies a refuted statement; processed as %s.", gci, weaker)
        return weaker, event

    def lift_refutations(self, oracle: Oracle, eq: int) -> Optional[RepairEvent]:
        """Before EQ number *eq*: lift every refutation whose statement was refuted fewer
        than ``refutations_to_persist`` times so far; the rest last the run.  Returns the
        event (the lifted statements in its notes), or None when nothing was lifted (always
        with the default 1)."""
        if self.refutations_to_persist <= 1:
            return None
        lifted = [n for n in oracle.refuted if oracle.refutation_counts[n] < self.refutations_to_persist]
        if not lifted:
            return None
        oracle.refuted[:] = [n for n in oracle.refuted if n not in lifted]
        event = _new_event(eq, f"(before the EQ: refutations seen fewer than {self.refutations_to_persist} times)")
        event["notes"] = [("lifted", f"{n}  (refuted {oracle.refutation_counts[n]}×)") for n in lifted]
        event["outcome"] = "refutations lifted"
        logger.info("Before EQ %d: lifted %d refutation(s) seen fewer than %d times: %s",
                    eq, len(lifted), self.refutations_to_persist, [str(n) for n in lifted])
        return event

    # ------------------------------------------------------------------
    # The steps, in the pipeline's order (each overridable)
    # ------------------------------------------------------------------

    def select_culprits(self, H: Hypothesis, gci: GCI) -> list[GCI]:
        """1. One axiom of *H* that implies *gci* without other axioms, else a minimal
        subset of H that entails it (deletion, with the oracle's H-reasoner)."""
        single = [h for h in sorted(H, key=str) if gci_implies(h, gci)]
        if single:
            return single[:1]
        J = sorted(H, key=str)
        for h in list(J):
            rest = [x for x in J if x != h]
            if H.entails_with(set(rest), gci):
                J = rest
        return J

    def dispute(self, culprits: list[GCI], oracle: Oracle, event: RepairEvent) -> bool:
        """2. Ask about each right-hand conjunct of *culprits* on its own; refute
        denied ones (a denied ``∃r.F`` part by part).  Returns whether anything
        new was refuted."""
        new = False
        for h in culprits:
            for c in rhs_conjuncts(h.rhs):
                if self._dispute_conjunct(h.lhs, c, oracle, event):
                    new = True
        return new

    def _dispute_conjunct(self, lhs: ELConcept, conjunct: ELConcept, oracle: Oracle,
                          event: RepairEvent) -> bool:
        """Dispute one right-hand conjunct *conjunct* of *lhs*; returns whether anything
        new was refuted.

        For a compound existential ``∃r.(F₁ ⊓ … ⊓ Fₖ)``, ask each filler part ``C ⊑ ∃r.Fᵢ``
        first: if any part is denied, refute those parts without asking the compound (which
        also catches bad fillers the model misreads as true in compound form).  Only if every
        part is confirmed, ask the compound itself to catch impossible combinations
        (e.g. ``Bird ⊑ ∃has_part.(Backbone ⊓ Wing)`` where each part holds separately).
        """
        q = GCI(lhs, conjunct)
        if oracle.is_refuted(q):
            return False
        if conjunct.existentials:
            (role, filler), = conjunct.existentials
            parts = rhs_conjuncts(filler)
            if len(parts) > 1:
                candidates = [GCI(lhs, ELConcept(existentials={(role, p)})) for p in parts]
                denied = [pq for pq in candidates if not oracle.is_refuted(pq) and self.is_denied(pq, oracle, event)]
                if denied:
                    new = False
                    for pq in denied:
                        if self.record_refutation(pq, oracle, event):
                            new = True
                    return new
        if not self.is_denied(q, oracle, event):
            return False
        return self.record_refutation(q, oracle, event)

    def is_denied(self, q: GCI, oracle: Oracle, event: RepairEvent) -> bool:
        """Whether the teacher denies *q* when asked on its own (``MQ_without_H``)."""
        return not oracle.MQ_without_H(q)

    def record_refutation(self, q: GCI, oracle: Oracle, event: RepairEvent) -> bool:
        """3. Record *q* as refuted (``oracle.refute``).  Returns True iff *q* was newly added."""
        if not oracle.refute(q):
            return False
        event["refuted"].append(str(q))
        k = self.refutations_to_persist
        if k > 1 and oracle.refutation_counts[q] == k:
            event.setdefault("notes", []).append(("permanent", f"{q}  (refuted {k}×)"))
            logger.info("Refutation of %s lasts the run: refuted %d times.", q, k)
        return True

    def enforce(self, H: Hypothesis, oracle: Oracle, event: RepairEvent) -> None:
        """4. Weaken *H* until it entails no refuted statement."""
        cap = self.enforce_rounds
        self.weaken(H, oracle, event)
        for _ in range(cap):
            left = [n for n in oracle.refuted if H.entails(n)]
            if not left:
                return
            J = self.select_culprits(H, left[0])
            event["culprits"] += [str(h) for h in J if str(h) not in event["culprits"]]
            if not self.dispute(J, oracle, event):
                event["still_entailed"] = [str(n) for n in left]
                logger.warning("Repair: H still entails the refuted %s; nothing in %s was denied.", left[0], J)
                return
            self.weaken(H, oracle, event)

        # Cap reached: record remaining refuted entailments so the outcome does not read "repaired".
        # A later repair that refutes something tries again: enforce looks at all of 𝑅.
        left = [n for n in oracle.refuted if H.entails(n)]
        if left:
            event["still_entailed"] = [str(n) for n in left]
            logger.warning("Repair: H still entails the refuted %s after %d rounds.", left[0], cap)

    def weaken(self, H: Hypothesis, oracle: Oracle, event: RepairEvent) -> bool:
        """Drop from *H* every conjunct that implies a refuted statement.
        Returns whether H changed."""
        axioms = set(H.axioms)
        changed = False
        for g in sorted(H.axioms, key=str):
            weaker, dropped = self._drop_refuted_conjuncts(g, oracle)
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

    def _weaken_part(self, lhs: ELConcept, part: ELConcept, oracle: Oracle,
                     wrap=lambda c: c) -> Optional[ELConcept]:
        """Recursively prune refuted sub-parts inside an existential filler when
        ``prune_fillers`` is enabled; returns None when the whole part must be dropped."""
        if not oracle.is_refuted(GCI(lhs, wrap(part))):
            return part
        if part.existentials:
            (role, filler), = part.existentials
            kept = []
            for sp in rhs_conjuncts(filler):
                w = self._weaken_part(
                    lhs, sp, oracle,
                    wrap=lambda inner, r=role, outer=wrap: outer(ELConcept(existentials=frozenset({(r, inner)}))),
                )
                if w is not None:
                    kept.append(w)
            if kept:
                candidate = ELConcept(existentials=frozenset({(role, conjoin(kept))}))
                if not oracle.is_refuted(GCI(lhs, wrap(candidate))):
                    return candidate
        return None

    def _drop_refuted_conjuncts(self, gci: GCI, oracle: Oracle) -> tuple[Optional[GCI], bool]:
        """Return *(weaker_or_None, changed)* after dropping right-hand conjuncts
        that imply a refuted statement (or pruning inside existential fillers when
        ``prune_fillers`` is enabled)."""
        parts = rhs_conjuncts(gci.rhs)
        if not self.prune_fillers:
            keep = [c for c in parts if not oracle.is_refuted(GCI(gci.lhs, c))]
            if len(keep) == len(parts):
                return gci, False
            return (GCI(gci.lhs, conjoin(keep)) if keep else None), True
        keep = []
        changed = False
        for c in parts:
            w = self._weaken_part(gci.lhs, c, oracle)
            if w is None:
                changed = True
            else:
                if w != c:
                    changed = True
                keep.append(w)
        if not changed:
            return gci, False
        return (GCI(gci.lhs, conjoin(keep)) if keep else None), True

    def resolve_proposal(self, H: Hypothesis, proposal: GCI, oracle: Oracle, event: RepairEvent) -> RepairExit:
        """5. The repair's exit for *proposal* π after weakening *H*: ``CONFIRMED`` when H now
        misses π and the teacher confirms it on its own (``repair_from_proposal`` then hands
        it back, to be learned in this round)."""
        if H.entails(proposal):
            return RepairExit.STILL_IMPLIED
        if oracle.MQ_without_H(proposal):
            event["queued"] = True
            return RepairExit.CONFIRMED
        return RepairExit.DENIED


# ---------------------------------------------------------------------------
# A run without repair, and the repairer of a run
# ---------------------------------------------------------------------------

class Repairer(Protocol):
    """What ``learning_loop_controller.LearningLoopController`` calls (``HypothesisRepairer``, ``NoOpRepairer``):
    each entry point takes the current H and the teacher, and returns what it did."""

    enabled: bool                       # False: a run without repair (no EQ gets the callback)

    def repair_from_proposal(self, H: Hypothesis, proposal: GCI, oracle: Oracle, eq: int) -> RepairResult: ...
    def weaken_counterexample(self, gci: GCI, oracle: Oracle,
                              eq: int) -> tuple[Optional[GCI], Optional[RepairEvent]]: ...
    def lift_refutations(self, oracle: Oracle, eq: int) -> Optional[RepairEvent]: ...


class NoOpRepairer:
    """Null Object used when hypothesis repair is disabled: H and the counterexamples stay
    as they are, and no EQ gets the repair callback (``enabled``).

    Eliminates ``if repairer is not None`` checks throughout ``el_algorithm.py``.
    """

    enabled = False

    def repair_from_proposal(self, H: Hypothesis, proposal: GCI, oracle: Oracle, eq: int) -> RepairResult:
        return RepairResult(False, RepairExit.UNCHANGED)       # no repair: H stays as it is

    def weaken_counterexample(self, gci: GCI, oracle: Oracle,
                              eq: int) -> tuple[Optional[GCI], Optional[RepairEvent]]:
        return gci, None

    def lift_refutations(self, oracle: Oracle, eq: int) -> Optional[RepairEvent]:
        return None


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


# ---------------------------------------------------------------------------
# What the entry points return
# ---------------------------------------------------------------------------

class RepairExit(StrEnum):
    """Which way a repair leaves (its event's "exit", ``RepairResult.exit``): the learning
    loop chart's three edges out of the repair, with the reason for "H changed".  The
    values are what logs, reports and the result JSON show."""

    CONFIRMED = "π confirmed: H now misses it and the model confirms it, learned in this round"
    STILL_IMPLIED = "H changed: H still implies π, nothing to learn"
    DENIED = "H changed: H now misses π, but the model denies it"
    UNCHANGED = "H unchanged"


@dataclass(frozen=True)
class RepairResult:
    """What one repair did (``HypothesisRepairer.repair_from_proposal``; a teacher gets it from
    ``Oracle.repair_proposal``): whether H changed, how the repair left (a ``RepairExit``),
    when the exit is ``CONFIRMED`` the proposal to learn in this round, and the repair's
    event (None when H misses the proposal: nothing to repair)."""

    changed: bool
    exit: RepairExit
    confirmed: Optional[GCI] = None
    event: Optional[RepairEvent] = None
    culprits: tuple[GCI, ...] = ()


class RepairEvent(TypedDict, total=False):
    """What one repair step did, returned with it; the learning loop keeps them in order
    (``LearningResult.repairs``) and the report prints them (``print_repairs``)."""

    eq: int                       # the EQ it belongs to
    proposal: str                 # π, or what else was repaired from, in brackets
    culprits: list[str]
    refuted: list[str]
    weakened: list[str]
    still_entailed: list[str]
    queued: bool                  # the proposal was confirmed (the key's name is from when it was queued)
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
