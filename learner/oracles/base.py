"""
Oracle abstract base class, oracle exceptions, the EQ's answer (``EQAnswer``), and MQ
step tracking (which step of the algorithm asked an MQ: only for the log and the report).

Defines the teacher interface (``Oracle``) used by ``learner/el_algorithm.py``
and ``learner/repair.py``, along with the steps of the algorithm (``Step``) and the
context manager (``step``) that tags membership queries with the step asking them,
for ``Oracle.mq_by_step`` and ``LLMOracle.query_stats``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Callable, Iterator, Optional

from learner.el_types import GCI, gci_implies
from learner.hypothesis import HReasoner

if TYPE_CHECKING:
    from learner.repair import RepairResult

# ---------------------------------------------------------------------------
# MQ step tracking: only for the log and the report
# ---------------------------------------------------------------------------
# Which step of the algorithm is asking, so that the oracle can count its MQs by step
# (``Oracle.mq_by_step``, and the LLM oracle's query statistics) for the report's
# "MQs by step" line and result.json.  Nothing in learning depends on it.  The learner
# marks a step with ``step(Step.X)`` around a block, or ``in_step(Step.X, MQ)`` around
# an MQ callable; the innermost step counts.
class Step(StrEnum):
    """A step of the algorithm, as the log and the report name it."""
    PHASE_1 = "Phase 1"
    EQ = "EQ"
    NORMALISATION = "normalisation"
    SATURATION = "saturation"
    SIBLING_MERGE = "sibling merge"
    DECOMPOSITION = "decomposition"
    LEFT_DECOMPOSITION = "left decomposition"
    LEFT_DESATURATION = "left desaturation"
    REPAIR = "repair"
    OTHER = "other"                     # outside the algorithm's steps


STEPS = tuple(Step)                     # the order the report lists them in
_current_step: ContextVar[Step] = ContextVar("el_learner_step", default=Step.OTHER)


@contextmanager
def step(name: Step) -> Iterator[None]:
    """MQs asked inside this block count towards step *name*."""
    token = _current_step.set(name)
    try:
        yield
    finally:
        _current_step.reset(token)


def current_step() -> Step:
    """The step asking now (``step``), ``Step.OTHER`` outside the algorithm."""
    return _current_step.get()


def in_step(name: Step, MQ: Callable[[GCI], bool]) -> Callable[[GCI], bool]:
    """*MQ*, counted towards step *name*."""
    def asked(gci: GCI) -> bool:
        with step(name):
            return MQ(gci)
    return asked


# ---------------------------------------------------------------------------
# Oracle exceptions, the EQ's answer, & abstract base class
# ---------------------------------------------------------------------------

class OracleError(ValueError):
    """
    The oracle cannot give a usable answer: e.g. an LLM whose reply does not
    parse, or which keeps naming counterexamples it then rejects.
    ``learn_el_terminology`` stops on it with a warning and returns the H
    learned so far, instead of losing it to an exception.
    """


class EQAnswerKind(StrEnum):
    """How an EQ ended (``EQAnswer.kind``)."""

    COUNTEREXAMPLE = "counterexample"   # a GCI that O entails and H does not
    COMPLETE = "complete"               # H ≡ O: the teacher names no counterexample
    REPAIRED = "repaired"               # a repair during the EQ changed H, so the EQ ended (runs with repair)


@dataclass(frozen=True)
class EQAnswer:
    """The teacher's answer to one EQ (``Oracle.EQ``).

    *counterexample*: with ``COUNTEREXAMPLE``, the counterexample; with ``REPAIRED``, the
    proposal the repair confirmed (H now misses it and the teacher confirmed it on its
    own), to learn in this round, or None.
    """

    kind: EQAnswerKind
    counterexample: Optional[GCI] = None


class Oracle(ABC):
    """
    The teacher: it knows the target terminology O and answers the learner's queries.
    The whole interface, grouped by who uses it:

    A teacher implements
      signature            Σ_O, the atomic concept names in O (the learner gets them
                           upfront).
      h_reasoner           the reasoner over H the teacher was set up with; the
                           learner's ``Hypothesis`` keeps it in step with H.
      _MQ(gci)             does O entail *gci*?  (behind ``MQ``)
      _EQ(H)               a GCI entailed by O but not by H, or None if H ≡ O or a
                           repair during it changed H (behind ``EQ``).
      and may extend       ``start_run`` (more per-run state), ``_MQ_without_H`` (when
                           its MQs consult H).

    The learner (``learn_el_terminology``) calls
      start_run()          before learning: zero the counts, forget the previous run.
      MQ(gci)              membership query: counts it, answers no to what implies a
                           refuted statement, else asks ``_MQ``.
      EQ(H, repair)        equivalence query: counts it, asks ``_EQ`` and answers with an
                           ``EQAnswer``: a counterexample, complete, or repaired.  In a
                           run with repair, *repair* is the learner's per-proposal repair
                           callback for this EQ (``repair_proposal``).
      mq_count, eq_count   the counts, for the events and the report; ``mq_by_step``
                           counts the MQs by the step of the algorithm asking (``Step``).

    The repair step (``learner/repair.py``) uses
      MQ_without_H(gci)    the teacher's answer to *gci* on its own, without H (behind it:
                           ``_MQ_without_H``, defaulting to ``_MQ``).
      refute(gci)          record *gci* as refuted in ``refuted`` (returns True if new).
      refuted              the statements it refuted; every later MQ answers no to a
                           GCI that implies one.
      refutation_counts    how often each statement was refuted this run (a refutation
                           lifted and made again counts again).

    A teacher may call, during its EQ or in an MQ it asks without ``MQ``
      repair_proposal(gci) repair H from a proposal *gci* that already follows from H;
                           if the returned ``RepairResult.changed`` is True, the teacher
                           ends this EQ (``_EQ`` returns None; ``EQ`` answers REPAIRED).
      repairing            whether this EQ has the learner's repair callback.
      is_refuted(gci)      whether *gci* implies a refuted statement.
      count_mq()           count an MQ asked without ``MQ``.

    Overriding ``MQ`` or ``EQ`` itself would bypass the counts and the refuted
    statements.  Each run starts from scratch (``start_run``); what it leaves stays
    readable afterwards, for the report.
    """

    def __init__(self) -> None:
        self.mq_count: int = 0
        self.eq_count: int = 0
        self.mq_by_step: Counter = Counter()
        self._new_repair_state()

    def reset_counts(self) -> None:
        """Reset MQ and EQ call counters to zero."""
        self.mq_count = 0
        self.eq_count = 0
        self.mq_by_step = Counter()

    def _new_repair_state(self) -> None:
        """The repair step's per-run state, kept on the oracle (see ``learner/repair.py``):

        refuted      statements the repair step refuted; every later MQ answers no
                     to a GCI that implies one (``is_refuted``)
        refutation_counts
                     how often each statement was refuted this run (the repair step
                     lifts refutations below its threshold before each EQ)

        The learner's repair callback is not kept here: it comes with each EQ (``EQ``);
        nor are the repair events: the learner keeps them (``LearningResult.repairs``).
        """
        self.refuted: list[GCI] = []
        self.refutation_counts: Counter = Counter()
        self._repair_handler: Optional[Callable[[GCI], RepairResult]] = None

    def start_run(self) -> None:
        """Called by ``learn_el_terminology`` before it learns: forget whatever a previous
        run on this oracle left behind, so that a second run on the same oracle object
        goes as on a fresh one.  Zeroes the call counts and starts the repair step's
        state afresh (the refuted statements).  An oracle with more per-run
        state (prompt feedback, the masked phase) extends this; H and its reasoner start
        afresh with the learner's ``Hypothesis``.  Kept: what holds across runs, such as
        cached answers.  The state stays readable after the run, for the report."""
        self.reset_counts()
        self._new_repair_state()

    def count_mq(self) -> None:
        """Count one MQ, towards the current step."""
        self.mq_count += 1
        self.mq_by_step[current_step()] += 1

    @property
    @abstractmethod
    def signature(self) -> set[str]:
        """
        Σ_O – the set of atomic concept names in the target ontology O.
        The learner is given this upfront as background knowledge.
        """

    def is_refuted(self, gci: GCI) -> bool:
        """Whether *gci* implies a statement refuted by the repair step."""
        return any(gci_implies(gci, n) for n in self.refuted)

    def refute(self, gci: GCI) -> bool:
        """Record *gci* as refuted (``self.refuted``).  Returns True iff *gci* was newly added."""
        if gci in self.refuted:
            return False
        self.refuted.append(gci)
        self.refutation_counts[gci] += 1
        return True

    def release_refuted(self, gci: GCI) -> list[GCI]:
        """Remove from ``self.refuted`` every refuted statement implied by *gci*
        and return the released statements."""
        released = [n for n in self.refuted if gci_implies(gci, n)]
        if released:
            self.refuted[:] = [n for n in self.refuted if n not in released]
        return released

    def MQ(self, gci: GCI) -> bool:
        """
        Membership query: return True iff O entails the given GCI.

        Increments ``mq_count`` and delegates to ``_MQ``.  A GCI that implies a
        statement the repair step refuted (``refuted``, ``learner.repair``) is
        answered no without asking.
        """
        self.count_mq()
        if self.is_refuted(gci):
            return False
        return self._MQ(gci)

    # --- For the repair step (learn_el_terminology(repair=True), not in the paper) ---

    def MQ_without_H(self, gci: GCI) -> bool:
        """The teacher's answer to *gci* asked on its own, without anything it knows
        about H (the counterpart of ``H_MQ``, which asks H alone).  The repair step asks
        it: an MQ that consults H answers yes to whatever H entails, so a wrong axiom of
        H could never be disputed through it.

        Counts the query, answers no to what implies a refuted statement, and delegates
        to ``_MQ_without_H``."""
        self.count_mq()
        if self.is_refuted(gci):
            return False
        return self._MQ_without_H(gci)

    def _MQ_without_H(self, gci: GCI) -> bool:
        """Oracle-specific MQ without H; defaults to ``_MQ`` for teachers whose MQs do
        not consult H.  An oracle whose MQs consult H (the LLM oracle) overrides this."""
        return self._MQ(gci)

    @property
    def repairing(self) -> bool:
        """Whether the EQ running now has the learner's repair callback (a run with repair)."""
        return self._repair_handler is not None

    def repair_proposal(self, gci: GCI) -> Optional[RepairResult]:
        """Ask the learner's repair callback to repair H from *gci* (a proposal that
        already follows from H).  Returns what the repair did (``RepairResult``: whether
        H changed, how the repair left, the proposal if it confirmed it), or None when
        repair is disabled for this EQ."""
        if self._repair_handler is None:
            return None
        return self._repair_handler(gci)

    def EQ(
        self,
        hypothesis: set[GCI],
        repair: Optional[Callable[[GCI], RepairResult]] = None,
    ) -> EQAnswer:
        """
        Equivalence query: given the current hypothesis H, answer (an ``EQAnswer``)
          - ``COUNTEREXAMPLE``: a *positive* counterexample, a GCI entailed by O but not by H;
          - ``COMPLETE``: H ≡ O;
          - ``REPAIRED``: a repair during this EQ changed H, so the EQ ended (with the
            proposal the repair confirmed, if it confirmed one).

        *repair* is the learner's per-proposal repair callback in a run with repair:
        during this EQ, ``repair_proposal(gci)`` calls it.  ``_EQ`` returns None both when
        H is complete and after a repair that changed H; the answer tells them apart from
        what the callback returned.

        Increments ``eq_count`` and delegates to ``_EQ``.  An ``OracleError`` (no usable
        answer) propagates.
        """
        self.eq_count += 1
        repaired = False                       # a repair during this EQ changed H
        confirmed: Optional[GCI] = None        # the first proposal a repair confirmed

        def handler(gci: GCI) -> RepairResult:
            nonlocal repaired, confirmed
            result = repair(gci)
            repaired = repaired or result.changed
            if confirmed is None:
                confirmed = result.confirmed
            return result

        self._repair_handler = handler if repair is not None else None
        try:
            counterexample = self._EQ(hypothesis)
        finally:
            self._repair_handler = None
        if repaired:
            return EQAnswer(EQAnswerKind.REPAIRED, confirmed)
        if counterexample is None:
            return EQAnswer(EQAnswerKind.COMPLETE)
        return EQAnswer(EQAnswerKind.COUNTEREXAMPLE, counterexample)

    @abstractmethod
    def _MQ(self, gci: GCI) -> bool:
        """Oracle-specific membership query implementation."""

    @abstractmethod
    def _EQ(self, hypothesis: set[GCI]) -> Optional[GCI]:
        """Oracle-specific equivalence query implementation."""

    @property
    @abstractmethod
    def h_reasoner(self) -> HReasoner:
        """
        The reasoner over H that this oracle was set up with: ``add``, ``reset``,
        and a call answering H ⊨ α (ELK, ``utils.reasoning.elk_reasoner.ELKReasoner``;
        the EL closure is not computable by structural inspection alone).

        The learner wraps it in a ``Hypothesis``, the only thing that changes it: a
        run starts it on H, adds each GCI added to H, and resets it when the repair
        step weakens H.  The oracle may ask it (the LLM oracle's MQs skip what H
        already implies) but does not change it.
        """
