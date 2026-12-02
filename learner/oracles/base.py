"""
Oracle abstract base class, oracle exceptions, and MQ step tracking (which step of
the algorithm asked an MQ: only for the log and the report).

Defines the teacher interface (``Oracle``) used by ``learner/el_algorithm.py``
and ``learner/repair.py``, along with the steps of the algorithm (``Step``) and the
context manager (``step``) that tags membership queries with the step asking them,
for ``Oracle.mq_by_step`` and ``LLMOracle.query_stats``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from contextlib import contextmanager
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
_step = Step.OTHER


@contextmanager
def step(name: Step) -> Iterator[None]:
    """MQs asked inside this block count towards step *name*."""
    global _step
    outer, _step = _step, name
    try:
        yield
    finally:
        _step = outer


def current_step() -> Step:
    """The step asking now (``step``), ``Step.OTHER`` outside the algorithm."""
    return _step


def in_step(name: Step, MQ: Callable[[GCI], bool]) -> Callable[[GCI], bool]:
    """*MQ*, counted towards step *name*."""
    def asked(gci: GCI) -> bool:
        with step(name):
            return MQ(gci)
    return asked


# ---------------------------------------------------------------------------
# Oracle exceptions & abstract base class
# ---------------------------------------------------------------------------

class OracleError(ValueError):
    """
    The oracle cannot give a usable answer: e.g. an LLM whose reply does not
    parse, or which keeps naming counterexamples it then rejects.
    ``learn_el_terminology`` stops on it with a warning and returns the H
    learned so far, instead of losing it to an exception.
    """


class HRepaired(Exception):
    """Raised by a teacher's EQ after ``Oracle.repair_now()`` reported that the repair
    step changed H: the EQ ends without a counterexample (one would be about the old H).
    The learner goes on with the next round, whose EQ shows the repaired H."""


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
      _EQ(H)               a GCI entailed by O but not by H, or None if H ≡ O
                           (behind ``EQ``).
      and may extend       ``start_run`` (more per-run state), ``direct_MQ`` (when its
                           MQs consult H), ``failed_eq_repaired`` (when its EQs remember
                           failed ones).

    The learner (``learn_el_terminology``) calls
      start_run()          before learning: zero the counts, forget the previous run.
      MQ(gci)              membership query: counts it, answers no to what implies a
                           refuted statement, else asks ``_MQ``.
      EQ(H, repair)        equivalence query: counts it and asks ``_EQ``.  In a run
                           with repair, *repair* is the learner's repair handler for
                           this EQ (``repair_now``).
      failed_eq_repaired() an EQ gave no usable counterexample, but the repair step
                           changed H.
      mq_count, eq_count   the counts, for the events and the report; ``mq_by_step``
                           counts the MQs by the step of the algorithm asking (``Step``).

    The repair step (``learner/repair.py``) uses
      direct_MQ(gci)       the teacher's answer to *gci* on its own, without H.
      refuted              the statements it refuted; every later MQ answers no to a
                           GCI that implies one.
      take_followed_from_H()  the proposals that already followed from H, since the
                           last call.
      repair_log           one event per repair, for the report.

    A teacher may call, during its EQ or in an MQ it asks without ``MQ``
      record_followed_from_H(gci)  a proposal that already followed from H.
      repair_now()         repair H at once; a teacher told that H changed ends its EQ
                           by raising ``HRepaired``.
      repairing            whether this EQ has the learner's repair handler.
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

        refuted          statements the repair step refuted; every later MQ answers no
                         to a GCI that implies one (``is_refuted``)
        followed_from_H  counterexample proposals that already followed from H, waiting
                         for the repair step (``record_followed_from_H``)
        repair_log       one event per repair, for the report

        The learner's repair handler is not kept here: it comes with each EQ (``EQ``).
        """
        self.refuted: list[GCI] = []
        self.followed_from_H: list[GCI] = []
        self.repair_log: list[dict] = []
        self._repair_handler: Optional[Callable[[], RepairResult]] = None

    def start_run(self) -> None:
        """Called by ``learn_el_terminology`` before it learns: forget whatever a previous
        run on this oracle left behind, so that a second run on the same oracle object
        goes as on a fresh one.  Zeroes the call counts and starts the repair step's
        state afresh (refuted statements, proposals that followed from H, the repair log).
        An oracle with more per-run state (prompt feedback, the masked phase) extends
        this; H and its reasoner start afresh with the learner's ``Hypothesis``.  Kept:
        what holds across runs, such as cached answers.  The state stays readable after
        the run, for the report."""
        self.reset_counts()
        self._new_repair_state()

    def count_mq(self) -> None:
        """Count one MQ, towards the current step."""
        self.mq_count += 1
        # Set here too: subclasses that skip __init__ (tests) still count.
        self.__dict__.setdefault("mq_by_step", Counter())[current_step()] += 1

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

    def direct_MQ(self, gci: GCI) -> bool:
        """The teacher's answer to *gci* asked on its own, without anything it knows
        about H.  An oracle whose MQs consult H (the LLM oracle's H layer) overrides
        this; for the others it is the MQ."""
        return self.MQ(gci)

    def failed_eq_repaired(self) -> None:
        """Called when an EQ gave no usable counterexample but the repair step changed H
        with its proposals, so the learner counts it as progress, not as a failed EQ.  An
        oracle that tells its next EQ about failed ones (the LLM oracle) forgets this one."""

    @property
    def repairing(self) -> bool:
        """Whether the EQ running now has the learner's repair handler (a run with repair)."""
        return self._repair_handler is not None

    def record_followed_from_H(self, gci: GCI) -> None:
        """Record a counterexample proposal that already followed from H, for the repair
        step.  Recorded only during an EQ with the learner's repair handler: without
        repair nothing takes them (code review 2026-12-01, 31: the list only grew)."""
        if self.repairing:
            self.followed_from_H.append(gci)

    def repair_now(self) -> Optional[RepairResult]:
        """Repair H at once from the proposals recorded so far (``record_followed_from_H``),
        with the handler the learner passed to this EQ.  Returns whether H changed and how
        the repair left (``learner.repair``), or None when the EQ has no handler (repair is
        off).  A teacher told that H changed ends its EQ by raising ``HRepaired``."""
        if self._repair_handler is None:
            return None
        return self._repair_handler()

    def take_followed_from_H(self) -> list[GCI]:
        """The counterexample proposals since the last call that already followed from
        H (an oracle that can make them records them in ``followed_from_H``)."""
        out = list(self.followed_from_H)
        self.followed_from_H = []
        return out

    def EQ(self, hypothesis: set[GCI], repair: Optional[Callable[[], RepairResult]] = None) -> Optional[GCI]:
        """
        Equivalence query: given the current hypothesis H, return either:
          - A *positive* counterexample: a GCI entailed by O but not by H, or
          - None, meaning H ≡ O and learning is complete.

        *repair* is the learner's repair handler in a run with repair: during this EQ,
        ``repair_now()`` calls it.

        Increments ``eq_count`` and delegates to ``_EQ``.
        """
        self.eq_count += 1
        self._repair_handler = repair
        try:
            return self._EQ(hypothesis)
        finally:
            self._repair_handler = None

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
        and a call answering H ⊨ α (ELK, ``utils.hypothesis_reasoner.HypothesisReasoner``;
        the EL closure is not computable by structural inspection alone).

        The learner wraps it in a ``Hypothesis``, the only thing that changes it: a
        run starts it on H, adds each GCI added to H, and resets it when the repair
        step weakens H.  The oracle may ask it (the LLM oracle's MQs skip what H
        already implies) but does not change it.
        """
