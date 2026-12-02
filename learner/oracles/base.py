"""
Oracle abstract base class, oracle exceptions, and MQ step-tracking telemetry.

Defines the teacher interface (``Oracle``) used by ``learner/el_algorithm.py``,
along with the context manager (``step``) that tags membership queries by
algorithm phase for ``Oracle.mq_by_step`` and ``LLMOracle.query_stats``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from contextlib import contextmanager
from typing import Callable, Iterator, Optional

from learner.el_types import GCI

# The step of the algorithm that is asking, for counting MQs by step
# (Oracle.mq_by_step).  Set with ``step(name)``; the innermost step counts.
STEPS = (
    "Phase 1",
    "EQ",
    "normalisation",
    "saturation",
    "sibling merge",
    "decomposition",
    "left decomposition",
    "left desaturation",
)
_step = "other"


@contextmanager
def step(name: str) -> Iterator[None]:
    """MQs asked inside this block count towards step *name*."""
    global _step
    outer, _step = _step, name
    try:
        yield
    finally:
        _step = outer


def current_step() -> str:
    """The step asking now (``step``), "other" outside the algorithm."""
    return _step


def _in_step(name: str, MQ: Callable[[GCI], bool]) -> Callable[[GCI], bool]:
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


class Oracle(ABC):
    """
    Abstract base class defining the interface that any oracle must implement.
    In the learning framework, the oracle represents the "teacher" that knows
    the target terminology O.  The learner interacts with it through five
    members:

      1. signature        – Σ_O, the set of atomic concept names in O.
      2. MQ(gci)          – membership query: does O entail this GCI?
      3. EQ(H)            – equivalence query: given the current hypothesis
                            H, return a GCI entailed by O but not by H,
                            or None if H ≡ O.
      4. make_H_MQ(H)     – return a callable that answers H-entailment queries.
      5. on_H_add(gci)    – called after each GCI is added to H; use this to
                            keep any external H-reasoner in sync with H.

    Subclasses implement ``signature``, ``make_H_MQ`` and ``on_H_add`` directly,
    and MQ/EQ through ``_MQ`` / ``_EQ``; the public ``MQ`` / ``EQ`` wrappers
    count the calls and delegate.

    Call counts are tracked automatically.  After learning, inspect
    ``oracle.mq_count`` and ``oracle.eq_count``, and ``mq_by_step`` for the MQs
    by the step of the algorithm that asked them (``STEPS``).  Each run starts
    from scratch: ``learn_el_terminology`` calls ``start_run()`` first, which
    zeroes them and forgets the previous run's state.
    """

    def __init__(self) -> None:
        self.mq_count: int = 0
        self.eq_count: int = 0
        self.mq_by_step: Counter = Counter()

    def reset_counts(self) -> None:
        """Reset MQ and EQ call counters to zero."""
        self.mq_count = 0
        self.eq_count = 0
        self.mq_by_step = Counter()

    def start_run(self) -> None:
        """Called by ``learn_el_terminology`` before it learns: forget whatever a previous
        run on this oracle left behind, so that a second run on the same oracle object
        goes as on a fresh one.  Zeroes the call counts.  An oracle with more per-run
        state (an H-reasoner holding H, prompt feedback, the masked phase) extends this.
        Kept: what holds across runs, such as cached answers."""
        self.reset_counts()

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

    def MQ(self, gci: GCI) -> bool:
        """
        Membership query: return True iff O entails the given GCI.

        Increments ``mq_count`` and delegates to ``_MQ``.
        """
        self.count_mq()
        return self._MQ(gci)

    def EQ(self, hypothesis: set[GCI]) -> Optional[GCI]:
        """
        Equivalence query: given the current hypothesis H, return either:
          - A *positive* counterexample: a GCI entailed by O but not by H, or
          - None, meaning H ≡ O and learning is complete.

        Increments ``eq_count`` and delegates to ``_EQ``.
        """
        self.eq_count += 1
        return self._EQ(hypothesis)

    @abstractmethod
    def _MQ(self, gci: GCI) -> bool:
        """Oracle-specific membership query implementation."""

    @abstractmethod
    def _EQ(self, hypothesis: set[GCI]) -> Optional[GCI]:
        """Oracle-specific equivalence query implementation."""

    @abstractmethod
    def make_H_MQ(self, H: set[GCI]) -> Callable[[GCI], bool]:
        """
        Return a callable  H_MQ(gci) -> bool  that answers whether the current
        hypothesis H entails gci.

        A complete H-entailment check requires a DL reasoner (e.g. ELK via
        HypothesisReasoner); the EL closure is not computable by structural
        inspection alone.

        H is passed by reference; keep the returned callable in sync with H
        by implementing on_H_add to push each new GCI to the underlying reasoner.
        """

    @abstractmethod
    def on_H_add(self, gci: GCI) -> None:
        """
        Called by learn_el_terminology immediately after a GCI is added to H.

        Keep any external H-reasoner in sync so that make_H_MQ stays correct
        as H grows.  If no external state needs updating, implement as a no-op.
        """
