"""
The hypothesis H: the learner's current terminology, and an EL reasoner kept in
step with it.

Every change to H during a run goes through ``Hypothesis``: the learning loop adds
to it (Phase 1, decomposition links, each O-essential α) and the repair step
replaces it (weakened or removed axioms).  Each change also updates the reasoner
that answers "H ⊨ α?", so no other code has to keep the two in step.
"""

from __future__ import annotations

from typing import Callable, Iterable, Iterator, Optional, Protocol

from learner.el_types import GCI


class HReasoner(Protocol):
    """What ``Hypothesis`` needs from a reasoner over H, such as ELK
    (``utils.hypothesis_reasoner.HypothesisReasoner``)."""

    def add(self, gci: GCI) -> None: ...
    def reset(self, axioms: Iterable[GCI]) -> None: ...
    def __call__(self, gci: GCI) -> bool: ...


class Hypothesis:
    """H: its axioms, and a reasoner kept in step with them.

    The axioms are the set the caller passed, changed in place, so the caller can
    read H afterwards (``learn_el_terminology`` after an ``OracleError``; tests).
    """

    def __init__(self, axioms: set[GCI], reasoner: HReasoner) -> None:
        self.axioms = axioms
        self._reasoner = reasoner

    def add(self, gci: GCI) -> None:
        """Add *gci* to H."""
        self.axioms.add(gci)
        self._reasoner.add(gci)

    def replace(self, axioms: Iterable[GCI]) -> None:
        """Make H exactly *axioms*: the repair step weakened or removed some of its axioms."""
        new = set(axioms)
        self.axioms.clear()
        self.axioms.update(new)
        self._reasoner.reset(self.axioms)

    def entails(self, gci: GCI) -> bool:
        """H ⊨ *gci*."""
        return self._reasoner(gci)

    def entails_with(self, axioms: Iterable[GCI], gci: GCI) -> bool:
        """Whether *axioms* (a subset of H) entail *gci*; the reasoner holds H again
        afterwards.  The repair step finds justifications with it."""
        self._reasoner.reset(axioms)
        try:
            return bool(self._reasoner(gci))
        finally:
            self._reasoner.reset(self.axioms)

    def __iter__(self) -> Iterator[GCI]:
        return iter(self.axioms)

    def __len__(self) -> int:
        return len(self.axioms)

    def __contains__(self, gci: object) -> bool:
        return gci in self.axioms


class OracleHooks:
    """The reasoner over H of an oracle that keeps its own, reached through the
    oracle's ``make_H_MQ`` / ``on_H_add`` / ``on_H_replace``.

    *h_mq* answers for H itself when given (the repair step's tests pass one);
    otherwise ``make_H_MQ(H)``.  Once reset to a subset of H, it answers with
    ``make_H_MQ(subset)`` until it holds H again.
    """

    def __init__(self, oracle, axioms: set[GCI], h_mq: Optional[Callable[[GCI], bool]] = None) -> None:
        self._oracle = oracle
        self._axioms = axioms
        self._h_mq = h_mq if h_mq is not None else oracle.make_H_MQ(axioms)
        self._current = self._h_mq

    def add(self, gci: GCI) -> None:
        self._oracle.on_H_add(gci)

    def reset(self, axioms: Iterable[GCI]) -> None:
        self._oracle.on_H_replace(axioms)
        self._current = self._h_mq if axioms is self._axioms else self._oracle.make_H_MQ(axioms)

    def __call__(self, gci: GCI) -> bool:
        return self._current(gci)
