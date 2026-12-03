"""
The hypothesis H: the learner's current terminology, and an EL reasoner kept in
step with it.

Every change to H during a run goes through ``Hypothesis``: the learning loop adds
to it (Phase 1, decomposition links, each O-essential α) and the repair step
replaces it (weakened or removed axioms).  Each change also updates the reasoner
that answers "H ⊨ α?", so no other code has to keep the two in step, and counts in
``Hypothesis.version``, so whoever needs to can tell whether H changed since it last
looked (the learning loop's progress guard).  The reasoner is the one the oracle was
set up with (``Oracle.h_reasoner``).
"""

from __future__ import annotations

from typing import Iterable, Iterator, Protocol

from learner.el_types import GCI


class HReasoner(Protocol):
    """What ``Hypothesis`` needs from a reasoner over H, such as ELK
    (``utils.reasoning.elk_reasoner.ELKReasoner``)."""

    def add(self, gci: GCI) -> None: ...
    def reset(self, axioms: Iterable[GCI]) -> None: ...
    def __call__(self, gci: GCI) -> bool: ...


class Hypothesis:
    """H: its axioms, a reasoner kept in step with them, and how often H changed.

    The axioms are the set the caller passed, changed in place, so the caller can
    read H afterwards (``learn_el_terminology`` after an ``OracleError``; tests).
    The reasoner starts on them: a run starts from the H it is given.  *version*
    counts the changes since (``add``, ``replace``).
    """

    def __init__(self, axioms: set[GCI], reasoner: HReasoner) -> None:
        self.axioms = axioms
        self._reasoner = reasoner
        self.version = 0
        reasoner.reset(axioms)

    def add(self, gci: GCI) -> None:
        """Add *gci* to H."""
        self.axioms.add(gci)
        self._reasoner.add(gci)
        self.version += 1

    def replace(self, axioms: Iterable[GCI]) -> None:
        """Make H exactly *axioms*: the repair step weakened or removed some of its axioms."""
        new = set(axioms)
        self.axioms.clear()
        self.axioms.update(new)
        self._reasoner.reset(self.axioms)
        self.version += 1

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

    @staticmethod
    def minimise(axioms: Iterable[GCI]) -> set[GCI]:
        """Return *axioms* without structurally redundant GCIs (Line 12 of Algorithm 1).

        Removes any GCI whose RHS is structurally subsumed by another GCI in *axioms*
        with the same LHS (e.g. an atomic subsumption ``A ⊑ B`` absorbed by
        ``A ⊑ B ⊓ C`` added during refinement).
        """
        H_set = set(axioms)

        def _subsumed(g: GCI) -> bool:
            for other in H_set:
                if other == g:
                    continue
                if (other.lhs == g.lhs
                        and g.rhs.atoms <= other.rhs.atoms
                        and g.rhs.existentials <= other.rhs.existentials):
                    return True
            return False

        return {g for g in H_set if not _subsumed(g)}

