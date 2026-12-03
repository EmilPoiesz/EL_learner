"""
Core EL description-logic data structures and stateless structural algebra.

This module has zero internal project dependencies so both ``learner/`` and
``utils/`` can import EL concepts, GCIs, conjunction helpers, and structural
subsumption without coupling to oracles or the learning loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Tuple


@dataclass(frozen=True)
class ELConcept:
    """
    An EL concept expression.  We represent it in a *normalised* structural form:

      concept = (atoms, existentials)

    where
      atoms         – frozenset of atomic concept names (strings); the implicit
                      conjunction of named classes.  ∅ represents ⊤.
      existentials  – frozenset of (role_name, ELConcept) pairs; the ∃r.C parts.

    The full concept is the conjunction of all atoms and all existentials.

    Examples
    --------
    ⊤                    → ELConcept(frozenset(), frozenset())
    A                    → ELConcept(frozenset({"A"}), frozenset())
    A ⊓ ∃r.B             → ELConcept(frozenset({"A"}), frozenset({("r", ELConcept({"B"}, {}))}))
    A ⊓ B ⊓ ∃r.C         → ELConcept(frozenset({"A", "B"}), frozenset({("r", ELConcept({"C"}, {}))}))
    ∃r.(A ⊓ ∃s.B)        → ELConcept(frozenset(), frozenset({("r", ELConcept({"A"}, {("s", ELConcept({"B"}, {}))}))}))
    """
    atoms: frozenset[str] = field(default_factory=frozenset)
    existentials: frozenset[Tuple[str, "ELConcept"]] = field(default_factory=frozenset)

    def __post_init__(self):
        # Enforce immutable field types even when caller passes regular sets/lists.
        object.__setattr__(self, "atoms", frozenset(self.atoms))
        object.__setattr__(self, "existentials", frozenset(self.existentials))

    def __str__(self) -> str:
        parts = sorted(self.atoms)
        for role, filler in sorted(self.existentials, key=existential_key):
            parts.append(f"∃{role}.({filler})")
        if not parts:
            return "⊤"
        return " ⊓ ".join(parts)

    def is_atomic_in(self, signature: set[str]) -> bool:
        """Whether this concept is a single atomic concept name in *signature*."""
        return (
            len(self.atoms) == 1
            and not self.existentials
            and next(iter(self.atoms)) in signature
        )

    def __repr__(self) -> str:
        return f"ELConcept({str(self)})"


@dataclass(frozen=True)
class GCI:
    """
    A General Concept Inclusion  lhs ⊑ rhs.
    Both lhs and rhs are ELConcepts.
    """
    lhs: ELConcept
    rhs: ELConcept

    def __str__(self) -> str:
        return f"{self.lhs} ⊑ {self.rhs}"

    def __repr__(self) -> str:
        return f"GCI({str(self)})"


def existential_key(existential: Tuple[str, ELConcept]) -> Tuple[str, str]:
    """
    Sort key for (role, filler) pairs: role, then the filler's canonical string.

    Sets of strings iterate in an order that changes per process (hash
    randomisation), and so do frozensets of existentials.  Every loop whose
    order decides which queries are asked iterates ``sorted(...)`` with this
    key (and ``sorted(signature)`` for concept names), so a run's queries,
    query counts and result are the same in every process.
    """
    return existential[0], str(existential[1])


def rhs_conjuncts(concept: ELConcept) -> list[ELConcept]:
    """The conjuncts of a concept: each atom and each existential on its own."""
    return (
        [ELConcept({a}) for a in sorted(concept.atoms)]
        + [ELConcept(existentials={e}) for e in sorted(concept.existentials, key=existential_key)]
    )


def conjoin(parts: Iterable[ELConcept]) -> ELConcept:
    """Conjoin *parts* into a single ELConcept (empty iterable → ⊤)."""
    atoms: set[str] = set()
    existentials: set[Tuple[str, ELConcept]] = set()
    for part in parts:
        atoms |= part.atoms
        existentials |= part.existentials
    return ELConcept(frozenset(atoms), frozenset(existentials))


def subsumed_without_axioms(c: ELConcept, d: ELConcept) -> bool:
    """c ⊑ d with no axioms at all (structural subsumption): every atom of d is in c,
    and every ∃r.F of d has an ∃r.F' in c with F' ⊑ F.  Then c ⊑ d holds in every
    ontology, so O ⊨ X ⊑ c implies O ⊨ X ⊑ d."""
    return d.atoms <= c.atoms and all(
        any(r == s and subsumed_without_axioms(f2, f) for s, f2 in c.existentials)
        for r, f in d.existentials
    )


def gci_implies(a: GCI, b: GCI) -> bool:
    """a ⊨ b with no axioms: b's left side is at least as specific as a's, and a's
    right side at least as specific as b's."""
    return subsumed_without_axioms(b.lhs, a.lhs) and subsumed_without_axioms(a.rhs, b.rhs)
