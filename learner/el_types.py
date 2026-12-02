"""
Core EL description-logic data structures and stateless structural helpers.

This module has zero internal project dependencies so both ``learner/`` and
``utils/`` can import EL concepts, GCIs, and pure structural operations without
coupling to oracles or the learning loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable, Iterable, Iterator, Tuple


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


# A position in a concept tree: the (role, filler) steps from the root to a node,
# () for the root.  Within a node the existentials are a set, so each step is
# unique and a path names exactly one position, however the tree shares objects.
TreePath = Tuple[Tuple[str, ELConcept], ...]


def remove_subtree(root: ELConcept, path: TreePath, role: str, sub_to_remove: ELConcept) -> ELConcept:
    """
    *root* without the conjunct ∃role.sub_to_remove of the node at *path*.  Only
    that position changes, also when an equal subtree occurs elsewhere in *root*.
    """
    if not path:
        return ELConcept(root.atoms, root.existentials - {(role, sub_to_remove)})
    head, rest = path[0], path[1:]
    r, child = head
    return ELConcept(
        root.atoms,
        (root.existentials - {head}) | {(r, remove_subtree(child, rest, role, sub_to_remove))},
    )


def replace_successor(d: ELConcept, role: str, old: ELConcept, new: ELConcept) -> ELConcept:
    """Node *d* with the subtree of its *role*-successor changed from *old* to *new*: the
    conjunct ∃role.old of *d* becomes ∃role.new (one conjunct, if *d* already has ∃role.new)."""
    return ELConcept(d.atoms, (d.existentials - {(role, old)}) | {(role, new)})


# The rules change one node d of a concept's tree and ask the MQ about the whole concept
# C′ that results.  The Java ExactLearner edits its tree in place and converts the whole
# tree for the MQ; our concepts are immutable, so a walk down the tree carries a function
# ``in_tree``: ``in_tree(d′)`` is C′, the whole concept with the current node replaced
# by d′ (its nodes up to the root built anew).  At the root it is the identity.
InTree = Callable[[ELConcept], ELConcept]


def in_tree_below(in_tree: InTree, d: ELConcept, role: str, successor: ELConcept) -> InTree:
    """``in_tree`` for the *role*-successor of node *d* whose subtree is *successor*, from
    ``in_tree`` for *d*: a new subtree there gives the whole concept."""
    return lambda new: in_tree(replace_successor(d, role, successor, new))


def desaturate(concept: ELConcept, holds: Callable[[ELConcept], bool],
               _in_tree: InTree = lambda c: c) -> ELConcept:
    """
    Concept desaturation: try dropping each concept name from each node of *concept*'s
    tree, root first (names and r-successors in sorted order), and keep it dropped when
    ``holds`` still accepts the whole concept without it.  Later checks see the earlier
    drops, and the result is the concept the last accepted check was about.

    Left desaturation (Lemma 6) asks O, ``holds(C) = MQ(C ⊑ rhs)``
    (``learner.essentials.desaturate_left``); the LLM oracle asks H, to simplify a
    proposal to an equivalent one.  ``_in_tree`` is for the recursion (``in_tree_below``).
    """
    current = concept
    for name in sorted(concept.atoms):
        candidate = ELConcept(current.atoms - {name}, current.existentials)
        if holds(_in_tree(candidate)):
            current = candidate
    for role, successor in sorted(concept.existentials, key=existential_key):
        simplified = desaturate(successor, holds, in_tree_below(_in_tree, current, role, successor))
        current = replace_successor(current, role, successor, simplified)
    return current


def subsumed_without_axioms(c: ELConcept, d: ELConcept) -> bool:
    """c ⊑ d with no axioms at all (structural subsumption): every atom of d is in c,
    and every ∃r.F of d has an ∃r.F' in c with F' ⊑ F.  Then c ⊑ d holds in every
    ontology, so O ⊨ X ⊑ c implies O ⊨ X ⊑ d."""
    return d.atoms <= c.atoms and all(
        any(r == s and subsumed_without_axioms(f2, f) for s, f2 in c.existentials)
        for r, f in d.existentials
    )


def gci_implies(a: "GCI", b: "GCI") -> bool:
    """a ⊨ b with no axioms: b's left side is at least as specific as a's, and a's
    right side at least as specific as b's."""
    return subsumed_without_axioms(b.lhs, a.lhs) and subsumed_without_axioms(a.rhs, b.rhs)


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


def role_names(gcis: Iterable[GCI]) -> set[str]:
    """Every role name that occurs in an existential of the given GCIs."""
    roles: set[str] = set()

    def _walk(concept: ELConcept) -> None:
        for role, filler in concept.existentials:
            roles.add(role)
            _walk(filler)

    for gci in gcis:
        _walk(gci.lhs)
        _walk(gci.rhs)
    return roles


def all_statements(classes: Iterable[str], roles: Iterable[str], top: bool = False) -> Iterator[GCI]:
    """The four statement shapes over the given names (and ⊤ with ``top``), in a fixed order:
    A ⊑ B, A ⊓ B ⊑ C, B ⊑ ∃r.A and ∃r.A ⊑ B.  The paper's evaluation scores H on them
    (``utils.experiment.evaluation``); the ELK teacher also draws counterexamples from them.
    """
    # ⊤ is the empty conjunction: ⊤ ⊓ B is B, and ∃r.⊤ is an ordinary existential.
    cs = [ELConcept({c}) for c in sorted(classes)] + ([ELConcept()] if top else [])
    rs = sorted(roles)
    for a in cs:
        for b in cs:
            if a != b:
                yield GCI(a, b)
    for a, b in combinations(cs, 2):
        for c in cs:
            if c not in (a, b):
                yield GCI(ELConcept(a.atoms | b.atoms), c)
    for b in cs:
        for r in rs:
            for a in cs:
                yield GCI(b, ELConcept(existentials={(r, a)}))
    for a in cs:
        for r in rs:
            for b in cs:
                yield GCI(ELConcept(existentials={(r, a)}), b)


def minimise_hypothesis(H: Iterable[GCI]) -> set[GCI]:
    """
    Return *H* without its structurally redundant GCIs (Line 12 of Algorithm 1).

    Remove any GCI whose RHS is structurally subsumed by another GCI in H
    with the same LHS.  A GCI  A ⊑ B  is redundant when H also contains
    A ⊑ B ⊓ C ⊓ ...  because the stronger GCI entails the weaker one by
    conjunction elimination.  This prunes GCIs accumulated across iterations
    (e.g. atomic subsumptions from phase 1 that become absorbed by richer
    GCIs added during refinement).
    """
    H_set = set(H)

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
