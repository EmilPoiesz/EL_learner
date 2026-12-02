"""
Concepts, the test ontology, a small structural reasoner, and H-reasoners for
fake teachers, shared by the tests.
"""

from __future__ import annotations

from learner.el_types import ELConcept, GCI, subsumed_without_axioms
from learner.hypothesis import Hypothesis
from learner.oracles.base import Oracle
from learner.repair import HypothesisRepairer

# ---------------------------------------------------------------------------
# Shared concept constants   Σ = {A,B,C,D,E,F,G},  roles r, s
# ---------------------------------------------------------------------------

A   = ELConcept(atoms=frozenset({"A"}))
B   = ELConcept(atoms=frozenset({"B"}))
C   = ELConcept(atoms=frozenset({"C"}))
D   = ELConcept(atoms=frozenset({"D"}))
E   = ELConcept(atoms=frozenset({"E"}))
F   = ELConcept(atoms=frozenset({"F"}))
G   = ELConcept(atoms=frozenset({"G"}))
TOP = ELConcept()

rA   = ELConcept(existentials=frozenset({("r", A)}))
rC   = ELConcept(existentials=frozenset({("r", C)}))
rD   = ELConcept(existentials=frozenset({("r", D)}))
sF   = ELConcept(existentials=frozenset({("s", F)}))

AB    = ELConcept(atoms=frozenset({"A", "B"}))
CD    = ELConcept(atoms=frozenset({"C", "D"}))
BsF   = ELConcept(atoms=frozenset({"B"}), existentials=frozenset({("s", F)}))
rBsF  = ELConcept(existentials=frozenset({("r", BsF)}))
rC_rD = ELConcept(existentials=frozenset({("r", C), ("r", D)}))
rCD   = ELConcept(existentials=frozenset({("r", CD)}))

SIG = {"A", "B", "C", "D", "E", "F", "G"}

# Target ontology O — mirrors ontologies/test_minimal.ttl exactly.
TARGET_O: set[GCI] = {
    GCI(A, B),        # GCI 1
    GCI(A, rC),       # GCI 2
    GCI(B, rCD),      # GCI 3  (single ∃r.(C⊓D))
    GCI(B, rC),       # GCI 3a (entailed by GCI 3)
    GCI(B, rD),       # GCI 3b (entailed by GCI 3)
    GCI(AB, E),       # GCI 4
    GCI(rC, F),       # GCI 5
    GCI(G, E),        # GCI 6a
    GCI(G, sF),       # GCI 6b
    GCI(A, rBsF),     # GCI 7
    GCI(B, sF),       # GCI 8
}


def some(role: str, filler: ELConcept) -> ELConcept:
    return ELConcept(existentials=frozenset({(role, filler)}))


def entails(tbox, gci: GCI) -> bool:
    """tbox ⊨ gci for a small acyclic EL TBox: grow the left side's tree with every
    right side whose left side it matches (structurally), children first, until
    nothing changes; then check the right side structurally."""

    def grow(c: ELConcept, depth: int = 0) -> ELConcept:
        assert depth < 20, "cyclic TBox"
        for _ in range(50):
            c = ELConcept(c.atoms, frozenset((r, grow(f, depth + 1)) for r, f in c.existentials))
            atoms, exs = set(c.atoms), set(c.existentials)
            for ax in tbox:
                if subsumed_without_axioms(c, ax.lhs):
                    atoms |= ax.rhs.atoms
                    exs |= ax.rhs.existentials
            if atoms == c.atoms and exs == c.existentials:
                return c
            c = ELConcept(frozenset(atoms), frozenset(exs))
        raise AssertionError("no fixpoint")

    return subsumed_without_axioms(grow(gci.lhs), gci.rhs)


class FakeOracle(Oracle):
    """A base for hand-coded test teachers that answer ``MQ`` and ``EQ`` themselves
    (overriding them): it fills in the members every ``Oracle`` must have, so the
    learner can treat it as any teacher (e.g. call ``start_run``).  Subclasses set
    ``signature`` and ``h_reasoner``."""
    signature: set[str] = set()
    h_reasoner = None

    def _MQ(self, gci: GCI) -> bool:
        raise NotImplementedError("a FakeOracle answers MQ itself")

    def _EQ(self, hypothesis: set[GCI]):
        raise NotImplementedError("a FakeOracle answers EQ itself")


class MembershipReasoner:
    """An H-reasoner for fake teachers: H ⊨ α iff α ∈ H.  Lists every GCI added (``added``)."""

    def __init__(self):
        self.axioms: set[GCI] = set()
        self.added: list[GCI] = []

    def add(self, gci: GCI) -> None:
        self.axioms.add(gci)
        self.added.append(gci)

    def reset(self, axioms) -> None:
        self.axioms = set(axioms)

    def __call__(self, gci: GCI) -> bool:
        return gci in self.axioms


class StructuralReasoner(MembershipReasoner):
    """An H-reasoner for small acyclic TBoxes: H ⊨ α by ``entails``."""

    def __call__(self, gci: GCI) -> bool:
        return entails(self.axioms, gci)


class FunctionReasoner(MembershipReasoner):
    """An H-reasoner that answers with ``answer(H, α)``."""

    def __init__(self, answer):
        super().__init__()
        self._answer = answer

    def __call__(self, gci: GCI) -> bool:
        return self._answer(self.axioms, gci)


# An oracle that accepts  A ⊓ B ⊑ ∃r.C  but rejects every GCI that it implies, as an
# inconsistent LLM can: Lemma 4 finds no normalised counterexample.
R_C = ELConcept(existentials=frozenset({("r", ELConcept(frozenset({"C"})))}))
INCONSISTENT_CE = GCI(ELConcept(frozenset({"A", "B"})), R_C)


# Decomposition links (tests 53–54; not in the paper).
# Added 2026-11-16, from an LLM run on animals: Cat ⊑ Animal ⊓ ∃eats.Meat taught
# a rule about Carnivore, but H (no Phase 1) never learned Cat ⊑ Carnivore, so
# it could not give the counterexample back.
CAT, CARNIVORE, MEAT = (ELConcept(frozenset({n})) for n in ("Cat", "Carnivore", "Meat"))
CAT_LINK = GCI(CAT, CARNIVORE)                                      # Cat ⊑ Carnivore
CARNIVORE_RULE = GCI(CARNIVORE, some("eats", MEAT))                 # Carnivore ⊑ ∃eats.Meat
CAT_O = {CAT_LINK, CARNIVORE_RULE}
CAT_CE = GCI(CAT, some("eats", MEAT))                               # Cat ⊑ ∃eats.Meat
CAT_SIG = {"Carnivore", "Cat", "Meat"}


def bound_repairer(oracle, H, queue=None, repairer=None):
    """*repairer* (default a new ``HypothesisRepairer``) bound to *oracle* and the axioms
    *H* (changed in place), as a learning run binds it; *queue*: the list that confirmed
    proposals go to."""
    r = repairer if repairer is not None else HypothesisRepairer()
    r.attach(oracle, Hypothesis(H, oracle.h_reasoner))
    if queue is not None:
        r.queue = queue
    return r
