"""
Core EL description-logic data structures, structural helpers, step tracking,
and the ``Oracle`` abstract base class.

This module has no internal project dependencies so both ``learner/`` and
``utils/`` can import EL types cleanly without coupling to the learning loop.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, Optional, Tuple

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
    "repair",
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
# Data structures for EL concept expressions
# ---------------------------------------------------------------------------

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


def desaturate(
    concept: ELConcept,
    holds: Callable[[ELConcept], bool],
    rebuild: Callable[[ELConcept], ELConcept] = lambda c: c,
) -> ELConcept:
    """Upstream's AxiomSimplifier.desaturate on one side of an MQ: in every node, each
    concept name is removed in turn, and stays removed if ``holds(whole concept without
    it)``, which the caller makes "H entails it equivalent to the original" (the paper's
    "concept simplification for H"). Names are tried in sorted order, as the OWL API
    orders an intersection's operands; nodes root first. ``rebuild`` puts a filler back
    into the whole concept."""
    atoms, existentials = set(concept.atoms), set(concept.existentials)
    node = lambda: ELConcept(atoms, existentials)
    for name in sorted(concept.atoms):
        atoms.discard(name)
        if not holds(rebuild(node())):
            atoms.add(name)
    for role, filler in sorted(concept.existentials, key=existential_key):
        def child_rebuild(f, role=role, filler=filler):
            return rebuild(ELConcept(atoms, (existentials - {(role, filler)}) | {(role, f)}))
        simplified = desaturate(filler, holds, child_rebuild)
        existentials = (existentials - {(role, filler)}) | {(role, simplified)}
    return node()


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


# ---------------------------------------------------------------------------
# Oracle abstract base class
# ---------------------------------------------------------------------------

class OracleError(ValueError):
    """
    The oracle cannot give a usable answer: e.g. an LLM whose reply does not
    parse, or which keeps naming counterexamples it then rejects.
    ``learn_el_terminology`` stops on it with a warning and returns the H
    learned so far, instead of losing it to an exception.
    """


class HRepaired(Exception):
    """Raised by an EQ that ended because a proposal followed from H and the repair
    step, run at once (``repair_at_once``, through ``Oracle.repair_now``), changed H.
    The learner goes on with the next round, whose EQ shows the repaired H."""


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

    # The repair step's per-run state, kept on the oracle (see "The repair step").
    _RUN_STATE = (
        "refuted",
        "followed_from_H",
        "repair_log",
        "repair_exit",
        "repair_now",
        "collect_followed_from_H",
    )

    def start_run(self) -> None:
        """Called by ``learn_el_terminology`` before it learns: forget whatever a previous
        run on this oracle left behind, so that a second run on the same oracle object
        goes as on a fresh one.  Zeroes the call counts and drops the repair step's
        state (refuted statements, proposals that followed from H, the repair log).
        An oracle with more per-run state (an H-reasoner holding H, prompt feedback,
        the masked phase) extends this.  Kept: what holds across runs, such as cached
        answers.  The state stays readable after the run, for the report."""
        self.reset_counts()
        for key in self._RUN_STATE:
            self.__dict__.pop(key, None)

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

        Increments ``mq_count`` and delegates to ``_MQ``.  A GCI that implies a
        statement the repair step refuted (``refuted``, ``learner.repair``) is
        answered no without asking.
        """
        self.count_mq()
        if any(gci_implies(gci, n) for n in self.__dict__.get("refuted", ())):
            return False
        return self._MQ(gci)

    # --- For the repair step (learn_el_terminology(repair=True), not in the paper) ---

    def direct_MQ(self, gci: GCI) -> bool:
        """The teacher's answer to *gci* asked on its own, without anything it knows
        about H.  An oracle whose MQs consult H (the LLM oracle's H layer) overrides
        this; for the others it is the MQ."""
        return self.MQ(gci)

    def on_H_replace(self, H: set[GCI]) -> None:
        """Called when the repair step changed H other than by adding (weakened or
        removed GCIs): bring an external H-reasoner in line with *H*."""
        raise NotImplementedError(f"{type(self).__name__} does not support the repair step")

    def H_entails_in(self, axioms: set[GCI], gci: GCI, H: set[GCI]) -> bool:
        """Whether *axioms* (a subset of H) entail *gci*; afterwards the H-reasoner is
        H again.  The repair step finds justifications with it."""
        self.on_H_replace(axioms)
        try:
            return bool(self.make_H_MQ(axioms)(gci))
        finally:
            self.on_H_replace(H)

    # With repair_at_once, the learner sets this to a callable that repairs H from the
    # proposals that followed from H so far and says whether H changed; an oracle that
    # makes such proposals calls it at once and, on True, ends the EQ with HRepaired.
    repair_now: Optional[Callable[[], bool]] = None

    def failed_eq_repaired(self) -> None:
        """Called when an EQ gave no usable counterexample but the repair step changed H
        with its proposals, so the learner counts it as progress, not as a failed EQ.  An
        oracle that tells its next EQ about failed ones (the LLM oracle) forgets this one."""

    # Set by the learner for a run with repair: an oracle that makes proposals records
    # the ones that follow from H (``followed_from_H``) only then, since only the repair
    # step takes them (code review 2026-12-01, 31: without repair the list only grew).
    collect_followed_from_H: bool = False

    def take_followed_from_H(self) -> list[GCI]:
        """The counterexample proposals since the last call that already followed from
        H (an oracle that can make them records them in ``followed_from_H``)."""
        out = list(self.__dict__.get("followed_from_H", ()))
        self.__dict__["followed_from_H"] = []
        return out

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
