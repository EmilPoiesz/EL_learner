from __future__ import annotations

import logging
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterator, Optional, Sequence, Tuple
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

# The step of the algorithm that is asking, for counting MQs by step
# (Oracle.mq_by_step).  Set with ``step(name)``; the innermost step counts.
STEPS = ("Phase 1", "EQ", "normalisation", "saturation", "sibling merge", "decomposition",
         "left decomposition", "left desaturation", "repair")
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

    # ------------------------------------------------------------------
    # Pretty-printing
    # ------------------------------------------------------------------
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


def subsumed_without_axioms(c: ELConcept, d: ELConcept) -> bool:
    """c ⊑ d with no axioms at all (structural subsumption): every atom of d is in c,
    and every ∃r.F of d has an ∃r.F' in c with F' ⊑ F.  Then c ⊑ d holds in every
    ontology, so O ⊨ X ⊑ c implies O ⊨ X ⊑ d."""
    return d.atoms <= c.atoms and all(
        any(r == s and subsumed_without_axioms(f2, f) for s, f2 in c.existentials)
        for r, f in d.existentials)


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
    _RUN_STATE = ("refuted", "followed_from_H", "repair_log", "repair_exit", "repair_now",
                  "collect_followed_from_H")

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

# ---------------------------------------------------------------------------
# O-essential GCI computation helper functions
# ---------------------------------------------------------------------------

def _make_filler_rebuild(
    role: str,
    old_filler: ELConcept,
    current_atoms: frozenset,
    current_existentials: frozenset,
    outer_rebuild: Callable[[ELConcept], ELConcept],
) -> Callable[[ELConcept], ELConcept]:
    """
    Create a function to rebuild the full RHS concept with an updated filler for a specific existential.
    """
    def rebuild(new_filler: ELConcept) -> ELConcept:
        # Rebuild the full RHS concept with the updated filler for this existential.
        new_exs = frozenset(
            {(r, s) for r, s in current_existentials if not (r == role and s == old_filler)} | {(role, new_filler)}
        )
        return outer_rebuild(ELConcept(current_atoms, new_exs))
    return rebuild


def saturate_concept_rhs(
    concept: ELConcept,
    signature: set[str],
    MQ: Callable[[GCI], bool],
    lhs: ELConcept,
    _rebuild: Callable[[ELConcept], ELConcept] = lambda x: x,
    _rejected: Optional[list[ELConcept]] = None,
    H_MQ: Optional[Callable[[GCI], bool]] = None,
    _order: Optional[list[str]] = None,
) -> ELConcept:
    """
    Saturate the RHS concept tree, per the paper's concept saturation rule:

        For each node in the tree and each A′ ∈ signature,
        if O ⊨ A ⊑ C′  (where C′ is the concept with A′ added to that node),
        add A′ to that node.

    The check is always anchored to ``lhs`` (the atomic A of the full GCI).
    ``_rebuild`` is an internal continuation used during recursion to reconstruct
    the full RHS from a modified subtree, so the MQ is always  lhs ⊑ full_rhs.
    External callers only pass the first four arguments.

    Rejected candidates are not asked again (not in the paper)
    ---------------------------------------------------------------------------
    The rule as stated re-tries every name not yet in a node after every change
    (the ``while changed`` loop), so a name rejected once is asked again, about a
    larger tree, after each later addition anywhere in the RHS.  This function
    keeps every full RHS the MQ rejected in ``_rejected`` (one list per top-level
    call, shared with the recursive calls on the fillers) and answers a candidate
    False without an MQ when it is at least as specific as a rejected one:

        O ⊭ lhs ⊑ R   and   R′ ⊑ R with no axioms (``subsumed_without_axioms``)
        give  O ⊭ lhs ⊑ R′   (else O ⊨ lhs ⊑ R′ ⊑ R).

    Saturation only ever adds names, so every later candidate built from a
    rejected one (the same name at the same node, in a larger tree) is caught,
    whichever node it is at. Candidates are compared with the earlier rejections 
    of this call only, not across calls or ``lhs`` values.

    With ``H_MQ`` (``learner.saturation = "hierarchy"``, not in the paper)
    -----------------------------------------------------------------------
    Two shortcuts that use what H already knows, without changing the result
    (saturation's result does not depend on the order, and only questions whose
    answer is already fixed are skipped), as long as H is sound:

    * a candidate is also answered False without an MQ when H entails that it is
      at least as specific as a rejected RHS (H ⊨ R′ ⊑ R): a no to ∃lays.(Egg ⊓
      Animal) then rules out every name H puts below Animal;
    * at the root node (where conjunction is order-independent), the names are tried
      general first: ordered by how many other names H puts above them, so that a no
      to a general name rules out its subclasses before they are asked.  Inside ∃r
      filler nodes, alphabetical order is kept (code review #4: filler saturation can
      depend on name order when a role has multiple incomparable fillers), so
      ``"hierarchy"`` always learns the same GCI as ``"paper"`` whenever H is sound.
    """
    is_root = _rejected is None
    rejected: list[ELConcept] = [] if is_root else _rejected
    if is_root and H_MQ is not None and _order is None:
        def above(name: str) -> int:
            return sum(1 for other in signature if other != name and H_MQ(GCI(
                ELConcept(atoms=frozenset({name})), ELConcept(atoms=frozenset({other})))))
        _order = sorted(signature, key=lambda n: (above(n), n))
    names = _order if (is_root and _order is not None) else sorted(signature)

    def holds(rhs: ELConcept) -> bool:
        """MQ lhs ⊑ rhs, or False without asking when rhs is at least as specific
        as a rejected RHS (with ``H_MQ``, also by H); a rejection is remembered."""
        if any(subsumed_without_axioms(rhs, r) for r in rejected):
            return False
        if H_MQ is not None and any(H_MQ(GCI(rhs, r)) for r in rejected):
            return False
        if MQ(GCI(lhs, rhs)):
            return True
        rejected.append(rhs)
        return False

    atoms = set(concept.atoms)
    existentials = set(concept.existentials)

    changed = True
    while changed:
        changed = False

        new_atoms = set(atoms)
        for atom_prime in names:
            if atom_prime in new_atoms:
                continue
            # New RHS concept with atom_prime added at this node; the rest of the tree is unchanged.
            candidate = ELConcept(frozenset(new_atoms | {atom_prime}), frozenset(existentials))
            # Check if O entails lhs ⊑ candidate (where candidate is the full RHS with atom_prime added at this node).
            if holds(_rebuild(candidate)):
                new_atoms.add(atom_prime)
                changed = True
        atoms = new_atoms

        new_existentials = set()
        for role, filler in sorted(existentials, key=existential_key):
            # Create a rebuild function for this specific existential so that recursive saturation of the filler can reconstruct the full RHS correctly.
            filler_rebuild = _make_filler_rebuild(
                role, filler, frozenset(atoms), frozenset(existentials), _rebuild
            )
            # Recursively saturate the filler concept; the rebuild function ensures that the MQ check is always against the full RHS with the updated filler.
            saturated_filler = saturate_concept_rhs(filler, signature, MQ, lhs, filler_rebuild,
                                                    rejected, H_MQ)
            new_existentials.add((role, saturated_filler))

            if saturated_filler != filler:
                changed = True
        existentials = new_existentials

    return ELConcept(frozenset(atoms), frozenset(existentials))

def _try_merge_in_concept(lhs: ELConcept, MQ: Callable, node: ELConcept, rebuild: Callable[[ELConcept], ELConcept]) -> tuple[ELConcept, bool]:
    """
    Attempt ONE valid sibling merge anywhere in the `node` subtree.

    ``rebuild`` is a continuation: given a replacement for ``node``, it
    reconstructs the *full* RHS concept so the T-entailment check is always
    performed against  lhs ⊑ full_rhs,  mirroring the original ExactLearner's
    ``merging()`` which validates every candidate with
    ``myEngineForT.entailed(cl ⊑ tmp.transformToClassExpression())``.

    Returns (new_full_rhs, True) when a valid merge is found, or
    (rebuild(node), False) when none exists.
    """
    # --- try merging exactly two same-role siblings at this node ---
    role_map: dict = {}
    for role, sub in sorted(node.existentials, key=existential_key):
        role_map.setdefault(role, []).append(sub)

    for role, subs in role_map.items():
        for i in range(len(subs)):
            for j in range(i + 1, len(subs)):
                sub1, sub2 = subs[i], subs[j]
                merged_sub = ELConcept(
                    atoms=sub1.atoms | sub2.atoms,
                    existentials=sub1.existentials | sub2.existentials,
                )
                new_node_exs = frozenset(
                    {(r, s) for r, s in node.existentials if not (r == role and s in (sub1, sub2))}
                    | {(role, merged_sub)}
                )
                candidate_node = ELConcept(node.atoms, new_node_exs)
                candidate_root = rebuild(candidate_node)
                if MQ(GCI(lhs=lhs, rhs=candidate_root)):
                    return candidate_root, True

    # --- recurse into children ---
    for target_role, target_sub in sorted(node.existentials, key=existential_key):
        def child_rebuild(new_sub, *, r=target_role, s=target_sub):
            new_exs = frozenset(
                {(r2, s2) for r2, s2 in node.existentials if not (r2 == r and s2 == s)}
                | {(r, new_sub)}
            )
            return rebuild(ELConcept(node.atoms, new_exs))

        result, found = _try_merge_in_concept(lhs, MQ, target_sub, child_rebuild)
        if found:
            return result, found

    return rebuild(node), False

def sibling_merge(concept: ELConcept, lhs: ELConcept, MQ: Callable) -> ELConcept:
    """
    Repeatedly merge same-role sibling existentials until no more merges apply.

    Each merge step is validated against O: ``MQ(GCI(lhs, full_rhs_after_merge))``
    must return True before the merge is accepted.  This mirrors the original
    ExactLearner's ``mergeRight()`` / ``merging()`` which guards every candidate
    with ``myEngineForT.entailed(cl ⊑ merged)``.
    """
    current = concept
    while True:
        new, changed = _try_merge_in_concept(lhs, MQ, current, lambda x: x)
        if not changed:
            break
        current = new
    return current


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
    step, rest = path[0], path[1:]
    r, child = step
    return ELConcept(
        root.atoms,
        (root.existentials - {step}) | {(r, remove_subtree(child, rest, role, sub_to_remove))},
    )

def decompose_rhs(lhs, concept, MQ, H_MQ):
    """
    Apply ONE step of "Decomposition on the right for O" and return the
    resulting GCI, or None if no decomposition rule fires.

    Call repeatedly (with re-saturation and re-merging between steps) to
    apply exhaustively, as required by Lemma 5 of the paper.

    Rule: if d' is an r-successor of d in C, A' is in the node label of d,
    and O |= A' ⊑ ∃r.C_d'  (plus A' ≢_O lhs if d is the root), then:
      (a) return A' ⊑ ∃r.C_d'   if H ⊭ A' ⊑ ∃r.C_d'
      (b) return lhs ⊑ C|⁻_d'↓  otherwise
    Lemma 5 guarantees that when (b) applies, H ⊭ lhs ⊑ C|⁻_d'↓.
    """
    # Stack entries: (path from the root to node, node)
    stack: list[tuple[TreePath, ELConcept]] = [((), concept)]

    while stack:
        path, node = stack.pop()

        is_root = not path

        if is_root:
            # Exclude A' where A' ≡_O lhs (would not make progress).
            # O-equivalence: O |= A' ⊑ lhs  AND  O |= lhs ⊑ A'.
            valid_atoms = frozenset(
                A_prime for A_prime in sorted(node.atoms)
                if not (
                    MQ(GCI(ELConcept(frozenset({A_prime})), lhs)) and
                    MQ(GCI(lhs, ELConcept(frozenset({A_prime}))))
                )
            )
        else:
            valid_atoms = node.atoms

        for A_prime in sorted(valid_atoms):
            A_prime_concept = ELConcept(frozenset({A_prime}))
            for r, sub in sorted(node.existentials, key=existential_key):
                candidate_rhs = ELConcept(frozenset(), frozenset({(r, sub)}))
                if MQ(GCI(A_prime_concept, candidate_rhs)):
                    if not H_MQ(GCI(A_prime_concept, candidate_rhs)):
                        # Case (a): novel inclusion A' ⊑ ∃r.C_d'
                        return GCI(A_prime_concept, candidate_rhs)
                    else:
                        # Case (b): strip the subtree; Lemma 5 guarantees H ⊭ result
                        new_concept = remove_subtree(concept, path, r, sub)
                        return GCI(lhs, new_concept)

        for r, sub in sorted(node.existentials, key=existential_key):
            stack.append((path + ((r, sub),), sub))

    return None

def saturate_left(lhs: ELConcept, hypothesis: set[GCI], signature: set[str], H_MQ: Callable[[GCI], bool]) -> ELConcept:
    """
    If H |= concept ⊑ A', then add A' to the atoms of the concept.
    This must be done recursively for all nested concepts in existentials.
    """
    # 1. Saturate the nested concepts first (bottom-up)
    new_exs = []
    for role, nested_concept in sorted(lhs.existentials, key=existential_key):
        new_exs.append((role, saturate_left(nested_concept, hypothesis, signature, H_MQ)))

    # Create a temporary concept with saturated children to check the current node
    intermediate_C = ELConcept(lhs.atoms, frozenset(new_exs))

    # 2. Add any concept name from the vocabulary that is implied by H
    new_atoms = set(intermediate_C.atoms)
    for A_prime in sorted(signature):
        if H_MQ(GCI(intermediate_C, ELConcept(frozenset({A_prime})))):
            new_atoms.add(A_prime)

    return ELConcept(atoms=frozenset(new_atoms), existentials=frozenset(new_exs))

def _unsaturate_node(
    node: ELConcept,
    rhs: ELConcept,
    MQ: Callable[[GCI], bool],
    rebuild: Callable[[ELConcept], ELConcept],
) -> ELConcept:
    """
    Recursively try to remove atoms from `node` and all descendant nodes.

    `rebuild(new_node)` reconstructs the full LHS concept given a replacement
    for `node`, so O-entailment is always checked against the complete GCI.
    Changes are committed immediately; each child's rebuild closure captures the
    most up-to-date parent state so subsequent siblings see prior removals.
    """
    # --- Try dropping atoms at this level ---
    current_node = node
    for atom in sorted(node.atoms):
        candidate = ELConcept(
            atoms=frozenset(current_node.atoms - {atom}),
            existentials=current_node.existentials,
        )
        if MQ(GCI(rebuild(candidate), rhs)):
            current_node = candidate

    # --- Recurse into existential fillers ---
    new_exs: list[tuple[str, ELConcept]] = []
    for role, sub in sorted(current_node.existentials, key=existential_key):
        # Capture current_node by value via default arg so each child's rebuild
        # reflects all prior sibling modifications.
        def child_rebuild(
            new_sub: ELConcept,
            *,
            r: str = role,
            s: ELConcept = sub,
            frozen_node: ELConcept = current_node,
        ) -> ELConcept:
            updated_exs = frozenset(
                {(r2, s2) for r2, s2 in frozen_node.existentials if not (r2 == r and s2 == s)}
                | {(r, new_sub)}
            )
            return rebuild(ELConcept(frozen_node.atoms, updated_exs))

        new_sub = _unsaturate_node(sub, rhs, MQ, child_rebuild)
        new_exs.append((role, new_sub))

        # Update current_node so the next sibling's rebuild closure is current.
        current_node = ELConcept(
            current_node.atoms,
            frozenset(
                {(r2, s2) for r2, s2 in current_node.existentials if not (r2 == role and s2 == sub)}
                | {(role, new_sub)}
            ),
        )

    return ELConcept(current_node.atoms, frozenset(new_exs))


def unsaturate_left(lhs: ELConcept, rhs: ELConcept, MQ: Callable[[GCI], bool]) -> ELConcept:
    """
    Concept desaturation on the left side of the inclusion lhs ⊑ rhs.

    Mirrors Java ExactLearner.unsaturateLeft(): iterates over every node in the
    LHS concept tree and, for each atomic concept name in the node's label,
    attempts to remove it.  The removal is kept when O still entails the GCI
    (checked via MQ); otherwise the atom is restored.

    This is applied after decompose_left to minimise the left-hand side.
    """
    return _unsaturate_node(lhs, rhs, MQ, rebuild=lambda x: x)


def decompose_left(lhs: ELConcept, rhs: ELConcept, MQ: Callable[[GCI], bool], H_MQ: Callable[[GCI], bool], signature: set[str]) -> Optional[GCI]:
    """
    Apply ONE step of "Decomposition on the left for O" and return the
    resulting GCI, or None if no decomposition rule fires.

    Call repeatedly (with H-saturation between steps) to apply exhaustively,
    as required by Lemma 6 of the paper.

    Note: the paper (page 3) contains a typo — both cases of the rule list
    the same consequence Cd ⊑ A'.  The proof of Lemma 6 clarifies the intent:
      Case 1 (prune):   if O ⊨ lhs|⁻_d↓ ⊑ rhs, return lhs|⁻_d↓ ⊑ rhs.
                        No H-check needed — since ⊨ lhs ⊑ lhs|⁻_d↓ (EL
                        monotonicity), H |= lhs|⁻_d↓ ⊑ rhs would imply
                        H |= lhs ⊑ rhs, contradicting lhs ⊑ rhs being a CE.
      Case 2 (subtree): if O ⊨ lhs_d ⊑ A' and H ⊭ lhs_d ⊑ A' for some
                        A' ∈ ΣO (skipping atoms already in lhs_d.atoms),
                        return lhs_d ⊑ A'.
    """
    # Stack entries: (path from the root of lhs to the parent, role, child node)
    stack: list[tuple[TreePath, str, ELConcept]] = [
        ((), r, sub) for r, sub in sorted(lhs.existentials, key=existential_key)
    ]

    while stack:
        parent_path, role, node = stack.pop()

        # Case 1 (prune): remove the subtree rooted at node from lhs;
        # if the result still forces rhs under O, return it immediately.
        pruned = remove_subtree(lhs, parent_path, role, node)
        if MQ(GCI(pruned, rhs)):
            return GCI(pruned, rhs)

        # Case 2 (subtree zoom): find A' ∈ ΣO that the subtree implies
        # under O but H does not yet entail.
        for A_prime in sorted(signature):
            if A_prime in node.atoms:
                continue  # trivially entailed; not informative
            A_prime_concept = ELConcept(frozenset({A_prime}))
            if MQ(GCI(node, A_prime_concept)) and not H_MQ(GCI(node, A_prime_concept)):
                return GCI(node, A_prime_concept)

        # Descend into deeper nodes.
        for r, sub in sorted(node.existentials, key=existential_key):
            stack.append((parent_path + ((role, node),), r, sub))

    return None


# ---------------------------------------------------------------------------
# O-essential GCI computation  (the core of the algorithm)
# ---------------------------------------------------------------------------

def compute_right_essential(lhs: ELConcept, rhs: ELConcept, hypothesis: set[GCI], MQ: Callable[[GCI], bool], signature: set[str], H_MQ: Callable[[GCI], bool],
                            links: Optional[list[GCI]] = None, saturation: str = "paper") -> GCI:
    """
    Compute a *right O-essential* α from the GCI  lhs ⊑ rhs
    (used in line 6 of Algorithm 1, when lhs ∈ Σ_O ∩ N_C).

    Intuition
    ---------
    We have a counterexample  C' ⊑ D'  where C' is an atomic concept already
    in the learner's signature.  The current hypothesis H already has some GCIs
    with C' on the left-hand side; their right-hand sides form a conjunction F.

    A *right O-essential* α is the "most informative" strengthening of D' that:
      - is still entailed by O, and
      - cannot be derived from H alone.

    Concretely, we compute:
      rhs_refined = D' ⊓  ⋂{F' | C' ⊑ F' ∈ H}

    and return  C' ⊑ rhs_refined.

    This corresponds to line 6:
      Compute a right O-essential α from C' ⊑ D' ⊓ ⊓_{C'⊑F'∈H} F'

    ``links`` (not in the paper): when given, each decomposition case (a) at
    the root, which moves from the left side A to a name A′ in the root's
    label, appends A ⊑ A′.  O ⊨ it is already known: the root's label only
    holds names of the counterexample's (confirmed) right side, of H's right
    sides for A, and names saturation's MQs confirmed.  Phase 1 puts every
    such inclusion in H; without Phase 1, H may lack it, and then α (about A′)
    does not give H the counterexample back.  The caller decides whether to
    add the links.
    """

    # Collect all right-hand sides of H-axioms whose lhs == C'
    rhs_parts_from_H = [
        gci.rhs for gci in hypothesis
        if gci.lhs == lhs
    ]

    # Conjoin them all with D' by merging atoms and existentials
    combined_atoms = set(rhs.atoms)
    combined_existentials = set(rhs.existentials)
    for part in rhs_parts_from_H:
        combined_atoms |= part.atoms
        combined_existentials |= part.existentials

    rhs_refined = ELConcept(
        atoms=frozenset(combined_atoms),
        existentials=frozenset(combined_existentials),
    )

    # 1) Concept Saturation
    saturate, merge = _in_step("saturation", MQ), _in_step("sibling merge", MQ)
    decompose = _in_step("decomposition", MQ)
    # saturation "hierarchy" (not in the paper): saturation also uses H (saturate_concept_rhs).
    by_H = {"H_MQ": H_MQ} if saturation == "hierarchy" else {}
    rhs_saturated = saturate_concept_rhs(rhs_refined, signature, saturate, lhs=lhs, **by_H)

    # 2) Sibling Merge — each merge step is validated against T via MQ so that
    #    merging two same-role existentials (e.g. ∃r.D1 and ∃r.D2) is only
    #    accepted when O actually entails lhs ⊑ ∃r.(D1 ⊓ D2).  This mirrors
    #    the original ExactLearner's merging() guard:
    #        T.entailed(cl ⊑ merged_expression)
    rhs_merged = sibling_merge(rhs_saturated, lhs=lhs, MQ=merge)

    logger.info(f"refined {rhs_refined}")
    logger.info(f"saturated {rhs_saturated}")
    logger.info(f"merged {rhs_merged}")

    # 3) Decomposition — applied exhaustively per Lemma 5.
    # Each step can change the LHS (case a) or shrink the RHS (case b).
    # After each step we re-saturate and re-merge before trying again.
    current_lhs = lhs
    current_rhs = rhs_merged
    # An oracle that contradicts itself (an LLM) can send case (a) round a cycle,
    # e.g. A ⊑ ∃r.C, then B ⊑ ∃r.C, then A ⊑ ∃r.C again.  Like upstream's
    # decomposeRight, stop at the first repeated GCI and return it.
    visited = {GCI(current_lhs, current_rhs)}

    while True:
        candidate = decompose_rhs(current_lhs, current_rhs, decompose, H_MQ)
        if candidate is None:
            break
        # By EL monotonicity the result is always O-entailed; safety-net check.
        if not decompose(candidate):
            logger.debug(
                "Decomposed candidate %s not confirmed by O; stopping.", candidate
            )
            break
        logger.info(f"decomposed {candidate}")
        # Case (a) at the root: the left side moves to a name of the root's label.
        if links is not None and candidate.lhs != current_lhs and \
                candidate.lhs.atoms <= current_rhs.atoms and not candidate.lhs.existentials:
            links.append(GCI(current_lhs, candidate.lhs))
        current_lhs = candidate.lhs
        current_rhs = candidate.rhs
        if candidate in visited:
            logger.debug("Decomposition cycle at %s; stopping.", candidate)
            break
        visited.add(candidate)

        current_rhs = saturate_concept_rhs(current_rhs, signature, saturate, lhs=current_lhs, **by_H)
        current_rhs = sibling_merge(current_rhs, lhs=current_lhs, MQ=merge)
        logger.info(f"re-saturated/merged: {current_lhs} ⊑ {current_rhs}")

    # Strip the LHS atom from the RHS — A ⊑ A is always trivially true and adds
    # no information.  compute_right_essential is only called with an atomic LHS,
    # so current_lhs.atoms has exactly one element.
    lhs_atom = next(iter(current_lhs.atoms))
    if lhs_atom in current_rhs.atoms:
        current_rhs = ELConcept(
            atoms=current_rhs.atoms - frozenset({lhs_atom}),
            existentials=current_rhs.existentials,
        )

    return GCI(lhs=current_lhs, rhs=current_rhs)


def compute_left_essential(lhs: ELConcept, rhs: ELConcept, hypothesis: set[GCI], MQ: Callable[[GCI], bool], signature: set[str], H_MQ: Callable[[GCI], bool]) -> GCI:
    """
    Compute a *left O-essential* α from the GCI  lhs ⊑ rhs
    (used in line 8 of Algorithm 1, when rhs ∈ Σ_O ∩ N_C but lhs is not atomic).

    Intuition
    ---------
    We want to *weaken* the left-hand side as much as possible while the GCI
    remains entailed by O and cannot be derived from H alone.
    """

    # Step 1: H-saturate the LHS before starting decomposition.
    current_lhs = saturate_left(lhs, hypothesis, signature, H_MQ)
    current_rhs = rhs

    # Step 2: Exhaustive decomposition — applied per Lemma 6 of the paper.
    # Each step can shrink the LHS (Case 1 prune) or replace the whole GCI
    # with a smaller subtree (Case 2 zoom).  H-saturation is reapplied after
    # each step: the smaller LHS may expose new H-entailments that enable a
    # further decomposition (see paper example: ∃hasChild.∃hasParent.> ⊑ Human
    # can only be decomposed after H-saturation adds Human to ∃hasParent.>).
    while True:
        candidate = decompose_left(current_lhs, current_rhs, _in_step("left decomposition", MQ),
                                   H_MQ, signature)
        if candidate is None:
            break
        logger.info(f"decomposed left: {candidate}")
        current_lhs = candidate.lhs
        current_rhs = candidate.rhs
        current_lhs = saturate_left(current_lhs, hypothesis, signature, H_MQ)
        logger.info(f"re-saturated left: {current_lhs} ⊑ {current_rhs}")

    # Step 3: Desaturate — remove atoms from the LHS that are redundant under O.
    lhs_essential = unsaturate_left(current_lhs, current_rhs, _in_step("left desaturation", MQ))
    return GCI(lhs=lhs_essential, rhs=current_rhs)


# ---------------------------------------------------------------------------
# Normalise a counterexample into C' ⊑ D' with C' or D' atomic
# ---------------------------------------------------------------------------

def normalise_counterexample(
    counterexample: GCI,
    signature: set[str],
    MQ: Callable[[GCI], bool],
    H_MQ: Callable[[GCI], bool],
) -> Optional[GCI]:
    """
    Given a positive counterexample  C ⊑ D  (entailed by O, not by H),
    produce a *normalised* GCI  C' ⊑ D'  such that either:
      - C' ∈ Σ_O ∩ N_C  (C' is an atomic concept in the oracle's signature), or
      - D' ∈ Σ_O ∩ N_C  (D' is an atomic concept in the oracle's signature).

    This corresponds to line 4 of Algorithm 1 (Lemma 4 in the paper).

    Strategy (Lemma 4)
    ------------------
    Case (a): if C is already atomic, or D is already atomic, return as-is.
    Case (b): search Σ_O for A such that C ⊑ A is a positive CE (atomic RHS).
    Case 1:   if (b) fails, property (‡) holds so D has an existential conjunct
              ∃r.F that is a positive CE.  If C also has a conjunct ∃r.F' with
              O |= F' ⊑ F, then F' ⊑ F is a strictly smaller positive CE —
              recurse on it.  This is the step that grounds termination.
    Case 2:   if Case 1 does not apply, by Lemma 3 there exists A ∈ Σ_O such
              that A ⊑ ∃r.F is a positive CE (atomic LHS).

    Returns None when none of the cases finds one.  Lemma 4 guarantees a
    normalised counterexample for an oracle whose answers are consistent (a DL
    reasoner), so None means the oracle contradicted itself: typically an LLM
    that accepted C ⊑ D but rejected every smaller GCI that C ⊑ D implies.
    The caller decides what to do (learn_el_terminology skips the counterexample).
    """
    # Already normalised?
    lhs_atomic = (
        len(counterexample.lhs.atoms) == 1
        and not counterexample.lhs.existentials
        and next(iter(counterexample.lhs.atoms)) in signature
    )
    rhs_atomic = (
        len(counterexample.rhs.atoms) == 1
        and not counterexample.rhs.existentials
        and next(iter(counterexample.rhs.atoms)) in signature
    )

    if lhs_atomic or rhs_atomic:
        return counterexample

    # Search all of Σ_O for an atomic rhs that gives a positive counterexample
    # (Lemma 4 case b: A ∈ Σ_O s.t. C ⊑ A is entailed by O but not by H)
    for atom in sorted(signature):
        candidate = GCI(
            lhs=counterexample.lhs,
            rhs=ELConcept(atoms=frozenset({atom})),
        )
        if MQ(candidate) and not H_MQ(candidate):
            return candidate

    # Lemma 4 cases 1 and 2: the first loop failed, so property (‡) holds and D
    # must have an existential conjunct ∃r.F that is a positive CE.
    for role, filler in sorted(counterexample.rhs.existentials, key=existential_key):
        existential = ELConcept(existentials=frozenset({(role, filler)}))
        ce_existential = GCI(lhs=counterexample.lhs, rhs=existential)
        if not (MQ(ce_existential) and not H_MQ(ce_existential)):
            continue

        # Case 1: if C has a conjunct ∃r.F' with O |= F' ⊑ F, then F' ⊑ F is
        # a strictly smaller positive CE — recurse on it.  This is the step
        # that grounds the termination argument in the paper.
        for r_prime, filler_prime in sorted(counterexample.lhs.existentials, key=existential_key):
            if r_prime == role:
                sub_ce = GCI(lhs=filler_prime, rhs=filler)
                if MQ(sub_ce): # not H_MQ(sub_ce) is logically redundant per the paper's proof of Lemma 4
                    return normalise_counterexample(sub_ce, signature, MQ, H_MQ)

        # Case 2: by Lemma 3, there exists A ∈ Σ_O such that A ⊑ ∃r.F is a
        # positive CE (atomic LHS).
        for atom in sorted(signature):
            candidate = GCI(
                lhs=ELConcept(atoms=frozenset({atom})),
                rhs=existential,
            )
            if MQ(candidate) and not H_MQ(candidate):
                return candidate

    # No case applied: by Lemma 4 the oracle's answers are inconsistent.
    return None


# ---------------------------------------------------------------------------
# Algorithm 1 – main learning procedure
# ---------------------------------------------------------------------------

def learn_el_terminology(oracle: Oracle, max_iterations: int = 1000, precomputation: bool = True,
                         max_failed_eqs: int = 0, reuse_counterexamples: bool = False,
                         saturation: str = "paper", repair: bool = False,
                         repair_majority: bool = False, repair_at_once: bool = False,
                         refuted_per_repair: bool = False, repair_until_confirmed: bool = False,
                         on_round: Optional[Callable[[dict], None]] = None) -> set[GCI]:
    """
    Algorithm 1: Learn an EL terminology from an equivalence oracle.

    Parameters
    ----------
    oracle : Oracle
        The teacher.  Must implement:
          - oracle.signature     → set[str]              (Σ_O, the atomic concept names)
          - oracle.MQ(gci)       → bool                  (membership query against O)
          - oracle.EQ(H)         → GCI | None            (equivalence query)
          - oracle.make_H_MQ(H)  → Callable[[GCI], bool] (membership query against H)
          - oracle.on_H_add(gci) → None                  (called after each GCI is added to H)

    max_iterations : int
        Safety cap to prevent infinite loops during development/debugging.

    Returns
    -------
    H : set[GCI]
        A terminology equivalent to O (O ≡ H).

    Algorithm walkthrough
    ---------------------
    Line 1  Initialise H with all *atomic* subsumptions entailed by O.
            These are GCIs  A ⊑ B  where both A and B are in Σ_O ∩ N_C.
            They are cheap to enumerate: |Σ_O|² checks.

    Lines 2–11  Main loop:
        Line 3   Ask the oracle for a positive counterexample GCI  C ⊑ D.
        Line 4   Normalise it so one side is atomic (∈ Σ_O ∩ N_C).
        Lines 5–9  Decide whether to compute a *right* or *left* O-essential:
            - If C' is atomic (lhs is atomic): compute a RIGHT-essential.
              This means we strengthen the rhs by conjoining the rhs-parts
              already in H (they were not enough, so we must add more).
            - Else (D' is atomic, rhs is atomic): compute a LEFT-essential.
              This means we find the *weakest* lhs that still forces D'.
        Line 10  Add the O-essential α to H.

    Line 12  Return H.

    An ``OracleError`` (the oracle has no usable answer, e.g. an LLM reply that
    does not parse) stops learning with a warning; the H learned so far is
    returned, minimised as usual.  ``max_failed_eqs``: an EQ that raises it is
    tolerated this many times in a row (the next iteration asks again, with H
    unchanged); each failed EQ counts towards ``max_iterations``.

    ``reuse_counterexamples`` (not in the paper) keeps what a counterexample
    taught.  (1) When decomposition on the right moves from the left side A to
    a name A′ of the root's label, A ⊑ A′ is added to H too if H lacks it (O ⊨
    it is already confirmed; Phase 1 would have added it).  (2) After a round
    that extended H, the same counterexample is processed again, without an EQ,
    as long as H does not entail it.  It is still a positive counterexample: O ⊨ it (the
    teacher said so) and H ⊭ it (checked).  A round often learns a smaller
    inclusion than the one sent (a zoom in Lemma 6, a decomposition in Lemma
    5), so the counterexample can hold more for H to learn.  Reused rounds
    don't count towards ``max_iterations``, which counts EQs.  A reused round
    that adds nothing (an inconsistent oracle) ends the reuse, and the next
    round asks an EQ.  Each reused round adds a new GCI to H, so the reuse ends.

    ``saturation`` (not in the paper): ``"paper"`` (default) tries every name at
    every node in alphabetical order; ``"hierarchy"`` tries names general first by
    H's subclass hierarchy and skips a candidate H shows to be at least as specific
    as a rejected one (``saturate_concept_rhs``).  Same result with a sound H, fewer
    MQs.  Added 2026-11-23: saturation is ~3/4 of a run's model calls, ~7 in 8 of
    its fresh answers a no.

    ``repair`` (not in the paper): use counterexample proposals that already follow
    from H to find and remove wrong GCIs (see "The repair step" above ``_minimise``).
    Needs an oracle with ``on_H_replace``.  Repair events are kept in
    ``oracle.repair_log``, the refuted statements in ``oracle.refuted``.
    ``repair_majority`` (with repair): a part the teacher denies is asked again
    before it is refuted: a second "no" refutes it, after a "yes" a third answer
    decides (``_denied``).  A refutation is permanent, and one sampled "no" can be
    wrong (simulation 2026-11-26: a model that doubts true statements refuted several
    per run); this costs about 1.3 more questions per "no".
    ``repair_at_once`` (with repair): a proposal that follows from H is repaired
    from during the EQ, not after it; if that changes H, the EQ ends (``HRepaired``).
    If the repair confirmed the proposal and H now misses it, it is that EQ's
    counterexample, learned in the same round; else the next round's EQ shows the
    repaired H.  Otherwise the model works against
    the unrepaired H for the rest of the EQ (2-3 attempts on average in cex53-54) and
    is told its proposal could not be used.
    ``refuted_per_repair`` (with repair): the refuted list holds only while one
    proposal α is repaired from, so that the dispute and the weakening agree; it is
    emptied before and after each.  Outside a repair nothing is refuted: MQs and the
    counterexample check ask the model again, nothing checks H against earlier
    refutations at the start of a round, and a wrong axiom a repair removed can come
    back (and be repaired again).  Added 2026-11-27 to test whether the persistent
    list matters.
    ``repair_until_confirmed`` (with repair): the repair remembers the parts the model
    confirmed and does not ask them again; after the weakening, while H still entails α
    but the confirmed parts still in H do not (α also follows from axioms nobody asked
    about), it disputes one more minimal H′ ⊨ α and weakens again (``_until_confirmed``).
    Added 2026-11-27: one H′ per repair left other justifications of α unexamined.
    """
    # Start from scratch (Oracle.start_run).  Duck-typed oracles without it (tests) have
    # no state to forget.
    start_run = getattr(oracle, "start_run", None)
    if start_run is not None:
        start_run()
    if repair:
        oracle.collect_followed_from_H = True
    H: set[GCI] = set()
    try:
        _learn(oracle, H, max_iterations, precomputation, max_failed_eqs, reuse_counterexamples, saturation,
               repair, repair_majority, repair_at_once, refuted_per_repair, repair_until_confirmed, on_round)
    except OracleError as exc:
        logger.warning(
            "Stopping: the oracle could not give a usable answer (%s). "
            "Returning the %d GCI(s) learned so far; H may not be equivalent to O.",
            exc, len(H),
        )
        if on_round is not None:
            minimised = sorted(str(g) for g in _minimise(H))
            on_round({
                "eq": oracle.eq_count,
                "event": "stopped",
                "reason": str(exc),
                "counterexample": None,
                "added": None,
                "H_size": len(minimised),
                "H_axioms": minimised,
                "mq_count": oracle.mq_count,
                "eq_count": oracle.eq_count,
            })
    finally:
        oracle.__dict__.pop("repair_now", None)     # the hook belongs to this learning run
    return _minimise(H)


def _learn(oracle: Oracle, H: set[GCI], max_iterations: int, precomputation: bool = True,
           max_failed_eqs: int = 0, reuse_counterexamples: bool = False, saturation: str = "paper",
           repair: bool = False, repair_majority: bool = False, repair_at_once: bool = False,
           refuted_per_repair: bool = False, repair_until_confirmed: bool = False,
           on_round: Optional[Callable[[dict], None]] = None) -> None:
    """Phase 1 and the refinement loop of ``learn_el_terminology``, adding to *H*
    in place, so that what was learned survives an ``OracleError``."""

    # ------------------------------------------------------------------
    # Line 1: Initialise H with all atomic subsumptions A ⊑ B entailed by O
    # ------------------------------------------------------------------
    logger.info("=== Phase 1: Enumerating atomic subsumptions ===")
    H_MQ = oracle.make_H_MQ(H)
    sigma = sorted(oracle.signature)

    # Check to allow us to skip the precomputation
    if precomputation:
        logger.info("  Precomputing all atomic subsumptions in Σ_O × Σ_O")
        for a_name in sigma:
            for b_name in sigma:
                if a_name == b_name:
                    # A ⊑ A is trivially true; no need to add to H
                    continue
                gci = GCI(
                    lhs=ELConcept(atoms=frozenset({a_name})),
                    rhs=ELConcept(atoms=frozenset({b_name})),
                )
                with step("Phase 1"):
                    entailed = oracle.MQ(gci)
                if entailed:
                    logger.debug("  Adding atomic subsumption: %s", gci)
                    H.add(gci)
                    oracle.on_H_add(gci)
    else:
        logger.info("  Enumerating atomic subsumptions in Σ_O × Σ_O on demand")

    logger.info("  |H| after atomic init = %d", len(H))

    # ------------------------------------------------------------------
    # Lines 2–11: Main refinement loop
    # ------------------------------------------------------------------
    logger.info("=== Phase 2: Iterative refinement ===")
    # The last counterexample whose O-essential H already entailed (see the
    # progress guard below); None after a round that extended H.
    unproductive_counterexample: Optional[GCI] = None
    failed_eqs = 0   # EQs in a row that raised OracleError
    # With reuse_counterexamples: the last counterexample, while H still misses it
    # after a round that extended H; the next round processes it without an EQ.
    pending: Optional[GCI] = None
    iteration = 0    # EQs asked so far; reused rounds don't count
    repaired: list[GCI] = []   # with repair: confirmed proposals H misses after a repair

    def _emit(event: str, cex: Optional[GCI] = None, added: Optional[GCI] = None,
              reason: Optional[str] = None, links: Sequence[GCI] = ()) -> None:
        # "added": the O-essential α put into H this round (None if H already entailed
        # it); "links": the decomposition links added with it (reuse_counterexamples).
        if on_round is None:
            return
        minimised = sorted(str(g) for g in _minimise(H))
        rec = {
            "eq": iteration,
            "event": event,
            "counterexample": str(cex) if cex is not None else None,
            "added": str(added) if added is not None else None,
            "links": [str(g) for g in links],
            "H_size": len(minimised),
            "H_axioms": minimised,
            "mq_count": oracle.mq_count,
            "eq_count": oracle.eq_count,
        }
        if reason is not None:
            rec["reason"] = reason
        on_round(rec)

    if repair and repair_at_once:
        # Called by the oracle during an EQ (the EQ about to be asked is iteration + 1).
        oracle.repair_now = lambda: _repair_followed(oracle, H, H_MQ, iteration + 1, repaired, repair_majority,
                                                     refuted_per_repair, repair_until_confirmed)
    while True:

        if repair:
            if _check_refuted(oracle, H, H_MQ, iteration, repair_majority):
                unproductive_counterexample = None     # H changed (code review 2026-11-26)
            if pending is None and repaired:
                pending = repaired.pop(0)

        # A queued or reused statement may already follow from H when its turn comes
        # (the round before covered it): it is skipped, not a reason to stop.
        skip_if_entailed = pending is not None
        if pending is not None:
            counterexample, pending = pending, None
            logger.info("Iteration %d, reused | Counterexample: %s (H still misses it)",
                        iteration, counterexample)
        else:
            if iteration >= max_iterations:
                logger.warning(
                    "Reached max_iterations=%d without convergence. "
                    "H may not yet be equivalent to O.",
                    max_iterations,
                )
                _emit("max_iterations")
                break
            # Line 3: Ask the oracle for a positive counterexample
            try:
                with step("EQ"):   # the EQ's own MQs: the check, PAC sampling
                    counterexample = oracle.EQ(H)
            except HRepaired:
                # repair_at_once: a proposal repaired H during the EQ.
                iteration += 1
                failed_eqs = 0
                unproductive_counterexample = None
                if not repaired:
                    _emit("repaired")
                    continue                       # nothing to learn: the next EQ shows the repaired H
                # The repair confirmed the proposal and H now misses it: it is this EQ's
                # counterexample, learned in this round (it used to wait in the queue for a
                # round of its own, with nothing done in between; 2026-11-27).
                counterexample = repaired.pop(0)
                logger.info("Iteration %d | Counterexample: %s (the proposal the repair confirmed)",
                            iteration, counterexample)
            except OracleError as exc:
                if repair and _repair_followed(oracle, H, H_MQ, iteration + 1, repaired, repair_majority,
                                                refuted_per_repair, repair_until_confirmed):
                    # No usable answer, but its proposals repaired H: not a failed EQ, for
                    # the oracle either (it would tell the next EQ that this one failed).
                    oracle.failed_eq_repaired()
                    unproductive_counterexample = None
                    iteration += 1
                    failed_eqs = 0
                    _emit("repaired")
                    continue
                failed_eqs += 1
                iteration += 1
                if failed_eqs > max_failed_eqs:
                    raise
                logger.warning("EQ %d gave no usable answer (%s); failed EQ %d of %d allowed in a "
                               "row, asking again.", iteration, exc, failed_eqs, max_failed_eqs)
                _emit("failed_eq", reason=str(exc))
                continue
            else:
                failed_eqs = 0

                if repair and _repair_followed(oracle, H, H_MQ, iteration + 1, repaired, repair_majority,
                                                    refuted_per_repair, repair_until_confirmed):
                    unproductive_counterexample = None     # H changed
                    if counterexample is None:
                        # "H is complete" was about the H before the repair: go on.
                        iteration += 1
                        _emit("repaired")
                        continue

                if counterexample is None:
                    # oracle says H ≡ O  →  we are done
                    logger.info("Oracle confirmed H ≡ O after %d iteration(s).", iteration)
                    _emit("complete")
                    break
                iteration += 1

                logger.info("Iteration %d | Counterexample: %s", iteration, counterexample)

        # The counterexample passed the oracle's check before this round's repair; the
        # parts that imply a statement refuted since are dropped (code review 2026-11-26).
        if repair:
            weaker = _without_refuted(oracle, counterexample, iteration)
            if weaker is None:
                continue
            if weaker != counterexample:
                counterexample, skip_if_entailed = weaker, True

        if skip_if_entailed and H_MQ(counterexample):
            logger.info("Counterexample %s already follows from H; skipped.", counterexample)
            continue
        # A positive counterexample must not follow from H.  An oracle that is
        # not a reasoner (e.g. an LLM) can return one that does; the rest of the
        # iteration would then add nothing, and a deterministic oracle would
        # return the same counterexample again until max_iterations.
        if H_MQ(counterexample):
            logger.warning(
                "Counterexample %s is already entailed by H; it cannot refine H. "
                "Stopping after %d iteration(s); H may not be equivalent to O.",
                counterexample, iteration - 1,
            )
            break

        # Line 4: Normalise so that C' or D' is in Σ_O ∩ N_C
        normalised = normalise_counterexample(
            counterexample=counterexample,
            signature=oracle.signature,
            MQ=_in_step("normalisation", oracle.MQ),
            H_MQ=H_MQ,
        )
        # A consistent oracle always allows normalisation (Lemma 4).  None means the
        # oracle's answers contradict each other, as an LLM's can: it accepted the
        # counterexample but rejected every smaller GCI the counterexample implies.
        # The counterexample is skipped, as in the progress guard below, and the
        # same counterexample coming back with H unchanged stops learning.
        if normalised is None:
            if counterexample == unproductive_counterexample:
                logger.warning(
                    "Counterexample %s again cannot be normalised: the oracle's answers "
                    "are inconsistent (see the previous warning), so no progress is "
                    "possible. Stopping after %d iteration(s); H may not be equivalent to O.",
                    counterexample, iteration,
                )
                break
            logger.warning(
                "Counterexample %s cannot be normalised (Lemma 4): the oracle accepted it "
                "but rejected every smaller GCI with a concept name on one side that it "
                "implies. A consistent oracle (a reasoner) always admits one, so the "
                "oracle's answers contradict each other, as an LLM's can. Skipped.",
                counterexample,
            )
            unproductive_counterexample = counterexample
            continue
        logger.info("  Normalised:  %s", normalised)

        C_prime = normalised.lhs
        D_prime = normalised.rhs
        # With reuse_counterexamples: A ⊑ A′ for each move of decomposition at
        # the root from A to A′ (compute_right_essential), added to H below.
        links: Optional[list[GCI]] = [] if reuse_counterexamples else None

        # Determine whether C' or D' is atomic (∈ Σ_O ∩ N_C)
        C_prime_is_atomic = (
            len(C_prime.atoms) == 1
            and not C_prime.existentials
            and next(iter(C_prime.atoms)) in oracle.signature
        )
        D_prime_is_atomic = (
            len(D_prime.atoms) == 1
            and not D_prime.existentials
            and next(iter(D_prime.atoms)) in oracle.signature
        )

        if not C_prime_is_atomic and not D_prime_is_atomic:
            # normalise_counterexample returns None rather than such a GCI, so this
            # is unreachable unless that function breaks its contract.
            raise RuntimeError(
                f"Normalisation failed: neither side of {normalised!r} is atomic. "
                "This is a bug in normalise_counterexample."
            )

        if C_prime_is_atomic:

            # Lines 5–6: C' ∈ Σ_O ∩ N_C  →  compute a RIGHT O-essential
            #
            # We conjoin D' with all rhs-parts of current H-axioms whose lhs = C'.
            # Rationale: H already says "C' ⊑ F'" for some F's, but that is not
            # enough to derive the counterexample.  We need to add a *stronger*
            # right-hand side.

            logger.info("  C' is atomic → computing RIGHT O-essential")
            alpha = compute_right_essential(
                lhs=C_prime,
                rhs=D_prime,
                hypothesis=H,
                MQ=oracle.MQ,
                signature=oracle.signature,
                H_MQ=H_MQ,
                links=links,
                saturation=saturation,
            )
        else:
            # Lines 7–8: D' ∈ Σ_O ∩ N_C  →  compute a LEFT O-essential
            #
            # We minimise the lhs of the counterexample: find the *weakest*
            # sub-concept of C' that still forces D' under O.
            logger.info("  D' is atomic → computing LEFT O-essential")
            alpha = compute_left_essential(
                lhs=C_prime,
                rhs=D_prime,
                hypothesis=H,
                MQ=oracle.MQ,
                signature=oracle.signature,
                H_MQ=H_MQ,
            )

        # Progress guard: with a sound and complete oracle α is never entailed by
        # H (Lemmas 5 and 6), but an inconsistent oracle (an LLM) can lead here.
        # Adding α would change nothing, so it is skipped.  An oracle that draws
        # fresh counterexamples (PAC sampling) then simply continues; one that
        # answers the same H with the same counterexample (a deterministic LLM
        # judge) would loop, so a second unproductive round on the same
        # counterexample with H unchanged stops learning.
        # Not in the paper: the links decomposition confirmed on the way.  Without
        # Phase 1 H may lack A ⊑ A′, and then α (about A′) alone does not give H
        # the counterexample back.  A new link counts as progress.
        new_links = []
        for link in links or ():
            if not H_MQ(link):
                logger.info("  Adding to H (link from decomposition): %s", link)
                H.add(link)
                oracle.on_H_add(link)
                new_links.append(link)

        if H_MQ(alpha) and not new_links:
            if counterexample == unproductive_counterexample:
                logger.warning(
                    "Counterexample %s again yields O-essential %s, already entailed "
                    "by H; no progress is possible. Stopping after %d iteration(s); "
                    "H may not be equivalent to O.",
                    counterexample, alpha, iteration,
                )
                break
            logger.warning(
                "O-essential %s (from counterexample %s) is already entailed by H; skipped.",
                alpha, counterexample,
            )
            unproductive_counterexample = counterexample
            continue
        unproductive_counterexample = None

        # Line 10: Add the essential GCI to H (H may already entail it when only new
        # links made this round productive; then only the links were added).
        alpha_added = not H_MQ(alpha)
        if alpha_added:
            logger.info("  Adding to H: %s", alpha)
            H.add(alpha)
            oracle.on_H_add(alpha)
        logger.info("  |H| = %d", len(H))
        _emit("learned", cex=counterexample, added=alpha if alpha_added else None, links=new_links)

        # Not in the paper: the counterexample may hold more than α (e.g. α came
        # from a zoom into a subtree).  While H misses it, it is still a positive
        # counterexample, so the next round takes it again instead of an EQ.
        if reuse_counterexamples and not H_MQ(counterexample):
            pending = counterexample


# ---------------------------------------------------------------------------
# The repair step (learn_el_terminology(repair=True); not in the paper)
# ---------------------------------------------------------------------------
#
# A teacher that answers isolated questions wrongly can still notice the mistake
# when it reads H as a whole: the LLM then proposes a counterexample that already
# follows from H, mostly the correct core of a wrong H axiom (H: Bird ⊑ ∃lays.(Animal
# ⊓ Egg), proposed: Bird ⊑ ∃lays.Egg).  The repair step uses that signal:
#
#   1. the H axioms that entail the proposal (one, else a justification);
#   2. each of their right-hand conjuncts asked on its own (direct_MQ, without the
#      teacher's knowledge of H); a denied ∃r.F is asked part by part, and each part
#      denied on its own is refuted (else ∃r.F itself): small refutations block
#      every larger filler that contains them;
#   3. the refuted statements are kept (oracle.refuted) and answered no by every
#      later MQ, so saturation cannot bring them back from a cached or greedy yes
#      (with refuted_per_repair only until this proposal's repair is done);
#   4. H is weakened until it entails none of them (conjuncts that imply one are
#      dropped; a refuted statement H still entails through several axioms gets
#      its justification disputed in turn), also at every EQ;
#   5. the proposal, if H now misses it and the teacher confirms it on its own,
#      is processed as a counterexample without an EQ.
#
# Weakening only removes, so H never entails more than before; every repair adds a
# refuted statement, so there are finitely many repairs.  Exploration page,
# section "Finding mistakes: proposals that follow from H".

def _conjuncts(c: ELConcept) -> list[ELConcept]:
    return ([ELConcept(frozenset({a})) for a in sorted(c.atoms)]
            + [ELConcept(existentials=frozenset({e})) for e in sorted(c.existentials, key=existential_key)])


def _conj(parts: list[ELConcept]) -> ELConcept:
    return ELConcept(frozenset().union(*(p.atoms for p in parts)) if parts else frozenset(),
                     frozenset().union(*(p.existentials for p in parts)) if parts else frozenset())


def _refuted(oracle: Oracle) -> list[GCI]:
    return oracle.__dict__.setdefault("refuted", [])


def _repair_log(oracle: Oracle, event: dict) -> None:
    oracle.__dict__.setdefault("repair_log", []).append(event)


def _justification(oracle: Oracle, H: set[GCI], gci: GCI) -> list[GCI]:
    """One H axiom that implies *gci* without other axioms, else a minimal subset of H
    that entails it (deletion, with the oracle's H-reasoner)."""
    single = [h for h in sorted(H, key=str) if gci_implies(h, gci)]
    if single:
        return single[:1]
    J = sorted(H, key=str)
    for h in list(J):
        rest = [x for x in J if x != h]
        if oracle.H_entails_in(set(rest), gci, H):
            J = rest
    return J


def _denied(oracle: Oracle, q: GCI, majority: bool, event: dict) -> bool:
    """Whether the teacher denies *q*, asked on its own (``direct_MQ``).  With
    *majority*: a "no" is asked again; a second "no" settles it (2 of 3), after a
    "yes" a third answer decides.  Each further answer is a fresh sample
    (repair_temperature > 0); the event records them as "second opinion"."""
    if oracle.direct_MQ(q):
        return False
    if not majority:
        return True
    if not oracle.direct_MQ(q):
        event.setdefault("second_opinion", []).append(f"{q}: no, no")
        return True
    third = oracle.direct_MQ(q)
    event.setdefault("second_opinion", []).append(f"{q}: no, yes, {'yes' if third else 'no'}")
    return not third


def _dispute(oracle: Oracle, J: list[GCI], event: dict, majority: bool = False,
             confirmed: Optional[set[GCI]] = None) -> bool:
    """Ask about each right-hand conjunct of the axioms in *J* on its own; refute the
    denied ones (a denied ∃r.F part by part; with *majority*, denied by 2 of 3
    answers, ``_denied``).  Whether anything new was refuted.  *confirmed*
    (``repair_until_confirmed``): the parts confirmed so far in this repair; they are
    not asked again, and every part confirmed here is added."""
    refuted, new = _refuted(oracle), False

    def refute(q: GCI) -> None:
        nonlocal new
        if q not in refuted:
            refuted.append(q)
            event["refuted"].append(str(q))
            new = True

    def denied_(q: GCI) -> bool:
        if confirmed is not None and q in confirmed:
            return False                                  # asked and confirmed in this repair
        no = _denied(oracle, q, majority, event)
        if not no and confirmed is not None:
            confirmed.add(q)
        return no

    for h in J:
        for c in _conjuncts(h.rhs):
            q = GCI(h.lhs, c)
            if any(gci_implies(q, n) for n in refuted) or not denied_(q):
                continue
            if c.existentials:
                (role, filler), = c.existentials
                parts = _conjuncts(filler)
                if len(parts) > 1:
                    denied = [GCI(h.lhs, ELConcept(existentials=frozenset({(role, p)}))) for p in parts]
                    denied = [pq for pq in denied if denied_(pq)]
                    if denied:
                        for pq in denied:
                            refute(pq)
                        continue
            refute(q)
    return new


def _weaken(oracle: Oracle, H: set[GCI], event: dict) -> None:
    """Drop from H every conjunct that implies a refuted statement."""
    refuted, changed = _refuted(oracle), False
    for g in sorted(H, key=str):
        parts = _conjuncts(g.rhs)
        keep = [c for c in parts if not any(gci_implies(GCI(g.lhs, c), n) for n in refuted)]
        if len(keep) < len(parts):
            H.discard(g)
            weaker = GCI(g.lhs, _conj(keep)) if keep else None
            if weaker is not None:
                H.add(weaker)
            event["weakened"].append(f"{g}  →  {weaker if weaker is not None else 'removed'}")
            changed = True
    if changed:
        oracle.on_H_replace(H)


# Rounds of dispute and weakening in one repair.  Each round refutes something new, so
# it ends anyway; the cap guards against a bug.  cex50-55 needed at most 6.
ENFORCE_ROUNDS = 20


def _enforce(oracle: Oracle, H: set[GCI], H_MQ: Callable[[GCI], bool], event: dict,
             majority: bool = False, confirmed: Optional[set[GCI]] = None) -> None:
    """Weaken H until it entails no refuted statement."""
    _weaken(oracle, H, event)
    for _ in range(ENFORCE_ROUNDS):
        left = [n for n in _refuted(oracle) if H_MQ(n)]
        if not left:
            return
        J = _justification(oracle, H, left[0])
        event["culprits"] += [str(h) for h in J if str(h) not in event["culprits"]]
        if not _dispute(oracle, J, event, majority, confirmed):
            event["still_entailed"] = [str(n) for n in left]
            logger.warning("Repair: H still entails the refuted %s; nothing in %s was denied.", left[0], J)
            return
        _weaken(oracle, H, event)
    else:
        # The cap reached: say so, or the outcome would read "repaired" (code review
        # 2026-11-26).  The check at the next EQ (_check_refuted) tries again.
        left = [n for n in _refuted(oracle) if H_MQ(n)]
        if left:
            event["still_entailed"] = [str(n) for n in left]
            logger.warning("Repair: H still entails the refuted %s after %d rounds.", left[0], ENFORCE_ROUNDS)


def _repair_followed(oracle: Oracle, H: set[GCI], H_MQ: Callable[[GCI], bool], eq: int,
                     queue: list[GCI], majority: bool = False, per_repair: bool = False,
                     until_confirmed: bool = False) -> bool:
    """Repair H from the proposals of the last EQ that already followed from it.  A
    proposal H misses afterwards and the teacher confirms is queued as a
    counterexample (one question: a "no" there refutes nothing).  *majority*: see
    ``_denied``.  *per_repair*: the refuted list is emptied before and after each
    proposal's repair (``learn_el_terminology``'s ``refuted_per_repair``).  Whether H
    changed."""
    changed = False
    oracle.__dict__["repair_exit"] = None
    for alpha in dict.fromkeys(oracle.take_followed_from_H()):
        if per_repair:
            _refuted(oracle).clear()
        try:
            changed = _repair_one(oracle, H, H_MQ, eq, queue, majority, alpha, until_confirmed) or changed
        finally:
            if per_repair:
                _refuted(oracle).clear()
    return changed


# Which way a repair leaves (its event's "exit", the oracle's ``repair_exit``): the
# learning loop chart's three edges out of the repair, with the reason for "H changed".
EXIT_CONFIRMED = "α confirmed: H now misses it and the model confirms it, learned in this round"
EXIT_STILL_IMPLIED = "H changed: H still implies α, nothing to learn"
EXIT_DENIED = "H changed: H now misses α, but the model denies it"
EXIT_UNCHANGED = "H unchanged"


def _still_in(H: set[GCI], parts: set[GCI]) -> set[GCI]:
    """The *parts* (C ⊑ Dᵢ) that are still a conjunct of an axiom of H with left side C."""
    present = {GCI(g.lhs, c) for g in H for c in _conjuncts(g.rhs)}
    return {q for q in parts if q in present}


def _until_confirmed(oracle: Oracle, H: set[GCI], H_MQ: Callable[[GCI], bool], alpha: GCI, event: dict,
                     majority: bool, confirmed: set[GCI]) -> None:
    """``repair_until_confirmed``: while H still entails *alpha* but the confirmed parts
    still in H do not, some minimal H′ ⊨ α has a part not asked yet: dispute one
    (skipping the parts already asked) and weaken again.  Each round asks at least one
    new question, so it ends; capped at ``ENFORCE_ROUNDS``."""
    for _ in range(ENFORCE_ROUNDS):
        if not H_MQ(alpha) or oracle.H_entails_in(_still_in(H, confirmed), alpha, H):
            return
        J = _justification(oracle, H, alpha)
        event["alpha_rounds"] = event.get("alpha_rounds", 0) + 1
        event["culprits"] += [str(h) for h in J if str(h) not in event["culprits"]]
        if _dispute(oracle, J, event, majority, confirmed):
            _enforce(oracle, H, H_MQ, event, majority, confirmed)
    if H_MQ(alpha) and not oracle.H_entails_in(_still_in(H, confirmed), alpha, H):
        event["unexplained"] = True
        logger.warning("Repair: %s still follows from parts not confirmed after %d rounds.", alpha, ENFORCE_ROUNDS)


def _repair_one(oracle: Oracle, H: set[GCI], H_MQ: Callable[[GCI], bool], eq: int,
                queue: list[GCI], majority: bool, alpha: GCI, until_confirmed: bool = False) -> bool:
    """The repair from one proposal *alpha* (``_repair_followed``).  Whether H changed.
    Its exit (``EXIT_*``) goes into the event and ``oracle.repair_exit``."""
    changed = False
    if not H_MQ(alpha):
        # An earlier proposal's repair in this call already weakened H so it no longer
        # implies alpha: still check alpha with direct_MQ, queue if confirmed, and log it
        # (code review #13).
        event = {"eq": eq, "proposal": str(alpha), "culprits": [], "refuted": [], "weakened": []}
        with step("repair"):
            if alpha in queue:
                exit_ = EXIT_CONFIRMED
                event["outcome"] = "H already weakened; already queued"
            elif oracle.direct_MQ(alpha):
                queue.append(alpha)
                event["queued"] = True
                exit_ = EXIT_CONFIRMED
                event["outcome"] = "H already weakened; confirmed and queued"
            else:
                exit_ = EXIT_DENIED
                event["outcome"] = "H already weakened; denied"
        event["exit"] = oracle.__dict__["repair_exit"] = exit_
        _repair_log(oracle, event)
        return False
    event = {"eq": eq, "proposal": str(alpha), "culprits": [], "refuted": [], "weakened": []}
    if oracle.H_entails_in(set(), alpha, H):
        # True of anything (e.g. ⊤ on the right): it points at no axiom of H, and
        # any axiom _justification would name is correct for all it shows.
        event["outcome"] = "follows from the empty H, skipped"
        event["exit"] = oracle.__dict__["repair_exit"] = EXIT_UNCHANGED
        _repair_log(oracle, event)
        return False
    J = _justification(oracle, H, alpha)
    event["culprits"] = [str(h) for h in J]
    exit_ = EXIT_UNCHANGED
    confirmed: Optional[set[GCI]] = set() if until_confirmed else None
    with step("repair"):
        if _dispute(oracle, J, event, majority, confirmed):
            _enforce(oracle, H, H_MQ, event, majority, confirmed)
            if confirmed is not None:
                _until_confirmed(oracle, H, H_MQ, alpha, event, majority, confirmed)
            changed = bool(event["weakened"])
            # (the same questions in the same order as before the exits were logged)
            if H_MQ(alpha):
                exit_ = EXIT_STILL_IMPLIED
            elif alpha in queue:
                exit_ = EXIT_CONFIRMED                 # already waiting to be learned
            elif oracle.direct_MQ(alpha):
                queue.append(alpha)
                event["queued"] = True
                exit_ = EXIT_CONFIRMED
            else:
                exit_ = EXIT_DENIED
    event["exit"] = oracle.__dict__["repair_exit"] = exit_ if changed else EXIT_UNCHANGED
    event["outcome"] = ("nothing denied" if not event["refuted"] else
                        "H still entails a refuted statement" if event.get("still_entailed") else "repaired")
    logger.info("Repair at EQ %d: %s follows from %s; refuted %s; %s", eq, alpha, event["culprits"],
                event["refuted"], event["outcome"])
    _repair_log(oracle, event)
    return changed


def _check_refuted(oracle: Oracle, H: set[GCI], H_MQ: Callable[[GCI], bool], eq: int,
                   majority: bool = False) -> bool:
    """At every EQ: H must entail no refuted statement (a later round can make it
    entail one again, through a wrong axiom with no correct core of its own).  Whether
    H changed."""
    if not any(H_MQ(n) for n in _refuted(oracle)):
        return False
    event = {"eq": eq, "proposal": "(check at the EQ)", "culprits": [], "refuted": [], "weakened": []}
    with step("repair"):
        _enforce(oracle, H, H_MQ, event, majority)
    event["outcome"] = "H still entails a refuted statement" if event.get("still_entailed") else "repaired"
    logger.info("Repair check at EQ %d: refuted %s; weakened %s", eq, event["refuted"], event["weakened"])
    _repair_log(oracle, event)
    return bool(event["weakened"])


def _without_refuted(oracle: Oracle, gci: GCI, eq: int) -> Optional[GCI]:
    """*gci* without the right-hand conjuncts that imply a refuted statement, as
    ``_weaken`` treats an axiom of H; None when nothing is left.  A counterexample the
    oracle's check accepted before this round's repair can hold a part it refuted."""
    refuted = _refuted(oracle)
    parts = _conjuncts(gci.rhs)
    keep = [c for c in parts if not any(gci_implies(GCI(gci.lhs, c), n) for n in refuted)]
    if len(keep) == len(parts):
        return gci
    weaker = GCI(gci.lhs, _conj(keep)) if keep else None
    _repair_log(oracle, {"eq": eq, "proposal": f"(counterexample) {gci}", "culprits": [], "refuted": [],
                         "weakened": [f"{gci}  →  {weaker if weaker is not None else 'removed'}"],
                         "outcome": "counterexample weakened"})
    logger.info("Counterexample %s implies a refuted statement; processed as %s.", gci, weaker)
    return weaker


def _minimise(H: set[GCI]) -> set[GCI]:
    """
    Line 12 of Algorithm 1: H without its structurally redundant GCIs.

    Remove any GCI whose RHS is structurally subsumed by another GCI in H
    with the same LHS.  A GCI  A ⊑ B  is redundant when H also contains
    A ⊑ B ⊓ C ⊓ ...  because the stronger GCI entails the weaker one by
    conjunction elimination.  This prunes GCIs accumulated across iterations
    (e.g. atomic subsumptions from phase 1 that become absorbed by richer
    GCIs added during refinement).
    """
    def _subsumed(g: GCI) -> bool:
        for other in H:
            if other == g:
                continue
            if (other.lhs == g.lhs
                    and g.rhs.atoms <= other.rhs.atoms
                    and g.rhs.existentials <= other.rhs.existentials):
                return True
        return False

    return {g for g in H if not _subsumed(g)}