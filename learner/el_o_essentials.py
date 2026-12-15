"""
Lines 4–9 of Algorithm 1: from a counterexample to an O-essential GCI α.

``learn_el_terminology`` (``learner/el_algorithm.py``) asks the teacher for a
counterexample C ⊑ D and turns it into α with the functions here:

  Line 4     ``normalise_counterexample``: a counterexample with a concept name
             on one side (Lemma 4).
  Lines 5–6  ``compute_right_essential``, when the left side is a concept name:
             saturation, sibling merge and decomposition on the right (Lemma 5).
  Lines 7–8  ``compute_left_essential``, when the right side is a concept name:
             saturation by H, decomposition on the left and desaturation (Lemma 6).

The learning loop then adds α to H (Line 10).  The functions ask the teacher only
through the ``MQ`` callable they are given, and ask about H only through ``H_MQ``.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional, Tuple

from learner.el_types import (
    ELConcept,
    GCI,
    conjoin,
    existential_key,
    subsumed_without_axioms,
)
from learner.oracles.base import Step, in_step

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Concept-tree rewriting helpers (used by saturation, merge, decomposition, desaturation)
# ---------------------------------------------------------------------------

# A position in a concept tree: the (role, filler) steps from the root to a node,
# () for the root.  Within a node the existentials are a set, so each step is
# unique and a path names exactly one position, however the tree shares objects.
TreePath = Tuple[Tuple[str, ELConcept], ...]

# The rules change one node d of a concept's tree and ask the MQ about the whole concept
# C′ that results.  Our concepts are immutable, so a walk down the tree carries a function
# ``in_tree``: ``in_tree(d′)`` is C′, the whole concept with the current node replaced
# by d′ (its nodes up to the root built anew).  At the root it is the identity.
InTree = Callable[[ELConcept], ELConcept]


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


def in_tree_below(in_tree: InTree, d: ELConcept, role: str, successor: ELConcept) -> InTree:
    """``in_tree`` for the *role*-successor of node *d* whose subtree is *successor*, from
    ``in_tree`` for *d*: a new subtree there gives the whole concept."""
    return lambda new: in_tree(replace_successor(d, role, successor, new))


def desaturate(concept: ELConcept, holds: Callable[[ELConcept], bool]) -> ELConcept:
    """
    Concept desaturation: try dropping each concept name from each node of *concept*'s
    tree, root first (names and r-successors in sorted order), and keep it dropped when
    ``holds`` still accepts the whole concept without it.  Later checks see the earlier
    drops, and the result is the concept the last accepted check was about.

    Left desaturation (Lemma 6) asks O, ``holds(C) = MQ(C ⊑ rhs)`` (``desaturate_left``);
    the LLM oracle asks H, to simplify a proposal to an equivalent one.
    """
    def _walk(node: ELConcept, in_tree: InTree) -> ELConcept:
        current = node
        for name in sorted(node.atoms):
            candidate = ELConcept(current.atoms - {name}, current.existentials)
            if holds(in_tree(candidate)):
                current = candidate
        for role, successor in sorted(node.existentials, key=existential_key):
            simplified = _walk(successor, in_tree_below(in_tree, current, role, successor))
            current = replace_successor(current, role, successor, simplified)
        return current

    return _walk(concept, lambda c: c)


# ---------------------------------------------------------------------------
# Line 4: normalise a counterexample (Lemma 4)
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
    if counterexample.lhs.is_atomic_in(signature) or counterexample.rhs.is_atomic_in(signature):
        return counterexample

    # Search all of Σ_O for an atomic rhs that gives a positive counterexample
    # (Lemma 4 case b: A ∈ Σ_O s.t. C ⊑ A is entailed by O but not by H)
    for atom in sorted(signature):
        candidate = GCI(lhs=counterexample.lhs, rhs=ELConcept({atom}))
        if MQ(candidate) and not H_MQ(candidate):
            return candidate

    # Lemma 4 cases 1 and 2: the first loop failed, so property (‡) holds and D
    # must have an existential conjunct ∃r.F that is a positive CE.
    for role, filler in sorted(counterexample.rhs.existentials, key=existential_key):
        existential = ELConcept(existentials={(role, filler)})
        ce_existential = GCI(lhs=counterexample.lhs, rhs=existential)
        if not (MQ(ce_existential) and not H_MQ(ce_existential)):
            continue

        # Case 1: if C has a conjunct ∃r.F' with O |= F' ⊑ F, then F' ⊑ F is
        # a strictly smaller positive CE — recurse on it.  This is the step
        # that grounds the termination argument in the paper.
        for r_prime, filler_prime in sorted(counterexample.lhs.existentials, key=existential_key):
            if r_prime == role:
                sub_ce = GCI(lhs=filler_prime, rhs=filler)
                if MQ(sub_ce):  # not H_MQ(sub_ce) is logically redundant per the paper's proof of Lemma 4
                    return normalise_counterexample(sub_ce, signature, MQ, H_MQ)

        # Case 2: by Lemma 3, there exists A ∈ Σ_O such that A ⊑ ∃r.F is a
        # positive CE (atomic LHS).
        for atom in sorted(signature):
            candidate = GCI(lhs=ELConcept({atom}), rhs=existential)
            if MQ(candidate) and not H_MQ(candidate):
                return candidate

    # No case applied: by Lemma 4 the oracle's answers are inconsistent.
    return None


# ---------------------------------------------------------------------------
# Lines 5–6: right O-essential (Lemma 5)
# ---------------------------------------------------------------------------

def compute_right_essential(
    lhs: ELConcept,
    rhs: ELConcept,
    hypothesis: set[GCI],
    MQ: Callable[[GCI], bool],
    signature: set[str],
    H_MQ: Callable[[GCI], bool],
    links: Optional[list[GCI]] = None,
    saturation: str = "paper",
) -> GCI:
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

    Concretely, we start from:
      rhs_refined = D' ⊓  ⋂{F' | C' ⊑ F' ∈ H}

    then apply (1) concept saturation on the right, (2) sibling merge, and
    (3) exhaustive right decomposition (re-saturating and re-merging after each
    step), and finally strip the trivial LHS atom from the RHS.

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
    # Collect all right-hand sides of H-axioms whose lhs == C' and conjoin with D'
    rhs_parts_from_H = [gci.rhs for gci in hypothesis if gci.lhs == lhs]
    rhs_refined = conjoin([rhs, *rhs_parts_from_H])

    saturate = in_step(Step.SATURATION, MQ)
    merge = in_step(Step.SIBLING_MERGE, MQ)
    decompose = in_step(Step.DECOMPOSITION, MQ)
    # saturation "hierarchy" (not in the paper): saturation also uses H (saturate_concept_rhs).
    sat_H_MQ = H_MQ if saturation == "hierarchy" else None

    # 1) Concept Saturation, then 2) Sibling Merge — each merge step is validated
    #    against O via MQ so that merging two same-role existentials (e.g. ∃r.D1
    #    and ∃r.D2) is only accepted when O entails lhs ⊑ ∃r.(D1 ⊓ D2).
    rhs_saturated = saturate_concept_rhs(rhs_refined, signature, saturate, lhs=lhs, H_MQ=sat_H_MQ)
    rhs_merged = sibling_merge(rhs_saturated, lhs=lhs, MQ=merge)

    logger.info("refined %s", rhs_refined)
    logger.info("saturated %s", rhs_saturated)
    logger.info("merged %s", rhs_merged)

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
        logger.info("decomposed %s", candidate)
        # Case (a) at the root: the left side moves to a name of the root's label.
        if (
            links is not None
            and candidate.lhs != current_lhs
            and candidate.lhs.is_atomic_in(current_rhs.atoms)
        ):
            links.append(GCI(current_lhs, candidate.lhs))
        current_lhs = candidate.lhs
        current_rhs = candidate.rhs
        if candidate in visited:
            logger.debug("Decomposition cycle at %s; stopping.", candidate)
            break
        visited.add(candidate)

        current_rhs = saturate_concept_rhs(current_rhs, signature, saturate, lhs=current_lhs, H_MQ=sat_H_MQ)
        current_rhs = sibling_merge(current_rhs, lhs=current_lhs, MQ=merge)
        logger.info("re-saturated/merged: %s ⊑ %s", current_lhs, current_rhs)

    # Strip the LHS atom from the RHS — A ⊑ A is always trivially true and adds
    # no information.  compute_right_essential is only called with an atomic LHS,
    # so current_lhs.atoms has exactly one element.
    lhs_atom = next(iter(current_lhs.atoms))
    if lhs_atom in current_rhs.atoms:
        current_rhs = ELConcept(
            atoms=current_rhs.atoms - {lhs_atom},
            existentials=current_rhs.existentials,
        )

    return GCI(lhs=current_lhs, rhs=current_rhs)


def saturate_concept_rhs(
    concept: ELConcept,
    signature: set[str],
    MQ: Callable[[GCI], bool],
    lhs: ELConcept,
    H_MQ: Optional[Callable[[GCI], bool]] = None,
) -> ELConcept:
    """
    Saturate the RHS concept tree, per the paper's concept saturation rule:

        For each node in the tree and each A′ ∈ signature,
        if O ⊨ A ⊑ C′  (where C′ is the concept with A′ added to that node),
        add A′ to that node.

    The check is always anchored to ``lhs`` (the atomic A of the full GCI), so
    every MQ asks ``lhs ⊑ the whole RHS``.

    Rejected candidates are not asked again (not in the paper)
    ---------------------------------------------------------------------------
    The rule as stated re-tries every name not yet in a node after every change
    (the ``while changed`` loop), so a name rejected once is asked again, about a
    larger tree, after each later addition anywhere in the RHS.  This function
    keeps every full RHS the MQ rejected in ``rejected`` (one list per top-level
    call, shared across recursive calls on the fillers) and answers a candidate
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
      filler nodes, alphabetical order is kept (filler saturation can
      depend on name order when a role has multiple incomparable fillers), so
      ``"hierarchy"`` always learns the same GCI as ``"paper"`` whenever H is sound.
    """
    rejected: list[ELConcept] = []
    alpha_names = sorted(signature)
    if H_MQ is not None:
        def above(name: str) -> int:
            return sum(
                1 for other in signature
                if other != name and H_MQ(GCI(ELConcept({name}), ELConcept({other})))
            )
        root_names = sorted(signature, key=lambda n: (above(n), n))
    else:
        root_names = alpha_names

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

    def _saturate(node: ELConcept, in_tree: InTree, names: list[str]) -> ELConcept:
        atoms = set(node.atoms)
        existentials = set(node.existentials)

        changed = True
        while changed:
            changed = False

            new_atoms = set(atoms)
            for atom_prime in names:
                if atom_prime in new_atoms:
                    continue
                candidate = ELConcept(new_atoms | {atom_prime}, existentials)
                if holds(in_tree(candidate)):
                    new_atoms.add(atom_prime)
                    changed = True
            atoms = new_atoms

            new_existentials = set()
            current_node = ELConcept(atoms, existentials)
            for role, filler in sorted(existentials, key=existential_key):
                below = in_tree_below(in_tree, current_node, role, filler)
                saturated_filler = _saturate(filler, below, alpha_names)
                new_existentials.add((role, saturated_filler))
                if saturated_filler != filler:
                    changed = True
            existentials = new_existentials

        return ELConcept(atoms, existentials)

    return _saturate(concept, lambda x: x, root_names)


def sibling_merge(concept: ELConcept, lhs: ELConcept, MQ: Callable[[GCI], bool]) -> ELConcept:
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


def _try_merge_in_concept(
    lhs: ELConcept,
    MQ: Callable[[GCI], bool],
    node: ELConcept,
    in_tree: InTree,
) -> tuple[ELConcept, bool]:
    """
    Attempt ONE valid sibling merge anywhere in the `node` subtree.

    ``in_tree`` gives the whole RHS for a replacement of ``node``
    (``in_tree_below``), so the O-entailment check is always
    performed against  lhs ⊑ the whole RHS,  mirroring the original ExactLearner's
    ``merging()`` which validates every candidate with
    ``myEngineForT.entailed(cl ⊑ tmp.transformToClassExpression())``.

    Returns (new_full_rhs, True) when a valid merge is found, or
    (in_tree(node), False) when none exists.
    """
    # --- try merging exactly two same-role siblings at this node ---
    role_map: dict[str, list[ELConcept]] = {}
    for role, sub in sorted(node.existentials, key=existential_key):
        role_map.setdefault(role, []).append(sub)

    for role, subs in role_map.items():
        for i in range(len(subs)):
            for j in range(i + 1, len(subs)):
                sub1, sub2 = subs[i], subs[j]
                merged_sub = conjoin((sub1, sub2))
                new_node_exs = (
                    {(r, s) for r, s in node.existentials if not (r == role and s in (sub1, sub2))}
                    | {(role, merged_sub)}
                )
                candidate_root = in_tree(ELConcept(node.atoms, new_node_exs))
                if MQ(GCI(lhs=lhs, rhs=candidate_root)):
                    return candidate_root, True

    # --- recurse into children ---
    for target_role, target_sub in sorted(node.existentials, key=existential_key):
        below = in_tree_below(in_tree, node, target_role, target_sub)
        result, found = _try_merge_in_concept(lhs, MQ, target_sub, below)
        if found:
            return result, found

    return in_tree(node), False


def decompose_rhs(
    lhs: ELConcept,
    concept: ELConcept,
    MQ: Callable[[GCI], bool],
    H_MQ: Callable[[GCI], bool],
) -> Optional[GCI]:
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

        if not path:
            # Exclude A' where A' ≡_O lhs (would not make progress).
            # O-equivalence: O |= A' ⊑ lhs  AND  O |= lhs ⊑ A'.
            valid_atoms = frozenset(
                A_prime for A_prime in sorted(node.atoms)
                if not (
                    MQ(GCI(ELConcept({A_prime}), lhs))
                    and MQ(GCI(lhs, ELConcept({A_prime})))
                )
            )
        else:
            valid_atoms = node.atoms

        for A_prime in sorted(valid_atoms):
            A_prime_concept = ELConcept({A_prime})
            for r, sub in sorted(node.existentials, key=existential_key):
                candidate_rhs = ELConcept(existentials={(r, sub)})
                if MQ(GCI(A_prime_concept, candidate_rhs)):
                    if not H_MQ(GCI(A_prime_concept, candidate_rhs)):
                        # Case (a): novel inclusion A' ⊑ ∃r.C_d'
                        return GCI(A_prime_concept, candidate_rhs)
                    # Case (b): strip the subtree; Lemma 5 guarantees H ⊭ result
                    new_concept = remove_subtree(concept, path, r, sub)
                    return GCI(lhs, new_concept)

        for r, sub in sorted(node.existentials, key=existential_key):
            stack.append((path + ((r, sub),), sub))

    return None


# ---------------------------------------------------------------------------
# Lines 7–8: left O-essential (Lemma 6)
# ---------------------------------------------------------------------------

def compute_left_essential(
    lhs: ELConcept,
    rhs: ELConcept,
    MQ: Callable[[GCI], bool],
    signature: set[str],
    H_MQ: Callable[[GCI], bool],
) -> GCI:
    """
    Compute a *left O-essential* α from the GCI  lhs ⊑ rhs
    (used in line 8 of Algorithm 1, when rhs ∈ Σ_O ∩ N_C but lhs is not atomic).

    Intuition
    ---------
    We want to *weaken* the left-hand side as much as possible while the GCI
    remains entailed by O and cannot be derived from H alone.
    """
    # Step 1: H-saturate the LHS before starting decomposition.
    current_lhs = saturate_left(lhs, signature, H_MQ)
    current_rhs = rhs

    # Step 2: Exhaustive decomposition — applied per Lemma 6 of the paper.
    # Each step can shrink the LHS (Case 1 prune) or replace the whole GCI
    # with a smaller subtree (Case 2 zoom).  H-saturation is reapplied after
    # each step: the smaller LHS may expose new H-entailments that enable a
    # further decomposition (see paper example: ∃hasChild.∃hasParent.> ⊑ Human
    # can only be decomposed after H-saturation adds Human to ∃hasParent.>).
    decompose = in_step(Step.LEFT_DECOMPOSITION, MQ)
    while True:
        candidate = decompose_left(current_lhs, current_rhs, decompose, H_MQ, signature)
        if candidate is None:
            break
        logger.info("decomposed left: %s", candidate)
        current_lhs = saturate_left(candidate.lhs, signature, H_MQ)
        current_rhs = candidate.rhs
        logger.info("re-saturated left: %s ⊑ %s", current_lhs, current_rhs)

    # Step 3: Desaturate — remove atoms from the LHS that are redundant under O.
    lhs_essential = desaturate_left(current_lhs, current_rhs, in_step(Step.LEFT_DESATURATION, MQ))
    return GCI(lhs=lhs_essential, rhs=current_rhs)


def saturate_left(lhs: ELConcept, signature: set[str], H_MQ: Callable[[GCI], bool]) -> ELConcept:
    """
    If H |= concept ⊑ A', then add A' to the atoms of the concept.
    This must be done recursively for all nested concepts in existentials.
    """
    # 1. Saturate the nested concepts first (bottom-up)
    new_exs = [
        (role, saturate_left(nested_concept, signature, H_MQ))
        for role, nested_concept in sorted(lhs.existentials, key=existential_key)
    ]

    # Create a temporary concept with saturated children to check the current node
    intermediate_C = ELConcept(lhs.atoms, new_exs)

    # 2. Add any concept name from the vocabulary that is implied by H
    new_atoms = set(intermediate_C.atoms)
    for A_prime in sorted(signature):
        if H_MQ(GCI(intermediate_C, ELConcept({A_prime}))):
            new_atoms.add(A_prime)

    return ELConcept(atoms=new_atoms, existentials=new_exs)


def decompose_left(
    lhs: ELConcept,
    rhs: ELConcept,
    MQ: Callable[[GCI], bool],
    H_MQ: Callable[[GCI], bool],
    signature: set[str],
) -> Optional[GCI]:
    """
    Apply ONE step of "Decomposition on the left for O" and return the
    resulting GCI, or None if no decomposition rule fires.

    Call repeatedly (with H-saturation between steps) to apply exhaustively,
    as required by Lemma 6 of the paper.

    Note: the paper (page 3) contains a typo — both cases of the rule list
    the same consequence Cd ⊑ A'.  Read as intended:
      Case 1 (prune):   if O ⊨ lhs|⁻_d↓ ⊑ A' for a name A' not in the root's
                        label (rhs first, then the rest of ΣO), return
                        lhs|⁻_d↓ ⊑ A'.  Any name, as printed and as in KR 2014
                        Lemma 8: Lemma 6's size bound needs it (tests 95–96).
                        No H-check needed: H-saturation has already put every
                        name H implies into the root's label.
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

        # Case 1 (prune): remove the subtree rooted at node from lhs; if the
        # result still forces rhs under O, return it immediately.
        pruned = remove_subtree(lhs, parent_path, role, node)
        if MQ(GCI(pruned, rhs)):
            return GCI(pruned, rhs)

        # Lemma 6 as printed: the cut may keep any name A′
        # that the smaller left side implies under O and that is not in the root's
        # H-saturated label; H ⊭ pruned ⊑ A′ then holds automatically.
        for A_prime in sorted(signature - lhs.atoms - rhs.atoms):
            if MQ(GCI(pruned, ELConcept({A_prime}))):
                return GCI(pruned, ELConcept({A_prime}))

        # Case 2 (subtree zoom): find A' ∈ ΣO that the subtree implies
        # under O but H does not yet entail.
        for A_prime in sorted(signature):
            if A_prime in node.atoms:
                continue  # trivially entailed; not informative
            A_prime_concept = ELConcept({A_prime})
            if MQ(GCI(node, A_prime_concept)) and not H_MQ(GCI(node, A_prime_concept)):
                return GCI(node, A_prime_concept)

        # Descend into deeper nodes.
        for r, sub in sorted(node.existentials, key=existential_key):
            stack.append((parent_path + ((role, node),), r, sub))

    return None


def desaturate_left(lhs: ELConcept, rhs: ELConcept, MQ: Callable[[GCI], bool]) -> ELConcept:
    """
    Concept desaturation on the left side of the inclusion lhs ⊑ rhs.

    Mirrors Java ExactLearner.unsaturateLeft(): iterates over every node in the
    LHS concept tree and, for each atomic concept name in the node's label,
    attempts to remove it.  The removal is kept when O still entails the GCI
    (checked via MQ); otherwise the atom is restored (``desaturate``).

    This is applied after decompose_left to minimise the left-hand side.
    """
    return desaturate(lhs, lambda c: MQ(GCI(c, rhs)))
