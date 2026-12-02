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
from typing import Callable, Optional

from learner.el_types import (
    ELConcept,
    GCI,
    TreePath,
    conjoin,
    existential_key,
    remove_subtree,
    subsumed_without_axioms,
)
from learner.oracles.base import _in_step

logger = logging.getLogger(__name__)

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

    # Collect all right-hand sides of H-axioms whose lhs == C' and conjoin with D'
    rhs_parts_from_H = [ gci.rhs for gci in hypothesis if gci.lhs == lhs ]
    rhs_refined = conjoin([rhs, *rhs_parts_from_H])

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
    if counterexample.lhs.is_atomic_in(signature) or counterexample.rhs.is_atomic_in(signature):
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
