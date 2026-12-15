"""
test_el_o_essentials.py
=======================
Pytest test suite for Lines 4–9 of Algorithm 1 (el_o_essentials.py): normalisation
and the right and left O-essentials.

Each test targets a specific function or branch, using the minimal ontology in
ontologies/test_minimal.ttl (and hand-coded oracles where isolation matters).
The learning loop is tested in test_el_algorithm.py; the test numbers run
across both files.

Run with:
    pytest                          # ELK reasoner, compact output
    pytest -v                       # verbose output

Tests 1, 2, 14, 17, 23 require a live reasoner and are skipped automatically
when the chosen reasoner cannot start.  All others always run.

Test catalogue
--------------
 1  saturate_concept_rhs   — atoms propagated transitively via MQ (lhs = A)
 2  saturate_concept_rhs   — filler of ∃r.C gets D added because O ⊨ B ⊑ ∃r.(C⊓D)
 3  sibling_merge          — two same-role branches merged; one existential with C⊓D filler
 4  sibling_merge          — pairwise merge within three siblings; all-at-once rejected
 5  sibling_merge          — single ∃r.C branch left unchanged
 6  sibling_merge          — different-role siblings (∃r.C, ∃s.C) are never merged
 7  decompose_rhs case (a) — inner node fires, emits B ⊑ ∃s.F
 8  decompose_rhs          — root atom B ≢_O A included; decomposition fires
 9  decompose_rhs          — root atom B ≡_O A excluded; returns None
10  decompose_rhs case (b) — ∃s.F already in H; subtree stripped from filler
11  decompose_rhs          — no atom+existential node → returns None
12  saturate_left          — H: A⊑B adds B to the LHS of concept A
13  saturate_left          — transitivity: H has A⊑B and B⊑C; C added via H_MQ
14  decompose_left case 1  — prune ∃r.C; A⊓B still forces E → returns A⊓B ⊑ E
15  decompose_left         — no existentials to prune or zoom; returns None
16  decompose_left         — pruned=⊤ fails; C implies no new A' → returns None
17  decompose_left case 2  — subtree zoom: G ⊑ E fires
18  desaturate_left        — both atoms essential; LHS unchanged
19  desaturate_left        — one redundant atom removed from LHS
20  desaturate_left        — nested atom in existential filler removed
21  desaturate_left        — real MQ: B dropped from A⊓B (A⊑B in O collapses LHS)
81  desaturate_left        — two r-successors become one: the result is what the last MQ accepted
22  compute_right_essential — ∃r.C: saturation adds B to root, decomposition fires → GCI 3
23  compute_right_essential — sibling merge fires; two ∃r. → ∃r.(C⊓D)
24  compute_right_essential — decompose_rhs case (a) inside right-essential
25  compute_left_essential  — A⊓B ⊑ E: B dropped because A⊑B in O; result is A ⊑ E
26  compute_left_essential  — existential-only LHS kept intact (GCI 5)
27  compute_left_essential  — H-saturation must precede decompose_left (paper page 3)
28  normalise_counterexample — already normalised (atomic LHS)
29  normalise_counterexample — already normalised (atomic RHS)
30  normalise_counterexample — compound RHS; atomic CE found and confirmed as positive CE
31  normalise_counterexample — case (b) H_MQ filter: atoms already in H are skipped
32  normalise_counterexample — case 1: recursive reduction on matching existential filler
33  normalise_counterexample — case 2: atomic LHS via Lemma 3 (no matching filler in C)
34  normalise_counterexample — case 1 depth-2 recursion: ∃r.∃r.A ⊑ ∃r.∃r.B → A ⊑ B
41  normalise_counterexample — inconsistent oracle (accepts C ⊑ D, rejects all it implies): None
44  remove_subtree          — removes at the one position its path names, also when the tree shares objects
45  compute_right_essential — an inconsistent oracle's decomposition cycle stops at the first repeat
48  saturate_concept_rhs   — a rejected candidate is not asked again once the node grows (inconsistent oracle)
49  saturate_concept_rhs   — a rejection inside a filler still applies after the root gains a name
53  compute_right_essential — links: decomposition at the root from Cat to Carnivore reports Cat ⊑ Carnivore
55  saturate_concept_rhs    — hierarchy: a no to a name rules out the names H puts below it; same result, fewer MQs
71  saturate_concept_rhs    — hierarchy keeps alphabetical order inside fillers: the same GCI as "paper" when H is sound
95  decompose_left case 1  — the cut keeps any name, not only the target: ⊑ CityParent fails, ⊑ Parent holds
96  compute_left_essential  — Lemma 6's bound with the any-name cut: 2 nodes (3 when only the target counts)
"""

from __future__ import annotations

import pytest

from learner.el_types import ELConcept, GCI, subsumed_without_axioms
from learner.el_o_essentials import (
    compute_left_essential,
    compute_right_essential,
    decompose_left,
    decompose_rhs,
    normalise_counterexample,
    remove_subtree,
    saturate_concept_rhs,
    saturate_left,
    sibling_merge,
    desaturate_left,
)

from el_helpers import (
    A,
    AB,
    B,
    C,
    CARNIVORE_RULE,
    CAT,
    CAT_CE,
    CAT_LINK,
    CAT_O,
    CAT_SIG,
    E,
    F,
    G,
    INCONSISTENT_CE,
    SIG,
    TARGET_O,
    entails,
    rA,
    rBsF,
    rC,
    rC_rD,
    rD,
    sF,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def mq(reasoner_oracle):
    """
    Return an MQ callable backed by the live reasoner when available, or a
    structural fallback that checks direct membership in TARGET_O otherwise.
    The fallback is sufficient for tests that don't need the full closure.
    """
    if reasoner_oracle is not None:
        return reasoner_oracle.MQ

    def _structural(gci: GCI) -> bool:
        if gci in TARGET_O:
            return True
        for mid in TARGET_O:
            if (
                GCI(gci.lhs, mid.lhs) in TARGET_O
                and GCI(mid.rhs, gci.rhs) in TARGET_O
            ):
                return True
        return False

    return _structural


@pytest.fixture
def h_mq():
    """H_MQ for tests where H = ∅ — nothing is entailed by the hypothesis."""
    return lambda gci: False


@pytest.fixture
def req(reasoner_oracle):
    """Skip the calling test if the ELK reasoner is unavailable."""
    if reasoner_oracle is None:
        pytest.skip("ELK reasoner unavailable")
    return reasoner_oracle


# ===========================================================================
# 1–2  saturate_concept_rhs
# ===========================================================================


def test_01_saturate_atoms(req, mq):
    result = saturate_concept_rhs(A, SIG, mq, lhs=A)
    assert result.atoms == frozenset({"A", "B", "E", "F"})


def test_02_saturate_filler(req, mq):
    # lhs = B; O ⊨ B ⊑ ∃r.(C⊓D) (GCI 3), so filler C must gain atom D.
    result = saturate_concept_rhs(rC, SIG, mq, lhs=B)
    inner = next(f for role, f in result.existentials if role == "r")
    assert inner.atoms == frozenset({"C", "D"})


# ===========================================================================
# 3–6  sibling_merge
# ===========================================================================


def test_03_sibling_merge_two_branches(mq):
    # Two same-role branches ∃r.C and ∃r.D must be merged into a single
    # ∃r.(C⊓D) because O ⊨ B ⊑ ∃r.(C⊓D) (GCI 3).
    merged = sibling_merge(rC_rD, lhs=B, MQ=mq)
    assert len(merged.existentials) == 1
    _, filler = next(iter(merged.existentials))
    assert filler.atoms == frozenset({"C", "D"})


def test_04_sibling_merge_pairwise_within_three():
    # Three same-role siblings: ∃r.A, ∃r.B, ∃r.C.
    # O entails merging A with B (leaving C separate) but NOT the 3-way merge A⊓B⊓C.
    three_siblings = ELConcept(existentials=frozenset({("r", A), ("r", B), ("r", C)}))
    after_merge    = ELConcept(existentials=frozenset({("r", AB), ("r", C)}))

    def mock_mq(gci):
        return gci.rhs == after_merge

    result = sibling_merge(three_siblings, lhs=A, MQ=mock_mq)
    assert len(result.existentials) == 2
    fillers = {f for _, f in result.existentials}
    assert AB in fillers
    assert C in fillers


def test_05_sibling_merge_single_branch(mq):
    assert sibling_merge(rC, lhs=A, MQ=mq) == rC


def test_06_sibling_merge_different_roles_not_merged():
    # ∃r.C and ∃s.C share the same filler but have different roles; they must
    # never be merged, regardless of what MQ says.
    rC_sC = ELConcept(existentials=frozenset({("r", C), ("s", C)}))
    result = sibling_merge(rC_sC, lhs=A, MQ=lambda _: True)
    assert len(result.existentials) == 2
    assert {role for role, _ in result.existentials} == {"r", "s"}


# ===========================================================================
# 7–11  decompose_rhs
# ===========================================================================


def test_07_decompose_rhs_case_a(mq):
    # Case (a): inner node has {B, ∃s.F}; O |= B ⊑ ∃s.F; H empty → emit B ⊑ ∃s.F.
    result = decompose_rhs(A, rBsF, mq, lambda _: False)
    assert result == GCI(B, sF)


def test_08_decompose_rhs_root_atom_not_o_equiv(mq):
    # Root has atom B (e.g. added by prior saturation) and existential ∃r.C.
    # B ≢_O A (O ⊭ B ⊑ A), so the paper allows A'=B at the root.
    B_rC = ELConcept(atoms=frozenset({"B"}), existentials=frozenset({("r", C)}))

    def mock_mq(gci: GCI) -> bool:
        # O |= B ⊑ ∃r.C  (triggers case (a) with A'=B at root).
        # All other queries (including B ⊑ A and A ⊑ B) return False,
        # confirming B ≢_O A.
        return gci == GCI(B, rC)

    result = decompose_rhs(A, B_rC, mock_mq, lambda _: False)
    assert result == GCI(B, rC)


def test_09_decompose_rhs_root_atom_o_equiv_excluded():
    # Root has atom B where B ≡_O A (O |= B ⊑ A and O |= A ⊑ B).
    # The paper excludes such A' at the root — decomposing with an O-equivalent
    # atom would not make progress toward a smaller counterexample.
    B_rC = ELConcept(atoms=frozenset({"B"}), existentials=frozenset({("r", C)}))

    def mock_mq(gci: GCI) -> bool:
        if gci == GCI(B, A) or gci == GCI(A, B):
            return True
        if gci == GCI(B, rC):
            return True
        return False

    result = decompose_rhs(A, B_rC, mock_mq, lambda _: False)
    assert result is None


def test_10_decompose_rhs_case_b(mq):
    # Case (b): H already knows B ⊑ ∃s.F → strip ∃s.F subtree, return A ⊑ ∃r.B.
    H: set[GCI] = {GCI(B, sF)}
    result = decompose_rhs(A, rBsF, mq, lambda gci: gci in H)
    expected = GCI(A, ELConcept(existentials=frozenset({("r", B)})))
    assert result == expected


def test_11_decompose_rhs_no_mixed_node(mq):
    # ∃r.C: root has only an existential, filler C has only an atom → no mixed node.
    result = decompose_rhs(A, rC, mq, lambda _: False)
    assert result is None


# ===========================================================================
# 12–13  saturate_left
# ===========================================================================


def test_12_saturate_left_adds_implied_atom():
    # H contains A ⊑ B; saturating {A} via H should add B.
    H = {GCI(A, B)}
    result = saturate_left(A, SIG, lambda gci: gci in H)
    assert result.atoms == frozenset({"A", "B"})


def test_13_saturate_left_transitivity():
    # H: A ⊑ B, B ⊑ C.  A complete H_MQ (as a real reasoner provides) exposes
    # the transitive closure, so saturate_left must add both B and C to {A}.
    h_mq_transitive = lambda gci: gci in {GCI(A, B), GCI(B, C), GCI(A, C)}
    result = saturate_left(A, SIG, h_mq_transitive)
    assert frozenset({"A", "B", "C"}) <= result.atoms


# ===========================================================================
# 14–17  decompose_left
# ===========================================================================


def test_14_decompose_left_case1_prune(req, mq):
    # LHS = A ⊓ B ⊓ ∃r.C, RHS = E.
    # Case 1 (prune): remove ∃r.C → pruned = A⊓B. O |= A⊓B ⊑ E (GCI 4) → fires.
    lhs = ELConcept(atoms=frozenset({"A", "B"}), existentials=frozenset({("r", C)}))
    result = decompose_left(lhs, E, mq, lambda _: False, SIG)
    assert result == GCI(AB, E)


def test_15_decompose_left_no_existentials(mq):
    # LHS = A⊓B has no existentials — no non-root node to prune or zoom into.
    result = decompose_left(AB, E, mq, lambda _: False, SIG)
    assert result is None


def test_16_decompose_left_prune_fails_no_zoom(mq):
    # LHS = ∃r.C. Case 1: pruned = ⊤; O ⊭ ⊤ ⊑ F. Case 2: O ⊭ C ⊑ A' for
    # any A' ∈ SIG (GCI 5 says ∃r.C ⊑ F, not C ⊑ F). Both cases fail → None.
    result = decompose_left(rC, F, mq, lambda _: False, SIG)
    assert result is None


def test_17_decompose_left_case2_subtree_zoom(req, mq):
    # LHS = ∃r.G, RHS = F. Case 1: pruned = ⊤; O ⊭ ⊤ ⊑ F.
    # Case 2: O |= G ⊑ E (GCI 6a) and H ⊭ G ⊑ E → fires, returning G ⊑ E.
    rG = ELConcept(existentials=frozenset({("r", G)}))
    result = decompose_left(rG, F, mq, lambda _: False, SIG)
    assert result == GCI(G, E)


# ===========================================================================
# 18–21  desaturate_left
# ===========================================================================


def test_18_unsaturate_left_essential_atoms_unchanged():
    # Mock where only A⊓B ⊑ E holds; neither A alone nor B alone forces E.
    def mock_mq(gci: GCI) -> bool:
        return gci.lhs == AB and gci.rhs == E

    result = desaturate_left(AB, E, mock_mq)
    assert result.atoms == frozenset({"A", "B"})


def test_19_unsaturate_left_redundant_atom_removed():
    # Mock where A alone suffices (A ⊑ E holds), so B is redundant in A⊓B ⊑ E.
    def mock_mq(gci: GCI) -> bool:
        if gci.rhs != E:
            return False
        return gci.lhs in (AB, A)

    result = desaturate_left(AB, E, mock_mq)
    assert result.atoms == frozenset({"A"})
    assert not result.existentials


def test_20_unsaturate_left_nested_filler_atom_removed():
    # LHS = ∃r.(A⊓B), RHS = F.
    # Mock: ∃r.A ⊑ F holds, so B is redundant inside the filler.
    rA_only = ELConcept(existentials=frozenset({("r", A)}))
    rAB     = ELConcept(existentials=frozenset({("r", AB)}))

    def mock_mq(gci: GCI) -> bool:
        if gci.rhs != F:
            return False
        return gci.lhs in (rAB, rA_only)

    result = desaturate_left(rAB, F, mock_mq)
    assert len(result.existentials) == 1
    _, filler = next(iter(result.existentials))
    assert filler.atoms == frozenset({"A"})


def test_21_unsaturate_left_real_mq_b_dropped(mq):
    # O contains A ⊑ B (GCI 1), which makes A alone sufficient to satisfy
    # A⊓B ⊑ E (GCI 4).  desaturate_left should therefore drop B from the LHS.
    result = desaturate_left(AB, E, mq)
    assert result.atoms == frozenset({"A"})
    assert not result.existentials


def test_81_unsaturate_left_returns_what_the_last_mq_accepted():
    # LHS = ∃r.(A⊓B) ⊓ ∃r.B.  Dropping A from the first r-successor makes it ∃r.B, the
    # same as its sibling, so the two become one; dropping B from that one is then
    # accepted.  An inconsistent teacher can answer this way (yes to ∃r.⊤ ⊑ E, no to the
    # more specific ∃r.⊤ ⊓ ∃r.B ⊑ E).  The result is ∃r.⊤, the concept the last
    # accepted MQ was about (an earlier version returned ∃r.B ⊓ ∃r.⊤, which is ∃r.B).
    top = ELConcept()
    r = lambda filler: ELConcept(existentials=frozenset({("r", filler)}))
    lhs = ELConcept(existentials=frozenset({("r", AB), ("r", B)}))
    accepted = {r(B), r(top)}
    asked = []

    def mock_mq(gci: GCI) -> bool:
        asked.append(gci.lhs)
        return gci.rhs == E and gci.lhs in accepted

    assert desaturate_left(lhs, E, mock_mq) == r(top)
    both = ELConcept(existentials=frozenset({("r", top), ("r", B)}))
    assert asked == [r(B), both, r(top)]


# ===========================================================================
# 22–24  compute_right_essential
# ===========================================================================


def test_22_right_essential_simple(mq):
    # GCI 2: A ⊑ ∃r.C as counterexample with lhs = A.
    # Saturation adds B, E, F to the root and D to the filler → A⊓B⊓E⊓F⊓∃r.(C⊓D).
    # Decomposition fires: B ≢_O A and O ⊨ B ⊑ ∃r.(C⊓D) (GCI 3) → lhs becomes B.
    # Exhaustive loop: re-saturate ∃r.(C⊓D) with lhs=B → adds F (via GCI 3+5).
    result = compute_right_essential(A, rC, set(), mq, SIG, lambda _: False)
    expected_rhs = ELConcept(
        atoms=frozenset({"F"}),
        existentials=frozenset({("r", ELConcept(atoms=frozenset({"C", "D"})))}),
    )
    assert result == GCI(B, expected_rhs)


def test_23_right_essential_sibling_merge(req, mq):
    # GCI 3: H has B ⊑ ∃r.C; new CE is B ⊑ ∃r.D → merge → ∃r.(C⊓D).
    H: set[GCI] = {GCI(B, rC)}
    result = compute_right_essential(B, rD, H, mq, SIG, lambda gci: gci in H)
    r, filler = next(iter(result.rhs.existentials))
    assert len(result.rhs.existentials) == 1
    assert r == "r"
    assert filler.atoms == frozenset({"C", "D"})


def test_24_right_essential_decompose_case_a(mq):
    # GCI 7: A ⊑ ∃r.(B⊓∃s.F).
    # After saturation, decomposition fires at the inner node: B ≢_O A and
    # O ⊨ B ⊑ ∃s.F (GCI 8) → lhs becomes B, rhs becomes ∃s.F.
    # Exhaustive loop: re-saturate ∃s.F with lhs=B → adds F (via GCI 3+5).
    result = compute_right_essential(A, rBsF, set(), mq, SIG, lambda _: False)
    expected_rhs = ELConcept(
        atoms=frozenset({"F"}),
        existentials=frozenset({("s", F)}),
    )
    assert result == GCI(B, expected_rhs)


# ===========================================================================
# 25–27  compute_left_essential
# ===========================================================================


def test_25_left_essential_conjunctive_lhs(mq):
    # GCI 4: A ⊓ B ⊑ E.  O contains A ⊑ B (GCI 1), so A alone already forces E.
    # The desaturation step removes B, leaving just A as the minimal precondition.
    result = compute_left_essential(AB, E, mq, SIG, lambda _: False)
    assert result.lhs.atoms == frozenset({"A"})
    assert result.rhs == E


def test_26_left_essential_existential_lhs(mq):
    # GCI 5: ∃r.C ⊑ F; existential-only LHS returned unchanged.
    result = compute_left_essential(rC, F, mq, SIG, lambda _: False)
    assert result == GCI(rC, F)


def test_27_left_essential_h_saturation_enables_decompose():
    # CE: ∃r.C ⊑ E.  H = {C ⊑ B}.  O |= C⊓B ⊑ E, but O ⊭ C ⊑ E alone.
    # Without H-saturation decompose_left sees inner node C and case 2 finds
    # nothing.  After H-saturation adds B to C, the inner node becomes C⊓B
    # and case 2 fires: O |= C⊓B ⊑ E and H ⊭ C⊓B ⊑ E.
    # (Paper page 3: "can only be decomposed … if we apply concept saturation
    # for H first".)
    CB = ELConcept(atoms=frozenset({"C", "B"}))
    rC_concept = ELConcept(existentials=frozenset({("r", C)}))
    H = {GCI(C, B)}

    def mock_mq(gci):
        return gci.lhs == CB and gci.rhs == E

    result = compute_left_essential(rC_concept, E, mock_mq, SIG, lambda gci: gci in H)
    # decompose_left zooms into C⊓B → GCI(C⊓B, E).
    # desaturate_left cannot drop either atom (neither alone satisfies mock_mq).
    assert result == GCI(CB, E)


# ===========================================================================
# 28–34  normalise_counterexample
# ===========================================================================


def test_28_normalise_atomic_lhs(mq, h_mq):
    ce = GCI(A, rC)
    assert normalise_counterexample(ce, SIG, mq, h_mq) == ce


def test_29_normalise_atomic_rhs(mq, h_mq):
    ce = GCI(AB, E)
    assert normalise_counterexample(ce, SIG, mq, h_mq) == ce


def test_30_normalise_compound_rhs_finds_atomic_ce(mq, h_mq):
    # LHS = A⊓B (non-atomic), RHS = E⊓F (two atoms).
    # normalise_counterexample must find an atomic RHS that is a genuine
    # positive CE: O-entailed, H-not-entailed, and in Σ_O.
    rhs = ELConcept(atoms=frozenset({"E", "F"}))
    result = normalise_counterexample(GCI(AB, rhs), SIG, mq, h_mq)
    assert len(result.rhs.atoms) == 1
    assert not result.rhs.existentials
    atom = next(iter(result.rhs.atoms))
    assert atom in SIG
    assert mq(result)
    assert not h_mq(result)


def test_31_normalise_case_b_hmq_filter(mq):
    # H already entails C ⊑ A and C ⊑ B (trivially true conjuncts); the
    # function must skip those and find E instead (O |= A⊓B ⊑ E, GCI 4).
    blocked = {A, B}
    h_mq_partial = lambda gci: ELConcept(atoms=gci.rhs.atoms) in blocked and not gci.rhs.existentials
    result = normalise_counterexample(GCI(AB, E), SIG, mq, h_mq_partial)
    assert result.rhs not in blocked
    assert len(result.rhs.atoms) == 1
    assert not result.rhs.existentials
    assert mq(result)


def test_32_normalise_case1_recursive(h_mq):
    # Case 1: C = ∃r.A, D = ∃r.B.  Case (b) finds nothing.  C has conjunct
    # ∃r.A matching role r of D; O |= A ⊑ B (sub-CE).
    # The function recurses on A ⊑ B, which is already normalised (lhs atomic).
    rB = ELConcept(existentials=frozenset({("r", B)}))
    ce = GCI(rA, rB)

    def mock_mq(gci):
        if gci == GCI(rA, rB):
            return True
        if gci == GCI(A, B):
            return True
        return False

    result = normalise_counterexample(ce, SIG, mock_mq, h_mq)
    assert result == GCI(A, B)


def test_33_normalise_case2_atomic_lhs(h_mq):
    # Case 2: C = ∃r.D, D = ∃r.C.  Case (b) finds nothing.  C has conjunct
    # ∃r.D but O ⊭ D ⊑ C (Case 1 skipped).  O |= A ⊑ ∃r.C (GCI 2), so
    # Case 2 returns the atomic-LHS CE A ⊑ ∃r.C.
    ce = GCI(rD, rC)

    def mock_mq(gci):
        if gci == GCI(rD, rC):
            return True
        if gci == GCI(A, rC):
            return True
        return False

    result = normalise_counterexample(ce, SIG, mock_mq, h_mq)
    assert result == GCI(A, rC)
    assert len(result.lhs.atoms) == 1
    assert not result.lhs.existentials


def test_34_normalise_case1_depth2_recursion():
    # CE: ∃r.∃r.A ⊑ ∃r.∃r.B.
    # Step 1: case 1 fires (LHS has ∃r.∃r.A, role matches) → recurse on ∃r.A ⊑ ∃r.B.
    # Step 2: case 1 fires again (LHS has ∃r.A, role matches) → recurse on A ⊑ B.
    # Step 3: A is atomic → return A ⊑ B immediately.
    rrA = ELConcept(existentials=frozenset({("r", rA)}))
    rB  = ELConcept(existentials=frozenset({("r", B)}))
    rrB = ELConcept(existentials=frozenset({("r", rB)}))
    ce  = GCI(rrA, rrB)

    positive = {ce, GCI(rA, rB), GCI(A, B)}
    result = normalise_counterexample(ce, SIG, lambda gci: gci in positive, lambda _: False)
    assert result == GCI(A, B)


# ===========================================================================
# 41, 44–45  an inconsistent oracle, subtree paths, a decomposition cycle
# ===========================================================================


def test_41_normalise_inconsistent_oracle_returns_none():
    mq = lambda gci: gci == INCONSISTENT_CE
    h_mq = lambda gci: False
    assert normalise_counterexample(INCONSISTENT_CE, {"A", "B", "C"}, mq, h_mq) is None


def test_44_remove_subtree_by_path():
    # The same filler object under r and under s: removing ∃t.C below r must leave
    # the s-branch alone.  (By object identity, both branches would lose it.)
    C = ELConcept(frozenset({"C"}))
    X = ELConcept(frozenset({"B"}), frozenset({("t", C)}))
    shared = ELConcept(frozenset({"A"}), frozenset({("r", X), ("s", X)}))
    expected = ELConcept(frozenset({"A"}), frozenset({
        ("r", ELConcept(frozenset({"B"}))), ("s", X),
    }))
    assert remove_subtree(shared, (("r", X),), "t", C) == expected
    # At the root (empty path), only the root's conjunct goes.
    assert remove_subtree(shared, (), "s", X) == ELConcept(frozenset({"A"}), frozenset({("r", X)}))


def test_45_right_essential_stops_at_decomposition_cycle():
    # An oracle that contradicts itself: A ⊑ B and B ⊑ A are denied, but
    # A ⊑ B ⊓ ∃r.C and B ⊑ A ⊓ ∃r.C are confirmed, so each one's saturation holds
    # the other and case (a) alternates A ⊑ ∃r.C, B ⊑ ∃r.C, …  Like upstream's
    # decomposeRight, the loop stops at the first repeat.
    def inconsistent_mq(gci: GCI) -> bool:
        if gci.lhs not in (A, B) or not gci.rhs.atoms <= {"A", "B"}:
            return False
        if not gci.rhs.existentials:
            return gci.rhs.atoms <= gci.lhs.atoms
        return gci.rhs.existentials == {("r", C)}

    result = compute_right_essential(A, rC, set(), inconsistent_mq, {"A", "B", "C"}, lambda _: False)
    assert result == GCI(B, rC)


# ===========================================================================
# 48–49  saturate_concept_rhs: rejected candidates are not asked again
# ===========================================================================
# Added 2026-11-16 (not in the paper): O ⊭ lhs ⊑ R and R′ ⊑ R with no axioms give
# O ⊭ lhs ⊑ R′, so saturation answers such an R′ False without an MQ.


def test_48_saturate_rejected_not_asked_again():
    # An oracle that contradicts itself, as an LLM can: A ⊑ A ⊓ B is rejected, but
    # A ⊑ A ⊓ B ⊓ C would be accepted.  Names are tried in sorted order, so B is
    # rejected, then C added; the paper's rule then asks B again (as A ⊓ B ⊓ C)
    # and would add it.  The rejection now stands.
    answers = {frozenset({"A", "B"}): False, frozenset({"A", "C"}): True,
               frozenset({"A", "B", "C"}): True}
    asked: list[frozenset] = []

    def mq(gci: GCI) -> bool:
        assert gci.lhs == A and not gci.rhs.existentials
        asked.append(gci.rhs.atoms)
        return answers[gci.rhs.atoms]

    result = saturate_concept_rhs(A, {"A", "B", "C"}, mq, lhs=A)
    assert result.atoms == frozenset({"A", "C"})
    assert asked == [frozenset({"A", "B"}), frozenset({"A", "C"})]


def test_49_saturate_filler_rejection_survives_root_change():
    # lhs A, RHS A ⊓ ∃r.C.  True exactly when the root's names are within {A, B} and
    # the filler's within {C}.  Pass 1 adds B at the root and rejects C at the root
    # and A, B in the filler; pass 2 (the root changed) asks none of them again,
    # although the candidates now carry B at the root.
    def ok(rhs: ELConcept) -> bool:
        (role, filler), = rhs.existentials
        return rhs.atoms <= {"A", "B"} and filler.atoms <= {"C"}

    asked: list[ELConcept] = []

    def mq(gci: GCI) -> bool:
        asked.append(gci.rhs)
        return ok(gci.rhs)

    start = ELConcept(frozenset({"A"}), frozenset({("r", C)}))
    result = saturate_concept_rhs(start, {"A", "B", "C"}, mq, lhs=A)
    assert result == ELConcept(frozenset({"A", "B"}), frozenset({("r", C)}))
    assert len(asked) == 4                      # root B, root C, filler A, filler B
    assert len(set(asked)) == len(asked)        # nothing asked twice


# ===========================================================================
# 53  compute_right_essential: decomposition links (not in the paper)
# ===========================================================================
# The Cat example (CAT_O, CAT_CE, …) is in el_helpers.py.


def test_53_right_essential_reports_root_link():
    # Saturation writes Carnivore into the root (MQ Cat ⊑ Carnivore ⊓ ∃eats.Meat);
    # decomposition then moves to Carnivore ⊑ ∃eats.Meat, new to H.  The move from
    # Cat to Carnivore is reported as the link Cat ⊑ Carnivore.
    mq = lambda gci: entails(CAT_O, gci)
    links: list[GCI] = []
    alpha = compute_right_essential(lhs=CAT, rhs=CAT_CE.rhs, hypothesis=set(), MQ=mq,
                                    signature=CAT_SIG, H_MQ=lambda gci: False, links=links)
    assert alpha == CARNIVORE_RULE
    assert links == [CAT_LINK]
    # Without the list (the default), nothing is reported and α is the same.
    assert compute_right_essential(lhs=CAT, rhs=CAT_CE.rhs, hypothesis=set(), MQ=mq,
                                   signature=CAT_SIG, H_MQ=lambda gci: False) == alpha


# ===========================================================================
# 55, 71  saturate_concept_rhs with saturation "hierarchy" (not in the paper)
# ===========================================================================


def test_55_saturation_hierarchy_skips_names_below_a_rejected_one():
    # O says only X ⊑ C; H knows B ⊑ A.  Saturating X ⊑ C tries every name.  With H's
    # hierarchy, A (nothing above it) is tried before B; once X ⊑ C ⊓ A is rejected,
    # X ⊑ C ⊓ B is answered no without an MQ (H ⊨ C ⊓ B ⊑ C ⊓ A).  Same result.
    X, C = ELConcept(frozenset({"X"})), ELConcept(frozenset({"C"}))
    O = {GCI(X, C)}
    H = {GCI(ELConcept(frozenset({"B"})), ELConcept(frozenset({"A"})))}
    sig = {"A", "B", "C", "X"}
    asked = {"paper": [], "hierarchy": []}

    def mq(mode):
        return lambda gci: asked[mode].append(gci) or entails(O, gci)

    paper = saturate_concept_rhs(C, sig, mq("paper"), lhs=X)
    hier = saturate_concept_rhs(C, sig, mq("hierarchy"), lhs=X, H_MQ=lambda gci: entails(H, gci))
    assert paper == hier == ELConcept(frozenset({"C", "X"}))
    with_B = GCI(X, ELConcept(frozenset({"B", "C"})))
    assert with_B in asked["paper"] and with_B not in asked["hierarchy"]
    assert len(asked["hierarchy"]) == len(asked["paper"]) - 1


def test_71_hierarchy_saturation_matches_paper_in_fillers():
    # Code review #4 (Option B): inside ∃r fillers, hierarchy saturation keeps
    # alphabetical order so it learns the exact same GCI as "paper" when H is sound.

    at = lambda *n: ELConcept(frozenset(n), frozenset())

    def hnorm(c):
        atoms = set(c.atoms) | ({"Z"} if "A" in c.atoms else set())
        return ELConcept(frozenset(atoms), frozenset((r, hnorm(f)) for r, f in c.existentials))

    H_MQ = lambda g: subsumed_without_axioms(hnorm(g.lhs), g.rhs)

    def complete(c):
        atoms = set(c.atoms)
        exs = set((r, complete(f)) for r, f in c.existentials)
        if "A" in atoms:
            atoms.add("Z")
        if "X" in atoms:
            exs |= {("r", at("A", "Z")), ("r", at("B", "Z"))}
        return ELConcept(frozenset(atoms), frozenset(exs))

    MQ = lambda g: subsumed_without_axioms(complete(g.lhs), g.rhs)
    sig = {"A", "B", "X", "Z"}
    lhs = at("X")
    rhs = ELConcept(frozenset(), frozenset({("r", ELConcept())}))
    assert saturate_concept_rhs(rhs, sig, MQ, lhs) == saturate_concept_rhs(rhs, sig, MQ, lhs, H_MQ=H_MQ)


# ===========================================================================
# 95–96  decompose_left: the cut keeps any name (Lemma 6 as printed, KR 2014 Lemma 8)
# ===========================================================================

# O = {∃hasChild.Human ⊑ Parent, Parent ⊓ ∃livesIn.City ⊑ CityParent}, decided by completing
# the left side under O (both inclusions are applied bottom-up, then checked structurally).
_HUMAN, _CITY = ELConcept(frozenset({"Human"})), ELConcept(frozenset({"City"}))
_CITY_SIG = {"Adult", "City", "CityParent", "Human", "Parent"}


def _city_complete(c: ELConcept) -> ELConcept:
    exs = frozenset((r, _city_complete(f)) for r, f in c.existentials)
    atoms = set(c.atoms)
    if any(r == "hasChild" and "Human" in f.atoms for r, f in exs):
        atoms.add("Parent")
    if "Parent" in atoms and any(r == "livesIn" and "City" in f.atoms for r, f in exs):
        atoms.add("CityParent")
    return ELConcept(frozenset(atoms), exs)


def _city_mq(gci: GCI) -> bool:
    return subsumed_without_axioms(_city_complete(gci.lhs), gci.rhs)


def test_95_decompose_left_cut_keeps_any_name():
    # Adult ⊓ ∃hasChild.Human ⊓ ∃livesIn.City ⊑ CityParent, H = ∅.  Cutting the city leaves
    # Adult ⊓ ∃hasChild.Human: not a CityParent, but a Parent, so the cut switches to Parent.
    # Adult sorts before Parent and holds trivially at the root: it must be skipped.
    lhs = ELConcept(frozenset({"Adult"}), frozenset({("hasChild", _HUMAN), ("livesIn", _CITY)}))
    cityparent = ELConcept(frozenset({"CityParent"}))
    assert _city_mq(GCI(lhs, cityparent))
    result = decompose_left(lhs, cityparent, _city_mq, lambda _: False, _CITY_SIG)
    adult_with_child = ELConcept(frozenset({"Adult"}), frozenset({("hasChild", _HUMAN)}))
    assert result == GCI(adult_with_child, ELConcept(frozenset({"Parent"})))


def test_96_left_essential_meets_lemma6_bound():
    # The page's example for the Lemma 6 note: the largest left side in O has 2 nodes.  With the
    # target-only cut the result kept all 3 (∃hasChild.Human ⊓ ∃livesIn.City ⊑ CityParent).
    lhs = ELConcept(frozenset(), frozenset({("hasChild", _HUMAN), ("livesIn", _CITY)}))
    result = compute_left_essential(lhs, ELConcept(frozenset({"CityParent"})), _city_mq,
                                    _CITY_SIG, lambda _: False)
    assert result == GCI(ELConcept(frozenset(), frozenset({("hasChild", _HUMAN)})),
                         ELConcept(frozenset({"Parent"})))
