"""
test_el_algorithm.py
====================
Pytest test suite for the EL learning algorithm (el_algorithm.py).

Each test targets a specific function or branch of Algorithm 1, using the
minimal ontology in ontologies/test_minimal.ttl (and hand-coded oracles where
isolation matters).

Run with:
    pytest                          # ELK reasoner, compact output
    pytest -v                       # verbose output

Tests 1, 2, 14, 17, 23, 35–37 require a live reasoner and are skipped
automatically when the chosen reasoner cannot start.  All others always run.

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
18  unsaturate_left        — both atoms essential; LHS unchanged
19  unsaturate_left        — one redundant atom removed from LHS
20  unsaturate_left        — nested atom in existential filler removed
21  unsaturate_left        — real MQ: B dropped from A⊓B (A⊑B in O collapses LHS)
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
35  learn_el_terminology    — completeness: every GCI in O is entailed by H
36  learn_el_terminology    — soundness: every GCI in H is entailed by O
37  learn_el_terminology    — equivalence: EQ returns None after learning
38  learn_el_terminology    — Phase 1 calls on_H_add for each atomic subsumption
39  learn_el_terminology    — progress guard: stops on a counterexample H already entails
40  learn_el_terminology    — progress guard: skips an H-entailed essential; stops only on a repeat
41  normalise_counterexample — inconsistent oracle (accepts C ⊑ D, rejects all it implies): None
42  learn_el_terminology    — a counterexample that cannot be normalised is skipped; stops only on a repeat
43  learn_el_terminology    — an OracleError (EQ or MQ) stops learning and returns the H learned so far
44  remove_subtree          — removes at the one position its path names, also when the tree shares objects
45  compute_right_essential — an inconsistent oracle's decomposition cycle stops at the first repeat
46  learn_el_terminology    — precomputation=False skips Phase 1: no MQ before the first EQ, H starts empty
47  learn_el_terminology    — max_failed_eqs: an EQ's OracleError is tolerated that many times in a row
48  saturate_concept_rhs   — a rejected candidate is not asked again once the node grows (inconsistent oracle)
49  saturate_concept_rhs   — a rejection inside a filler still applies after the root gains a name
50  learn_el_terminology    — reuse: a counterexample H still misses is processed again without an EQ
51  learn_el_terminology    — reuse: reused rounds don't count towards max_iterations (EQs)
52  learn_el_terminology    — reuse: a reused round that adds nothing ends the reuse; the next round asks an EQ
53  compute_right_essential — links: decomposition at the root from Cat to Carnivore reports Cat ⊑ Carnivore
54  learn_el_terminology    — reuse: the link is added with α, so H covers the counterexample after one round
55  saturate_concept_rhs    — hierarchy: a no to a name rules out the names H puts below it; same result, fewer MQs
56  repair                  — a proposal that follows from H: the denied part is refuted, H weakened, later MQs say no
57  repair                  — a wrong filler is refuted part by part; the proposal is queued as a counterexample
58  learn_el_terminology    — repair: one wrong belief, learning with repair ends with H ≡ O, without it does not
59  repair                  — a proposal true of anything (⊤ on the right) is skipped: no axiom is disputed
60  learn_el_terminology    — repair: a failed EQ whose proposals repair H is no failed EQ, for the oracle too
61  repair                  — when the round cap is reached with a refuted statement still entailed, the log says so
62  learn_el_terminology    — repair: a queued proposal H already entails is skipped, learning goes on
63  learn_el_terminology    — repair: the no-progress guard forgets a counterexample once the repair changed H
64  learn_el_terminology    — repair: a counterexample's part refuted in the same EQ never enters H
65  repair                  — repair_majority: a denied part is asked again; refuted only when "no" has 2 of 3
66  learn_el_terminology    — repair_at_once: an EQ whose proposal repaired H ends; learning goes on, H right
67  learn_el_terminology    — refuted_per_repair: the list is empty after each repair; a removed wrong axiom comes back and is repaired again
68  learn_el_terminology    — repair_at_once: a proposal the repair confirms (H now misses it) is that EQ's counterexample, learned in the same round
69  repair                  — each repair's exit is recorded: α confirmed, H changed (H still implies α / the model denies α), H unchanged
70  repair                  — repair_until_confirmed: α also follows from a second H′; its wrong part is found in the same repair
73  learn_el_terminology    — a second run on the same oracle goes as on a fresh one: no refutations, repair log or counts carried over
74  learn_el_terminology    — events: a round that adds only a decomposition link reports the link, not α as added
75  learn_el_terminology    — the oracle records proposals that follow from H only in a run with repair
"""

from __future__ import annotations

import pytest

from learner.el_algorithm import (
    ELConcept,
    GCI,
    Oracle,
    compute_left_essential,
    compute_right_essential,
    decompose_left,
    decompose_rhs,
    learn_el_terminology,
    normalise_counterexample,
    saturate_concept_rhs,
    saturate_left,
    sibling_merge,
    unsaturate_left,
)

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


@pytest.fixture(scope="session")
def learned_h(integration_oracle):
    """
    Run learn_el_terminology once against the integration oracle and cache the
    result.  Tests 35–37 share this fixture so the algorithm executes exactly
    once per session.
    """
    if integration_oracle is None:
        pytest.skip("Reasoner unavailable — integration test skipped")
    return learn_el_terminology(integration_oracle, max_iterations=100)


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
    result = saturate_left(A, H, SIG, lambda gci: gci in H)
    assert result.atoms == frozenset({"A", "B"})


def test_13_saturate_left_transitivity():
    # H: A ⊑ B, B ⊑ C.  A complete H_MQ (as a real reasoner provides) exposes
    # the transitive closure, so saturate_left must add both B and C to {A}.
    H = {GCI(A, B), GCI(B, C)}
    h_mq_transitive = lambda gci: gci in {GCI(A, B), GCI(B, C), GCI(A, C)}
    result = saturate_left(A, H, SIG, h_mq_transitive)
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
# 18–21  unsaturate_left
# ===========================================================================


def test_18_unsaturate_left_essential_atoms_unchanged():
    # Mock where only A⊓B ⊑ E holds; neither A alone nor B alone forces E.
    def mock_mq(gci: GCI) -> bool:
        return gci.lhs == AB and gci.rhs == E

    result = unsaturate_left(AB, E, mock_mq)
    assert result.atoms == frozenset({"A", "B"})


def test_19_unsaturate_left_redundant_atom_removed():
    # Mock where A alone suffices (A ⊑ E holds), so B is redundant in A⊓B ⊑ E.
    def mock_mq(gci: GCI) -> bool:
        if gci.rhs != E:
            return False
        return gci.lhs in (AB, A)

    result = unsaturate_left(AB, E, mock_mq)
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

    result = unsaturate_left(rAB, F, mock_mq)
    assert len(result.existentials) == 1
    _, filler = next(iter(result.existentials))
    assert filler.atoms == frozenset({"A"})


def test_21_unsaturate_left_real_mq_b_dropped(mq):
    # O contains A ⊑ B (GCI 1), which makes A alone sufficient to satisfy
    # A⊓B ⊑ E (GCI 4).  unsaturate_left should therefore drop B from the LHS.
    result = unsaturate_left(AB, E, mq)
    assert result.atoms == frozenset({"A"})
    assert not result.existentials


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
    result = compute_left_essential(AB, E, set(), mq, SIG, lambda _: False)
    assert result.lhs.atoms == frozenset({"A"})
    assert result.rhs == E


def test_26_left_essential_existential_lhs(mq):
    # GCI 5: ∃r.C ⊑ F; existential-only LHS returned unchanged.
    result = compute_left_essential(rC, F, set(), mq, SIG, lambda _: False)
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

    result = compute_left_essential(rC_concept, E, H, mock_mq, SIG, lambda gci: gci in H)
    # decompose_left zooms into C⊓B → GCI(C⊓B, E).
    # unsaturate_left cannot drop either atom (neither alone satisfies mock_mq).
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
# 35–38  learn_el_terminology
# ===========================================================================


def test_35_completeness(learned_h, integration_oracle):
    """Every GCI in O must be entailed by the learned H."""
    missing = [g for g in TARGET_O if not integration_oracle._h_reasoner.entails(g)]
    assert missing == [], f"GCIs in O not entailed by H: {missing}"


def test_36_soundness(learned_h, integration_oracle):
    """Every GCI in H must be semantically entailed by O."""
    spurious = [g for g in learned_h if not integration_oracle.MQ(g)]
    assert spurious == [], f"GCIs in H not entailed by O: {spurious}"


def test_37_equivalence(learned_h, integration_oracle):
    """The oracle must confirm H ≡ O (EQ returns None)."""
    remaining_ce = integration_oracle.EQ(learned_h)
    assert remaining_ce is None, f"Oracle found counterexample: {remaining_ce}"


def test_38_phase1_calls_on_h_add():
    # Regression: on_H_add was previously only called inside the main loop,
    # leaving the H-reasoner uninformed about Phase 1 atomic subsumptions.
    on_h_add_calls: list[GCI] = []

    class MockOracle:
        signature = {"A", "B"}
        mq_count = 0
        eq_count = 0

        def MQ(self, gci):
            self.mq_count += 1
            return gci == GCI(A, B)

        def EQ(self, H):
            self.eq_count += 1
            return None  # converge immediately; we only care about Phase 1 behaviour

        def make_H_MQ(self, H):
            return lambda gci: gci in H

        def on_H_add(self, gci):
            on_h_add_calls.append(gci)

    learn_el_terminology(MockOracle(), max_iterations=1)
    assert GCI(A, B) in on_h_add_calls, (
        "on_H_add was not called for the Phase 1 atomic subsumption A ⊑ B"
    )


def test_39_progress_guard_stops_on_h_entailed_counterexample(caplog):
    # An oracle that keeps returning a counterexample H already entails (as an
    # LLM can) must stop learning at once, not loop until max_iterations.
    class MockOracle:
        signature = {"A", "B"}
        mq_count = 0
        eq_count = 0

        def MQ(self, gci):
            self.mq_count += 1
            return gci == GCI(A, B)

        def EQ(self, H):
            self.eq_count += 1
            return GCI(A, B)  # entailed by H after Phase 1

        def make_H_MQ(self, H):
            return lambda gci: gci in H

        def on_H_add(self, gci):
            pass

    oracle = MockOracle()
    with caplog.at_level("WARNING", logger="learner.el_algorithm"):
        H = learn_el_terminology(oracle, max_iterations=1000)
    assert oracle.eq_count == 1
    assert H == {GCI(A, B)}
    assert "already entailed by H" in caplog.text


@pytest.mark.parametrize("repeat, expected_eqs", [(True, 2), (False, 4)])
def test_40_progress_guard_skips_unproductive_essential(monkeypatch, caplog, repeat, expected_eqs):
    # An O-essential H already entails is skipped, not added.  Learning stops only
    # when the same counterexample comes back with H unchanged (a deterministic
    # LLM judge); fresh counterexamples (PAC sampling) keep it going.
    import learner.el_algorithm as el

    C = ELConcept(frozenset({"C"}))
    ces = [GCI(A, C), GCI(B, C), GCI(C, A)]

    class MockOracle:
        signature = {"A", "B", "C"}
        mq_count = 0
        eq_count = 0

        def MQ(self, gci):
            self.mq_count += 1
            return gci == GCI(A, B)   # Phase 1 adds A ⊑ B; everything else is "no"

        def EQ(self, H):
            self.eq_count += 1
            if repeat:
                return ces[0]
            return ces[self.eq_count - 1] if self.eq_count <= len(ces) else None

        def make_H_MQ(self, H):
            return lambda gci: gci in H

        def on_H_add(self, gci):
            pass

    # Every counterexample yields an essential H already contains.
    monkeypatch.setattr(el, "compute_right_essential", lambda **kw: GCI(A, B))

    oracle = MockOracle()
    with caplog.at_level("WARNING", logger="learner.el_algorithm"):
        H = el.learn_el_terminology(oracle, max_iterations=1000)
    assert H == {GCI(A, B)}
    assert oracle.eq_count == expected_eqs
    assert "skipped" in caplog.text
    assert ("no progress is possible" in caplog.text) is repeat


# An oracle that accepts  A ⊓ B ⊑ ∃r.C  but rejects every GCI that it implies, as an
# inconsistent LLM can: Lemma 4 finds no normalised counterexample.
_R_C = ELConcept(existentials=frozenset({("r", ELConcept(frozenset({"C"})))}))
_INCONSISTENT_CE = GCI(ELConcept(frozenset({"A", "B"})), _R_C)


def test_41_normalise_inconsistent_oracle_returns_none():
    mq = lambda gci: gci == _INCONSISTENT_CE
    h_mq = lambda gci: False
    assert normalise_counterexample(_INCONSISTENT_CE, {"A", "B", "C"}, mq, h_mq) is None


@pytest.mark.parametrize("repeat, expected_eqs", [(True, 2), (False, 3)])
def test_42_unnormalisable_counterexample_skipped(caplog, repeat, expected_eqs):
    # The run must not crash: the counterexample is skipped with a warning that
    # names the inconsistent oracle; a repeat with H unchanged stops learning,
    # fresh counterexamples (PAC sampling) keep it going.
    other_ce = GCI(ELConcept(frozenset({"A", "C"})), _R_C)

    class MockOracle:
        signature = {"A", "B", "C"}
        mq_count = 0
        eq_count = 0

        def MQ(self, gci):
            self.mq_count += 1
            return gci in (_INCONSISTENT_CE, other_ce)

        def EQ(self, H):
            self.eq_count += 1
            if repeat:
                return _INCONSISTENT_CE
            return [_INCONSISTENT_CE, other_ce, None][self.eq_count - 1]

        def make_H_MQ(self, H):
            return lambda gci: gci in H

        def on_H_add(self, gci):
            pass

    oracle = MockOracle()
    with caplog.at_level("WARNING", logger="learner.el_algorithm"):
        H = learn_el_terminology(oracle, max_iterations=1000)
    assert H == set()
    assert oracle.eq_count == expected_eqs
    assert "contradict each other" in caplog.text
    assert ("no progress is possible" in caplog.text) is repeat


@pytest.mark.parametrize("where", ["EQ", "MQ"])
def test_43_oracle_error_returns_h_so_far(caplog, where):
    # An oracle with no usable answer (an LLM reply that does not parse) ends the
    # run with a warning; the H learned before it is kept, not lost to a crash.
    from learner.el_algorithm import OracleError
    C = ELConcept(frozenset({"C"}))

    class MockOracle:
        signature = {"A", "B", "C"}
        mq_count = 0
        eq_count = 0

        def MQ(self, gci):
            self.mq_count += 1
            if where == "MQ" and gci.lhs == C:   # Phase 1 reaches C's row last
                raise OracleError("Unparseable MQ response: 'Let me think'")
            return gci == GCI(A, B)

        def EQ(self, H):
            self.eq_count += 1
            raise OracleError("no usable counterexample in 3 attempts")

        def make_H_MQ(self, H):
            return lambda gci: gci in H

        def on_H_add(self, gci):
            pass

    with caplog.at_level("WARNING", logger="learner.el_algorithm"):
        H = learn_el_terminology(MockOracle(), max_iterations=1000)
    assert H == {GCI(A, B)}
    assert "could not give a usable answer" in caplog.text


def test_44_remove_subtree_by_path():
    # The same filler object under r and under s: removing ∃t.C below r must leave
    # the s-branch alone.  (By object identity, both branches would lose it.)
    from learner.el_algorithm import remove_subtree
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


@pytest.mark.parametrize("precomputation, expected_mqs", [(True, 6), (False, 0)])
def test_46_precomputation_off_skips_phase1(precomputation, expected_mqs):
    class MockOracle:
        signature = {"A", "B", "C"}

        def __init__(self):
            self.mq_count = 0
            self.hypotheses = []

        def MQ(self, gci):
            self.mq_count += 1
            return gci == GCI(A, B)

        def EQ(self, H):
            self.hypotheses.append(set(H))
            return None

        def make_H_MQ(self, H):
            return lambda gci: gci in H

        def on_H_add(self, gci):
            pass

    oracle = MockOracle()
    learn_el_terminology(oracle, max_iterations=10, precomputation=precomputation)
    assert oracle.mq_count == expected_mqs   # Phase 1: one MQ per ordered pair of the 3 names
    assert oracle.hypotheses == [{GCI(A, B)} if precomputation else set()]


@pytest.mark.parametrize("max_failed_eqs, expected_eqs, expected_h", [
    (0, 1, set()),            # the first failed EQ ends learning, as before
    (1, 3, {GCI(A, B)}),      # EQ 1 fails, EQ 2 gives A ⊑ B, EQ 3 says H ≡ O
])
def test_47_failed_eqs_tolerated(caplog, max_failed_eqs, expected_eqs, expected_h):
    from learner.el_algorithm import OracleError

    class MockOracle:
        signature = {"A", "B"}

        def __init__(self):
            self.eq_count = 0

        def MQ(self, gci):
            return gci == GCI(A, B)

        def EQ(self, H):
            self.eq_count += 1
            if self.eq_count == 1:
                raise OracleError("no usable counterexample")
            return None if H else GCI(A, B)

        def make_H_MQ(self, H):
            return lambda gci: gci in H

        def on_H_add(self, gci):
            pass

    oracle = MockOracle()
    with caplog.at_level("WARNING", logger="learner.el_algorithm"):
        H = learn_el_terminology(oracle, max_iterations=10, precomputation=False,
                                 max_failed_eqs=max_failed_eqs)
    assert oracle.eq_count == expected_eqs
    assert H == expected_h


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
# 50–52  learn_el_terminology: reusing a counterexample (not in the paper)
# ===========================================================================
# Added 2026-11-16.  Lemma 6's zoom (the proofs page's grandparent example): the
# counterexample ∃hasChild.∃hasChild.Human ⊑ Grandparent first teaches
# ∃hasChild.Human ⊑ Parent, which H needs before O's second rule.  H still misses
# the counterexample afterwards, so with reuse the next round takes it again
# instead of asking an EQ.

_HUMAN = ELConcept(frozenset({"Human"}))
_PARENT = ELConcept(frozenset({"Parent"}))
_GRANDPARENT = ELConcept(frozenset({"Grandparent"}))


def _some(role: str, filler: ELConcept) -> ELConcept:
    return ELConcept(existentials=frozenset({(role, filler)}))


_PARENT_RULE = GCI(_some("hasChild", _HUMAN), _PARENT)              # ∃hasChild.Human ⊑ Parent
_GRANDPARENT_RULE = GCI(_some("hasChild", _PARENT), _GRANDPARENT)   # ∃hasChild.Parent ⊑ Grandparent
_FAMILY_O = {_PARENT_RULE, _GRANDPARENT_RULE}
_FAMILY_CE = GCI(_some("hasChild", _some("hasChild", _HUMAN)), _GRANDPARENT)


def _entails(tbox, gci: GCI) -> bool:
    """tbox ⊨ gci for a small acyclic EL TBox: grow the left side's tree with every
    right side whose left side it matches (structurally), children first, until
    nothing changes; then check the right side structurally."""
    from learner.el_algorithm import subsumed_without_axioms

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


class _FamilyOracle:
    """Teacher for O (default _FAMILY_O).  EQ: the counterexample (default _FAMILY_CE)
    while H misses it, then whichever axiom of O H still misses, then None."""

    def __init__(self, O=None, ce=None, signature=None):
        self.O = _FAMILY_O if O is None else O
        self.ce = _FAMILY_CE if ce is None else ce
        self.signature = signature or {"Grandparent", "Human", "Parent"}
        self.mq_count = 0
        self.eq_count = 0

    def MQ(self, gci: GCI) -> bool:
        self.mq_count += 1
        return _entails(self.O, gci)

    def EQ(self, H):
        self.eq_count += 1
        for gci in (self.ce, *sorted(self.O, key=str)):
            if not _entails(H, gci):
                return gci
        return None

    def make_H_MQ(self, H):
        return lambda gci: _entails(H, gci)

    def on_H_add(self, gci):
        pass


@pytest.mark.parametrize("reuse, expected_eqs", [(False, 3), (True, 2)])
def test_50_reuse_counterexample_saves_an_eq(reuse, expected_eqs):
    # Without reuse: EQ 1 sends the counterexample (zoom: the Parent rule), EQ 2
    # sends it again (cut: the Grandparent rule), EQ 3 says H ≡ O.  With reuse the
    # second round needs no EQ.  Both learn O.
    oracle = _FamilyOracle()
    H = learn_el_terminology(oracle, max_iterations=10, precomputation=False,
                             reuse_counterexamples=reuse)
    assert H == _FAMILY_O
    assert oracle.eq_count == expected_eqs


def test_51_reused_rounds_do_not_count_as_eqs():
    # max_iterations counts EQs: one EQ is enough to learn both rules from the
    # counterexample when it is reused.
    oracle = _FamilyOracle()
    H = learn_el_terminology(oracle, max_iterations=1, precomputation=False,
                             reuse_counterexamples=True)
    assert H == _FAMILY_O
    assert oracle.eq_count == 1


def test_52_unproductive_reuse_falls_back_to_eq(monkeypatch, caplog):
    # An inconsistent oracle (as an LLM can be): every round on the counterexample
    # yields the Parent rule.  The reused round adds nothing, so the reuse ends and
    # the next round asks an EQ, which returns the same counterexample; that second
    # unproductive round with H unchanged stops learning, as without reuse.
    import learner.el_algorithm as el
    monkeypatch.setattr(el, "compute_left_essential", lambda **kw: _PARENT_RULE)
    oracle = _FamilyOracle()
    with caplog.at_level("WARNING", logger="learner.el_algorithm"):
        H = el.learn_el_terminology(oracle, max_iterations=10, precomputation=False,
                                    reuse_counterexamples=True)
    assert H == {_PARENT_RULE}
    assert oracle.eq_count == 2
    assert "no progress is possible" in caplog.text


# ===========================================================================
# 53–54  decomposition links (with reuse_counterexamples; not in the paper)
# ===========================================================================
# Added 2026-11-16, from cex32 animals seed 2: Cat ⊑ Animal ⊓ ∃eats.Meat taught
# a rule about Carnivore, but H (no Phase 1) never learned Cat ⊑ Carnivore, so
# it could not give the counterexample back.

_CAT, _CARNIVORE, _MEAT = (ELConcept(frozenset({n})) for n in ("Cat", "Carnivore", "Meat"))
_CAT_LINK = GCI(_CAT, _CARNIVORE)                                   # Cat ⊑ Carnivore
_CARNIVORE_RULE = GCI(_CARNIVORE, _some("eats", _MEAT))             # Carnivore ⊑ ∃eats.Meat
_CAT_O = {_CAT_LINK, _CARNIVORE_RULE}
_CAT_CE = GCI(_CAT, _some("eats", _MEAT))                           # Cat ⊑ ∃eats.Meat
_CAT_SIG = {"Carnivore", "Cat", "Meat"}


def test_53_right_essential_reports_root_link():
    # Saturation writes Carnivore into the root (MQ Cat ⊑ Carnivore ⊓ ∃eats.Meat);
    # decomposition then moves to Carnivore ⊑ ∃eats.Meat, new to H.  The move from
    # Cat to Carnivore is reported as the link Cat ⊑ Carnivore.
    mq = lambda gci: _entails(_CAT_O, gci)
    links: list[GCI] = []
    alpha = compute_right_essential(lhs=_CAT, rhs=_CAT_CE.rhs, hypothesis=set(), MQ=mq,
                                    signature=_CAT_SIG, H_MQ=lambda gci: False, links=links)
    assert alpha == _CARNIVORE_RULE
    assert links == [_CAT_LINK]
    # Without the list (the default), nothing is reported and α is the same.
    assert compute_right_essential(lhs=_CAT, rhs=_CAT_CE.rhs, hypothesis=set(), MQ=mq,
                                   signature=_CAT_SIG, H_MQ=lambda gci: False) == alpha


@pytest.mark.parametrize("reuse, expected_eqs", [
    # Without: H = {Carnivore rule} misses Cat ⊑ ∃eats.Meat, so the teacher sends it
    # again and a second round cuts it down to Cat ⊑ Carnivore.
    (False, 3),
    # With: the link comes with α, so H covers the counterexample at once; no
    # reused round is needed.
    (True, 2),
])
def test_54_link_added_with_alpha(caplog, reuse, expected_eqs):
    oracle = _FamilyOracle(O=_CAT_O, ce=_CAT_CE, signature=_CAT_SIG)
    with caplog.at_level("INFO", logger="learner.el_algorithm"):
        H = learn_el_terminology(oracle, max_iterations=10, precomputation=False,
                                 reuse_counterexamples=reuse)
    assert all(_entails(H, ax) for ax in _CAT_O)
    assert oracle.eq_count == expected_eqs
    assert ("link from decomposition" in caplog.text) is reuse
    assert "reused" not in caplog.text


def test_55_saturation_hierarchy_skips_names_below_a_rejected_one():
    # O says only X ⊑ C; H knows B ⊑ A.  Saturating X ⊑ C tries every name.  With H's
    # hierarchy, A (nothing above it) is tried before B; once X ⊑ C ⊓ A is rejected,
    # X ⊑ C ⊓ B is answered no without an MQ (H ⊨ C ⊓ B ⊑ C ⊓ A).  Same result.
    from learner.el_algorithm import saturate_concept_rhs
    X, C = ELConcept(frozenset({"X"})), ELConcept(frozenset({"C"}))
    O = {GCI(X, C)}
    H = {GCI(ELConcept(frozenset({"B"})), ELConcept(frozenset({"A"})))}
    sig = {"A", "B", "C", "X"}
    asked = {"paper": [], "hierarchy": []}

    def mq(mode):
        return lambda gci: asked[mode].append(gci) or _entails(O, gci)

    paper = saturate_concept_rhs(C, sig, mq("paper"), lhs=X)
    hier = saturate_concept_rhs(C, sig, mq("hierarchy"), lhs=X, H_MQ=lambda gci: _entails(H, gci))
    assert paper == hier == ELConcept(frozenset({"C", "X"}))
    with_B = GCI(X, ELConcept(frozenset({"B", "C"})))
    assert with_B in asked["paper"] and with_B not in asked["hierarchy"]
    assert len(asked["hierarchy"]) == len(asked["paper"]) - 1


class _BeliefOracle(Oracle):
    """A teacher with one wrong belief: its MQs answer as O ∪ {the wrong belief}; asked
    on its own (direct_MQ) it answers from O; at an EQ it first proposes the correct core of a wrong H axiom (which follows
    from H, as Qwen3-14B did), else the first axiom of O that H misses."""

    def __init__(self, O, wrong, signature):
        super().__init__()
        self.O, self.wrong, self._signature = set(O), set(wrong), set(signature)
        self.proposed = set()

    @property
    def signature(self):
        return self._signature

    def _MQ(self, gci):
        return _entails(self.O | self.wrong, gci)          # it believes O ∪ {the wrong belief}

    def direct_MQ(self, gci):
        self.count_mq()
        return _entails(self.O, gci)

    def _EQ(self, H):
        from learner.el_algorithm import _conj, _conjuncts
        for h in sorted(H, key=str):
            if _entails(self.O, h):
                continue
            core = [c for c in _conjuncts(h.rhs) if _entails(self.O, GCI(h.lhs, c))]
            alpha = GCI(h.lhs, _conj(core)) if core else None
            if alpha is not None and (h, alpha) not in self.proposed:
                self.proposed.add((h, alpha))
                self.__dict__.setdefault("followed_from_H", []).append(alpha)
        for gci in sorted(self.O, key=str):
            if not _entails(H, gci):
                return gci
        return None

    def make_H_MQ(self, H):
        return lambda gci: _entails(H, gci)

    def on_H_add(self, gci):
        pass

    def on_H_replace(self, H):
        pass


_BIRD, _ANIMAL, _BACKBONE, _EGG = (ELConcept(frozenset({n})) for n in ("Bird", "Animal", "Backbone", "Egg"))


def test_56_repair_refutes_the_denied_part_and_weakens_H():
    from learner.el_algorithm import _repair_followed
    O = {GCI(_BIRD, _ANIMAL)}
    oracle = _BeliefOracle(O, {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird"})
    H = {GCI(_BIRD, ELConcept(frozenset({"Animal", "Backbone"})))}
    oracle.followed_from_H = [GCI(_BIRD, _ANIMAL)]
    queue = []
    assert _repair_followed(oracle, H, lambda g: _entails(H, g), 1, queue)
    assert oracle.refuted == [GCI(_BIRD, _BACKBONE)]
    assert H == {GCI(_BIRD, _ANIMAL)}
    # The wrong belief still holds for the teacher's MQs, but the refutation comes first.
    assert oracle.MQ(GCI(_BIRD, ELConcept(frozenset({"Animal", "Backbone"})))) is False
    assert oracle.repair_log[0]["outcome"] == "repaired"


def test_57_repair_refutes_a_filler_part_by_part():
    from learner.el_algorithm import _repair_followed
    lays = lambda f: ELConcept(existentials=frozenset({("lays", f)}))
    O = {GCI(_BIRD, lays(_EGG))}
    oracle = _BeliefOracle(O, {GCI(_BIRD, lays(ELConcept(frozenset({"Animal", "Egg"}))))},
                           {"Animal", "Bird", "Egg"})
    H = {GCI(_BIRD, lays(ELConcept(frozenset({"Animal", "Egg"}))))}
    oracle.followed_from_H = [GCI(_BIRD, lays(_EGG))]
    queue = []
    _repair_followed(oracle, H, lambda g: _entails(H, g), 1, queue)
    # Only the part denied on its own is refuted: it blocks every filler holding Animal.
    assert oracle.refuted == [GCI(_BIRD, lays(_ANIMAL))]
    assert H == set()
    assert queue == [GCI(_BIRD, lays(_EGG))]          # the proposal, confirmed, comes next
    assert oracle.MQ(GCI(_BIRD, lays(ELConcept(frozenset({"Animal", "Bird", "Egg"}))))) is False


@pytest.mark.parametrize("repair", [False, True])
def test_58_learning_with_repair_removes_the_wrong_belief(repair):
    lays = lambda f: ELConcept(existentials=frozenset({("lays", f)}))
    O = {GCI(_BIRD, _ANIMAL), GCI(_BIRD, lays(_EGG))}
    oracle = _BeliefOracle(O, {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird", "Egg"})
    H = learn_el_terminology(oracle, max_iterations=10, precomputation=False, repair=repair)
    assert all(_entails(H, ax) for ax in O)
    wrong_kept = _entails(H, GCI(_BIRD, _BACKBONE))
    assert wrong_kept is (not repair)
    if repair:
        assert GCI(_BIRD, _BACKBONE) in oracle.refuted


def test_59_repair_skips_a_proposal_true_of_anything():
    from learner.el_algorithm import _repair_followed
    O = {GCI(_BIRD, _ANIMAL)}
    oracle = _BeliefOracle(O, set(), {"Animal", "Bird"})
    H = {GCI(_BIRD, _ANIMAL)}
    oracle.followed_from_H = [GCI(_BIRD, ELConcept())]   # Bird ⊑ ⊤
    asked = oracle.mq_count
    assert not _repair_followed(oracle, H, lambda g: _entails(H, g), 1, [])
    assert oracle.mq_count == asked and H == {GCI(_BIRD, _ANIMAL)}
    assert oracle.repair_log[0]["outcome"] == "follows from the empty H, skipped"


def test_60_failed_eq_repaired_is_no_failed_eq():
    # EQ 1 teaches Bird ⊑ Animal, saturated with the wrong belief to Bird ⊑ Animal ⊓ Backbone.
    # EQ 2 gives no usable counterexample, only a proposal that follows from H; the repair
    # refutes the wrong part.  With max_failed_eqs 0 the run goes on, and the oracle is told.
    from learner.el_algorithm import OracleError

    class FailsOnce(_BeliefOracle):
        rescued = 0

        def _EQ(self, H):
            if self.eq_count == 2:
                self.__dict__.setdefault("followed_from_H", []).append(GCI(_BIRD, _ANIMAL))
                raise OracleError("no usable counterexample in 10 attempts")
            return super()._EQ(H)

        def failed_eq_repaired(self):
            self.rescued += 1

    O = {GCI(_BIRD, _ANIMAL), GCI(_BIRD, _EGG)}
    oracle = FailsOnce(O, {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird", "Egg"})
    H = learn_el_terminology(oracle, max_iterations=10, precomputation=False, repair=True)
    assert oracle.rescued == 1
    assert GCI(_BIRD, _BACKBONE) in oracle.refuted
    assert all(_entails(H, ax) for ax in O) and not _entails(H, GCI(_BIRD, _BACKBONE))


def test_61_round_cap_reported(monkeypatch):
    # H entails the refuted A ⊑ C through A ⊑ B and B ⊑ C, which _weaken alone cannot see.
    # With no rounds left, the outcome must not read "repaired".
    from learner import el_algorithm
    A, B_, C_ = (ELConcept(frozenset({n})) for n in "ABC")
    oracle = _BeliefOracle({GCI(A, B_)}, set(), {"A", "B", "C"})
    oracle.refuted = [GCI(A, C_)]
    H = {GCI(A, B_), GCI(B_, C_)}
    monkeypatch.setattr(el_algorithm, "ENFORCE_ROUNDS", 0)
    el_algorithm._check_refuted(oracle, H, lambda g: _entails(H, g), 1)
    event = oracle.repair_log[-1]
    assert event["outcome"] == "H still entails a refuted statement"
    assert event["still_entailed"] == [str(GCI(A, C_))]
    monkeypatch.setattr(el_algorithm, "ENFORCE_ROUNDS", 20)    # with rounds: B ⊑ C is denied and dropped
    el_algorithm._check_refuted(oracle, H, lambda g: _entails(H, g), 2)
    assert oracle.repair_log[-1]["outcome"] == "repaired" and not _entails(H, GCI(A, C_))


def _lays(*names):
    return ELConcept(existentials=frozenset({("lays", ELConcept(frozenset(names)))}))


class _ProposesOnce(_BeliefOracle):
    """EQ 1 proposes Bird ⊑ ∃lays.Egg (it follows from H's wrong filler) and returns
    *first*; later EQs return the first axiom of O that H misses."""

    def __init__(self, first, *args):
        super().__init__(*args)
        self.first = first

    def _EQ(self, H):
        if self.eq_count == 1:
            self.__dict__.setdefault("followed_from_H", []).append(GCI(_BIRD, _lays("Egg")))
            return self.first
        for gci in sorted(self.O, key=str):
            if not _entails(H, gci):
                return gci
        return None


def test_62_queued_proposal_already_entailed_is_skipped():
    # The repair queues Bird ⊑ ∃lays.Egg; EQ 1's counterexample then covers it, so it
    # follows from H when its turn comes.  It used to stop learning before Fish ⊑ Swims.
    flies_egg = ELConcept(frozenset({"Flies"}), frozenset({("lays", _EGG)}))
    O = {GCI(_BIRD, flies_egg), GCI(ELConcept(frozenset({"Fish"})), ELConcept(frozenset({"Swims"})))}
    oracle = _ProposesOnce(GCI(_BIRD, flies_egg), O, {GCI(_BIRD, _lays("Animal", "Egg"))},
                           {"Animal", "Bird", "Egg", "Fish", "Flies", "Swims"})
    H = {GCI(_BIRD, _lays("Animal", "Egg"))}
    from learner.el_algorithm import _learn
    _learn(oracle, H, 20, precomputation=False, repair=True)
    assert all(_entails(H, ax) for ax in O)


def test_63_progress_guard_forgets_after_a_repair(monkeypatch):
    # A ⊑ B comes back at EQs 3 and 4 (an inconsistent oracle); between them the repair
    # removes the wrong A ⊑ D.  The guard used to stop at EQ 4 as if H were unchanged.
    from learner import el_algorithm
    A, B_, C_, D_, E_ = (ELConcept(frozenset({n})) for n in "ABCDE")

    class Fake(_BeliefOracle):
        def _EQ(self, H):
            n = self.eq_count
            if n == 1:
                return GCI(A, D_)
            if n == 2:
                return GCI(A, C_)
            if n == 4:
                self.__dict__.setdefault("followed_from_H", []).append(GCI(A, D_))
            if n in (3, 4):
                return GCI(A, B_)
            return GCI(A, E_) if not _entails(H, GCI(A, E_)) else None

    # An unproductive round for A ⊑ B: its essential is A ⊑ C, which H already has.
    monkeypatch.setattr(el_algorithm, "compute_right_essential",
                        lambda **kw: GCI(A, kw["rhs"]) if kw["rhs"] != B_ else GCI(A, C_))
    oracle = Fake({GCI(A, B_), GCI(A, C_), GCI(A, E_)}, {GCI(A, D_)}, {"A", "B", "C", "D", "E"})
    H = learn_el_terminology(oracle, max_iterations=10, precomputation=False, repair=True)
    assert oracle.eq_count >= 5 and _entails(H, GCI(A, E_))
    assert GCI(A, D_) in oracle.refuted


def test_64_refuted_part_of_counterexample_never_enters_h():
    # EQ 1: the proposal Bird ⊑ ∃lays.Egg makes the repair refute Bird ⊑ ∃lays.Animal; the
    # same EQ's counterexample, checked before that, holds ∃lays.(Animal ⊓ Egg).
    added = []

    class Watched(_ProposesOnce):
        def on_H_add(self, gci):
            added.append(gci)

    flies_bad = ELConcept(frozenset({"Flies"}), frozenset({("lays", ELConcept(frozenset({"Animal", "Egg"})))}))
    O = {GCI(_BIRD, ELConcept(frozenset({"Flies"}), frozenset({("lays", _EGG)})))}
    oracle = Watched(GCI(_BIRD, flies_bad), O, {GCI(_BIRD, _lays("Animal", "Egg"))},
                     {"Animal", "Bird", "Egg", "Flies"})
    H = {GCI(_BIRD, _lays("Animal", "Egg"))}
    from learner.el_algorithm import _learn
    _learn(oracle, H, 20, precomputation=False, repair=True)
    from learner.el_algorithm import gci_implies
    refuted = GCI(_BIRD, _lays("Animal"))
    assert refuted in oracle.refuted
    assert not any(gci_implies(g, refuted) for g in added)          # never added, not even for a round
    assert any(ev["outcome"] == "counterexample weakened" for ev in oracle.repair_log)
    assert all(_entails(H, ax) for ax in O)


class _Scripted:
    """The repair questions' answers, in order (direct_MQ), for _dispute alone."""

    def __init__(self, answers):
        self.answers, self.calls = list(answers), 0

    def direct_MQ(self, gci):
        self.calls += 1
        return self.answers.pop(0)


@pytest.mark.parametrize("majority, answers, refuted, calls, note", [
    (False, [False], True, 1, None),                        # today: one "no" refutes
    (True, [True], False, 1, None),                         # a first "yes": nothing more asked
    (True, [False, False], True, 2, "no, no"),              # two "no": settled, no third question
    (True, [False, True, True], False, 3, "no, yes, yes"),
    (True, [False, True, False], True, 3, "no, yes, no"),
])
def test_65_repair_majority(majority, answers, refuted, calls, note):
    from learner.el_algorithm import _dispute
    oracle = _Scripted(answers)
    event = {"refuted": []}
    assert _dispute(oracle, [GCI(_BIRD, _BACKBONE)], event, majority) is refuted
    assert (GCI(_BIRD, _BACKBONE) in oracle.refuted) is refuted and oracle.calls == calls
    assert event.get("second_opinion", [None])[-1] in (None, f"{GCI(_BIRD, _BACKBONE)}: {note}")
    assert oracle.answers == []


def test_65_repair_majority_filler_part_by_part():
    # Bird ⊑ ∃lays.(Animal ⊓ Egg) denied (no, no); then each filler part: Animal denied
    # (no, no), Egg confirmed after all (no, yes, yes): only Bird ⊑ ∃lays.Animal is refuted.
    from learner.el_algorithm import _dispute
    oracle = _Scripted([False, False, False, False, False, True, True])
    event = {"refuted": []}
    assert _dispute(oracle, [GCI(_BIRD, _lays("Animal", "Egg"))], event, majority=True)
    assert oracle.refuted == [GCI(_BIRD, _lays("Animal"))] and oracle.calls == 7
    assert len(event["second_opinion"]) == 3


@pytest.mark.parametrize("at_once", [False, True])
def test_66_repair_at_once(at_once):
    # EQ 1 teaches Bird ⊑ Animal, saturated with the wrong belief to Bird ⊑ Animal ⊓ Backbone.
    # EQ 2's first proposal, Bird ⊑ Animal, follows from H.  At once: the repair runs during
    # the EQ, changes H, and the EQ ends before its counterexample; after: the EQ goes on,
    # returns Bird ⊑ Egg, and the repair runs afterwards.  Both end with H right.
    from learner.el_algorithm import HRepaired

    class Proposes(_BeliefOracle):
        ended_early = 0
        hook_seen = []

        def _EQ(self, H):
            self.hook_seen.append(self.repair_now is not None)
            if self.eq_count == 2:
                self.__dict__.setdefault("followed_from_H", []).append(GCI(_BIRD, _ANIMAL))
                if self.repair_now is not None and self.repair_now():
                    self.ended_early += 1
                    raise HRepaired()
            for gci in sorted(self.O, key=str):
                if not _entails(H, gci):
                    return gci
            return None

    O = {GCI(_BIRD, _ANIMAL), GCI(_BIRD, _EGG)}
    oracle = Proposes(O, {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird", "Egg"})
    H = learn_el_terminology(oracle, max_iterations=10, precomputation=False, repair=True,
                             repair_at_once=at_once)
    assert all(_entails(H, ax) for ax in O) and not _entails(H, GCI(_BIRD, _BACKBONE))
    assert GCI(_BIRD, _BACKBONE) in oracle.refuted
    assert oracle.ended_early == (1 if at_once else 0)
    assert set(oracle.hook_seen) == {at_once}
    from learner.el_algorithm import EXIT_STILL_IMPLIED
    assert [ev["exit"] for ev in oracle.repair_log] == [EXIT_STILL_IMPLIED]
    assert oracle.repair_now is None                    # the hook is gone after learning


@pytest.mark.parametrize("per_repair", [False, True])
def test_67_refuted_per_repair(per_repair):
    # EQ 1 teaches Bird ⊑ Animal, saturated with the wrong belief to Bird ⊑ Animal ⊓ Backbone;
    # EQ 2's proposal Bird ⊑ Animal makes the repair refute Bird ⊑ Backbone.  EQ 2's
    # counterexample Bird ⊑ ∃lays.Egg is then saturated: kept for the run, the refuted
    # Backbone is answered no; per repair the model is asked, believes it, and EQ 3 repairs
    # it again.  Both end with H right.
    O = {GCI(_BIRD, _ANIMAL), GCI(_BIRD, _lays("Egg"))}
    oracle = _BeliefOracle(O, {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird", "Egg"})
    H = learn_el_terminology(oracle, max_iterations=10, precomputation=False, repair=True,
                             refuted_per_repair=per_repair)
    assert all(_entails(H, ax) for ax in O) and not _entails(H, GCI(_BIRD, _BACKBONE))
    assert oracle.refuted == ([] if per_repair else [GCI(_BIRD, _BACKBONE)])
    refutations = [ev for ev in oracle.repair_log if str(GCI(_BIRD, _BACKBONE)) in ev["refuted"]]
    assert len(refutations) == (2 if per_repair else 1)
    assert oracle.eq_count == (4 if per_repair else 3)


def test_68_repair_at_once_learns_the_confirmed_proposal_at_once(caplog):
    # H holds the wrong Bird ⊑ ∃lays.(Animal ⊓ Egg).  EQ 1 proposes its correct core,
    # Bird ⊑ ∃lays.Egg; the repair refutes Bird ⊑ ∃lays.Animal, which drops the whole
    # filler, and confirms the proposal.  It is EQ 1's counterexample: learned in the same
    # round, not queued for a round of its own.  EQ 2 then finds H complete.
    import logging
    from learner.el_algorithm import HRepaired, _learn
    alpha = GCI(_BIRD, _lays("Egg"))

    class AtOnce(_BeliefOracle):
        def _EQ(self, H):
            if _entails(H, alpha) and not _entails(self.O, next(iter(H))):
                self.__dict__.setdefault("followed_from_H", []).append(alpha)
                if self.repair_now is not None and self.repair_now():
                    raise HRepaired()
            for gci in sorted(self.O, key=str):
                if not _entails(H, gci):
                    return gci
            return None

    oracle = AtOnce({alpha}, set(), {"Animal", "Bird", "Egg"})
    H = {GCI(_BIRD, _lays("Animal", "Egg"))}
    with caplog.at_level(logging.INFO, logger="learner.el_algorithm"):
        _learn(oracle, H, 10, precomputation=False, repair=True, repair_at_once=True)
    assert _entails(H, alpha) and not _entails(H, GCI(_BIRD, _lays("Animal")))
    assert oracle.eq_count == 2
    assert "(the proposal the repair confirmed)" in caplog.text
    assert "reused" not in caplog.text                                  # never through the queue
    assert [ev.get("queued") for ev in oracle.repair_log] == [True]
    from learner.el_algorithm import EXIT_CONFIRMED
    assert [ev["exit"] for ev in oracle.repair_log] == [EXIT_CONFIRMED]


def test_69_repair_exits():
    # The proposal Bird ⊑ ∃lays.Egg follows from the wrong Bird ⊑ ∃lays.(Animal ⊓ Egg).  The repair
    # refutes Bird ⊑ ∃lays.Animal and drops the filler, so H misses the proposal; asked once more,
    # the model denies it: "H changed", not learned.  A proposal whose parts the model all confirms
    # leaves H unchanged.
    from learner.el_algorithm import EXIT_DENIED, EXIT_UNCHANGED, _repair_followed
    alpha = GCI(_BIRD, _lays("Egg"))

    class Denies(_BeliefOracle):
        def direct_MQ(self, gci):
            return False if gci == alpha else super().direct_MQ(gci)

    oracle = Denies({alpha}, set(), {"Animal", "Bird", "Egg"})
    H = {GCI(_BIRD, _lays("Animal", "Egg"))}
    oracle.followed_from_H = [alpha]
    queue = []
    assert _repair_followed(oracle, H, lambda g: _entails(H, g), 1, queue)
    assert queue == [] and oracle.repair_log[-1]["exit"] == EXIT_DENIED == oracle.repair_exit
    # Every part confirmed: nothing refuted, H unchanged.
    oracle = _BeliefOracle({alpha}, set(), {"Animal", "Bird", "Egg"})
    H = {alpha}
    oracle.followed_from_H = [alpha]
    assert not _repair_followed(oracle, H, lambda g: _entails(H, g), 1, [])
    assert oracle.repair_log[-1]["exit"] == EXIT_UNCHANGED == oracle.repair_exit


@pytest.mark.parametrize("until_confirmed", [False, True])
def test_70_repair_until_confirmed(until_confirmed):
    # α = Bird ⊑ ∃lays.Egg follows from Bird ⊑ ∃lays.(Animal ⊓ Egg) (the H′ found first) and from
    # {Bird ⊑ Oviparous ⊓ Backbone, Oviparous ⊑ ∃lays.Egg}.  The repair denies ∃lays.Animal and drops
    # the first axiom; α still follows from the second H′, whose parts nobody asked about.  Only with
    # the option is that H′ disputed too, and the wrong Bird ⊑ Backbone found.
    from learner.el_algorithm import EXIT_STILL_IMPLIED, _repair_followed
    ovi = ELConcept(frozenset({"Oviparous"}))
    alpha = GCI(_BIRD, _lays("Egg"))
    O = {alpha, GCI(_BIRD, ovi), GCI(ovi, _lays("Egg"))}
    oracle = _BeliefOracle(O, set(), {"Animal", "Backbone", "Bird", "Egg", "Oviparous"})
    H = {GCI(_BIRD, _lays("Animal", "Egg")),
         GCI(_BIRD, ELConcept(frozenset({"Oviparous", "Backbone"}))),
         GCI(ovi, _lays("Egg"))}
    oracle.followed_from_H = [alpha]
    assert _repair_followed(oracle, H, lambda g: _entails(H, g), 1, [], until_confirmed=until_confirmed)
    ev = oracle.repair_log[-1]
    assert _entails(H, alpha) and ev["exit"] == EXIT_STILL_IMPLIED
    assert ("Bird ⊑ Backbone" in ev["refuted"]) is until_confirmed
    assert _entails(H, GCI(_BIRD, _BACKBONE)) is not until_confirmed
    assert ev.get("alpha_rounds", 0) == (1 if until_confirmed else 0)


def test_71_hierarchy_saturation_matches_paper_in_fillers():
    # Code review #4 (Option B): inside ∃r fillers, hierarchy saturation keeps
    # alphabetical order so it learns the exact same GCI as "paper" when H is sound.
    from learner.el_algorithm import saturate_concept_rhs, subsumed_without_axioms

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


def test_72_repair_keeps_later_proposals_after_h_weakened():
    # Code review #13: when several proposals follow from H in one _repair_followed call
    # and the first repair weakens H so it no longer entails the second, the second is
    # still checked with direct_MQ, queued if confirmed, and logged in repair_log.
    from learner.el_algorithm import EXIT_CONFIRMED, _repair_followed

    O = {GCI(_BIRD, _lays("Egg", "Shell"))}
    H = {GCI(_BIRD, _lays("Animal", "Egg", "Shell"))}
    o = _BeliefOracle(O, set(H), {"Animal", "Bird", "Egg", "Shell"})
    a1, a2 = GCI(_BIRD, _lays("Egg")), GCI(_BIRD, _lays("Shell"))
    o.followed_from_H = [a1, a2]
    queue = []
    assert _repair_followed(o, H, lambda g: _entails(H, g), 1, queue)
    assert queue == [a1, a2]
    assert [e["proposal"] for e in o.repair_log] == [str(a1), str(a2)]
    assert o.repair_log[1]["queued"] is True and o.repair_log[1]["exit"] == EXIT_CONFIRMED


def test_73_second_run_on_the_same_oracle_starts_from_scratch():
    # Run 1 with repair refutes the wrong belief Bird ⊑ Backbone.  Run 2 on the same
    # oracle, without repair, must go as on a fresh oracle: the teacher is asked again
    # (and, believing it, says yes), with no repair log or counts carried over.
    O = {GCI(_BIRD, _ANIMAL)}
    wrong = {GCI(_BIRD, _BACKBONE)}
    sig = {"Animal", "Backbone", "Bird"}
    oracle = _BeliefOracle(O, wrong, sig)
    learn_el_terminology(oracle, max_iterations=10, precomputation=False, repair=True)
    assert GCI(_BIRD, _BACKBONE) in oracle.refuted and oracle.repair_log

    H2 = learn_el_terminology(oracle, max_iterations=10, precomputation=False)
    fresh = _BeliefOracle(O, wrong, sig)
    H_fresh = learn_el_terminology(fresh, max_iterations=10, precomputation=False)
    assert H2 == H_fresh and _entails(H2, GCI(_BIRD, _BACKBONE))
    assert (oracle.mq_count, oracle.eq_count) == (fresh.mq_count, fresh.eq_count)
    assert "refuted" not in oracle.__dict__ and "repair_log" not in oracle.__dict__


def test_74_learned_event_reports_only_what_was_added(monkeypatch):
    # An inconsistent oracle's round: α (Cat ⊑ Cat here) already follows from H, but
    # decomposition found the new link Cat ⊑ Carnivore.  Only the link enters H, so the
    # "learned" row must say added: None and list the link (code review 2026-12-01, 28).
    import learner.el_algorithm as el
    real = el.compute_right_essential
    calls = []

    def first_round_only_link(**kw):
        calls.append(1)
        if len(calls) == 1:
            kw["links"].append(_CAT_LINK)
            return GCI(_CAT, _CAT)
        return real(**kw)

    monkeypatch.setattr(el, "compute_right_essential", first_round_only_link)
    rows = []
    oracle = _FamilyOracle(O=_CAT_O, ce=_CAT_CE, signature=_CAT_SIG)
    H = el.learn_el_terminology(oracle, max_iterations=10, precomputation=False,
                                reuse_counterexamples=True, on_round=rows.append)
    assert all(_entails(H, ax) for ax in _CAT_O)
    first = next(r for r in rows if r["event"] == "learned")
    assert first["added"] is None and first["links"] == [str(_CAT_LINK)]
    later = [r for r in rows if r["event"] == "learned"][1:]
    assert later and all(r["added"] is not None and r["links"] == [] for r in later)


@pytest.mark.parametrize("repair", [False, True])
def test_75_collect_followed_from_H_only_with_repair(repair):
    O = {GCI(_BIRD, _ANIMAL)}
    oracle = _BeliefOracle(O, {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird"})
    seen = []
    real_eq = oracle._EQ
    oracle._EQ = lambda H: seen.append(oracle.collect_followed_from_H) or real_eq(H)
    learn_el_terminology(oracle, max_iterations=10, precomputation=False, repair=repair)
    assert seen and set(seen) == {repair}
    oracle.start_run()                                   # the next run decides afresh
    assert oracle.collect_followed_from_H is False
