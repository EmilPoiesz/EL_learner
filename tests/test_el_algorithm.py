"""
test_el_algorithm.py
====================
Pytest test suite for the learning loop of Algorithm 1 (el_algorithm.py) and the
repair step (repair.py): Phase 1, the progress guards, counterexample reuse and
hypothesis repair, mostly with hand-coded oracles.  The steps that turn a
counterexample into an O-essential are tested in test_essentials.py; the test
numbers run across both files.

Run with:
    pytest                          # ELK reasoner, compact output
    pytest -v                       # verbose output

Tests 35–37 require a live reasoner and are skipped automatically when the
chosen reasoner cannot start.  All others always run.

Test catalogue
--------------
35  learn_el_terminology    — completeness: every GCI in O is entailed by H
36  learn_el_terminology    — soundness: every GCI in H is entailed by O
37  learn_el_terminology    — equivalence: EQ returns None after learning
38  learn_el_terminology    — Phase 1 calls on_H_add for each atomic subsumption
39  learn_el_terminology    — progress guard: stops on a counterexample H already entails
40  learn_el_terminology    — progress guard: skips an H-entailed essential; stops only on a repeat
42  learn_el_terminology    — a counterexample that cannot be normalised is skipped; stops only on a repeat
43  learn_el_terminology    — an OracleError (EQ or MQ) stops learning and returns the H learned so far
46  learn_el_terminology    — precomputation=False skips Phase 1: no MQ before the first EQ, H starts empty
47  learn_el_terminology    — max_failed_eqs: an EQ's OracleError is tolerated that many times in a row
50  learn_el_terminology    — reuse: a counterexample H still misses is processed again without an EQ
51  learn_el_terminology    — reuse: reused rounds don't count towards max_iterations (EQs)
52  learn_el_terminology    — reuse: a reused round that adds nothing ends the reuse; the next round asks an EQ
54  learn_el_terminology    — reuse: the link is added with α, so H covers the counterexample after one round
56  repair                  — a proposal that follows from H: the denied part is refuted, H weakened, later MQs say no
57  repair                  — a wrong filler is refuted part by part; the proposal is queued as a counterexample
58  learn_el_terminology    — repair: one wrong belief, learning with repair ends with H ≡ O, without it does not
59  repair                  — a proposal true of anything (⊤ on the right) is skipped: no axiom is disputed
60  learn_el_terminology    — repair: a failed EQ whose proposals repair H is no failed EQ, for the oracle too
61  repair                  — when the round cap is reached with a refuted statement still entailed, the log says so
62  learn_el_terminology    — repair: a queued proposal H already entails is skipped, learning goes on
63  learn_el_terminology    — repair: the no-progress guard forgets a counterexample once the repair changed H
64  learn_el_terminology    — repair: a counterexample's part refuted in the same EQ never enters H
66  learn_el_terminology    — repair: an EQ whose proposal repaired H ends immediately; learning goes on, H right
68  learn_el_terminology    — repair: a proposal the repair confirms (H now misses it) is that EQ's counterexample, learned in the same round
69  repair                  — each repair's exit is recorded: α confirmed, H changed (H still implies α / the model denies α), H unchanged
72  repair                  — proposals after one that weakened H are still asked, queued and logged
73  learn_el_terminology    — a second run on the same oracle goes as on a fresh one: no refutations, repair log or counts carried over
74  learn_el_terminology    — events: a round that adds only a decomposition link reports the link, not α as added
75  learn_el_terminology    — the oracle records proposals that follow from H only in a run with repair
76  learn_el_terminology    — a custom HypothesisRepairer subclass plugs into learning and reporting without touching the loop
77  learn_el_terminology    — an H-entailed counterexample returned directly from EQ triggers repair when repair=True
"""

from __future__ import annotations

import pytest

from learner.el_algorithm import learn_el_terminology
from learner.el_types import (
    ELConcept,
    GCI,
    conjoin,
    gci_implies,
    rhs_conjuncts,
)
from learner.oracles.base import HRepaired, Oracle, OracleError
from learner import repair as repair_mod
from learner.repair import (
    EXIT_CONFIRMED,
    EXIT_DENIED,
    EXIT_STILL_IMPLIED,
    EXIT_UNCHANGED,
    check_refuted,
    repair_followed,
)

from el_helpers import (
    A,
    B,
    CAT,
    CAT_CE,
    CAT_LINK,
    CAT_O,
    CAT_SIG,
    INCONSISTENT_CE,
    R_C,
    TARGET_O,
    entails,
    some,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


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


@pytest.mark.parametrize("repeat, expected_eqs", [(True, 2), (False, 3)])
def test_42_unnormalisable_counterexample_skipped(caplog, repeat, expected_eqs):
    # The run must not crash: the counterexample is skipped with a warning that
    # names the inconsistent oracle; a repeat with H unchanged stops learning,
    # fresh counterexamples (PAC sampling) keep it going.
    other_ce = GCI(ELConcept(frozenset({"A", "C"})), R_C)

    class MockOracle:
        signature = {"A", "B", "C"}
        mq_count = 0
        eq_count = 0

        def MQ(self, gci):
            self.mq_count += 1
            return gci in (INCONSISTENT_CE, other_ce)

        def EQ(self, H):
            self.eq_count += 1
            if repeat:
                return INCONSISTENT_CE
            return [INCONSISTENT_CE, other_ce, None][self.eq_count - 1]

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


_PARENT_RULE = GCI(some("hasChild", _HUMAN), _PARENT)               # ∃hasChild.Human ⊑ Parent
_GRANDPARENT_RULE = GCI(some("hasChild", _PARENT), _GRANDPARENT)    # ∃hasChild.Parent ⊑ Grandparent
_FAMILY_O = {_PARENT_RULE, _GRANDPARENT_RULE}
_FAMILY_CE = GCI(some("hasChild", some("hasChild", _HUMAN)), _GRANDPARENT)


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
        return entails(self.O, gci)

    def EQ(self, H):
        self.eq_count += 1
        for gci in (self.ce, *sorted(self.O, key=str)):
            if not entails(H, gci):
                return gci
        return None

    def make_H_MQ(self, H):
        return lambda gci: entails(H, gci)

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
# 54  decomposition links (with reuse_counterexamples; not in the paper)
# ===========================================================================
# The Cat example (CAT_O, CAT_CE, …) is in el_helpers.py.


@pytest.mark.parametrize("reuse, expected_eqs", [
    # Without: H = {Carnivore rule} misses Cat ⊑ ∃eats.Meat, so the teacher sends it
    # again and a second round cuts it down to Cat ⊑ Carnivore.
    (False, 3),
    # With: the link comes with α, so H covers the counterexample at once; no
    # reused round is needed.
    (True, 2),
])
def test_54_link_added_with_alpha(caplog, reuse, expected_eqs):
    oracle = _FamilyOracle(O=CAT_O, ce=CAT_CE, signature=CAT_SIG)
    with caplog.at_level("INFO", logger="learner.el_algorithm"):
        H = learn_el_terminology(oracle, max_iterations=10, precomputation=False,
                                 reuse_counterexamples=reuse)
    assert all(entails(H, ax) for ax in CAT_O)
    assert oracle.eq_count == expected_eqs
    assert ("link from decomposition" in caplog.text) is reuse
    assert "reused" not in caplog.text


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
        return entails(self.O | self.wrong, gci)           # it believes O ∪ {the wrong belief}

    def direct_MQ(self, gci):
        self.count_mq()
        return entails(self.O, gci)

    def _EQ(self, H):
        for h in sorted(H, key=str):
            if entails(self.O, h):
                continue
            core = [c for c in rhs_conjuncts(h.rhs) if entails(self.O, GCI(h.lhs, c))]
            alpha = GCI(h.lhs, conjoin(core)) if core else None
            if alpha is not None and (h, alpha) not in self.proposed:
                self.proposed.add((h, alpha))
                self.__dict__.setdefault("followed_from_H", []).append(alpha)
        for gci in sorted(self.O, key=str):
            if not entails(H, gci):
                return gci
        return None

    def make_H_MQ(self, H):
        return lambda gci: entails(H, gci)

    def on_H_add(self, gci):
        pass

    def on_H_replace(self, H):
        pass


_BIRD, _ANIMAL, _BACKBONE, _EGG = (ELConcept(frozenset({n})) for n in ("Bird", "Animal", "Backbone", "Egg"))


def test_56_repair_refutes_the_denied_part_and_weakens_H():
    O = {GCI(_BIRD, _ANIMAL)}
    oracle = _BeliefOracle(O, {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird"})
    H = {GCI(_BIRD, ELConcept(frozenset({"Animal", "Backbone"})))}
    oracle.followed_from_H = [GCI(_BIRD, _ANIMAL)]
    queue = []
    assert repair_followed(oracle, H, lambda g: entails(H, g), 1, queue)
    assert oracle.refuted == [GCI(_BIRD, _BACKBONE)]
    assert H == {GCI(_BIRD, _ANIMAL)}
    # The wrong belief still holds for the teacher's MQs, but the refutation comes first.
    assert oracle.MQ(GCI(_BIRD, ELConcept(frozenset({"Animal", "Backbone"})))) is False
    assert oracle.repair_log[0]["outcome"] == "repaired"


def test_57_repair_refutes_a_filler_part_by_part():
    lays = lambda f: ELConcept(existentials=frozenset({("lays", f)}))
    O = {GCI(_BIRD, lays(_EGG))}
    oracle = _BeliefOracle(O, {GCI(_BIRD, lays(ELConcept(frozenset({"Animal", "Egg"}))))},
                           {"Animal", "Bird", "Egg"})
    H = {GCI(_BIRD, lays(ELConcept(frozenset({"Animal", "Egg"}))))}
    oracle.followed_from_H = [GCI(_BIRD, lays(_EGG))]
    queue = []
    repair_followed(oracle, H, lambda g: entails(H, g), 1, queue)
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
    assert all(entails(H, ax) for ax in O)
    wrong_kept = entails(H, GCI(_BIRD, _BACKBONE))
    assert wrong_kept is (not repair)
    if repair:
        assert GCI(_BIRD, _BACKBONE) in oracle.refuted


def test_59_repair_skips_a_proposal_true_of_anything():
    O = {GCI(_BIRD, _ANIMAL)}
    oracle = _BeliefOracle(O, set(), {"Animal", "Bird"})
    H = {GCI(_BIRD, _ANIMAL)}
    oracle.followed_from_H = [GCI(_BIRD, ELConcept())]   # Bird ⊑ ⊤
    asked = oracle.mq_count
    assert not repair_followed(oracle, H, lambda g: entails(H, g), 1, [])
    assert oracle.mq_count == asked and H == {GCI(_BIRD, _ANIMAL)}
    assert oracle.repair_log[0]["outcome"] == "follows from the empty H, skipped"


def test_60_failed_eq_repaired_is_no_failed_eq():
    # EQ 1 teaches Bird ⊑ Animal, saturated with the wrong belief to Bird ⊑ Animal ⊓ Backbone.
    # EQ 2 gives no usable counterexample, only a proposal that follows from H; the repair
    # refutes the wrong part.  With max_failed_eqs 0 the run goes on, and the oracle is told.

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
    assert all(entails(H, ax) for ax in O) and not entails(H, GCI(_BIRD, _BACKBONE))


def test_61_round_cap_reported(monkeypatch):
    # H entails the refuted A ⊑ C through A ⊑ B and B ⊑ C, which weaken alone cannot see.
    # With no rounds left, the outcome must not read "repaired".
    A, B_, C_ = (ELConcept(frozenset({n})) for n in "ABC")
    oracle = _BeliefOracle({GCI(A, B_)}, set(), {"A", "B", "C"})
    oracle.refuted = [GCI(A, C_)]
    H = {GCI(A, B_), GCI(B_, C_)}
    monkeypatch.setattr(repair_mod, "ENFORCE_ROUNDS", 0)
    check_refuted(oracle, H, lambda g: entails(H, g), 1)
    event = oracle.repair_log[-1]
    assert event["outcome"] == "H still entails a refuted statement"
    assert event["still_entailed"] == [str(GCI(A, C_))]
    monkeypatch.setattr(repair_mod, "ENFORCE_ROUNDS", 20)    # with rounds: B ⊑ C is denied and dropped
    check_refuted(oracle, H, lambda g: entails(H, g), 2)
    assert oracle.repair_log[-1]["outcome"] == "repaired" and not entails(H, GCI(A, C_))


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
            if not entails(H, gci):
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
    assert all(entails(H, ax) for ax in O)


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
            return GCI(A, E_) if not entails(H, GCI(A, E_)) else None

    # An unproductive round for A ⊑ B: its essential is A ⊑ C, which H already has.
    monkeypatch.setattr(el_algorithm, "compute_right_essential",
                        lambda **kw: GCI(A, kw["rhs"]) if kw["rhs"] != B_ else GCI(A, C_))
    oracle = Fake({GCI(A, B_), GCI(A, C_), GCI(A, E_)}, {GCI(A, D_)}, {"A", "B", "C", "D", "E"})
    H = learn_el_terminology(oracle, max_iterations=10, precomputation=False, repair=True)
    assert oracle.eq_count >= 5 and entails(H, GCI(A, E_))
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
    refuted = GCI(_BIRD, _lays("Animal"))
    assert refuted in oracle.refuted
    assert not any(gci_implies(g, refuted) for g in added)          # never added, not even for a round
    assert any(ev["outcome"] == "counterexample weakened" for ev in oracle.repair_log)
    assert all(entails(H, ax) for ax in O)


def test_66_repair_during_eq():
    # EQ 1 teaches Bird ⊑ Animal, saturated with the wrong belief to Bird ⊑ Animal ⊓ Backbone.
    # EQ 2's first proposal, Bird ⊑ Animal, follows from H: repair runs immediately during the
    # EQ, changes H, and the EQ ends before its counterexample; learning goes on and ends right.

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
                if not entails(H, gci):
                    return gci
            return None

    O = {GCI(_BIRD, _ANIMAL), GCI(_BIRD, _EGG)}
    oracle = Proposes(O, {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird", "Egg"})
    H = learn_el_terminology(oracle, max_iterations=10, precomputation=False, repair=True)
    assert all(entails(H, ax) for ax in O) and not entails(H, GCI(_BIRD, _BACKBONE))
    assert GCI(_BIRD, _BACKBONE) in oracle.refuted
    assert oracle.ended_early == 1
    assert set(oracle.hook_seen) == {True}
    assert [ev["exit"] for ev in oracle.repair_log] == [EXIT_STILL_IMPLIED]
    assert oracle.repair_now is None                    # the hook is gone after learning


def test_68_repair_learns_the_confirmed_proposal_at_once(caplog):
    # H holds the wrong Bird ⊑ ∃lays.(Animal ⊓ Egg).  EQ 1 proposes its correct core,
    # Bird ⊑ ∃lays.Egg; the repair refutes Bird ⊑ ∃lays.Animal, which drops the whole
    # filler, and confirms the proposal.  It is EQ 1's counterexample: learned in the same
    # round, not queued for a round of its own.  EQ 2 then finds H complete.
    import logging
    from learner.el_algorithm import _learn
    alpha = GCI(_BIRD, _lays("Egg"))

    class AtOnce(_BeliefOracle):
        def _EQ(self, H):
            if entails(H, alpha) and not entails(self.O, next(iter(H))):
                self.__dict__.setdefault("followed_from_H", []).append(alpha)
                if self.repair_now is not None and self.repair_now():
                    raise HRepaired()
            for gci in sorted(self.O, key=str):
                if not entails(H, gci):
                    return gci
            return None

    oracle = AtOnce({alpha}, set(), {"Animal", "Bird", "Egg"})
    H = {GCI(_BIRD, _lays("Animal", "Egg"))}
    with caplog.at_level(logging.INFO, logger="learner.el_algorithm"):
        _learn(oracle, H, 10, precomputation=False, repair=True)
    assert entails(H, alpha) and not entails(H, GCI(_BIRD, _lays("Animal")))
    assert oracle.eq_count == 2
    assert "(the proposal the repair confirmed)" in caplog.text
    assert "reused" not in caplog.text                                  # never through the queue
    assert [ev.get("queued") for ev in oracle.repair_log] == [True]
    assert [ev["exit"] for ev in oracle.repair_log] == [EXIT_CONFIRMED]


def test_69_repair_exits():
    # The proposal Bird ⊑ ∃lays.Egg follows from the wrong Bird ⊑ ∃lays.(Animal ⊓ Egg).  The repair
    # refutes Bird ⊑ ∃lays.Animal and drops the filler, so H misses the proposal; asked once more,
    # the model denies it: "H changed", not learned.  A proposal whose parts the model all confirms
    # leaves H unchanged.
    alpha = GCI(_BIRD, _lays("Egg"))

    class Denies(_BeliefOracle):
        def direct_MQ(self, gci):
            return False if gci == alpha else super().direct_MQ(gci)

    oracle = Denies({alpha}, set(), {"Animal", "Bird", "Egg"})
    H = {GCI(_BIRD, _lays("Animal", "Egg"))}
    oracle.followed_from_H = [alpha]
    queue = []
    assert repair_followed(oracle, H, lambda g: entails(H, g), 1, queue)
    assert queue == [] and oracle.repair_log[-1]["exit"] == EXIT_DENIED == oracle.repair_exit
    # Every part confirmed: nothing refuted, H unchanged.
    oracle = _BeliefOracle({alpha}, set(), {"Animal", "Bird", "Egg"})
    H = {alpha}
    oracle.followed_from_H = [alpha]
    assert not repair_followed(oracle, H, lambda g: entails(H, g), 1, [])
    assert oracle.repair_log[-1]["exit"] == EXIT_UNCHANGED == oracle.repair_exit


def test_72_repair_keeps_later_proposals_after_h_weakened():
    # Code review #13: when several proposals follow from H in one repair_followed call
    # and the first repair weakens H so it no longer entails the second, the second is
    # still checked with direct_MQ, queued if confirmed, and logged in repair_log.

    O = {GCI(_BIRD, _lays("Egg", "Shell"))}
    H = {GCI(_BIRD, _lays("Animal", "Egg", "Shell"))}
    o = _BeliefOracle(O, set(H), {"Animal", "Bird", "Egg", "Shell"})
    a1, a2 = GCI(_BIRD, _lays("Egg")), GCI(_BIRD, _lays("Shell"))
    o.followed_from_H = [a1, a2]
    queue = []
    assert repair_followed(o, H, lambda g: entails(H, g), 1, queue)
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
    assert H2 == H_fresh and entails(H2, GCI(_BIRD, _BACKBONE))
    assert (oracle.mq_count, oracle.eq_count) == (fresh.mq_count, fresh.eq_count)
    assert "refuted" not in oracle.__dict__ and "repair_log" not in oracle.__dict__


def test_74_learned_event_reports_only_what_was_added(monkeypatch):
    # An inconsistent oracle's round: α (Cat ⊑ Cat here) already follows from H, but
    # decomposition found the new link Cat ⊑ Carnivore.  Only the link enters H, so the
    # "learned" event must say added: None and list the link (code review 2026-12-01, 28).
    import learner.el_algorithm as el
    from utils.reporting import format_round_event
    real = el.compute_right_essential
    calls = []

    def first_round_only_link(**kw):
        calls.append(1)
        if len(calls) == 1:
            kw["links"].append(CAT_LINK)
            return GCI(CAT, CAT)
        return real(**kw)

    monkeypatch.setattr(el, "compute_right_essential", first_round_only_link)
    events = []
    oracle = _FamilyOracle(O=CAT_O, ce=CAT_CE, signature=CAT_SIG)
    H = el.learn_el_terminology(oracle, max_iterations=10, precomputation=False,
                                reuse_counterexamples=True, on_round=events.append)
    assert all(entails(H, ax) for ax in CAT_O)
    rows = [format_round_event(ev) for ev in events]
    first = next(r for r in rows if r["event"] == "learned")
    assert first["added"] is None and first["links"] == [str(CAT_LINK)]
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


def test_76_custom_repairer_subclass_and_notes_reporting(capsys):
    from learner.repair import HypothesisRepairer, NoOpRepairer, RepairConfig, build_repairer
    from utils.reporting import print_repairs

    assert isinstance(build_repairer(False), NoOpRepairer)
    assert isinstance(build_repairer(None), NoOpRepairer)
    assert isinstance(build_repairer(RepairConfig(enabled=False)), NoOpRepairer)
    assert isinstance(build_repairer(RepairConfig(enabled=True)), HypothesisRepairer)

    class AnnotatedRepairer(HypothesisRepairer):
        def __init__(self):
            super().__init__()
            self.checked = []

        def is_denied(self, q, event):
            denied = super().is_denied(q, event)
            self.checked.append((q, denied))
            if denied:
                event.setdefault("notes", []).append(("policy", f"denied {q}"))
            return denied

    O = {GCI(_BIRD, _ANIMAL), GCI(_BIRD, _lays("Egg"))}
    oracle = _BeliefOracle(O, {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird", "Egg"})
    repairer = AnnotatedRepairer()
    H = learn_el_terminology(oracle, max_iterations=10, precomputation=False, repair=repairer)
    assert all(entails(H, ax) for ax in O) and not entails(H, GCI(_BIRD, _BACKBONE))
    assert (GCI(_BIRD, _BACKBONE), True) in repairer.checked
    assert oracle.repair_now is None
    print_repairs(oracle)
    out = capsys.readouterr().out
    assert "policy       denied Bird ⊑ Backbone" in out


def test_77_h_entailed_counterexample_returned_directly_triggers_repair():
    # An oracle that does not call repair_now mid-EQ and simply returns an H-entailed
    # proposal directly from EQ(H) still triggers hypothesis repair when repair=True
    # (both when H remains entailing α and when α is confirmed and learned in-round).
    alpha = GCI(_BIRD, _lays("Egg"))

    class DirectReturnOracle(_BeliefOracle):
        def _EQ(self, H):
            if entails(H, GCI(_BIRD, _lays("Animal"))):
                return alpha                      # already follows from H's wrong filler
            for gci in sorted(self.O, key=str):
                if not entails(H, gci):
                    return gci
            return None

    oracle = DirectReturnOracle({alpha}, set(), {"Animal", "Bird", "Egg"})
    H = {GCI(_BIRD, _lays("Animal", "Egg"))}
    from learner.el_algorithm import _learn
    _learn(oracle, H, 10, precomputation=False, repair=True)
    assert entails(H, alpha) and not entails(H, GCI(_BIRD, _lays("Animal")))
    assert GCI(_BIRD, _lays("Animal")) in oracle.refuted
    assert oracle.eq_count == 2                   # EQ 1 repaired + learned α; EQ 2 complete
