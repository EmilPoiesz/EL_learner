"""
test_el_algorithm.py
====================
Pytest test suite for the learning loop of Algorithm 1 (el_algorithm.py): Phase 1,
the progress guards and counterexample reuse, mostly with hand-coded oracles.  The
steps that turn a counterexample into an O-essential are tested in test_essentials.py,
the repair step in test_repair.py; the test numbers run across the files.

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
38  learn_el_terminology    — Phase 1 adds each atomic subsumption to the H-reasoner
39  learn_el_terminology    — progress guard: stops on a counterexample H already entails (final event: stopped)
40  learn_el_terminology    — progress guard: skips an H-entailed essential; stops only on a repeat (final event: stopped)
42  learn_el_terminology    — a counterexample that cannot be normalised is skipped; stops only on a repeat (final event: stopped)
43  learn_el_terminology    — an OracleError (EQ or MQ) stops learning and returns the H learned so far
46  learn_el_terminology    — phase1=False skips Phase 1: no MQ before the first EQ, H starts empty
47  learn_el_terminology    — max_failed_eqs: an EQ's OracleError is tolerated that many times in a row
50  learn_el_terminology    — reuse: a counterexample H still misses is processed again without an EQ
51  learn_el_terminology    — reuse: reused rounds don't count towards max_eqs
52  learn_el_terminology    — reuse: a reused round that adds nothing ends the reuse; the next round asks an EQ
54  learn_el_terminology    — reuse: the link is added with α, so H covers the counterexample after one round
74  learn_el_terminology    — events: a round that adds only a decomposition link reports the link, not α as added
87  learn_el_terminology    — progress guard: after a round that changed H, a repeated unproductive counterexample is skipped again
88  Hypothesis              — version counts each change to H (add, replace), not a look at part of it (entails_with)
"""

from __future__ import annotations

import pytest

from learner.el_algorithm import LearnerSettings, learn_el_terminology
from learner.el_types import ELConcept, GCI
from learner.oracles.base import EQAnswerKind, OracleError

from el_helpers import (
    A,
    B,
    CAT,
    CAT_CE,
    CAT_LINK,
    CAT_O,
    CAT_SIG,
    FakeOracle,
    INCONSISTENT_CE,
    MembershipReasoner,
    R_C,
    StructuralReasoner,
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
    return learn_el_terminology(integration_oracle, LearnerSettings(max_eqs=100)).H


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
    """The oracle must confirm H ≡ O (EQ answers complete)."""
    answer = integration_oracle.EQ(learned_h)
    assert answer.kind == EQAnswerKind.COMPLETE, f"Oracle found counterexample: {answer.counterexample}"


def test_38_phase1_adds_to_the_h_reasoner():
    # Regression: Phase 1 once added its atomic subsumptions to H without telling the
    # H-reasoner, which then did not know them.

    class MockOracle(FakeOracle):
        signature = {"A", "B"}

        def MQ(self, gci):
            self.mq_count += 1
            return gci == GCI(A, B)

        def _EQ(self, H):
            return None  # converge immediately; we only care about Phase 1 behaviour

        h_reasoner = MembershipReasoner()

    oracle = MockOracle()
    learn_el_terminology(oracle, LearnerSettings(max_eqs=1))
    assert GCI(A, B) in oracle.h_reasoner.added, (
        "Phase 1 did not add the atomic subsumption A ⊑ B to the H-reasoner"
    )


def test_39_progress_guard_stops_on_h_entailed_counterexample(caplog):
    # An oracle that keeps returning a counterexample H already entails (as an
    # LLM can) must stop learning at once, not loop until max_eqs.
    class MockOracle(FakeOracle):
        signature = {"A", "B"}

        def MQ(self, gci):
            self.mq_count += 1
            return gci == GCI(A, B)

        def _EQ(self, H):
            return GCI(A, B)  # entailed by H after Phase 1

        h_reasoner = MembershipReasoner()

    oracle = MockOracle()
    with caplog.at_level("WARNING", logger="learner.el_algorithm"):
        events = []
        result = learn_el_terminology(oracle, LearnerSettings(max_eqs=1000), on_round=events.append)
    H = result.H
    assert result.ended is events[-1]
    assert oracle.eq_count == 1
    assert H == {GCI(A, B)}
    assert "already entailed by H" in caplog.text
    assert (events[-1].event, events[-1].reason) == ("stopped", "counterexample already entailed by H, and no repair changed H")


@pytest.mark.parametrize("repeat, expected_eqs", [(True, 2), (False, 4)])
def test_40_progress_guard_skips_unproductive_essential(monkeypatch, caplog, repeat, expected_eqs):
    # An O-essential H already entails is skipped, not added.  Learning stops only
    # when the same counterexample comes back with H unchanged (a deterministic
    # LLM judge); fresh counterexamples (PAC sampling) keep it going.
    import learner.el_algorithm as el

    C = ELConcept(frozenset({"C"}))
    ces = [GCI(A, C), GCI(B, C), GCI(C, A)]

    class MockOracle(FakeOracle):
        signature = {"A", "B", "C"}

        def MQ(self, gci):
            self.mq_count += 1
            return gci == GCI(A, B)   # Phase 1 adds A ⊑ B; everything else is "no"

        def _EQ(self, H):
            if repeat:
                return ces[0]
            return ces[self.eq_count - 1] if self.eq_count <= len(ces) else None

        h_reasoner = MembershipReasoner()

    # Every counterexample yields an essential H already contains.
    monkeypatch.setattr(el, "compute_right_essential", lambda **kw: GCI(A, B))

    oracle = MockOracle()
    with caplog.at_level("WARNING", logger="learner.el_algorithm"):
        events = []
        H = el.learn_el_terminology(oracle, LearnerSettings(max_eqs=1000), on_round=events.append).H
    assert H == {GCI(A, B)}
    assert oracle.eq_count == expected_eqs
    assert "skipped" in caplog.text
    assert ("no progress is possible" in caplog.text) is repeat
    assert (events[-1].event, events[-1].reason) == (
        ("stopped", "counterexample again yields an O-essential H already entails") if repeat else ("complete", None))


@pytest.mark.parametrize("repeat, expected_eqs", [(True, 2), (False, 3)])
def test_42_unnormalisable_counterexample_skipped(caplog, repeat, expected_eqs):
    # The run must not crash: the counterexample is skipped with a warning that
    # names the inconsistent oracle; a repeat with H unchanged stops learning,
    # fresh counterexamples (PAC sampling) keep it going.
    other_ce = GCI(ELConcept(frozenset({"A", "C"})), R_C)

    class MockOracle(FakeOracle):
        signature = {"A", "B", "C"}

        def MQ(self, gci):
            self.mq_count += 1
            return gci in (INCONSISTENT_CE, other_ce)

        def _EQ(self, H):
            if repeat:
                return INCONSISTENT_CE
            return [INCONSISTENT_CE, other_ce, None][self.eq_count - 1]

        h_reasoner = MembershipReasoner()

    oracle = MockOracle()
    with caplog.at_level("WARNING", logger="learner.el_algorithm"):
        events = []
        H = learn_el_terminology(oracle, LearnerSettings(max_eqs=1000), on_round=events.append).H
    assert H == set()
    assert oracle.eq_count == expected_eqs
    assert "contradict each other" in caplog.text
    assert ("no progress is possible" in caplog.text) is repeat
    assert (events[-1].event, events[-1].reason) == (
        ("stopped", "counterexample again cannot be normalised (inconsistent answers)") if repeat else ("complete", None))


@pytest.mark.parametrize("where", ["EQ", "MQ"])
def test_43_oracle_error_returns_h_so_far(caplog, where):
    # An oracle with no usable answer (an LLM reply that does not parse) ends the
    # run with a warning; the H learned before it is kept, not lost to a crash.
    C = ELConcept(frozenset({"C"}))

    class MockOracle(FakeOracle):
        signature = {"A", "B", "C"}

        def MQ(self, gci):
            self.mq_count += 1
            if where == "MQ" and gci.lhs == C:   # Phase 1 reaches C's row last
                raise OracleError("Unparseable MQ response: 'Let me think'")
            return gci == GCI(A, B)

        def _EQ(self, H):
            raise OracleError("no usable counterexample in 3 attempts")

        h_reasoner = MembershipReasoner()

    with caplog.at_level("WARNING", logger="learner.el_algorithm"):
        result = learn_el_terminology(MockOracle(), LearnerSettings(max_eqs=1000))
    H = result.H
    assert result.ended.event == "stopped" and result.ended.reason
    assert H == {GCI(A, B)}
    assert "could not give a usable answer" in caplog.text


@pytest.mark.parametrize("phase1, expected_mqs", [(True, 6), (False, 0)])
def test_46_phase1_off_h_starts_empty(phase1, expected_mqs):
    class MockOracle(FakeOracle):
        signature = {"A", "B", "C"}

        def __init__(self):
            super().__init__()
            self.hypotheses = []

        def MQ(self, gci):
            self.mq_count += 1
            return gci == GCI(A, B)

        def _EQ(self, H):
            self.hypotheses.append(set(H))
            return None

        h_reasoner = MembershipReasoner()

    oracle = MockOracle()
    learn_el_terminology(oracle, LearnerSettings(max_eqs=10, phase1=phase1))
    assert oracle.mq_count == expected_mqs   # Phase 1: one MQ per ordered pair of the 3 names
    assert oracle.hypotheses == [{GCI(A, B)} if phase1 else set()]


@pytest.mark.parametrize("max_failed_eqs, expected_eqs, expected_h", [
    (0, 1, set()),            # the first failed EQ ends learning, as before
    (1, 3, {GCI(A, B)}),      # EQ 1 fails, EQ 2 gives A ⊑ B, EQ 3 says H ≡ O
])
def test_47_failed_eqs_tolerated(caplog, max_failed_eqs, expected_eqs, expected_h):
    class MockOracle(FakeOracle):
        signature = {"A", "B"}

        def MQ(self, gci):
            return gci == GCI(A, B)

        def _EQ(self, H):
            if self.eq_count == 1:
                raise OracleError("no usable counterexample")
            return None if H else GCI(A, B)

        h_reasoner = MembershipReasoner()

    oracle = MockOracle()
    with caplog.at_level("WARNING", logger="learner.el_algorithm"):
        H = learn_el_terminology(oracle, LearnerSettings(max_eqs=10, phase1=False, max_failed_eqs=max_failed_eqs)).H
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


class _FamilyOracle(FakeOracle):
    """Teacher for O (default _FAMILY_O).  EQ: the counterexample (default _FAMILY_CE)
    while H misses it, then whichever axiom of O H still misses, then None."""

    def __init__(self, O=None, ce=None, signature=None):
        super().__init__()
        self.O = _FAMILY_O if O is None else O
        self.ce = _FAMILY_CE if ce is None else ce
        self.signature = signature or {"Grandparent", "Human", "Parent"}
        self.h_reasoner = StructuralReasoner()
        self.mq_count = 0
        self.eq_count = 0

    def MQ(self, gci: GCI) -> bool:
        self.mq_count += 1
        return entails(self.O, gci)

    def _EQ(self, H):
        for gci in (self.ce, *sorted(self.O, key=str)):
            if not entails(H, gci):
                return gci
        return None


@pytest.mark.parametrize("reuse, expected_eqs", [(False, 3), (True, 2)])
def test_50_reuse_counterexample_saves_an_eq(reuse, expected_eqs):
    # Without reuse: EQ 1 sends the counterexample (zoom: the Parent rule), EQ 2
    # sends it again (cut: the Grandparent rule), EQ 3 says H ≡ O.  With reuse the
    # second round needs no EQ.  Both learn O.
    oracle = _FamilyOracle()
    H = learn_el_terminology(oracle, LearnerSettings(max_eqs=10, phase1=False, reuse_counterexamples=reuse)).H
    assert H == _FAMILY_O
    assert oracle.eq_count == expected_eqs


def test_51_reused_rounds_do_not_count_as_eqs():
    # max_eqs counts EQs: one EQ is enough to learn both rules from the
    # counterexample when it is reused.
    oracle = _FamilyOracle()
    H = learn_el_terminology(oracle, LearnerSettings(max_eqs=1, phase1=False, reuse_counterexamples=True)).H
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
        H = el.learn_el_terminology(oracle, LearnerSettings(max_eqs=10, phase1=False, reuse_counterexamples=True)).H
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
        H = learn_el_terminology(oracle, LearnerSettings(max_eqs=10, phase1=False, reuse_counterexamples=reuse)).H
    assert all(entails(H, ax) for ax in CAT_O)
    assert oracle.eq_count == expected_eqs
    assert ("link from decomposition" in caplog.text) is reuse
    assert "reused" not in caplog.text


def test_74_learned_event_reports_only_what_was_added(monkeypatch):
    # An inconsistent oracle's round: α (Cat ⊑ Cat here) already follows from H, but
    # decomposition found the new link Cat ⊑ Carnivore.  Only the link enters H, so the
    # "learned" event must say added: None and list the link.
    import learner.el_algorithm as el
    from utils.experiment.persistence import format_round_event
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
    H = el.learn_el_terminology(oracle, LearnerSettings(max_eqs=10, phase1=False, reuse_counterexamples=True),
                                on_round=events.append).H
    assert all(entails(H, ax) for ax in CAT_O)
    rows = [format_round_event(ev) for ev in events]
    first = next(r for r in rows if r["event"] == "learned")
    assert first["added"] is None and first["links"] == [str(CAT_LINK)]
    later = [r for r in rows if r["event"] == "learned"][1:]
    assert later and all(r["added"] is not None and r["links"] == [] for r in later)


def test_75_learner_settings_validation():
    with pytest.raises(ValueError, match="max_eqs"):
        LearnerSettings(max_eqs=-1)
    with pytest.raises(ValueError, match="max_failed_eqs"):
        LearnerSettings(max_failed_eqs=-1)
    with pytest.raises(ValueError, match="saturation"):
        LearnerSettings(saturation="invalid")
    assert LearnerSettings(max_eqs=0, max_failed_eqs=0, saturation="hierarchy").saturation == "hierarchy"


def test_87_progress_guard_forgets_after_h_changed(monkeypatch):
    # The guard stops on a counterexample that is unproductive again with H unchanged.
    # EQs 1, 3 and 4 give A ⊑ C, whose essential A ⊑ B is in H already; EQ 2 gives B ⊑ C,
    # which is learned.  H changed after EQ 1, so EQ 3 is skipped once more; EQ 4 stops.
    import learner.el_algorithm as el

    C = ELConcept(frozenset({"C"}))

    class MockOracle(FakeOracle):
        signature = {"A", "B", "C"}

        def MQ(self, gci):
            self.mq_count += 1
            return gci == GCI(A, B)                     # Phase 1 adds A ⊑ B

        def _EQ(self, H):
            return GCI(B, C) if self.eq_count == 2 else GCI(A, C)

        h_reasoner = MembershipReasoner()

    monkeypatch.setattr(el, "compute_right_essential",
                        lambda **kw: GCI(A, B) if kw["lhs"] == A else GCI(B, C))
    oracle = MockOracle()
    events = []
    result = el.learn_el_terminology(oracle, LearnerSettings(max_eqs=1000), on_round=events.append)
    assert oracle.eq_count == 4
    assert [e.event for e in events] == ["learned", "stopped"]
    assert result.H == {GCI(A, B), GCI(B, C)}


def test_88_hypothesis_version_counts_changes():
    from learner.hypothesis import Hypothesis

    H = Hypothesis(set(), MembershipReasoner())
    assert H.version == 0
    H.add(GCI(A, B))
    H.replace({GCI(B, A)})
    assert H.version == 2
    assert not H.entails_with(set(), GCI(B, A)) and H.entails(GCI(B, A))
    assert H.version == 2                               # a look at part of H changes nothing
