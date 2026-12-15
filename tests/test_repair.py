"""
test_repair.py
==============
Pytest test suite for the repair step for unreliable teachers (learner/repair.py):
a proposal that follows from H, refuting what the teacher denies, weakening H,
repairs during an EQ, and what the learning loop does around them; mostly with a
teacher that has one wrong belief (``_BeliefOracle``).  The learning loop itself is
tested in test_el_algorithm.py; the test numbers run across the test files.

Run with:
    pytest tests/test_repair.py

Test catalogue
--------------
56  repair                  — a proposal that follows from H: the denied part is refuted, H weakened, later MQs say no
57  repair                  — a wrong filler is refuted part by part; the proposal comes back confirmed, to be learned
58  learn_el_terminology    — repair: one wrong belief, learning with repair ends with H ≡ O, without it does not
59  repair                  — a proposal true of anything (⊤ on the right) is skipped: no axiom is disputed
61  repair                  — when the round cap is reached with a refuted statement still entailed, the log says so
63  learn_el_terminology    — repair: the no-progress guard forgets a counterexample once the repair changed H
64  learn_el_terminology    — repair: a counterexample's part refuted in the same EQ never enters H
66  learn_el_terminology    — repair: an EQ whose proposal repaired H ends immediately; learning goes on, H right
68  learn_el_terminology    — repair: a proposal the repair confirms (H now misses it) is that EQ's counterexample, learned in the same round
69  repair                  — each repair's exit is recorded: π confirmed, H changed (H still implies π / the model denies π), H unchanged
73  learn_el_terminology    — a second run on the same oracle goes as on a fresh one: no refutations, repair events or counts carried over
75  learn_el_terminology    — the oracle records proposals that follow from H only in a run with repair
76  learn_el_terminology    — a custom HypothesisRepairer subclass plugs into learning and reporting without touching the loop
77  learn_el_terminology    — an H-entailed counterexample returned directly from EQ triggers repair when repair=True
78  learn_el_terminology    — the repair events come back with the run, also when an EQ fails; the repairer keeps nothing between runs
90  repair                  — refutations_to_persist: a refutation below the count is lifted before the next EQ; at the count it stays
91  learn_el_terminology    — refutations_to_persist 2: one wrong belief, learning still ends with H ≡ O
92  repair                  — prune_fillers: a refuted part inside an existential filler is pruned (depth 1 and 2); a refuted conjunction drops it
93  repair                  — prune_fillers: the repair prunes only the refuted filler part, H still entails π, nothing re-learned
94  reporting               — the refuted list reported is the one at the end of the run (lifted refutations not in it)
"""

from __future__ import annotations

import pytest

from learner.el_algorithm import EventKind, LearnerSettings, learn_el_terminology
from learner.el_types import (
    ELConcept,
    GCI,
    conjoin,
    gci_implies,
    rhs_conjuncts,
)
from learner.hypothesis import Hypothesis
from learner.oracles.base import Oracle, OracleError
from learner.repair import HypothesisRepairer, RepairExit

from el_helpers import (
    A,
    StructuralReasoner,
    entails,
)


class _BeliefOracle(Oracle):
    """A teacher with one wrong belief: its MQs answer as O ∪ {the wrong belief}; asked
    on its own (MQ_without_H) it answers from O; at an EQ it first proposes the correct core of a wrong H axiom (which follows
    from H, as Qwen3-14B did), else the first axiom of O that H misses."""

    def __init__(self, O, wrong, signature):
        super().__init__()
        self.O, self.wrong, self._signature = set(O), set(wrong), set(signature)
        self.proposed = set()
        self._h = StructuralReasoner()

    @property
    def signature(self):
        return self._signature

    def _MQ(self, gci):
        return entails(self.O | self.wrong, gci)           # it believes O ∪ {the wrong belief}

    def _MQ_without_H(self, gci):
        return entails(self.O, gci)

    def _EQ(self, H):
        for h in sorted(H, key=str):
            if entails(self.O, h):
                continue
            core = [c for c in rhs_conjuncts(h.rhs) if entails(self.O, GCI(h.lhs, c))]
            proposal = GCI(h.lhs, conjoin(core)) if core else None
            if proposal is not None and (h, proposal) not in self.proposed:
                self.proposed.add((h, proposal))
                repair = self.repair_proposal(proposal)
                if repair is not None and repair.changed:
                    return None
        for gci in sorted(self.O, key=str):
            if not entails(H, gci):
                return gci
        return None

    @property
    def h_reasoner(self):
        return self._h


_BIRD, _ANIMAL, _BACKBONE, _EGG = (ELConcept(frozenset({n})) for n in ("Bird", "Animal", "Backbone", "Egg"))


def _repair(oracle, H, proposal):
    """Repair the axioms *H* (changed in place) from *proposal* π, as a run with
    repair does at EQ 1."""
    return HypothesisRepairer().repair_from_proposal(Hypothesis(H, oracle.h_reasoner), proposal, oracle, 1)


def test_56_repair_refutes_the_denied_part_and_weakens_H():
    O = {GCI(_BIRD, _ANIMAL)}
    oracle = _BeliefOracle(O, {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird"})
    H = {GCI(_BIRD, ELConcept(frozenset({"Animal", "Backbone"})))}
    result = _repair(oracle, H, GCI(_BIRD, _ANIMAL))
    assert result.changed and result.confirmed is None     # H still implies the proposal
    assert oracle.refuted == [GCI(_BIRD, _BACKBONE)]
    assert H == {GCI(_BIRD, _ANIMAL)}
    # The wrong belief still holds for the teacher's MQs, but the refutation comes first.
    assert oracle.MQ(GCI(_BIRD, ELConcept(frozenset({"Animal", "Backbone"})))) is False
    assert result.event["outcome"] == "repaired"


def test_57_repair_refutes_a_filler_part_by_part():
    lays = lambda f: ELConcept(existentials=frozenset({("lays", f)}))
    O = {GCI(_BIRD, lays(_EGG))}
    oracle = _BeliefOracle(O, {GCI(_BIRD, lays(ELConcept(frozenset({"Animal", "Egg"}))))},
                           {"Animal", "Bird", "Egg"})
    H = {GCI(_BIRD, lays(ELConcept(frozenset({"Animal", "Egg"}))))}
    result = _repair(oracle, H, GCI(_BIRD, lays(_EGG)))
    # Only the part denied on its own is refuted: it blocks every filler holding Animal.
    assert oracle.refuted == [GCI(_BIRD, lays(_ANIMAL))]
    assert H == set()
    assert result.confirmed == GCI(_BIRD, lays(_EGG))    # the proposal, confirmed, is learned next
    assert oracle.MQ(GCI(_BIRD, lays(ELConcept(frozenset({"Animal", "Bird", "Egg"}))))) is False


@pytest.mark.parametrize("repair", [False, True])
def test_58_learning_with_repair_removes_the_wrong_belief(repair):
    lays = lambda f: ELConcept(existentials=frozenset({("lays", f)}))
    O = {GCI(_BIRD, _ANIMAL), GCI(_BIRD, lays(_EGG))}
    oracle = _BeliefOracle(O, {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird", "Egg"})
    H = learn_el_terminology(oracle, LearnerSettings(max_eqs=10, phase1=False, repair=repair)).H
    assert all(entails(H, ax) for ax in O)
    wrong_kept = entails(H, GCI(_BIRD, _BACKBONE))
    assert wrong_kept is (not repair)
    if repair:
        assert GCI(_BIRD, _BACKBONE) in oracle.refuted


def test_59_repair_skips_a_proposal_true_of_anything():
    O = {GCI(_BIRD, _ANIMAL)}
    oracle = _BeliefOracle(O, set(), {"Animal", "Bird"})
    H = {GCI(_BIRD, _ANIMAL)}
    asked = oracle.mq_count
    result = _repair(oracle, H, GCI(_BIRD, ELConcept()))
    assert not result.changed
    assert oracle.mq_count == asked and H == {GCI(_BIRD, _ANIMAL)}
    assert result.event["outcome"] == "follows from the empty H, skipped"


def test_61_round_cap_reported():
    # A repair from the proposal A ⊑ D drops the denied conjunct D, but H still entails the
    # refuted A ⊑ C through A ⊑ B and B ⊑ C, which weaken alone cannot see.  With no
    # rounds left, the outcome must not read "repaired".
    A, B_, C_, D_ = (ELConcept(frozenset({n})) for n in "ABCD")

    def repair(enforce_rounds):
        oracle = _BeliefOracle({GCI(A, B_)}, set(), {"A", "B", "C", "D"})
        oracle.refuted = [GCI(A, C_)]
        H = {GCI(A, conjoin([B_, D_])), GCI(B_, C_)}
        result = HypothesisRepairer(enforce_rounds).repair_from_proposal(
            Hypothesis(H, oracle.h_reasoner), GCI(A, D_), oracle, 1)
        return H, result.event

    H, event = repair(enforce_rounds=0)
    assert event["outcome"] == "H still entails a refuted statement"
    assert event["still_entailed"] == [str(GCI(A, C_))]
    # with rounds: B ⊑ C is denied and dropped
    H, event = repair(enforce_rounds=20)
    assert event["outcome"] == "repaired" and not entails(H, GCI(A, C_))


def _lays(*names):
    return ELConcept(existentials=frozenset({("lays", ELConcept(frozenset(names)))}))


def test_63_progress_guard_forgets_after_a_repair(monkeypatch):
    # A ⊑ B comes back at EQs 3 and 5 (an inconsistent oracle); between them EQ 4's repair
    # removes the wrong A ⊑ D.  The guard forgets after H changed, so learning goes on.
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
                repair = self.repair_proposal(GCI(A, D_))
                if repair is not None and repair.changed:
                    return None
            if n in (3, 5):
                return GCI(A, B_)
            return GCI(A, E_) if not entails(H, GCI(A, E_)) else None

    # An unproductive round for A ⊑ B: its essential is A ⊑ C, which H already has.
    monkeypatch.setattr(el_algorithm, "compute_right_essential",
                        lambda **kw: GCI(A, kw["rhs"]) if kw["rhs"] != B_ else GCI(A, C_))
    oracle = Fake({GCI(A, B_), GCI(A, C_), GCI(A, E_)}, {GCI(A, D_)}, {"A", "B", "C", "D", "E"})
    H = learn_el_terminology(oracle, LearnerSettings(max_eqs=10, phase1=False, repair=True)).H
    assert oracle.eq_count >= 6 and entails(H, GCI(A, E_))
    assert GCI(A, D_) in oracle.refuted


def test_64_refuted_part_of_counterexample_never_enters_h():
    # Once Bird ⊑ ∃lays.Animal is refuted, any counterexample containing ∃lays.(Animal ⊓ Egg)
    # has the refuted conjunct filtered out before it ever reaches H.
    flies_bad = ELConcept(frozenset({"Flies"}), frozenset({("lays", ELConcept(frozenset({"Animal", "Egg"})))}))
    O = {GCI(_BIRD, ELConcept(frozenset({"Flies"}), frozenset({("lays", _EGG)})))}

    class ReturnsBadCE(_BeliefOracle):
        def _EQ(self, H):
            if self.eq_count == 1:
                repair = self.repair_proposal(GCI(_BIRD, _lays("Egg")))
                if repair is not None and repair.changed:
                    return None
            if self.eq_count == 2:
                return GCI(_BIRD, flies_bad)
            for gci in sorted(self.O, key=str):
                if not entails(H, gci):
                    return gci
            return None

    oracle = ReturnsBadCE(O, {GCI(_BIRD, _lays("Animal", "Egg"))},
                          {"Animal", "Bird", "Egg", "Flies"})
    result = learn_el_terminology(
        oracle,
        LearnerSettings(max_eqs=20, phase1=False, repair=True),
        initial_H={GCI(_BIRD, _lays("Animal", "Egg"))},
    )
    refuted = GCI(_BIRD, _lays("Animal"))
    assert refuted in oracle.refuted
    assert not any(gci_implies(g, refuted) for g in oracle.h_reasoner.added)   # never added, not even for a round
    assert any(ev["outcome"] == "counterexample weakened" for ev in result.repairs)
    assert all(entails(result.H, ax) for ax in O)


def test_66_repair_during_eq():
    # EQ 1 teaches Bird ⊑ Animal, saturated with the wrong belief to Bird ⊑ Animal ⊓ Backbone.
    # EQ 2's first proposal, Bird ⊑ Animal, follows from H: repair runs immediately during the
    # EQ, changes H, and the EQ returns None cleanly; learning goes on and ends right.

    class Proposes(_BeliefOracle):
        ended_early = 0
        hook_seen = []

        def _EQ(self, H):
            self.hook_seen.append(self.repairing)
            if self.eq_count == 2:
                repair = self.repair_proposal(GCI(_BIRD, _ANIMAL))
                if repair is not None and repair.changed:
                    self.ended_early += 1
                    return None
            for gci in sorted(self.O, key=str):
                if not entails(H, gci):
                    return gci
            return None

    O = {GCI(_BIRD, _ANIMAL), GCI(_BIRD, _EGG)}
    oracle = Proposes(O, {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird", "Egg"})
    result = learn_el_terminology(oracle, LearnerSettings(max_eqs=10, phase1=False, repair=True))
    H = result.H
    assert all(entails(H, ax) for ax in O) and not entails(H, GCI(_BIRD, _BACKBONE))
    assert GCI(_BIRD, _BACKBONE) in oracle.refuted
    assert oracle.ended_early == 1
    assert set(oracle.hook_seen) == {True}
    assert [ev["exit"] for ev in result.repairs] == [RepairExit.STILL_IMPLIED]
    assert not oracle.repairing                         # the callback comes with each EQ only


def test_68_repair_learns_the_confirmed_proposal_at_once(caplog):
    # H holds the wrong Bird ⊑ ∃lays.(Animal ⊓ Egg).  EQ 1 proposes its correct core,
    # Bird ⊑ ∃lays.Egg; the repair refutes Bird ⊑ ∃lays.Animal, which drops the whole
    # filler, and confirms the proposal.  It is EQ 1's counterexample: learned in the same
    # round, not left for a later one.  EQ 2 then finds H complete.
    import logging
    proposal = GCI(_BIRD, _lays("Egg"))

    class AtOnce(_BeliefOracle):
        def _EQ(self, H):
            if entails(H, proposal) and not entails(self.O, next(iter(H))):
                repair = self.repair_proposal(proposal)
                if repair is not None and repair.changed:
                    return None
            for gci in sorted(self.O, key=str):
                if not entails(H, gci):
                    return gci
            return None

    oracle = AtOnce({proposal}, set(), {"Animal", "Bird", "Egg"})
    with caplog.at_level(logging.INFO, logger="learner"):
        result = learn_el_terminology(
            oracle,
            LearnerSettings(max_eqs=10, phase1=False, repair=True),
            initial_H={GCI(_BIRD, _lays("Animal", "Egg"))},
        )
    assert entails(result.H, proposal) and not entails(result.H, GCI(_BIRD, _lays("Animal")))
    assert oracle.eq_count == 2
    assert "(the proposal the repair confirmed)" in caplog.text
    assert "reused" not in caplog.text                                  # learned in its own EQ's round
    assert [ev.get("queued") for ev in result.repairs] == [True]
    assert [ev["exit"] for ev in result.repairs] == [RepairExit.CONFIRMED]


def test_69_repair_exits():
    # The proposal Bird ⊑ ∃lays.Egg follows from the wrong Bird ⊑ ∃lays.(Animal ⊓ Egg).  The repair
    # refutes Bird ⊑ ∃lays.Animal and drops the filler, so H misses the proposal; asked once more,
    # the model denies it: "H changed", not learned.  A proposal whose parts the model all confirms
    # leaves H unchanged.
    proposal = GCI(_BIRD, _lays("Egg"))

    class Denies(_BeliefOracle):
        def _MQ_without_H(self, gci):
            return False if gci == proposal else super()._MQ_without_H(gci)

    oracle = Denies({proposal}, set(), {"Animal", "Bird", "Egg"})
    H = {GCI(_BIRD, _lays("Animal", "Egg"))}
    result = _repair(oracle, H, proposal)
    assert result.changed and result.confirmed is None and result.exit == RepairExit.DENIED
    assert result.event["exit"] == RepairExit.DENIED
    # Every part confirmed: nothing refuted, H unchanged.
    oracle = _BeliefOracle({proposal}, set(), {"Animal", "Bird", "Egg"})
    H = {proposal}
    result = _repair(oracle, H, proposal)
    assert not result.changed and result.exit == RepairExit.UNCHANGED
    assert result.event["exit"] == RepairExit.UNCHANGED


def test_73_second_run_on_the_same_oracle_starts_from_scratch():
    # Run 1 with repair refutes the wrong belief Bird ⊑ Backbone.  Run 2 on the same
    # oracle, without repair, must go as on a fresh oracle: the teacher is asked again
    # (and, believing it, says yes), with no repair events or counts carried over.
    O = {GCI(_BIRD, _ANIMAL)}
    wrong = {GCI(_BIRD, _BACKBONE)}
    sig = {"Animal", "Backbone", "Bird"}
    oracle = _BeliefOracle(O, wrong, sig)
    run1 = learn_el_terminology(oracle, LearnerSettings(max_eqs=10, phase1=False, repair=True))
    assert GCI(_BIRD, _BACKBONE) in oracle.refuted and run1.repairs

    run2 = learn_el_terminology(oracle, LearnerSettings(max_eqs=10, phase1=False))
    fresh = _BeliefOracle(O, wrong, sig)
    H_fresh = learn_el_terminology(fresh, LearnerSettings(max_eqs=10, phase1=False)).H
    assert run2.H == H_fresh and entails(run2.H, GCI(_BIRD, _BACKBONE))
    assert (oracle.mq_count, oracle.eq_count) == (fresh.mq_count, fresh.eq_count)
    assert oracle.refuted == [] and run2.repairs == ()


@pytest.mark.parametrize("repair", [False, True])
def test_75_repairing_flag_only_set_with_repair(repair):
    O = {GCI(_BIRD, _ANIMAL)}
    oracle = _BeliefOracle(O, {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird"})
    seen = []
    real_eq = oracle._EQ
    oracle._EQ = lambda H: seen.append(oracle.repairing) or real_eq(H)
    learn_el_terminology(oracle, LearnerSettings(max_eqs=10, phase1=False, repair=repair))
    assert seen and set(seen) == {repair}
    assert not oracle.repairing                          # only during an EQ


def test_76_custom_repairer_subclass_and_notes_reporting(capsys):
    from learner.repair import HypothesisRepairer, NoOpRepairer, build_repairer
    from utils.experiment.reporting import print_repairs

    assert isinstance(build_repairer(False), NoOpRepairer)
    assert isinstance(build_repairer(True), HypothesisRepairer)
    custom = HypothesisRepairer()
    assert build_repairer(custom) is custom
    with pytest.raises(TypeError):
        build_repairer(None)                             # repair is a bool or a repairer

    class AnnotatedRepairer(HypothesisRepairer):
        def __init__(self):
            super().__init__()
            self.checked = []

        def is_denied(self, q, oracle, event):
            denied = super().is_denied(q, oracle, event)
            self.checked.append((q, denied))
            if denied:
                event.setdefault("notes", []).append(("policy", f"denied {q}"))
            return denied

    O = {GCI(_BIRD, _ANIMAL), GCI(_BIRD, _lays("Egg"))}
    oracle = _BeliefOracle(O, {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird", "Egg"})
    repairer = AnnotatedRepairer()
    result = learn_el_terminology(oracle, LearnerSettings(max_eqs=10, phase1=False, repair=repairer))
    H = result.H
    assert all(entails(H, ax) for ax in O) and not entails(H, GCI(_BIRD, _BACKBONE))
    assert (GCI(_BIRD, _BACKBONE), True) in repairer.checked
    assert not oracle.repairing
    print_repairs(result.repairs, [str(r) for r in oracle.refuted])
    out = capsys.readouterr().out
    assert "policy       denied Bird ⊑ Backbone" in out


def test_77_h_entailed_counterexample_returned_directly_triggers_repair():
    # An oracle that does not call repair_proposal mid-EQ and simply returns an H-entailed
    # proposal directly from EQ(H) still triggers hypothesis repair when repair=True
    # (both when H remains entailing π and when π is confirmed and learned in-round).
    proposal = GCI(_BIRD, _lays("Egg"))

    class DirectReturnOracle(_BeliefOracle):
        def _EQ(self, H):
            if entails(H, GCI(_BIRD, _lays("Animal"))):
                return proposal                      # already follows from H's wrong filler
            for gci in sorted(self.O, key=str):
                if not entails(H, gci):
                    return gci
            return None

    oracle = DirectReturnOracle({proposal}, set(), {"Animal", "Bird", "Egg"})
    result = learn_el_terminology(
        oracle,
        LearnerSettings(max_eqs=10, phase1=False, repair=True),
        initial_H={GCI(_BIRD, _lays("Animal", "Egg"))},
    )
    assert entails(result.H, proposal) and not entails(result.H, GCI(_BIRD, _lays("Animal")))
    assert GCI(_BIRD, _lays("Animal")) in oracle.refuted
    assert oracle.eq_count == 2                   # EQ 1 repaired + learned π; EQ 2 complete


def test_78_repair_events_come_back_with_the_run():
    # The repair events come back with the run (LearningResult.repairs), also when an EQ
    # without a usable answer stops learning (EQ 3 here, after EQ 2's repair).  The repairer
    # keeps nothing but its settings, so the same instance serves a second run as a new one.
    class FailsAtEQ3(_BeliefOracle):
        def _EQ(self, H):
            if self.eq_count == 3:
                raise OracleError("no usable answer")
            return super()._EQ(H)

    O = {GCI(_BIRD, _ANIMAL), GCI(_BIRD, _lays("Egg"))}
    wrong, sig = {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird", "Egg"}
    repairer = HypothesisRepairer()
    settings = LearnerSettings(max_eqs=10, phase1=False, repair=repairer)
    stopped = learn_el_terminology(FailsAtEQ3(O, wrong, sig), settings)
    assert stopped.ended.event == EventKind.STOPPED
    assert [ev["proposal"] for ev in stopped.repairs] == [str(GCI(_BIRD, _ANIMAL))]

    again = learn_el_terminology(_BeliefOracle(O, wrong, sig), settings)
    fresh = learn_el_terminology(_BeliefOracle(O, wrong, sig),
                                 LearnerSettings(max_eqs=10, phase1=False, repair=True))
    assert again.repairs == fresh.repairs and again.H == fresh.H
    assert vars(repairer) == {"enforce_rounds": 20, "refutations_to_persist": 1, "prune_fillers": False}


def test_90_refutations_lifted_below_the_count():
    # A refutation lasts the run only once its statement has been refuted k times; before
    # that it is lifted before the next EQ, and a later refutation counts again.
    A, C_ = (ELConcept(frozenset({n})) for n in "AC")
    oracle = _BeliefOracle(set(), set(), {"A", "C"})
    ac = GCI(A, C_)
    assert oracle.refute(ac) and oracle.refutation_counts[ac] == 1
    assert HypothesisRepairer().lift_refutations(oracle, 2) is None           # k = 1: kept
    assert oracle.refuted == [ac]
    k2 = HypothesisRepairer(refutations_to_persist=2)
    event = k2.lift_refutations(oracle, 2)                                       # refuted once: lifted
    assert oracle.refuted == [] and [label for label, _ in event["notes"]] == ["lifted"]
    ev = {"refuted": [], "culprits": [], "weakened": []}
    assert k2.record_refutation(ac, oracle, ev)                                  # refuted again: 2
    assert ev["notes"][0][0] == "permanent" and oracle.refutation_counts[ac] == 2
    assert k2.lift_refutations(oracle, 3) is None and oracle.refuted == [ac]    # it stays
    oracle.start_run()
    assert oracle.refuted == [] and not oracle.refutation_counts
    with pytest.raises(ValueError):
        HypothesisRepairer(refutations_to_persist=0)


def test_91_learning_with_refutations_to_persist():
    lays = lambda f: ELConcept(existentials=frozenset({("lays", f)}))
    O = {GCI(_BIRD, _ANIMAL), GCI(_BIRD, lays(_EGG))}
    oracle = _BeliefOracle(O, {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird", "Egg"})
    settings = LearnerSettings(max_eqs=10, phase1=False, repair=HypothesisRepairer(refutations_to_persist=2))
    H = learn_el_terminology(oracle, settings).H
    assert all(entails(H, ax) for ax in O)
    assert not entails(H, GCI(_BIRD, _BACKBONE))


def test_92_prune_fillers_depth1_depth2_and_compound_fallback():
    # Depth 1: Bird ⊑ Animal ⊓ ∃lays.(Animal ⊓ Egg) with Bird ⊑ ∃lays.Animal refuted
    # keeps Bird ⊑ Animal ⊓ ∃lays.Egg instead of dropping the whole existential.
    oracle = _BeliefOracle(set(), set(), {"Animal", "Bird", "Egg"})
    oracle.refute(GCI(_BIRD, _lays("Animal")))
    ax = GCI(_BIRD, ELConcept(frozenset({"Animal"}), frozenset({("lays", ELConcept(frozenset({"Animal", "Egg"})))})))
    pruner = HypothesisRepairer(prune_fillers=True)
    weaker, changed = pruner._drop_refuted_conjuncts(ax, oracle)
    expected = GCI(_BIRD, ELConcept(frozenset({"Animal"}), frozenset({("lays", _EGG)})))
    assert changed and weaker == expected

    # Depth 2: A ⊑ ∃r.(B ⊓ ∃s.(C ⊓ D)) with A ⊑ ∃r.(∃s.C) refuted keeps ∃r.(B ⊓ ∃s.D).
    A, B, C_, D = (ELConcept(frozenset({n})) for n in "ABCD")
    ex = lambda r, f: ELConcept(existentials=frozenset({(r, f)}))
    oracle2 = _BeliefOracle(set(), set(), {"A", "B", "C", "D"})
    oracle2.refute(GCI(A, ex("r", ex("s", C_))))
    deep = GCI(A, ex("r", ELConcept(frozenset({"B"}), frozenset({("s", ELConcept(frozenset({"C", "D"})))}))))
    weaker2, changed2 = pruner._drop_refuted_conjuncts(deep, oracle2)
    expected2 = GCI(A, ex("r", ELConcept(frozenset({"B"}), frozenset({("s", D)}))))
    assert changed2 and weaker2 == expected2

    # Compound refutation fallback: when the conjunction itself is in R (not either part),
    # the whole existential is still dropped.
    oracle3 = _BeliefOracle(set(), set(), {"Animal", "Bird", "Egg"})
    oracle3.refute(GCI(_BIRD, _lays("Animal", "Egg")))
    weaker3, changed3 = pruner._drop_refuted_conjuncts(GCI(_BIRD, _lays("Animal", "Egg")), oracle3)
    assert changed3 and weaker3 is None


def test_93_repair_with_prune_fillers_keeps_valid_sibling_in_place():
    # H has Bird ⊑ Animal ⊓ ∃lays.(Animal ⊓ Egg); proposal is Bird ⊑ ∃lays.Egg.
    # With prune_fillers=True, repair removes only Animal from the filler, so H directly
    # becomes Bird ⊑ Animal ⊓ ∃lays.Egg and exits STILL_IMPLIED without re-asking or re-learning.
    O = {GCI(_BIRD, _ANIMAL), GCI(_BIRD, _lays("Egg"))}
    bad = GCI(_BIRD, ELConcept(frozenset({"Animal"}), frozenset({("lays", ELConcept(frozenset({"Animal", "Egg"})))})))
    oracle = _BeliefOracle(O, {bad}, {"Animal", "Bird", "Egg"})
    H = Hypothesis({bad}, oracle.h_reasoner)
    proposal = GCI(_BIRD, _lays("Egg"))
    res = HypothesisRepairer(prune_fillers=True).repair_from_proposal(H, proposal, oracle, eq=1)
    assert res.changed and res.exit == RepairExit.STILL_IMPLIED and res.confirmed is None
    assert H.entails(proposal) and not H.entails(GCI(_BIRD, _lays("Animal")))
    assert H.axioms == {GCI(_BIRD, ELConcept(frozenset({"Animal"}), frozenset({("lays", _EGG)})))}


def test_94_reported_refuted_list_is_the_one_at_the_end_of_the_run():
    # With refutations_to_persist above 1 the refuted list can end empty while the repair
    # events refuted statements (they were lifted): the report gives the list as it ended,
    # not every statement the events ever refuted.
    from utils.experiment.reporting import refuted_statements

    refuted_then_lifted = [{"eq": 3, "refuted": ["Bird ⊑ Backbone"]},
                           {"eq": 4, "refuted": [], "notes": [("lifted", "Bird ⊑ Backbone  (refuted 1×)")]}]
    assert refuted_statements([], refuted_then_lifted) == []
    assert refuted_statements(["Bird ⊑ Backbone"], refuted_then_lifted[:1]) == ["Bird ⊑ Backbone"]
    assert refuted_statements(["Bird ⊑ Backbone"], []) == []          # no repair, nothing to report


def test_94_dispute_asks_filler_parts_before_compound():
    # Case A: model mistakenly answers True to the compound Bird ⊑ ∃lays.(Egg ⊓ Meat),
    # but False to Bird ⊑ ∃lays.Meat on its own. Asking filler parts first catches Meat
    # without ever asking the compound, and prune_fillers keeps Bird ⊑ ∃lays.Egg.
    bird = _BIRD
    egg_meat = _lays("Egg", "Meat")
    lays_egg = GCI(bird, _lays("Egg"))
    lays_meat = GCI(bird, _lays("Meat"))
    compound = GCI(bird, egg_meat)
    asked: list[GCI] = []

    class _CompoundAcceptingOracle(_BeliefOracle):
        def _MQ_without_H(self, gci: GCI) -> bool:
            asked.append(gci)
            if gci == compound:
                return True                     # mistakenly confirms the compound
            return super()._MQ_without_H(gci)

    O = {lays_egg}
    oracle_a = _CompoundAcceptingOracle(O, {compound}, signature={"Bird", "Egg", "Meat"})
    H_a = {compound}
    res_a = HypothesisRepairer(prune_fillers=True).repair_from_proposal(
        Hypothesis(H_a, oracle_a.h_reasoner), lays_egg, oracle_a, 1
    )
    assert res_a.changed
    assert oracle_a.refuted == [lays_meat]
    assert compound not in asked                # never needed to ask the compound
    assert H_a == {lays_egg}

    # Case B: every filler part holds individually (Bird ⊑ ∃has_part.Backbone and Wing),
    # yet the compound ∃has_part.(Backbone ⊓ Wing) is false (no part is both). Parts-first
    # confirms both parts, then asks the compound and refutes it.
    has_part = lambda *names: ELConcept(existentials=frozenset({("has_part", ELConcept(frozenset(names)))}))
    hp_bb = GCI(bird, has_part("Backbone"))
    hp_wing = GCI(bird, has_part("Wing"))
    hp_both = GCI(bird, has_part("Backbone", "Wing"))
    asked_b: list[GCI] = []

    class _ComboDenyingOracle(_BeliefOracle):
        def _MQ_without_H(self, gci: GCI) -> bool:
            asked_b.append(gci)
            return gci in (hp_bb, hp_wing)

    oracle_b = _ComboDenyingOracle({hp_bb, hp_wing}, {hp_both}, signature={"Bird", "Backbone", "Wing"})
    H_b = {hp_both}
    res_b = HypothesisRepairer(prune_fillers=True).repair_from_proposal(
        Hypothesis(H_b, oracle_b.h_reasoner), hp_wing, oracle_b, 1
    )
    assert res_b.changed
    assert hp_both in asked_b
    assert oracle_b.refuted == [hp_both]
    assert H_b == set()
