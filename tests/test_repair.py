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
75  learn_el_terminology    — the oracle records proposals that follow from H only in a run with repair
76  learn_el_terminology    — a custom HypothesisRepairer subclass plugs into learning and reporting without touching the loop
77  learn_el_terminology    — an H-entailed counterexample returned directly from EQ triggers repair when repair=True
"""

from __future__ import annotations

import pytest

from learner.el_algorithm import LearnerSettings, learn_el_terminology
from learner.el_types import (
    ELConcept,
    GCI,
    conjoin,
    gci_implies,
    rhs_conjuncts,
)
from learner.oracles.base import HRepaired, Oracle, OracleError
from learner.repair import HypothesisRepairer, RepairExit

from el_helpers import (
    A,
    StructuralReasoner,
    bound_repairer,
    entails,
)


class _BeliefOracle(Oracle):
    """A teacher with one wrong belief: its MQs answer as O ∪ {the wrong belief}; asked
    on its own (direct_MQ) it answers from O; at an EQ it first proposes the correct core of a wrong H axiom (which follows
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
                self.followed_from_H.append(alpha)
        for gci in sorted(self.O, key=str):
            if not entails(H, gci):
                return gci
        return None

    @property
    def h_reasoner(self):
        return self._h


_BIRD, _ANIMAL, _BACKBONE, _EGG = (ELConcept(frozenset({n})) for n in ("Bird", "Animal", "Backbone", "Egg"))


def test_56_repair_refutes_the_denied_part_and_weakens_H():
    O = {GCI(_BIRD, _ANIMAL)}
    oracle = _BeliefOracle(O, {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird"})
    H = {GCI(_BIRD, ELConcept(frozenset({"Animal", "Backbone"})))}
    oracle.followed_from_H = [GCI(_BIRD, _ANIMAL)]
    queue = []
    assert bound_repairer(oracle, H, queue).repair_followed(1)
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
    bound_repairer(oracle, H, queue).repair_followed(1)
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
    oracle.followed_from_H = [GCI(_BIRD, ELConcept())]   # Bird ⊑ ⊤
    asked = oracle.mq_count
    assert not bound_repairer(oracle, H, []).repair_followed(1)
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
                self.followed_from_H.append(GCI(_BIRD, _ANIMAL))
                raise OracleError("no usable counterexample in 10 attempts")
            return super()._EQ(H)

        def failed_eq_repaired(self):
            self.rescued += 1

    O = {GCI(_BIRD, _ANIMAL), GCI(_BIRD, _EGG)}
    oracle = FailsOnce(O, {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird", "Egg"})
    H = learn_el_terminology(oracle, LearnerSettings(max_eqs=10, phase1=False, repair=True)).H
    assert oracle.rescued == 1
    assert GCI(_BIRD, _BACKBONE) in oracle.refuted
    assert all(entails(H, ax) for ax in O) and not entails(H, GCI(_BIRD, _BACKBONE))


def test_61_round_cap_reported():
    # H entails the refuted A ⊑ C through A ⊑ B and B ⊑ C, which weaken alone cannot see.
    # With no rounds left, the outcome must not read "repaired".
    A, B_, C_ = (ELConcept(frozenset({n})) for n in "ABC")
    oracle = _BeliefOracle({GCI(A, B_)}, set(), {"A", "B", "C"})
    oracle.refuted = [GCI(A, C_)]
    H = {GCI(A, B_), GCI(B_, C_)}
    bound_repairer(oracle, H, repairer=HypothesisRepairer(enforce_rounds=0)).check_refuted(1)
    event = oracle.repair_log[-1]
    assert event["outcome"] == "H still entails a refuted statement"
    assert event["still_entailed"] == [str(GCI(A, C_))]
    # with rounds: B ⊑ C is denied and dropped
    bound_repairer(oracle, H, repairer=HypothesisRepairer(enforce_rounds=20)).check_refuted(2)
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
            self.followed_from_H.append(GCI(_BIRD, _lays("Egg")))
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
    from learner.el_algorithm import LearnerSettings, _learn
    _learn(oracle, H, LearnerSettings(max_eqs=20, phase1=False, repair=True))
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
                self.followed_from_H.append(GCI(A, D_))
            if n in (3, 4):
                return GCI(A, B_)
            return GCI(A, E_) if not entails(H, GCI(A, E_)) else None

    # An unproductive round for A ⊑ B: its essential is A ⊑ C, which H already has.
    monkeypatch.setattr(el_algorithm, "compute_right_essential",
                        lambda **kw: GCI(A, kw["rhs"]) if kw["rhs"] != B_ else GCI(A, C_))
    oracle = Fake({GCI(A, B_), GCI(A, C_), GCI(A, E_)}, {GCI(A, D_)}, {"A", "B", "C", "D", "E"})
    H = learn_el_terminology(oracle, LearnerSettings(max_eqs=10, phase1=False, repair=True)).H
    assert oracle.eq_count >= 5 and entails(H, GCI(A, E_))
    assert GCI(A, D_) in oracle.refuted


def test_64_refuted_part_of_counterexample_never_enters_h():
    # EQ 1: the proposal Bird ⊑ ∃lays.Egg makes the repair refute Bird ⊑ ∃lays.Animal; the
    # same EQ's counterexample, checked before that, holds ∃lays.(Animal ⊓ Egg).
    flies_bad = ELConcept(frozenset({"Flies"}), frozenset({("lays", ELConcept(frozenset({"Animal", "Egg"})))}))
    O = {GCI(_BIRD, ELConcept(frozenset({"Flies"}), frozenset({("lays", _EGG)})))}
    oracle = _ProposesOnce(GCI(_BIRD, flies_bad), O, {GCI(_BIRD, _lays("Animal", "Egg"))},
                     {"Animal", "Bird", "Egg", "Flies"})
    H = {GCI(_BIRD, _lays("Animal", "Egg"))}
    from learner.el_algorithm import LearnerSettings, _learn
    _learn(oracle, H, LearnerSettings(max_eqs=20, phase1=False, repair=True))
    refuted = GCI(_BIRD, _lays("Animal"))
    assert refuted in oracle.refuted
    assert not any(gci_implies(g, refuted) for g in oracle.h_reasoner.added)   # never added, not even for a round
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
            self.hook_seen.append(self.repairing)
            if self.eq_count == 2:
                self.followed_from_H.append(GCI(_BIRD, _ANIMAL))
                repair = self.repair_now()
                if repair is not None and repair.changed:
                    self.ended_early += 1
                    raise HRepaired()
            for gci in sorted(self.O, key=str):
                if not entails(H, gci):
                    return gci
            return None

    O = {GCI(_BIRD, _ANIMAL), GCI(_BIRD, _EGG)}
    oracle = Proposes(O, {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird", "Egg"})
    H = learn_el_terminology(oracle, LearnerSettings(max_eqs=10, phase1=False, repair=True)).H
    assert all(entails(H, ax) for ax in O) and not entails(H, GCI(_BIRD, _BACKBONE))
    assert GCI(_BIRD, _BACKBONE) in oracle.refuted
    assert oracle.ended_early == 1
    assert set(oracle.hook_seen) == {True}
    assert [ev["exit"] for ev in oracle.repair_log] == [RepairExit.STILL_IMPLIED]
    assert not oracle.repairing                         # the handler comes with each EQ only


def test_68_repair_learns_the_confirmed_proposal_at_once(caplog):
    # H holds the wrong Bird ⊑ ∃lays.(Animal ⊓ Egg).  EQ 1 proposes its correct core,
    # Bird ⊑ ∃lays.Egg; the repair refutes Bird ⊑ ∃lays.Animal, which drops the whole
    # filler, and confirms the proposal.  It is EQ 1's counterexample: learned in the same
    # round, not queued for a round of its own.  EQ 2 then finds H complete.
    import logging
    from learner.el_algorithm import LearnerSettings, _learn
    alpha = GCI(_BIRD, _lays("Egg"))

    class AtOnce(_BeliefOracle):
        def _EQ(self, H):
            if entails(H, alpha) and not entails(self.O, next(iter(H))):
                self.followed_from_H.append(alpha)
                repair = self.repair_now()
                if repair is not None and repair.changed:
                    raise HRepaired()
            for gci in sorted(self.O, key=str):
                if not entails(H, gci):
                    return gci
            return None

    oracle = AtOnce({alpha}, set(), {"Animal", "Bird", "Egg"})
    H = {GCI(_BIRD, _lays("Animal", "Egg"))}
    with caplog.at_level(logging.INFO, logger="learner.el_algorithm"):
        _learn(oracle, H, LearnerSettings(max_eqs=10, phase1=False, repair=True))
    assert entails(H, alpha) and not entails(H, GCI(_BIRD, _lays("Animal")))
    assert oracle.eq_count == 2
    assert "(the proposal the repair confirmed)" in caplog.text
    assert "reused" not in caplog.text                                  # never through the queue
    assert [ev.get("queued") for ev in oracle.repair_log] == [True]
    assert [ev["exit"] for ev in oracle.repair_log] == [RepairExit.CONFIRMED]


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
    assert bound_repairer(oracle, H, queue).repair_followed(1)
    assert queue == [] and oracle.repair_log[-1]["exit"] == RepairExit.DENIED
    # Every part confirmed: nothing refuted, H unchanged.
    oracle = _BeliefOracle({alpha}, set(), {"Animal", "Bird", "Egg"})
    H = {alpha}
    oracle.followed_from_H = [alpha]
    assert not bound_repairer(oracle, H, []).repair_followed(1)
    assert oracle.repair_log[-1]["exit"] == RepairExit.UNCHANGED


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
    assert bound_repairer(o, H, queue).repair_followed(1)
    assert queue == [a1, a2]
    assert [e["proposal"] for e in o.repair_log] == [str(a1), str(a2)]
    assert o.repair_log[1]["queued"] is True and o.repair_log[1]["exit"] == RepairExit.CONFIRMED


def test_73_second_run_on_the_same_oracle_starts_from_scratch():
    # Run 1 with repair refutes the wrong belief Bird ⊑ Backbone.  Run 2 on the same
    # oracle, without repair, must go as on a fresh oracle: the teacher is asked again
    # (and, believing it, says yes), with no repair log or counts carried over.
    O = {GCI(_BIRD, _ANIMAL)}
    wrong = {GCI(_BIRD, _BACKBONE)}
    sig = {"Animal", "Backbone", "Bird"}
    oracle = _BeliefOracle(O, wrong, sig)
    learn_el_terminology(oracle, LearnerSettings(max_eqs=10, phase1=False, repair=True))
    assert GCI(_BIRD, _BACKBONE) in oracle.refuted and oracle.repair_log

    H2 = learn_el_terminology(oracle, LearnerSettings(max_eqs=10, phase1=False)).H
    fresh = _BeliefOracle(O, wrong, sig)
    H_fresh = learn_el_terminology(fresh, LearnerSettings(max_eqs=10, phase1=False)).H
    assert H2 == H_fresh and entails(H2, GCI(_BIRD, _BACKBONE))
    assert (oracle.mq_count, oracle.eq_count) == (fresh.mq_count, fresh.eq_count)
    assert oracle.refuted == [] and oracle.repair_log == []


@pytest.mark.parametrize("repair", [False, True])
def test_75_collect_followed_from_H_only_with_repair(repair):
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

        def is_denied(self, q, event):
            denied = super().is_denied(q, event)
            self.checked.append((q, denied))
            if denied:
                event.setdefault("notes", []).append(("policy", f"denied {q}"))
            return denied

    O = {GCI(_BIRD, _ANIMAL), GCI(_BIRD, _lays("Egg"))}
    oracle = _BeliefOracle(O, {GCI(_BIRD, _BACKBONE)}, {"Animal", "Backbone", "Bird", "Egg"})
    repairer = AnnotatedRepairer()
    H = learn_el_terminology(oracle, LearnerSettings(max_eqs=10, phase1=False, repair=repairer)).H
    assert all(entails(H, ax) for ax in O) and not entails(H, GCI(_BIRD, _BACKBONE))
    assert (GCI(_BIRD, _BACKBONE), True) in repairer.checked
    assert not oracle.repairing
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
    from learner.el_algorithm import LearnerSettings, _learn
    _learn(oracle, H, LearnerSettings(max_eqs=10, phase1=False, repair=True))
    assert entails(H, alpha) and not entails(H, GCI(_BIRD, _lays("Animal")))
    assert GCI(_BIRD, _lays("Animal")) in oracle.refuted
    assert oracle.eq_count == 2                   # EQ 1 repaired + learned α; EQ 2 complete


def test_78_repairer_session_detaches_on_exit():
    from learner.hypothesis import Hypothesis
    from learner.repair import HypothesisRepairer

    oracle = _BeliefOracle(set(), set(), {"A", "B"})
    H = Hypothesis(set(), oracle.h_reasoner)
    repairer = HypothesisRepairer()

    with repairer.session(oracle, H):
        assert repairer.oracle is oracle and repairer.H is H
        repairer.queue.append(GCI(_BIRD, _ANIMAL))
    assert repairer.oracle is None and repairer.H is None and repairer.queue == []

    with pytest.raises(RuntimeError, match="boom"):
        with repairer.session(oracle, H):
            repairer.queue.append(GCI(_BIRD, _ANIMAL))
            raise RuntimeError("boom")
    assert repairer.oracle is None and repairer.H is None and repairer.queue == []
