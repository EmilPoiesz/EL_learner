"""
Algorithm 1 of ExactLearner (Duarte et al., see the README): learning an EL
terminology from a teacher.

``learn_el_terminology`` is the entry point.  It runs Phase 1 (Line 1: every
atomic subsumption A ⊑ B that O entails goes into H) and then the main loop
(Lines 2–11): ask the teacher for a counterexample, turn it into an O-essential
α, add α to H.  It returns H (Line 12).

Reading order: ``learn_el_terminology``, then ``_LearningRun``: ``run`` (Phase 1
and the loop), ``next_counterexample`` (Line 3, with what is not in the paper: the
EQ budget, failed EQs, reused counterexamples, the repair step) and
``learn_from`` (Lines 4–10).

The steps that turn a counterexample into α (Lines 4–9: normalisation and the
right and left O-essentials) are in ``learner/essentials.py``; the repair step
for unreliable teachers is in ``learner/repair.py``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import Callable, Optional, Sequence, Tuple

from learner.el_types import ELConcept, GCI, minimise_hypothesis as _minimise
from learner.essentials import compute_left_essential, compute_right_essential, normalise_counterexample
from learner.hypothesis import Hypothesis
from learner.oracles.base import HRepaired, Oracle, OracleError, Step, in_step, step
from learner.repair import RepairSpec, Repairer, build_repairer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Algorithm 1: the entry point
# ---------------------------------------------------------------------------

class EventKind(StrEnum):
    """What a ``RoundEvent`` reports: a round's outcome, or how learning ended (a run's
    last event is ``COMPLETE``, ``MAX_EQS`` or ``STOPPED``).  The values are what
    ``events.jsonl`` shows."""

    LEARNED = "learned"                 # a round added α (or decomposition links) to H
    REPAIRED = "repaired"               # the repair step changed H; the next round asks again
    FAILED_EQ = "failed_eq"             # an EQ gave no usable answer, tolerated (max_failed_eqs)
    COMPLETE = "complete"               # the EQ found H complete: learning ends
    MAX_EQS = "max_eqs"                 # the EQ budget is used up: learning ends
    STOPPED = "stopped"                 # learning ended early, for the event's reason


@dataclass(frozen=True)
class RoundEvent:
    """Snapshot emitted to ``on_round`` after each learning round or terminal event."""
    eq: int
    event: EventKind
    H: frozenset[GCI]
    mq_count: int
    eq_count: int
    counterexample: Optional[GCI] = None
    added: Optional[GCI] = None
    links: Tuple[GCI, ...] = ()
    reason: Optional[str] = None


@dataclass(frozen=True)
class LearningResult:
    """What ``learn_el_terminology`` returns: the learned terminology, and how the run
    ended."""

    H: set[GCI]          # the learned terminology, minimised (Line 12)
    ended: RoundEvent    # the run's final event: how learning ended (event, reason), counts then


@dataclass(frozen=True)
class LearnerSettings:
    """
    How the learner runs: the run configuration's ``learner.*`` section
    (``utils/experiment/config_schema.py``), as ``QuerySettings`` holds ``oracle.*``.

    ``max_eqs``: the EQ budget.  Learning ends after this many EQs (a ``MAX_EQS`` final
    event); reused rounds do not count.

    ``phase1``: Phase 1 (Line 1), an MQ for every ordered pair of concept names, whose
    answers yes go into H.  Off, H starts empty.

    ``max_failed_eqs`` (not in the paper): an EQ that raises ``OracleError`` is
    tolerated this many times in a row (the next round asks again, with H unchanged);
    each failed EQ counts towards ``max_eqs``.

    ``reuse_counterexamples`` (not in the paper) keeps what a counterexample taught.
    (1) When decomposition on the right moves from the left side A to a name A′ of
    the root's label, A ⊑ A′ is added to H too if H lacks it (O ⊨ it is already
    confirmed; Phase 1 would have added it).  (2) After a round that extended H, the
    same counterexample is processed again, without an EQ, as long as H does not
    entail it.  Reused rounds don't count towards ``max_eqs``; an unproductive reused
    round ends reuse and asks an EQ next.

    ``saturation`` (not in the paper): ``"paper"`` tries every name at every node in
    alphabetical order; ``"hierarchy"`` orders root names general first by H's
    subclass hierarchy and skips candidates H shows to be at least as specific as a
    rejected one (``saturate_concept_rhs``).

    ``repair`` (not in the paper): ``False``, ``True`` (the default
    ``HypothesisRepairer``) or a custom ``HypothesisRepairer`` instance: hypothesis
    repair during EQs (see ``learner.repair``).
    """

    max_eqs: int = 50
    phase1: bool = True
    max_failed_eqs: int = 0
    reuse_counterexamples: bool = False
    saturation: str = "paper"
    repair: RepairSpec = False

    def __post_init__(self) -> None:
        if self.max_eqs < 0:
            raise ValueError(f"max_eqs must be at least 0, not {self.max_eqs}")
        if self.max_failed_eqs < 0:
            raise ValueError(f"max_failed_eqs must be at least 0, not {self.max_failed_eqs}")
        if self.saturation not in ("paper", "hierarchy"):
            raise ValueError(f"saturation must be 'paper' or 'hierarchy', not {self.saturation!r}")


def learn_el_terminology(
    oracle: Oracle,
    settings: LearnerSettings = LearnerSettings(),
    on_round: Optional[Callable[[RoundEvent], None]] = None,
) -> LearningResult:
    """
    Algorithm 1: Learn an EL terminology from an equivalence oracle.

    Parameters
    ----------
    oracle : Oracle
        The teacher, asked MQs and EQs.  ``Oracle``'s docstring
        (``learner/oracles/base.py``) lists its whole interface, by who uses it.

    settings : LearnerSettings
        How the learner runs (the EQ budget, Phase 1, what is not in the paper).

    on_round : callable, optional
        Gets each round's ``RoundEvent``, and the final one.

    Returns
    -------
    LearningResult
        ``H``: the learned terminology, minimised (equivalent to O with a sound and
        complete oracle).  ``ended``: the run's final event, which says how learning
        ended (``COMPLETE``, ``MAX_EQS`` or ``STOPPED`` with a reason) and
        gives the counts then; ``on_round`` gets it too.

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
    returned, minimised as usual, with a ``STOPPED`` final event (unless
    ``settings.max_failed_eqs`` tolerates it).
    """
    oracle.start_run()                       # start from scratch (Oracle.start_run)
    H: set[GCI] = set()
    run = _LearningRun(oracle, H, settings, on_round=on_round)
    try:
        run.run()
    except OracleError as exc:
        logger.warning(
            "Stopping: the oracle could not give a usable answer (%s). "
            "Returning the %d GCI(s) learned so far; H may not be equivalent to O.",
            exc, len(H),
        )
        run.ended = RoundEvent(
            eq=oracle.eq_count,
            event=EventKind.STOPPED,
            H=frozenset(H),
            mq_count=oracle.mq_count,
            eq_count=oracle.eq_count,
            reason=str(exc),
        )
        if on_round is not None:
            on_round(run.ended)
    assert run.ended is not None          # every ending sets it: _stop, or the OracleError above
    return LearningResult(H=_minimise(H), ended=run.ended)


def _learn(
    oracle: Oracle,
    H: set[GCI],
    settings: LearnerSettings = LearnerSettings(),
    on_round: Optional[Callable[[RoundEvent], None]] = None,
) -> None:
    """Phase 1 and the refinement loop of ``learn_el_terminology``, starting from *H*
    and adding to it in place (tests and simulations start from a given H), so that
    what was learned survives an ``OracleError``."""
    _LearningRun(oracle, H, settings, on_round=on_round).run()


# ---------------------------------------------------------------------------
# One run: Phase 1 (Line 1) and the main loop (Lines 2–11)
# ---------------------------------------------------------------------------

class _LearningRun:
    """One run of Algorithm 1 on *oracle*, adding to *H*: the run's settings, the
    loop's bookkeeping, and one method per step of the algorithm.

    ``run`` is Phase 1 (``phase1``, Line 1) followed by the main loop: get the next
    counterexample (``next_counterexample``, Line 3) and learn from it
    (``learn_from``, Lines 4–10), until the teacher has none left or learning stops.
    """

    def __init__(
        self,
        oracle: Oracle,
        H: set[GCI],
        settings: LearnerSettings,
        *,
        on_round: Optional[Callable[[RoundEvent], None]],
    ) -> None:
        self.oracle = oracle
        self.H = Hypothesis(H, oracle.h_reasoner)
        self.settings = settings
        self.repairer: Repairer = build_repairer(settings.repair)
        self.on_round = on_round
        # The loop's bookkeeping (not in the paper).
        self.iteration = 0                                     # EQs asked so far
        self.failed_eqs = 0                                    # EQs in a row without a usable answer
        self.pending: Optional[GCI] = None                     # taken again next round, without an EQ
        self.unproductive_counterexample: Optional[GCI] = None  # for the progress guards
        self.stopped = False                                   # set when learning ends (_stop)
        self.ended: Optional[RoundEvent] = None                # the final event (_stop)

    def run(self) -> None:
        """Phase 1, then the main loop until the teacher has no counterexample left
        or learning stops."""
        self.phase1()                                          # Line 1
        logger.info("=== Phase 2: Iterative refinement ===")
        # Bind the repairer to this run's oracle and H (a no-op when repair is off);
        # each EQ gets the repairer's handler (_ask_eq).
        with self.repairer.session(self.oracle, self.H):
            while not self.stopped:                            # Lines 2–11
                counterexample = self.next_counterexample()    # Line 3
                if counterexample is None:
                    break
                self.learn_from(counterexample)                # Lines 4–10

    # ------------------------------------------------------------------
    # Line 1: Initialise H with all atomic subsumptions A ⊑ B entailed by O
    # ------------------------------------------------------------------

    def phase1(self) -> None:
        """Line 1: add to H every atomic subsumption A ⊑ B that O entails (with
        ``settings.phase1`` off, H starts empty instead)."""
        logger.info("=== Phase 1: Enumerating atomic subsumptions ===")
        sigma = sorted(self.oracle.signature)

        if self.settings.phase1:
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
                    with step(Step.PHASE_1):
                        entailed = self.oracle.MQ(gci)
                    if entailed:
                        logger.debug("  Adding atomic subsumption: %s", gci)
                        self.H.add(gci)
        else:
            logger.info("  Enumerating atomic subsumptions in Σ_O × Σ_O on demand")

        logger.info("  |H| after atomic init = %d", len(self.H))

    # ------------------------------------------------------------------
    # Line 3: the next counterexample, and what is not in the paper around it
    # ------------------------------------------------------------------

    def next_counterexample(self) -> Optional[GCI]:
        """Line 3: the next positive counterexample C ⊑ D not entailed by H, or None to stop.

        Encapsulates round-level operational admin outside Algorithm 1 proper:
        start-of-round refutation checks, queued/reused counterexamples, the
        ``max_eqs`` / ``max_failed_eqs`` guards, mid/post-EQ hypothesis
        repair, and filtering refuted conjuncts.
        """
        while True:
            if self.repairer.check_refuted(self.iteration):
                self.unproductive_counterexample = None
            if self.pending is None:
                self.pending = self.repairer.pop_queued()

            # A queued or reused statement may already follow from H when its turn comes
            # (the round before covered it): it is skipped, not a reason to stop.
            skip_if_entailed = self.pending is not None
            if self.pending is not None:
                counterexample, self.pending = self.pending, None
                logger.info("Iteration %d, reused | Counterexample: %s (H still misses it)",
                            self.iteration, counterexample)
            else:
                counterexample = self._poll_eq()
                if self.stopped:
                    return None
                if counterexample is None:
                    continue

            # Drop any right-hand conjuncts that imply a statement refuted during repair.
            weaker = self.repairer.filter_counterexample(counterexample, self.iteration)
            if weaker is None:
                continue
            if weaker != counterexample:
                counterexample, skip_if_entailed = weaker, True

            if skip_if_entailed and self.H.entails(counterexample):
                logger.info("Counterexample %s already follows from H; skipped.", counterexample)
                continue

            # A positive counterexample must not follow from H.  If an oracle returns
            # one directly (without intercepting it mid-EQ), give the repairer a chance
            # to weaken H from it; only stop when H cannot be repaired (or repair is off).
            if self.H.entails(counterexample):
                counterexample = self._repair_entailed_counterexample(counterexample)
                if self.stopped:
                    return None
                if counterexample is None:
                    continue

            return counterexample

    def _poll_eq(self) -> Optional[GCI]:
        """Ask the teacher one fresh EQ, enforcing ``max_eqs`` and ``max_failed_eqs``.
        Returns a counterexample to process, or None when the loop should retry (failed EQ
        or repair) or stop (``self.stopped`` is set)."""
        if self.iteration >= self.settings.max_eqs:
            self._stop(EventKind.MAX_EQS, None, logging.WARNING,
                       "Reached max_eqs=%d without convergence. "
                       "H may not yet be equivalent to O.",
                       self.settings.max_eqs)
            return None
        res = self._ask_eq()
        if res.status == _EQStatus.COMPLETE:
            self._stop(EventKind.COMPLETE, None, logging.INFO,
                       "Oracle confirmed H ≡ O after %d iteration(s).", self.iteration)
            return None
        self.iteration += 1
        if res.status == _EQStatus.FAILED_EQ:
            self.failed_eqs += 1
            if self.failed_eqs > self.settings.max_failed_eqs:
                assert res.error is not None
                raise res.error
            logger.warning("EQ %d gave no usable answer (%s); failed EQ %d of %d allowed in a "
                           "row, asking again.", self.iteration, res.error, self.failed_eqs,
                           self.settings.max_failed_eqs)
            self._emit(EventKind.FAILED_EQ, reason=str(res.error))
            return None
        self.failed_eqs = 0
        if res.h_changed:
            self.unproductive_counterexample = None
        if res.status == _EQStatus.REPAIRED:
            self._emit(EventKind.REPAIRED)
            return None
        assert res.counterexample is not None
        return res.counterexample

    def _repair_entailed_counterexample(self, counterexample: GCI) -> Optional[GCI]:
        """Try to repair H when an oracle directly returned a counterexample that H already
        entails.  Returns a queued replacement counterexample, None to re-poll, or stops."""
        if self.repairer.repair_one(counterexample, self.iteration):
            self.unproductive_counterexample = None
            queued = self.repairer.pop_queued()
            if queued is None:
                self._emit(EventKind.REPAIRED)
                return None
            logger.info("Iteration %d | Counterexample: %s (the proposal the repair confirmed)",
                        self.iteration, queued)
            return queued
        self._stop(EventKind.STOPPED, "counterexample already entailed by H, and no repair changed H",
                   logging.WARNING,
                   "Counterexample %s is already entailed by H; it cannot refine H. "
                   "Stopping after %d iteration(s); H may not be equivalent to O.",
                   counterexample, self.iteration - 1)
        return None

    def _ask_eq(self) -> _EQResult:
        """Ask the oracle for the next EQ (number ``iteration + 1``) and dispatch any
        triggered hypothesis repair."""
        eq_num = self.iteration + 1
        try:
            with step(Step.EQ):   # the EQ's own MQs (e.g. proposal verification check)
                counterexample = self.oracle.EQ(self.H.axioms, repair=self.repairer.handler(eq_num))
        except HRepaired:
            # A proposal repaired H during the EQ.
            queued = self.repairer.pop_queued()
            if queued is None:
                return _EQResult(_EQStatus.REPAIRED, h_changed=True)
            logger.info("Iteration %d | Counterexample: %s (the proposal the repair confirmed)",
                        eq_num, queued)
            return _EQResult(_EQStatus.COUNTEREXAMPLE, counterexample=queued, h_changed=True)
        except OracleError as exc:
            if self.repairer.repair_followed(eq_num):
                # No usable answer, but its proposals repaired H: not a failed EQ, for
                # the oracle either (it would tell the next EQ that this one failed).
                self.oracle.failed_eq_repaired()
                return _EQResult(_EQStatus.REPAIRED, h_changed=True)
            return _EQResult(_EQStatus.FAILED_EQ, error=exc)

        repaired = self.repairer.repair_followed(eq_num)
        if counterexample is None:
            if repaired:
                # "H is complete" was about the H before the repair: go on.
                return _EQResult(_EQStatus.REPAIRED, h_changed=True)
            return _EQResult(_EQStatus.COMPLETE)
        logger.info("Iteration %d | Counterexample: %s", eq_num, counterexample)
        return _EQResult(_EQStatus.COUNTEREXAMPLE, counterexample=counterexample, h_changed=repaired)

    # ------------------------------------------------------------------
    # Lines 4–10: from the counterexample to an O-essential α in H
    # ------------------------------------------------------------------

    def learn_from(self, counterexample: GCI) -> None:
        """Lines 4–10: normalise *counterexample*, compute an O-essential α from it,
        and add α to H."""
        normalised = self._normalise(counterexample)           # Line 4
        if normalised is None:
            return
        alpha, links = self._essential(normalised)             # Lines 5–9
        self._add(counterexample, alpha, links)                # Line 10

    def _normalise(self, counterexample: GCI) -> Optional[GCI]:
        """Line 4: normalise so that C' or D' is in Σ_O ∩ N_C.  None when the oracle's
        answers allow no normalisation: the counterexample is skipped, and the same one
        again with H unchanged stops learning (``stopped``)."""
        normalised = normalise_counterexample(
            counterexample=counterexample,
            signature=self.oracle.signature,
            MQ=in_step(Step.NORMALISATION, self.oracle.MQ),
            H_MQ=self.H.entails,
        )
        # A consistent oracle always allows normalisation (Lemma 4).  None means the
        # oracle's answers contradict each other, as an LLM's can: it accepted the
        # counterexample but rejected every smaller GCI the counterexample implies.
        # The counterexample is skipped, as in the progress guard (_add), and the
        # same counterexample coming back with H unchanged stops learning.
        if normalised is None:
            self._handle_unproductive(
                counterexample,
                stop_reason="counterexample again cannot be normalised (inconsistent answers)",
                stop_msg=(
                    "Counterexample %s again cannot be normalised: the oracle's answers "
                    "are inconsistent (see the previous warning), so no progress is "
                    "possible. Stopping after %d iteration(s); H may not be equivalent to O.",
                    counterexample, self.iteration,
                ),
                skip_msg=(
                    "Counterexample %s cannot be normalised (Lemma 4): the oracle accepted it "
                    "but rejected every smaller GCI with a concept name on one side that it "
                    "implies. A consistent oracle (a reasoner) always admits one, so the "
                    "oracle's answers contradict each other, as an LLM's can. Skipped.",
                    counterexample,
                ),
            )
            return None
        logger.info("  Normalised:  %s", normalised)
        return normalised

    def _essential(self, normalised: GCI) -> tuple[GCI, Optional[list[GCI]]]:
        """Lines 5–9: a right O-essential α when C' is a concept name, else a left one.
        Also returns the links decomposition found (``reuse_counterexamples``, else None)."""
        C_prime = normalised.lhs
        D_prime = normalised.rhs
        # With reuse_counterexamples: A ⊑ A′ for each move of decomposition at
        # the root from A to A′ (compute_right_essential), added to H in _add.
        links: Optional[list[GCI]] = [] if self.settings.reuse_counterexamples else None

        # Determine whether C' or D' is atomic (∈ Σ_O ∩ N_C)
        C_prime_is_atomic = C_prime.is_atomic_in(self.oracle.signature)
        D_prime_is_atomic = D_prime.is_atomic_in(self.oracle.signature)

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
                hypothesis=self.H.axioms,
                MQ=self.oracle.MQ,
                signature=self.oracle.signature,
                H_MQ=self.H.entails,
                links=links,
                saturation=self.settings.saturation,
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
                MQ=self.oracle.MQ,
                signature=self.oracle.signature,
                H_MQ=self.H.entails,
            )
        return alpha, links

    def _add(self, counterexample: GCI, alpha: GCI, links: Optional[list[GCI]]) -> None:
        """Line 10: add α, and the new decomposition links, to H, unless the progress
        guard finds the round teaches H nothing; with ``reuse_counterexamples``, keep a
        counterexample H still misses for the next round."""
        # Progress guard: with a sound and complete oracle α is never entailed by
        # H (Lemmas 5 and 6), but an inconsistent oracle (an LLM) can lead here.
        # Adding α would change nothing, so it is skipped.  A sampling oracle can
        # then propose a different counterexample; a deterministic oracle that
        # answers the same H with the same counterexample would loop, so a second
        # unproductive round on the same counterexample with H unchanged stops learning.
        # Not in the paper: the links decomposition confirmed on the way.  Without
        # Phase 1 H may lack A ⊑ A′, and then α (about A′) alone does not give H
        # the counterexample back.  A new link counts as progress.
        new_links = []
        for link in links or ():
            if not self.H.entails(link):
                logger.info("  Adding to H (link from decomposition): %s", link)
                self.H.add(link)
                new_links.append(link)

        if self.H.entails(alpha) and not new_links:
            self._handle_unproductive(
                counterexample,
                stop_reason="counterexample again yields an O-essential H already entails",
                stop_msg=(
                    "Counterexample %s again yields O-essential %s, already entailed "
                    "by H; no progress is possible. Stopping after %d iteration(s); "
                    "H may not be equivalent to O.",
                    counterexample, alpha, self.iteration,
                ),
                skip_msg=(
                    "O-essential %s (from counterexample %s) is already entailed by H; skipped.",
                    alpha, counterexample,
                ),
            )
            return
        self.unproductive_counterexample = None

        # Line 10: Add the essential GCI to H (H may already entail it when only new
        # links made this round productive; then only the links were added).
        alpha_added = not self.H.entails(alpha)
        if alpha_added:
            logger.info("  Adding to H: %s", alpha)
            self.H.add(alpha)
        logger.info("  |H| = %d", len(self.H))
        self._emit(EventKind.LEARNED, cex=counterexample, added=alpha if alpha_added else None, links=new_links)

        # Not in the paper: the counterexample may hold more than α (e.g. α came
        # from a zoom into a subtree).  While H misses it, it is still a positive
        # counterexample, so the next round takes it again instead of an EQ.
        if self.settings.reuse_counterexamples and not self.H.entails(counterexample):
            self.pending = counterexample

    # ------------------------------------------------------------------
    # Events, and how learning ends
    # ------------------------------------------------------------------

    def _handle_unproductive(
        self,
        counterexample: GCI,
        *,
        stop_reason: str,
        stop_msg: tuple,
        skip_msg: tuple,
    ) -> None:
        """Skip an unproductive counterexample on the first occurrence; stop if the exact
        same counterexample comes back while H is unchanged."""
        if counterexample == self.unproductive_counterexample:
            self._stop(EventKind.STOPPED, stop_reason, logging.WARNING, *stop_msg)
            return
        logger.warning(*skip_msg)
        self.unproductive_counterexample = counterexample

    def _stop(self, event: EventKind, reason: Optional[str], level: int, msg: str, *args) -> None:
        """End learning: log *msg* (at *level*, as from the caller's line), emit the run's
        final *event* with *reason*, and stop the loop.  Every ending inside the run comes
        here; an ``OracleError`` ends it in ``learn_el_terminology``."""
        logger.log(level, msg, *args, stacklevel=2)
        self.ended = self._event(event, reason=reason)
        if self.on_round is not None:
            self.on_round(self.ended)
        self.stopped = True

    def _emit(
        self,
        event: EventKind,
        cex: Optional[GCI] = None,
        added: Optional[GCI] = None,
        reason: Optional[str] = None,
        links: Sequence[GCI] = (),
    ) -> None:
        if self.on_round is not None:
            self.on_round(self._event(event, cex, added, reason, links))

    def _event(
        self,
        event: EventKind,
        cex: Optional[GCI] = None,
        added: Optional[GCI] = None,
        reason: Optional[str] = None,
        links: Sequence[GCI] = (),
    ) -> RoundEvent:
        return RoundEvent(
            eq=self.iteration,
            event=event,
            H=frozenset(self.H.axioms),
            mq_count=self.oracle.mq_count,
            eq_count=self.oracle.eq_count,
            counterexample=cex,
            added=added,
            links=tuple(links),
            reason=reason,
        )


class _EQStatus(StrEnum):
    """How one EQ came back to the loop (``_LearningRun._ask_eq``)."""

    COUNTEREXAMPLE = "counterexample"   # a counterexample to learn from (or a confirmed proposal)
    REPAIRED = "repaired"               # the repair step changed H instead
    COMPLETE = "complete"               # H is complete
    FAILED_EQ = "failed_eq"             # no usable answer


@dataclass(frozen=True)
class _EQResult:
    """Outcome of one EQ attempt (including any mid-EQ or post-EQ hypothesis repair)."""
    status: _EQStatus
    counterexample: Optional[GCI] = None
    h_changed: bool = False
    error: Optional[OracleError] = None
