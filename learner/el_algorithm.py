"""
Algorithm 1 of ExactLearner (Duarte et al., see the README): learning an EL
terminology from a teacher.

Reading order
-------------
1. Algorithm 1: ``learn_el_terminology`` and ``_learn`` — the full algorithm in
   one linear pass (Phase 1, then the refinement loop: counterexample,
   normalisation, right or left O-essential α, add α to H, return minimised H).
2. Run types & loop control: ``LearnerSettings``, ``LearningResult``,
   ``RoundEvent``, ``EventKind``, and ``_LoopControl`` (EQ budget, failed-EQ
   tolerance, counterexample reuse, progress guards, and event emission).

The three subroutines (Lines 4–9: normalisation and right/left O-essentials) live
in ``learner/essentials.py``; hypothesis repair lives in ``learner/repair.py`` (the
loop hands it the current H at each call and keeps its events).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import Callable, Optional, Sequence, Tuple

from learner.el_types import ELConcept, GCI
from learner.essentials import compute_left_essential, compute_right_essential, normalise_counterexample
from learner.hypothesis import Hypothesis
from learner.oracles.base import EQAnswerKind, Oracle, OracleError
from learner.repair import RepairEvent, RepairResult, RepairSpec, Repairer, build_repairer
from learner.steps import Step, in_step, step

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Algorithm 1: learn_el_terminology and _learn
# ---------------------------------------------------------------------------

def learn_el_terminology(
    oracle: Oracle,
    settings: Optional[LearnerSettings] = None,
    on_round: Optional[Callable[[RoundEvent], None]] = None,
) -> LearningResult:
    """
    Algorithm 1: Learn an EL terminology from an equivalence oracle.

    Line 1      Initialise H with all atomic subsumptions A ⊑ B entailed by O.
    Lines 2–11  While the teacher returns a positive counterexample C ⊑ D:
                  Line 4     Normalise C ⊑ D so one side is atomic (∈ Σ_O ∩ N_C).
                  Lines 5–9  Compute a right O-essential (if C' is atomic) or
                             left O-essential (if D' is atomic) α.
                  Line 10    Add α to H.
    Line 12     Return minimised H.

    An ``OracleError`` stops learning with a warning and returns the H learned so far
    with a ``STOPPED`` final event (unless ``settings.max_failed_eqs`` tolerates it).
    """
    oracle.start_run()
    H: set[GCI] = set()
    repairs: list[RepairEvent] = []
    ended = _learn(oracle, H, settings, on_round=on_round, repairs=repairs, catch_oracle_error=True)
    assert ended is not None          # every ending sets it: _stop, or stop_on_error
    return LearningResult(H=Hypothesis.minimise(H), ended=ended, repairs=tuple(repairs))


def _learn(
    oracle: Oracle,
    H_axioms: set[GCI],
    settings: Optional[LearnerSettings] = None,
    on_round: Optional[Callable[[RoundEvent], None]] = None,
    repairs: Optional[list[RepairEvent]] = None,
    *,
    catch_oracle_error: bool = False,
) -> Optional[RoundEvent]:
    """Algorithm 1 (Phase 1 and the refinement loop), mutating *H_axioms* in place and
    appending the repair step's events to *repairs*.  With *catch_oracle_error* True
    (``learn_el_terminology``), an ``OracleError`` emits a ``STOPPED`` event and returns
    it; otherwise it propagates (used by tests and simulations)."""
    cfg = LearnerSettings() if settings is None else settings
    H = Hypothesis(H_axioms, oracle.h_reasoner)
    loop = _LoopControl(oracle, H, cfg, on_round=on_round, repairs=repairs)

    try:
        # Line 1: Initialise H with every atomic subsumption A ⊑ B entailed by O
        # (when phase1 is off, H starts empty and atomic subsumptions are learned on demand).
        logger.info("=== Phase 1: Enumerating atomic subsumptions ===")
        if cfg.phase1:
            logger.info("  Precomputing all atomic subsumptions in Σ_O × Σ_O")
            sigma = sorted(oracle.signature)
            for a_name in sigma:
                for b_name in sigma:
                    if a_name == b_name:
                        continue  # A ⊑ A is trivially true
                    gci = GCI(lhs=ELConcept({a_name}), rhs=ELConcept({b_name}))
                    with step(Step.PHASE_1):
                        entailed = oracle.MQ(gci)
                    if entailed:
                        logger.debug("  Adding atomic subsumption: %s", gci)
                        H.add(gci)
        else:
            logger.info("  Enumerating atomic subsumptions in Σ_O × Σ_O on demand")
        logger.info("  |H| after atomic init = %d", len(H))

        # Lines 2–11: Iterative refinement loop
        logger.info("=== Phase 2: Iterative refinement ===")
        # Line 3: Ask the teacher for a positive counterexample C ⊑ D (not entailed by H).
        # With repair (not in the paper), taking the next counterexample can also weaken H:
        # the check at the round's start and a repair from a proposal drop or cut axioms of H,
        # which the paper's H never loses (learner/repair.py).
        while (counterexample := loop.next_counterexample()) is not None:

            # Lines 4–10 for this counterexample.  With reuse_counterexamples (not in the
            # paper) they run again, without an EQ, while H still misses it: a round learns
            # one O-essential, which may cover only part of the counterexample (a complex
            # left side, or a decomposition that moved to another name), and EQs are costly.
            while counterexample is not None:

                # Line 4: Normalise so C' or D' is a concept name in Σ_O (Lemma 4)
                normalised = normalise_counterexample(
                    counterexample=counterexample,
                    signature=oracle.signature,
                    MQ=in_step(Step.NORMALISATION, oracle.MQ),
                    H_MQ=H.entails,
                )
                if normalised is None:
                    loop.record_unnormalisable(counterexample)
                    break
                logger.info("  Normalised:  %s", normalised)

                # Lines 5–9: Compute a right O-essential (if C' is atomic) or left O-essential (if D' is atomic)
                C_prime, D_prime = normalised.lhs, normalised.rhs
                links: Optional[list[GCI]] = [] if cfg.reuse_counterexamples else None
                if C_prime.is_atomic_in(oracle.signature):
                    logger.info("  C' is atomic → computing RIGHT O-essential")
                    alpha = compute_right_essential(
                        lhs=C_prime,
                        rhs=D_prime,
                        hypothesis=H.axioms,
                        MQ=oracle.MQ,
                        signature=oracle.signature,
                        H_MQ=H.entails,
                        links=links,
                        saturation=cfg.saturation,
                    )
                elif D_prime.is_atomic_in(oracle.signature):
                    logger.info("  D' is atomic → computing LEFT O-essential")
                    alpha = compute_left_essential(
                        lhs=C_prime,
                        rhs=D_prime,
                        MQ=oracle.MQ,
                        signature=oracle.signature,
                        H_MQ=H.entails,
                    )
                else:
                    raise RuntimeError(
                        f"Normalisation failed: neither side of {normalised!r} is atomic. "
                        "This is a bug in normalise_counterexample."
                    )

                # Line 10: Add α (and any new decomposition links) to H
                extended = loop.commit_round(counterexample, alpha, links)

                # Reuse: the same counterexample again while H misses it, else back to Line 3
                counterexample = loop.reuse(counterexample) if extended and cfg.reuse_counterexamples else None
    except OracleError as exc:
        if not catch_oracle_error:
            raise
        loop.stop_on_error(exc)

    return loop.ended


# ---------------------------------------------------------------------------
# Run configuration, events, and operational loop control (not in the paper)
# ---------------------------------------------------------------------------

CHECK_REASON = "the round-start check: H entailed a refuted statement"


class EventKind(StrEnum):
    """What a ``RoundEvent`` reports: a round's outcome, or how learning ended (a run's
    last event is ``COMPLETE``, ``MAX_EQS`` or ``STOPPED``)."""

    LEARNED = "learned"                 # a round added α (or decomposition links) to H
    REPAIRED = "repaired"               # the repair step changed H (from a proposal; or with reason
                                        # CHECK_REASON, the check at a round's start)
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
    """What ``learn_el_terminology`` returns: the learned terminology, how the run ended,
    and what the repair step did (in a run with repair)."""

    H: set[GCI]          # the learned terminology, minimised (Line 12)
    ended: RoundEvent    # the run's final event: how learning ended (event, reason), counts then
    repairs: tuple[RepairEvent, ...] = ()   # one event per repair step, in order (learner.repair)


@dataclass(frozen=True)
class LearnerSettings:
    """Run configuration for ``learn_el_terminology`` (mirrors ``learner.*`` in config_schema)."""

    max_eqs: int = 50
    phase1: bool = True
    max_failed_eqs: int = 0
    reuse_counterexamples: bool = False   # Lines 4–10 again while H misses the counterexample (not in the paper)
    saturation: str = "paper"
    repair: RepairSpec = False

    def __post_init__(self) -> None:
        if self.max_eqs < 0:
            raise ValueError(f"max_eqs must be at least 0, not {self.max_eqs}")
        if self.max_failed_eqs < 0:
            raise ValueError(f"max_failed_eqs must be at least 0, not {self.max_failed_eqs}")
        if self.saturation not in ("paper", "hierarchy"):
            raise ValueError(f"saturation must be 'paper' or 'hierarchy', not {self.saturation!r}")


class _LoopControl:
    """Operational bookkeeping around Algorithm 1: EQ budget, failed-EQ tolerance,
    counterexample reuse, unproductive-CE progress guards, ``RoundEvent`` emission, and
    the repair step's events.  The repairs themselves are ``self.repairer``'s
    (``learner.repair``), handed the current H and the teacher at each call."""

    def __init__(
        self,
        oracle: Oracle,
        H: Hypothesis,
        settings: LearnerSettings,
        *,
        on_round: Optional[Callable[[RoundEvent], None]],
        repairs: Optional[list[RepairEvent]] = None,
    ) -> None:
        self.oracle = oracle
        self.H = H
        self.settings = settings
        self.repairer: Repairer = build_repairer(settings.repair)
        self.repairs: list[RepairEvent] = repairs if repairs is not None else []   # LearningResult.repairs
        self.on_round = on_round

        self.iteration = 0                                     # EQs asked so far
        self.failed_eqs = 0                                    # EQs in a row without a usable answer
        self.unproductive: Optional[tuple[GCI, int]] = None    # progress guard: the last unproductive
                                                               # counterexample, and H.version then
        self.stopped = False                                   # set when learning ends (_stop)
        self.ended: Optional[RoundEvent] = None                # the final event (_stop)

    def next_counterexample(self) -> Optional[GCI]:
        """Return the next positive counterexample not entailed by H, or None to stop."""
        if self.stopped:
            return None
        while True:
            self._start_round()
            counterexample = self._poll_eq()
            if self.stopped:
                return None
            if counterexample is None:
                continue

            counterexample = self._weaken_counterexample(counterexample)
            if counterexample is None:
                continue

            if self.H.entails(counterexample):
                # The EQ's counterexample already follows from H (a teacher that does not hand
                # such proposals to the repair during its EQ): the same repair, from here.
                result = self._repair(counterexample, self.iteration)
                if not result.changed:
                    self._stop(EventKind.STOPPED, "counterexample already entailed by H, and no repair changed H",
                               logging.WARNING,
                               "Counterexample %s is already entailed by H; it cannot refine H. "
                               "Stopping after %d iteration(s); H may not be equivalent to O.",
                               counterexample, self.iteration - 1)
                    return None
                counterexample = self._after_repair(result.confirmed)
                if counterexample is None:
                    continue

            return counterexample

    def reuse(self, counterexample: GCI) -> Optional[GCI]:
        """*counterexample* once more, for a round without an EQ, while H still misses it
        (``reuse_counterexamples``): after the round-start check, and weakened as a new one
        is; None when H entails it (then the next round asks an EQ)."""
        if self.stopped or self.H.entails(counterexample):
            return None
        self._start_round()
        logger.info("Iteration %d, reused | Counterexample: %s (H still misses it)",
                    self.iteration, counterexample)
        return self._weaken_counterexample(counterexample)

    # --- The repair step's calls (learner.repair), each keeping its event --------------

    def _start_round(self) -> None:
        """Before each round: the repair's check that H entails no refuted statement.  When
        it changes H, a ``REPAIRED`` round event says so (reason ``CHECK_REASON``), as every
        other change to H has one: the last event's H is what a cut-off run is scored on."""
        version = self.H.version
        self._record(self.repairer.check_refuted(self.H, self.oracle, self.iteration))
        if self.H.version != version:
            self._emit(EventKind.REPAIRED, reason=CHECK_REASON)

    def _weaken_counterexample(self, counterexample: GCI) -> Optional[GCI]:
        """*counterexample* without the right-hand conjuncts that imply a refuted statement
        (``weaken_counterexample``); None when nothing is left, or when H entails what is
        left (skipped)."""
        weaker, event = self.repairer.weaken_counterexample(counterexample, self.oracle, self.iteration)
        if event is None:
            return counterexample                            # nothing in it is refuted
        self._record(event)
        if weaker is not None and self.H.entails(weaker):
            logger.info("Counterexample %s already follows from H; skipped.", weaker)
            return None
        return weaker

    def _repair(self, proposal: GCI, eq: int) -> RepairResult:
        """Repair H from *proposal*, which already follows from H (``repair_from_proposal``)."""
        result = self.repairer.repair_from_proposal(self.H, proposal, self.oracle, eq)
        self._record(result.event)
        return result

    def _repair_callback(self, eq: int) -> Optional[Callable[[GCI], RepairResult]]:
        """The callback for EQ number *eq* (``Oracle.EQ``'s *repair*; None in a run without
        repair): the teacher calls it on a proposal of its that already follows from H."""
        if not self.repairer.enabled:
            return None
        return lambda proposal: self._repair(proposal, eq)

    def _after_repair(self, confirmed: Optional[GCI]) -> Optional[GCI]:
        """Finish a repair that changed H: emit ``REPAIRED`` if nothing was confirmed,
        else log and return the confirmed proposal to learn in this round."""
        if confirmed is None:
            self._emit(EventKind.REPAIRED)
            return None
        logger.info("Iteration %d | Counterexample: %s (the proposal the repair confirmed)",
                    self.iteration, confirmed)
        return confirmed

    def _record(self, event: Optional[RepairEvent]) -> None:
        if event is not None:
            self.repairs.append(event)

    # --- The EQ, the end of a round, the progress guard, the round events --------------

    def _poll_eq(self) -> Optional[GCI]:
        """Ask one fresh EQ, enforcing ``max_eqs`` and ``max_failed_eqs``."""
        if self.iteration >= self.settings.max_eqs:
            self._stop(EventKind.MAX_EQS, None, logging.WARNING,
                       "Reached max_eqs=%d without convergence. H may not yet be equivalent to O.",
                       self.settings.max_eqs)
            return None

        # Line 3: the teacher answers the EQ; with repair, a proposal of its that already
        # follows from H goes to the repair during the EQ (the callback).
        try:
            with step(Step.EQ):
                answer = self.oracle.EQ(self.H.axioms, repair=self._repair_callback(self.iteration + 1))
        except OracleError as exc:
            self.iteration += 1
            self.failed_eqs += 1
            if self.failed_eqs > self.settings.max_failed_eqs:
                raise
            logger.warning("EQ %d gave no usable answer (%s); failed EQ %d of %d allowed in a "
                           "row, asking again.", self.iteration, exc, self.failed_eqs,
                           self.settings.max_failed_eqs)
            self._emit(EventKind.FAILED_EQ, reason=str(exc))
            return None

        if answer.kind is EQAnswerKind.COMPLETE:
            self._stop(EventKind.COMPLETE, None, logging.INFO,
                       "Oracle confirmed H ≡ O after %d iteration(s).", self.iteration)
            return None

        self.iteration += 1
        self.failed_eqs = 0
        if answer.kind is EQAnswerKind.REPAIRED:
            return self._after_repair(answer.counterexample)

        logger.info("Iteration %d | Counterexample: %s", self.iteration, answer.counterexample)
        return answer.counterexample

    def record_unnormalisable(self, counterexample: GCI) -> None:
        """Skip a counterexample whose oracle answers contradicted Lemma 4; stop when it comes
        again with H unchanged (the progress guard)."""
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

    def commit_round(self, counterexample: GCI, alpha: GCI, links: Optional[list[GCI]]) -> bool:
        """Add α and any new decomposition links to H, apply the progress guard and emit the
        round event.  Returns whether H was extended (False: an unproductive round)."""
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
            return False

        alpha_added = not self.H.entails(alpha)
        if alpha_added:
            logger.info("  Adding to H: %s", alpha)
            self.H.add(alpha)
        logger.info("  |H| = %d", len(self.H))
        self._emit(EventKind.LEARNED, cex=counterexample, added=alpha if alpha_added else None, links=new_links)
        return True

    def _handle_unproductive(
        self,
        counterexample: GCI,
        *,
        stop_reason: str,
        stop_msg: tuple,
        skip_msg: tuple,
    ) -> None:
        """The progress guard, for a round that taught nothing: stop when the same
        counterexample already did so with H as it is now (H.version), as nothing can
        change; else skip it."""
        seen = (counterexample, self.H.version)
        if seen == self.unproductive:
            self._stop(EventKind.STOPPED, stop_reason, logging.WARNING, *stop_msg)
            return
        logger.warning(*skip_msg)
        self.unproductive = seen

    def stop_on_error(self, exc: OracleError) -> None:
        """Stop learning after an unhandled ``OracleError``, emitting the final ``STOPPED`` event."""
        self._stop(
            EventKind.STOPPED,
            str(exc),
            logging.WARNING,
            "Stopping: the oracle could not give a usable answer (%s). "
            "Returning the %d GCI(s) learned so far; H may not be equivalent to O.",
            exc,
            len(self.H),
        )

    def _stop(self, event: EventKind, reason: Optional[str], level: int, msg: str, *args) -> None:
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
