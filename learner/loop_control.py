"""
Operational loop control and round-event handling around Algorithm 1
(everything outside Duarte et al.'s paper): EQ budgets, failed-EQ tolerance,
counterexample reuse, unproductive-CE progress guards, hypothesis-repair hooks,
and ``RoundEvent`` emission.

``learner/el_algorithm.py`` drives the refinement loop through four methods on
``LoopControl``: ``next_counterexample``, ``reuse``, ``record_unnormalisable``,
and ``commit_round``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import Callable, Optional, Sequence, Tuple

from learner.el_types import GCI
from learner.hypothesis import Hypothesis
from learner.oracles.base import EQAnswerKind, Oracle, OracleError, Step, step
from learner.repair import RepairEvent, RepairResult, RepairSpec, Repairer, build_repairer

logger = logging.getLogger(__name__)

CHECK_REASON = "the round-start check: H entailed a refuted statement"


class LoopControl:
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
                    self._stop(
                        EventKind.STOPPED,
                        "counterexample already entailed by H, and no repair changed H",
                        logging.WARNING,
                        "Counterexample %s is already entailed by H; it cannot refine H. "
                        "Stopping after %d iteration(s); H may not be equivalent to O.",
                        counterexample, self.iteration - 1,
                    )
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

    # --- EQ polling, progress guard, and round-event emission --------------------------

    def _poll_eq(self) -> Optional[GCI]:
        """Ask one fresh EQ, enforcing ``max_eqs`` and ``max_failed_eqs``."""
        if self.iteration >= self.settings.max_eqs:
            self._stop(
                EventKind.MAX_EQS, None, logging.WARNING,
                "Reached max_eqs=%d without convergence. H may not yet be equivalent to O.",
                self.settings.max_eqs,
            )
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
            logger.warning(
                "EQ %d gave no usable answer (%s); failed EQ %d of %d allowed in a row, asking again.",
                self.iteration, exc, self.failed_eqs, self.settings.max_failed_eqs,
            )
            self._emit(EventKind.FAILED_EQ, reason=str(exc))
            return None

        if answer.kind is EQAnswerKind.COMPLETE:
            self._stop(
                EventKind.COMPLETE, None, logging.INFO,
                "Oracle confirmed H ≡ O after %d iteration(s).", self.iteration,
            )
            return None

        self.iteration += 1
        self.failed_eqs = 0
        if answer.kind is EQAnswerKind.REPAIRED:
            return self._after_repair(answer.counterexample)

        logger.info("Iteration %d | Counterexample: %s", self.iteration, answer.counterexample)
        return answer.counterexample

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

    def _stop(self, event: EventKind, reason: Optional[str], level: int, msg: str, *args) -> None:
        logger.log(level, msg, *args, stacklevel=2)
        self.ended = self._emit(event, reason=reason)
        self.stopped = True

    def _emit(
        self,
        event: EventKind,
        cex: Optional[GCI] = None,
        added: Optional[GCI] = None,
        reason: Optional[str] = None,
        links: Sequence[GCI] = (),
    ) -> RoundEvent:
        snapshot = RoundEvent(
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
        if self.on_round is not None:
            self.on_round(snapshot)
        return snapshot


def stop_on_oracle_error(
    oracle: Oracle,
    H: set[GCI],
    exc: OracleError,
    on_round: Optional[Callable[[RoundEvent], None]],
) -> RoundEvent:
    """Log an unhandled ``OracleError`` and emit the terminal ``STOPPED`` event."""
    logger.warning(
        "Stopping: the oracle could not give a usable answer (%s). "
        "Returning the %d GCI(s) learned so far; H may not be equivalent to O.",
        exc, len(H),
    )
    ended = RoundEvent(
        eq=oracle.eq_count,
        event=EventKind.STOPPED,
        H=frozenset(H),
        mq_count=oracle.mq_count,
        eq_count=oracle.eq_count,
        reason=str(exc),
    )
    if on_round is not None:
        on_round(ended)
    return ended


# ---------------------------------------------------------------------------
# Configuration, events, and result types
# ---------------------------------------------------------------------------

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
