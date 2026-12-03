"""
Run configuration, round events, and operational session management around Algorithm 1
(everything not in Duarte et al.'s paper: EQ budget, failed-EQ tolerance, hypothesis
repair hooks, counterexample reuse, progress guards, and event emission).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import Callable, Optional, Sequence, Tuple

from learner.el_types import GCI
from learner.hypothesis import Hypothesis
from learner.oracles.base import HRepaired, Oracle, OracleError, Step, step
from learner.repair import RepairSpec, Repairer, build_repairer

logger = logging.getLogger(__name__)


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


class _LearningSession:
    """Manages everything around Algorithm 1 that is not in the paper:
    EQ budget (``max_eqs``), failed-EQ tolerance (``max_failed_eqs``),
    hypothesis repair hooks, counterexample reuse queue, unproductive-CE
    progress guards, and ``RoundEvent`` emission."""

    def __init__(
        self,
        oracle: Oracle,
        H: Hypothesis,
        settings: LearnerSettings,
        *,
        on_round: Optional[Callable[[RoundEvent], None]],
        log: logging.Logger = logger,
    ) -> None:
        self.oracle = oracle
        self.H = H
        self.settings = settings
        self.repairer: Repairer = build_repairer(settings.repair)
        self.on_round = on_round
        self._log = log
        self._repair_ctx = None

        self.iteration = 0                                     # EQs asked so far
        self.failed_eqs = 0                                    # EQs in a row without a usable answer
        self.pending: Optional[GCI] = None                     # taken again next round, without an EQ
        self.unproductive_counterexample: Optional[GCI] = None  # for the progress guards
        self.stopped = False                                   # set when learning ends (_stop)
        self.ended: Optional[RoundEvent] = None                # the final event (_stop)

    def __enter__(self) -> "_LearningSession":
        self._repair_ctx = self.repairer.session(self.oracle, self.H)
        self._repair_ctx.__enter__()
        return self

    def __exit__(self, *exc_info) -> None:
        if self._repair_ctx is not None:
            self._repair_ctx.__exit__(*exc_info)
            self._repair_ctx = None

    # ------------------------------------------------------------------
    # Line 3 support: obtain the next positive counterexample C ⊑ D
    # ------------------------------------------------------------------

    def next_counterexample(self) -> Optional[GCI]:
        """Return the next positive counterexample not entailed by H, or None to stop."""
        if self.stopped:
            return None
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
                self._log.info("Iteration %d, reused | Counterexample: %s (H still misses it)",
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
                self._log.info("Counterexample %s already follows from H; skipped.", counterexample)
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
            self._log.warning("EQ %d gave no usable answer (%s); failed EQ %d of %d allowed in a "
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
            self._log.info("Iteration %d | Counterexample: %s (the proposal the repair confirmed)",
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
            self._log.info("Iteration %d | Counterexample: %s (the proposal the repair confirmed)",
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
        self._log.info("Iteration %d | Counterexample: %s", eq_num, counterexample)
        return _EQResult(_EQStatus.COUNTEREXAMPLE, counterexample=counterexample, h_changed=repaired)

    # ------------------------------------------------------------------
    # Line 4 / Line 10 support: progress guards, H updates, reuse, events
    # ------------------------------------------------------------------

    def record_unnormalisable(self, counterexample: GCI) -> None:
        """Skip a counterexample whose oracle answers contradicted Lemma 4; stop if the
        exact same counterexample returns while H is unchanged."""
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

    def commit_round(self, counterexample: GCI, alpha: GCI, links: Optional[list[GCI]]) -> None:
        """Add α and any new decomposition links to H, apply the progress guard, emit the
        round event, and schedule counterexample reuse when enabled."""
        new_links = []
        for link in links or ():
            if not self.H.entails(link):
                self._log.info("  Adding to H (link from decomposition): %s", link)
                self.H.add(link)
                new_links.append(link)

        # Progress guard: with a sound and complete oracle α is never entailed by H
        # (Lemmas 5 and 6), but an inconsistent oracle (an LLM) can lead here.  Skip on
        # the first occurrence; stop if the same counterexample returns with H unchanged.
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

        alpha_added = not self.H.entails(alpha)
        if alpha_added:
            self._log.info("  Adding to H: %s", alpha)
            self.H.add(alpha)
        self._log.info("  |H| = %d", len(self.H))
        self._emit(EventKind.LEARNED, cex=counterexample, added=alpha if alpha_added else None, links=new_links)

        # If H still misses the counterexample (e.g. α came from a subtree zoom), keep
        # processing it on the next round without spending another EQ.
        if self.settings.reuse_counterexamples and not self.H.entails(counterexample):
            self.pending = counterexample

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
        self._log.warning(*skip_msg)
        self.unproductive_counterexample = counterexample

    def _stop(self, event: EventKind, reason: Optional[str], level: int, msg: str, *args) -> None:
        """End learning: log *msg* (at *level*, as from the caller's line), emit the run's
        final *event* with *reason*, and stop the loop.  Every ending inside the run comes
        here; an ``OracleError`` ends it in ``learn_el_terminology``."""
        self._log.log(level, msg, *args, stacklevel=2)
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
    """How one EQ came back to the loop (``_LearningSession._ask_eq``)."""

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
