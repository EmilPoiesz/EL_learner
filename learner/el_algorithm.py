"""
Algorithm 1 of ExactLearner (Duarte et al., see the README): learning an EL
terminology from a teacher.

``learn_el_terminology`` is the entry point; ``_learn`` implements Algorithm 1 in
one linear pass (Phase 1, then the main loop: counterexample, normalisation,
right or left O-essential α, add α to H).

The three subroutines (Lines 4–9: normalisation and the right/left O-essentials)
live in ``learner/essentials.py``; run configuration, round events, and non-paper
session bookkeeping live in ``learner/session.py``; hypothesis repair for
unreliable teachers lives in ``learner/repair.py``.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

from learner.el_types import ELConcept, GCI, minimise_hypothesis as _minimise
from learner.essentials import compute_left_essential, compute_right_essential, normalise_counterexample
from learner.hypothesis import Hypothesis
from learner.oracles.base import Oracle, OracleError, Step, in_step, step
from learner.session import (
    EventKind,
    LearnerSettings,
    LearningResult,
    RoundEvent,
    _LearningSession,
)

logger = logging.getLogger(__name__)

__all__ = [
    "EventKind",
    "LearnerSettings",
    "LearningResult",
    "RoundEvent",
    "learn_el_terminology",
]


def learn_el_terminology(
    oracle: Oracle,
    settings: LearnerSettings = LearnerSettings(),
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
    try:
        ended = _learn(oracle, H, settings, on_round=on_round)
    except OracleError as exc:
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
    assert ended is not None          # every ending sets it: _stop, or the OracleError above
    return LearningResult(H=_minimise(H), ended=ended)


def _learn(
    oracle: Oracle,
    H_axioms: set[GCI],
    settings: LearnerSettings = LearnerSettings(),
    on_round: Optional[Callable[[RoundEvent], None]] = None,
) -> Optional[RoundEvent]:
    """Algorithm 1 (Phase 1 and the refinement loop), mutating *H_axioms* in place so
    what was learned survives an ``OracleError`` (tests also start from a given H)."""
    H = Hypothesis(H_axioms, oracle.h_reasoner)
    session = _LearningSession(oracle, H, settings, on_round=on_round, log=logger)

    # Line 1: Initialise H with every atomic subsumption A ⊑ B entailed by O
    # (when settings.phase1 is off, H starts empty and atomic subsumptions are learned on demand).
    logger.info("=== Phase 1: Enumerating atomic subsumptions ===")
    if settings.phase1:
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
    with session:
        # Line 3: Ask the teacher for a positive counterexample C ⊑ D (not entailed by H)
        while (counterexample := session.next_counterexample()) is not None:

            # Line 4: Normalise so C' or D' is a concept name in Σ_O (Lemma 4)
            normalised = normalise_counterexample(
                counterexample=counterexample,
                signature=oracle.signature,
                MQ=in_step(Step.NORMALISATION, oracle.MQ),
                H_MQ=H.entails,
            )
            if normalised is None:
                session.record_unnormalisable(counterexample)
                continue
            logger.info("  Normalised:  %s", normalised)

            # Lines 5–9: Compute a right O-essential (if C' is atomic) or left O-essential (if D' is atomic)
            C_prime, D_prime = normalised.lhs, normalised.rhs
            links: Optional[list[GCI]] = [] if settings.reuse_counterexamples else None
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
                    saturation=settings.saturation,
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
            session.commit_round(counterexample, alpha, links)

    return session.ended
