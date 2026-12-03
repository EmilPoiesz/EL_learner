"""
Algorithm 1 of ExactLearner (Duarte et al., see the README): learning an EL
terminology from a teacher in one linear pass (Phase 1, then the refinement loop:
counterexample, normalisation, right or left O-essential α, add α to H, return
minimised H).

The three subroutines (Lines 4–9: normalisation and right/left O-essentials) live
in ``learner/essentials.py``; operational loop control, settings, and round events
live in ``learner/loop_control.py``; hypothesis repair lives in ``learner/repair.py``.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

from learner.el_types import ELConcept, GCI
from learner.essentials import compute_left_essential, compute_right_essential, normalise_counterexample
from learner.hypothesis import Hypothesis
from learner.loop_control import (
    CHECK_REASON,
    EventKind,
    LearnerSettings,
    LearningResult,
    LoopControl,
    RoundEvent,
    stop_on_oracle_error,
)
from learner.oracles.base import Oracle, OracleError, Step, in_step, step
from learner.repair import RepairEvent

logger = logging.getLogger(__name__)

__all__ = [
    "CHECK_REASON",
    "EventKind",
    "LearnerSettings",
    "LearningResult",
    "RoundEvent",
    "learn_el_terminology",
]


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
    try:
        ended = _learn(oracle, H, settings, on_round=on_round, repairs=repairs)
    except OracleError as exc:
        ended = stop_on_oracle_error(oracle, H, exc, on_round)
    assert ended is not None          # every ending sets it: _stop, or stop_on_oracle_error above
    return LearningResult(H=Hypothesis.minimise(H), ended=ended, repairs=tuple(repairs))


def _learn(
    oracle: Oracle,
    H_axioms: set[GCI],
    settings: Optional[LearnerSettings] = None,
    on_round: Optional[Callable[[RoundEvent], None]] = None,
    repairs: Optional[list[RepairEvent]] = None,
) -> Optional[RoundEvent]:
    """Algorithm 1 (Phase 1 and the refinement loop), mutating *H_axioms* in place and
    appending the repair step's events to *repairs*, so what was learned survives an
    ``OracleError`` (tests and simulations also start from a given H)."""
    cfg = LearnerSettings() if settings is None else settings
    H = Hypothesis(H_axioms, oracle.h_reasoner)
    loop = LoopControl(oracle, H, cfg, on_round=on_round, repairs=repairs)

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

    return loop.ended
