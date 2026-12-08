"""
Algorithm 1 of ExactLearner (Duarte et al., see the README): learning an EL
terminology from a teacher in one linear pass (Phase 1, then the refinement loop:
counterexample, normalisation, right or left O-essential α, add α to H, return
minimised H), together with its public configuration (``LearnerSettings``) and
return type (``LearningResult``).

The three subroutines (Lines 4–9: normalisation and right/left O-essentials) live
in ``learner/el_o_essentials.py``; operational loop control and round events live in
``learner/learning_loop_controller.py``; hypothesis repair lives in ``learner/repair.py``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

from learner.el_types import ELConcept, GCI
from learner.el_o_essentials import compute_left_essential, compute_right_essential, normalise_counterexample
from learner.hypothesis import Hypothesis
from learner.learning_loop_controller import (
    EventKind,
    LearningLoopController,
    RoundEvent,
)
from learner.oracles.base import Oracle, OracleError, Step, in_step, step
from learner.repair import RepairEvent, RepairSpec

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
    settings: Optional[LearnerSettings] = None,
    on_round: Optional[Callable[[RoundEvent], None]] = None,
    *,
    initial_H: Optional[Iterable[GCI]] = None,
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
    Pass *initial_H* to start from an existing hypothesis (preserving any pre-seeded
    oracle state rather than calling ``oracle.start_run()``).
    """
    if initial_H is None:
        oracle.start_run()
    cfg = LearnerSettings() if settings is None else settings
    H = Hypothesis(set(initial_H) if initial_H is not None else set(), oracle.h_reasoner)
    loop = LearningLoopController(oracle, H, cfg, on_round=on_round)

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
        # a repair from a proposal drops or cuts axioms of H, which the paper's H never loses
        # (learner/repair.py).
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

                # Reuse: the same counterexample again while H misses it, else back to Line 3.
                # Measured 2026-12-03 (no Phase 1, hierarchy saturation): with a reasoner as the
                # teacher it saved 29 of 857 EQs (3.4%; 7 ontologies × 5 seeds) and never cost one;
                # with an LLM teacher it fired once in 432 rounds, since nearly all of an LLM's
                # counterexamples have a concept name on the left, which one round covers.
                counterexample = loop.reuse(counterexample) if extended and cfg.reuse_counterexamples else None
    except OracleError as exc:
        loop.stop_on_error(exc)

    assert loop.ended is not None          # every ending sets it: _stop, or stop_on_error above
    return LearningResult(H=Hypothesis.minimise(H.axioms), ended=loop.ended, repairs=tuple(loop.repairs))


# ---------------------------------------------------------------------------
# Public configuration and return type for learn_el_terminology
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LearnerSettings:
    """Configuration for ``learn_el_terminology`` (mirrors ``learner.*`` in config_schema)."""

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


@dataclass(frozen=True)
class LearningResult:
    """What ``learn_el_terminology`` returns: the learned terminology, how the run ended,
    and what the repair step did (in a run with repair)."""

    H: set[GCI]          # the learned terminology, minimised (Line 12)
    ended: RoundEvent    # the run's final event: how learning ended (event, reason), counts then
    repairs: tuple[RepairEvent, ...] = ()   # one event per repair step, in order (learner.repair)
