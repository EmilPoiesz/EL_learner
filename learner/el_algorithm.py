"""
Algorithm 1 of ExactLearner (Duarte et al., see the README): learning an EL
terminology from a teacher.

``learn_el_terminology`` is the entry point.  It runs Phase 1 (Line 1: every
atomic subsumption A ⊑ B that O entails goes into H) and then the main loop
(Lines 2–11): ask the teacher for a counterexample, turn it into an O-essential
α, add α to H.  It returns H (Line 12).

Reading order: ``learn_el_terminology``, then ``_learn`` (Phase 1 and the loop),
then ``_obtain_counterexample`` and ``_ask_eq`` (Line 3, with what is not in the
paper: the EQ budget, failed EQs, reused counterexamples, the repair step).

The steps that turn a counterexample into α (Lines 4–9: normalisation and the
right and left O-essentials) are in ``learner/essentials.py``; the repair step
for unreliable teachers is in ``learner/repair.py``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

from learner.el_types import ELConcept, GCI, minimise_hypothesis as _minimise
from learner.essentials import compute_left_essential, compute_right_essential, normalise_counterexample
from learner.oracles.base import HRepaired, Oracle, OracleError, _in_step, step
from learner.repair import RepairSpec, Repairer, build_repairer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Algorithm 1: Phase 1 (Line 1) and the main loop (Lines 2–12)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RoundEvent:
    """Snapshot emitted to ``on_round`` after each learning round or terminal event."""
    eq: int
    event: str
    H: frozenset[GCI]
    mq_count: int
    eq_count: int
    counterexample: Optional[GCI] = None
    added: Optional[GCI] = None
    links: Tuple[GCI, ...] = ()
    reason: Optional[str] = None


def learn_el_terminology(
    oracle: Oracle,
    max_iterations: int = 1000,
    precomputation: bool = True,
    max_failed_eqs: int = 0,
    reuse_counterexamples: bool = False,
    saturation: str = "paper",
    repair: RepairSpec = False,
    on_round: Optional[Callable[[RoundEvent], None]] = None,
) -> set[GCI]:
    """
    Algorithm 1: Learn an EL terminology from an equivalence oracle.

    Parameters
    ----------
    oracle : Oracle
        The teacher.  Must implement:
          - oracle.signature     → set[str]              (Σ_O, the atomic concept names)
          - oracle.MQ(gci)       → bool                  (membership query against O)
          - oracle.EQ(H)         → GCI | None            (equivalence query)
          - oracle.make_H_MQ(H)  → Callable[[GCI], bool] (membership query against H)
          - oracle.on_H_add(gci) → None                  (called after each GCI is added to H)

    max_iterations : int
        Safety cap to prevent infinite loops during development/debugging.

    Returns
    -------
    H : set[GCI]
        A terminology equivalent to O (O ≡ H).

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
    returned, minimised as usual.  ``max_failed_eqs``: an EQ that raises it is
    tolerated this many times in a row (the next iteration asks again, with H
    unchanged); each failed EQ counts towards ``max_iterations``.

    ``reuse_counterexamples`` (not in the paper) keeps what a counterexample
    taught.  (1) When decomposition on the right moves from the left side A to
    a name A′ of the root's label, A ⊑ A′ is added to H too if H lacks it (O ⊨
    it is already confirmed; Phase 1 would have added it).  (2) After a round
    that extended H, the same counterexample is processed again, without an EQ,
    as long as H does not entail it.  Reused rounds don't count towards
    ``max_iterations`` (which counts EQs); an unproductive reused round ends
    reuse and asks an EQ next.

    ``saturation`` (not in the paper): ``"paper"`` (default) tries every name at
    every node in alphabetical order; ``"hierarchy"`` orders root names general
    first by H's subclass hierarchy and skips candidates H shows to be at least
    as specific as a rejected one (``saturate_concept_rhs``).

    ``repair`` (not in the paper): ``False`` (default), ``True``, a
    ``RepairConfig``, or a custom ``HypothesisRepairer`` instance configuring
    immediate hypothesis repair during EQs (see ``learner.repair``).
    """
    # Start from scratch (Oracle.start_run).  Duck-typed oracles without it (tests) have
    # no state to forget.
    start_run = getattr(oracle, "start_run", None)
    if start_run is not None:
        start_run()
    H: set[GCI] = set()
    try:
        _learn(
            oracle,
            H,
            max_iterations,
            precomputation,
            max_failed_eqs,
            reuse_counterexamples,
            saturation,
            repair,
            on_round,
        )
    except OracleError as exc:
        logger.warning(
            "Stopping: the oracle could not give a usable answer (%s). "
            "Returning the %d GCI(s) learned so far; H may not be equivalent to O.",
            exc, len(H),
        )
        if on_round is not None:
            on_round(RoundEvent(
                eq=oracle.eq_count,
                event="stopped",
                H=frozenset(H),
                mq_count=oracle.mq_count,
                eq_count=oracle.eq_count,
                reason=str(exc),
            ))
    return _minimise(H)


def _learn(
    oracle: Oracle,
    H: set[GCI],
    max_iterations: int,
    precomputation: bool = True,
    max_failed_eqs: int = 0,
    reuse_counterexamples: bool = False,
    saturation: str = "paper",
    repair: RepairSpec = False,
    on_round: Optional[Callable[[RoundEvent], None]] = None,
) -> None:
    """Phase 1 and the refinement loop of ``learn_el_terminology``, adding to *H*
    in place, so that what was learned survives an ``OracleError``."""

    # ------------------------------------------------------------------
    # Line 1: Initialise H with all atomic subsumptions A ⊑ B entailed by O
    # ------------------------------------------------------------------
    logger.info("=== Phase 1: Enumerating atomic subsumptions ===")
    H_MQ = oracle.make_H_MQ(H)
    sigma = sorted(oracle.signature)

    # Check to allow us to skip the precomputation
    if precomputation:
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
                with step("Phase 1"):
                    entailed = oracle.MQ(gci)
                if entailed:
                    logger.debug("  Adding atomic subsumption: %s", gci)
                    H.add(gci)
                    oracle.on_H_add(gci)
    else:
        logger.info("  Enumerating atomic subsumptions in Σ_O × Σ_O on demand")

    logger.info("  |H| after atomic init = %d", len(H))

    # ------------------------------------------------------------------
    # Lines 2–11: Main refinement loop
    # ------------------------------------------------------------------
    logger.info("=== Phase 2: Iterative refinement ===")
    state = _LoopState()
    repairer: Repairer = build_repairer(repair)

    def _emit(
        event: str,
        cex: Optional[GCI] = None,
        added: Optional[GCI] = None,
        reason: Optional[str] = None,
        links: Sequence[GCI] = (),
    ) -> None:
        if on_round is None:
            return
        on_round(RoundEvent(
            eq=state.iteration,
            event=event,
            H=frozenset(H),
            mq_count=oracle.mq_count,
            eq_count=oracle.eq_count,
            counterexample=cex,
            added=added,
            links=tuple(links),
            reason=reason,
        ))

    # Bind the repairer to this run's oracle and H (wires mid-EQ repair hooks
    # onto oracle and detaches them on exit; a no-op when repair is disabled).
    with repairer.session(oracle, H, H_MQ, lambda: state.iteration + 1):
        while True:
            # Line 3: Ask the oracle for a positive counterexample C ⊑ D
            counterexample = _obtain_counterexample(
                oracle, H, H_MQ, repairer, state, max_iterations, max_failed_eqs, _emit,
            )
            if counterexample is None:
                break

            # Line 4: Normalise so that C' or D' is in Σ_O ∩ N_C
            normalised = normalise_counterexample(
                counterexample=counterexample,
                signature=oracle.signature,
                MQ=_in_step("normalisation", oracle.MQ),
                H_MQ=H_MQ,
            )
            # A consistent oracle always allows normalisation (Lemma 4).  None means the
            # oracle's answers contradict each other, as an LLM's can: it accepted the
            # counterexample but rejected every smaller GCI the counterexample implies.
            # The counterexample is skipped, as in the progress guard below, and the
            # same counterexample coming back with H unchanged stops learning.
            if normalised is None:
                if counterexample == state.unproductive_counterexample:
                    logger.warning(
                        "Counterexample %s again cannot be normalised: the oracle's answers "
                        "are inconsistent (see the previous warning), so no progress is "
                        "possible. Stopping after %d iteration(s); H may not be equivalent to O.",
                        counterexample, state.iteration,
                    )
                    break
                logger.warning(
                    "Counterexample %s cannot be normalised (Lemma 4): the oracle accepted it "
                    "but rejected every smaller GCI with a concept name on one side that it "
                    "implies. A consistent oracle (a reasoner) always admits one, so the "
                    "oracle's answers contradict each other, as an LLM's can. Skipped.",
                    counterexample,
                )
                state.unproductive_counterexample = counterexample
                continue
            logger.info("  Normalised:  %s", normalised)

            C_prime = normalised.lhs
            D_prime = normalised.rhs
            # With reuse_counterexamples: A ⊑ A′ for each move of decomposition at
            # the root from A to A′ (compute_right_essential), added to H below.
            links: Optional[list[GCI]] = [] if reuse_counterexamples else None

            # Determine whether C' or D' is atomic (∈ Σ_O ∩ N_C)
            C_prime_is_atomic = C_prime.is_atomic_in(oracle.signature)
            D_prime_is_atomic = D_prime.is_atomic_in(oracle.signature)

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
                    hypothesis=H,
                    MQ=oracle.MQ,
                    signature=oracle.signature,
                    H_MQ=H_MQ,
                    links=links,
                    saturation=saturation,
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
                    hypothesis=H,
                    MQ=oracle.MQ,
                    signature=oracle.signature,
                    H_MQ=H_MQ,
                )

            # Progress guard: with a sound and complete oracle α is never entailed by
            # H (Lemmas 5 and 6), but an inconsistent oracle (an LLM) can lead here.
            # Adding α would change nothing, so it is skipped.  An oracle that draws
            # fresh counterexamples (PAC sampling) then simply continues; one that
            # answers the same H with the same counterexample (a deterministic LLM
            # judge) would loop, so a second unproductive round on the same
            # counterexample with H unchanged stops learning.
            # Not in the paper: the links decomposition confirmed on the way.  Without
            # Phase 1 H may lack A ⊑ A′, and then α (about A′) alone does not give H
            # the counterexample back.  A new link counts as progress.
            new_links = []
            for link in links or ():
                if not H_MQ(link):
                    logger.info("  Adding to H (link from decomposition): %s", link)
                    H.add(link)
                    oracle.on_H_add(link)
                    new_links.append(link)

            if H_MQ(alpha) and not new_links:
                if counterexample == state.unproductive_counterexample:
                    logger.warning(
                        "Counterexample %s again yields O-essential %s, already entailed "
                        "by H; no progress is possible. Stopping after %d iteration(s); "
                        "H may not be equivalent to O.",
                        counterexample, alpha, state.iteration,
                    )
                    break
                logger.warning(
                    "O-essential %s (from counterexample %s) is already entailed by H; skipped.",
                    alpha, counterexample,
                )
                state.unproductive_counterexample = counterexample
                continue
            state.unproductive_counterexample = None

            # Line 10: Add the essential GCI to H (H may already entail it when only new
            # links made this round productive; then only the links were added).
            alpha_added = not H_MQ(alpha)
            if alpha_added:
                logger.info("  Adding to H: %s", alpha)
                H.add(alpha)
                oracle.on_H_add(alpha)
            logger.info("  |H| = %d", len(H))
            _emit("learned", cex=counterexample, added=alpha if alpha_added else None, links=new_links)

            # Not in the paper: the counterexample may hold more than α (e.g. α came
            # from a zoom into a subtree).  While H misses it, it is still a positive
            # counterexample, so the next round takes it again instead of an EQ.
            if reuse_counterexamples and not H_MQ(counterexample):
                state.pending = counterexample


# ---------------------------------------------------------------------------
# Line 3: the next counterexample, and what is not in the paper around it
# ---------------------------------------------------------------------------

def _obtain_counterexample(
    oracle: Oracle,
    H: set[GCI],
    H_MQ: Callable[[GCI], bool],
    repairer: Repairer,
    state: _LoopState,
    max_iterations: int,
    max_failed_eqs: int,
    emit: Callable[..., None],
) -> Optional[GCI]:
    """Obtain the next positive counterexample C ⊑ D not entailed by H, or None to stop.

    Encapsulates round-level operational admin outside Algorithm 1 proper:
    start-of-round refutation checks, queued/reused counterexamples, the
    ``max_iterations`` / ``max_failed_eqs`` guards, mid/post-EQ hypothesis
    repair, and filtering refuted conjuncts.
    """
    while True:
        if repairer.check_refuted(state.iteration):
            state.unproductive_counterexample = None
        if state.pending is None:
            state.pending = repairer.pop_queued()

        # A queued or reused statement may already follow from H when its turn comes
        # (the round before covered it): it is skipped, not a reason to stop.
        skip_if_entailed = state.pending is not None
        if state.pending is not None:
            counterexample, state.pending = state.pending, None
            logger.info("Iteration %d, reused | Counterexample: %s (H still misses it)",
                        state.iteration, counterexample)
        else:
            if state.iteration >= max_iterations:
                logger.warning(
                    "Reached max_iterations=%d without convergence. "
                    "H may not yet be equivalent to O.",
                    max_iterations,
                )
                emit("max_iterations")
                return None
            res = _ask_eq(oracle, H, state.iteration + 1, repairer)
            if res.status == "complete":
                logger.info("Oracle confirmed H ≡ O after %d iteration(s).", state.iteration)
                emit("complete")
                return None
            state.iteration += 1
            if res.status == "failed_eq":
                state.failed_eqs += 1
                if state.failed_eqs > max_failed_eqs:
                    assert res.error is not None
                    raise res.error
                logger.warning("EQ %d gave no usable answer (%s); failed EQ %d of %d allowed in a "
                               "row, asking again.", state.iteration, res.error, state.failed_eqs, max_failed_eqs)
                emit("failed_eq", reason=str(res.error))
                continue
            state.failed_eqs = 0
            if res.h_changed:
                state.unproductive_counterexample = None
            if res.status == "repaired":
                emit("repaired")
                continue
            assert res.counterexample is not None
            counterexample = res.counterexample

        # Drop any right-hand conjuncts that imply a statement refuted during repair.
        weaker = repairer.filter_counterexample(counterexample, state.iteration)
        if weaker is None:
            continue
        if weaker != counterexample:
            counterexample, skip_if_entailed = weaker, True

        if skip_if_entailed and H_MQ(counterexample):
            logger.info("Counterexample %s already follows from H; skipped.", counterexample)
            continue

        # A positive counterexample must not follow from H.  If an oracle returns
        # one directly (without intercepting it mid-EQ), give the repairer a chance
        # to weaken H from it; only stop when H cannot be repaired (or repair is off).
        if H_MQ(counterexample):
            if repairer.repair_one(counterexample, state.iteration):
                state.unproductive_counterexample = None
                queued = repairer.pop_queued()
                if queued is None:
                    emit("repaired")
                    continue
                counterexample = queued
                logger.info("Iteration %d | Counterexample: %s (the proposal the repair confirmed)",
                            state.iteration, counterexample)
            else:
                logger.warning(
                    "Counterexample %s is already entailed by H; it cannot refine H. "
                    "Stopping after %d iteration(s); H may not be equivalent to O.",
                    counterexample, state.iteration - 1,
                )
                return None

        return counterexample


def _ask_eq(
    oracle: Oracle,
    H: set[GCI],
    eq_num: int,
    repairer: Repairer,
) -> _EQResult:
    """Ask the oracle for EQ #*eq_num* and dispatch any triggered hypothesis repair."""
    try:
        with step("EQ"):   # the EQ's own MQs: the check, PAC sampling
            counterexample = oracle.EQ(H)
    except HRepaired:
        # A proposal repaired H during the EQ.
        queued = repairer.pop_queued()
        if queued is None:
            return _EQResult("repaired", h_changed=True)
        logger.info("Iteration %d | Counterexample: %s (the proposal the repair confirmed)",
                    eq_num, queued)
        return _EQResult("counterexample", counterexample=queued, h_changed=True)
    except OracleError as exc:
        if repairer.repair_followed(eq_num):
            # No usable answer, but its proposals repaired H: not a failed EQ, for
            # the oracle either (it would tell the next EQ that this one failed).
            oracle.failed_eq_repaired()
            return _EQResult("repaired", h_changed=True)
        return _EQResult("failed_eq", error=exc)

    repaired = repairer.repair_followed(eq_num)
    if counterexample is None:
        if repaired:
            # "H is complete" was about the H before the repair: go on.
            return _EQResult("repaired", h_changed=True)
        return _EQResult("complete")
    logger.info("Iteration %d | Counterexample: %s", eq_num, counterexample)
    return _EQResult("counterexample", counterexample=counterexample, h_changed=repaired)


@dataclass
class _LoopState:
    """Mutable admin state tracked across rounds of ``_learn``."""
    iteration: int = 0
    failed_eqs: int = 0
    pending: Optional[GCI] = None
    unproductive_counterexample: Optional[GCI] = None


@dataclass(frozen=True)
class _EQResult:
    """Outcome of one EQ attempt (including any mid-EQ or post-EQ hypothesis repair)."""
    status: str                           # "counterexample" | "repaired" | "complete" | "failed_eq"
    counterexample: Optional[GCI] = None
    h_changed: bool = False
    error: Optional[OracleError] = None
