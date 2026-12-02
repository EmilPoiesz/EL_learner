"""
Hypothesis repair for unreliable teachers (``learner.repair``; not in the paper).

A teacher that answers isolated questions wrongly can still notice the mistake
when it reads H as a whole: the LLM then proposes a counterexample that already
follows from H, mostly the correct core of a wrong H axiom (e.g.
H: ``Bird ⊑ ∃lays.(Animal ⊓ Egg)``, proposed: ``Bird ⊑ ∃lays.Egg``).

Default repair pipeline (``HypothesisRepairer``):

  1. **Select culprits** (``select_culprits``): find the H axioms that entail
     the proposal (one axiom, else a minimal justification via deletion).
  2. **Dispute** (``dispute`` / ``is_denied``): ask each right-hand conjunct on
     its own (``direct_MQ``, without the teacher's knowledge of H); a denied
     ``∃r.F`` is asked part by part, and each denied part is refuted via
     ``record_refutation`` (else ``∃r.F`` itself).
  3. **Keep refutations** (``oracle.refuted``): every later MQ answers no to any
     GCI implying a refuted statement without asking.
  4. **Enforce & weaken** (``enforce`` / ``weaken``): drop conjuncts from H that
     imply a refuted statement and dispute remaining justifications until H
     entails no refuted statement (also checked at every EQ via ``check_refuted``).
  5. **Resolve proposal** (``resolve_proposal``): if H now misses the proposal
     and the teacher confirms it on its own, queue it as a counterexample.

Extensibility
-------------
``learn_el_terminology(..., repair=...)`` accepts ``False``, ``True``, a
``RepairConfig``, or any ``HypothesisRepairer`` instance.  Future experiments can:

- Add options to ``RepairConfig`` without changing ``el_algorithm.py``,
  ``run_and_report``, or ``utils/reporting.py``.
- Subclass ``HypothesisRepairer`` and override any single step (``is_denied``,
  ``select_culprits``, ``record_refutation``, ``weaken``, ``enforce``,
  ``resolve_proposal``, ``filter_counterexample``, etc.) and pass the instance
  directly to ``learn_el_terminology``.
- Attach extra diagnostic ``(label, text)`` pairs to ``event["notes"]`` to have
  them rendered automatically by ``utils/reporting.py:print_repairs``.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterator, Optional, Protocol

from learner.el_types import (
    ELConcept,
    GCI,
    conjoin,
    gci_implies,
    rhs_conjuncts,
)
from learner.oracles.base import Oracle, step

logger = logging.getLogger(__name__)

# Rounds of dispute and weakening in one repair.  Each round refutes something new,
# so it ends anyway; the cap guards against a bug.  cex50-55 needed at most 6.
ENFORCE_ROUNDS = 20

# Which way a repair leaves (its event's "exit", the oracle's ``repair_exit``): the
# learning loop chart's three edges out of the repair, with the reason for "H changed".
EXIT_CONFIRMED = "α confirmed: H now misses it and the model confirms it, learned in this round"
EXIT_STILL_IMPLIED = "H changed: H still implies α, nothing to learn"
EXIT_DENIED = "H changed: H now misses α, but the model denies it"
EXIT_UNCHANGED = "H unchanged"


@dataclass(frozen=True)
class RepairConfig:
    """Configuration for hypothesis repair (mirrors ``EQSettings``).

    New experimental repair parameters can be added here and read inside
    ``HypothesisRepairer`` without changing ``learn_el_terminology`` or
    ``run.run_and_report``.
    """

    enabled: bool = True

    def describe(self, repair_temperature: float = 0.0) -> str:
        """Human-readable summary for run headers."""
        base = "proposals that follow from H are repaired immediately during the EQ"
        if repair_temperature > 0:
            base += (
                f"; its questions sampled afresh at temperature {repair_temperature} "
                "(never from the cache)"
            )
        return base


def _new_event(eq: int, proposal: str) -> dict:
    return {
        "eq": eq,
        "proposal": proposal,
        "culprits": [],
        "refuted": [],
        "weakened": [],
    }


def _refuted(oracle: Oracle) -> list[GCI]:
    return oracle.__dict__.setdefault("refuted", [])


def _repair_log(oracle: Oracle, event: dict) -> None:
    oracle.__dict__.setdefault("repair_log", []).append(event)


class HypothesisRepairer:
    """Pluggable hypothesis-repair engine bound to a learning run via ``attach()``.

    Subclass and override individual hook methods (``is_denied``,
    ``select_culprits``, ``record_refutation``, ``dispute``, ``weaken``,
    ``enforce``, ``resolve_proposal``, ``filter_counterexample``) to experiment
    with alternative repair policies without modifying the learning loop.
    """

    max_enforce_rounds: Optional[int] = None

    def __init__(self, config: Optional[RepairConfig] = None) -> None:
        self.config: RepairConfig = config if config is not None else RepairConfig(enabled=True)
        self.oracle: Optional[Oracle] = None
        self.H: Optional[set[GCI]] = None
        self.H_MQ: Optional[Callable[[GCI], bool]] = None
        self.queue: list[GCI] = []

    # ------------------------------------------------------------------
    # Lifecycle hooks called by el_algorithm._LearningRun
    # ------------------------------------------------------------------

    def attach(
        self,
        oracle: Oracle,
        H: set[GCI],
        H_MQ: Callable[[GCI], bool],
        next_eq: Callable[[], int],
    ) -> None:
        """Bind to a learning run's state and wire mid-EQ repair onto *oracle*."""
        self.oracle = oracle
        self.H = H
        self.H_MQ = H_MQ
        self.queue = []
        oracle.collect_followed_from_H = True
        oracle.repair_now = lambda: self.repair_followed(next_eq())

    def detach(self, oracle: Oracle) -> None:
        """Remove per-run hooks installed on *oracle* (safe to call even if attach failed)."""
        oracle.__dict__.pop("repair_now", None)

    @contextmanager
    def session(
        self,
        oracle: Oracle,
        H: set[GCI],
        H_MQ: Callable[[GCI], bool],
        next_eq: Callable[[], int],
    ) -> Iterator[None]:
        """Context manager binding this repairer for the duration of a learning run."""
        self.attach(oracle, H, H_MQ, next_eq)
        try:
            yield
        finally:
            self.detach(oracle)

    def pop_queued(self) -> Optional[GCI]:
        """Pop the next confirmed proposal waiting to be learned, or None."""
        return self.queue.pop(0) if self.queue else None

    # ------------------------------------------------------------------
    # Overridable repair primitives
    # ------------------------------------------------------------------

    def _bound(self) -> tuple[Oracle, set[GCI], Callable[[GCI], bool]]:
        if self.oracle is None or self.H is None or self.H_MQ is None:
            raise RuntimeError("HypothesisRepairer must be bound via attach() before use.")
        return self.oracle, self.H, self.H_MQ

    def _enforce_cap(self) -> int:
        return ENFORCE_ROUNDS if self.max_enforce_rounds is None else self.max_enforce_rounds

    def refuted_list(self) -> list[GCI]:
        oracle = self.oracle
        if oracle is None:
            raise RuntimeError("HypothesisRepairer is not bound to an oracle.")
        return _refuted(oracle)

    def is_denied(self, q: GCI, event: dict) -> bool:
        """Whether the teacher denies *q* when asked on its own."""
        oracle = self.oracle
        assert oracle is not None
        return not oracle.direct_MQ(q)

    def record_refutation(self, q: GCI, event: dict) -> bool:
        """Record *q* as refuted.  Returns True iff *q* was newly added."""
        refuted = self.refuted_list()
        if q in refuted:
            return False
        refuted.append(q)
        event["refuted"].append(str(q))
        return True

    def select_culprits(self, gci: GCI) -> list[GCI]:
        """One H axiom that implies *gci* without other axioms, else a minimal
        subset of H that entails it (deletion, with the oracle's H-reasoner)."""
        oracle, H, _ = self._bound()
        single = [h for h in sorted(H, key=str) if gci_implies(h, gci)]
        if single:
            return single[:1]
        J = sorted(H, key=str)
        for h in list(J):
            rest = [x for x in J if x != h]
            if oracle.H_entails_in(set(rest), gci, H):
                J = rest
        return J

    def dispute(self, culprits: list[GCI], event: dict) -> bool:
        """Ask about each right-hand conjunct of *culprits* on its own; refute
        denied ones (a denied ``∃r.F`` part by part).  Returns whether anything
        new was refuted."""
        refuted = self.refuted_list()
        new = False
        for h in culprits:
            for c in rhs_conjuncts(h.rhs):
                q = GCI(h.lhs, c)
                if any(gci_implies(q, n) for n in refuted) or not self.is_denied(q, event):
                    continue
                if c.existentials:
                    (role, filler), = c.existentials
                    parts = rhs_conjuncts(filler)
                    if len(parts) > 1:
                        denied = [
                            pq for pq in (
                                GCI(h.lhs, ELConcept(existentials=frozenset({(role, p)})))
                                for p in parts
                            )
                            if self.is_denied(pq, event)
                        ]
                        if denied:
                            for pq in denied:
                                new = self.record_refutation(pq, event) or new
                            continue
                new = self.record_refutation(q, event) or new
        return new

    def weaken(self, event: dict) -> bool:
        """Drop from H every conjunct that implies a refuted statement.
        Returns whether H changed."""
        oracle, H, _ = self._bound()
        refuted = self.refuted_list()
        changed = False
        for g in sorted(H, key=str):
            parts = rhs_conjuncts(g.rhs)
            keep = [c for c in parts if not any(gci_implies(GCI(g.lhs, c), n) for n in refuted)]
            if len(keep) < len(parts):
                H.discard(g)
                weaker = GCI(g.lhs, conjoin(keep)) if keep else None
                if weaker is not None:
                    H.add(weaker)
                event["weakened"].append(f"{g}  →  {weaker if weaker is not None else 'removed'}")
                changed = True
        if changed:
            oracle.on_H_replace(H)
        return changed

    def enforce(self, event: dict) -> None:
        """Weaken H until it entails no refuted statement."""
        _, _, H_MQ = self._bound()
        cap = self._enforce_cap()
        self.weaken(event)
        for _ in range(cap):
            left = [n for n in self.refuted_list() if H_MQ(n)]
            if not left:
                return
            J = self.select_culprits(left[0])
            event["culprits"] += [str(h) for h in J if str(h) not in event["culprits"]]
            if not self.dispute(J, event):
                event["still_entailed"] = [str(n) for n in left]
                logger.warning("Repair: H still entails the refuted %s; nothing in %s was denied.", left[0], J)
                return
            self.weaken(event)
        else:
            # The cap reached: say so, or the outcome would read "repaired".
            # The check at the next EQ (check_refuted) tries again.
            left = [n for n in self.refuted_list() if H_MQ(n)]
            if left:
                event["still_entailed"] = [str(n) for n in left]
                logger.warning("Repair: H still entails the refuted %s after %d rounds.", left[0], cap)

    def resolve_proposal(self, alpha: GCI, event: dict) -> str:
        """Decide the repair exit for *alpha* after weakening H (queueing *alpha*
        when H misses it and the teacher confirms it on its own)."""
        oracle, _, H_MQ = self._bound()
        if H_MQ(alpha):
            return EXIT_STILL_IMPLIED
        if alpha in self.queue:
            return EXIT_CONFIRMED                      # already waiting to be learned
        if oracle.direct_MQ(alpha):
            self.queue.append(alpha)
            event["queued"] = True
            return EXIT_CONFIRMED
        return EXIT_DENIED

    # ------------------------------------------------------------------
    # Round-level entry points
    # ------------------------------------------------------------------

    def repair_one(self, alpha: GCI, eq: int) -> bool:
        """Repair H from one proposal *alpha*.  Returns whether H changed.
        Records its exit (``EXIT_*``) in the event and ``oracle.repair_exit``."""
        oracle, H, H_MQ = self._bound()
        changed = False
        if not H_MQ(alpha):
            # An earlier proposal's repair in this call already weakened H so it no longer
            # implies alpha: still check alpha with direct_MQ, queue if confirmed, and log it.
            event = _new_event(eq, str(alpha))
            with step("repair"):
                if alpha in self.queue:
                    exit_ = EXIT_CONFIRMED
                    event["outcome"] = "H already weakened; already queued"
                elif oracle.direct_MQ(alpha):
                    self.queue.append(alpha)
                    event["queued"] = True
                    exit_ = EXIT_CONFIRMED
                    event["outcome"] = "H already weakened; confirmed and queued"
                else:
                    exit_ = EXIT_DENIED
                    event["outcome"] = "H already weakened; denied"
            event["exit"] = oracle.__dict__["repair_exit"] = exit_
            _repair_log(oracle, event)
            return False
        event = _new_event(eq, str(alpha))
        if oracle.H_entails_in(set(), alpha, H):
            # True of anything (e.g. ⊤ on the right): it points at no axiom of H, and
            # any axiom select_culprits() would name is correct for all it shows.
            event["outcome"] = "follows from the empty H, skipped"
            event["exit"] = oracle.__dict__["repair_exit"] = EXIT_UNCHANGED
            _repair_log(oracle, event)
            return False
        J = self.select_culprits(alpha)
        event["culprits"] = [str(h) for h in J]
        exit_ = EXIT_UNCHANGED
        with step("repair"):
            if self.dispute(J, event):
                self.enforce(event)
                changed = bool(event["weakened"])
                exit_ = self.resolve_proposal(alpha, event)
        event["exit"] = oracle.__dict__["repair_exit"] = exit_ if changed else EXIT_UNCHANGED
        event["outcome"] = (
            "nothing denied" if not event["refuted"]
            else "H still entails a refuted statement" if event.get("still_entailed")
            else "repaired"
        )
        logger.info("Repair at EQ %d: %s follows from %s; refuted %s; %s",
                    eq, alpha, event["culprits"], event["refuted"], event["outcome"])
        _repair_log(oracle, event)
        return changed

    def repair_followed(self, eq: int) -> bool:
        """Repair H from the proposals of the last EQ that already followed from it.
        Returns whether H changed."""
        oracle, _, _ = self._bound()
        changed = False
        oracle.__dict__["repair_exit"] = None
        for alpha in dict.fromkeys(oracle.take_followed_from_H()):
            changed = self.repair_one(alpha, eq) or changed
        return changed

    def check_refuted(self, eq: int) -> bool:
        """At every EQ: H must entail no refuted statement.  Returns whether H changed."""
        oracle, _, H_MQ = self._bound()
        if not any(H_MQ(n) for n in self.refuted_list()):
            return False
        event = _new_event(eq, "(check at the EQ)")
        with step("repair"):
            self.enforce(event)
        event["outcome"] = "H still entails a refuted statement" if event.get("still_entailed") else "repaired"
        logger.info("Repair check at EQ %d: refuted %s; weakened %s", eq, event["refuted"], event["weakened"])
        _repair_log(oracle, event)
        return bool(event["weakened"])

    def filter_counterexample(self, gci: GCI, eq: int) -> Optional[GCI]:
        """*gci* without right-hand conjuncts that imply a refuted statement, as
        ``weaken`` treats an axiom of H; None when nothing is left."""
        oracle = self.oracle
        assert oracle is not None
        refuted = self.refuted_list()
        parts = rhs_conjuncts(gci.rhs)
        keep = [c for c in parts if not any(gci_implies(GCI(gci.lhs, c), n) for n in refuted)]
        if len(keep) == len(parts):
            return gci
        weaker = GCI(gci.lhs, conjoin(keep)) if keep else None
        event = _new_event(eq, f"(counterexample) {gci}")
        event["weakened"] = [f"{gci}  →  {weaker if weaker is not None else 'removed'}"]
        event["outcome"] = "counterexample weakened"
        _repair_log(oracle, event)
        logger.info("Counterexample %s implies a refuted statement; processed as %s.", gci, weaker)
        return weaker

    def describe(self, repair_temperature: float = 0.0) -> str:
        """Human-readable summary for run headers."""
        return self.config.describe(repair_temperature)


class Repairer(Protocol):
    """Interface consumed by ``el_algorithm._LearningRun`` (implemented by
    ``HypothesisRepairer`` and ``NoOpRepairer``)."""

    @contextmanager
    def session(
        self,
        oracle: Oracle,
        H: set[GCI],
        H_MQ: Callable[[GCI], bool],
        next_eq: Callable[[], int],
    ) -> Iterator[None]: ...

    def check_refuted(self, eq: int) -> bool: ...
    def repair_one(self, alpha: GCI, eq: int) -> bool: ...
    def repair_followed(self, eq: int) -> bool: ...
    def filter_counterexample(self, gci: GCI, eq: int) -> Optional[GCI]: ...
    def pop_queued(self) -> Optional[GCI]: ...


class NoOpRepairer:
    """Null Object used when hypothesis repair is disabled.

    Eliminates ``if repairer is not None`` checks throughout ``el_algorithm.py``.
    """

    @contextmanager
    def session(
        self,
        oracle: Oracle,
        H: set[GCI],
        H_MQ: Callable[[GCI], bool],
        next_eq: Callable[[], int],
    ) -> Iterator[None]:
        yield

    def check_refuted(self, eq: int) -> bool:
        return False

    def repair_one(self, alpha: GCI, eq: int) -> bool:
        return False

    def repair_followed(self, eq: int) -> bool:
        return False

    def filter_counterexample(self, gci: GCI, eq: int) -> Optional[GCI]:
        return gci

    def pop_queued(self) -> Optional[GCI]:
        return None


NO_OP_REPAIRER = NoOpRepairer()

RepairSpec = bool | RepairConfig | HypothesisRepairer | NoOpRepairer | None


def build_repairer(repair: RepairSpec) -> Repairer:
    """Normalize ``False | None | True | RepairConfig | HypothesisRepairer`` into
    an active ``HypothesisRepairer`` or ``NO_OP_REPAIRER``."""
    if not repair:
        return NO_OP_REPAIRER
    if isinstance(repair, (HypothesisRepairer, NoOpRepairer)):
        return repair
    if isinstance(repair, RepairConfig):
        return HypothesisRepairer(repair) if repair.enabled else NO_OP_REPAIRER
    return HypothesisRepairer()


# ---------------------------------------------------------------------------
# Convenience module-level wrappers (preserve direct unit-testing ergonomics)
# ---------------------------------------------------------------------------

def _bound_repairer(
    oracle: Oracle,
    H: set[GCI],
    H_MQ: Callable[[GCI], bool],
    queue: Optional[list[GCI]] = None,
) -> HypothesisRepairer:
    r = HypothesisRepairer()
    r.oracle = oracle
    r.H = H
    r.H_MQ = H_MQ
    if queue is not None:
        r.queue = queue
    return r


def justification(oracle: Oracle, H: set[GCI], gci: GCI) -> list[GCI]:
    """One H axiom that implies *gci* without other axioms, else a minimal subset of H."""
    return _bound_repairer(oracle, H, lambda _: False).select_culprits(gci)


def dispute(oracle: Oracle, J: list[GCI], event: dict) -> bool:
    """Dispute each right-hand conjunct of *J* via ``direct_MQ`` and refute denied parts."""
    r = HypothesisRepairer()
    r.oracle = oracle
    return r.dispute(J, event)


def weaken(oracle: Oracle, H: set[GCI], event: dict) -> None:
    """Drop from H every conjunct that implies a refuted statement."""
    _bound_repairer(oracle, H, lambda _: False).weaken(event)


def enforce(oracle: Oracle, H: set[GCI], H_MQ: Callable[[GCI], bool], event: dict) -> None:
    """Weaken H until it entails no refuted statement."""
    _bound_repairer(oracle, H, H_MQ).enforce(event)


def repair_one(
    oracle: Oracle,
    H: set[GCI],
    H_MQ: Callable[[GCI], bool],
    eq: int,
    queue: list[GCI],
    alpha: GCI,
) -> bool:
    """Repair H from one proposal *alpha*."""
    return _bound_repairer(oracle, H, H_MQ, queue).repair_one(alpha, eq)


def repair_followed(
    oracle: Oracle,
    H: set[GCI],
    H_MQ: Callable[[GCI], bool],
    eq: int,
    queue: list[GCI],
) -> bool:
    """Repair H from the proposals of the last EQ that already followed from it."""
    return _bound_repairer(oracle, H, H_MQ, queue).repair_followed(eq)


def check_refuted(oracle: Oracle, H: set[GCI], H_MQ: Callable[[GCI], bool], eq: int) -> bool:
    """Check H against refuted statements at the start of an EQ round."""
    return _bound_repairer(oracle, H, H_MQ).check_refuted(eq)


def without_refuted(oracle: Oracle, gci: GCI, eq: int) -> Optional[GCI]:
    """*gci* without right-hand conjuncts that imply a refuted statement."""
    r = HypothesisRepairer()
    r.oracle = oracle
    return r.filter_counterexample(gci, eq)
