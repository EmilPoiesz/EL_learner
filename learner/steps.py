"""
Algorithm step tracking for MQ telemetry (used only for logs and reports).

The learner marks a step with ``step(Step.X)`` around a block, or
``in_step(Step.X, MQ)`` around an MQ callable; the innermost active step counts
towards ``Oracle.mq_by_step`` and ``LLMOracle.query_stats``.  Backed by a
``ContextVar`` so nested and concurrent scopes stay isolated.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from enum import StrEnum
from typing import Callable, Iterator

from learner.el_types import GCI


class Step(StrEnum):
    """A step of the algorithm, as the log and the report name it."""

    PHASE_1 = "Phase 1"
    EQ = "EQ"
    NORMALISATION = "normalisation"
    SATURATION = "saturation"
    SIBLING_MERGE = "sibling merge"
    DECOMPOSITION = "decomposition"
    LEFT_DECOMPOSITION = "left decomposition"
    LEFT_DESATURATION = "left desaturation"
    REPAIR = "repair"
    OTHER = "other"                     # outside the algorithm's steps


STEPS = tuple(Step)                     # the order the report lists them in
_current_step: ContextVar[Step] = ContextVar("el_learner_step", default=Step.OTHER)


@contextmanager
def step(name: Step) -> Iterator[None]:
    """MQs asked inside this block count towards step *name*."""
    token = _current_step.set(name)
    try:
        yield
    finally:
        _current_step.reset(token)


def current_step() -> Step:
    """The step asking now (``step``), ``Step.OTHER`` outside the algorithm."""
    return _current_step.get()


def in_step(name: Step, MQ: Callable[[GCI], bool]) -> Callable[[GCI], bool]:
    """*MQ*, counted towards step *name*."""
    def asked(gci: GCI) -> bool:
        with step(name):
            return MQ(gci)
    return asked
