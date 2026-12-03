"""
Structured JSON/JSONL persistence, event formatting, and git provenance for learning runs.
"""

from __future__ import annotations

import datetime
import json
import os
import subprocess
import time
from typing import Callable, Sequence

from learner.el_algorithm import RoundEvent
from learner.hypothesis import Hypothesis
from learner.oracles.base import STEPS
from utils.experiment.evaluation import OracleSnapshot, RunOutcome


def git_provenance(project_root: str) -> dict:
    """Git commit metadata: from .sync_meta.json on HPC, else from the local git repo."""
    meta_path = os.path.join(project_root, ".sync_meta.json")
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass

    def _git(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args],
            cwd=project_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()

    try:
        return {
            "git_sha": _git("rev-parse", "--short", "HEAD"),
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(_git("status", "--porcelain")),
        }
    except (OSError, subprocess.SubprocessError):
        return {}


def write_json_atomic(path: str, payload: dict) -> None:
    """Atomically write *payload* as UTF-8 JSON to *path* (creating parent directories)."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def format_round_event(event: RoundEvent) -> dict:
    """Serialize a ``RoundEvent`` into the JSONL record written by ``make_events_writer``."""
    minimised = sorted(str(g) for g in Hypothesis.minimise(event.H))
    rec: dict = {
        "eq": event.eq,
        "event": event.event,
        "counterexample": str(event.counterexample) if event.counterexample is not None else None,
        "added": str(event.added) if event.added is not None else None,
        "links": [str(g) for g in event.links],
        "H_size": len(minimised),
        "H_axioms": minimised,
        "mq_count": event.mq_count,
        "eq_count": event.eq_count,
    }
    if event.reason is not None:
        rec["reason"] = event.reason
    return rec


def make_events_writer(path: str, start: float) -> Callable[[RoundEvent | dict], None]:
    """Create a JSONL callback that flushes one line per round event with elapsed time."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8"):
        pass

    def write(record: RoundEvent | dict) -> None:
        payload = format_round_event(record) if isinstance(record, RoundEvent) else record
        row = {**payload, "elapsed_seconds": round(time.perf_counter() - start, 2)}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

    return write


def ended_record(ended: RoundEvent) -> dict:
    """How a run ended, for result.json: its final event's kind, reason and EQ number."""
    return {"event": str(ended.event), "reason": ended.reason, "eq": ended.eq}


def sorted_query_stats(stats: OracleSnapshot) -> list[tuple[tuple[str, str], dict]]:
    """Return ``stats.query_stats`` entries ordered by ``STEPS`` then query label."""
    rank = {step_name: idx for idx, step_name in enumerate(STEPS)}
    return sorted(
        stats.query_stats.items(),
        key=lambda item: (rank.get(item[0][0], len(rank)), item[0][1]),
    )


def query_summary(stats: OracleSnapshot, seconds: float) -> dict:
    """Structured query-usage summary for result JSON and console reports."""
    rows = sorted_query_stats(stats)
    return {
        "seconds": round(seconds, 1),
        "mq_by_step": dict(stats.mq_by_step),
        "model_calls": [
            {
                "step": step_name,
                "query": query_name,
                **{field: round(val, 2) if isinstance(val, float) else val for field, val in counts.items()},
            }
            for (step_name, query_name), counts in rows
        ],
    }


def refuted_statements(refuted: Sequence[str], repairs: Sequence[dict]) -> list[str]:
    """Active refuted statements when repairs occurred (falls back to event logs if
    *refuted* is empty)."""
    if not repairs:
        return []
    if refuted:
        return list(refuted)
    return list(dict.fromkeys(r for ev in repairs for r in ev.get("refuted", ())))


def _base_payload(status: str, project_root: str, run_meta: dict | None, **extra_head) -> dict:
    return {
        "schema_version": 1,
        "status": status,
        **extra_head,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git": git_provenance(project_root),
        "job_id": os.getenv("SLURM_JOB_ID"),
        "cluster": os.getenv("HPC") or os.getenv("CLUSTER"),
        **(run_meta or {}),
    }


def build_result_payload(
    outcome: RunOutcome,
    *,
    project_root: str,
    run_meta: dict | None = None,
) -> dict:
    """Serialize a completed ``RunOutcome`` into the ``result.json`` schema."""
    from utils.el.el_syntax import gci_to_manchester

    stats = outcome.stats
    repairs = outcome.repairs
    refuted_list = refuted_statements(stats.refuted, repairs)
    outcomes = outcome.eq_outcomes if outcome.eq_outcomes is not None else stats.eq_outcomes
    proposals = outcome.eq_proposals if outcome.eq_proposals is not None else stats.eq_proposals
    sorted_H = sorted(outcome.H, key=str)
    return {
        **_base_payload("completed", project_root, run_meta),
        "elapsed_seconds": round(outcome.elapsed, 2),
        "mq_calls": stats.mq_calls,
        "eq_calls": stats.eq_calls,
        "truncated": stats.truncated,
        **({"ended": ended_record(outcome.ended)} if outcome.ended is not None else {}),
        "learned_H": {
            "size": len(sorted_H),
            "target_size": len(outcome.target_O),
            "dl": [str(g) for g in sorted_H],
            "manchester": [gci_to_manchester(g) for g in sorted_H],
            "missing": [str(g) for g in sorted(outcome.missing, key=str)],
            "extra": [str(g) for g in sorted(outcome.extra, key=str)],
            "redundant": [str(g) for g in sorted(outcome.redundant, key=str)],
        },
        "score_O": outcome.score.to_dict(),
        **({"score_reviewed": outcome.ref_score} if outcome.ref_score is not None else {}),
        "eq_outcomes": dict(outcomes) if outcomes else {},
        **({"eq_proposals": list(proposals)} if proposals is not None else {}),
        "repairs": {
            "count": len(repairs),
            "refuted": refuted_list,
            "events": list(repairs),
        },
        "queries": query_summary(stats, outcome.elapsed),
    }


def build_error_payload(exc: Exception, project_root: str, run_meta: dict | None = None) -> dict:
    """Serialize a failed run's exception into the ``result.json`` error schema."""
    return _base_payload("error", project_root, run_meta, error=str(exc))
