"""
Console reporting, event streaming, and structured JSON output for learning runs.
"""

from __future__ import annotations

import datetime
import json
import os
import subprocess
import time
from typing import TYPE_CHECKING, Callable

from learner.el_algorithm import RoundEvent
from learner.el_types import GCI, minimise_hypothesis
from learner.oracles.base import STEPS, Oracle

if TYPE_CHECKING:
    from utils.evaluation import OntologyScore

# The order counterexample attempts are reported in (LLMOracle.eq_outcomes).
OUTCOMES = (
    "none",
    "unusable",
    "follows from H",
    "repaired H",
    "true accepted",
    "true rejected",
    "false rejected",
    "false accepted",
    "accepted",
    "rejected",
)


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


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
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=project_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=project_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=project_root,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        return {"git_sha": sha, "branch": branch, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {}


def write_json_atomic(path: str, payload: dict) -> None:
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
    minimised = sorted(str(g) for g in minimise_hypothesis(event.H))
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


def format_outcomes(outcomes) -> str:
    """One line: what the counterexample attempts came to.  true / false: whether O
    entails the proposal (ELK); the learner never sees these labels."""
    parts = [f"{kind} {outcomes[kind]}" for kind in OUTCOMES if outcomes.get(kind)]
    return "Counterexample attempts: " + " · ".join(parts) + "  (true/false: in O, by ELK; not seen by the learner)"


def query_report(oracle: Oracle, seconds: float) -> list[str]:
    """The report's lines on what learning asked: the MQs by step of the algorithm,
    and for an LLM oracle its model calls by step and kind of query, with tokens and
    time; then one line "QUERIES {json}" with all of it, for scripts."""
    base = oracle
    by_step = dict(getattr(base, "mq_by_step", {}))
    order = [s for s in (*STEPS, "other") if by_step.get(s)]
    lines = [
        f"Learning took {seconds:.0f} s.  MQs by step: "
        + (" · ".join(f"{s} {by_step[s]}" for s in order) or "none")
    ]
    stats = getattr(base, "query_stats", None) or {}
    rank = {s: i for i, s in enumerate((*STEPS, "other"))}
    rows = sorted(stats.items(), key=lambda kv: (rank.get(kv[0][0], len(rank)), kv[0][1]))
    if rows:
        total = {k: sum(v[k] for _, v in rows) for k in rows[0][1]}
        head = (
            f"    {'step / query':34} {'asked':>6} {'cached':>6} {'model':>6} "
            f"{'prompt tok':>10} {'new tok':>8} {'seconds':>8} {'s/call':>6}"
        )
        lines += ["Model calls (model = generated; tokens and seconds of the model calls):", head]
        for name, v in [(f"{s} / {k}", v) for (s, k), v in rows] + [("total", total)]:
            per = v["seconds"] / v["generated"] if v["generated"] else 0
            lines.append(
                f"    {name:34} {v['asked']:6} {v['cached']:6} {v['generated']:6} "
                f"{v['prompt_tokens']:10} {v['new_tokens']:8} {v['seconds']:8.1f} {per:6.2f}"
            )
    record = {
        "seconds": round(seconds, 1),
        "mq_by_step": by_step,
        "model_calls": [
            {"step": s, "query": k, **{f: round(x, 2) for f, x in v.items()}}
            for (s, k), v in rows
        ],
    }
    return lines + ["QUERIES " + json.dumps(record, ensure_ascii=False)]


def refuted_statements(oracle: Oracle, repairs: list[dict] | None) -> list[str]:
    if not repairs:
        return []
    active = [str(n) for n in getattr(oracle, "refuted", ())]
    if active:
        return active
    return list(dict.fromkeys(r for ev in repairs for r in ev.get("refuted", ())))


def print_repairs(oracle: Oracle) -> None:
    repairs = getattr(oracle, "repair_log", None)
    if not repairs:
        return
    section("Repairs")
    for ev in repairs:
        print(f"\n  EQ {ev['eq']}: {ev['proposal']}  ({ev['outcome']})")
        for c in ev["culprits"]:
            print(f"      follows from {c}")
        for r in ev["refuted"]:
            print(f"      refuted      {r}")
        for w in ev["weakened"]:
            print(f"      weakened     {w}")
        for n in ev.get("still_entailed", []):
            print(f"      still entailed {n}")
        for label, text in ev.get("notes", ()):
            print(f"      {label:<12} {text}")
        if ev.get("exit"):
            print(f"      exit         {ev['exit']}")
    refuted = refuted_statements(oracle, repairs)
    print(f"\n  REPAIRS {json.dumps({'repairs': len(repairs), 'refuted': refuted}, ensure_ascii=False)}")


def print_result_report(
    oracle: Oracle,
    H: set[GCI],
    target_O: set[GCI],
    missing: list[GCI],
    extra: list[GCI],
    redundant: list[GCI],
    score: OntologyScore,
    queries: list[str],
    mq_calls: int,
    eq_calls: int,
    truncated: int,
    ref_score: dict | None = None,
    score_reference: str | None = None,
    score_firm: str | None = None,
    skipped_axioms: list[str] | None = None,
    ended: RoundEvent | None = None,
) -> None:
    section("Result")
    print(f"\n  |H| = {len(H)}  (target |O| = {len(target_O)})")
    print(f"  Redundant axioms (entailed but not primitive): {len(redundant)}")
    if extra:
        print(f"  Unsound axioms (not entailed by O): {len(extra)}")
    print("\n  Learned H:")
    for gci in sorted(H, key=str):
        tag = "✗ " if gci in extra else "  " if gci in target_O else "* "
        print(f"    {tag}{gci}")
    print(
        "  (* = derivable from O but not a primitive axiom"
        + ("; ✗ = not entailed by O)" if extra else ")")
    )

    # The parsed GCIs (target_O) are the file's EL GCIs only; O reasons over the
    # whole file.  Completeness then also needs H to entail every statement O does.
    skipped = skipped_axioms if skipped_axioms is not None else getattr(oracle, "skipped_axioms", [])
    if skipped:
        print(
            f"\n  Note: {len(skipped)} axiom(s) of the file are not EL GCIs and not among the "
            f"parsed axioms (|O| = {len(target_O)}); O-reasoning uses them. Completeness is "
            "checked on the parsed axioms and on the paper's statements."
        )
    if not missing and not extra and not score.fn:
        print("  ✓  H ≡ O")
    else:
        print("  ✗  H ≢ O")
        for g in missing:
            print(f"      missing: {g}")
        if score.fn:
            print(f"      missing: {score.fn} of the paper's statements that O entails")
        for g in extra:
            print(f"      extra:   {g}")

    print(
        f"\n  MQ calls: {mq_calls}  |  EQ calls: {eq_calls}"
        + (f"  |  cut off while reasoning: {truncated}" if truncated else "")
    )
    if ended is not None:
        print(f"  Ended: {ended.event}" + (f" ({ended.reason})" if ended.reason else ""))
    outcomes = getattr(oracle, "eq_outcomes", None)
    if outcomes:
        print("  " + format_outcomes(outcomes))
    for line in queries:
        print("  " + line)

    print(f"\n  Ontology score (paper metric, {score.total} statements, {score.tp + score.fn} entailed by O):")
    print(f"    TP {score.tp}  FN {score.fn}  FP {score.fp}  TN {score.tn}")
    print(
        f"    accuracy {score.accuracy:.3f}  recall {score.recall:.3f}  "
        f"precision {score.precision:.3f}  F1 {score.f1:.3f}"
    )

    if ref_score is not None and "error" in ref_score:
        print(f"\n  ⚠  Reference scoring failed ({score_reference}): {ref_score['error']}")
    elif ref_score is not None:
        firm_note = f", firm {score_firm}, excluded {ref_score['excluded']}" if score_firm else ""
        print(f"\n  Reference score ({score_reference}{firm_note}):")
        print(
            f"    TP {ref_score['tp']}  FN {ref_score['fn']}  "
            f"FP {ref_score['fp']}  TN {ref_score['tn']}"
        )
        # Keep F1 before accuracy/precision/recall so legacy end-of-line F1_LINE regexes still match score_O.
        print(
            f"    reviewed F1 {ref_score['f1']:.3f}  precision {ref_score['precision']:.3f}  "
            f"recall {ref_score['recall']:.3f}  accuracy {ref_score['accuracy']:.3f}  "
            f"(unreviewed {len(ref_score['unreviewed'])})"
        )


def build_result_payload(
    *,
    oracle: Oracle,
    H: set[GCI],
    target_O: set[GCI],
    missing: list[GCI],
    extra: list[GCI],
    redundant: list[GCI],
    score: OntologyScore,
    queries: list[str],
    elapsed: float,
    mq_calls: int,
    eq_calls: int,
    truncated: int,
    project_root: str,
    run_meta: dict | None = None,
    ref_score: dict | None = None,
    ended: RoundEvent | None = None,
) -> dict:
    from utils.el_syntax import gci_to_manchester

    queries_record = {}
    for line in queries:
        if line.startswith("QUERIES "):
            queries_record = json.loads(line[len("QUERIES "):])
            break
    repairs = getattr(oracle, "repair_log", None)
    refuted_list = refuted_statements(oracle, repairs)
    outcomes = getattr(oracle, "eq_outcomes", None)
    proposals = getattr(oracle, "eq_proposals", None)
    sorted_H = sorted(H, key=str)
    return {
        "schema_version": 1,
        "status": "completed",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git": git_provenance(project_root),
        "job_id": os.getenv("SLURM_JOB_ID"),
        "cluster": os.getenv("HPC") or os.getenv("CLUSTER"),
        **(run_meta or {}),
        "elapsed_seconds": round(elapsed, 2),
        "mq_calls": mq_calls,
        "eq_calls": eq_calls,
        "truncated": truncated,
        **({"ended": ended_record(ended)} if ended is not None else {}),
        "learned_H": {
            "size": len(sorted_H),
            "target_size": len(target_O),
            "dl": [str(g) for g in sorted_H],
            "manchester": [gci_to_manchester(g) for g in sorted_H],
            "missing": [str(g) for g in sorted(missing, key=str)],
            "extra": [str(g) for g in sorted(extra, key=str)],
            "redundant": [str(g) for g in sorted(redundant, key=str)],
        },
        "score_O": {
            "total": score.total,
            "entailed_by_O": score.tp + score.fn,
            "tp": score.tp,
            "fn": score.fn,
            "fp": score.fp,
            "tn": score.tn,
            "accuracy": round(score.accuracy, 6),
            "recall": round(score.recall, 6),
            "precision": round(score.precision, 6),
            "f1": round(score.f1, 6),
        },
        **({"score_reviewed": ref_score} if ref_score is not None else {}),
        "eq_outcomes": dict(outcomes) if outcomes else {},
        **({"eq_proposals": list(proposals)} if proposals is not None else {}),
        "repairs": {
            "count": len(repairs) if repairs else 0,
            "refuted": refuted_list,
            "events": list(repairs) if repairs else [],
        },
        "queries": queries_record,
    }


def build_error_payload(exc: Exception, project_root: str, run_meta: dict | None = None) -> dict:
    return {
        "schema_version": 1,
        "status": "error",
        "error": str(exc),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git": git_provenance(project_root),
        "job_id": os.getenv("SLURM_JOB_ID"),
        "cluster": os.getenv("HPC") or os.getenv("CLUSTER"),
        **(run_meta or {}),
    }
