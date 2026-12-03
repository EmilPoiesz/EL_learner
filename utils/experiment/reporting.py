"""
Console banners, result reporting, and post-run orchestration for learning runs.

Structured JSON/JSONL serialization and git provenance live in
``utils/experiment/persistence.py``; scoring lives in ``utils/experiment/evaluation.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from typing import TYPE_CHECKING, Callable, Sequence

from learner.el_algorithm import LearnerSettings, LearningResult
from learner.el_types import GCI
from learner.oracles.base import STEPS
from utils.experiment.evaluation import OracleSnapshot, RunOutcome, score_run
from utils.experiment.persistence import (
    build_error_payload,
    build_result_payload,
    query_summary,
    refuted_statements,
    sorted_query_stats,
    write_json_atomic,
)

if TYPE_CHECKING:
    import argparse

    from learner.oracles.llm_oracle import QuerySettings
    from utils.reasoning.java_utils import OntologyInfo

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


def format_outcomes(outcomes) -> str:
    """One line: what the counterexample attempts came to.  true / false: whether O
    entails the proposal (ELK); the learner never sees these labels."""
    parts = [f"{kind} {outcomes[kind]}" for kind in OUTCOMES if outcomes.get(kind)]
    return "Counterexample attempts: " + " · ".join(parts) + "  (true/false: in O, by ELK; not seen by the learner)"


def query_report(source: OracleSnapshot | object, seconds: float) -> list[str]:
    """The report's lines on what learning asked: the MQs by step of the algorithm,
    and for an LLM oracle its model calls by step and kind of query, with tokens and
    time; then one line "QUERIES {json}" with all of it, for scripts."""
    stats = source if isinstance(source, OracleSnapshot) else OracleSnapshot.from_oracle(source)
    by_step = stats.mq_by_step
    order = [step_name for step_name in STEPS if by_step.get(step_name)]
    lines = [
        f"Learning took {seconds:.0f} s.  MQs by step: "
        + (" · ".join(f"{step_name} {by_step[step_name]}" for step_name in order) or "none")
    ]
    rows = sorted_query_stats(stats)
    if rows:
        total = {field: sum(counts[field] for _, counts in rows) for field in rows[0][1]}
        head = (
            f"    {'step / query':34} {'asked':>6} {'cached':>6} {'model':>6} "
            f"{'prompt tok':>10} {'new tok':>8} {'seconds':>8} {'s/call':>6}"
        )
        lines += ["Model calls (model = generated; tokens and seconds of the model calls):", head]
        named_rows = [(f"{step_name} / {query_name}", counts) for (step_name, query_name), counts in rows]
        for label, counts in [*named_rows, ("total", total)]:
            sec_per_call = counts["seconds"] / counts["generated"] if counts["generated"] else 0
            lines.append(
                f"    {label:34} {counts['asked']:6} {counts['cached']:6} {counts['generated']:6} "
                f"{counts['prompt_tokens']:10} {counts['new_tokens']:8} "
                f"{counts['seconds']:8.1f} {sec_per_call:6.2f}"
            )
    record = query_summary(stats, seconds)
    return lines + ["QUERIES " + json.dumps(record, ensure_ascii=False)]


def print_repairs(repairs: Sequence[dict], refuted: Sequence[str] = ()) -> None:
    """The run's repair events (``LearningResult.repairs``), and the refuted statements."""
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
    active = refuted_statements(refuted, repairs)
    print(f"\n  REPAIRS {json.dumps({'repairs': len(repairs), 'refuted': active}, ensure_ascii=False)}")


def _axiom_tag(gci: GCI, extra_set: set[GCI], target_O: set[GCI]) -> str:
    if gci in extra_set:
        return "✗ "
    if gci in target_O:
        return "  "
    return "* "


def print_result_report(
    outcome: RunOutcome,
    queries: list[str],
    *,
    score_reference: str | None = None,
    score_firm: str | None = None,
) -> None:
    """Print the completed run's learned H, completeness/soundness summary, and scores."""
    H, target_O, stats = outcome.H, outcome.target_O, outcome.stats
    missing, extra, redundant = outcome.missing, outcome.extra, outcome.redundant
    score, ref_score, ended = outcome.score, outcome.ref_score, outcome.ended

    section("Result")
    print(f"\n  |H| = {len(H)}  (target |O| = {len(target_O)})")
    print(f"  Redundant axioms (entailed but not primitive): {len(redundant)}")
    if extra:
        print(f"  Unsound axioms (not entailed by O): {len(extra)}")
    print("\n  Learned H:")
    extra_set = set(extra)
    for gci in sorted(H, key=str):
        print(f"    {_axiom_tag(gci, extra_set, target_O)}{gci}")
    print(
        "  (* = derivable from O but not a primitive axiom"
        + ("; ✗ = not entailed by O)" if extra else ")")
    )

    # The parsed GCIs (target_O) are the file's EL GCIs only; O reasons over the
    # whole file.  Completeness then also needs H to entail every statement O does.
    if stats.skipped_axioms:
        print(
            f"\n  Note: {len(stats.skipped_axioms)} axiom(s) of the file are not EL GCIs and not among the "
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
        f"\n  MQ calls: {stats.mq_calls}  |  EQ calls: {stats.eq_calls}"
        + (f"  |  cut off while reasoning: {stats.truncated}" if stats.truncated else "")
    )
    if ended is not None:
        print(f"  Ended: {ended.event}" + (f" ({ended.reason})" if ended.reason else ""))
    outcomes = outcome.eq_outcomes if outcome.eq_outcomes is not None else stats.eq_outcomes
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


# ---------------------------------------------------------------------------
# Run banners and post-run orchestration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ReportSpec:
    """Output paths, secondary reference scoring options, and metadata for a run."""

    output: str | None = None
    result_json: str | None = None
    events_jsonl: str | None = None
    run_meta: dict | None = None
    score_reference: str | None = None
    score_firm: str | None = None
    reviewed_statements_path: str | None = None


def _print_learner_options(settings: LearnerSettings) -> None:
    if settings.reuse_counterexamples:
        print("  Reuse    : a counterexample H still misses is processed again before the next EQ")
    if settings.saturation != "paper":
        print("  Saturate : names tried general first by H's hierarchy; candidates H rules out are not asked")


def print_reasoner_header(ontology: str, settings: LearnerSettings) -> None:
    """Print the run configuration banner before starting a ``ReasonerOracle`` session."""
    section("EL Learner — ReasonerOracle")
    print(f"\n  Ontology : {ontology}")
    print("  Reasoner : elk")
    _print_learner_options(settings)


def print_llm_header(
    args: argparse.Namespace,
    query_settings: QuerySettings,
    settings: LearnerSettings,
    *,
    thinking: bool,
) -> None:
    """Print the run configuration banner before starting an ``LLMOracle`` session."""
    section(f"EL Learner — LLMOracle (signature)  ({args.model})")
    print(f"\n  Ontology : {args.ontology}")
    print(f"  Device   : {args.device}")
    print(f"  Backend  : {args.backend}")
    print(f"  MQs      : {query_settings.mq.describe()}")
    print(f"  Max new tokens : {query_settings.max_new_tokens}")
    if query_settings.temperature > 0:
        print(f"  Sampling : temperature {query_settings.temperature}, Ollama's defaults, seed {query_settings.seed}")
    print(
        f"  EQ       : the LLM, {query_settings.eq.describe(query_settings.seed)}"
        + (f", at most {args.max_eqs}" if args.max_eqs is not None else "")
    )
    if not settings.phase1:
        print("  Phase 1  : skipped, H starts empty (no MQ per pair of concept names)")
    if settings.max_failed_eqs:
        print(f"  Stopping : after {settings.max_failed_eqs + 1} EQs in a row without a usable answer")
    _print_learner_options(settings)
    if settings.repair:
        repair_line = "proposals that follow from H are repaired immediately during the EQ"
        if query_settings.mq.repair_temperature > 0:
            repair_line += (
                f"; its questions sampled afresh at temperature "
                f"{query_settings.mq.repair_temperature} (never from the cache)"
            )
        print(f"  Repair   : {repair_line}")
    if not thinking:
        print("  Thinking : off (enable_thinking=False in the chat template)")
    if args.reasoning_effort:
        print(f"  Reasoning: {args.reasoning_effort} (reasoning_effort in the chat template)")


def evaluate_and_report(
    result: LearningResult,
    stats: OracleSnapshot,
    elapsed: float,
    *,
    H_MQ: Callable[[GCI], bool],
    O_MQ: Callable[[GCI], bool],
    target_axioms: set[GCI],
    signature: set[str],
    project_root: str,
    info: OntologyInfo | None = None,
    skipped_axioms: list[str] | None = None,
    spec: ReportSpec = ReportSpec(),
) -> set[GCI]:
    """Score learned H against O, print reports, optionally save H and write result JSON."""
    if skipped_axioms is not None:
        stats = replace(stats, skipped_axioms=tuple(skipped_axioms))
    H = result.H
    print_repairs(result.repairs, stats.refuted)

    outcome = score_run(
        H,
        H_MQ=H_MQ,
        O_MQ=O_MQ,
        target_O=target_axioms,
        signature=signature,
        stats=stats,
        elapsed=elapsed,
        ended=result.ended,
        repairs=result.repairs,
        project_root=project_root,
        info=info,
        score_reference=spec.score_reference,
        score_firm=spec.score_firm,
        reviewed_statements_path=spec.reviewed_statements_path,
    )

    queries = query_report(stats, elapsed)
    print_result_report(
        outcome,
        queries,
        score_reference=spec.score_reference,
        score_firm=spec.score_firm,
    )

    if spec.output:
        from utils.el.owl_parser import save_ontology

        save_ontology(H, spec.output)
        print(f"\n  Saved learned ontology to: {spec.output}")

    if spec.result_json:
        payload = build_result_payload(outcome, project_root=project_root, run_meta=spec.run_meta)
        write_json_atomic(spec.result_json, payload)

    return H


def handle_run_error(exc: Exception, spec: ReportSpec, project_root: str) -> bool:
    """Print the run failure and write an error payload if ``spec.result_json`` is set."""
    print(f"\n  ✗  Failed: {exc}")
    if spec.result_json:
        write_json_atomic(spec.result_json, build_error_payload(exc, project_root, spec.run_meta))
    return False
