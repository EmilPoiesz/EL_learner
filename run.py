#!/usr/bin/env python3
"""
run.py — CLI entry point and session driver for the EL ontology learner.

Parses CLI flags (and optional JSON configs from ``utils/experiment/config_schema.py``),
wires up the selected oracle (``ReasonerOracle`` or ``LLMOracle``), runs
``learn_el_terminology``, evaluates the learned hypothesis via
``utils/experiment/evaluation.py``, and emits reports via ``utils/experiment/reporting.py``.

Usage
-----
  # ReasonerOracle (default, ELK)
  python run.py
  python run.py --ontology ontologies/medical.ttl
  python run.py -v

  # LLMOracle (signature-only, direct LLM equivalence queries)
  python run.py --oracle signature --ontology ontologies/animals.owl --model <hf-model>
  python run.py --oracle signature --ontology ontologies/animals.owl --model <hf-model> --backend hf --device mps

  # From a JSON run configuration (utils/experiment/config_schema.py)
  python run.py --config run.json --ontology ontologies/animals.owl --seed 0 --model <hf-model>
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from typing import TYPE_CHECKING, Callable

from learner.el_algorithm import LearnerSettings, learn_el_terminology
from learner.el_types import GCI
from learner.oracles.base import Oracle
from learner.repair import RepairSpec
from utils.el.el_syntax import gci_names
from utils.experiment.reporting import (
    RunOutcome,
    build_error_payload,
    build_result_payload,
    label_eq_proposals,
    make_events_writer,
    print_repairs,
    print_result_report,
    query_report,
    section,
    write_json_atomic,
)

if TYPE_CHECKING:
    from learner.oracles.llm_oracle import QuerySettings
    from utils.reasoning.java_utils import OntologyInfo

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Legacy oracle kind alias still accepted.
ORACLE_ALIASES = {"parametric": "signature"}


def _resolve_path(path: str) -> str:
    """Resolve *path*: absolute as-is, existing relative path from CWD, else under PROJECT_ROOT."""
    if os.path.isabs(path):
        return path
    if os.path.exists(path):
        return os.path.abspath(path)
    return os.path.join(PROJECT_ROOT, path)


# ---------------------------------------------------------------------------
# Session execution & oracle wiring
# ---------------------------------------------------------------------------

def _score_run(
    oracle: Oracle,
    H: set[GCI],
    *,
    elapsed: float,
    ended,
    o_reasoner: Callable[[GCI], bool] | None,
    info: OntologyInfo | None,
    target_axioms: set[GCI] | None,
    score_reference: str | None,
    score_firm: str | None,
    reviewed_statements_path: str | None,
) -> RunOutcome:
    """Evaluate learned *H* against target *O* (and an optional reviewed reference)."""
    from utils.experiment.evaluation import score_against_reference, score_ontology

    mq_calls = oracle.mq_count
    eq_calls = oracle.eq_count
    # A reasoning model cut off before </think> (LLMOracle.truncated): read as no answer.
    truncated = getattr(oracle, "truncated", 0)

    target_O = target_axioms if target_axioms is not None else oracle.axioms
    H_MQ = oracle.h_reasoner                         # holds the learned H
    O_MQ = o_reasoner or oracle.MQ
    extra = [g for g in H if not O_MQ(g)]            # soundness:    O ⊨ H
    missing = [g for g in target_O if not H_MQ(g)]   # completeness: H ⊨ O
    # Not an axiom of O, but O entails it.  Only these are derivable: an LLM oracle
    # can also put GCIs in H that O does not entail (the extra ones).
    redundant = [g for g in H if g not in target_O and g not in extra]

    # The original ExactLearner-LLM's score: H vs O on every statement of four shapes.
    if info is not None:
        score = score_ontology(O_MQ, H_MQ, info.classes, info.roles, info.top)
    else:
        roles = {r for g in target_O for r in gci_names(g)[1]}
        score = score_ontology(O_MQ, H_MQ, oracle.signature, roles)

    ref_score = None
    if score_reference:
        # A bad reference (missing file, malformed reviewed JSON, ELK error) must not turn a
        # finished run into status "error" and lose H: record the error and carry on.
        try:
            ref_score = score_against_reference(
                H, H_MQ, O_MQ, score_reference, score_firm, reviewed_statements_path,
                project_root=PROJECT_ROOT,
            )
        except Exception as exc:
            ref_score = {
                "reference": score_reference,
                "firm": score_firm,
                "error": f"{type(exc).__name__}: {exc}",
            }

    eq_outcomes, eq_proposals = label_eq_proposals(oracle, O_MQ)

    return RunOutcome(
        oracle=oracle,
        H=H,
        target_O=target_O,
        missing=missing,
        extra=extra,
        redundant=redundant,
        score=score,
        elapsed=elapsed,
        mq_calls=mq_calls,
        eq_calls=eq_calls,
        truncated=truncated,
        ended=ended,
        ref_score=ref_score,
        eq_outcomes=eq_outcomes,
        eq_proposals=eq_proposals,
    )


def _run_learning(
    oracle: Oracle,
    settings: LearnerSettings,
    *,
    verbose: bool = False,
    events_jsonl: str | None = None,
):
    """Run ``learn_el_terminology`` on *oracle* and capture elapsed time and query lines."""
    if not verbose:
        logging.disable(logging.INFO)
    start = time.perf_counter()
    learn_kwargs: dict = {}
    if events_jsonl is not None:
        learn_kwargs["on_round"] = make_events_writer(events_jsonl, start)
    try:
        result = learn_el_terminology(oracle, settings, **learn_kwargs)
    finally:
        logging.disable(logging.NOTSET)
    # Captured before post-hoc scoring, which may query the oracle again.
    elapsed = time.perf_counter() - start
    queries = query_report(oracle, elapsed)
    return result, elapsed, queries


def _evaluate_and_report(
    oracle: Oracle,
    result,
    elapsed: float,
    queries: list[str],
    *,
    output: str | None = None,
    o_reasoner: Callable[[GCI], bool] | None = None,
    info: OntologyInfo | None = None,
    target_axioms: set[GCI] | None = None,
    skipped_axioms: list[str] | None = None,
    result_json: str | None = None,
    run_meta: dict | None = None,
    score_reference: str | None = None,
    score_firm: str | None = None,
    reviewed_statements_path: str | None = None,
) -> set[GCI]:
    """Score learned H against O, print reports, optionally save H and write result JSON."""
    H = result.H
    print_repairs(oracle)

    outcome = _score_run(
        oracle,
        H,
        elapsed=elapsed,
        ended=result.ended,
        o_reasoner=o_reasoner,
        info=info,
        target_axioms=target_axioms,
        score_reference=score_reference,
        score_firm=score_firm,
        reviewed_statements_path=reviewed_statements_path,
    )

    print_result_report(
        outcome,
        queries,
        score_reference=score_reference,
        score_firm=score_firm,
        skipped_axioms=skipped_axioms,
    )

    if output:
        from utils.el.owl_parser import save_ontology

        save_ontology(H, output)
        print(f"\n  Saved learned ontology to: {output}")

    if result_json:
        payload = build_result_payload(outcome, project_root=PROJECT_ROOT, run_meta=run_meta)
        write_json_atomic(result_json, payload)

    return H


def run_and_report(
    oracle: Oracle,
    settings: LearnerSettings = LearnerSettings(),
    *,
    verbose: bool = False,
    output: str | None = None,
    o_reasoner: Callable[[GCI], bool] | None = None,
    info: OntologyInfo | None = None,
    target_axioms: set[GCI] | None = None,
    skipped_axioms: list[str] | None = None,
    result_json: str | None = None,
    events_jsonl: str | None = None,
    run_meta: dict | None = None,
    score_reference: str | None = None,
    score_firm: str | None = None,
    reviewed_statements_path: str | None = None,
) -> set[GCI]:
    """Run ``learn_el_terminology`` on *oracle*, score H, print the report,
    optionally save H, and write structured JSON output."""
    result, elapsed, queries = _run_learning(
        oracle, settings, verbose=verbose, events_jsonl=events_jsonl,
    )
    return _evaluate_and_report(
        oracle,
        result,
        elapsed,
        queries,
        output=output,
        o_reasoner=o_reasoner,
        info=info,
        target_axioms=target_axioms,
        skipped_axioms=skipped_axioms,
        result_json=result_json,
        run_meta=run_meta,
        score_reference=score_reference,
        score_firm=score_firm,
        reviewed_statements_path=reviewed_statements_path,
    )


def _handle_run_error(exc: Exception, result_json: str | None, run_meta: dict | None) -> bool:
    print(f"\n  ✗  Failed: {exc}")
    if result_json:
        write_json_atomic(result_json, build_error_payload(exc, PROJECT_ROOT, run_meta))
    return False


def learner_settings(args: argparse.Namespace, *, repair: RepairSpec = False) -> LearnerSettings:
    """The learner's settings from the command line (``learner.*`` in a run configuration);
    without ``--max-eqs``, ``LearnerSettings``'s budget."""
    return LearnerSettings(
        max_eqs=LearnerSettings.max_eqs if args.max_eqs is None else args.max_eqs,
        phase1=not args.no_phase1,
        max_failed_eqs=args.max_failed_eqs,
        reuse_counterexamples=args.reuse_counterexamples,
        saturation=args.saturation,
        repair=repair,
    )


def run_reasoner(args: argparse.Namespace, output: str | None, run_meta: dict) -> bool:
    """Run the EL learner backed by ELK (``ReasonerOracle``)."""
    from learner.oracles.reasoner_oracle import ReasonerOracle

    ontology_path = _resolve_path(args.ontology)
    java_dir = os.path.join(PROJECT_ROOT, "java")

    section("EL Learner — ReasonerOracle")
    print(f"\n  Ontology : {args.ontology}")
    print("  Reasoner : elk")
    if args.reuse_counterexamples:
        print("  Reuse    : a counterexample H still misses is processed again before the next EQ")
    if args.saturation != "paper":
        print("  Saturate : names tried general first by H's hierarchy; candidates H rules out are not asked")

    try:
        with ReasonerOracle(
            path=ontology_path,
            gateway_jar_dir=java_dir,
            seed=args.seed,
            oracle_skills={
                "saturate_left": 0.8,
                "unsaturate_right": 0.5,
                "compose_left": 0.6,
                "compose_right": 0.6,
            },
        ) as oracle:
            run_and_report(
                oracle,
                learner_settings(args),
                verbose=args.verbose,
                output=output,
                info=oracle.info,
                result_json=args.result_json,
                events_jsonl=args.events_jsonl,
                run_meta=run_meta,
                score_reference=args.score_reference,
                score_firm=args.score_firm,
                reviewed_statements_path=args.reviewed_statements,
            )
    except Exception as exc:
        return _handle_run_error(exc, args.result_json, run_meta)
    return True


def _print_llm_header(
    args: argparse.Namespace,
    query_settings: QuerySettings,
    *,
    thinking: bool,
) -> None:
    """Print the run configuration banner before starting an LLMOracle session."""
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
    if args.no_phase1:
        print("  Phase 1  : skipped, H starts empty (no MQ per pair of concept names)")
    if args.max_failed_eqs:
        print(f"  Stopping : after {args.max_failed_eqs + 1} EQs in a row without a usable answer")
    if args.reuse_counterexamples:
        print("  Reuse    : a counterexample H still misses is processed again before the next EQ")
    if args.saturation != "paper":
        print("  Saturate : names tried general first by H's hierarchy; candidates H rules out are not asked")
    if args.repair:
        repair_line = "proposals that follow from H are repaired immediately during the EQ"
        if query_settings.mq.repair_temperature > 0:
            repair_line += (f"; its questions sampled afresh at temperature "
                            f"{query_settings.mq.repair_temperature} (never from the cache)")
        print(f"  Repair   : {repair_line}")
    if not thinking:
        print("  Thinking : off (enable_thinking=False in the chat template)")
    if args.reasoning_effort:
        print(f"  Reasoning: {args.reasoning_effort} (reasoning_effort in the chat template)")


def run_llm(
    args: argparse.Namespace,
    query_settings: QuerySettings,
    output: str | None,
    run_meta: dict,
) -> bool:
    """Run the EL learner backed by a local language model (``LLMOracle``) over an ontology
    file's signature, then evaluate H against the file post-learning."""
    from learner.oracles.llm_oracle import LLMOracle
    from utils.el.owl_parser import extract_ontology, extract_signature
    from utils.reasoning.elk_reasoner import ELKReasoner
    from utils.reasoning.java_utils import build_classpath

    ontology_path = _resolve_path(args.ontology)
    java_dir = os.path.join(PROJECT_ROOT, "java")
    thinking = not args.no_thinking

    _print_llm_header(args, query_settings, thinking=thinking)

    classpath = build_classpath(java_dir)
    try:
        # Learning phase: only the signature (classes, roles) and H-reasoner exist.
        # Target axioms and o_reasoner are not loaded until learning has finished.
        classes, roles = extract_signature(ontology_path)
        print("\n  Starting ELK H-reasoner …")
        with ELKReasoner(classpath) as h_reasoner:
            print("  H-reasoner ready.")
            print(f"\n  Loading model '{args.model}' …")
            with LLMOracle(
                model_name_or_path=args.model,
                signature=classes,
                roles=roles,
                h_reasoner=h_reasoner,
                settings=query_settings,
                device=args.device,
                backend=args.backend,
                thinking=thinking,
                reasoning_effort=args.reasoning_effort,
                verbose=args.verbose,
            ) as oracle:
                print("  Model loaded.")
                print(f"  Σ = {sorted(oracle.signature)}")
                print(f"  Roles = {sorted(roles)}")
                print()
                result, elapsed, queries = _run_learning(
                    oracle,
                    learner_settings(args, repair=args.repair),
                    verbose=args.verbose,
                    events_jsonl=args.events_jsonl,
                )

            # Evaluation phase: LLMOracle is closed; load O and start o_reasoner now.
            skipped_axioms: list[str] = []
            target_O = extract_ontology(ontology_path, skipped_axioms)
            with ELKReasoner(classpath) as o_reasoner:
                info = o_reasoner.load_ontology(ontology_path)
                _evaluate_and_report(
                    oracle,
                    result,
                    elapsed,
                    queries,
                    output=output,
                    o_reasoner=o_reasoner,
                    info=info,
                    target_axioms=target_O,
                    skipped_axioms=skipped_axioms,
                    result_json=args.result_json,
                    run_meta=run_meta,
                    score_reference=args.score_reference,
                    score_firm=args.score_firm,
                    reviewed_statements_path=args.reviewed_statements,
                )
    except Exception as exc:
        return _handle_run_error(exc, args.result_json, run_meta)
    return True


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------

def _oracle_kind(name: str) -> str:
    return ORACLE_ALIASES.get(name, name)


def _count(text: str) -> int:
    """A whole number ≥ 1 (a token budget): 0 would only fail at the first query, after the model loaded."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a whole number ≥ 1, not {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """CLI argument parser (utils/experiment/config_schema.py's catalogue mirrors its LLM options)."""
    parser = argparse.ArgumentParser(
        description="EL ontology learner.  Choose an oracle backend with --oracle.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- General / Target ---
    parser.add_argument(
        "--oracle", type=_oracle_kind, choices=["reasoner", "signature"], default="reasoner",
        help="Oracle backend: 'reasoner' (Java/ELK) or 'signature' (LLM given only the ontology's "
             "concept and role names, scored against --ontology).  'parametric' is accepted as an alias.",
    )
    parser.add_argument(
        "--ontology", default="ontologies/animals.owl",
        help="Path to the target ontology file (.ttl Turtle or .owl RDF/XML).",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Random seed for sampling (--oracle signature) or oracle skills (--oracle reasoner).",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument(
        "--config", default=None, metavar="FILE",
        help="A run configuration (JSON, utils/experiment/config_schema.py): its settings become the "
             "flags above, and flags given here override them.  With several ontologies or "
             "seeds in the file, pick one with --ontology / --seed.",
    )

    # --- Learner options ---
    learner_grp = parser.add_argument_group("Learner options")
    learner_grp.add_argument(
        "--max-eqs", type=int, default=None, metavar="N",
        help="Stop after N equivalence queries (default: 50).",
    )
    learner_grp.add_argument(
        "--max-failed-eqs", type=int, default=0, metavar="N",
        help="Tolerate N EQs in a row without a usable answer before learning stops (default 0: stop at the first); "
             "the next EQ asks again, with the earlier failures in its prompt.  Failed EQs count towards --max-eqs.",
    )
    learner_grp.add_argument(
        "--no-phase1", "--no-precompute", dest="no_phase1", action="store_true",
        help="Skip Phase 1 (the MQ for every ordered pair of concept names) so H starts empty.",
    )
    learner_grp.add_argument(
        "--phase1", "--precompute", dest="no_phase1", action="store_false",
        help="Run Phase 1 after all, when a config (or an earlier flag) skips it.",
    )
    learner_grp.add_argument(
        "--saturation", choices=["paper", "hierarchy"], default="paper",
        help="How the learner saturates a right side.  'paper': every name at every node, in "
             "alphabetical order.  'hierarchy': names general first by H's subclass hierarchy, "
             "skipping candidates ruled out by H.",
    )
    learner_grp.add_argument(
        "--reuse-counterexamples", action=argparse.BooleanOptionalAction, default=False,
        help="After a round that extended H, reprocess the same counterexample without an EQ as long as "
             "H does not entail it.  Reused rounds do not count towards --max-eqs.",
    )
    learner_grp.add_argument(
        "--repair", action=argparse.BooleanOptionalAction, default=False,
        help="When a counterexample proposal already follows from H, ask about the parts of the H axioms "
             "it follows from, refute denied parts, and weaken H (--oracle signature only).",
    )

    # --- LLMOracle options ---
    llm_grp = parser.add_argument_group("LLMOracle options")
    llm_grp.add_argument(
        "--model", default=None,
        help="HuggingFace model name or local path (needed with --oracle signature).",
    )
    llm_grp.add_argument(
        "--device", default="cpu",
        help="Inference device: cpu, cuda, or mps (used with --backend hf).",
    )
    llm_grp.add_argument(
        "--backend", choices=["vllm", "hf"], default="vllm",
        help="LLM inference backend: 'vllm' (default; GPU with prefix caching) or 'hf' "
             "(HuggingFace transformers.pipeline; CPU/MPS compatible).",
    )
    llm_grp.add_argument(
        "--max-new-tokens", type=_count, default=None, metavar="N",
        help="Generation budget per LLM query (default: 1024; also acts as the floor for EQ counterexamples).",
    )
    llm_grp.add_argument(
        "--temperature", type=float, default=0.0, metavar="T",
        help="0 (default): greedy decoding.  Above 0: sample at T with Ollama's defaults, seeded by --seed.",
    )
    llm_grp.add_argument(
        "--repair-temperature", type=float, default=0.0,
        help="With --repair: 0 (default) replays cached MQs; above 0 samples repair MQs afresh at this temperature.",
    )
    llm_grp.add_argument(
        "--no-thinking", action="store_true",
        help="Pass enable_thinking=False to the chat template to switch hybrid reasoning off.",
    )
    llm_grp.add_argument(
        "--thinking", dest="no_thinking", action="store_false",
        help="Thinking on after all, when a config (or an earlier flag) turns it off.",
    )
    llm_grp.add_argument(
        "--reasoning-effort", choices=["low", "medium", "high"], default=None,
        help="Pass reasoning_effort to the chat template (gpt-oss: low, medium, high); "
             "unset: the template's default.  Templates without it ignore it.",
    )

    # --- Equivalence query options ---
    eq_grp = parser.add_argument_group("Equivalence query options")
    eq_grp.add_argument(
        "--eq-check-domain", choices=["off", "names"], default="off",
        help="Optional domain-vocabulary note in the MQ system prompt ('off': none; "
             "'names': list concept and role names in scope).",
    )
    eq_grp.add_argument(
        "--eq-memory", action=argparse.BooleanOptionalAction, default=False,
        help="List counterexamples rejected at earlier EQs in subsequent counterexample prompts.",
    )
    eq_grp.add_argument(
        "--eq-explain", action=argparse.BooleanOptionalAction, default=False,
        help="Add corrective guidance to retry lines explaining why earlier answers could not be used.",
    )
    eq_grp.add_argument(
        "--eq-el-rules", action=argparse.BooleanOptionalAction, default=False,
        help="State the EL grammar restrictions (SubClassOf, and, some only) upfront in the EQ prompt.",
    )
    eq_grp.add_argument(
        "--eq-mask", type=int, default=0, metavar="N",
        help="After the first accepted counterexample, run a masked phase of N counterexamples "
             "showing an empty H with H's concepts out of scope (default 0: off).",
    )
    eq_grp.add_argument(
        "--eq-none", action=argparse.BooleanOptionalAction, default=True,
        help="Allow the one-word answer 'none' in the counterexample prompt to end learning (default: on).",
    )
    eq_grp.add_argument(
        "--eq-temperature", type=float, default=0.0, metavar="T",
        help="Sample counterexample prompts at T (seeded by --seed); MQs keep --temperature.  0: inherit.",
    )
    eq_grp.add_argument(
        "--eq-max-new-tokens", type=_count, default=None, metavar="N",
        help="Minimum generation budget for counterexample prompts (never below --max-new-tokens, at least 128).",
    )
    eq_grp.add_argument(
        "--eq-attempts", type=int, default=3, metavar="N",
        help="Maximum counterexample attempts per EQ.",
    )

    # --- Output & scoring ---
    out_grp = parser.add_argument_group("Output and scoring")
    out_grp.add_argument(
        "--output", default=None, metavar="FILE",
        help="Save the learned ontology to FILE (.ttl for Turtle, .owl/.xml for RDF/XML).",
    )
    out_grp.add_argument(
        "--result-json", default=None, metavar="FILE",
        help="Write a structured JSON summary of the completed (or failed) run to FILE.",
    )
    out_grp.add_argument(
        "--events-jsonl", default=None, metavar="FILE",
        help="Flush one structured JSON event line per EQ round (including minimised H) to FILE.",
    )
    out_grp.add_argument(
        "--score-reference", default=None, metavar="FILE",
        help="Optional secondary reference ontology (.owl/.ttl) to score learned H against in-run.",
    )
    out_grp.add_argument(
        "--score-firm", default=None, metavar="FILE",
        help="Optional firm subset of --score-reference; statements entailed by reference but not "
             "firm are excluded from the reference score as debatable.",
    )
    out_grp.add_argument(
        "--reviewed-statements", default=None, metavar="FILE",
        help="Optional JSON list of already-reviewed DL statements (used with --score-reference "
             "to report unreviewed extra statements).",
    )
    return parser


def parse_args(parser: argparse.ArgumentParser, argv: list[str] | None = None) -> argparse.Namespace:
    """The command line, with --config's settings placed before the flags given."""
    argv = sys.argv[1:] if argv is None else list(argv)
    known, _ = parser.parse_known_args(argv)
    if known.config:
        args, config_resolved = _parse_with_config(parser, known.config, argv)
    else:
        args, config_resolved = parser.parse_args(argv), None
    if args.repair and args.oracle == "reasoner":
        parser.error("--repair needs --oracle signature (ELK never proposes a statement H already implies)")
    args._config_resolved = config_resolved
    return args


def _parse_with_config(
    parser: argparse.ArgumentParser,
    path: str,
    argv: list[str],
) -> tuple[argparse.Namespace, dict]:
    """The command line after --config's settings (the flags given win)."""
    from utils.experiment import config_schema

    try:
        config = config_schema.load(path)
        args = parser.parse_args(config_schema.to_argv(config) + argv)
        config_schema.check_run(config, args.ontology, args.seed, argv)
    except config_schema.ConfigError as exc:
        parser.error(f"--config {path}: {exc}")
    return args, config


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parse_args(parser, argv)

    output = args.output
    if output and os.sep not in output and "/" not in output:
        output = os.path.join(PROJECT_ROOT, "ontologies", "learned", output)

    run_meta = {
        "oracle": args.oracle,
        "backend": args.backend if args.oracle == "signature" else None,
        "ontology": args.ontology,
        "seed": args.seed,
        "model": os.path.basename(args.model.rstrip("/")) if args.model else None,
        "config_path": args.config,
        "config_resolved": getattr(args, "_config_resolved", None),
    }

    ok = True
    if args.oracle == "reasoner":
        ok = run_reasoner(args, output, run_meta)
    elif args.oracle == "signature":
        if not args.model:
            parser.error("--model is needed with --oracle signature")
        max_new_tokens = 1024 if args.max_new_tokens is None else args.max_new_tokens
        from learner.oracles.llm_oracle import EQSettings, MQSettings, QuerySettings

        try:
            query_settings = QuerySettings(
                mq=MQSettings(
                    check_domain=args.eq_check_domain,
                    repair_temperature=args.repair_temperature,
                ),
                eq=EQSettings(
                    memory=args.eq_memory,
                    explain=args.eq_explain,
                    el_rules=args.eq_el_rules,
                    mask=args.eq_mask,
                    none=args.eq_none,
                    temperature=args.eq_temperature,
                    attempts=args.eq_attempts,
                    max_new_tokens=args.eq_max_new_tokens,
                ),
                temperature=args.temperature,
                max_new_tokens=max_new_tokens,
                seed=args.seed or 0,
            )
        except ValueError as exc:   # a combination the settings refuse
            parser.error(str(exc))

        ok = run_llm(args, query_settings, output, run_meta)

    # Non-zero on failure, so scripts and batch jobs see it.
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
