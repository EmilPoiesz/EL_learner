#!/usr/bin/env python3
"""
run.py — CLI entry point and session driver for the EL ontology learner.

Parses CLI flags via ``utils/experiment/cli.py`` (and optional JSON configs from
``utils/experiment/config_schema.py``), wires up the selected oracle
(``ReasonerOracle`` or ``LLMOracle``), runs ``learn_el_terminology``, and scores
and reports the learned hypothesis via ``utils/experiment/reporting.py``.

Usage
-----
  # ReasonerOracle (default, ELK)
  python run.py
  python run.py --ontology ontologies/medical.ttl
  python run.py -v

  # LLMOracle (signature-only, direct LLM equivalence queries)
  python run.py --oracle signature --ontology ontologies/animals.owl --model <hf-model>
  python run.py --oracle signature --ontology ontologies/animals.owl --model <hf-model> --backend hf --device mps
  python run.py --oracle signature --ontology ontologies/animals.owl --backend api --model <model-id>

  # From a JSON run configuration (utils/experiment/config_schema.py)
  python run.py --config run.json --ontology ontologies/animals.owl --seed 0 --model <hf-model>
"""

from __future__ import annotations

import logging
import os
import sys
import time
from typing import TYPE_CHECKING, Callable

from learner.el_algorithm import LearnerSettings, LearningResult, learn_el_terminology
from learner.el_types import GCI
from learner.oracles.base import Oracle
from utils.experiment.cli import (
    build_parser,
    learner_settings,
    parse_args,
    query_settings as build_query_settings,
    report_spec,
)
from utils.experiment.evaluation import OracleSnapshot, resolve_path
from utils.experiment.reporting import (
    ReportSpec,
    evaluate_and_report,
    handle_run_error,
    make_events_writer,
    print_llm_header,
    print_reasoner_header,
)

if TYPE_CHECKING:
    import argparse

    from learner.oracles.llm_oracle import QuerySettings
    from utils.reasoning.java_utils import OntologyInfo

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Default counterexample transformation probabilities for ReasonerOracle runs.
DEFAULT_ORACLE_SKILLS: dict[str, float] = {
    "saturate_left": 0.8,
    "unsaturate_right": 0.5,
    "compose_left": 0.6,
    "compose_right": 0.6,
}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parse_args(parser, argv)
    spec = report_spec(args, PROJECT_ROOT)

    ok = True
    if args.oracle == "reasoner":
        ok = run_reasoner(args, spec)
    elif args.oracle == "signature":
        if not args.model:
            parser.error("--model is needed with --oracle signature")
        try:
            qs = build_query_settings(args)
        except ValueError as exc:   # a combination the settings refuse
            parser.error(str(exc))
        ok = run_llm(args, qs, spec)

    # Non-zero on failure, so scripts and batch jobs see it.
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# Session drivers
# ---------------------------------------------------------------------------

def run_reasoner(args: argparse.Namespace, spec: ReportSpec = ReportSpec()) -> bool:
    """Run the EL learner backed by ELK (``ReasonerOracle``)."""
    from learner.oracles.reasoner_oracle import ReasonerOracle

    ontology_path = resolve_path(args.ontology, PROJECT_ROOT)
    java_dir = os.path.join(PROJECT_ROOT, "java")
    settings = learner_settings(args)
    print_reasoner_header(args.ontology, settings)

    try:
        with ReasonerOracle(
            path=ontology_path,
            gateway_jar_dir=java_dir,
            seed=args.seed,
            oracle_skills=DEFAULT_ORACLE_SKILLS,
        ) as oracle:
            run_and_report(
                oracle,
                settings,
                verbose=args.verbose,
                info=oracle.info,
                spec=spec,
            )
    except Exception as exc:
        return handle_run_error(exc, spec, PROJECT_ROOT)
    return True


def run_llm(
    args: argparse.Namespace,
    query_settings: QuerySettings,
    spec: ReportSpec = ReportSpec(),
) -> bool:
    """Run the EL learner backed by a local language model (``LLMOracle``) over an ontology
    file's signature, then evaluate H against the file post-learning."""
    from learner.oracles.llm_oracle import LLMOracle
    from utils.el.owl_parser import extract_ontology, extract_signature
    from utils.llm.llm_backend import API_BACKENDS
    from utils.reasoning.elk_reasoner import ELKReasoner
    from utils.reasoning.java_utils import build_classpath

    ontology_path = resolve_path(args.ontology, PROJECT_ROOT)
    java_dir = os.path.join(PROJECT_ROOT, "java")
    thinking = args.thinking
    settings = learner_settings(args)
    is_api = args.backend in API_BACKENDS
    print_llm_header(args, query_settings, settings, thinking=thinking)

    classpath = build_classpath(java_dir)
    try:
        # Learning phase: only the signature (classes, roles) and H-reasoner exist.
        # Target axioms and o_reasoner are not loaded until learning has finished.
        classes, roles = extract_signature(ontology_path)
        print("\n  Starting ELK H-reasoner …")
        with ELKReasoner(classpath) as h_reasoner:
            print("  H-reasoner ready.")
            if is_api:
                print(f"\n  Connecting to {args.backend} API model '{args.model}' …")
            else:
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
                api_base=args.api_base,
                api_key_env=args.api_key_env,
                verbose=args.verbose,
            ) as oracle:
                print("  API backend ready." if is_api else "  Model loaded.")
                print(f"  Σ = {sorted(oracle.signature)}")
                print(f"  Roles = {sorted(roles)}")
                print()
                result, elapsed, stats = _run_learning(
                    oracle,
                    settings,
                    verbose=args.verbose,
                    events_jsonl=spec.events_jsonl,
                )

            # Evaluation phase: LLMOracle is closed; load O and start o_reasoner now.
            skipped_axioms: list[str] = []
            target_O = extract_ontology(ontology_path, skipped_axioms)
            with ELKReasoner(classpath) as o_reasoner:
                info = o_reasoner.load_ontology(ontology_path)
                evaluate_and_report(
                    result,
                    stats,
                    elapsed,
                    H_MQ=h_reasoner,
                    O_MQ=o_reasoner,
                    target_axioms=target_O,
                    signature=classes,
                    project_root=PROJECT_ROOT,
                    info=info,
                    skipped_axioms=skipped_axioms,
                    spec=spec,
                )
    except Exception as exc:
        return handle_run_error(exc, spec, PROJECT_ROOT)
    return True


def _run_learning(
    oracle: Oracle,
    settings: LearnerSettings,
    *,
    verbose: bool = False,
    events_jsonl: str | None = None,
) -> tuple[LearningResult, float, OracleSnapshot]:
    """Run ``learn_el_terminology`` on *oracle* and capture elapsed time and oracle snapshot."""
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
    stats = OracleSnapshot.from_oracle(oracle)
    return result, elapsed, stats


def run_and_report(
    oracle: Oracle,
    settings: LearnerSettings = LearnerSettings(),
    *,
    verbose: bool = False,
    o_reasoner: Callable[[GCI], bool] | None = None,
    info: OntologyInfo | None = None,
    target_axioms: set[GCI] | None = None,
    skipped_axioms: list[str] | None = None,
    spec: ReportSpec = ReportSpec(),
) -> set[GCI]:
    """Run ``learn_el_terminology`` on *oracle*, score H, print the report,
    optionally save H, and write structured JSON output."""
    result, elapsed, stats = _run_learning(
        oracle, settings, verbose=verbose, events_jsonl=spec.events_jsonl,
    )
    return evaluate_and_report(
        result,
        stats,
        elapsed,
        H_MQ=oracle.h_reasoner,
        O_MQ=o_reasoner or oracle.MQ,
        target_axioms=target_axioms if target_axioms is not None else oracle.axioms,
        signature=oracle.signature,
        project_root=PROJECT_ROOT,
        info=info,
        skipped_axioms=skipped_axioms,
        spec=spec,
    )


if __name__ == "__main__":
    sys.exit(main())
