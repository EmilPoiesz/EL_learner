#!/usr/bin/env python3
"""
run.py — CLI entry point and session driver for the EL ontology learner
(``paper-reproduction`` branch: original ExactLearner-LLM paper prompts + PAC-sampling EQs).

Usage
-----
  # ReasonerOracle (default, ELK)
  python run.py
  python run.py --ontology ontologies/animals.owl --eq pac
  python run.py -v

  # Reproduce ExactLearner-LLM: signature only, paper prompts, PAC-sampling EQs
  python run.py --oracle signature --ontology ontologies/animals.owl \\
                --prompt paper-advanced --eq pac --model <hf-model> --device cuda

  # LLMOracle grounded with the target ontology's axioms in the system prompt
  python run.py --oracle axioms --ontology ontologies/animals.owl --model <hf-model>

  # From a JSON run configuration (utils/config_schema.py)
  python run.py --config run.json --ontology ontologies/animals.owl --seed 0 --model <hf-model>
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from typing import TYPE_CHECKING, Callable

from learner.el_algorithm import learn_el_terminology
from learner.el_types import GCI, role_names
from learner.oracles.base import Oracle
from utils.reporting import (
    build_error_payload,
    build_result_payload,
    make_events_writer,
    print_result_report,
    query_report,
    section,
    write_json_atomic,
)

if TYPE_CHECKING:
    from utils.java_utils import OntologyInfo

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Legacy oracle kind aliases still accepted.
ORACLE_ALIASES = {"taught": "axioms", "parametric": "signature"}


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

def _wrap_with_pac(
    oracle: Oracle,
    epsilon: float,
    delta: float,
    seed: int | None,
    info: OntologyInfo,
) -> Oracle:
    """Wrap *oracle* in PAC-sampling equivalence queries over the ontology as the
    OWL API reads it (*info*): its roles, owl:Thing when mentioned, and upstream's h."""
    from learner.oracles.pac_oracle import PACOracle

    pac = PACOracle(
        oracle,
        roles=set(info.roles),
        epsilon=epsilon,
        delta=delta,
        hypothesis_size=info.size,
        seed=seed or 0,
        top=info.top,
    )
    s = pac.sampler
    print(
        f"  EQ       : PAC sampling, ε={epsilon} δ={delta} seed={s.seed}, "
        f"|X|={s.instance_space_size}, budget {s.budget} statements (h={info.size})"
        + (", owl:Thing among the concept names" if info.top else "")
    )
    return pac


def run_and_report(
    oracle: Oracle,
    *,
    verbose: bool = False,
    output: str | None = None,
    judge: Callable[[GCI], bool] | None = None,
    info: OntologyInfo | None = None,
    max_eqs: int | None = None,
    precomputation: bool = True,
    max_failed_eqs: int = 0,
    reuse_counterexamples: bool = False,
    saturation: str = "paper",
    result_json: str | None = None,
    events_jsonl: str | None = None,
    run_meta: dict | None = None,
    score_reference: str | None = None,
    score_firm: str | None = None,
    reviewed_statements_path: str | None = None,
) -> set[GCI]:
    """Run ``learn_el_terminology`` on *oracle*, score H, print the report,
    optionally save H, and write structured JSON output."""
    # With PAC sampling the sample budget bounds the run; every counterexample is
    # one iteration, so a cap of 50 would cut a yes-biased LLM's run short.
    max_iterations = 100_000 if getattr(oracle, "sampler", None) is not None else 50
    if max_eqs is not None:
        max_iterations = max_eqs
    if not verbose:
        logging.disable(logging.INFO)
    start = time.perf_counter()
    learn_kwargs: dict = {}
    if events_jsonl is not None:
        learn_kwargs["on_round"] = make_events_writer(events_jsonl, start)
    try:
        H = learn_el_terminology(
            oracle,
            max_iterations=max_iterations,
            precomputation=precomputation,
            max_failed_eqs=max_failed_eqs,
            reuse_counterexamples=reuse_counterexamples,
            saturation=saturation,
            **learn_kwargs,
        )
    finally:
        logging.disable(logging.NOTSET)

    # Before scoring, which may ask the oracle again.
    elapsed = time.perf_counter() - start
    queries = query_report(oracle, elapsed)

    mq_calls = oracle.mq_count
    eq_calls = oracle.eq_count
    # A reasoning model cut off before </think> (LLMOracle.truncated): read as no answer.
    # PAC: the inner LLM oracle's count (the wrapper has none).
    truncated = getattr(getattr(oracle, "inner", oracle), "truncated", 0)

    target_O = oracle.axioms
    H_MQ = oracle.make_H_MQ(H)
    O_MQ = judge or oracle.MQ
    extra = [g for g in H if not O_MQ(g)]            # soundness:    O ⊨ H
    missing = [g for g in target_O if not H_MQ(g)]   # completeness: H ⊨ O
    redundant = [g for g in H if g not in target_O and g not in extra]

    # The original ExactLearner-LLM's score: H vs O on every statement of four shapes.
    from utils.evaluation import score_against_reference, score_ontology

    if info is not None:
        score = score_ontology(O_MQ, H_MQ, info.classes, info.roles, info.top)
    else:
        score = score_ontology(O_MQ, H_MQ, oracle.signature, role_names(target_O))

    ref_score = None
    if score_reference:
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

    print_result_report(
        oracle,
        H,
        target_O,
        missing,
        extra,
        redundant,
        score,
        queries,
        mq_calls,
        eq_calls,
        truncated,
        ref_score=ref_score,
        score_reference=score_reference,
        score_firm=score_firm,
    )

    if output:
        from utils.owl_parser import save_ontology

        save_ontology(H, output)
        print(f"\n  Saved learned ontology to: {output}")

    if result_json:
        payload = build_result_payload(
            oracle=oracle,
            H=H,
            target_O=target_O,
            missing=missing,
            extra=extra,
            redundant=redundant,
            score=score,
            queries=queries,
            elapsed=elapsed,
            mq_calls=mq_calls,
            eq_calls=eq_calls,
            truncated=truncated,
            project_root=PROJECT_ROOT,
            run_meta=run_meta,
            ref_score=ref_score,
        )
        write_json_atomic(result_json, payload)

    return H


def _handle_run_error(exc: Exception, result_json: str | None, run_meta: dict | None) -> bool:
    print(f"\n  ✗  Failed: {exc}")
    if result_json:
        write_json_atomic(result_json, build_error_payload(exc, PROJECT_ROOT, run_meta))
    return False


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
            learner_oracle = (
                _wrap_with_pac(oracle, args.epsilon, args.delta, args.seed, oracle.info)
                if args.eq == "pac" else oracle
            )
            run_and_report(
                learner_oracle,
                verbose=args.verbose,
                output=output,
                info=oracle.info,
                max_eqs=args.max_eqs,
                precomputation=not args.no_precompute,
                max_failed_eqs=args.max_failed_eqs,
                reuse_counterexamples=args.reuse_counterexamples,
                saturation=args.saturation,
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


def run_llm(
    args: argparse.Namespace,
    max_new_tokens: int,
    output: str | None,
    run_meta: dict,
) -> bool:
    """Run the EL learner backed by a local language model (``LLMOracle``) + ``PACOracle``."""
    from learner.oracles.llm_oracle import LLMOracle
    from utils.hypothesis_reasoner import HypothesisReasoner
    from utils.java_utils import build_classpath

    ontology_path = _resolve_path(args.ontology)
    java_dir = os.path.join(PROJECT_ROOT, "java")
    include_axioms = args.oracle == "axioms"
    thinking = not args.no_thinking
    precomputation = not args.no_precompute

    mode = "axioms" if include_axioms else "signature"
    section(f"EL Learner — LLMOracle ({mode} + PAC)  ({args.model})")
    print(f"\n  Ontology : {args.ontology}")
    print(f"  Device   : {args.device}")
    print(f"  Backend  : {args.backend}")
    print(f"  Prompt   : {args.prompt}")
    print(f"  Max new tokens : {max_new_tokens}")
    if args.temperature > 0:
        print(f"  Sampling : temperature {args.temperature}, Ollama's defaults, seed {args.seed or 0}")
    if not precomputation:
        print("  Phase 1  : skipped, H starts empty (no MQ per pair of concept names)")
    if args.reuse_counterexamples:
        print("  Reuse    : a counterexample H still misses is processed again before the next EQ")
    if args.saturation != "paper":
        print("  Saturate : names tried general first by H's hierarchy; candidates H rules out are not asked")
    if not thinking:
        print("  Thinking : off (enable_thinking=False in the chat template)")

    classpath = build_classpath(java_dir)
    print("\n  Starting ELK H-reasoner …")
    h_reasoner = HypothesisReasoner(classpath)
    print("  H-reasoner ready.")

    print(f"\n  Loading model '{args.model}' …")
    try:
        with HypothesisReasoner(classpath) as judge:
            info = judge.load_ontology(ontology_path)
            with LLMOracle(
                model_name_or_path=args.model,
                signature=set(info.classes),
                roles=set(info.roles),
                h_reasoner=h_reasoner,
                ontology_path=ontology_path,
                include_axioms=include_axioms,
                prompt_style=args.prompt,
                device=args.device,
                verbose=args.verbose,
                temperature=args.temperature,
                seed=args.seed or 0,
                thinking=thinking,
                backend=args.backend,
                max_new_tokens=max_new_tokens,
            ) as oracle:
                print("  Model loaded.")
                print(f"  Σ = {sorted(oracle.signature)}")
                print(f"  Roles = {sorted(info.roles)}")
                learner_oracle = _wrap_with_pac(oracle, args.epsilon, args.delta, args.seed, info)
                print()
                run_and_report(
                    learner_oracle,
                    verbose=args.verbose,
                    output=output,
                    judge=judge,
                    info=info,
                    max_eqs=args.max_eqs,
                    precomputation=precomputation,
                    max_failed_eqs=args.max_failed_eqs,
                    reuse_counterexamples=args.reuse_counterexamples,
                    saturation=args.saturation,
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


def _fraction(text: str, below: float | None = None) -> float:
    """A number > 0 (and < *below*): PAC's ε and δ (0 divides by zero, δ ≥ 1 has no log)."""
    value = float(text)
    if not value > 0 or (below is not None and value >= below):
        raise argparse.ArgumentTypeError(
            f"expected a number > 0{f' and < {below:g}' if below is not None else ''}, not {text}"
        )
    return value


def build_parser() -> argparse.ArgumentParser:
    """CLI argument parser (utils/config_schema.py's catalogue mirrors its LLM options)."""
    parser = argparse.ArgumentParser(
        description="EL ontology learner (paper-reproduction branch: paper prompts + PAC sampling).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--oracle", type=_oracle_kind, choices=["reasoner", "axioms", "signature"], default="reasoner",
        help="Oracle backend: 'reasoner' (Java/ELK); 'axioms' (LLM with the ontology's axioms in its prompt); "
             "'signature' (LLM given only the ontology's concept and role names, as in the paper).  "
             "The old names 'taught' and 'parametric' still work.",
    )
    parser.add_argument(
        "--eq", choices=["pac", "oracle"], default="pac",
        help="Equivalence queries: PAC sampling ('pac', default; required for LLM oracles) "
             "or the reasoner's own exact EQ ('oracle', --oracle reasoner only).",
    )
    parser.add_argument(
        "--max-eqs", type=int, default=None, metavar="N",
        help="Stop after N equivalence queries (default: 50 for ELK, or the PAC budget).",
    )
    parser.add_argument(
        "--max-failed-eqs", type=int, default=0, metavar="N",
        help="Tolerate N consecutive failed EQs before learning stops (default 0).",
    )
    parser.add_argument(
        "--saturation", choices=["paper", "hierarchy"], default="paper",
        help="How the learner saturates a right side ('paper': alphabetical order; 'hierarchy': H-ordered).",
    )
    parser.add_argument(
        "--reuse-counterexamples", action=argparse.BooleanOptionalAction, default=False,
        help="Reprocess a counterexample without an EQ while H still misses it after an extending round.",
    )
    parser.add_argument(
        "--no-thinking", action="store_true",
        help="Pass enable_thinking=False to the chat template to switch hybrid reasoning off.",
    )
    parser.add_argument(
        "--thinking", dest="no_thinking", action="store_false",
        help="Thinking on after all, when a config (or an earlier flag) turns it off.",
    )
    parser.add_argument(
        "--no-precompute", action="store_true",
        help="Skip Phase 1 (the MQ for every ordered pair of concept names) so H starts empty.",
    )
    parser.add_argument(
        "--precompute", dest="no_precompute", action="store_false",
        help="Run Phase 1 after all, when a config (or an earlier flag) skips it.",
    )
    parser.add_argument("--epsilon", type=_fraction, default=0.2, help="PAC accuracy ε, > 0.")
    parser.add_argument(
        "--delta", type=lambda t: _fraction(t, below=1.0), default=0.1,
        help="PAC confidence δ, > 0 and < 1.",
    )

    # --- ReasonerOracle options ---
    reasoner_grp = parser.add_argument_group("ReasonerOracle options")
    reasoner_grp.add_argument(
        "--seed", type=int, default=0,
        help="Seed for PAC sampling (--eq pac), LLM sampling (--temperature > 0), or oracle skills.",
    )
    reasoner_grp.add_argument(
        "--ontology", default="ontologies/animals.owl",
        help="Path to the target ontology file (.ttl Turtle or .owl RDF/XML).",
    )

    # --- LLMOracle options ---
    llm_grp = parser.add_argument_group("LLMOracle options")
    llm_grp.add_argument(
        "--model", default=None,
        help="HuggingFace model name or local path (needed with --oracle axioms/signature).",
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
        help="Generation budget per LLM query.  Unset: 2, upstream's maxTokens for its True/False prompts.",
    )
    llm_grp.add_argument(
        "--prompt", choices=["paper-simple", "paper-advanced", "paper-nl-simple", "paper-nl-advanced"],
        default="paper-advanced",
        help="Original ExactLearner-LLM MQ prompt style (Manchester or natural language).",
    )
    llm_grp.add_argument(
        "--temperature", type=float, default=0.0, metavar="T",
        help="0 (default): greedy decoding.  Above 0: sample at T with Ollama's other defaults, seeded by --seed.",
    )

    # --- Shared ---
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument(
        "--output", default=None, metavar="FILE",
        help="Save the learned ontology to FILE (.ttl for Turtle, .owl/.xml for RDF/XML).",
    )
    parser.add_argument(
        "--config", default=None, metavar="FILE",
        help="A run configuration (JSON, utils/config_schema.py): its settings become the "
             "flags above, and flags given here override them.",
    )
    parser.add_argument(
        "--result-json", default=None, metavar="FILE",
        help="Write a structured JSON summary of the completed (or failed) run to FILE.",
    )
    parser.add_argument(
        "--events-jsonl", default=None, metavar="FILE",
        help="Flush one structured JSON event line per EQ round (including minimised H) to FILE.",
    )
    parser.add_argument(
        "--score-reference", default=None, metavar="FILE",
        help="Optional secondary reference ontology (.owl/.ttl) to score learned H against in-run.",
    )
    parser.add_argument(
        "--score-firm", default=None, metavar="FILE",
        help="Optional firm subset of --score-reference; statements entailed by reference but not "
             "firm are excluded from the reference score as debatable.",
    )
    parser.add_argument(
        "--reviewed-statements", default=None, metavar="FILE",
        help="Optional JSON list of already-reviewed DL statements (used with --score-reference).",
    )
    return parser


def parse_args(parser: argparse.ArgumentParser, argv: list[str] | None = None) -> argparse.Namespace:
    """The command line, with --config's settings placed before the flags given."""
    argv = sys.argv[1:] if argv is None else list(argv)
    known, _ = parser.parse_known_args(argv)
    args = parser.parse_args(argv) if not known.config else _parse_with_config(parser, known.config, argv)
    if args.oracle in ("axioms", "signature") and args.eq != "pac":
        parser.error("LLM oracles on the paper-reproduction branch require --eq pac")
    return args


def _parse_with_config(parser: argparse.ArgumentParser, path: str, argv: list[str]) -> argparse.Namespace:
    """The command line after --config's settings (the flags given win)."""
    from utils import config_schema

    try:
        config = config_schema.load(path)
        args = parser.parse_args(config_schema.to_argv(config) + argv)
        config_schema.check_run(config, args.ontology, args.seed, argv)
        prompts = config_schema.value(config, "oracle.mq.prompt")
        if isinstance(prompts, list) and args.prompt not in prompts:
            raise config_schema.ConfigError(
                f"oracle.mq.prompt: {args.prompt} is not in the config ({', '.join(prompts)})"
            )
    except config_schema.ConfigError as exc:
        parser.error(f"--config {path}: {exc}")
    return args


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parse_args(parser, argv)

    output = args.output
    if output and os.sep not in output and "/" not in output:
        output = os.path.join(PROJECT_ROOT, "ontologies", "learned", output)

    config_resolved = None
    if args.config:
        from utils import config_schema

        config_resolved = config_schema.load(args.config)

    run_meta = {
        "oracle": args.oracle,
        "backend": args.backend if args.oracle in ("axioms", "signature") else None,
        "ontology": args.ontology,
        "seed": args.seed,
        "model": os.path.basename(args.model.rstrip("/")) if args.model else None,
        "prompt": args.prompt,
        "config_path": args.config,
        "config_resolved": config_resolved,
    }

    ok = True
    if args.oracle == "reasoner":
        ok = run_reasoner(args, output, run_meta)
    elif args.oracle in ("axioms", "signature"):
        if not args.model:
            parser.error("--model is needed with an LLM oracle (axioms, signature)")
        max_new_tokens = 2 if args.max_new_tokens is None else args.max_new_tokens
        ok = run_llm(args, max_new_tokens, output, run_meta)

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
