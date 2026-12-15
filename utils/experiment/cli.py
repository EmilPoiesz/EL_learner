"""
Command-line interface, JSON ``--config`` merging, and settings builders for ``run.py``.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import TYPE_CHECKING

from learner.el_algorithm import LearnerSettings
from learner.repair import HypothesisRepairer
from utils.experiment.reporting import ReportSpec
from utils.llm.llm_backend import API_BACKENDS, BACKENDS

if TYPE_CHECKING:
    from learner.oracles.llm_oracle import QuerySettings

# Legacy oracle kind alias still accepted.
ORACLE_ALIASES = {"parametric": "signature"}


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

    learner_grp.add_argument(
        "--refutations-to-persist", type=int, default=1, metavar="K",
        help="With --repair: refutations a statement needs before its refutation lasts the run "
             "(default 1: every refutation does; above 1, one below K is lifted before the next EQ).",
    )
    learner_grp.add_argument(
        "--prune-fillers", action=argparse.BooleanOptionalAction, default=False,
        help="With --repair: prune only the refuted sub-parts inside existential fillers "
             "instead of dropping the whole existential conjunct.",
    )

    # --- LLMOracle options ---
    llm_grp = parser.add_argument_group("LLMOracle options")
    llm_grp.add_argument(
        "--model", default=None,
        help="Model name or local path (HuggingFace/local path for vllm/hf, or model ID for API backends; "
             "needed with --oracle signature).",
    )
    llm_grp.add_argument(
        "--device", default="cpu",
        help="Inference device: cpu, cuda, or mps (used with --backend hf).",
    )
    llm_grp.add_argument(
        "--backend", choices=list(BACKENDS), default="vllm",
        help="LLM inference backend: 'vllm' (default GPU with prefix caching), 'hf' (HuggingFace "
             "pipeline on CPU/MPS), or 'api' (remote OpenAI-compatible HTTP API).",
    )
    llm_grp.add_argument(
        "--api-base", default=None, metavar="URL",
        help="Base URL for --backend api (default: LLM_API_BASE or https://gpt.uio.no/api/v1).",
    )
    llm_grp.add_argument(
        "--api-key-env", default=None, metavar="VAR",
        help="Name of the environment variable (or .env entry) holding the API key (default: LLM_API_KEY).",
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
        "--thinking", action=argparse.BooleanOptionalAction, default=True,
        help="Enable hybrid reasoning in the chat template (default: on; --no-thinking passes enable_thinking=False).",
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
        "--eq-override-refuted", action=argparse.BooleanOptionalAction, default=False,
        help="Let the EQ check ask the model even when a proposal implies a refuted statement in R; "
             "on confirmation, release those refutations from R.",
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
    if args.refutations_to_persist < 1:
        parser.error("--refutations-to-persist must be at least 1")
    if args.refutations_to_persist != 1 and not args.repair:
        parser.error("--refutations-to-persist needs --repair")
    if args.prune_fillers and not args.repair:
        parser.error("--prune-fillers needs --repair")
    # For remote API configs, allow 'model' in JSON to satisfy --model without repeating it on the CLI.
    if args.model is None and config_resolved is not None and args.backend in API_BACKENDS:
        cfg_model = config_resolved.get("model")
        if isinstance(cfg_model, str) and cfg_model:
            args.model = cfg_model
    args._config_resolved = config_resolved
    return args


# ---------------------------------------------------------------------------
# Settings builders
# ---------------------------------------------------------------------------

def learner_settings(args: argparse.Namespace) -> LearnerSettings:
    """Build ``LearnerSettings`` from parsed CLI arguments (``parse_args`` already
    refused ``--repair`` with the reasoner, whose answers H never contradicts)."""
    return LearnerSettings(
        max_eqs=LearnerSettings.max_eqs if args.max_eqs is None else args.max_eqs,
        phase1=not args.no_phase1,
        max_failed_eqs=args.max_failed_eqs,
        reuse_counterexamples=args.reuse_counterexamples,
        saturation=args.saturation,
        repair=(HypothesisRepairer(refutations_to_persist=args.refutations_to_persist,
                                   prune_fillers=args.prune_fillers)
                if args.repair and (args.refutations_to_persist != 1 or args.prune_fillers)
                else args.repair),
    )


def query_settings(args: argparse.Namespace) -> QuerySettings:
    """Build ``QuerySettings`` for ``LLMOracle`` from parsed CLI arguments."""
    from learner.oracles.llm_oracle import EQSettings, MQSettings, QuerySettings

    max_new_tokens = QuerySettings.max_new_tokens if args.max_new_tokens is None else args.max_new_tokens
    return QuerySettings(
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
            override_refuted=args.eq_override_refuted,
        ),
        temperature=args.temperature,
        max_new_tokens=max_new_tokens,
        seed=args.seed or 0,
    )


def build_run_meta(args: argparse.Namespace) -> dict:
    """Build top-level run metadata recorded in ``result.json``."""
    model_meta = None
    if args.model:
        if args.backend in API_BACKENDS:
            model_meta = args.model
        else:
            model_meta = os.path.basename(args.model.rstrip("/"))
    meta = {
        "oracle": args.oracle,
        "backend": args.backend if args.oracle == "signature" else None,
        "ontology": args.ontology,
        "seed": args.seed,
        "model": model_meta,
        "config_path": args.config,
        "config_resolved": getattr(args, "_config_resolved", None),
    }
    if args.oracle == "signature" and args.backend in API_BACKENDS and args.api_base:
        meta["api_base"] = args.api_base
    return meta


def report_spec(args: argparse.Namespace, project_root: str) -> ReportSpec:
    """Bundle output paths, reference scoring options, and run metadata from *args*."""
    output = args.output
    if output and os.sep not in output and "/" not in output:
        output = os.path.join(project_root, "ontologies", "learned", output)
    return ReportSpec(
        output=output,
        result_json=args.result_json,
        events_jsonl=args.events_jsonl,
        run_meta=build_run_meta(args),
        score_reference=args.score_reference,
        score_firm=args.score_firm,
        reviewed_statements_path=args.reviewed_statements,
    )
