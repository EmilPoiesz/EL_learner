#!/usr/bin/env python3
"""
run.py — CLI entry point and session driver for the EL ontology learner.

Parses CLI flags (and optional JSON configs from ``utils/config_schema.py``),
wires up the selected oracle (``ReasonerOracle`` or ``LLMOracle``, optionally
wrapped in ``PACOracle``), runs ``learn_el_terminology``, evaluates the learned
hypothesis via ``utils/evaluation.py``, and emits reports via ``utils/reporting.py``.

Usage
-----
  # ReasonerOracle (default, ELK)
  python run.py
  python run.py --ontology ontologies/medical.ttl
  python run.py -v

  # LLMOracle with the ontology's axioms in the system prompt (--oracle axioms)
  python run.py --oracle axioms --ontology ontologies/medical.ttl --model <hf-model>
  python run.py --oracle axioms --ontology ontologies/medical.ttl --model <hf-model> --backend hf --device mps

  # As the original ExactLearner-LLM paper: signature from the ontology, axioms
  # withheld, its prompts and True/False answers, PAC-sampling equivalence queries
  python run.py --oracle signature --ontology ontologies/animals.owl \\
                --prompt paper-advanced --eq pac --model <hf-model> --device cuda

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

from learner.el_algorithm import GCI, Oracle, learn_el_terminology
from utils.reporting import (
    build_error_payload,
    build_result_payload,
    make_events_writer,
    print_repairs,
    print_result_report,
    query_report,
    section,
    write_json_atomic,
)

if TYPE_CHECKING:
    from learner.oracles.llm_oracle import EQSettings
    from utils.java_utils import OntologyInfo

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# The oracle kinds' names before 2026-11-11, still accepted.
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

def _wrap_with_eq(
    oracle: Oracle,
    eq: str,
    epsilon: float,
    delta: float,
    seed: int | None,
    info: OntologyInfo,
) -> Oracle:
    """Wrap *oracle* in PAC-sampling equivalence queries when ``eq == "pac"``, over
    the ontology as the OWL API reads it (*info*): its roles, owl:Thing as a concept
    name when the file mentions it, and upstream's h."""
    if eq != "pac":
        return oracle
    from learner.oracles.pac import PACOracle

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
    repair: bool = False,
    repair_majority: bool = False,
    repair_at_once: bool = False,
    refuted_per_repair: bool = False,
    repair_until_confirmed: bool = False,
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
            repair=repair,
            repair_majority=repair_majority,
            repair_at_once=repair_at_once,
            refuted_per_repair=refuted_per_repair,
            repair_until_confirmed=repair_until_confirmed,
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
    # Not an axiom of O, but O entails it.  Only these are derivable: an LLM oracle
    # can also put GCIs in H that O does not entail (the extra ones).
    redundant = [g for g in H if g not in target_O and g not in extra]

    print_repairs(oracle, refuted_per_repair)

    # The original ExactLearner-LLM's score: H vs O on every statement of four shapes.
    from utils.evaluation import score_against_reference, score_ontology
    from learner.oracles.pac import role_names

    if info is not None:
        score = score_ontology(O_MQ, H_MQ, info.classes, info.roles, info.top)
    else:
        score = score_ontology(O_MQ, H_MQ, oracle.signature, role_names(target_O))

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
            refuted_per_repair=refuted_per_repair,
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
            run_and_report(
                _wrap_with_eq(oracle, args.eq, args.epsilon, args.delta, args.seed, oracle.info),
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
    eq_settings: EQSettings,
    max_new_tokens: int,
    output: str | None,
    run_meta: dict,
) -> bool:
    """Run the EL learner backed by a local language model (``LLMOracle``) over an ontology
    file, scored against it."""
    from learner.oracles.hypothesis_reasoner import HypothesisReasoner
    from learner.oracles.llm_oracle import LLMOracle
    from utils.java_utils import build_classpath

    ontology_path = _resolve_path(args.ontology)
    java_dir = os.path.join(PROJECT_ROOT, "java")
    include_axioms = args.oracle == "axioms"
    thinking = not args.no_thinking
    precomputation = not args.no_precompute

    mode = "axioms" if include_axioms else "signature"
    section(f"EL Learner — LLMOracle (grounded / {mode})  ({args.model})")
    print(f"\n  Ontology : {args.ontology}")
    print(f"  Device   : {args.device}")
    print(f"  Backend  : {args.backend}")
    print(f"  Prompt   : {args.prompt}")
    if max_new_tokens is not None:
        print(f"  Max new tokens : {max_new_tokens}")
    if args.temperature > 0:
        print(f"  Sampling : temperature {args.temperature}, Ollama's defaults, seed {args.seed or 0}")
    if args.eq == "oracle":
        language = "natural language" if args.prompt.startswith("paper-nl") else "Manchester syntax"
        print(
            f"  EQ       : the LLM, {eq_settings.describe(args.seed or 0)} ({language})"
            + (f", at most {args.max_eqs}" if args.max_eqs is not None else "")
        )
    if not precomputation:
        print("  Phase 1  : skipped, H starts empty (no MQ per pair of concept names)")
    if args.max_failed_eqs:
        print(f"  Stopping : after {args.max_failed_eqs + 1} EQs in a row without a usable answer")
    if args.reuse_counterexamples:
        print("  Reuse    : a counterexample H still misses is processed again before the next EQ")
    if args.saturation != "paper":
        print("  Saturate : names tried general first by H's hierarchy; candidates H rules out are not asked")
    if args.repair:
        print(
            "  Repair   : proposals that follow from H are used to find and weaken wrong GCIs"
            + (
                f"; its questions sampled afresh at temperature {args.repair_temperature} (never from the cache)"
                if args.repair_temperature > 0
                else ""
            )
            + ("; a denied part is asked again, refuted by a majority of 3" if args.repair_majority else "")
            + ("; run at once, during the EQ (an EQ that changed H ends)" if args.repair_at_once else "")
            + ("; refutations kept only for the repair that made them" if args.refuted_per_repair else "")
            + ("; repeated until α follows from confirmed parts" if args.repair_until_confirmed else "")
        )
    if not thinking:
        print("  Thinking : off (enable_thinking=False in the chat template)")
    if args.mq_asked_as != "paper":
        print("  MQs      : asked as the counterexample check is (Phase 1 and refinement)")

    classpath = build_classpath(java_dir)
    print("\n  Starting ELK H-reasoner …")
    h_reasoner = HypothesisReasoner(classpath)
    print("  H-reasoner ready.")

    print(f"\n  Loading model '{args.model}' …")
    try:
        # The judge reasons over the ontology file as the OWL API reads it, which is
        # also where the signature, the roles and the PAC budget's h come from.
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
                eq_settings=eq_settings,
                truth=judge,   # labels proposals in the log; never used for learning
                thinking=thinking,
                repair_temperature=args.repair_temperature,
                mq_asked_as=args.mq_asked_as,
                backend=args.backend,
                max_new_tokens=max_new_tokens,
            ) as oracle:
                print("  Model loaded.")
                print(f"  Σ = {sorted(oracle.signature)}")
                print(f"  Roles = {sorted(info.roles)}")
                learner_oracle = _wrap_with_eq(oracle, args.eq, args.epsilon, args.delta, args.seed, info)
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
                    repair=args.repair,
                    repair_majority=args.repair_majority,
                    repair_at_once=args.repair_at_once,
                    refuted_per_repair=args.refuted_per_repair,
                    repair_until_confirmed=args.repair_until_confirmed,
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
        description="EL ontology learner.  Choose an oracle backend with --oracle.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--oracle", type=_oracle_kind, choices=["reasoner", "axioms", "signature"], default="reasoner",
        help="Oracle backend: 'reasoner' (Java/ELK); 'axioms' (LLM with the ontology's axioms in its prompt); "
             "'signature' (LLM given only the ontology's concept and role names, answering "
             "from its own knowledge, as in the paper).  'axioms' and 'signature' are scored "
             "against --ontology.  The old names 'taught' and 'parametric' still work.",
    )
    parser.add_argument(
        "--eq", choices=["oracle", "pac"], default="oracle",
        help="Equivalence queries: the oracle's own ('oracle': ELK, or the LLM judge), "
             "or PAC sampling as in the paper ('pac'; reasoner, axioms, signature).",
    )
    parser.add_argument(
        "--eq-mode", choices=["judge"], default="judge",
        help="With an LLM's own equivalence queries (--eq oracle; axioms, signature): "
             "'judge' asks yes/no whether H is complete, then for a counterexample "
             "('combined' was removed on 2026-11-26).  In the language --eq-language says.",
    )
    parser.add_argument(
        "--eq-language", choices=["style", "manchester", "nl"], default="style",
        help="With an LLM's own equivalence queries: the language of the EQ prompts and "
             "answers.  'style' (default): natural language with --prompt paper-nl-*, else "
             "Manchester syntax; 'nl': the paper's 'C is a subcategory of D' whatever the "
             "MQ prompt.",
    )
    parser.add_argument(
        "--eq-check", choices=["nl"], default="nl",
        help="With an LLM's own equivalence queries: each counterexample is checked with the "
             "paper's MQ in natural language ('nl', the only form since 2026-11-26).",
    )
    parser.add_argument(
        "--eq-check-system", choices=["s1"], default="s1",
        help="With an LLM's own equivalence queries: the system prompt of the counterexample "
             "check, 's1', the paper's simple one (the variants before it were removed on "
             "2026-11-26; learner/oracles/llm_prompts.py CHECK_SYSTEM_PROMPTS).",
    )
    parser.add_argument(
        "--eq-check-question", choices=["paper"], default="paper",
        help="With an LLM's own equivalence queries: the question of the counterexample "
             "check, the paper's MQ ('every' and 'atonce' were removed on 2026-11-26).",
    )
    parser.add_argument(
        "--eq-check-domain", choices=["off", "names"], default="off",
        help="With an LLM's own equivalence queries and a paper prompt: what the check's "
             "system prompt says about the domain.  'off': nothing; 'names': a note listing "
             "the run's concept names and roles, which come from one domain, to be read in "
             "that domain's sense (learner/oracles/llm_prompts.py domain_note).",
    )
    parser.add_argument(
        "--eq-memory", action=argparse.BooleanOptionalAction, default=False,
        help="With an LLM's own equivalence queries: list the counterexamples the check "
             "rejected at earlier EQs in every later counterexample prompt "
             "(--no-eq-memory turns a config's memory off).",
    )
    parser.add_argument(
        "--eq-explain", action=argparse.BooleanOptionalAction, default=False,
        help="With an LLM's own equivalence queries: each retry line also says what to do "
             "instead of the failed answer (no negation, only the listed names, a statement "
             "not a concept, nothing H already implies).",
    )
    parser.add_argument(
        "--eq-explain-form", action=argparse.BooleanOptionalAction, default=False,
        help="With --eq-explain: also explain '¬', inverse roles and 'Nothing' (EL has no "
             "negation, no inverse roles, no disjointness).",
    )
    parser.add_argument(
        "--eq-mask", type=int, default=0, metavar="N",
        help="With an LLM's own equivalence queries: after the first accepted "
             "counterexample, a masked phase of N accepted counterexamples, whose prompts "
             "show an empty H and leave the concepts H is about out of scope (default 0: off).",
    )
    parser.add_argument(
        "--eq-judge", action=argparse.BooleanOptionalAction, default=True,
        help="With an LLM's own equivalence queries: start each EQ with the judge's yes/no "
             "question (default). --no-eq-judge goes straight to the counterexample prompt; "
             "it needs --eq-none.",
    )
    parser.add_argument(
        "--eq-none", action=argparse.BooleanOptionalAction, default=False,
        help="With an LLM's own equivalence queries (mode judge): the counterexample prompt "
             "allows the one-word answer 'none' when the model knows nothing true that H "
             "misses; it ends learning like the judge's yes. Not offered in the masked phase.",
    )
    parser.add_argument(
        "--eq-temperature", type=float, default=0.0, metavar="T",
        help="With an LLM's own equivalence queries: sample only the counterexample "
             "prompts at T (Ollama's other defaults, seeded by --seed); the MQs, the "
             "check and the judge keep --temperature.  0 (default): as the other queries.",
    )
    parser.add_argument(
        "--eq-max-new-tokens", type=_count, default=None, metavar="N",
        help="With an LLM's own equivalence queries: the generation budget of the "
             "counterexample prompts only; the MQs, the judge and the check keep "
             "--max-new-tokens.  Unset: --max-new-tokens, but at least 128.",
    )
    parser.add_argument(
        "--eq-generation", choices=["g2b"], default="g2b",
        help="With an LLM's own equivalence queries (judge mode): how the counterexample "
             "is asked for.  Only 'g2b': examples about cars (the variants tried in "
             "cex13-cex17 were removed; learner/oracles/llm_prompts.py GENERATIONS).",
    )
    parser.add_argument(
        "--max-eqs", type=int, default=None, metavar="N",
        help="Stop after N equivalence queries (default: 50, or the PAC budget).",
    )
    parser.add_argument(
        "--eq-attempts", type=int, default=3, metavar="N",
        help="With an LLM's own equivalence queries: attempts at a usable counterexample per EQ.",
    )
    parser.add_argument(
        "--max-failed-eqs", type=int, default=0, metavar="N",
        help="Tolerate N EQs in a row "
             "without a usable answer before learning stops (default 0: stop at the first); "
             "the next EQ asks again, with the earlier failures in its prompt.  Failed EQs "
             "count towards --max-eqs.",
    )
    parser.add_argument(
        "--repair", action=argparse.BooleanOptionalAction, default=False,
        help="Not in the paper: when a counterexample proposal already follows from H, ask about "
             "the parts of the H axioms it follows from, refute the parts the teacher denies, and "
             "weaken H; refuted statements are answered no from then on.  Needs an LLM's own "
             "EQs (--oracle axioms/signature, --eq oracle).",
    )
    parser.add_argument(
        "--saturation", choices=["paper", "hierarchy"], default="paper",
        help="How the learner saturates a right side.  'paper': every name at every node, in "
             "alphabetical order.  'hierarchy' (not in the paper): names general first by H's "
             "subclass hierarchy, and a candidate H shows to be at least as specific as a rejected "
             "one is not asked.  Same result with a sound H, fewer MQs (13%% in the simulation).",
    )
    parser.add_argument(
        "--reuse-counterexamples", action=argparse.BooleanOptionalAction, default=False,
        help="Not in the paper: keep what a counterexample taught.  A ⊑ A′ is added to H "
             "when decomposition on the right moves from A to a name A′ of the root (already "
             "confirmed by O), and after a round that extended H the same counterexample is "
             "processed again, without an EQ, as long as H does not entail it.  Reused rounds "
             "don't count towards --max-eqs.",
    )
    parser.add_argument(
        "--repair-at-once", action=argparse.BooleanOptionalAction, default=False,
        help="With --repair: repair from a proposal that follows from H at once, during the EQ; "
             "if that changes H, the EQ ends and the next one shows the repaired H.",
    )
    parser.add_argument(
        "--repair-until-confirmed", action=argparse.BooleanOptionalAction, default=False,
        help="With --repair: remember the parts the model confirmed, do not ask them again, and keep "
             "disputing minimal H' that entail the proposal while it does not follow from confirmed parts alone.",
    )
    parser.add_argument(
        "--refuted-per-repair", action=argparse.BooleanOptionalAction, default=False,
        help="With --repair: the refuted statements hold only during the repair that refuted them "
             "(the list is emptied after each proposal's repair); afterwards the model is asked "
             "about them again as usual.",
    )
    parser.add_argument(
        "--repair-majority", action=argparse.BooleanOptionalAction, default=False,
        help="With --repair: a part the model denies is asked again before it is refuted; a "
             "second no refutes it, after a yes a third answer decides. Needs --repair-temperature "
             "above 0 (fresh samples).",
    )
    parser.add_argument(
        "--repair-temperature", type=float, default=0.0,
        help="With --repair: 0 (default) asks the repair step's questions like every other MQ "
             "(a question asked before is answered from the cache). Above 0: they are sampled "
             "at this temperature, from a random stream of their own, and never read from the cache.",
    )
    parser.add_argument(
        "--no-thinking", action="store_true",
        help="With an LLM over an ontology (axioms, signature): pass enable_thinking=False "
             "to the chat template, which switches a hybrid model's reasoning off (Qwen3-8B, "
             "14B, 32B); other templates ignore it.",
    )
    parser.add_argument(
        "--thinking", dest="no_thinking", action="store_false",
        help="Thinking on after all, when a config (or an earlier flag) turns it off.",
    )
    parser.add_argument(
        "--no-precompute", action="store_true",
        help="Skip Phase 1, the MQ for "
             "every ordered pair of concept names, so H starts empty and grows only from "
             "counterexamples.",
    )
    parser.add_argument(
        "--precompute", dest="no_precompute", action="store_false",
        help="Run Phase 1 after all, when a config (or an earlier flag) skips it.",
    )
    parser.add_argument("--epsilon", type=_fraction, default=0.2, help="PAC accuracy ε (with --eq pac), > 0.")
    parser.add_argument(
        "--delta", type=lambda t: _fraction(t, below=1.0), default=0.1,
        help="PAC confidence δ (with --eq pac), > 0 and < 1.",
    )

    # --- ReasonerOracle options ---
    reasoner_grp = parser.add_argument_group("ReasonerOracle options")
    reasoner_grp.add_argument(
        "--seed", type=int, default=0,
        help="Seed for the oracle skills' random choices (--oracle reasoner) "
             "and for the PAC statement sequence (--eq pac).",
    )
    reasoner_grp.add_argument(
        "--ontology", default="ontologies/animals.owl",
        help="Path to the target ontology file (.ttl Turtle or .owl RDF/XML).",
    )

    # --- LLMOracle options ---
    llm_grp = parser.add_argument_group("LLMOracle options")
    llm_grp.add_argument(
        "--model", default=None,
        help="HuggingFace model name or local path (needed with an LLM oracle).",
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
        help="Generation budget per LLM query.  Unset: 2, upstream's maxTokens for its "
             "True/False prompts.  Reasoning models need room to finish thinking before their answer.",
    )
    llm_grp.add_argument(
        "--prompt", choices=["paper-simple", "paper-advanced", "paper-nl-simple", "paper-nl-advanced"],
        default="paper-advanced",
        help="MQ prompts: the original ExactLearner-LLM's True/False prompts (default "
             "paper-advanced, the standard), the axiom in Manchester syntax or, with "
             "paper-nl-*, in its natural-language form (axioms/signature only).",
    )
    llm_grp.add_argument(
        "--mq-asked-as", choices=["paper", "check"], default="paper",
        help="With a paper prompt: ask the learner's own MQs (Phase 1, refinement) as the "
             "paper does ('paper'), or exactly as the counterexample check is asked "
             "('check': --eq-check, --eq-check-system, --eq-check-question, "
             "--eq-check-domain), so that one "
             "statement gets one answer within a run.",
    )
    llm_grp.add_argument(
        "--temperature", type=float, default=0.0, metavar="T",
        help="0 (default): greedy decoding.  Above 0: sample at T with Ollama's other "
             "defaults, as the paper's runs were answered (axioms/signature only); "
             "--seed then also seeds the sampling.",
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
             "flags above, and flags given here override them.  With several ontologies or "
             "seeds in the file, pick one with --ontology / --seed.",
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
        help="Optional JSON list of already-reviewed DL statements (used with --score-reference "
             "to report unreviewed extra statements).",
    )
    return parser


def parse_args(parser: argparse.ArgumentParser, argv: list[str] | None = None) -> argparse.Namespace:
    """The command line, with --config's settings placed before the flags given."""
    argv = sys.argv[1:] if argv is None else list(argv)
    known, _ = parser.parse_known_args(argv)
    args = parser.parse_args(argv) if not known.config else _parse_with_config(parser, known.config, argv)
    # The repair acts on counterexample proposals that already follow from H.  Only an
    # LLM's own EQs make them: ELK is never wrong and PAC sampling returns statements H
    # misses, so with either it would run and never do anything (code review 2026-11-26).
    if args.repair and (args.oracle == "reasoner" or args.eq == "pac"):
        parser.error(
            "--repair needs an LLM's own equivalence queries (--oracle axioms or signature "
            "with --eq oracle): ELK and PAC sampling never propose a statement H already implies"
        )
    if args.repair_majority and not args.repair:
        parser.error("--repair-majority needs --repair")
    if args.repair_at_once and not args.repair:
        parser.error("--repair-at-once needs --repair")
    if args.refuted_per_repair and not args.repair:
        parser.error("--refuted-per-repair needs --repair")
    if args.repair_until_confirmed and not args.repair:
        parser.error("--repair-until-confirmed needs --repair")
    if args.repair_majority and args.oracle in ("axioms", "signature") and not args.repair_temperature > 0:
        parser.error(
            "--repair-majority needs --repair-temperature above 0: at 0 the second question "
            "replays the first answer from the cache"
        )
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
        max_new_tokens = args.max_new_tokens
        if max_new_tokens is None:
            max_new_tokens = 2   # upstream's maxTokens for its True/False prompts
        from learner.oracles.llm_oracle import EQSettings   # loads transformers

        try:
            eq_settings = EQSettings(
                mode=args.eq_mode,
                language=args.eq_language,
                check=args.eq_check,
                check_system=args.eq_check_system,
                check_question=args.eq_check_question,
                check_domain=args.eq_check_domain,
                memory=args.eq_memory,
                explain=args.eq_explain,
                explain_form=args.eq_explain_form,
                mask=args.eq_mask,
                none=args.eq_none,
                judge=args.eq_judge,
                temperature=args.eq_temperature,
                generation=args.eq_generation,
                attempts=args.eq_attempts,
                max_new_tokens=args.eq_max_new_tokens,
            )
        except ValueError as exc:   # a combination the settings refuse
            parser.error(str(exc))

        ok = run_llm(args, eq_settings, max_new_tokens, output, run_meta)

    # Non-zero on failure, so scripts and batch jobs see it.
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
