"""
LLMOracle (paper-reproduction branch): an Oracle whose membership queries are
answered by a local language model (vLLM or HuggingFace via
``utils/llm_backend.py``) using the original ExactLearner-LLM prompts, with
H-entailment delegated to ``HypothesisReasoner`` (ELK).

Equivalence queries on this branch are handled by wrapping ``LLMOracle`` in
``PACOracle`` (``learner/oracles/pac_oracle.py``).
"""

from __future__ import annotations

import logging
import os
import time
from typing import Callable, Optional, TypeVar

from learner.el_types import ELConcept, GCI, conjoin, existential_key, rhs_conjuncts
from learner.oracles.base import Oracle, current_step
from learner.prompts.paper_prompts import (
    PAPER_NL_STYLES, PAPER_SYSTEM_PROMPTS, paper_is_true, upstream_gci_text,
    upstream_natural_language,
)
from utils.cache.cache import LLMCache
from utils.el_syntax import gci_names, gci_to_manchester
from utils.hypothesis_reasoner import HypothesisReasoner
from utils.llm_backend import (
    BACKENDS, LLMBackend, create_backend, sampling_params,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

PROMPT_STYLES = tuple(PAPER_SYSTEM_PROMPTS)
QUERY_STATS = ("asked", "cached", "generated", "prompt_tokens", "new_tokens", "seconds")


def desaturate(
    concept: ELConcept,
    holds: Callable[[ELConcept], bool],
    rebuild: Callable[[ELConcept], ELConcept] = lambda c: c,
) -> ELConcept:
    """Upstream's AxiomSimplifier.desaturate on one side of an MQ: in every node, each
    concept name is removed in turn, and stays removed if ``holds(whole concept without
    it)``, which the caller makes "H entails it equivalent to the original" (the paper's
    "concept simplification for H"). Names are tried in sorted order, as the OWL API
    orders an intersection's operands; nodes root first. ``rebuild`` puts a filler back
    into the whole concept."""
    atoms, existentials = set(concept.atoms), set(concept.existentials)
    node = lambda: ELConcept(atoms, existentials)
    for name in sorted(concept.atoms):
        atoms.discard(name)
        if not holds(rebuild(node())):
            atoms.add(name)
    for role, filler in sorted(concept.existentials, key=existential_key):
        def child_rebuild(f, role=role, filler=filler):
            return rebuild(ELConcept(atoms, (existentials - {(role, filler)}) | {(role, f)}))
        simplified = desaturate(filler, holds, child_rebuild)
        existentials = (existentials - {(role, filler)}) | {(role, simplified)}
    return node()


class LLMOracle(Oracle):
    """Oracle backed by a local language model for paper-style MQs and ELK for H-entailment.

    Wrap with :class:`~learner.oracles.pac_oracle.PACOracle` for PAC-sampling EQs.
    """

    def __init__(
        self,
        model_name_or_path: str,
        signature: set[str] | None,
        h_reasoner: HypothesisReasoner,
        *,
        max_new_tokens: int = 2,
        device: str | int = "cpu",
        verbose: bool = False,
        ontology_path: str | None = None,
        include_axioms: bool = True,
        prompt_style: str = "paper-advanced",
        roles: set[str] | None = None,
        temperature: float = 0.0,
        seed: int = 0,
        thinking: bool = True,
        backend: str = "vllm",
        engine: LLMBackend | None = None,
        cache: LLMCache | None = None,
    ):
        super().__init__()
        if engine is None and backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}")
        if prompt_style not in PROMPT_STYLES:
            raise ValueError(f"prompt_style must be one of {PROMPT_STYLES}, not {prompt_style!r}")
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, not {max_new_tokens}")

        self._prompt_style = prompt_style
        self._h_reasoner = h_reasoner
        self._max_new_tokens = max_new_tokens
        self._seed = seed
        self._sampling = sampling_params(temperature, seed)
        self._verbose = verbose
        self._model_name = model_name_or_path
        self.truncated = 0
        self.query_stats: dict = {}

        self._engine = engine or create_backend(
            backend,
            model_name_or_path,
            max_new_tokens=max_new_tokens,
            device=device,
            seed=seed,
            thinking=thinking,
            seeded=bool(self._sampling),
        )
        self._cache = cache if cache is not None else LLMCache(
            enabled=os.getenv("LLM_CACHE_ENABLED", "1") != "0",
            db_path=os.getenv("LLM_CACHE_DB", "llm_cache.db"),
            store_prompts=os.getenv("LLM_CACHE_STORE_PROMPTS", "0") == "1",
        )

        if ontology_path is not None:
            from utils.owl_parser import extract_ontology
            self.skipped_axioms: list[str] = []
            parsed_sig, self._O = extract_ontology(ontology_path, self.skipped_axioms)
            self._sig = set(signature) if signature is not None else parsed_sig
            self._roles: set[str] = (
                set(roles) if roles is not None
                else set().union(*(gci_names(g)[1] for g in self._O))
            )
        else:
            if signature is None:
                raise ValueError("Either 'signature' or 'ontology_path' must be provided.")
            self._sig = set(signature)
            self._O: set[GCI] | None = None
            self._roles = set(roles or ())

        with_axioms = ontology_path is not None and include_axioms
        self._system_msg = PAPER_SYSTEM_PROMPTS[prompt_style]
        if with_axioms:
            axioms = "\n".join(f"  {gci_to_manchester(g)}" for g in sorted(self._O, key=str))
            self._system_msg += f"\n\nOntology axioms:\n{axioms}"

    # ------------------------------------------------------------------
    # Oracle properties and H-entailment
    # ------------------------------------------------------------------

    @property
    def axioms(self) -> set[GCI]:
        """Parsed target axioms (available only when ``ontology_path`` was provided)."""
        if self._O is None:
            raise AttributeError("axioms is only available when ontology_path was provided.")
        return self._O

    @property
    def signature(self) -> set[str]:
        return self._sig

    def make_H_MQ(self, H: set[GCI]):
        return self._h_reasoner

    def on_H_add(self, gci: GCI) -> None:
        self._h_reasoner.add(gci)

    def start_run(self) -> None:
        """Reset per-run state while keeping the loaded model, RNG state, and answer cache."""
        super().start_run()
        self._h_reasoner.reset(set())
        self.query_stats = {}
        self.truncated = 0

    # ------------------------------------------------------------------
    # LLM query & caching
    # ------------------------------------------------------------------

    def _query(self, prompt: str, parse: Callable[[str], T], label: str = "MQ",
               axiom: str | None = None) -> T:
        """Query the backend, parse the response, and cache only parseable non-truncated replies."""
        engine = self._engine
        shown = prompt + (f"\n[AXIOM]\n{axiom}" if axiom else "")
        messages = engine.build_messages(self._system_msg, prompt)
        params = engine.cache_params(self._max_new_tokens, self._sampling)
        kind = (current_step(), label)

        cached = self._cache.get(self._model_name, messages, params)
        if cached is not None and engine.is_truncated(cached):
            logger.warning("Cached %s response was cut off while reasoning; regenerating.", label)
            cached = None
        if cached is not None:
            if self._verbose:
                print(f"\n--- {label} (CACHED) ---")
                print("[PROMPT]\n" + shown)
                print("[RESPONSE]\n" + cached)
            try:
                answer, _ = engine.extract_answer(cached)
                result = parse(answer)
                self._record(kind, asked=1, cached=1)
                return result
            except ValueError:
                logger.warning("Cached %s response does not parse; regenerating.", label)

        config = engine.generation_config(params)
        start = time.perf_counter()
        response = engine.generate(messages, config)
        seconds = time.perf_counter() - start
        self._record(kind, asked=1, generated=1, seconds=seconds, **engine.count_tokens(messages, response))

        if self._verbose:
            print(f"\n--- {label} ---")
            print("[PROMPT]\n" + shown)
            print("[RESPONSE]\n" + response)

        answer, cut_off = engine.extract_answer(response)
        if cut_off:
            self.truncated += 1
            if self._verbose:
                print("[TRUNCATED: no </think>, read as no answer]")
        result = parse(answer)

        if not cut_off:
            self._cache.set(self._model_name, messages, response, params)
        return result

    def _record(self, kind: tuple[str, str], **counts) -> None:
        stats = self.query_stats.setdefault(kind, dict.fromkeys(QUERY_STATS, 0))
        for key, value in counts.items():
            stats[key] += value

    # ------------------------------------------------------------------
    # Membership & Equivalence queries
    # ------------------------------------------------------------------

    def _MQ(self, gci: GCI) -> bool:
        """Paper membership query with H-entailment short-circuit, desaturation, and RHS splitting."""
        if self._h_reasoner(gci):
            return True
        unknown = [c for c in rhs_conjuncts(gci.rhs) if not self._h_reasoner(GCI(gci.lhs, c))]
        rhs = conjoin(unknown)
        lhs = desaturate(gci.lhs, lambda c, old=gci.lhs: self._h_reasoner(GCI(c, old)))
        rhs = desaturate(rhs, lambda c, old=rhs: self._h_reasoner(GCI(c, old)))
        nl = self._prompt_style in PAPER_NL_STYLES
        for conjunct in rhs_conjuncts(rhs):
            part = GCI(lhs, conjunct)
            text = upstream_gci_text(part)
            if nl:
                text = upstream_natural_language(text)
            if not self._query(text, parse=paper_is_true, label="MQ", axiom=gci_to_manchester(part)):
                return False
        return True

    def _EQ(self, hypothesis: set[GCI]) -> Optional[GCI]:
        raise NotImplementedError(
            "LLMOracle on the paper-reproduction branch answers MQs only; "
            "wrap it with PACOracle for equivalence queries."
        )

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        if self._engine is not None:
            self._engine.close()
        try:
            self._h_reasoner.close()
        except Exception:
            logger.debug("Error closing H-reasoner", exc_info=True)
        try:
            self._cache.close()
        except Exception:
            logger.debug("Error closing cache", exc_info=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
