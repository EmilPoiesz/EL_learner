"""
Evaluation of a learned ontology H against the target O, as the original
ExactLearner-LLM scores its results (``org.analysis.ResultAnalyzer`` with
``OntologyManipulator.getAllPossibleAxiomsCombinationsOWL``).

Every statement of four shapes over the signature is checked against O and
against H, and the two are compared as a binary classification with "O entails
it" as the positive class:

  1. A ⊑ B            A ≠ B                          cn·(cn−1)
  2. A ⊓ B ⊑ C        {A, B} unordered, A ≠ B, C ∉ {A, B}   C(cn,2)·(cn−2)
  3. B ⊑ ∃r.A                                       cn²·rn
  4. ∃r.A ⊑ B                                       cn²·rn

For animals.owl (17 concept names, 4 roles) that is 4624 statements, 272 of
them entailed by O; the paper's Mistral recall of 271/272 = 0.99632 fits.

Upstream takes the names from the OWL API's class signature, which holds
owl:Thing whenever the file mentions it (football.owl: ``Game ⊑ owl:Thing``).
``top`` adds ⊤ as one more name to match: football then has 1050 statements,
163 entailed, as upstream counts.  Pass the names of ``OntologyInfo`` and an
O-entailment over the raw file (``load_ontology``) to get upstream's counts
for generations.owl too (7000 statements, 1159 entailed).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable, Sequence

from learner.el_types import GCI, rhs_conjuncts
from utils.el.el_syntax import all_statements, gci_names

if TYPE_CHECKING:
    from learner.el_algorithm import RoundEvent
    from learner.oracles.base import Oracle
    from utils.reasoning.java_utils import OntologyInfo

logger = logging.getLogger(__name__)
_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])


@dataclass
class OntologyScore:
    tp: int = 0   # O entails, H entails
    fn: int = 0   # O entails, H does not
    fp: int = 0   # O does not, H entails
    tn: int = 0   # neither

    @property
    def total(self) -> int:
        return self.tp + self.fn + self.fp + self.tn

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.total if self.total else float("nan")

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan")

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan")

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if self.tp else 0.0

    def to_dict(self, *, entailed_key: str = "entailed_by_O") -> dict:
        """Serialize score metrics to a JSON-friendly dict."""
        return {
            "total": self.total,
            entailed_key: self.tp + self.fn,
            "tp": self.tp,
            "fn": self.fn,
            "fp": self.fp,
            "tn": self.tn,
            "accuracy": round(self.accuracy, 6),
            "recall": round(self.recall, 6),
            "precision": round(self.precision, 6),
            "f1": round(self.f1, 6),
        }


def score_ontology(
    O_entails: Callable[[GCI], bool],
    H_entails: Callable[[GCI], bool],
    classes: Iterable[str],
    roles: Iterable[str],
    top: bool = False,
    exclude: Callable[[GCI], bool] | set[GCI] | None = None,
) -> OntologyScore:
    """Compare H with O on every statement of ``all_statements``, optionally skipping
    statements matched by *exclude* (a set of GCIs or a predicate)."""
    score = OntologyScore()
    skip = (exclude.__contains__ if isinstance(exclude, (set, frozenset)) else exclude)
    for gci in all_statements(classes, roles, top):
        if skip is not None and skip(gci):
            continue
        o, h = O_entails(gci), H_entails(gci)
        if o and h:
            score.tp += 1
        elif o:
            score.fn += 1
        elif h:
            score.fp += 1
        else:
            score.tn += 1
    return score


def reference_fingerprint(
    reference_path: str,
    firm_path: str | None = None,
    reviewed_statements: Iterable[str] | None = None,
) -> str:
    """Short SHA-256 fingerprint of a reference ontology, optional firm subset, and
    optional set of reviewed statement strings — changes whenever any of them is updated."""
    h = hashlib.sha256()
    with open(reference_path, "rb") as f:
        h.update(b"ref\0")
        h.update(f.read())
    if firm_path:
        with open(firm_path, "rb") as f:
            h.update(b"\0firm\0")
            h.update(f.read())
    if reviewed_statements is not None:
        h.update(b"\0reviewed\0")
        for s in sorted(set(reviewed_statements)):
            h.update(s.encode("utf-8"))
            h.update(b"\n")
    return h.hexdigest()[:16]


def resolve_path(path: str, project_root: str = _PROJECT_ROOT) -> str:
    """Resolve *path*: absolute as-is, existing relative path from CWD, else under *project_root*."""
    if os.path.isabs(path):
        return path
    if os.path.exists(path):
        return os.path.abspath(path)
    return os.path.join(project_root, path)


def score_against_reference(
    H: set[GCI],
    H_MQ: Callable[[GCI], bool],
    O_MQ: Callable[[GCI], bool],
    reference_path: str,
    firm_path: str | None = None,
    reviewed_statements_path: str | None = None,
    project_root: str = _PROJECT_ROOT,
    *,
    top: bool | None = None,
) -> dict:
    """Score *H* against a secondary reference ontology (e.g. a human-reviewed reference),
    optionally excluding consequences that depend on debatable axioms absent from *firm_path*,
    and listing extra conjuncts not yet in *reviewed_statements_path*.

    When *top* is given (e.g. the base ontology ``O``'s ``info.top``), that controls whether
    ``owl:Thing`` is included as a class in ``all_statements``, so adding a debatable domain
    axiom mentioning ``owl:Thing`` to the reference file does not expand the statement grid.
    """
    from utils.reasoning.elk_reasoner import ELKReasoner
    from utils.reasoning.java_utils import build_classpath

    ref_abs = resolve_path(reference_path, project_root)
    firm_abs = resolve_path(firm_path, project_root) if firm_path else None

    reviewed: set[str] | None = None
    if reviewed_statements_path:
        rev_abs = resolve_path(reviewed_statements_path, project_root)
        if os.path.isfile(rev_abs):
            with open(rev_abs, encoding="utf-8") as f:
                data = json.load(f)
            reviewed = {str(x) for x in data} if isinstance(data, list) else set()
        else:
            logger.warning("Reviewed statements file not found: %s", rev_abs)

    cp = build_classpath(os.path.join(project_root, "java"))
    excluded: set[GCI] = set()
    with ELKReasoner(cp) as R:
        ref_info = R.load_ontology(ref_abs)
        use_top = ref_info.top if top is None else top
        if firm_abs:
            with ELKReasoner(cp) as F:
                F.load_ontology(firm_abs)
                excluded = {
                    g for g in all_statements(ref_info.classes, ref_info.roles, use_top)
                    if R.entails(g) and not F.entails(g)
                }
        score = score_ontology(R.entails, H_MQ, ref_info.classes, ref_info.roles, use_top, exclude=excluded)

    extra_conj = {
        part
        for g in H
        for c in rhs_conjuncts(g.rhs)
        if not O_MQ(part := GCI(g.lhs, c))
    }
    reviewed_set = reviewed or set()
    unreviewed = sorted(str(g) for g in extra_conj if str(g) not in reviewed_set)
    ref_hash = reference_fingerprint(ref_abs, firm_abs, reviewed)
    return {
        "reference": reference_path,
        "firm": firm_path,
        "reference_hash": ref_hash,
        "excluded": len(excluded),
        **score.to_dict(entailed_key="entailed_by_ref"),
        "unreviewed": unreviewed,
    }


@dataclass(frozen=True)
class OracleSnapshot:
    """Immutable snapshot of an oracle's post-run counts, telemetry, and diagnostics.

    Captured immediately after learning (before closing ``LLMOracle`` or running
    post-hoc scoring) so evaluation and reporting never depend on a live or closed
    oracle instance.
    """

    mq_calls: int = 0
    eq_calls: int = 0
    mq_by_step: dict[str, int] = field(default_factory=dict)
    query_stats: dict[tuple[str, str], dict] = field(default_factory=dict)
    truncated: int = 0
    refuted: tuple[str, ...] = ()
    skipped_axioms: tuple[str, ...] = ()
    eq_outcomes: dict[str, int] | None = None
    eq_proposals: tuple[dict, ...] | None = None

    @classmethod
    def from_oracle(
        cls,
        oracle: object,
        *,
        skipped_axioms: Iterable[str] | None = None,
    ) -> "OracleSnapshot":
        """Extract a pure value snapshot from *oracle* (an ``Oracle`` or test stub)."""
        raw_outcomes = getattr(oracle, "eq_outcomes", None)
        raw_proposals = getattr(oracle, "eq_proposals", None)
        raw_skipped = skipped_axioms if skipped_axioms is not None else getattr(oracle, "skipped_axioms", ())
        return cls(
            mq_calls=getattr(oracle, "mq_count", 0),
            eq_calls=getattr(oracle, "eq_count", 0),
            mq_by_step=dict(getattr(oracle, "mq_by_step", {})),
            query_stats={
                k: dict(v) for k, v in (getattr(oracle, "query_stats", None) or {}).items()
            },
            truncated=getattr(oracle, "truncated", 0),
            refuted=tuple(str(n) for n in getattr(oracle, "refuted", ())),
            skipped_axioms=tuple(raw_skipped),
            eq_outcomes=dict(raw_outcomes) if raw_outcomes else None,
            eq_proposals=tuple(dict(p) for p in raw_proposals) if raw_proposals is not None else None,
        )


@dataclass(frozen=True)
class RunOutcome:
    """Evaluated results of a completed learning run, consumed by console and JSON reporters."""

    H: set[GCI]
    target_O: set[GCI]
    missing: list[GCI]
    extra: list[GCI]
    redundant: list[GCI]
    score: OntologyScore
    elapsed: float
    stats: OracleSnapshot
    ended: RoundEvent | None = None
    ref_score: dict | None = None
    eq_outcomes: dict[str, int] | None = None
    eq_proposals: list[dict] | None = None
    repairs: tuple[dict, ...] = ()           # the repair step's events (LearningResult.repairs)


def label_eq_proposals(
    source: OracleSnapshot | Oracle,
    o_reasoner: Callable[[GCI], bool] | None,
) -> tuple[dict[str, int], list[dict] | None]:
    """Label recorded counterexample proposals against *o_reasoner* post-run.

    Returns ``(eq_outcomes, eq_proposals)`` where accepted/rejected counts are split into
    ``true/false accepted/rejected`` and each proposal gains ``"true": bool``.  When
    *source* has no proposals (e.g. ``ReasonerOracle``) or *o_reasoner* is None, returns
    the raw records unchanged.
    """
    snapshot = source if isinstance(source, OracleSnapshot) else OracleSnapshot.from_oracle(source)
    raw_outcomes = snapshot.eq_outcomes
    raw_proposals = snapshot.eq_proposals
    if raw_proposals is None or o_reasoner is None:
        outcomes = dict(raw_outcomes) if raw_outcomes else {}
        return outcomes, (list(raw_proposals) if raw_proposals is not None else None)

    from utils.el.el_syntax import parse_dl_gci

    outcomes: dict[str, int] = {
        k: v for k, v in (raw_outcomes or {}).items()
        if k not in ("accepted", "rejected")
    }
    labelled: list[dict] = []
    for rec in raw_proposals:
        if "true" in rec:
            true = bool(rec["true"])
            entry = dict(rec)
        else:
            true = bool(o_reasoner(parse_dl_gci(rec["gci"])))
            entry = {**rec, "true": true}
        labelled.append(entry)
        decision = rec.get("decision")
        if decision in ("accepted", "rejected"):
            key = f"{'true' if true else 'false'} {decision}"
            outcomes[key] = outcomes.get(key, 0) + 1
    return outcomes, labelled


def score_run(
    H: set[GCI],
    *,
    H_MQ: Callable[[GCI], bool],
    O_MQ: Callable[[GCI], bool],
    target_O: set[GCI],
    signature: set[str],
    stats: OracleSnapshot,
    elapsed: float,
    ended: RoundEvent | None,
    repairs: Sequence[dict] = (),
    project_root: str = _PROJECT_ROOT,
    info: OntologyInfo | None = None,
    score_reference: str | None = None,
    score_firm: str | None = None,
    reviewed_statements_path: str | None = None,
) -> RunOutcome:
    """Evaluate learned *H* against target *O* (and an optional reviewed reference)."""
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
        score = score_ontology(O_MQ, H_MQ, signature, roles)

    ref_score = None
    if score_reference:
        # A bad reference (missing file, malformed reviewed JSON, ELK error) must not turn a
        # finished run into status "error" and lose H: record the error and carry on.
        try:
            ref_score = score_against_reference(
                H, H_MQ, O_MQ,
                score_reference, score_firm, reviewed_statements_path,
                project_root=project_root,
                top=info.top if info is not None else None,
            )
        except Exception as exc:
            ref_score = {
                "reference": score_reference,
                "firm": score_firm,
                "error": f"{type(exc).__name__}: {exc}",
            }

    eq_outcomes, eq_proposals = label_eq_proposals(stats, O_MQ)

    return RunOutcome(
        H=H,
        target_O=target_O,
        missing=missing,
        extra=extra,
        redundant=redundant,
        score=score,
        elapsed=elapsed,
        stats=stats,
        ended=ended,
        ref_score=ref_score,
        eq_outcomes=eq_outcomes,
        repairs=tuple(repairs),
        eq_proposals=eq_proposals,
    )
