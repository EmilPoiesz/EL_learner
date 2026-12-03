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

from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Callable, Iterable

from learner.el_types import GCI, rhs_conjuncts
from utils.el.el_syntax import all_statements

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


def _resolve(path: str, project_root: str) -> str:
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
) -> dict:
    """Score *H* against a secondary reference ontology (e.g. a human-reviewed reference),
    optionally excluding consequences that depend on debatable axioms absent from *firm_path*,
    and listing extra conjuncts not yet in *reviewed_statements_path*."""
    from utils.reasoning.elk_reasoner import ELKReasoner
    from utils.reasoning.java_utils import build_classpath

    ref_abs = _resolve(reference_path, project_root)
    firm_abs = _resolve(firm_path, project_root) if firm_path else None

    reviewed: set[str] | None = None
    if reviewed_statements_path:
        rev_abs = _resolve(reviewed_statements_path, project_root)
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
        if firm_abs:
            with ELKReasoner(cp) as F:
                F.load_ontology(firm_abs)
                excluded = {
                    g for g in all_statements(ref_info.classes, ref_info.roles, ref_info.top)
                    if R.entails(g) and not F.entails(g)
                }
        score = score_ontology(R.entails, H_MQ, ref_info.classes, ref_info.roles, ref_info.top, exclude=excluded)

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
