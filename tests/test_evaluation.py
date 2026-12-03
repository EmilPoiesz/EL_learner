"""
test_evaluation.py
==================
The paper's ontology score (utils/experiment/evaluation.py), owl:Thing as a concept name,
and ⊤-LHS entailment in the gateway.

1  all_statements: cn(cn−1) + C(cn,2)(cn−2) + 2·cn²·rn statements; top adds ⊤ as one more name
2  the OWL API's view of each file (OntologyInfo): owl:Thing, class and role counts, and
   upstream's ontology size h (an equivalence counts once)
3  statement and entailed counts as upstream's ResultAnalyzer computes them (OWL API + ELK
   on the raw file), generations' nominals included
4  ⊤ ⊑ C: entailed when H holds it (the gateway looks for the proxy in the top node)
5  generations with ELK's own EQ: learning goes on past the parsed GCIs, which lack the
   nominal definitions, until H entails every statement O does
"""

from __future__ import annotations

import os
from math import comb

import pytest

from learner.el_types import ELConcept, GCI
from utils.el.el_syntax import all_statements
from utils.experiment.evaluation import score_ontology

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ONTOLOGIES = os.path.join(_ROOT, "ontologies")


def _count(cn: int, rn: int) -> int:
    return cn * (cn - 1) + comb(cn, 2) * (cn - 2) + 2 * cn * cn * rn


@pytest.mark.parametrize("top", [False, True])
def test_1_statement_count(top):
    statements = list(all_statements({"A", "B", "C", "D"}, {"r", "s"}, top))
    assert len(statements) == _count(4 + top, 2)
    assert len(set(statements)) == len(statements) - (comb(4, 1) * 3 if top else 0)  # ⊤ ⊓ A ⊑ C is A ⊑ C
    assert (GCI(ELConcept({"A"}), ELConcept()) in statements) == top


def _oracle(name):
    from learner.oracles.reasoner_oracle import ReasonerOracle
    return ReasonerOracle(os.path.join(_ONTOLOGIES, f"{name}.owl"),
                          gateway_jar_dir=os.path.join(_ROOT, "java"))


# Upstream's figures, from the OWL API (UpstreamCount/UpstreamH against the raw files).
@pytest.mark.parametrize("name, top, classes, roles, size", [
    ("animals", False, 17, 4, 12), ("cell", False, 22, 0, 24), ("football", True, 9, 3, 9),
    ("generations", True, 19, 4, 18), ("university", False, 7, 3, 4),
])
def test_2_ontology_info(name, top, classes, roles, size):
    with _oracle(name) as O:
        info = O.info
    assert (info.top, len(info.classes), len(info.roles), info.size) == (top, classes, roles, size)


@pytest.mark.parametrize("name, statements, entailed", [
    ("animals", 4624, 272), ("cell", 5082, 828), ("football", 1050, 163),
    ("generations", 7000, 1159), ("university", 441, 34),
])
def test_3_upstream_counts(name, statements, entailed):
    with _oracle(name) as O:
        info = O.info
        score = score_ontology(O._MQ, O._MQ, info.classes, info.roles, info.top)
    assert (score.total, score.tp) == (statements, entailed)


def test_4_top_lhs_entailment():
    from utils.reasoning.elk_reasoner import ELKReasoner
    from utils.reasoning.java_utils import build_classpath
    top, person = ELConcept(), ELConcept({"Person"})
    has_head = ELConcept(existentials={("has", ELConcept({"Head"}))})
    h = ELKReasoner(build_classpath(os.path.join(_ROOT, "java")))
    try:
        h.add(GCI(top, person))
        h.add(GCI(person, has_head))
        assert h.entails(GCI(top, person))
        assert h.entails(GCI(top, has_head))
        assert not h.entails(GCI(top, ELConcept({"Head"})))
    finally:
        h.close()


def test_5_eq_covers_axioms_outside_el():
    from learner.el_algorithm import LearnerSettings, learn_el_terminology
    with _oracle("generations") as O:
        assert O.skipped_axioms
        H = learn_el_terminology(O, LearnerSettings(max_eqs=200)).H
        info = O.info
        h = O.h_reasoner
        score = score_ontology(O._MQ, h, info.classes, info.roles, info.top)
    assert (score.fn, score.fp) == (0, 0)


def test_6_exclude_and_reference_fingerprint(tmp_path):
    from utils.experiment.evaluation import reference_fingerprint
    A, B = ELConcept({"A"}), ELConcept({"B"})
    ab = GCI(A, B)
    ba = GCI(B, A)
    s_full = score_ontology(lambda g: g == ab, lambda g: False, ["A", "B"], [])
    assert (s_full.total, s_full.fn, s_full.tn) == (2, 1, 1)
    s_excl = score_ontology(lambda g: g == ab, lambda g: False, ["A", "B"], [], exclude={ab})
    assert (s_excl.total, s_excl.fn, s_excl.tn) == (1, 0, 1)
    assert ba not in {ab}

    f1 = tmp_path / "ref.owl"
    f2 = tmp_path / "firm.owl"
    f1.write_text("ref-v1")
    f2.write_text("firm-v1")
    h1 = reference_fingerprint(str(f1), str(f2), {"A ⊑ B"})
    h2 = reference_fingerprint(str(f1), str(f2), {"A ⊑ B"})
    assert h1 == h2 and len(h1) == 16
    f1.write_text("ref-v2")
    assert reference_fingerprint(str(f1), str(f2), {"A ⊑ B"}) != h1
    f1.write_text("ref-v1")
    assert reference_fingerprint(str(f1), str(f2), {"A ⊑ B", "B ⊑ A"}) != h1


def test_7_encode_is_deterministic():
    from utils.reasoning.java_utils import encode

    c = ELConcept(
        atoms={"Zebra", "Animal", "Bird"},
        existentials={
            ("s", ELConcept({"B", "A"})),
            ("r", ELConcept({"D", "C"})),
        },
    )
    assert encode(c) == "AND:(Animal),(Bird),(Zebra),(SOME:r:(AND:(C),(D))),(SOME:s:(AND:(A),(B)))"


def test_8_java_cleanup_kills_hung_process():
    import io
    import subprocess
    from utils.reasoning.elk_reasoner import ELKReasoner
    from utils.reasoning.java_utils import start_gateway

    class HungProc:
        def __init__(self, stderr_text: bytes = b"boom"):
            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(stderr_text)
            self.terminated = False
            self.killed = False

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            if not self.killed:
                raise subprocess.TimeoutExpired("java", timeout)
            return 0

        def kill(self):
            self.killed = True

    proc = HungProc(b"startup failed")
    with pytest.raises(RuntimeError, match="startup failed"):
        start_gateway(proc, timeout=0.1)
    assert proc.terminated and proc.killed

    reasoner = ELKReasoner.__new__(ELKReasoner)
    proc2 = HungProc()
    reasoner._java_proc = proc2
    reasoner.close()
    assert proc2.terminated and proc2.killed


def test_9_missing_reviewed_statements_warns(tmp_path, caplog):
    from utils.el.owl_parser import save_ontology
    from utils.experiment.evaluation import reference_fingerprint, score_against_reference

    A, B = ELConcept({"A"}), ELConcept({"B"})
    ref_path = tmp_path / "ref.owl"
    save_ontology({GCI(A, B)}, str(ref_path))
    missing_rev = tmp_path / "does_not_exist.json"

    with caplog.at_level("WARNING", logger="utils.experiment.evaluation"):
        res = score_against_reference(
            {GCI(A, B)},
            lambda g: g == GCI(A, B),
            lambda g: False,
            str(ref_path),
            reviewed_statements_path=str(missing_rev),
        )
    assert "Reviewed statements file not found" in caplog.text
    assert res["reference_hash"] == reference_fingerprint(str(ref_path), None, None)
    assert res["unreviewed"] == [str(GCI(A, B))]
