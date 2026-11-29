"""
Tests for demo.py's run report.

1  learned H — an axiom of O is unmarked, a GCI O entails is marked *, one O does not entail ✗
2  the run report's line of counterexample outcomes, in a fixed order, only the kinds that occur
3  the query report: MQs by step in the algorithm's order, model calls by step, a QUERIES json line
4  answers cut off while reasoning are reported, also through the PAC wrapper (the inner oracle's count)
"""

from __future__ import annotations

from types import SimpleNamespace

import demo
from learner.el_algorithm import ELConcept, GCI

A, B, C = (ELConcept(frozenset({n})) for n in "ABC")


def test_1_learned_h_tags(monkeypatch, capsys):
    axiom, derivable, unsound = GCI(A, B), GCI(A, ELConcept(frozenset({"A", "B"}))), GCI(C, A)
    H = {axiom, derivable, unsound}
    monkeypatch.setattr(demo, "learn_el_terminology", lambda oracle, max_iterations, precomputation, max_failed_eqs, reuse_counterexamples, saturation="paper", repair=False, repair_majority=False, repair_at_once=False, refuted_per_repair=False, repair_until_confirmed=False: H)
    oracle = SimpleNamespace(
        mq_count=0, eq_count=0, axioms={axiom}, signature={"A", "B", "C"},
        make_H_MQ=lambda H: lambda gci: gci in H,
    )
    entailed = {axiom, derivable}
    demo._run_and_report(oracle, verbose=False, judge=lambda gci: gci in entailed)
    out = capsys.readouterr().out
    assert f"      {axiom}\n" in out
    assert f"    * {derivable}\n" in out
    assert f"    ✗ {unsound}\n" in out
    assert "Redundant axioms (entailed but not primitive): 1" in out
    assert "Unsound axioms (not entailed by O): 1" in out
    assert f"extra:   {unsound}" in out


def test_2_outcomes_line():
    from collections import Counter
    line = demo.format_outcomes(Counter({"false accepted": 1, "unusable": 30, "true accepted": 8}))
    assert line.startswith("Counterexample attempts: unusable 30 · true accepted 8 · false accepted 1")
    assert "not seen by the learner" in line


def test_3_query_report():
    import json
    stats = {("saturation", "MQ"): {"asked": 4, "cached": 1, "generated": 3, "prompt_tokens": 300,
                                    "new_tokens": 6, "seconds": 1.5},
             ("EQ", "EQ (judge)"): {"asked": 1, "cached": 0, "generated": 1, "prompt_tokens": 900,
                                    "new_tokens": 2, "seconds": 0.5}}
    inner = SimpleNamespace(mq_by_step={"saturation": 4, "Phase 1": 2}, query_stats=stats)
    lines = demo.query_report(SimpleNamespace(inner=inner), 12.3)    # PAC: the inner oracle's
    assert lines[0] == "Learning took 12 s.  MQs by step: Phase 1 2 · saturation 4"
    rows = [line.split()[0] for line in lines[3:-1]]
    assert rows == ["EQ", "saturation", "total"]                       # in the algorithm's order
    assert lines[-2].split()[1:] == ["5", "1", "4", "1200", "8", "2.0", "0.50"]
    record = json.loads(lines[-1][len("QUERIES "):])
    assert record["mq_by_step"] == {"saturation": 4, "Phase 1": 2}
    assert record["model_calls"][0] == {"step": "EQ", "query": "EQ (judge)", "asked": 1, "cached": 0,
                                        "generated": 1, "prompt_tokens": 900, "new_tokens": 2, "seconds": 0.5}
    assert demo.query_report(SimpleNamespace(), 0)[0] == "Learning took 0 s.  MQs by step: none"


def test_4_cut_off_count_through_pac(monkeypatch, capsys):
    monkeypatch.setattr(demo, "learn_el_terminology", lambda oracle, **kwargs: set())
    for wrapped in (False, True):
        llm = SimpleNamespace(mq_count=0, eq_count=0, axioms=set(), signature={"A"},
                              make_H_MQ=lambda H: lambda gci: False, truncated=3)
        # PAC: a wrapper without a count of its own around the LLM oracle.
        oracle = SimpleNamespace(**{k: v for k, v in vars(llm).items() if k != "truncated"}, inner=llm) \
            if wrapped else llm
        demo._run_and_report(oracle, verbose=False, judge=lambda gci: True)
        assert "cut off while reasoning: 3" in capsys.readouterr().out


def test_5_result_json_and_events_jsonl(tmp_path):
    import json
    from learner.el_algorithm import Oracle

    axiom = GCI(A, B)

    class TinyOracle(Oracle):
        def __init__(self):
            super().__init__()
            self.axioms = {axiom}
            self._H: set[GCI] = set()

        @property
        def signature(self):
            return {"A", "B"}

        def _MQ(self, gci):
            return gci == axiom or gci.lhs == gci.rhs

        def _EQ(self, H):
            return None if axiom in H else axiom

        def make_H_MQ(self, H):
            return lambda gci: gci in H or gci.lhs == gci.rhs

        def on_H_add(self, gci):
            self._H.add(gci)

    res_path = tmp_path / "out" / "run.result.json"
    ev_path = tmp_path / "out" / "run.events.jsonl"
    demo._run_and_report(
        TinyOracle(), verbose=False, precomputation=False,
        result_json=str(res_path), events_jsonl=str(ev_path),
        run_meta={"oracle": "reasoner", "ontology": "tiny.owl", "seed": 0},
    )

    result = json.loads(res_path.read_text(encoding="utf-8"))
    assert result["schema_version"] == 1
    assert result["status"] == "completed"
    assert result["ontology"] == "tiny.owl"
    assert result["learned_H"]["dl"] == [str(axiom)]
    assert result["learned_H"]["manchester"] == ["A SubClassOf B"]
    assert result["learned_H"]["missing"] == []
    assert result["learned_H"]["extra"] == []
    assert result["score_O"]["f1"] == 1.0
    assert result["eq_calls"] == 2

    events = [json.loads(ln) for ln in ev_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [e["event"] for e in events] == ["learned", "complete"]
    assert events[0]["H_axioms"] == [str(axiom)]
    assert events[-1]["H_size"] == 1 and "elapsed_seconds" in events[-1]


def test_6_in_run_reference_scoring_and_proposals(tmp_path):
    import json
    from utils.owl_parser import save_ontology
    from learner.el_algorithm import Oracle

    ab, bc = GCI(A, B), GCI(B, C)
    ref_path = tmp_path / "ref.owl"
    firm_path = tmp_path / "firm.owl"
    rev_path = tmp_path / "reviewed.json"
    save_ontology({ab, bc}, str(ref_path))
    save_ontology({ab}, str(firm_path))
    rev_path.write_text(json.dumps([str(bc)]), encoding="utf-8")

    class MiniOracle(Oracle):
        def __init__(self):
            super().__init__()
            self.axioms = {ab}
            self.eq_proposals = [{"eq": 1, "attempt": 1, "gci": str(ab), "decision": "accepted", "true": True}]

        @property
        def signature(self):
            return {"A", "B", "C"}

        def _MQ(self, gci):
            return gci == ab or gci.lhs == gci.rhs

        def _EQ(self, H):
            return None if ab in H else ab

        def make_H_MQ(self, H):
            return lambda gci: gci.lhs == gci.rhs or (ab in H and gci.rhs == B and "A" in gci.lhs.atoms)

        def on_H_add(self, gci):
            pass

    res_path = tmp_path / "run.result.json"
    demo._run_and_report(
        MiniOracle(), verbose=False, precomputation=False,
        result_json=str(res_path),
        score_reference=str(ref_path), score_firm=str(firm_path),
        reviewed_statements_path=str(rev_path),
    )
    doc = json.loads(res_path.read_text(encoding="utf-8"))
    assert "score_reviewed" in doc
    sr = doc["score_reviewed"]
    assert sr["f1"] == 1.0 and sr["excluded"] > 0 and sr["unreviewed"] == []
    assert len(sr["reference_hash"]) == 16
    assert doc["eq_proposals"] == [{"eq": 1, "attempt": 1, "gci": str(ab), "decision": "accepted", "true": True}]
