"""
Tests for run.py, utils/experiment/reporting.py, and utils/experiment/evaluation.score_against_reference.

1  learned H — an axiom of O is unmarked, a GCI O entails is marked *, one O does not entail ✗
2  the run report's line of counterexample outcomes, in a fixed order, only the kinds that occur
3  the query report: MQs by step in the algorithm's order, model calls by step, a QUERIES json line
4  answers cut off while reasoning are reported, also through the PAC wrapper (the inner oracle's count)
5  structured result.json and per-round events.jsonl output
6  in-run reference scoring (with firm subset and reviewed list) and eq_proposals
7  a reference scoring error is recorded without failing a completed run or losing H
8  run.main dispatches to run_reasoner / run_llm and returns 0/1 exit codes
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

import run
from utils.experiment import cli, reporting
from utils.experiment.reporting import ReportSpec
from learner.el_types import ELConcept, GCI
from learner.el_algorithm import EventKind, LearnerSettings, LearningResult, RoundEvent
from learner.oracles.base import Oracle

from el_helpers import FunctionReasoner

A, B, C = (ELConcept(frozenset({n})) for n in "ABC")


def _result(H):
    """What learn_el_terminology returns, for a learn replaced in a test: H, ended complete."""
    return LearningResult(set(H), RoundEvent(eq=0, event=EventKind.COMPLETE, H=frozenset(H),
                                             mq_count=0, eq_count=0))


def test_1_learned_h_tags(monkeypatch, capsys):
    axiom, derivable, unsound = GCI(A, B), GCI(A, ELConcept(frozenset({"A", "B"}))), GCI(C, A)
    H = {axiom, derivable, unsound}
    monkeypatch.setattr(
        run,
        "learn_el_terminology",
        lambda oracle, settings, on_round=None: _result(H),
    )
    oracle = SimpleNamespace(
        mq_count=0, eq_count=0, axioms={axiom}, signature={"A", "B", "C"},
        h_reasoner=lambda gci: gci in H,
    )
    entailed = {axiom, derivable}
    run.run_and_report(oracle, verbose=False, o_reasoner=lambda gci: gci in entailed)
    out = capsys.readouterr().out
    assert f"      {axiom}\n" in out
    assert f"    * {derivable}\n" in out
    assert f"    ✗ {unsound}\n" in out
    assert "Redundant axioms (entailed but not primitive): 1" in out
    assert "Unsound axioms (not entailed by O): 1" in out
    assert f"extra:   {unsound}" in out


def test_2_outcomes_line():
    from collections import Counter
    line = reporting.format_outcomes(Counter({"false accepted": 1, "unusable": 30, "true accepted": 8}))
    assert line.startswith("Counterexample attempts: unusable 30 · true accepted 8 · false accepted 1")
    assert "not seen by the learner" in line


def test_3_query_report():
    stats = {
        ("saturation", "MQ"): {
            "asked": 4, "cached": 1, "generated": 3, "prompt_tokens": 300,
            "new_tokens": 6, "seconds": 1.5,
        },
        ("EQ", "EQ (judge)"): {
            "asked": 1, "cached": 0, "generated": 1, "prompt_tokens": 900,
            "new_tokens": 2, "seconds": 0.5,
        },
    }
    oracle = SimpleNamespace(mq_by_step={"saturation": 4, "Phase 1": 2}, query_stats=stats)
    lines = reporting.query_report(oracle, 12.3)
    assert lines[0] == "Learning took 12 s.  MQs by step: Phase 1 2 · saturation 4"
    rows = [line.split()[0] for line in lines[3:-1]]
    assert rows == ["EQ", "saturation", "total"]                           # in the algorithm's order
    assert lines[-2].split()[1:] == ["5", "1", "4", "1200", "8", "2.0", "0.50"]
    record = json.loads(lines[-1][len("QUERIES "):])
    assert record["mq_by_step"] == {"saturation": 4, "Phase 1": 2}
    assert record["model_calls"][0] == {
        "step": "EQ", "query": "EQ (judge)", "asked": 1, "cached": 0,
        "generated": 1, "prompt_tokens": 900, "new_tokens": 2, "seconds": 0.5,
    }
    assert reporting.query_report(SimpleNamespace(), 0)[0] == "Learning took 0 s.  MQs by step: none"


def test_4_cut_off_count_reported(monkeypatch, capsys):
    monkeypatch.setattr(run, "learn_el_terminology", lambda oracle, settings, **kwargs: _result(set()))
    llm = SimpleNamespace(
        mq_count=0, eq_count=0, axioms=set(), signature={"A"},
        h_reasoner=lambda gci: False, truncated=3,
    )
    run.run_and_report(llm, verbose=False, o_reasoner=lambda gci: True)
    assert "cut off while reasoning: 3" in capsys.readouterr().out


def test_5_result_json_and_events_jsonl(tmp_path):
    axiom = GCI(A, B)

    class TinyOracle(Oracle):
        def __init__(self):
            super().__init__()
            self.axioms = {axiom}
            self._h = FunctionReasoner(lambda H, gci: gci in H or gci.lhs == gci.rhs)

        @property
        def signature(self):
            return {"A", "B"}

        def _MQ(self, gci):
            return gci == axiom or gci.lhs == gci.rhs

        def _EQ(self, H):
            return None if axiom in H else axiom

        @property
        def h_reasoner(self):
            return self._h

    res_path = tmp_path / "out" / "run.result.json"
    ev_path = tmp_path / "out" / "run.events.jsonl"
    run.run_and_report(
        TinyOracle(),
        LearnerSettings(phase1=False),
        verbose=False,
        spec=ReportSpec(
            result_json=str(res_path),
            events_jsonl=str(ev_path),
            run_meta={"oracle": "reasoner", "ontology": "tiny.owl", "seed": 0},
        ),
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
    assert result["ended"] == {"event": "complete", "reason": None, "eq": 1}

    events = [json.loads(ln) for ln in ev_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [e["event"] for e in events] == ["learned", "complete"]
    assert events[0]["H_axioms"] == [str(axiom)]
    assert events[-1]["H_size"] == 1 and "elapsed_seconds" in events[-1]


def test_6_in_run_reference_scoring_and_proposals(tmp_path):
    from utils.el.owl_parser import save_ontology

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
            self._h = FunctionReasoner(
                lambda H, gci: gci.lhs == gci.rhs or (ab in H and gci.rhs == B and "A" in gci.lhs.atoms))
            self.eq_proposals = [{"eq": 1, "attempt": 1, "gci": str(ab), "decision": "accepted", "true": True}]

        @property
        def signature(self):
            return {"A", "B", "C"}

        def _MQ(self, gci):
            return gci == ab or gci.lhs == gci.rhs

        def _EQ(self, H):
            return None if ab in H else ab

        @property
        def h_reasoner(self):
            return self._h

    res_path = tmp_path / "run.result.json"
    run.run_and_report(
        MiniOracle(),
        LearnerSettings(phase1=False),
        verbose=False,
        spec=ReportSpec(
            result_json=str(res_path),
            score_reference=str(ref_path),
            score_firm=str(firm_path),
            reviewed_statements_path=str(rev_path),
        ),
    )
    doc = json.loads(res_path.read_text(encoding="utf-8"))
    assert "score_reviewed" in doc
    sr = doc["score_reviewed"]
    assert sr["f1"] == 1.0 and sr["excluded"] > 0 and sr["unreviewed"] == []
    assert len(sr["reference_hash"]) == 16
    assert doc["eq_proposals"] == [{"eq": 1, "attempt": 1, "gci": str(ab), "decision": "accepted", "true": True}]


def test_7_reference_scoring_error_keeps_completed_run(tmp_path, capsys):
    """A failing reference score (here: malformed reviewed JSON) is recorded under
    score_reviewed; the run stays "completed" and H is still saved."""
    from utils.el.owl_parser import save_ontology

    ab = GCI(A, B)
    ref_path = tmp_path / "ref.owl"
    rev_path = tmp_path / "reviewed.json"
    save_ontology({ab}, str(ref_path))
    rev_path.write_text("[not json", encoding="utf-8")

    class MiniOracle(Oracle):
        def __init__(self):
            super().__init__()
            self.axioms = {ab}
            self._h = FunctionReasoner(
                lambda H, gci: gci.lhs == gci.rhs or (ab in H and gci.rhs == B and "A" in gci.lhs.atoms))

        @property
        def signature(self):
            return {"A", "B"}

        def _MQ(self, gci):
            return gci == ab or gci.lhs == gci.rhs

        def _EQ(self, H):
            return None if ab in H else ab

        @property
        def h_reasoner(self):
            return self._h

    res_path = tmp_path / "run.result.json"
    out_path = tmp_path / "h.owl"
    run.run_and_report(
        MiniOracle(),
        LearnerSettings(phase1=False),
        verbose=False,
        spec=ReportSpec(
            output=str(out_path),
            result_json=str(res_path),
            score_reference=str(ref_path),
            reviewed_statements_path=str(rev_path),
        ),
    )
    doc = json.loads(res_path.read_text(encoding="utf-8"))
    assert doc["status"] == "completed"
    assert doc["learned_H"]["dl"] == [str(ab)]
    assert doc["score_reviewed"]["error"].startswith("JSONDecodeError")
    assert "reference_hash" not in doc["score_reviewed"]
    assert out_path.is_file()
    assert "Reference scoring failed" in capsys.readouterr().out


def test_8_cli_main_dispatch_and_exit_codes(monkeypatch):
    seen = {}

    def fake_reasoner(args, spec):
        seen["reasoner"] = (args, spec)
        return True

    def fake_llm(args, query_settings, spec):
        seen["llm"] = (args, query_settings, spec)
        return False

    monkeypatch.setattr(run, "run_reasoner", fake_reasoner)
    monkeypatch.setattr(run, "run_llm", fake_llm)

    rc = run.main(["--ontology", "ontologies/medical.ttl", "--seed", "3", "--output", "out.ttl", "--no-phase1"])
    assert rc == 0
    args, spec = seen["reasoner"]
    assert args.ontology == "ontologies/medical.ttl" and args.seed == 3 and not args.verbose
    assert args.no_phase1
    assert spec.output.endswith(os.path.join("ontologies", "learned", "out.ttl"))
    assert spec.run_meta["oracle"] == "reasoner" and spec.run_meta["backend"] is None

    rc_llm = run.main(["--oracle", "signature", "--model", "/models/Qwen3-14B/", "--no-thinking", "--repair"])
    assert rc_llm == 1
    args, query_settings, spec = seen["llm"]
    assert args.oracle == "signature" and not args.thinking and query_settings.max_new_tokens == 1024
    assert args.repair and spec.run_meta["model"] == "Qwen3-14B" and spec.run_meta["backend"] == "vllm"

    with pytest.raises(SystemExit):
        run.main(["--oracle", "signature"])  # missing --model


def test_9_run_llm_closes_h_reasoner_on_model_load_error(monkeypatch, tmp_path):
    import utils.reasoning.elk_reasoner as elk_mod
    import utils.reasoning.java_utils as java_mod
    import learner.oracles.llm_oracle as llm_mod
    from learner.oracles.llm_oracle import QuerySettings
    from utils.el.owl_parser import save_ontology

    onto = tmp_path / "tiny.owl"
    save_ontology({GCI(A, B)}, str(onto))

    created = []

    class FakeReasoner:
        def __init__(self, classpath):
            self.closed = False
            created.append(self)

        def load_ontology(self, path):
            return java_mod.OntologyInfo(classes=frozenset({"A", "B"}), roles=frozenset(), top=False, size=1)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

    def failing_oracle(*args, **kwargs):
        raise RuntimeError("model failed to load")

    monkeypatch.setattr(java_mod, "build_classpath", lambda _: "cp")
    monkeypatch.setattr(elk_mod, "ELKReasoner", FakeReasoner)
    monkeypatch.setattr(llm_mod, "LLMOracle", failing_oracle)

    parser = cli.build_parser()
    args = parser.parse_args(["--oracle", "signature", "--ontology", str(onto), "--model", "stub"])
    ok = run.run_llm(args, QuerySettings())
    assert ok is False
    # Only h_reasoner was created; o_reasoner is deferred until after learning.
    assert len(created) == 1
    assert created[0].closed


def test_10_run_llm_defers_o_reasoner_until_after_learning(monkeypatch, tmp_path):
    import utils.reasoning.elk_reasoner as elk_mod
    import utils.reasoning.java_utils as java_mod
    import learner.oracles.llm_oracle as llm_mod
    from learner.oracles.llm_oracle import QuerySettings
    from utils.el.owl_parser import save_ontology

    ab = GCI(A, B)
    onto = tmp_path / "tiny.owl"
    res_path = tmp_path / "result.json"
    save_ontology({ab}, str(onto))

    timeline: list[str] = []

    class FakeReasoner:
        def __init__(self, classpath):
            self.role = "h_reasoner" if not timeline else "o_reasoner"
            timeline.append(f"start:{self.role}")

        def load_ontology(self, path):
            timeline.append(f"load:{self.role}")
            return java_mod.OntologyInfo(classes=frozenset({"A", "B"}), roles=frozenset(), top=False, size=1)

        def __call__(self, gci):
            return gci == ab

        def entails(self, gci):
            return gci == ab

        def __enter__(self):
            return self

        def __exit__(self, *args):
            timeline.append(f"close:{self.role}")

    class FakeLLMOracle:
        def __init__(self, *, signature, roles, h_reasoner, **kwargs):
            assert "truth" not in kwargs
            self.signature = signature
            self.h_reasoner = h_reasoner
            self.mq_count = 1
            self.eq_count = 1
            self.axioms = set()
            self.eq_outcomes = {"accepted": 1, "unusable": 1}
            self.eq_proposals = [{"eq": 1, "attempt": 2, "gci": str(ab), "decision": "accepted"}]
            timeline.append("oracle:init")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            timeline.append("oracle:close")

    def fake_learn(oracle, settings, **kwargs):
        timeline.append("learn")
        return _result({ab})

    monkeypatch.setattr(java_mod, "build_classpath", lambda _: "cp")
    monkeypatch.setattr(elk_mod, "ELKReasoner", FakeReasoner)
    monkeypatch.setattr(llm_mod, "LLMOracle", FakeLLMOracle)
    monkeypatch.setattr(run, "learn_el_terminology", fake_learn)

    parser = cli.build_parser()
    args = parser.parse_args([
        "--oracle", "signature", "--ontology", str(onto), "--model", "stub",
        "--result-json", str(res_path),
    ])
    assert run.run_llm(args, QuerySettings(), ReportSpec(result_json=str(res_path))) is True
    assert timeline == [
        "start:h_reasoner",
        "oracle:init",
        "learn",
        "oracle:close",
        "start:o_reasoner",
        "load:o_reasoner",
        "close:o_reasoner",
        "close:h_reasoner",
    ]
    doc = json.loads(res_path.read_text(encoding="utf-8"))
    assert doc["eq_outcomes"] == {"unusable": 1, "true accepted": 1}
    assert doc["eq_proposals"] == [{"eq": 1, "attempt": 2, "gci": str(ab), "decision": "accepted", "true": True}]
