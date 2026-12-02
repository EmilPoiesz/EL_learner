"""
Tests for utils/config_schema.py and ``run.py --config`` (paper-reproduction branch).
"""

from __future__ import annotations

import json

import pytest

import run
from utils import config_schema
from utils.config_schema import BY_KEY, OPTIONS, ConfigError

PAPER_STANDARD = {
    "experiment": "paper", "description": "ExactLearner-LLM reproduction",
    "cluster": "olivia", "model": "Mistral-7B-Instruct-v0.3",
    "ontologies": ["animals", "university"], "seeds": [0, 1, 2, 3, 4],
    "learner": {"phase1": True, "max_eqs": 50},
    "oracle": {
        "kind": "signature",
        "mq": {"prompt": "paper-advanced"},
        "eq": {"kind": "pac", "epsilon": 0.2, "delta": 0.1},
    },
}


def _write(tmp_path, config, name="run.json"):
    path = tmp_path / name
    path.write_text(json.dumps(config))
    return str(path)


def _actions():
    return {a.option_strings[0]: a for a in run.build_parser()._actions if a.option_strings}


def test_1_catalogue_matches_parser():
    actions = _actions()
    for opt in OPTIONS:
        if opt.flag is None:
            continue
        action = actions.get(opt.flag)
        assert action is not None, f"{opt.key}: run.py has no {opt.flag}"
        default = (not action.default) if opt.invert else action.default
        assert default == opt.default, f"{opt.key}: run.py's default is {action.default!r}"
        if opt.kind == "choice":
            assert set(opt.choices) <= set(action.choices), opt.key


def test_2_choices_are_the_codes():
    from learner.oracles.llm_oracle import PROMPT_STYLES
    from utils.llm_backend import BACKENDS
    choices = lambda key: list(BY_KEY[key].choices)
    assert choices("oracle.backend") == list(BACKENDS)
    assert choices("oracle.mq.prompt") == list(PROMPT_STYLES)
    for opt in OPTIONS:
        assert opt.help, opt.key
        if opt.kind == "choice":
            assert opt.choices, opt.key


@pytest.mark.parametrize("change, message", [
    ({"oracle": {"kind": "signature", "eq": {"chek": {}}}}, "oracle.eq.chek: unknown key; expected one of"),
    ({"learner": {"phase1": "no"}}, "learner.phase1: expected true or false"),
    ({"learner": {"max_eqs": -1}}, "learner.max_eqs: expected a whole number"),
    ({"seeds": []}, "seeds: expected a non-empty list"),
    ({"oracle": "signature"}, "oracle: expected an object"),
    ({"ontologies": None}, "ontologies: may not be null"),
    ({"oracle": {"kind": "signature", "temperature": "0.7"}}, "oracle.temperature: expected a number"),
])
def test_3_load_errors_name_the_key(tmp_path, change, message):
    config = {**PAPER_STANDARD, **change}
    with pytest.raises(ConfigError, match=message.replace("(", r"\(")):
        config_schema.load(_write(tmp_path, config))


def test_4_to_argv_and_cli_override(tmp_path):
    path = _write(tmp_path, PAPER_STANDARD)
    argv = config_schema.to_argv(PAPER_STANDARD)
    assert "--oracle" in argv and "--prompt" in argv and "--eq" in argv
    parser = run.build_parser()
    args = run.parse_args(parser, ["--config", path, "--ontology", "ontologies/university.owl",
                                    "--seed", "2", "--epsilon", "0.1"])
    assert (args.oracle, args.prompt, args.eq, args.epsilon) == ("signature", "paper-advanced", "pac", 0.1)
    assert (args.ontology, args.seed) == ("ontologies/university.owl", 2)
    assert run.parse_args(parser, ["--oracle", "taught"]).oracle == "axioms"
    assert run.parse_args(parser, ["--oracle", "parametric"]).oracle == "signature"


def test_5_prompt_list(tmp_path, capsys):
    many = {**PAPER_STANDARD, "oracle": {**PAPER_STANDARD["oracle"],
                                         "mq": {"prompt": ["paper-simple", "paper-nl-advanced"]}}}
    path = _write(tmp_path, many)
    assert "--prompt" not in config_schema.to_argv(many)
    pick = ["--config", path, "--ontology", "ontologies/animals.owl", "--seed", "0"]
    parser = run.build_parser()
    assert run.parse_args(parser, pick + ["--prompt", "paper-nl-advanced"]).prompt == "paper-nl-advanced"
    for extra, message in (([], "pick one with --prompt"), (["--prompt", "paper-advanced"], "not in the config")):
        with pytest.raises(SystemExit):
            run.parse_args(parser, pick + extra)
        assert message in capsys.readouterr().err


@pytest.mark.parametrize("oracle, message", [
    ({"max_new_tokens": 0}, "max_new_tokens: expected a whole number ≥ 1"),
    ({"eq": {"kind": "pac", "epsilon": 0}}, "epsilon: expected a number > 0"),
    ({"eq": {"kind": "pac", "delta": 0}}, "delta: expected a number > 0 and < 1"),
    ({"eq": {"kind": "pac", "delta": 1}}, "delta: expected a number > 0 and < 1"),
])
def test_6_invalid_bounds(tmp_path, capsys, oracle, message):
    bad = {**PAPER_STANDARD, "oracle": {**PAPER_STANDARD["oracle"], **oracle}}
    with pytest.raises(ConfigError, match=message):
        config_schema.load(_write(tmp_path, bad))
    flag, value = {"max_new_tokens": ("--max-new-tokens", "0"), "epsilon": ("--epsilon", "0"),
                   "delta": ("--delta", str(oracle.get("eq", {}).get("delta")))}[message.split(":")[0]]
    with pytest.raises(SystemExit):
        run.parse_args(run.build_parser(), [flag, value])
    assert "expected a" in capsys.readouterr().err


def test_7_llm_requires_pac_eq(capsys):
    parser = run.build_parser()
    with pytest.raises(SystemExit):
        run.parse_args(parser, ["--oracle", "signature", "--eq", "oracle"])
    assert "require --eq pac" in capsys.readouterr().err
    assert run.parse_args(parser, ["--oracle", "signature"]).eq == "pac"
    assert run.parse_args(parser, ["--oracle", "reasoner", "--eq", "oracle"]).eq == "oracle"


def test_8_extends_and_deprecated_keys(tmp_path, capsys):
    _write(tmp_path, PAPER_STANDARD, "base.json")
    child = _write(tmp_path, {
        "experiment": "paper2",
        "extends": "base",
        "seeds": [0, 1],
        "learner": {"repair": True},
        "oracle": {"eq": {"counterexample": {"memory": True}}},
    }, "child.json")
    loaded = config_schema.load(child)
    assert loaded["seeds"] == [0, 1]
    assert loaded["ontologies"] == ["animals", "university"]
    argv = config_schema.to_argv(loaded)
    assert "--repair" not in argv and "--eq-memory" not in argv
    assert config_schema.main([child, "resolve"]) == 0
    assert json.loads(capsys.readouterr().out)["seeds"] == [0, 1]
