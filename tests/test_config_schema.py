"""
Tests for utils/config_schema.py and ``run.py --config``.

1  the catalogue matches the CLI parser: every flag exists, with the same default and choices
2  the catalogue's choices are the code's own lists (prompt styles, EQ settings)
3  load: unknown keys, wrong types (also a string for a number), unknown choices and missing required keys fail, naming the key
4  to_argv: set options become flags; bools by their sense; job options and defaults are left out
5  CLI --config: the config's flags, then the command line's, which win
6  a run must be one of the config's ontologies and seeds, and must pick when there are several
7  the command line for the batch script: get KEY, and errors as exit status 1
8  the oracle kinds' old names (taught, parametric) still work, as the new ones
9  review fixes: a missing file and attempts 0 are config errors; --seed=N counts as picking
   a seed; --no-eq-memory and --precompute undo the config's memory and skipped Phase 1
10 a list of MQ prompts: one run per prompt, so the CLI must be given one of them
11 values that would crash a job after the model loads are config and command-line errors:
   max_new_tokens 0, ε 0, δ 0 or 1 (code review 2026-11-26, finding 14)
12 --repair needs an LLM's own EQs: with the reasoner or PAC sampling it is an error (finding 23)
13 every bool a config can set, the command line can undo: --no-repair, --thinking (finding 22)
14 --repair-majority needs --repair, and with an LLM oracle a repair temperature above 0
15 to_argv: a bool on by default and off in the config is passed as --no-<flag> (oracle.eq.judge)
16 --repair-at-once needs --repair
17 --refuted-per-repair needs --repair; the config option becomes the flag
18 --repair-until-confirmed needs --repair; the config option becomes the flag
"""

from __future__ import annotations

import json

import pytest

import run
from utils import config_schema
from utils.config_schema import BY_KEY, OPTIONS, ConfigError

STANDARD = {
    "experiment": "standard", "description": "the cex19 setup",
    "cluster": "olivia", "model": "Mistral-7B-Instruct-v0.3",
    "ontologies": ["animals", "university"], "seeds": [0, 1, 2, 3, 4],
    "learner": {"phase1": False, "max_eqs": 50, "max_failed_eqs": 5},
    "oracle": {
        "kind": "signature",
        "mq": {"prompt": "paper-advanced"},
        "eq": {"kind": "oracle", "mode": "judge",
               "counterexample": {"prompt": "g2b", "temperature": 1.0, "memory": True, "attempts": 3},
               "check": {"asked_as": "nl", "system": "s1", "question": "paper"}},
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
    from learner.oracles.llm_oracle import BACKENDS, EQ_CHECKS, EQ_LANGUAGES, EQ_MODES, PROMPT_STYLES
    from learner.oracles.llm_prompts import CHECK_DOMAINS, CHECK_QUESTIONS, CHECK_SYSTEM_PROMPTS, GENERATIONS
    choices = lambda key: list(BY_KEY[key].choices)
    assert choices("oracle.backend") == list(BACKENDS)
    assert choices("oracle.mq.prompt") == list(PROMPT_STYLES)
    assert choices("oracle.eq.mode") == list(EQ_MODES)
    assert choices("oracle.eq.language") == list(EQ_LANGUAGES)
    assert choices("oracle.eq.check.asked_as") == list(EQ_CHECKS)
    assert choices("oracle.eq.check.system") == list(CHECK_SYSTEM_PROMPTS)
    assert choices("oracle.eq.check.question") == list(CHECK_QUESTIONS)
    assert choices("oracle.eq.check.domain") == list(CHECK_DOMAINS)
    assert choices("oracle.eq.counterexample.prompt") == list(GENERATIONS)
    for opt in OPTIONS:
        assert opt.help, opt.key
        if opt.kind == "choice":
            assert opt.choices, opt.key


@pytest.mark.parametrize("change, message", [
    ({"oracle": {"kind": "signature", "eq": {"chek": {}}}}, "oracle.eq.chek: unknown key; expected one of"),
    ({"oracle": {"kind": "signature", "eq": {"check": {"system": "s5"}}}}, "oracle.eq.check.system: 's5' is not one of"),
    ({"learner": {"phase1": "no"}}, "learner.phase1: expected true or false"),
    ({"learner": {"max_eqs": -1}}, "learner.max_eqs: expected a whole number"),
    ({"seeds": []}, "seeds: expected a non-empty list"),
    ({"oracle": "signature"}, "oracle: expected an object"),
    ({"ontologies": None}, "ontologies: may not be null"),
    # A string where a number belongs: a config error, not a TypeError (review 2026-12-01, 30).
    ({"oracle": {"kind": "signature", "temperature": "0.7"}}, "oracle.temperature: expected a number"),
])
def test_3_load_errors_name_the_key(tmp_path, change, message):
    config = {**STANDARD, **change}
    with pytest.raises(ConfigError, match=message.replace("(", r"\(")):
        config_schema.load(_write(tmp_path, config))


def test_3_required_and_valid(tmp_path):
    assert config_schema.load(_write(tmp_path, STANDARD)) == STANDARD
    config = {k: v for k, v in STANDARD.items() if k != "ontologies"}
    with pytest.raises(ConfigError, match="ontologies: required"):
        config_schema.load(_write(tmp_path, config))
    with pytest.raises(ConfigError, match="not valid JSON"):
        (tmp_path / "bad.json").write_text("{")
        config_schema.load(str(tmp_path / "bad.json"))


def test_4_to_argv():
    argv = config_schema.to_argv(STANDARD)
    pairs = dict(zip(argv[::2], argv[1::2]))
    assert "--no-precompute" in argv and "--eq-memory" in argv
    for flag in ("--model", "--ontology", "--seed", "--cluster"):
        assert flag not in argv                     # job options, or several to pick from
    expected = {"--max-eqs": "50", "--max-failed-eqs": "5", "--oracle": "signature",
                "--prompt": "paper-advanced", "--eq": "oracle", "--eq-mode": "judge",
                "--eq-generation": "g2b", "--eq-temperature": "1.0", "--eq-attempts": "3",
                "--eq-check": "nl", "--eq-check-system": "s1", "--eq-check-question": "paper"}
    flags = [a for a in argv if a.startswith("--")]
    assert set(flags) == set(expected) | {"--no-precompute", "--eq-memory"}
    rest = [a for a in argv if a not in ("--no-precompute", "--eq-memory")]
    assert dict(zip(rest[::2], rest[1::2])) == expected
    one = {**STANDARD, "ontologies": ["animals"], "seeds": [3],
           "learner": {"phase1": True}, "oracle": {"kind": "axioms", "max_new_tokens": None}}
    assert config_schema.to_argv(one) == ["--ontology", "ontologies/animals.owl", "--seed", "3",
                                       "--oracle", "axioms"]


def test_5_cli_config_then_command_line(tmp_path):
    path = _write(tmp_path, STANDARD)
    parser = run.build_parser()
    args = run.parse_args(parser, ["--config", path, "--ontology", "ontologies/university.owl",
                                    "--seed", "2", "--eq-attempts", "7"])
    assert (args.oracle, args.prompt, args.eq_generation, args.eq_temperature) == \
        ("signature", "paper-advanced", "g2b", 1.0)
    assert args.no_precompute and args.eq_memory and args.max_failed_eqs == 5
    assert args.eq_attempts == 7                     # the command line wins
    assert (args.ontology, args.seed) == ("ontologies/university.owl", 2)
    plain = run.parse_args(parser, ["--oracle", "axioms"])
    assert plain.prompt == "paper-advanced" and not plain.no_precompute   # the default, as the standard


@pytest.mark.parametrize("argv, message", [
    (["--seed", "0"], "pick one with --ontology"),
    (["--ontology", "ontologies/animals.owl"], "pick one with --seed"),
    (["--ontology", "ontologies/cell.owl", "--seed", "0"], "not in the config"),
    (["--ontology", "ontologies/animals.owl", "--seed", "9"], "9 is not in the config"),
])
def test_6_run_within_the_config(tmp_path, capsys, argv, message):
    path = _write(tmp_path, STANDARD)
    with pytest.raises(SystemExit):
        run.parse_args(run.build_parser(), ["--config", path, *argv])
    assert message in capsys.readouterr().err


def test_7_command_line(tmp_path, capsys):
    path = _write(tmp_path, STANDARD)
    assert config_schema.main([path, "get", "seeds"]) == 0
    assert config_schema.main([path, "get", "model"]) == 0
    assert config_schema.main([path, "get", "oracle.eq.mode"]) == 0
    assert config_schema.main([path, "get", "oracle.temperature"]) == 0
    assert capsys.readouterr().out.split("\n")[:4] == ["0 1 2 3 4", "Mistral-7B-Instruct-v0.3", "judge", "0.0"]
    bad = _write(tmp_path, {**STANDARD, "seeds": "all"}, "bad.json")
    assert config_schema.main([bad, "get", "seeds"]) == 1
    assert "seeds: expected" in capsys.readouterr().err


def test_8_old_oracle_names(tmp_path):
    old = {**STANDARD, "oracle": {**STANDARD["oracle"], "kind": "parametric"}}
    path = _write(tmp_path, old)
    assert config_schema.value(config_schema.load(path), "oracle.kind") == "signature"
    assert config_schema.to_argv(old)[config_schema.to_argv(old).index("--oracle") + 1] == "signature"
    parser = run.build_parser()
    assert run.parse_args(parser, ["--oracle", "taught"]).oracle == "axioms"
    assert run.parse_args(parser, ["--oracle", "parametric"]).oracle == "signature"
    with pytest.raises(SystemExit):
        run.parse_args(parser, ["--oracle", "grounded"])


def test_9_review_fixes(tmp_path, capsys):
    parser = run.build_parser()
    with pytest.raises(SystemExit):
        run.parse_args(parser, ["--config", str(tmp_path / "typo.json")])
    assert "typo.json: cannot be read" in capsys.readouterr().err

    zero = {**STANDARD, "oracle": {**STANDARD["oracle"], "eq": {"counterexample": {"attempts": 0}}}}
    with pytest.raises(ConfigError, match="attempts: expected a whole number ≥ 1"):
        config_schema.load(_write(tmp_path, zero))

    path = _write(tmp_path, STANDARD)
    args = run.parse_args(parser, ["--config", path, "--ontology=ontologies/animals.owl", "--seed=1"])
    assert (args.ontology, args.seed) == ("ontologies/animals.owl", 1)

    args = run.parse_args(parser, ["--config", path, "--ontology", "ontologies/animals.owl", "--seed", "0",
                                    "--no-eq-memory", "--precompute"])
    assert not args.eq_memory and not args.no_precompute
    assert run.parse_args(parser, ["--eq-memory", "--no-precompute"]).no_precompute


def test_10_prompt_list(tmp_path, capsys):
    many = {**STANDARD, "oracle": {**STANDARD["oracle"], "mq": {"prompt": ["paper-simple", "paper-nl-advanced"],
                                                                  "asked_as": "paper"}}}
    path = _write(tmp_path, many)
    assert "--prompt" not in config_schema.to_argv(many)
    pick = ["--config", path, "--ontology", "ontologies/animals.owl", "--seed", "0"]
    parser = run.build_parser()
    assert run.parse_args(parser, pick + ["--prompt", "paper-nl-advanced"]).prompt == "paper-nl-advanced"
    for extra, message in (([], "pick one with --prompt"), (["--prompt", "paper-advanced"], "not in the config")):
        with pytest.raises(SystemExit):
            run.parse_args(parser, pick + extra)
        assert message in capsys.readouterr().err
    one = {**many, "oracle": {**many["oracle"], "mq": {"prompt": ["paper-simple"], "asked_as": "check"}}}
    argv = config_schema.to_argv(one)
    assert argv[argv.index("--prompt") + 1] == "paper-simple"
    assert argv[argv.index("--mq-asked-as") + 1] == "check"
    with pytest.raises(ConfigError, match="'paper-s' is not one of"):
        config_schema.load(_write(tmp_path, {**many, "oracle": {**many["oracle"], "mq": {"prompt": ["paper-s"]}}}, "bad.json"))


@pytest.mark.parametrize("oracle, message", [
    ({"max_new_tokens": 0}, "max_new_tokens: expected a whole number ≥ 1"),
    ({"eq": {"kind": "pac", "epsilon": 0}}, "epsilon: expected a number > 0"),
    ({"eq": {"kind": "pac", "delta": 0}}, "delta: expected a number > 0 and < 1"),
    ({"eq": {"kind": "pac", "delta": 1}}, "delta: expected a number > 0 and < 1"),
])
def test_11_values_that_crash_a_job(tmp_path, capsys, oracle, message):
    bad = {**STANDARD, "oracle": {**STANDARD["oracle"], **oracle}}
    with pytest.raises(ConfigError, match=message):
        config_schema.load(_write(tmp_path, bad))
    flag, value = {"max_new_tokens": ("--max-new-tokens", "0"), "epsilon": ("--epsilon", "0"),
                   "delta": ("--delta", str(oracle.get("eq", {}).get("delta")))}[message.split(":")[0]]
    with pytest.raises(SystemExit):
        run.parse_args(run.build_parser(), [flag, value])
    assert "expected a" in capsys.readouterr().err
    ok = {**STANDARD, "oracle": {**STANDARD["oracle"], "max_new_tokens": 1, "eq": {"kind": "pac", "epsilon": 0.5,
                                                                                    "delta": 0.5}}}
    config_schema.load(_write(tmp_path, ok, "ok.json"))


def test_12_repair_needs_llm_eqs(tmp_path, capsys):
    parser = run.build_parser()
    for argv in (["--repair"], ["--oracle", "signature", "--eq", "pac", "--repair"]):
        with pytest.raises(SystemExit):
            run.parse_args(parser, argv)
        assert "--repair needs an LLM's own equivalence queries" in capsys.readouterr().err
    assert run.parse_args(parser, ["--oracle", "signature", "--repair"]).repair
    pac = {**STANDARD, "oracle": {**STANDARD["oracle"], "eq": {"kind": "pac"}}, "learner": {"repair": True}}
    with pytest.raises(SystemExit):                       # also from a config
        run.parse_args(parser, ["--config", _write(tmp_path, pac), "--ontology", "ontologies/animals.owl",
                                 "--seed", "0"])


def test_13_command_line_undoes_config_bools(tmp_path):
    on = {**STANDARD, "learner": {**STANDARD.get("learner", {}), "repair": True},
          "oracle": {**STANDARD["oracle"], "thinking": False}}
    path = _write(tmp_path, on)
    parser = run.build_parser()
    pick = ["--config", path, "--ontology", "ontologies/animals.owl", "--seed", "0"]
    args = run.parse_args(parser, pick)
    assert args.repair and args.no_thinking
    args = run.parse_args(parser, pick + ["--no-repair", "--thinking"])
    assert not args.repair and not args.no_thinking
    # Every bool option of the catalogue has a flag for each value.
    flags = {s for a in parser._actions for s in a.option_strings}
    for opt in config_schema.OPTIONS:
        if opt.kind == "bool" and opt.flag:
            undo = (opt.flag.replace("--no-", "--", 1) if opt.flag.startswith("--no-")
                    else "--no-" + opt.flag[2:])
            assert undo in flags, opt.flag


def test_14_repair_majority_needs_repair_and_fresh_samples(capsys):
    parser = run.build_parser()
    for argv, message in ((["--oracle", "signature", "--repair-majority"], "needs --repair"),
                          (["--oracle", "signature", "--repair", "--repair-majority"], "repair-temperature above 0")):
        with pytest.raises(SystemExit):
            run.parse_args(parser, argv)
        assert message in capsys.readouterr().err
    args = run.parse_args(parser, ["--oracle", "signature", "--repair", "--repair-temperature", "0.6",
                                    "--repair-majority"])
    assert args.repair_majority


def test_15_default_on_bool_turned_off(tmp_path):
    off = {**STANDARD, "oracle": {**STANDARD["oracle"],
                                  "eq": {**STANDARD["oracle"]["eq"], "judge": False,
                                         "counterexample": {**STANDARD["oracle"]["eq"]["counterexample"], "none": True}}}}
    argv = config_schema.to_argv(off)
    assert "--no-eq-judge" in argv and "--eq-judge" not in argv
    args = run.parse_args(run.build_parser(), ["--config", _write(tmp_path, off), "--ontology",
                                                  "ontologies/animals.owl", "--seed", "0"])
    assert args.eq_judge is False and args.eq_none
    assert "--eq-judge" not in config_schema.to_argv(STANDARD)       # on, the default: no flag


def test_16_repair_at_once_needs_repair(capsys):
    parser = run.build_parser()
    with pytest.raises(SystemExit):
        run.parse_args(parser, ["--oracle", "signature", "--repair-at-once"])
    assert "--repair-at-once needs --repair" in capsys.readouterr().err
    assert run.parse_args(parser, ["--oracle", "signature", "--repair", "--repair-at-once"]).repair_at_once


def test_17_refuted_per_repair_needs_repair(capsys):
    parser = run.build_parser()
    with pytest.raises(SystemExit):
        run.parse_args(parser, ["--oracle", "signature", "--refuted-per-repair"])
    assert "--refuted-per-repair needs --repair" in capsys.readouterr().err
    assert run.parse_args(parser, ["--oracle", "signature", "--repair", "--refuted-per-repair"]).refuted_per_repair
    config = json.loads(json.dumps(STANDARD))
    config["learner"]["refuted_per_repair"] = True
    assert "--refuted-per-repair" in config_schema.to_argv(config)
    assert "--refuted-per-repair" not in config_schema.to_argv(STANDARD)


def test_18_repair_until_confirmed_needs_repair(capsys):
    parser = run.build_parser()
    with pytest.raises(SystemExit):
        run.parse_args(parser, ["--oracle", "signature", "--repair-until-confirmed"])
    assert "--repair-until-confirmed needs --repair" in capsys.readouterr().err
    assert run.parse_args(parser, ["--oracle", "signature", "--repair", "--repair-until-confirmed"]).repair_until_confirmed
    config = json.loads(json.dumps(STANDARD))
    config["learner"]["repair_until_confirmed"] = True
    assert "--repair-until-confirmed" in config_schema.to_argv(config)
    assert "--repair-until-confirmed" not in config_schema.to_argv(STANDARD)


def test_19_extends_inheritance_and_resolve(tmp_path, capsys):
    base = _write(tmp_path, STANDARD, "base.json")
    child = _write(tmp_path, {
        "experiment": "cex99",
        "extends": "base",
        "seeds": [0, 1],
        "learner": {"repair": True},
        "oracle": {"eq": {"counterexample": {"attempts": 10}}},
    }, "child.json")
    loaded = config_schema.load(child)
    assert loaded["experiment"] == "cex99"
    assert "description" not in loaded                                # parent metadata not inherited
    assert loaded["seeds"] == [0, 1]                                  # list replaced wholesale
    assert loaded["ontologies"] == ["animals", "university"]          # inherited from base
    assert loaded["learner"]["phase1"] is False                       # nested dict merged
    assert loaded["learner"]["repair"] is True
    assert loaded["oracle"]["eq"]["counterexample"]["attempts"] == 10
    assert loaded["oracle"]["eq"]["counterexample"]["memory"] is True # untouched sibling kept

    # Multi-level inheritance + nullable override + resolve CLI
    grandchild = _write(tmp_path, {
        "experiment": "cex100",
        "extends": "child.json",
        "model": None,
    }, "grandchild.json")
    g_loaded = config_schema.load(grandchild)
    assert g_loaded["model"] is None
    assert g_loaded["learner"]["repair"] is True
    assert config_schema.main([grandchild, "resolve"]) == 0
    resolved = json.loads(capsys.readouterr().out)
    assert resolved["model"] is None and resolved["oracle"]["eq"]["counterexample"]["attempts"] == 10

    # Missing parent and cycle detection
    missing = _write(tmp_path, {"extends": "does_not_exist"}, "missing.json")
    with pytest.raises(ConfigError, match="cannot be read"):
        config_schema.load(missing)

    _write(tmp_path, {"extends": "cyc_b"}, "cyc_a.json")
    cyc_b = _write(tmp_path, {"extends": "cyc_a"}, "cyc_b.json")
    with pytest.raises(ConfigError, match="extends cycle"):
        config_schema.load(cyc_b)

    bad_ext = _write(tmp_path, {"extends": 123}, "bad_ext.json")
    with pytest.raises(ConfigError, match="extends: expected"):
        config_schema.load(bad_ext)
    assert base  # silence unused-var lint


def test_20_backend_default_vllm_and_hf_override(tmp_path):
    assert BY_KEY["oracle.backend"].default == "vllm"
    assert "--backend" not in config_schema.to_argv(STANDARD)   # default (vllm) needs no flag
    hf_cfg = json.loads(json.dumps(STANDARD))
    hf_cfg["oracle"]["backend"] = "hf"
    argv = config_schema.to_argv(hf_cfg)
    assert argv[argv.index("--backend") + 1] == "hf"
    args = run.parse_args(run.build_parser(), ["--config", _write(tmp_path, hf_cfg),
                                                 "--ontology", "ontologies/animals.owl", "--seed", "0"])
    assert args.backend == "hf"
    default_args = run.parse_args(run.build_parser(), ["--oracle", "signature"])
    assert default_args.backend == "vllm"
