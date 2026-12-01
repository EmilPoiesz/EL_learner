"""
JSON run configuration schema, inheritance (``extends``), validation, and CLI flag mapping.

A configuration nests like the setup it describes::

    {
      "model": "Mistral-7B-Instruct-v0.3",
      "ontologies": ["animals", "university"], "seeds": [0, 1, 2, 3, 4],
      "learner": {"phase1": false, "max_eqs": 50, "max_failed_eqs": 5},
      "oracle": {
        "kind": "signature",
        "mq": {"prompt": "paper-advanced"},
        "eq": {"kind": "oracle", "mode": "judge",
               "counterexample": {"prompt": "g2b", "temperature": 1.0, "memory": true},
               "check": {"asked_as": "nl", "system": "s1"}}
      }
    }

Every key is optional except ``oracle.kind`` and ``ontologies``; a missing key
takes the CLI default (``run.py``).  An unknown key, a value of the wrong type,
or an invalid choice raises ``ConfigError`` naming the key.  ``experiment``,
``description``, ``based_on``, and ``extends`` are top-level metadata keys.

``run.py --config FILE`` converts the config into CLI flags (``to_argv``) before
any flags passed on the command line (which win).  Batch scripts can also query
a file directly via ``python -m utils.config_schema FILE [get KEY | check | resolve]``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import sys
from typing import Any

META_KEYS = ("experiment", "description", "based_on", "extends")

GROUP_KEYS: tuple[str, ...] = (
    "",
    "learner",
    "oracle",
    "oracle.mq",
    "oracle.eq",
    "oracle.eq.counterexample",
    "oracle.eq.check",
)


@dataclass(frozen=True)
class Option:
    """One configuration option.  ``flag``: the ``run.py`` flag it maps to
    (None: batch/job metadata only).  ``default``: ``run.py``'s default (None: unset)."""

    key: str
    kind: str                       # choice | bool | int | float | str | names | seeds
    help: str
    flag: str | None = None
    default: Any = None
    choices: tuple[Any, ...] = ()
    nullable: bool = False
    required: bool = False
    invert: bool = False            # bool whose False sets the flag (phase1 -> --no-precompute)
    aliases: tuple[tuple[str, str], ...] = ()   # (old name, canonical choice)
    minimum: int = 0                # for int
    above: float = 0.0              # for float: >= above (or > above when open_range)
    below: float | None = None      # for float: < below
    open_range: bool = False        # for float: strictly > above
    multi: bool = False             # choice that may also be a list (one run per value)


OPTIONS: tuple[Option, ...] = (
    # --- Job / Batch ---
    Option("cluster", "str", "Optional target cluster name (checked by batch scripts).", nullable=True),
    Option("model", "str", "Model name or folder under the model root.", nullable=True),
    Option("ontologies", "names", "Target ontologies by name or file path.", required=True),
    Option("seeds", "seeds", "Random seeds (one run per seed).", flag="--seed", default=0),
    # --- Learner ---
    Option("learner.phase1", "bool", "Start with Phase 1 (MQ for every ordered pair of concept names).",
           flag="--no-precompute", default=True, invert=True),
    Option("learner.max_eqs", "int", "Maximum equivalence queries per run.", flag="--max-eqs", nullable=True),
    Option("learner.max_failed_eqs", "int", "Consecutive failed EQs tolerated before stopping.",
           flag="--max-failed-eqs", default=0),
    Option("learner.reuse_counterexamples", "bool",
           "Reprocess a counterexample while H still misses it after an extending round.",
           flag="--reuse-counterexamples", default=False),
    Option("learner.repair", "bool",
           "Dispute and weaken H axioms when a counterexample proposal already follows from H.",
           flag="--repair", default=False),
    Option("learner.repair_majority", "bool",
           "Require a 2-of-3 majority before refuting a part during repair.",
           flag="--repair-majority", default=False),
    Option("learner.repair_at_once", "bool",
           "Run repair immediately during an EQ when a proposal follows from H.",
           flag="--repair-at-once", default=False),
    Option("learner.refuted_per_repair", "bool",
           "Keep refutations only for the repair that produced them.",
           flag="--refuted-per-repair", default=False),
    Option("learner.repair_until_confirmed", "bool",
           "Repeat repair until the proposal follows from confirmed parts alone.",
           flag="--repair-until-confirmed", default=False),
    Option("learner.saturation", "choice", "Order and pruning strategy for right-side saturation.",
           flag="--saturation", default="paper", choices=("paper", "hierarchy")),
    # --- Oracle ---
    Option("oracle.kind", "choice", "What the LLM oracle is given (axioms or signature only).",
           flag="--oracle", default="reasoner", required=True,
           choices=("axioms", "signature"),
           aliases=(("taught", "axioms"), ("parametric", "signature"))),
    Option("oracle.backend", "choice", "Local LLM inference backend.",
           flag="--backend", default="vllm", choices=("vllm", "hf")),
    Option("oracle.thinking", "bool", "Enable hybrid-model reasoning (<think>) in the chat template.",
           flag="--no-thinking", default=True, invert=True),
    Option("oracle.temperature", "float", "Sampling temperature for MQs, judge, and check (0: greedy).",
           flag="--temperature", default=0.0),
    Option("oracle.repair_temperature", "float",
           "Sampling temperature for fresh uncached repair MQs (0: normal MQ).",
           flag="--repair-temperature", default=0.0),
    Option("oracle.max_new_tokens", "int", "Generation token budget per query.",
           flag="--max-new-tokens", nullable=True, minimum=1),
    # --- Oracle MQ ---
    Option("oracle.mq.prompt", "choice", "Membership query prompt style.",
           flag="--prompt", default="paper-advanced", multi=True,
           choices=("paper-simple", "paper-advanced", "paper-nl-simple", "paper-nl-advanced")),
    Option("oracle.mq.asked_as", "choice", "Ask learner MQs with the paper prompt or the check prompt.",
           flag="--mq-asked-as", default="paper", choices=("paper", "check")),
    # --- Oracle EQ ---
    Option("oracle.eq.kind", "choice", "Equivalence oracle backend (LLM judge or PAC sampling).",
           flag="--eq", default="oracle", choices=("oracle", "pac")),
    Option("oracle.eq.epsilon", "float", "PAC accuracy parameter ε (> 0).",
           flag="--epsilon", default=0.2, open_range=True),
    Option("oracle.eq.delta", "float", "PAC confidence parameter δ (0 < δ < 1).",
           flag="--delta", default=0.1, open_range=True, below=1.0),
    Option("oracle.eq.mode", "choice", "LLM equivalence query protocol.",
           flag="--eq-mode", default="judge", choices=("judge",)),
    Option("oracle.eq.language", "choice", "Language of EQ prompts and answers.",
           flag="--eq-language", default="style", choices=("style", "manchester", "nl")),
    Option("oracle.eq.judge", "bool", "Ask the yes/no completeness judge before requesting a counterexample.",
           flag="--eq-judge", default=True),
    # --- Oracle EQ counterexample ---
    Option("oracle.eq.counterexample.prompt", "choice", "Counterexample generation prompt variant.",
           flag="--eq-generation", default="g2b", choices=("g2b",)),
    Option("oracle.eq.counterexample.temperature", "float",
           "Sampling temperature for counterexample prompts only (0: inherit oracle.temperature).",
           flag="--eq-temperature", default=0.0),
    Option("oracle.eq.counterexample.memory", "bool",
           "List earlier rejected counterexamples in subsequent EQ prompts.",
           flag="--eq-memory", default=False),
    Option("oracle.eq.counterexample.mask", "int",
           "Number of accepted counterexamples in the initial masked phase (0: off).",
           flag="--eq-mask", default=0, minimum=0),
    Option("oracle.eq.counterexample.none", "bool",
           "Allow the one-word answer 'none' in the counterexample prompt to end learning.",
           flag="--eq-none", default=False),
    Option("oracle.eq.counterexample.explain", "bool",
           "Include corrective guidance for rejected answers in EQ retry prompts.",
           flag="--eq-explain", default=False),
    Option("oracle.eq.counterexample.explain_form", "bool",
           "Also explain negation, inverse roles, and disjointness in EQ retry prompts.",
           flag="--eq-explain-form", default=False),
    Option("oracle.eq.counterexample.attempts", "int",
           "Maximum counterexample attempts per EQ.",
           flag="--eq-attempts", default=3, minimum=1),
    Option("oracle.eq.counterexample.max_new_tokens", "int",
           "Generation token budget for counterexample prompts only.",
           flag="--eq-max-new-tokens", nullable=True, minimum=1),
    # --- Oracle EQ check ---
    Option("oracle.eq.check.asked_as", "choice", "Form of the counterexample check query.",
           flag="--eq-check", default="nl", choices=("nl",)),
    Option("oracle.eq.check.system", "choice", "System prompt of the counterexample check.",
           flag="--eq-check-system", default="s1", choices=("s1",)),
    Option("oracle.eq.check.question", "choice", "Question template of the counterexample check.",
           flag="--eq-check-question", default="paper", choices=("paper",)),
    Option("oracle.eq.check.domain", "choice", "Optional domain-vocabulary note in the check system prompt.",
           flag="--eq-check-domain", default="off", choices=("off", "names")),
)

BY_KEY: dict[str, Option] = {o.key: o for o in OPTIONS}


class ConfigError(ValueError):
    pass


def float_range(opt: Option) -> str:
    """Human-readable float constraint: '≥ 0', '> 0', '> 0 and < 1'."""
    text = f"{'>' if opt.open_range else '≥'} {opt.above:g}"
    return text + (f" and < {opt.below:g}" if opt.below is not None else "")


def _check_value(opt: Option, val: Any) -> None:
    where = f"{opt.key}: "
    if val is None:
        if opt.nullable:
            return
        raise ConfigError(where + "may not be null")
    if opt.kind == "choice":
        allowed = list(opt.choices)
        values = val if opt.multi and isinstance(val, list) else [val]
        if not values:
            raise ConfigError(where + "expected at least one choice")
        for v in values:
            if v not in allowed:
                raise ConfigError(where + f"{v!r} is not one of {', '.join(map(str, allowed))}")
    elif opt.kind == "bool":
        if not isinstance(val, bool):
            raise ConfigError(where + f"expected true or false, not {val!r}")
    elif opt.kind == "int":
        if isinstance(val, bool) or not isinstance(val, int) or val < opt.minimum:
            raise ConfigError(where + f"expected a whole number ≥ {opt.minimum}, not {val!r}")
    elif opt.kind == "float":
        number = isinstance(val, (int, float)) and not isinstance(val, bool)
        if (
            not number
            or not (val > opt.above if opt.open_range else val >= opt.above)
            or (opt.below is not None and val >= opt.below)
        ):
            raise ConfigError(where + f"expected a number {float_range(opt)}, not {val!r}")
    elif opt.kind == "str":
        if not isinstance(val, str) or not val:
            raise ConfigError(where + f"expected a name, not {val!r}")
    elif opt.kind == "names":
        if not isinstance(val, list) or not val or not all(isinstance(v, str) and v for v in val):
            raise ConfigError(where + f"expected a non-empty list of names, not {val!r}")
    elif opt.kind == "seeds":
        if (
            not isinstance(val, list)
            or not val
            or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in val)
        ):
            raise ConfigError(where + f"expected a non-empty list of whole numbers, not {val!r}")


def flatten(config: dict, prefix: str = "") -> dict[str, Any]:
    """{dotted key: value} for every option set in *config*; ConfigError on an unknown key."""
    out: dict[str, Any] = {}
    groups = set(GROUP_KEYS)
    for name, val in config.items():
        key = f"{prefix}{name}"
        if not prefix and name in META_KEYS:
            continue
        if key in BY_KEY:
            val = dict(BY_KEY[key].aliases).get(val, val) if isinstance(val, str) else val
            _check_value(BY_KEY[key], val)
            out[key] = val
        elif key in groups:
            if not isinstance(val, dict):
                raise ConfigError(f"{key}: expected an object of settings")
            out.update(flatten(val, key + "."))
        else:
            here = sorted({
                k[len(prefix):].split(".")[0]
                for k in [*BY_KEY, *groups]
                if k.startswith(prefix) and k != prefix.rstrip(".")
            })
            raise ConfigError(f"{key}: unknown key; expected one of {', '.join(here)}")
    return out


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* onto *base* (dicts merge; scalars/lists replace).
    Parent metadata keys (experiment, description, based_on, extends) are not inherited."""
    merged = {k: v for k, v in base.items() if k not in META_KEYS}
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _read_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            config = json.load(f)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path}: not valid JSON ({exc})") from None
    except OSError as exc:
        raise ConfigError(f"{path}: cannot be read ({exc.strerror or exc})") from None
    if not isinstance(config, dict):
        raise ConfigError(f"{path}: expected a JSON object")
    return config


def _resolve(path: str, seen: set[str]) -> dict:
    real = os.path.realpath(path)
    if real in seen:
        raise ConfigError(f"{path}: extends cycle detected")
    seen.add(real)
    config = _read_json(path)
    if "extends" in config:
        parent_ref = config["extends"]
        if not isinstance(parent_ref, str) or not parent_ref.strip():
            raise ConfigError("extends: expected a non-empty config name or path")
        parent_name = parent_ref if parent_ref.endswith(".json") else f"{parent_ref}.json"
        parent_path = parent_name if os.path.isabs(parent_name) else os.path.join(os.path.dirname(path) or ".", parent_name)
        parent = _resolve(parent_path, seen)
        config = _deep_merge(parent, config)
    return config


def load(path: str) -> dict:
    """Load and validate *path* (resolving any ``extends`` parent); raises ConfigError on error."""
    config = _resolve(path, set())
    flat = flatten(config)
    for opt in OPTIONS:
        if opt.required and opt.key not in flat:
            raise ConfigError(f"{opt.key}: required")
    return config


def value(config: dict, key: str) -> Any:
    """The setting of *key*: the config's value, else the default."""
    return flatten(config).get(key, BY_KEY[key].default)


def ontology_path(name: str) -> str:
    return name if name.endswith((".owl", ".ttl")) else f"ontologies/{name}.owl"


def to_argv(config: dict) -> list[str]:
    """CLI flags for the run options set in *config*.  A list of one ontology or one
    seed becomes --ontology / --seed; with several, the caller picks one on the command line."""
    flat = flatten(config)
    argv: list[str] = []
    for opt in OPTIONS:
        if opt.key not in flat or flat[opt.key] is None:
            continue
        v = flat[opt.key]
        if opt.multi and isinstance(v, list):
            if len(v) != 1:
                continue                 # several: the caller picks one (check_run)
            v = v[0]
        if opt.key == "ontologies":
            if len(v) == 1:
                argv += ["--ontology", ontology_path(v[0])]
        elif opt.key == "seeds":
            if len(v) == 1:
                argv += ["--seed", str(v[0])]
        elif opt.flag is None:
            continue                     # job options: cluster, model
        elif opt.kind == "bool":
            if v != opt.default and (v is False) == opt.invert:
                argv.append(opt.flag)
            elif v != opt.default and v is False and not opt.flag.startswith("--no-"):
                argv.append("--no-" + opt.flag[2:])    # on by default, off here (--no-eq-judge)
            elif v != opt.default:
                raise ConfigError(f"{opt.key}: {v!r} cannot be passed as {opt.flag}")
        else:
            argv += [opt.flag, str(v)]
    return argv


def check_run(config: dict, ontology: str, seed: int, argv: list[str]) -> None:
    """Refuse a run outside the config's ontologies or seeds, or one that leaves the choice
    among several of them to the CLI default."""
    flat = flatten(config)
    given = lambda flag: any(a == flag or a.startswith(flag + "=") for a in argv)
    names = flat.get("ontologies", [])
    if len(names) > 1 and not given("--ontology"):
        raise ConfigError(f"ontologies: the config names {', '.join(names)}; pick one with --ontology")
    if names and ontology not in {ontology_path(n) for n in names} | set(names):
        raise ConfigError(f"ontologies: {ontology} is not in the config ({', '.join(names)})")
    for opt in OPTIONS:
        v = flat.get(opt.key)
        if opt.multi and isinstance(v, list) and len(v) > 1 and not given(opt.flag):
            raise ConfigError(f"{opt.key}: the config names {', '.join(map(str, v))}; pick one with {opt.flag}")
    seeds = flat.get("seeds")
    if seeds and len(seeds) > 1 and not given("--seed"):
        raise ConfigError(f"seeds: the config names {seeds}; pick one with --seed")
    if seeds and seed not in seeds:
        raise ConfigError(f"seeds: {seed} is not in the config ({seeds})")


def main(argv: list[str]) -> int:
    """``python -m utils.config_schema FILE [get KEY | check | resolve]``: for batch scripts."""
    if not argv:
        print(__doc__)
        return 2
    try:
        config = load(argv[0])
        if argv[1:2] == ["get"]:
            v = value(config, argv[2])
            print(" ".join(map(str, v)) if isinstance(v, list) else ("" if v is None else v))
        elif argv[1:] == ["resolve"]:
            print(json.dumps(config, indent=2, ensure_ascii=False))
        elif argv[1:] in ([], ["check"]):
            for key, v in flatten(config).items():
                print(f"{key} = {json.dumps(v)}")
        else:
            print(f"unknown command {' '.join(argv[1:])}", file=sys.stderr)
            return 2
    except (ConfigError, OSError, KeyError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
