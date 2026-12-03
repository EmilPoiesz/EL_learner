# EL Ontology Learner

An implementation of an exact learning algorithm for EL terminologies, based on Angluin-style queries to an oracle.

[![Tests](https://img.shields.io/github/actions/workflow/status/EmilPoiesz/EL_Learner/check.yml?branch=master&event=push&label=tests)](https://github.com/EmilPoiesz/EL_Learner/actions/workflows/check.yml?query=branch%3Amaster)
[![Coverage](https://img.shields.io/codecov/c/github/EmilPoiesz/EL_Learner/master?label=coverage)](https://app.codecov.io/gh/EmilPoiesz/EL_Learner/tree/master)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

Given a target OWL ontology expressed in the EL description logic fragment, the learner reconstructs an equivalent terminology by issuing:
- **Membership queries (MQ)** — "Does O entail C ⊑ D?"
- **Equivalence queries (EQ)** — "Is my current hypothesis equivalent to O?"

The oracle answering these queries is pluggable. Two implementations are provided:
- **`ReasonerOracle`** — backed by the ELK DL reasoner
- **`LLMOracle`** — backed by a local language model (vLLM or HuggingFace)

The algorithm is described in:
> Duarte et al., *ExactLearner: a Tool for Exact Learning of EL Ontologies*.

## Branches

| Branch | Role |
|---|---|
| **`master`** | Stable, refactored EL learner with direct LLM equivalence queries (`LLMOracle`) and ELK (`ReasonerOracle`). |
| **`feature/repair`** *(this branch)* | Active experimental branch adding pluggable hypothesis repair (`learner/repair.py`) on top of `master`. |
| **`paper-reproduction`** *(frozen, tagged `v0.1-paper-reproduction`)* | Standalone reproduction of the original [ExactLearner-LLM](https://github.com/MatteoMagnini/ExactLearner-LLM) setup (paper MQ prompts + PAC-sampling EQs). |

---

## Prerequisites

- **Python 3.12+**
- **Java 11**
- **ELK jar** — `elk-owlapi-standalone-0.4.2-bin.jar` from [Maven Central](https://repo1.maven.org/maven2/org/semanticweb/elk/elk-owlapi-standalone/0.4.2/), renamed to `elk-owlapi-standalone-0.4.2.jar` and placed in the `java/` directory (or pointed to via the `ELK_JAR` environment variable).

> **ELK version note:** ELK 0.4.2 is required because it targets OWL API 3.x. The ELK standalone jar does not include the OWL API itself; those classes come from the `HermiT.jar` bundled with `owlready2` (located by `find_owlapi_jar()`), so that jar is always on the classpath, whichever reasoner is selected. Newer ELK versions target OWL API 4+ and are incompatible.

Install Python dependencies:

```bash
pip install -r requirements.txt            # the learner and both oracles
pip install -r requirements-dev.txt        # + pytest, pytest-cov
```

Alternatively, if you use [Poetry](https://python-poetry.org/):

```bash
poetry install                     # runtime + dev (tests)
```

The `LLMOracle` needs `transformers`, `accelerate` and `torch`, which are runtime dependencies.

---

## Project structure

```
.
├── learner/                         # Reading order and glossary: learner/__init__.py
│   ├── el_types.py                  # ELConcept, GCI, and pure structural EL helpers
│   ├── el_algorithm.py              # Core EL exact learning algorithm (Algorithm 1), LearnerSettings, LearningResult
│   ├── learning_loop_controller.py  # LearningLoopController (EQ budgets, guards, repair hooks, RoundEvent)
│   ├── el_o_essentials.py           # Lines 4–9 of Algorithm 1: normalisation and right/left O-essentials
│   ├── hypothesis.py                # Hypothesis: H and the reasoner kept in step with it
│   ├── repair.py                    # Pluggable hypothesis repair for unreliable teachers (HypothesisRepairer)
│   ├── oracles/
│   │   ├── base.py                  # Oracle ABC, EQAnswer, OracleError, and MQ step tracking
│   │   ├── reasoner_oracle.py       # ReasonerOracle — O-oracle backed by OWL API + ELK
│   │   └── llm_oracle.py            # LLMOracle — O-oracle backed by a local LLM (vLLM/HF); QuerySettings
│   └── prompts/
│       ├── llm_prompts.py           # Natural-language MQ prompts, EQ counterexample prompts, and retry feedback
│       └── counterexample_parser.py # LLM counterexample extraction, conservative Manchester repair, and scope checks
├── utils/                           # Around the learner, by role (utils/__init__.py)
│   ├── el/
│   │   ├── el_syntax.py             # EL as text: Manchester syntax and DL notation
│   │   └── owl_parser.py            # OWL/Turtle ontology parser and writer (rdflib-based)
│   ├── reasoning/
│   │   ├── java_utils.py            # Java and jar discovery, gateway lifecycle, load_ontology (OWL API read)
│   │   └── elk_reasoner.py          # ELKReasoner — ELK entailment over GCIs or a file, in an OWLGateway process
│   ├── llm/
│   │   ├── llm_backend.py           # Local LLM inference backends (vLLM / HuggingFace) and template/sampling helpers
│   │   └── llm_cache.py             # LLMCache — two-level deterministic response cache (in-memory + SQLite)
│   └── experiment/
│       ├── cli.py                   # CLI argument parser, --config merging, and settings builders
│       ├── config_schema.py         # JSON run configuration schema, validation, and CLI flag mapping
│       ├── evaluation.py            # Run & ontology scoring (4-shape metric, reference scoring, proposal labelling)
│       └── reporting.py             # Console banners/reports, event streaming, and structured JSON payloads
├── java/
│   ├── OWLGateway.java              # Java gateway process exposing load_file, add_gci, entails, clear over py4j
│   ├── OWLGateway.class             # Compiled gateway (generated, git-ignored)
│   └── java_env.bash                # Helper script to recompile OWLGateway.java
├── tests/
│   ├── conftest.py                  # Pytest fixtures for the ELK reasoner oracles
│   ├── el_helpers.py                # Concepts, the test ontology and small H-reasoners shared by the tests
│   ├── test_el_o_essentials.py      # Normalisation and right/left O-essentials, function by function
│   ├── test_el_algorithm.py         # The learning loop (Phase 1, progress guards, reuse)
│   ├── test_repair.py               # The repair step for unreliable teachers
│   ├── test_cache.py                # Unit tests for the LLMCache layer
│   ├── test_llm_oracle.py           # LLMOracle prompts, answer parsing and caching, without a model
│   ├── test_evaluation.py           # 4-shape score, OWL API read, reference scoring
│   ├── test_java_utils.py           # Gateway start-up, pipe draining, find_java
│   ├── test_owl_parser.py           # save_ontology round trip in both formats
│   ├── test_config_schema.py        # JSON config schema and CLI flag validation
│   └── test_run.py                  # Run driver, reporting, and CLI dispatch
├── ontologies/
│   ├── medical.ttl              # Example medical ontology
│   ├── test_minimal.ttl         # Minimal ontology used by the test suite
│   ├── animals.owl              # The original paper's five ontologies:
│   ├── cell.owl                 #   cell.owl is upstream's cl.owl
│   ├── football.owl
│   ├── generations.owl
│   └── university.owl
├── .github/workflows/
│   └── check.yml                # CI workflow — runs tests with coverage on every push
├── run.py                       # Top-level CLI entry point
├── requirements.txt             # Pinned dependencies
├── requirements-dev.txt         # + test dependencies
└── pyproject.toml               # Project metadata and pytest config
```

---

## Setup: Compile the Java gateway

`OWLGateway.class` is not committed. Compile it once after cloning, and again after any change to `OWLGateway.java`, using the helper script, which auto-detects the required jars from your Python environment:

```bash
bash java/java_env.bash
```

This produces `OWLGateway.class` (Java 11 bytecode, also when compiled with a newer JDK) in the `java/` directory.

> **Note:** The script expects `owlready2` and `py4j` to be installed in the active virtual environment. The ELK jar is not needed to compile, since `OWLGateway` loads ELK by reflection at runtime.

---

## Architecture

### Oracle abstraction

The learning algorithm interacts with the outside world exclusively through the `Oracle` ABC defined in `learner/oracles/base.py`. Its docstring lists the whole interface, grouped by who uses it: what a teacher implements, what the learner calls, what the repair step uses, and what a teacher may call during its EQ.

A new oracle implements `signature` (Σ_O, the atomic concept names in O), `h_reasoner` (the reasoner over H it was set up with; both shipped oracles use an `ELKReasoner`), `_MQ` and `_EQ`. The learner calls the concrete wrappers `MQ` and `EQ`, which count calls (`mq_count`, `eq_count`) and delegate to `_MQ` / `_EQ`; overriding `MQ`/`EQ` directly would bypass the counters and the repair step's refuted statements.

Two oracle implementations are provided:

- **`ReasonerOracle`** (`reasoner_oracle.py`) — answers MQ and EQ using the ELK DL reasoner. The O-axioms are loaded once at construction; H-entailment is delegated to an `ELKReasoner`.
- **`LLMOracle`** (`llm_oracle.py`) — answers MQ and EQ by prompting a local HuggingFace language model using Manchester syntax. H-entailment is delegated to an `ELKReasoner`.

### Algorithm internals

The core of the learner is `learn_el_terminology` in `el_algorithm.py`; how it runs is a `LearnerSettings` (the EQ budget, Phase 1, and the options not in the paper: the run configuration's `learner.*` section).  When a counterexample `C ⊑ D` is received from the oracle it is processed by one of two pipelines depending on which side is atomic; both, and the normalisation before them, are in `el_o_essentials.py`.

**Right O-essential** (C is atomic):

1. **Concept saturation** (`saturate_concept_rhs`) — close the RHS under O-subsumptions to add all implied atomic names.  *Not in the paper (since 2026-11-16):* a candidate RHS at least as specific as one the MQ already rejected in the same saturation (structurally, with no axioms: `subsumed_without_axioms`) is answered False without an MQ, since O ⊭ lhs ⊑ R and R′ ⊑ R give O ⊭ lhs ⊑ R′.  The paper's rule re-tries every rejected name after each addition; with a correct oracle the learned H is the same (checked on all five ontologies with ELK) and saturation asks about half the MQs (animals 648 → 327, university 144 → 76, football 238 → 111, generations 1030 → 506).  With an LLM it also stops the model from accepting a filler that contains one it rejected.  Tests 48–49 in `tests/test_el_o_essentials.py`.
2. **Sibling merge** (`sibling_merge`) — merge same-role existentials validated against O.
3. **RHS decomposition** (`decompose_rhs`) — split off sub-GCIs already known to H.

**Left O-essential** (D is atomic):

1. **Left saturation** (`saturate_left`) — add to each LHS node every atomic name implied by H.
2. **LHS decomposition** (`decompose_left`) — prune existentials and descend into sub-concepts whose conjunction alone forces D.
3. **Left desaturation** (`desaturate_left`) — iterate over every node in the LHS tree and remove each atomic concept name whose removal still leaves the GCI entailed by O.  This minimises the left-hand side so the learner does not commit to an unnecessarily strong precondition.

### ELKReasoner

`ELKReasoner` (`elk_reasoner.py`) runs ELK in its own Java OWLGateway process and answers entailment queries via `entails()`. It reasons over the GCIs given to it (`add()`, `reset()`) or over an ontology file (`load_ontology()`). Both oracle types use one as their H-reasoner, which the learner's `Hypothesis` keeps in step with H; it is passed into `LLMOracle` as a constructor parameter, so the H-entailment side does not need to be reimplemented when swapping the O-oracle. The same class is the ELK teacher's O-reasoner and the judge over O when scoring.

### Java gateway

`ELKReasoner` relies on the ELK Java reasoner which has no Python bindings. Communication happens via **py4j**, which runs a small Java process (`OWLGateway`) that listens on a local TCP port and exposes these methods to Python:

- `load_file(path)` — load an ontology file through the OWL API, replacing the ontology; `class_names()`, `role_names()`, `mentions_thing()` and `ontology_size()` then describe it
- `add_gci(lhs, rhs)` — load an axiom into the reasoner
- `entails(lhs, rhs)` — subsumption query
- `clear()` — reset the ontology

`ReasonerOracle` starts two `ELKReasoner`s, each its own gateway process:

- **O-reasoner** — holds the target ontology file as the OWL API reads it (`load_ontology()`), used to answer MQ
- **H-reasoner** — holds the current hypothesis H, answers every H-entailment check (`H_MQ`) made by the learner (counterexample normalisation, decomposition, left saturation) and by the oracle's EQ

Concepts are serialised as strings when passed over the py4j bridge (see [Concept encoding](#concept-encoding-python--java) below).

---

## Caching

### LLMOracle — two-level response cache

`LLMOracle` automatically caches model responses to avoid redundant inference across runs. The cache is keyed on a deterministic SHA-256 hash of the model name and the full message list, so identical prompts always resolve to the same key regardless of run order.

Two storage layers are consulted in order:

| Layer | Implementation | Scope |
|---|---|---|
| **Memory** | `dict[str, str]` | Current process only |
| **Disk** | SQLite (`llm_cache.db`) | Persistent across runs |

A cache hit on the memory layer requires no disk I/O. A miss falls through to SQLite and promotes the value to memory. The disk cache is never invalidated automatically — delete the `.db` file to start fresh.

By default the database is `llm_cache.db` in the working directory, i.e. the project's top directory when `run.py` is run from there (the file is git-ignored).

The cache key covers the model name, the messages and the generation settings (`max_new_tokens`, `do_sample`), so a response generated under one token budget is never returned for another.

The cache is controlled by three environment variables:

| Variable | Default | Effect |
|---|---|---|
| `LLM_CACHE_ENABLED` | `1` | Set to `0` to disable all caching |
| `LLM_CACHE_DB` | `llm_cache.db` | Path to the SQLite database file (relative paths resolve against the working directory) |
| `LLM_CACHE_STORE_PROMPTS` | `0` | Set to `1` to also store the raw prompt string alongside the response (useful for debugging) |

Example — run with a custom DB path and prompt logging:

```bash
LLM_CACHE_DB=/tmp/my_cache.db LLM_CACHE_STORE_PROMPTS=1 python run.py --oracle signature --model <hf-path>
```

Example — disable caching entirely:

```bash
LLM_CACHE_ENABLED=0 python run.py --oracle signature --model <hf-path>
```

### ReasonerOracle — in-memory MQ cache

`ReasonerOracle` maintains a lightweight in-memory `dict[GCI, bool]` that memoises the result of every membership query against the target ontology O. Repeated MQ calls for the same GCI within a single learning run skip the Java/py4j round-trip entirely. This cache lives only for the lifetime of the oracle instance and is not persisted to disk.

---

## Reasoner (ELK)

`ELKReasoner` uses **ELK 0.4.2**, a fast OWL 2 EL reasoner that is sound and complete for the EL profile (see Prerequisites for the ELK jar).

### ELK jar lookup order

The ELK jar is located by searching in this order:

1. `ELK_JAR` environment variable (explicit path)
2. `java/` directory (`gateway_jar_dir`)
3. Active virtual environment (`$VIRTUAL_ENV`)
4. Common system locations (`/usr/local/share`, `/usr/share`, `/opt/homebrew`, `~/.local/share`)

Set `ELK_JAR=/path/to/elk-owlapi-standalone-0.4.2.jar` to bypass the search entirely.

---

## Usage

### ReasonerOracle

```python
from learner.oracles.reasoner_oracle import ReasonerOracle
from learner.el_algorithm import LearnerSettings, learn_el_terminology

with ReasonerOracle(
        path="ontologies/medical.ttl",
        gateway_jar_dir="java"  # directory containing OWLGateway.class
) as oracle:
    # The default settings: Phase 1, at most 50 EQs, nothing beyond the paper.
    H = learn_el_terminology(oracle, LearnerSettings(max_eqs=50)).H

for gci in sorted(H, key=str):
    print(gci)
```

### LLMOracle

The `LLMOracle` uses a local language model (via `vLLM` by default on GPU, or HuggingFace `transformers.pipeline` via `backend="hf"`) as a signature-only O-oracle. H-entailment is handled by `ELKReasoner` (Java/ELK).

```python
from utils.reasoning.java_utils import build_classpath
from utils.reasoning.elk_reasoner import ELKReasoner
from learner.oracles.llm_oracle import LLMOracle, QuerySettings
from learner.el_algorithm import learn_el_terminology

h_reasoner = ELKReasoner(build_classpath("java"))

with LLMOracle(
        model_name_or_path="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        signature={"Person", "Male", "Female", "Parent", "Father", "Mother"},
        h_reasoner=h_reasoner,
        settings=QuerySettings(max_new_tokens=128),
        backend="hf",  # HuggingFace transformers; the default "vllm" needs a CUDA GPU
        device="cpu",  # or "cuda" / "mps" (with backend="hf")
        verbose=False,
) as oracle:
    H = learn_el_terminology(oracle).H
```

`learn_el_terminology` returns a `LearningResult`: its `H` is a `set[GCI]` representing what the language model knows about the domain, and its `ended` is the run's final event, which says how learning ended. Pass `roles={...}` when object properties are in scope.

#### Manchester syntax

`el_syntax.py` converts between `ELConcept`/`GCI` objects and Manchester syntax strings (and parses LLM counterexample lines):

```python
from utils.el.el_syntax import concept_to_manchester, gci_to_manchester, parse_manchester_gci, parse_manchester_concept
```

| Function | Direction |
|---|---|
| `concept_to_manchester(concept)` | `ELConcept` → string |
| `gci_to_manchester(gci)` | `GCI` → string |
| `parse_manchester_concept(s)` | string → `ELConcept` |
| `parse_manchester_gci(s)` | string → `GCI` (raises `ValueError` on invalid input) |

The parsers accept the keywords `SubClassOf` (also `SubClassOf:`), `and` and `some` in any case, and names with `:`, `.` or `-` inside them (`ex:hasPart`, `has-part`).

#### How MQ and EQ work

- **MQ** simplifies the query against H (short-circuiting H-entailed conjuncts and desaturating redundant concept names) and asks each remaining conjunct in natural language (`"Can C be considered a subcategory of 'D'?"`) under a strict `True`/`False` system prompt (optionally augmented with a domain-vocabulary note via `--eq-check-domain names`).
- **EQ** asks the model directly for one missing Manchester-syntax counterexample (or `"none"` when H is complete). A proposal is accepted only when it parses, uses names in scope, does not already follow from H, and passes the model's own MQ check. Unusable, H-entailed, or rejected proposals are retried up to `--eq-attempts` times with feedback (and optional corrective explanations via `--eq-explain` and cross-EQ rejection memory via `--eq-memory`).

For reasoning models that emit `<think>…</think>`, only text after `</think>` is read; a response truncated before `</think>` counts as no answer and is never cached.

#### Verbose mode

Pass `verbose=True` to `LLMOracle` (or `-v` with `run.py`) to print every prompt, response, and EQ attempt outcome.

---

## Usage (CLI)

Both oracle backends are accessed through the top-level entry point [run.py](run.py). Use `--oracle` to select the backend.

```bash
# ReasonerOracle (default, ELK)
python run.py                                     # ELK on ontologies/animals.owl
python run.py --seed 1                            # another seed for the oracle skills (default 0)
python run.py --ontology ontologies/medical.ttl   # explicit ontology path
python run.py -v                                  # verbose logging

# LLMOracle (signature-only, direct LLM equivalence queries)
python run.py --oracle signature --ontology ontologies/animals.owl --model <hf-path> --backend hf --device mps
python run.py --oracle signature --ontology ontologies/animals.owl --model <hf-path> --max-new-tokens 4096

# From a JSON run configuration (utils/experiment/config_schema.py)
python run.py --config run.json --ontology ontologies/animals.owl --seed 0 --model <hf-path>

# Save the learned ontology (.ttl → Turtle, .owl/.xml → RDF/XML)
python run.py --output learned.ttl                # bare filename → ontologies/learned/learned.ttl
```

Runs finish with an equivalence check against the target ontology file (completeness via ELK, soundness via the oracle/judge, plus the 4-shape ontology F1 metric and optional `--score-reference` reviewed-ontology scoring). `run.py` exits with status 1 on failure.

---

## CI

Every push to `master`, `main`, `develop`, or `feature/**` / `updates/**` branches runs the test suite automatically via GitHub Actions (`.github/workflows/check.yml`). The workflow:

- Runs on Ubuntu, Windows, and macOS
- Downloads the ELK jar from Maven Central
- Recompiles `OWLGateway.java` with Java 11
- Runs all tests with coverage and uploads the report to Codecov

A `CODECOV_TOKEN` repository secret is required for the Codecov upload step.

---

## Tests

```bash
pytest                          # ELK reasoner, compact output
pytest -v                       # verbose output
```

Tests cover all algorithm sub-routines (saturate, merge, decompose, normalise) as well as a full end-to-end integration run on `ontologies/test_minimal.ttl`. Tests that require a running gateway are skipped automatically if the Java process cannot start.

---

## Concept encoding (Python ↔ Java)

Concepts are encoded as strings when passed to the Java gateway:

| EL concept   | Encoding                      |
|---|---|
| ⊤            | `TOP`                         |
| A            | `A`                           |
| A ⊓ B        | `AND:(A),(B)`                 |
| ∃r.A         | `SOME:r:(A)`                  |
| A ⊓ ∃r.B    | `AND:(A),(SOME:r:(B))`        |

---

## Direct LLM Equivalence Queries & Branches

- **`master`** (this branch): direct LLM equivalence queries (`LLMOracle` + `QuerySettings`/`MQSettings`/`EQSettings`) over a target ontology's signature, backed by `vLLM` or HuggingFace.
- **`paper-reproduction`**: reproduces the original [ExactLearner-LLM](https://github.com/MatteoMagnini/ExactLearner-LLM) paper setup with PAC-sampling equivalence queries (`PACOracle`), paper MQ prompts, and `--oracle axioms|signature`.
- **`feature/repair`**: active experimental branch adding hypothesis repair (`learner/repair.py`) on top of `master`.

### Key LLM EQ options

| Flag | Effect |
|---|---|
| `--eq-check-domain off\|names` | Optionally include a domain-vocabulary note listing concepts and roles in the MQ system prompt |
| `--eq-memory` | List counterexamples rejected at earlier EQs in subsequent EQ prompts |
| `--eq-explain` | Add corrective explanations to EQ retry feedback lines |
| `--eq-el-rules` | State EL grammar restrictions (`SubClassOf`, `and`, `some` only) upfront in the EQ prompt |
| `--eq-mask N` | After the first accepted counterexample, run a masked phase of `N` counterexamples hiding H's left-hand concepts |
| `--eq-none` / `--no-eq-none` | Allow (default) or disallow `"none"` to declare H complete |
| `--eq-temperature T` | Sample counterexample prompts at temperature `T` (seeded by `--seed`); MQs keep `--temperature` |
| `--eq-attempts N` | Maximum counterexample attempts per EQ (default `3`) |
| `--eq-max-new-tokens N` | Minimum generation budget for counterexample prompts (never below `--max-new-tokens`, at least `128`) |
| `--max-eqs N` | Stop after `N` EQs (default `50`) |
| `--max-failed-eqs N` | Tolerate `N` consecutive failed EQs before stopping (default `0`) |
| `--saturation paper\|hierarchy` | Right-side saturation order (`hierarchy` orders root names general-first by H and skips ruled-out candidates) |
| `--repair` | Dispute and weaken H axioms immediately during an EQ when a proposal already follows from H (`learner/repair.py`) |
| `--repair-temperature T` | Sampling temperature for fresh uncached repair MQs (`0`: replay normal cache) |
| `--no-phase1` | Skip Phase 1 (pair-wise atomic MQs) so H starts empty (old name `--no-precompute` still works) |

**Run configurations.** Runs can be described in JSON (`utils/experiment/config_schema.py`, with `extends` inheritance) and passed via `--config FILE`; CLI flags override config values. Inspect a config with `python -m utils.experiment.config_schema FILE check` or `resolve`.

```bash
python run.py --config run.json --ontology ontologies/animals.owl --seed 0 --model <hf-path>
```

---

## Oracle skills (optional, ReasonerOracle only)

`ReasonerOracle` accepts an `oracle_skills` dict that probabilistically transforms counterexamples before returning them, simulating a more varied teacher:

```python
oracle = ReasonerOracle(
    path="ontologies/medical.ttl",
    oracle_skills={
        "saturate_left":    0.8,   # add concept names to the LHS
        "unsaturate_right": 0.5,   # remove atoms from the RHS
        "compose_left":     0.6,   # replace LHS atom with a subclass from O
        "compose_right":    0.6,   # replace RHS atom with a superclass from O
    }
)
```

Each skill is applied independently with the given probability whenever a counterexample is found. All produced counterexamples are guaranteed to be O-entailed and H-not-entailed: the base counterexample is an axiom of O not entailed by H; `saturate_left` only adds conjuncts to the LHS, which keeps the GCI O-entailed, and checks that H still does not entail it; every other skill re-checks both conditions before accepting a change.

The skills draw from a `random.Random(seed)` owned by the oracle (`seed=0` by default; `None` for a fresh seed each run). Omit `oracle_skills` (or pass `{}`) for an oracle without randomness that always returns the first unentailed axiom of O, in the order of their string forms.

**Reproducibility:** the learner and `ReasonerOracle` iterate signatures, existentials, O and H in sorted order, never in Python's set order (which changes per process with hash randomisation). With the same ontology and seed, a run asks the same queries in the same order, and gives the same H and the same MQ/EQ counts, in every process.

**Progress guard:** none of the cases below happens with a correct oracle; all can with an LLM, whose answers can contradict each other.
- If the oracle returns a counterexample already entailed by H, `learn_el_terminology` stops with a warning instead of looping until `max_eqs`.
- If the O-essential computed from a counterexample is already entailed by H, it is skipped with a warning and learning continues. Learning stops only if the same counterexample comes back with H unchanged, as a deterministic LLM judge would return it. With PAC sampling, every equivalence query draws fresh statements, so the run continues, as upstream's does.
- If a counterexample cannot be normalised to a GCI with a concept name on one side (Lemma 4), the oracle accepted it but rejected every smaller GCI it implies. A consistent oracle always admits one, so this means the oracle contradicted itself. The counterexample is skipped with a warning saying so, under the same rule: learning stops only if it comes back with H unchanged.
- If right decomposition (Lemma 5) produces a GCI it has already produced for the same counterexample, `compute_right_essential` stops there and returns that GCI, as upstream's `decomposeRight` does. With a consistent oracle decomposition never repeats, so this guard does not change any run with ELK. It does fire when the model contradicts itself. For example, the model denies `Person ⊑ Researcher` but accepts `Person ⊑ Researcher ⊓ ∃manages.C`, and also `Researcher ⊑ Person ⊓ ∃manages.C`. Then decomposition alternates between `Person ⊑ ∃manages.C` and `Researcher ⊑ ∃manages.C` forever. In the paper reproduction, desaturation makes this likelier: H can drop `Researcher` from the question, so the model is only asked `Person ⊑ ∃manages.C`. The guard is part of the learner, so it applies to every oracle.
