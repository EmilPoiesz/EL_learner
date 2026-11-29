"""
Run configurations: the settings of an LLM learning run as one JSON file instead
of a row of flags, and the catalogue of every option such a file can hold.

A configuration nests like the setup it describes:

    {
      "cluster": "olivia", "model": "Mistral-7B-Instruct-v0.3",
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
takes demo.py's default.  An unknown key, a value of the wrong type or a choice
that does not exist is an error, naming the key.  ``experiment``, ``description``
and ``based_on`` are free text for the record.

``demo.py --config FILE`` turns the run options into its own flags (``to_argv``),
before the flags given on the command line, which therefore win.  The job options
(cluster, model, ontologies, seeds) are read by the batch script, which starts one
demo.py run per ontology and seed: ``python -m learner.run_config FILE get seeds``.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any

META_KEYS = ("experiment", "description", "based_on", "extends")


@dataclass(frozen=True)
class Option:
    """One setting.  ``flag``: the demo.py flag it becomes (None: read by the batch
    script).  ``choices``: (value, what it means) pairs; for a bool, the meaning of
    true and of false.  ``default``: demo.py's default (None: unset)."""

    key: str
    title: str
    kind: str                       # choice | bool | int | float | str | names | seeds
    help: str
    flag: str | None = None
    default: Any = None
    choices: tuple[tuple[Any, str], ...] = ()
    env: str | None = None          # the batch script's variable before configs
    nullable: bool = False
    required: bool = False
    invert: bool = False            # bool whose *false* sets the flag (phase1 -> --no-precompute)
    aliases: tuple[tuple[str, str], ...] = ()   # (old name, choice it now is)
    minimum: int = 0                # for an int
    above: float = 0.0              # for a float: at least this (or more than it, with open_range)
    below: float | None = None      # for a float: less than this
    open_range: bool = False        # for a float: the value must be more than ``above``
    multi: bool = False             # a choice that may also be a list: one run per value
    see: tuple[str, ...] = field(default=())   # experiments that tell its story


@dataclass(frozen=True)
class Group:
    key: str
    title: str
    help: str


GROUPS: tuple[Group, ...] = (
    Group("", "Run", "One job per ontology; in each, one learning run per seed."),
    Group("learner", "Learner", "Algorithm 1 (learn_el_terminology): where H starts and when learning stops."),
    Group("oracle", "Oracle", "The model that answers the queries, and how it is asked."),
    Group("oracle.mq", "Membership queries", "Does O entail this GCI? Asked during refinement, and in Phase 1."),
    Group("oracle.eq", "Equivalence queries", "Is H complete, and if not, which statement does it miss?"),
    Group("oracle.eq.counterexample", "Counterexample",
          "How the model is asked to name a statement that is true in O but does not follow from H."),
    Group("oracle.eq.check", "Check",
          "A counterexample is used only if it parses, uses names in scope, does not follow from H, "
          "and the model accepts it when asked again as a membership query."),
)

_PAPER_MQ = ("The paper's MQ: H-entailed questions are answered without the model, a conjunction "
             "on the right is asked one conjunct at a time, and both sides are desaturated against H.")

OPTIONS: tuple[Option, ...] = (
    # --- Job -------------------------------------------------------------------
    Option("cluster", "Cluster", "choice",
           "Where the jobs run. bf16 answers differ slightly between GPU types, so runs on the two "
           "clusters are not comparable answer for answer. The batch script refuses a config for the "
           "other cluster.",
           choices=(("fox", "Fox, one A100 80GB (account ec30)."),
                    ("olivia", "Olivia, one GH200 (account nn9851k), transformers pinned to Fox's 4.57.1.")),
           nullable=True, see=("cex4-olivia", "cex6")),
    Option("model", "Model", "str",
           "The model's folder under the cluster's model root (MODEL_ROOT in scripts/hpc.env), e.g. "
           "Mistral-7B-Instruct-v0.3 or Olmo-3.1-32B-Think. Unset: hpc.env's MODEL.",
           env="MODEL", nullable=True, see=("cex20",)),
    Option("ontologies", "Ontologies", "names",
           "Target ontologies by name (ontologies/<name>.owl): one job each. The result is scored "
           "against each one.", env="ONTOLOGY", required=True),
    Option("seeds", "Seeds", "seeds",
           "One learning run per seed. A seed changes a run only where something is sampled.",
           flag="--seed", default=0, env="SEEDS", see=("cex11",)),
    # --- Learner ---------------------------------------------------------------
    Option("learner.phase1", "Phase 1", "bool",
           "Whether learning starts with an MQ for every ordered pair of concept names.",
           flag="--no-precompute", default=True, invert=True, env="PRECOMPUTE",
           choices=((True, "First an MQ for every ordered pair of concept names (272 on animals, 42 on "
                           "university); the first EQ comes after. While no counterexample is accepted, the "
                           "score measures these MQs."),
                    (False, "H starts empty: every GCI comes from a counterexample and the refinement MQs "
                            "after it, so the score measures the equivalence oracle.")),
           see=("cex12",)),
    Option("learner.max_eqs", "EQs per run", "int",
           "Stop after this many equivalence queries, failed ones included. Unset: 50, or the PAC budget.",
           flag="--max-eqs", nullable=True, env="MAX_EQS", see=("cex12", "cex19")),
    Option("learner.max_failed_eqs", "Failed EQs tolerated", "int",
           "EQs in a row without a usable counterexample before learning stops. The next EQ asks again, "
           "with the reasons the earlier answers failed in its prompt. 0: the first failed EQ ends learning. "
           "From 2026-11-16 the standard sets 0 and oracle.eq.counterexample.attempts 10: one rule, stop "
           "after 10 unusable answers in a row (before: 3 attempts per EQ, 6 failed EQs, 18 attempts).",
           flag="--max-failed-eqs", default=0, env="MAX_FAILED_EQS", see=("cex19",)),
    Option("learner.reuse_counterexamples", "Keep what a counterexample taught", "bool",
           "Whether the learner holds on to a counterexample's information beyond the paper's round. "
           "Not in the paper; added 2026-11-16 (note counterexample-reuse). A round can learn a fact other "
           "than the one sent, and without Phase 1 H can then still miss the counterexample (cex26+: 4 of "
           "232 true accepted counterexamples).",
           flag="--reuse-counterexamples", default=False, env="REUSE_COUNTEREXAMPLES",
           choices=((True, "(1) When decomposition on the right moves from A to a name A′ of the root's "
                           "label, A ⊑ A′ (already confirmed) is added to H too if H lacks it. (2) After a "
                           "round that extended H, the same counterexample again, without an EQ, while H does "
                           "not entail it; reused rounds don't count towards learner.max_eqs, and one that adds "
                           "nothing ends the reuse."),
                    (False, "As in the paper: each round adds one O-essential inclusion and starts with an EQ.")),
           see=()),
    Option("learner.repair", "Repair from proposals that follow from H", "bool",
           "Not in the paper; added 2026-11-23 (Exploration page, \"Finding mistakes\"). In the Qwen3-14B runs "
           "every counterexample proposal that already followed from H followed from one wrong H axiom (58 of 58), "
           "mostly its correct core; asked on its own, the model denies the wrong parts (repair probe: 17 correct, "
           "0 wrong). In the simulation every wrong answer the model is inconsistent about is removed.",
           flag="--repair", default=False, env="REPAIR",
           choices=((False, "As in the paper: such a proposal is unusable and the EQ asks again."),
                    (True, "The H axioms the proposal follows from are found; each of their parts is asked on its "
                           "own (without the H layer) and the denied parts are refuted (a filler part by part); H "
                           "is weakened until it entails no refuted statement, also at every EQ; a refuted statement "
                           "is answered no by every later MQ. The proposal is then learned if H misses it and the "
                           "model confirms it."))),
    Option("learner.repair_majority", "Repair: a majority before refuting", "bool",
           "With repair: whether a part the model denies is asked again before it is refuted. Added "
           "2026-11-26: a refutation is permanent, and one sampled \"no\" can be wrong; in the "
           "refutation-policy simulation a model that doubts true statements refuted several per run "
           "(cex54, Qwen3-32B: at least four). Needs oracle.repair_temperature > 0 (fresh samples).",
           flag="--repair-majority", default=False, env="REPAIR_MAJORITY", see=("cex54",),
           choices=((False, "One \"no\" refutes the part."),
                    (True, "After a \"no\" the part is asked again: a second \"no\" refutes it, after a "
                           "\"yes\" a third answer decides (a majority of 3). About 1.3 more questions per "
                           "\"no\": 3-4% of an animals run on Qwen3-14B."))),
    Option("learner.repair_at_once", "Repair: during the EQ", "bool",
           "With repair: whether a proposal that follows from H is repaired from at once, during the EQ. "
           "Added 2026-11-26: after the EQ, the model works against the unrepaired H for the rest of the EQ "
           "(2-3 attempts on average in cex53-54, about 2 such proposals per EQ) and is told its proposal "
           "could not be used.",
           flag="--repair-at-once", default=False, env="REPAIR_AT_ONCE", see=("cex53", "cex54"),
           choices=((False, "The proposals are collected; the repair runs after the EQ, whatever its outcome."),
                    (True, "The repair runs at the proposal; if it changes H, the EQ ends: with the proposal as "
                           "its counterexample when the repair confirmed it and H now misses it, else the next "
                           "round's EQ shows the repaired H (more rounds, which count towards the EQ cap); if H "
                           "did not change, the attempts go on."))),
    Option("learner.refuted_per_repair", "Repair: refutations kept only for one repair", "bool",
           "With repair: whether the refuted statements outlast the repair that refuted them. Added "
           "2026-11-27: the persistent list answers every later MQ and counterexample check about them "
           "\"no\" without asking, so one sampled \"no\" (at oracle.repair_temperature) overrides the "
           "model's greedy answers for the rest of the run. Per repair, the list only keeps the dispute and "
           "the weakening of one proposal consistent.",
           flag="--refuted-per-repair", default=False, env="REFUTED_PER_REPAIR",
           choices=((False, "A refuted statement stays refuted for the whole run: answered no by every later "
                            "MQ, rejected by the counterexample check, and H is checked against the list at "
                            "the start of every round."),
                    (True, "The list is emptied before and after each proposal's repair. Afterwards the model "
                           "is asked again as usual, nothing checks H against earlier refutations, and a removed "
                           "wrong axiom can come back (and be repaired again when a proposal follows from it)."))),
    Option("learner.repair_until_confirmed", "Repair: until α follows from confirmed parts", "bool",
           "With repair: whether one repair looks past the first justification of α. Added 2026-11-27: a repair "
           "disputes one minimal H′ ⊨ α, and when α still follows from H afterwards it may do so through axioms "
           "nobody asked about, whose wrong parts then stay.",
           flag="--repair-until-confirmed", default=False, env="REPAIR_UNTIL_CONFIRMED",
           choices=((False, "One justification per repair: H′ is disputed once, and if H still entails α the "
                            "repair is done."),
                    (True, "The repair remembers the parts the model confirmed and does not ask them again. While H "
                           "still entails α but the confirmed parts still in H do not, it disputes one more minimal "
                           "H′ ⊨ α (asking only parts not yet asked) and weakens again; at most 20 rounds."))),
    Option("learner.saturation", "Saturation", "choice",
           "How the learner saturates a right side (most of a run's model calls: cex44 animals ~3/4, ~7 in 8 "
           "of its fresh answers a no). Added 2026-11-23; in the simulation (scripts/explore_saturation.py) the "
           "same H in 119 of 120 cases and 13% fewer model questions.",
           flag="--saturation", default="paper", env="SATURATION",
           choices=(("paper", "As in the paper: every name at every node, in alphabetical order."),
                    ("hierarchy", "Not in the paper: names general first by H's subclass hierarchy, and a "
                                  "candidate that H shows to be at least as specific as a rejected one is not "
                                  "asked (a no to Animal rules out every name H puts below it). The same result "
                                  "with a sound H."))),
    # --- Oracle ----------------------------------------------------------------
    Option("oracle.kind", "Oracle", "choice",
           "What the model is given. Before 2026-11-11 these were called taught (axioms) and "
           "parametric (signature); the old names are still accepted.",
           flag="--oracle", default="reasoner", env="ORACLE", required=True,
           choices=(("axioms", "The ontology's axioms are in the system prompt; the model answers from them."),
                    ("signature", "Only the concept and role names; the model answers from its own knowledge, "
                                  "as in the paper. The ontology is only what the result is scored against.")),
           aliases=(("taught", "axioms"), ("parametric", "signature"))),
    Option("oracle.backend", "Inference backend", "choice",
           "Local LLM inference engine. vLLM is the default (PagedAttention, CUDA graphs, and "
           "automatic prefix caching on GPU); hf uses HuggingFace transformers.pipeline (works "
           "on CPU/MPS and reproduces pre-vLLM runs).",
           flag="--backend", default="vllm", env="BACKEND",
           choices=(("vllm", "vLLM offline engine with prefix caching (default; fast GPU inference)."),
                    ("hf", "HuggingFace transformers.pipeline (CPU/MPS compatible; pre-vLLM baseline)."))),
    Option("oracle.thinking", "Thinking", "bool",
           "Whether a hybrid model reasons before it answers (Qwen3-8B/14B/32B). Added 2026-11-16: with "
           "thinking on an MQ took minutes and cex35-37 ran into the time limit. Models without the switch "
           "in their chat template are not affected.",
           flag="--no-thinking", default=True, invert=True, env="THINKING",
           choices=((True, "The chat template as it is: a hybrid reasons in <think> first; only the text "
                           "after </think> is read."),
                    (False, "enable_thinking=False is passed to the chat template: a hybrid answers at once, "
                            "like an Instruct model. Part of the cache key.")),
           see=("cex35", "cex36", "cex37")),
    Option("oracle.temperature", "Decoding", "float",
           "0: greedy. Above 0: sampled at this temperature with Ollama's other defaults (top-k 40, top-p "
           "0.9, repeat penalty 1.1), seeded by the seed. Applies to the MQs, the judge and the check; the "
           "counterexample prompts have their own.", flag="--temperature", default=0.0, env="TEMPERATURE"),
    Option("oracle.repair_temperature", "Repair questions", "float",
           "How the repair step (learner.repair) asks the parts of the H axiom it disputes. Added 2026-11-23: "
           "in cex49 every repair question had already been asked by saturation in the same words, so the "
           "cached greedy answer, the yes that put the wrong part into H, was replayed and nothing was denied. "
           "0: as every other MQ (greedy or oracle.temperature, from the cache). Above 0: sampled at this "
           "temperature with Ollama's other defaults and never read from the cache, from a random stream of "
           "their own seeded by the seed, so the rest of the run draws what it would without them.",
           flag="--repair-temperature", default=0.0, env="REPAIR_TEMPERATURE", see=("cex49",)),
    Option("oracle.max_new_tokens", "Tokens per answer", "int",
           "The generation budget of every answer. Unset: 2 with a paper prompt, as the paper; EQ answers "
           "always get at least 128, and the counterexample prompts can have their own. A reasoning model needs room to finish thinking: an answer cut off "
           "before </think> counts as no answer.",
           flag="--max-new-tokens", nullable=True, env="MAX_NEW_TOKENS", minimum=1, see=("cex20",)),
    Option("oracle.mq.prompt", "Prompt", "choice",
           "How a membership query is asked. With a natural-language style the EQs are asked in natural "
           "language too. A list runs each prompt in turn (one run per prompt and seed).",
           flag="--prompt", default="paper-advanced", env="PROMPTS", multi=True,
           choices=(("paper-simple", "The paper's simple system prompt, 'Answer with only True or False.', and "
                                     "the axiom as the OWL API writes it. " + _PAPER_MQ),
                    ("paper-advanced", "The paper's advanced system prompt, four rules including 'entities with "
                                       "has part relation are not in a subclass relation'. " + _PAPER_MQ),
                    ("paper-nl-simple", "paper-simple with the axiom in the paper's natural language: \"Can Cat "
                                        "be considered a subcategory of 'Animal'?\""),
                    ("paper-nl-advanced", "paper-advanced in the paper's natural language.")),
           see=("cex4",)),
    Option("oracle.mq.asked_as", "Asked as", "choice",
           "How the learner's own MQs (Phase 1 and refinement) are asked. With a paper prompt only.",
           flag="--mq-asked-as", default="paper",
           choices=(("paper", "The paper's MQ in the prompt style, as the reproduction asks it."),
                    ("check", "Exactly as the counterexample check is asked (its form, system prompt and "
                              "question), so the model is not asked one statement in two ways within a run. "
                              "In cex19, half the accepted counterexamples were denied by the next "
                              "refinement MQ under the paper's prompt.")),
           see=("cex19",)),
    Option("oracle.eq.kind", "Equivalence oracle", "choice",
           "Who answers the equivalence queries.", flag="--eq", default="oracle", env="EQ",
           choices=(("oracle", "The model: it judges whether H is complete and names a counterexample."),
                    ("pac", "The paper's PAC sampling: random statements, and the first one H misses and the "
                            "model's MQ accepts is the counterexample."))),
    Option("oracle.eq.epsilon", "PAC accuracy ε", "float",
           "With pac: the sample budget is round((h·ln|X| − ln δ)/ε).", flag="--epsilon", default=0.2,
           open_range=True),
    Option("oracle.eq.delta", "PAC confidence δ", "float",
           "With pac: see ε.", flag="--delta", default=0.1, open_range=True, below=1.0),
    Option("oracle.eq.mode", "Mode", "choice",
           "How an EQ is asked. One prompt for a counterexample or 'yes' ('combined') was removed on "
           "2026-11-26: Mistral said 'yes' at once, even to an empty H, and every run since cex21 used the "
           "judge.", flag="--eq-mode", default="judge", env="EQ_MODES",
           choices=(("judge", "A yes/no question whether H is complete; if not, a second prompt for a "
                              "counterexample."),),
           see=("cex1", "cex4")),
    Option("oracle.eq.language", "Language", "choice",
           "The language of both EQ prompts (H, the counterexample asked for, the feedback) and of the "
           "answer, which is parsed in it.", flag="--eq-language", default="style", env="EQ_LANGUAGE",
           choices=(("style", "As the MQ prompt style: natural language with paper-nl-*, else Manchester "
                              "syntax."),
                    ("manchester", "Manchester syntax: \"Bird SubClassOf has_part some Wing\"."),
                    ("nl", "The paper's natural language: \"Bird is a subcategory of something that "
                           "has_part some Wing\", whatever the MQ prompt style.")),
           see=("cex1-cex11", "cex23")),
    Option("oracle.eq.counterexample.prompt", "Prompt", "choice",
           "How the counterexample is asked for. Only with mode judge. The variants tried before g2b "
           "(cex13-cex17: placeholder examples, the same with rules, examples about cars with brackets, "
           "triples 'Subject | relation | Object') were removed on 2026-11-26; every run since cex18 "
           "used g2b.", flag="--eq-generation", default="g2b", env="EQ_GENERATION",
           choices=(("g2b", "Examples about cars (Car SubClassOf has_component some Wheel, …), without "
                            "brackets; in natural language with --eq-language nl."),),
           see=("cex13-cex15", "cex16-cex17", "cex18")),
    Option("oracle.eq.counterexample.temperature", "Sampling", "float",
           "0: as the other queries. Above 0: only the counterexample prompts are sampled at this "
           "temperature (Ollama's other defaults), seeded by the seed, so the seeds propose different "
           "counterexamples while the MQs, the judge and the check stay as they are.",
           flag="--eq-temperature", default=0.0, env="EQ_TEMPERATURE", see=("cex11",)),
    Option("oracle.eq.counterexample.memory", "Memory", "bool",
           "Whether rejected counterexamples are remembered across EQs.",
           flag="--eq-memory", default=False, env="EQ_MEMORY",
           choices=((True, "Counterexamples the check rejected are listed in every later EQ's prompt, so "
                           "they are not proposed again."),
                    (False, "Only the current EQ's failed answers are listed.")),
           see=("cex10",)),
    Option("oracle.eq.counterexample.mask", "Masked phase", "int",
           "Accepted counterexamples in a masked phase after the first one; 0: off. In the phase the "
           "prompts (judge and counterexample) show an empty H, as in a fresh run, and leave every concept "
           "on the left side of an axiom of H out of scope, so an answer using one is unusable; the mask "
           "grows with H. Remembered rejections and carried retry lines that name a masked concept are "
           "left out. No judge is asked in the phase (it would be about the empty H shown; since 2026-11-26), and "
           "'none' is not offered. Only the prompts change: 'follows from H' and the learner use the real H. Judge mode only. Added "
           "2026-11-16 against fixation, after shuffling alone did not move animals off Bird (note "
           "fixation-probe).",
           flag="--eq-mask", default=0, env="EQ_MASK", minimum=0, see=()),
    Option("oracle.eq.judge", "The judge", "bool",
           "Whether each EQ starts with the judge's yes/no question, \"Does H capture everything true in "
           "O?\". Added 2026-11-26 to test it off: in cex53-54 it said no 157 times in 159 and cost 4-14% of "
           "a run, and its one university \"yes\" ended a run early; the counterexample prompt's \"none\" "
           "covers the same answer. Off needs oracle.eq.counterexample.none.",
           flag="--eq-judge", default=True, env="EQ_JUDGE", see=("cex51", "cex54"),
           choices=((True, "The judge first (not in the masked phase); a yes ends the EQ with H complete."),
                    (False, "No judge: straight to the counterexample prompt; only \"none\" ends the EQ "
                            "with H complete."))),
    Option("oracle.eq.counterexample.none", "'none' as an answer", "bool",
           "Whether the counterexample prompt lets the model answer 'none' when it knows nothing true in O "
           "that H misses; a 'none' ends learning like the judge's yes. Mode judge only; not offered in the "
           "masked phase. Added 2026-11-24: the judge said no in every Qwen3 run (0 yes of 281), and at the "
           "end of a university run the model, with nothing left it believes, reasoned until the token "
           "budget ran out (cex50: 30 empty answers, about 80 minutes).",
           flag="--eq-none", default=False, env="EQ_NONE", see=("cex50",),
           choices=((False, "One statement and nothing else; a run ends only when the judge says yes or "
                            "the EQs fail."),
                    (True, "The prompt adds: if every statement you know to be true in O already follows "
                           "from H, reply with exactly one word instead: none."))),
    Option("oracle.eq.counterexample.explain", "Explain failures", "bool",
           "Whether a retry line also says what to do instead of the failed answer.",
           flag="--eq-explain", default=False, env="EQ_EXPLAIN",
           choices=((True, "The reason, then one sentence: EL has no negation; only SubClassOf, and, "
                           "some; a statement, not a concept; only the listed names (the "
                           "other direction of a listed role with the sides swapped); a trivially "
                           "true statement, or one H implies; a statement the model's own check "
                           "rejected. Nothing of the signature is named."),
                    (False, "Only the reason: \"'X' already follows from H\", \"'X' is not of the form "
                            "'C SubClassOf D'\".")),
           see=("cex28",)),
    Option("oracle.eq.counterexample.explain_form", "Explain more forms", "bool",
           "With explain: whether three more failures get their own sentence. Added 2026-11-26: in "
           "cex54 Qwen3-32B wrote '¬', inverse roles ('inverse(r)', 'r^', 'r inv') and 'Nothing', got "
           "only a generic line or 'not a concept name in scope', and repeated them (one university "
           "seed stopped on 9 inverse-role answers in one EQ).",
           flag="--eq-explain-form", default=False, env="EQ_EXPLAIN_FORM", see=("cex54",),
           choices=((True, "'¬': there is no negation; inverse roles: a role is only followed forward, "
                           "state it about the class on the other side; 'Nothing' or disjointness: EL "
                           "cannot say two classes share no members. Nothing of the signature is named."),
                    (False, "The cex28 explanations only."))),
    Option("oracle.eq.counterexample.attempts", "Attempts per EQ", "int",
           "Attempts at a usable counterexample per EQ; each retry lists why the earlier answers "
           "could not be used (each reason once). With learner.max_failed_eqs 0 (the standard from "
           "2026-11-16, attempts 10) this is the stopping rule: learning stops after this many unusable "
           "answers in a row, and an accepted counterexample starts the count again.", flag="--eq-attempts", default=3, env="EQ_ATTEMPTS", minimum=1),
    Option("oracle.eq.counterexample.max_new_tokens", "Tokens per counterexample", "int",
           "The generation budget of the counterexample prompts only; the MQs, the judge and the check "
           "keep oracle.max_new_tokens. Unset: that budget, but at least 128. A reasoning model has to "
           "think and then write a statement: in cex20, 29 of 38 attempts were cut off at 2048 tokens. "
           "A budget is a ceiling: an answer that ends sooner costs no more.",
           flag="--eq-max-new-tokens", nullable=True, env="EQ_MAX_NEW_TOKENS", minimum=1, see=("cex20",)),
    Option("oracle.eq.check.asked_as", "Asked as", "choice",
           "The form of the check's membership query. Since cex21 every run asked it in natural language; "
           "the MQ in the run's own prompt style ('mq') was removed on 2026-11-26.",
           flag="--eq-check", default="nl", env="EQ_CHECK",
           choices=(("nl", "The paper's natural-language MQ, \"Can Bird be considered a subcategory of "
                           "'something that has_part some Wing'?\", whatever the style."),),
           see=("cex4",)),
    Option("oracle.eq.check.system", "System prompt", "choice",
           "The check's system prompt; the MQs of learning keep the paper's (unless asked as the check). "
           "S1 since cex28. Removed on 2026-11-26: the MQs' own prompt (under paper-advanced its rule 2 made "
           "Mistral reject every has_part statement, cex6), S2-S4 (that prompt with its rules restated, "
           "cex8-cex27; S4 had the fewest false accepts in the check benchmark, but Olmo took it literally) "
           "and 'literal' (MQ-wording bench only).",
           flag="--eq-check-system", default="s1", env="EQ_CHECK_SYSTEM",
           choices=(("s1", "The paper's simple one: 'Answer with only True or False.'"),),
           see=("cex6", "cex8", "check-benchmark-the-check-on-its-own", "cex18", "cex20")),
    Option("oracle.eq.check.question", "Question", "choice",
           "The check's question: the paper's MQ. 'every' (\"Is it true that every C …?\", which rejected "
           "more of everything, true existentials included) and 'atonce' (the same with conjunctions spelled "
           "out) were only benchmarked and were removed on 2026-11-26.",
           flag="--eq-check-question", default="paper", env="EQ_CHECK_QUESTION",
           choices=(("paper", "The paper's MQ, in the form 'asked as' says."),),
           see=("check-benchmark-the-check-on-its-own",)),
    Option("oracle.eq.check.domain", "Domain", "choice",
           "What the check's system prompt says about the domain. With a paper prompt only; with "
           "MQs asked as the check, the learner's MQs get it too.",
           flag="--eq-check-domain", default="off", env="EQ_CHECK_DOMAIN",
           choices=(("off", "Nothing."),
                    ("names", "A note after the system prompt: the run's concept names and roles, which "
                              "come from one domain; read each name in that domain's sense and answer from "
                              "your knowledge of it. Against reading a name in its widest everyday sense "
                              "(Teacher: school teachers too), 2026-11-17.")),
           see=("mq-wording-bench",)),
)

BY_KEY: dict[str, Option] = {o.key: o for o in OPTIONS}


class ConfigError(ValueError):
    pass


def float_range(opt: Option) -> str:
    """The values a float option takes, in words: "≥ 0", "> 0", "> 0 and < 1"."""
    text = f"{'>' if opt.open_range else '≥'} {opt.above:g}"
    return text + (f" and < {opt.below:g}" if opt.below is not None else "")


def _check_value(opt: Option, value: Any) -> None:
    where = f"{opt.key}: "
    if value is None:
        if opt.nullable:
            return
        raise ConfigError(where + "may not be null")
    if opt.kind == "choice":
        allowed = [c for c, _ in opt.choices]
        values = value if opt.multi and isinstance(value, list) else [value]
        if not values:
            raise ConfigError(where + "expected at least one choice")
        for v in values:
            if (opt.key, v) in RETIRED_VALUES:
                raise ConfigError(where + f"{v!r} {RETIRED_VALUES[opt.key, v]}; this config can no longer "
                                  "be run as it was")
            if v not in allowed:
                raise ConfigError(where + f"{v!r} is not one of {', '.join(map(str, allowed))}")
    elif opt.kind == "bool":
        if not isinstance(value, bool):
            raise ConfigError(where + f"expected true or false, not {value!r}")
    elif opt.kind == "int":
        if isinstance(value, bool) or not isinstance(value, int) or value < opt.minimum:
            raise ConfigError(where + f"expected a whole number ≥ {opt.minimum}, not {value!r}")
    elif opt.kind == "float":
        low = value > opt.above if opt.open_range else value >= opt.above
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not low
                or (opt.below is not None and value >= opt.below)):
            raise ConfigError(where + f"expected a number {float_range(opt)}, not {value!r}")
    elif opt.kind == "str":
        if not isinstance(value, str) or not value:
            raise ConfigError(where + f"expected a name, not {value!r}")
    elif opt.kind == "names":
        if not isinstance(value, list) or not value or not all(isinstance(v, str) and v for v in value):
            raise ConfigError(where + f"expected a non-empty list of names, not {value!r}")
    elif opt.kind == "seeds":
        if (not isinstance(value, list) or not value
                or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in value)):
            raise ConfigError(where + f"expected a non-empty list of whole numbers, not {value!r}")


# Options removed from the code; a config that still sets one is a record of an old run.
# Choices removed from the code; a config that still uses one is a record of an old run.
_REMOVED = "was removed on 2026-11-26"
RETIRED_VALUES = {
    ("oracle.eq.check.asked_as", "mq"): f"{_REMOVED} (natural language since cex21)",
    ("oracle.eq.check.system", "paper"): f"{_REMOVED} (S1 since cex28)",
    ("oracle.eq.check.system", "s2"): f"{_REMOVED} (last used in cex27; S1 since cex28)",
    ("oracle.eq.check.system", "s3"): f"{_REMOVED} (never used in a run)",
    ("oracle.eq.check.system", "s4"): f"{_REMOVED} (last used in cex25; S1 since cex28)",
    ("oracle.eq.check.system", "literal"): f"{_REMOVED} (MQ-wording bench only)",
    ("oracle.eq.check.question", "every"): f"{_REMOVED} (benchmark only)",
    ("oracle.eq.check.question", "atonce"): f"{_REMOVED} (benchmark only)",
    ("oracle.eq.mode", "combined"): f"{_REMOVED} (the judge since cex21)",
}
RETIRED = {
    "oracle.resample": "removed on 2026-11-26 (used in cex47 only: sampling each repeat afresh hurt)",
    "oracle.eq.counterexample.shuffle": "removed on 2026-11-26 (never used in a run; the fixation probe "
                                        "found no help)",
}


def flatten(config: dict, prefix: str = "") -> dict[str, Any]:
    """{dotted key: value} for every option set in *config*; ConfigError on an unknown key."""
    out: dict[str, Any] = {}
    groups = {g.key for g in GROUPS}
    for name, value in config.items():
        key = f"{prefix}{name}"
        if not prefix and name in META_KEYS:
            continue
        if key in BY_KEY:
            value = dict(BY_KEY[key].aliases).get(value, value) if isinstance(value, str) else value
            _check_value(BY_KEY[key], value)
            out[key] = value
        elif key in groups:
            if not isinstance(value, dict):
                raise ConfigError(f"{key}: expected an object of settings")
            out.update(flatten(value, key + "."))
        elif key in RETIRED:
            raise ConfigError(f"{key}: {RETIRED[key]}; this config can no longer be run as it was")
        else:
            here = sorted({k[len(prefix):].split(".")[0] for k in [*BY_KEY, *groups]
                           if k.startswith(prefix) and k != prefix.rstrip(".")})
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
    """The configuration in *path* (resolving any ``extends`` parent), checked;
    ConfigError says what is wrong and where."""
    config = _resolve(path, set())
    flat = flatten(config)
    for opt in OPTIONS:
        if opt.required and opt.key not in flat:
            raise ConfigError(f"{opt.key}: required")
    return config


def value(config: dict, key: str) -> Any:
    """The setting of *key*: the config's, else the default."""
    return flatten(config).get(key, BY_KEY[key].default)


def ontology_path(name: str) -> str:
    return name if name.endswith((".owl", ".ttl")) else f"ontologies/{name}.owl"


def to_argv(config: dict) -> list[str]:
    """demo.py flags for the run options set in *config*.  A list of one ontology or one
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
    among several of them to demo.py's default."""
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
    """``python -m learner.run_config FILE [get KEY | check | resolve]``: for the batch script."""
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
