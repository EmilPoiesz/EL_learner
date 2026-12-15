"""
test_llm_oracle.py
==================
LLMOracle response handling without loading a model: the HuggingFace pipeline
is replaced by a stub that returns scripted responses.

1  a parseable response is cached and replayed without a second generation
2  an unparseable response raises OracleError and is not cached
3  a cached response that does not parse is regenerated and overwritten
4  EQ: judge 'yes' returns None; judge 'no' parses the counterexample line
5  EQ: counterexamples the LLM's own MQ keeps rejecting end in OracleError after 3 attempts
6  a cached response is not reused under a different max_new_tokens
7  yes/no extraction: final line first, <think> block ignored, fallback to last match
8  EQ: an unusable counterexample is asked for again, with the reason in the prompt
9  the counterexample line is found and unwrapped (fences, backticks, labels, full stop)
10 names outside the signature or the roles in scope are rejected, saying which
11 Manchester parsing: keywords in any case, prefixed and hyphenated names
12 sampling: Ollama's settings reach generate(); each seed has its own cache entries
14 natural language: rendering and parsing round-trip; an EQ in natural language
15 EQ: a counterexample H already entails is asked for again, saying so
16 EQ: its own system message and a budget of at least EQ_MIN_NEW_TOKENS
47 natural-language EQs: a relative clause read as the template's conjunction, hedges cut
48 ... but not a clause on a filler, not the left-hand side, not in Manchester syntax
49 EQ: why an answer failed, explained in one sentence naming nothing of the signature
50 EQ: the explain setting adds those sentences to the retry lines, and only it
51 EQ: a repeated unusable answer gets one retry line, saying how often (with 10 attempts per EQ, up to 10 times)
52 EQ: every attempt lists the concept names sorted
53 EQ: mask: after the first accepted counterexample, N EQs show an empty H with H's left-side concepts out of scope, without the judge
54 thinking off: enable_thinking=False reaches the chat template, and keys the cache apart from thinking on
56 a sampled MQ asked again is replayed from the cache (one draw per question and seed), as a greedy one
57 repair: MQ_without_H asks the model even where H entails the GCI (an MQ is answered from H); a refuted GCI is no without asking
58 repair_temperature: repair questions are sampled afresh (never from the cache) from their own random stream; 0 replays the cache
59 EQ none: the prompt offers 'none', a 'none' ends learning, not offered in the masked phase or by default
60 EQ: after a rejected proposal, later attempts are still counted as 'EQ (counterexample)'
61 EQ: each EQ logs a start line with the clock time, the seconds since the model was loaded and |H|
62 repair: the counterexample check answers no to a proposal that implies a refuted statement, without asking
63 EQ explain_form: '¬', inverse roles and 'Nothing' get their own sentence, only with the setting
64 token counts: the prompt's length whether the chat template returns the ids (4.x) or a mapping (5.x)
65 natural-language answers: roles written with spaces are rejoined in a fixed order, whatever the hash seed
66 a failed EQ the repair turned into progress: the next EQ does not say an EQ failed, nor repeat its reasons
67 judge off: no judge prompt, straight to the counterexample prompt; only "none" ends the EQ; needs none
68 repair_at_once: a proposal that follows from H calls the repair at once; if H changed, the EQ ends
72 start_run: a new run forgets the previous one: feedback, masked phase, records, refutations (H's reasoner: the learner's Hypothesis)
73 vLLM max_model_len for a hub id: read through AutoConfig; the default cap when unknown
74 a proposal that follows from H is recorded for the repair only in a run with repair
85 harmony (gpt-oss) replies are rewritten in the <think> shape: complete, cut off, final only
86 harmony models are decoded with their special tokens (vLLM and HF); reasoning_effort reaches the template
"""

from __future__ import annotations

import re

import pytest

from utils.llm.llm_cache import LLMCache
from utils.llm.llm_backend import (
    HFBackend, OLLAMA_SAMPLING, model_defaults_off, sampling_params, template_keeps_system,
)
from learner.el_types import ELConcept, GCI
from learner.el_o_essentials import desaturate
from learner.oracles.base import EQAnswerKind, OracleError, Step, step
from learner.repair import RepairResult
from learner.prompts import llm_prompts as prompts
from learner.prompts.counterexample_parser import (
    CounterexampleParseError, ParseFailure, parse_counterexample,
)
from utils.el.el_syntax import parse_manchester_gci
from learner.oracles.llm_oracle import (
    EQ_MIN_NEW_TOKENS, EQSettings, LLMOracle, MQSettings, QuerySettings, query_kind,
)
from learner.prompts.llm_prompts import MQ_SYSTEM_PROMPT

_GCI = GCI(ELConcept({"A"}), ELConcept({"B"}))


class _StubPipe:
    """Stands in for transformers.pipeline: returns scripted responses in order."""

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls = 0
        self.prompts: list[str] = []
        self.systems: list[str] = []
        self.budgets: list[int] = []
        self.kwargs: list[dict] = []

    def __call__(self, messages, generation_config=None, **kwargs):
        self.calls += 1
        self.kwargs.append(kwargs)
        self.prompts.append(messages[-1]["content"])
        self.systems.append(messages[0]["content"])
        self.budgets.append(generation_config.max_new_tokens if generation_config else None)
        reply = self.responses.pop(0)
        return [{"generated_text": messages + [{"role": "assistant", "content": reply}]}]


def _oracle(tmp_path, responses: list[str], *, settings: QuerySettings | None = None,
            h_reasoner=None, roles: set[str] | None = None) -> LLMOracle:
    pipe = _StubPipe(responses)
    oracle = LLMOracle(
        "stub",
        {"A", "B"},
        h_reasoner or (lambda gci: False),
        roles=roles,
        settings=settings or QuerySettings(max_new_tokens=16),
        engine=HFBackend.from_pipeline(pipe),
        cache=LLMCache(enabled=True, db_path=str(tmp_path / "cache.db")),
    )
    oracle._pipe = pipe
    return oracle


def _ask_gci(oracle, prompt: str = "Name one") -> GCI:
    """A query whose answer can fail to parse (tests 1-3)."""
    return oracle._query(prompt, parse=oracle._parse_counterexample, label="EQ (counterexample)")


def test_1_parseable_response_cached(tmp_path):
    oracle = _oracle(tmp_path, ["Thinking...\nA SubClassOf B"])
    assert _ask_gci(oracle) == _GCI
    assert _ask_gci(oracle) == _GCI          # second call served from the cache
    assert oracle._pipe.calls == 1
    (tmp_path / "mq").mkdir()
    oracle = _oracle(tmp_path / "mq", ["True"])
    assert oracle.MQ(_GCI) is True
    assert oracle.MQ(_GCI) is True           # the same for an MQ
    assert oracle._pipe.calls == 1


def test_2_unparseable_response_not_cached(tmp_path):
    oracle = _oracle(tmp_path, ["Let me think about whether", "A SubClassOf B"])
    with pytest.raises(ValueError, match="not of the form"):
        _ask_gci(oracle)
    assert _ask_gci(oracle) == _GCI          # regenerated, not replayed
    assert oracle._pipe.calls == 2


def test_3_stale_cached_response_regenerated(tmp_path):
    oracle = _oracle(tmp_path, ["A SubClassOf B"])
    messages = [
        {"role": "system", "content": MQ_SYSTEM_PROMPT},
        {"role": "user", "content": "Name one"},
    ]
    params = {"max_new_tokens": 16, "do_sample": False}
    oracle._cache.set("stub", messages, "cut off mid-sentence", params)
    assert _ask_gci(oracle) == _GCI
    assert oracle._cache.get("stub", messages, params) == "A SubClassOf B"


def test_4_eq_none_and_counterexample(tmp_path):
    oracle = _oracle(tmp_path, ["none"])
    assert oracle.EQ(set()).kind == EQAnswerKind.COMPLETE

    (tmp_path / "b").mkdir()
    # counterexample, then the MQ confirming the counterexample
    oracle = _oracle(tmp_path / "b", ["Reasoning...\nA SubClassOf B", "True"])
    assert oracle.EQ(set()).counterexample == _GCI


def test_5_inconsistent_counterexample_raises(tmp_path):
    # three counterexamples, each rejected by the model's own MQ
    # (the repeated A ⊑ B is answered from the MQ cache, so no third "no").
    oracle = _oracle(tmp_path, ["A SubClassOf B", "no", "A SubClassOf B", "B SubClassOf A", "no"])
    with pytest.raises(OracleError, match="no usable counterexample in 3 attempts.*you answered no"):
        oracle.EQ(set())
    assert oracle._pipe.responses == []


def test_6_cache_separated_by_budget(tmp_path):
    oracle = _oracle(tmp_path, ["True", "False"])
    assert oracle.MQ(_GCI) is True
    oracle._max_new_tokens = 1024             # same prompt, larger budget
    assert oracle.MQ(_GCI) is False           # asked again, not replayed
    assert oracle._pipe.calls == 2


def test_8_unusable_counterexample_asked_again(tmp_path):
    oracle = _oracle(tmp_path, ["Cat SubClassOf Animal", "A SubClassOf B", "True"])
    assert oracle.EQ(set()).counterexample == _GCI
    first, retry = oracle._pipe.prompts[0], oracle._pipe.prompts[1]
    assert "could not be used" not in first
    assert "Animal, Cat are not concept names in scope" in retry


@pytest.mark.parametrize("response", [
    "A SubClassOf B",
    "A SubClassOf B.",
    "Answer: `A SubClassOf B`",
    "```\nA SubClassOf B\n```",
    "- A SubClassOf B",
    '"A subclassof B"',
    "<think>Maybe B SubClassOf A?</think>\nA SubClassOf B",
])
def test_9_answer_line_unwrapped(tmp_path, response):
    oracle = _oracle(tmp_path, [])
    assert oracle._parse_counterexample(response) == _GCI


def test_10_names_out_of_scope_rejected(tmp_path):
    oracle = _oracle(tmp_path, [])
    oracle._roles = {"r"}
    assert oracle._parse_counterexample("A SubClassOf r some B") == GCI(
        ELConcept({"A"}), ELConcept(existentials={("r", ELConcept({"B"}))}))
    with pytest.raises(ValueError, match="s is not an object property in scope"):
        oracle._parse_counterexample("A SubClassOf s some B")
    with pytest.raises(ValueError, match="C is not a concept name in scope"):
        oracle._parse_counterexample("A SubClassOf C")
    with pytest.raises(ValueError, match="not of the form"):
        oracle._parse_counterexample("A is a kind of B")


@pytest.mark.parametrize("text, expected", [
    ("A subClassOf B", _GCI),
    ("A SubClassOf: B", _GCI),
    ("A AND C SubClassOf B", GCI(ELConcept({"A", "C"}), ELConcept({"B"}))),
    ("A SubClassOf has-part SOME ex:Leg",
     GCI(ELConcept({"A"}), ELConcept(existentials={("has-part", ELConcept({"ex:Leg"}))}))),
    ("owl:Thing SubClassOf B", GCI(ELConcept(), ELConcept({"B"}))),
    # A bracketed conjunction (Qwen brackets the whole right-hand side).
    ("Bird SubClassOf (Animal and Vertebrate and (has_part some Wing))",
     GCI(ELConcept({"Bird"}), ELConcept({"Animal", "Vertebrate"},
                                        {("has_part", ELConcept({"Wing"}))}))),
    ("(A and C) SubClassOf ((B and (r some (D and E))))",
     GCI(ELConcept({"A", "C"}), ELConcept({"B"}, {("r", ELConcept({"D", "E"}))}))),
    ("(A and B) and (r some (C and D)) SubClassOf E",
     GCI(ELConcept({"A", "B"}, {("r", ELConcept({"C", "D"}))}), ELConcept({"E"}))),
])
def test_11_manchester_parsing(text, expected):
    assert parse_manchester_gci(text) == expected


def test_12_sampling_settings_and_cache_by_seed(tmp_path):
    configs = []
    oracle = _oracle(tmp_path, ["True", "False"])
    pipe = oracle._pipe
    oracle._engine.pipe = lambda messages, generation_config=None: (configs.append(generation_config),
                                                                    pipe(messages))[1]
    oracle._sampling = {"do_sample": True, "temperature": 0.8, **OLLAMA_SAMPLING, "seed": 0}
    assert oracle.MQ(_GCI) is True
    assert oracle.MQ(_GCI) is True            # same seed: the first answer, from the cache
    oracle._sampling = {**oracle._sampling, "seed": 1}
    assert oracle.MQ(_GCI) is False           # another seed draws its own answer
    assert pipe.calls == 2
    config = configs[0]
    assert config.do_sample and config.temperature == 0.8
    assert (config.top_k, config.top_p, config.repetition_penalty) == (40, 0.9, 1.1)



def test_15_h_entailed_counterexample_asked_again(tmp_path):
    other = GCI(ELConcept({"B"}), ELConcept({"A"}))
    oracle = _oracle(tmp_path, ["B SubClassOf A", "A SubClassOf B", "True"])
    oracle._h_reasoner = lambda gci: gci == other
    assert oracle.EQ({other}).counterexample == _GCI
    assert "could not be used: 'B SubClassOf A' already follows from H" in oracle._pipe.prompts[1]


def test_16_eq_system_message_and_budget(tmp_path):
    oracle = _oracle(tmp_path, ["A SubClassOf B", "True"])
    oracle._max_new_tokens = 2               # the paper's MQ budget
    oracle._eq_system_msg = "eq system"
    assert oracle.EQ(set()).counterexample == _GCI
    assert oracle._pipe.systems == ["eq system", MQ_SYSTEM_PROMPT]   # counterexample, check
    assert oracle._pipe.budgets == [EQ_MIN_NEW_TOKENS, 2]


@pytest.mark.parametrize("response", [
    "An A SubClassOf the B.",
    "A A SubClassOf B",          # the article, then the concept named A
])
def test_17_leading_article_stripped(tmp_path, response):
    oracle = _oracle(tmp_path, [])
    assert oracle._parse_counterexample(response) == _GCI


def test_18_article_kept_when_stripping_does_not_help(tmp_path):
    oracle = _oracle(tmp_path, [])
    with pytest.raises(ValueError, match="'A Cat SubClassOf B' is not of the form"):
        oracle._parse_counterexample("A Cat SubClassOf B")
    prompt = prompts.eq_counterexample_prompt({"A", "B"}, set(), set())
    assert "  Car SubClassOf Vehicle\n" in prompt and "A SubClassOf B" not in prompt


_A_R_B = GCI(ELConcept({"A"}), ELConcept(existentials={("r", ELConcept({"B"}))}))


@pytest.mark.parametrize("response, expected", [
    ("A SubClassOf r B", _A_R_B),
    ("A r B", _A_R_B),
    ("An A r a B.", _A_R_B),
    ("A and r B SubClassOf B",
     GCI(ELConcept({"A"}, {("r", ELConcept({"B"}))}), ELConcept({"B"}))),
    ("A SubClassOf r some B", _A_R_B),
])
def test_19_role_without_some(tmp_path, response, expected):
    oracle = _oracle(tmp_path, [])
    oracle._roles = {"r"}
    assert oracle._parse_counterexample(response) == expected


def test_20_role_repair_needs_a_role_in_scope(tmp_path):
    oracle = _oracle(tmp_path, [])
    oracle._roles = {"r"}
    with pytest.raises(ValueError, match="'A s B' is not of the form"):
        oracle._parse_counterexample("A s B")
    with pytest.raises(ValueError, match="not of the form"):  # an explanation stays unusable
        oracle._parse_counterexample("A r B but does not follow from H, as H says nothing")


def test_21_counterexample_check_in_natural_language(tmp_path):
    oracle = _oracle(tmp_path, ["A SubClassOf B", "True"])
    assert oracle.EQ(set()).counterexample == _GCI
    assert oracle._pipe.prompts[1] == prompts.mq_prompt(_GCI)
    assert oracle.mq_count == 1


@pytest.mark.parametrize("response, expected", [
    ("A r B\n\nThis statement is true in O (birds have wings) but does not follow from H.", _A_R_B),
    ("A r B\n(This statement is true in O, but does not follow from H.)", _A_R_B),
    ("Reasoning first.\nA SubClassOf B", _GCI),
    ("B SubClassOf A\nA SubClassOf B", _GCI),
])
def test_22_statement_on_an_earlier_line(tmp_path, response, expected):
    oracle = _oracle(tmp_path, [])
    oracle._roles = {"r"}
    assert oracle._parse_counterexample(response) == expected


def test_23_no_line_parses_reports_the_last(tmp_path):
    oracle = _oracle(tmp_path, [])
    with pytest.raises(ValueError, match="'Because H says nothing' is not of the form"):
        oracle._parse_counterexample("Cat has wings\nBecause H says nothing.")


def test_24_check_system_prompt(tmp_path):
    oracle = _oracle(tmp_path, ["A SubClassOf B", "True", "True"])
    assert oracle.EQ(set()).counterexample == _GCI
    assert oracle._pipe.systems[1] == MQ_SYSTEM_PROMPT == "Answer with only True or False."
    assert oracle.MQ(GCI(ELConcept({"B"}), ELConcept({"A"}))) is True
    assert oracle._pipe.systems[2] == MQ_SYSTEM_PROMPT


@pytest.mark.parametrize("memory", [False, True])
def test_25_rejections_remembered_across_eqs(tmp_path, memory):
    eq2_replies = ["B SubClassOf A", "True"] if memory else ["no", "True"]
    oracle = _oracle(tmp_path, ["A SubClassOf B", "no", "B SubClassOf A", "True", *eq2_replies])
    oracle._eq = EQSettings(memory=memory)
    assert oracle.EQ(set()).counterexample == GCI(ELConcept({"B"}), ELConcept({"A"}))
    assert oracle.EQ(set()).counterexample == GCI(ELConcept({"B"}), ELConcept({"A"}))
    assert oracle._pipe.calls == 6
    if memory:
        assert "do not propose it again: 'A SubClassOf B'" in oracle._pipe.prompts[4]
    else:
        assert oracle._pipe.prompts[4] == oracle._pipe.prompts[1]  # re-checked A <= B
    assert oracle._rejected == (("A SubClassOf B",) if memory else ())


def test_26_only_counterexamples_sampled(tmp_path):
    configs = []
    oracle = _oracle(tmp_path, ["A SubClassOf B", "True"])
    pipe = oracle._pipe
    oracle._engine.pipe = lambda messages, generation_config=None: (configs.append(generation_config),
                                                                    pipe(messages))[1]
    oracle._eq, oracle._seed = EQSettings(temperature=1.0), 3
    assert oracle.EQ(set()).counterexample == _GCI
    counterexample, check = configs
    assert not check.do_sample
    assert counterexample.do_sample and counterexample.temperature == 1.0


def test_27_eq_settings():
    with pytest.raises(ValueError, match="check_domain must be one of"):
        MQSettings(check_domain="invalid")
    with pytest.raises(ValueError, match="attempts must be at least 1"):
        EQSettings(attempts=0)
    with pytest.raises(ValueError, match="mask must be at least 0"):
        EQSettings(mask=-1)
    with pytest.raises(ValueError, match="max_new_tokens must be at least 1"):
        QuerySettings(max_new_tokens=0)
    assert MQSettings().describe() == "natural language"
    assert MQSettings(check_domain="names").describe() == "natural language, names domain"
    assert EQSettings().describe() == "counterexample"
    assert EQSettings(memory=True, temperature=1.0).describe(3) == (
        "counterexample, rejections remembered across EQs, counterexamples sampled at temperature 1.0, seed 3")


def test_28_eq_attempts(tmp_path):
    oracle = _oracle(tmp_path, ["not a statement"])
    oracle._eq = EQSettings(attempts=1)
    with pytest.raises(OracleError, match="no usable counterexample in 1 attempts"):
        oracle.EQ(set())


def test_29_counterexample_prompt():
    prompt = prompts.eq_counterexample_prompt({"A", "B"}, {"r"}, set())
    for text in ("Car SubClassOf has_component some Wheel", "powered_by some Engine SubClassOf"):
        assert text in prompt
    question = prompt.split("Name one counterexample")[1]
    for text in ("(", "C SubClassOf"):
        assert text not in question


@pytest.mark.parametrize("response, expected", [
    ("(Bird lives_in Water)", "Bird SubClassOf lives_in some Water"),
    ("(Cat, eats, Meat)", "Cat SubClassOf eats some Meat"),
    ("(Bird, Has_Part, Wing)", "Bird SubClassOf has_part some Wing"),
    ("(Elephant SubClassOf Herbivore)", "Elephant SubClassOf Herbivore"),
    ("(Elephant, is-a, Mammal)", "Elephant SubClassOf Mammal"),
])
def test_32_brackets_and_tuples(tmp_path, response, expected):
    oracle = _oracle(tmp_path, [])
    oracle._sig, oracle._roles = {"Bird", "Cat", "Elephant", "Herbivore", "Mammal", "Meat",
                                  "Water", "Wing"}, {"eats", "has_part", "lives_in"}
    assert oracle._parse_counterexample(response) == parse_manchester_gci(expected)


def test_35_check_question(tmp_path):
    oracle = _oracle(tmp_path, ["A SubClassOf B", "True"])
    assert oracle.EQ(set()).counterexample == _GCI
    assert oracle._pipe.prompts[1] == "Can A be considered a subcategory of 'B'?"


@pytest.mark.parametrize("memory", [False, True])
def test_36_failed_eq_reasons_carried(tmp_path, memory):
    oracle = _oracle(tmp_path, ["not a statement", "A SubClassOf B", "no",
                                "B SubClassOf A", "True"])
    oracle._eq = EQSettings(attempts=2, memory=memory)
    with pytest.raises(OracleError):
        oracle.EQ(set())
    assert oracle.EQ(set()).counterexample == GCI(ELConcept({"B"}), ELConcept({"A"}))
    second = oracle._pipe.prompts[3]
    assert "'not a statement' is not of the form" in second
    assert ("do not propose it again: 'A SubClassOf B'" in second) == memory
    assert ("asked whether 'A SubClassOf B' is true in O" in second) == (not memory)
    assert oracle._failed == ()



def test_37_thinking_model_answer_after_think(tmp_path):
    # A template that opens <think> (Olmo 3 Think): only the text after </think> is
    # read; without </think> the budget ran out, which reads as no answer (False for
    # the paper's MQ) and is counted.
    oracle = _oracle(tmp_path, ["Birds are animals, so... </think>\n\nTrue",
                                "Let me think about whether every"])
    oracle._engine.thinks = True
    assert oracle.MQ(_GCI) is True
    assert oracle.MQ(GCI(ELConcept({"B"}), ELConcept({"A"}))) is False
    assert oracle.truncated == 1


def test_38_model_generation_defaults_off(tmp_path):
    # transformers 4.50-4.57 fill settings left at the library default from the model's own
    # generation config (Olmo: sampling at T 0.6); use_model_defaults=False stops that.
    # A generate() without the parameter (transformers 5) gets nothing.

    class Old:
        def generate(self, inputs=None, generation_config=None, use_model_defaults=None, **kwargs):
            pass

    class New:
        def generate(self, inputs=None, generation_config=None, **kwargs):
            pass

    assert model_defaults_off(Old()) == {"use_model_defaults": False}
    assert model_defaults_off(New()) == {}
    assert model_defaults_off(object()) == {}

    oracle = _oracle(tmp_path, ["True"])
    oracle._engine.generate_kwargs = model_defaults_off(Old())
    assert oracle.MQ(_GCI) is True
    assert oracle._pipe.kwargs == [{"use_model_defaults": False}]


def test_39_cut_off_reasoning_not_cached(tmp_path):
    # Under the paper's MQ a reply cut off before </think> reads as False; that is the
    # answer to this query, but it is not cached, so the next ask goes to the model.
    oracle = _oracle(tmp_path, ["Let me think about whether every",
                                "Birds are animals. </think> True"])
    oracle._engine.thinks = True
    assert oracle.MQ(_GCI) is False
    assert oracle.MQ(_GCI) is True            # asked again, not replayed as False
    assert oracle.MQ(_GCI) is True            # the full answer is cached
    assert (oracle._pipe.calls, oracle.truncated) == (2, 1)

    # A cut-off reply cached by an older version counts as a miss.
    (tmp_path / "stale").mkdir()
    stale = _oracle(tmp_path / "stale", ["Done. </think> True"])
    stale._engine.thinks = True
    messages = [{"role": "system", "content": MQ_SYSTEM_PROMPT},
                {"role": "user", "content": prompts.mq_prompt(_GCI)}]
    stale._cache.set("stub", messages, "cut off mid-thought", {"max_new_tokens": 16, "do_sample": False})
    assert stale.MQ(_GCI) is True and stale._pipe.calls == 1


def test_40_repeated_eq_is_a_new_prompt(tmp_path):
    oracle = _oracle(tmp_path, ["not a statement", "not a statement", "not a statement",
                                "not a statement", "not a statement", "not a statement",
                                "A SubClassOf B", "True"])
    for _ in range(2):
        with pytest.raises(OracleError, match="no usable counterexample"):
            oracle.EQ(set())
    first, second = oracle._pipe.prompts[:3], oracle._pipe.prompts[3:6]
    assert not any("in a row" in p for p in first)
    assert all("The previous equivalence query in a row gave no usable answer" in p for p in second)
    assert set(first).isdisjoint(second)
    assert oracle.EQ(set()).counterexample == _GCI                      # a usable counterexample resets the count
    assert "The previous 2 equivalence queries in a row" in oracle._pipe.prompts[6]
    assert oracle._failed_eqs == 0


def test_41_proposals_recorded_unlabelled_and_labelled_post_run(tmp_path, capsys):
    from utils.experiment.evaluation import label_eq_proposals

    responses = ["not a statement", "B SubClassOf A", "no", "A SubClassOf B", "True"]
    oracle = _oracle(tmp_path, responses)
    oracle._verbose = True
    assert oracle.EQ(set()).counterexample == _GCI
    out = capsys.readouterr().out
    assert dict(oracle.eq_outcomes) == {"unusable": 1, "rejected": 1, "accepted": 1}
    assert "in O]" not in out
    assert oracle.eq_proposals == [
        {"eq": 1, "gci": "B ⊑ A", "decision": "rejected", "attempt": 2},
        {"eq": 1, "gci": "A ⊑ B", "decision": "accepted", "attempt": 3},
    ]

    outcomes, proposals = label_eq_proposals(oracle, lambda gci: gci == _GCI)
    assert outcomes == {"unusable": 1, "false rejected": 1, "true accepted": 1}
    assert proposals == [
        {"eq": 1, "gci": "B ⊑ A", "decision": "rejected", "attempt": 2, "true": False},
        {"eq": 1, "gci": "A ⊑ B", "decision": "accepted", "attempt": 3, "true": True},
    ]


def test_42_learners_notation_read_back():
    import random
    from utils.el.el_syntax import parse_dl_gci
    E = lambda atoms=(), ex=(): ELConcept(frozenset(atoms), frozenset(ex))
    rnd = random.Random(0)

    def concept(depth):
        atoms = rnd.sample(["A", "B", "Cat", "has-part", "ex:Meat"], rnd.randint(0, 2))
        ex = [(rnd.choice(["r", "has_part", "ex:eats"]), concept(depth - 1))
              for _ in range(rnd.randint(0, 2 if depth else 0))]
        return E(atoms, ex)

    for _ in range(300):
        gci = GCI(concept(2), concept(2))
        assert parse_dl_gci(str(gci)) == gci
    assert parse_dl_gci("Professor ⊑ ∃teaches.(Module)") == GCI(E({"Professor"}), E((), {("teaches", E({"Module"}))}))
    with pytest.raises(ValueError):
        parse_dl_gci("Professor SubClassOf Person")


def test_43_mqs_use_natural_language_check_prompt(tmp_path):
    gci = GCI(ELConcept({"A"}), ELConcept(existentials={("r", ELConcept({"B"}))}))
    oracle = _oracle(tmp_path, ["True"], roles={"r"})
    assert oracle.MQ(gci) is True
    assert oracle.mq_count == 1
    assert oracle._pipe.prompts == ["Can A be considered a subcategory of 'something that r some B'?"]
    assert oracle._pipe.systems == [MQ_SYSTEM_PROMPT]


def test_44_counterexample_budget(tmp_path):
    oracle = _oracle(tmp_path, ["not a statement", "A SubClassOf B", "True"])
    oracle._eq = EQSettings(max_new_tokens=4096)
    assert oracle.EQ(set()).counterexample == _GCI
    assert oracle._pipe.budgets == [4096, 4096, 16]   # 2 attempts, check
    # Raising oracle.max_new_tokens propagates to EQs (eq.max_new_tokens never clamps it down).
    (tmp_path / "higher").mkdir()
    oracle2 = _oracle(tmp_path / "higher", ["A SubClassOf B", "True"])
    oracle2._max_new_tokens = 16384
    oracle2._eq = EQSettings(max_new_tokens=8192)
    assert oracle2.EQ(set()).counterexample == _GCI
    assert oracle2._pipe.budgets == [16384, 16384]
    with pytest.raises(ValueError, match="max_new_tokens must be at least 1"):
        EQSettings(max_new_tokens=0)
    assert "4096 tokens per counterexample" in EQSettings(max_new_tokens=4096).describe()


def test_45_query_stats(tmp_path):
    other = GCI(ELConcept({"B"}), ELConcept({"A"}))
    oracle = _oracle(tmp_path, ["A SubClassOf B", "True", "True"])
    with step(Step.EQ):
        assert oracle.EQ(set()).counterexample == _GCI                 # counterexample, check (an MQ)
    with step(Step.SATURATION):
        assert oracle.MQ(other) is True                 # fresh MQ
        assert oracle.MQ(other) is True                 # asked again: from the cache
    stats = oracle.query_stats
    assert set(stats) == {("EQ", "EQ (counterexample)"), ("EQ", "MQ (check)"),
                          ("saturation", "MQ")}
    assert stats[("EQ", "MQ (check)")]["generated"] == 1 and stats[("EQ", "MQ (check)")]["seconds"] >= 0
    assert (stats[("saturation", "MQ")]["asked"], stats[("saturation", "MQ")]["cached"],
            stats[("saturation", "MQ")]["generated"]) == (2, 1, 1)
    assert oracle.mq_by_step == {"EQ": 1, "saturation": 2}
    assert query_kind("MQ (check, names domain)") == "MQ (check)"
    assert query_kind("MQ (names domain)") == "MQ"
    assert query_kind("EQ (counterexample or yes)") == "EQ (counterexample or yes)"


def _not_gci(line):
    return CounterexampleParseError(ParseFailure.NOT_A_GCI, line)


def _out_of_scope(line, names=(), roles=()):
    return CounterexampleParseError(ParseFailure.OUT_OF_SCOPE, line, names, roles)


_NO_ANSWER = CounterexampleParseError(ParseFailure.NO_ANSWER, "")


@pytest.mark.parametrize("error, expected", [
    (_not_gci("B and not A SubClassOf A"), "no 'not'"),
    (_not_gci("A intersectionOf B"), "'intersectionOf' cannot"),
    (_not_gci("A SubClassOf r_s only B"), "'only' cannot"),
    (_not_gci("A and r_s some B"), "names a concept"),
    (_out_of_scope("A SubClassOf employs some B", roles=["employs"]), "two sides swapped"),
    (_out_of_scope("A SubClassOf q some B", roles=["q"]), "object properties listed"),
    (_out_of_scope("A SubClassOf Z", names=["Z"]), "concept names listed"),
    (_NO_ANSWER, "cut off while reasoning"),
])
def test_49_failures_explained(error, expected):
    explanation = prompts.explain_unusable(error)
    assert expected in explanation
    assert "employed_by" not in explanation and "r_s" not in explanation   # no names of the signature
    # Truncation hint respects allow_none (masked phase omits "'none'").
    assert "'none'" in prompts.explain_unusable(_NO_ANSWER, allow_none=True)
    assert "'none'" not in prompts.explain_unusable(_NO_ANSWER, allow_none=False)
    # An answer with quotes in it is read as it is.
    assert "no 'not'" in prompts.explain_unusable(_not_gci("Bird's wing SubClassOf not Fish"))
    assert "no 'not'" in prompts.explain_unusable(_not_gci("It's B and not A SubClassOf A, isn't \"it\""))
    assert prompts.explain_unusable(ValueError("any other error")) == ""


@pytest.mark.parametrize("response, concepts, roles, kind, message", [
    ("", set(), set(), ParseFailure.NO_ANSWER, "no answer line in ''"),
    ("A is a kind of B", {"A", "B"}, set(), ParseFailure.NOT_A_GCI,
     "'A is a kind of B' is not of the form 'C SubClassOf D' in Manchester syntax"),
    ("A SubClassOf Z", {"A"}, set(), ParseFailure.OUT_OF_SCOPE,
     "'A SubClassOf Z': Z is not a concept name in scope"),
    ("A and Y SubClassOf q some Z", {"A"}, {"r"}, ParseFailure.OUT_OF_SCOPE,
     "'A and Y SubClassOf q some Z': Y, Z are not concept names in scope; q is not an object property in scope"),
])
def test_49c_parse_errors_keep_their_messages(response, concepts, roles, kind, message):
    """The message is shown to the model on a retry, so its text is part of the prompt."""
    with pytest.raises(CounterexampleParseError) as caught:
        parse_counterexample(response, concepts, roles)
    assert caught.value.kind == kind and str(caught.value) == message


def test_49b_el_rules_prompt_option(tmp_path):
    assert "EL syntax rules stated" in EQSettings(el_rules=True).describe()
    assert "EL syntax rules" not in EQSettings().describe()
    for enabled in (False, True):
        (tmp_path / str(enabled)).mkdir()
        oracle = _oracle(tmp_path / str(enabled), ["A SubClassOf B", "True"])
        oracle._eq = EQSettings(el_rules=enabled)
        assert oracle.EQ(set()).counterexample == _GCI
        prompt = oracle._pipe.prompts[0]
        assert (prompts.EL_RULES_LINE in prompt) is enabled


def test_50_explain_setting_in_retry_lines(tmp_path):
    trivial = GCI(ELConcept({"A", "B"}), ELConcept({"A"}))
    other = GCI(ELConcept({"B"}), ELConcept({"A"}))
    responses = ["A and B SubClassOf A", "B SubClassOf A", "A and not B SubClassOf A", "A SubClassOf B", "True"]
    for explain in (False, True):
        (tmp_path / str(explain)).mkdir()
        oracle = _oracle(tmp_path / str(explain), responses)
        oracle._eq = EQSettings(attempts=4, explain=explain)
        oracle._h_reasoner = lambda gci: gci in (trivial, other)
        assert oracle.EQ({other}).counterexample == _GCI
        last = oracle._pipe.prompts[-2]       # the last counterexample prompt; then the check
        assert "'A and B SubClassOf A' already follows from H" in last
        assert ("true of anything" in last) is explain
        assert ("H already implies it" in last) is explain
        assert ("no 'not'" in last) is explain


def test_51_repeated_reason_listed_once(tmp_path):
    oracle = _oracle(tmp_path, ["not a statement", "not a statement", "A SubClassOf B", "True"])
    assert oracle.EQ(set()).counterexample == _GCI
    second, third = oracle._pipe.prompts[1], oracle._pipe.prompts[2]
    assert "(you gave this answer" not in second
    assert third.count("'not a statement'") == 1
    assert "could not be used (you gave this answer 2 times): 'not a statement'" in third


def _scope_line(prompt: str) -> list[str]:
    line = next(ln for ln in prompt.splitlines() if ln.startswith("Concept names in scope: "))
    return line.removeprefix("Concept names in scope: ").rstrip(".").split(", ")


def test_52_names_sorted_in_every_attempt(tmp_path):
    names = {"A", "B", "C", "D", "E", "F", "G", "H"}
    oracle = _oracle(tmp_path, ["not a statement", "A SubClassOf B", "True"])
    oracle._sig = set(names)
    assert oracle.EQ(set()).counterexample == _GCI
    assert _scope_line(oracle._pipe.prompts[0]) == _scope_line(oracle._pipe.prompts[1]) == sorted(names)


def _gci(text: str) -> GCI:
    return parse_manchester_gci(text)


def test_53_eq_mask_phase(tmp_path):
    oracle = _oracle(tmp_path, [
        "A SubClassOf B", "True",                                # EQ 1
        "A SubClassOf C", "C SubClassOf D", "True",              # EQ 2: A masked
        "D SubClassOf B", "True",                                # EQ 3: A, C masked
        "B SubClassOf D", "True",                                # EQ 4: phase over
    ])
    oracle._sig = {"A", "B", "C", "D"}
    oracle._eq = EQSettings(mask=2, memory=True)
    H: set[GCI] = set()

    assert oracle.EQ(H).counterexample == _gci("A SubClassOf B")
    assert _scope_line(oracle._pipe.prompts[0]) == ["A", "B", "C", "D"]
    H.add(_gci("A SubClassOf B"))
    oracle._rejected = ("A SubClassOf D",)

    start = len(oracle._pipe.prompts)
    assert oracle.EQ(H).counterexample == _gci("C SubClassOf D")
    eq2 = oracle._pipe.prompts[start:]
    assert len(eq2) == 3   # two attempts, the check
    for prompt in eq2[:2]:
        assert _scope_line(prompt) == ["B", "C", "D"]
        assert "A SubClassOf B" not in prompt                   # H shown empty
        assert "A SubClassOf D" not in prompt                   # rejection naming A left out
    assert "A is not a concept name in scope" in eq2[1]
    H.add(_gci("C SubClassOf D"))

    start = len(oracle._pipe.prompts)
    assert oracle.EQ(H).counterexample == _gci("D SubClassOf B")
    assert _scope_line(oracle._pipe.prompts[start]) == ["B", "D"]
    H.add(_gci("D SubClassOf B"))
    assert oracle._mask_accepted == 2

    start = len(oracle._pipe.prompts)
    assert oracle.EQ(H).counterexample == _gci("B SubClassOf D")
    last = oracle._pipe.prompts[start]
    assert _scope_line(last) == ["A", "B", "C", "D"]
    assert "A SubClassOf B" in last and "C SubClassOf D" in last
    assert "A SubClassOf D" in last                             # the rejection is back
    assert "masked phase of 2" in EQSettings(mask=2).describe()
    assert "masked" not in EQSettings().describe()


def test_54_thinking_off_reaches_template_and_cache_key(tmp_path):
    # Thinking on (the default) passes nothing to the chat template; off passes
    # enable_thinking=False.  The same MQ asked with thinking off is not served from
    # the answer cached with thinking on.
    oracle = _oracle(tmp_path, ["True", "False"])
    assert oracle.MQ(_GCI) is True
    assert "tokenizer_encode_kwargs" not in oracle._pipe.kwargs[0]

    oracle._engine.template_kwargs = {"enable_thinking": False}
    assert oracle.MQ(_GCI) is False                      # generated again, not the cached "True"
    assert oracle._pipe.calls == 2
    assert oracle._pipe.kwargs[1]["tokenizer_encode_kwargs"] == {"enable_thinking": False}
    assert oracle.MQ(_GCI) is False                      # now cached under its own key
    assert oracle._pipe.calls == 2


def test_55_check_domain_names(tmp_path):
    oracle = _oracle(
        tmp_path,
        ["A SubClassOf B", "True", "True"],
        roles={"r"},
        settings=QuerySettings(mq=MQSettings(check_domain="names"), max_new_tokens=16),
    )
    oracle._sig = {"A", "B", "owl:Thing"}
    assert oracle.EQ(set()).counterexample == _GCI
    base = MQ_SYSTEM_PROMPT
    note = ("The statements use these category names: A, B; and these relations: r. They all "
            "come from one domain. Read each name in the sense it has in that domain, together "
            "with the other names, and answer from your own knowledge of that domain.")
    assert oracle._pipe.systems[1] == f"{base}\n\n{note}"
    # The learner's MQs get the domain note too.
    assert oracle.MQ(GCI(ELConcept({"B"}), ELConcept({"A"}))) is True
    assert oracle._pipe.systems[2] == f"{base}\n\n{note}"
    assert prompts.mq_system_prompt("off", {"A"}, set()) == MQ_SYSTEM_PROMPT
    assert "(none)" in prompts.domain_note({"A"}, set())
    assert MQSettings(check_domain="names").describe() == "natural language, names domain"
    with pytest.raises(ValueError, match="check_domain must be one of"):
        MQSettings(check_domain="university")


def test_56_sampled_mq_replayed_from_cache(tmp_path):
    # Sampled: the second ask is replayed from the cache, so the answers behave like one
    # ontology within a run (oracle.resample, which sampled each repeat afresh, was
    # removed on 2026-11-26).
    (tmp_path / "sampled").mkdir()
    oracle = _oracle(tmp_path / "sampled", ["True", "False"])
    oracle._sampling = sampling_params(0.6, 0)
    assert oracle.MQ(_GCI) is True
    assert oracle.MQ(_GCI) is True
    assert oracle._pipe.calls == 1


def test_57_mq_without_h_skips_the_h_layer(tmp_path):
    oracle = _oracle(tmp_path, ["no", "yes"], h_reasoner=lambda gci: True)
    assert oracle.MQ(_GCI) is True                    # answered from H: the model is not asked
    assert oracle._pipe.calls == 0
    assert oracle.MQ_without_H(_GCI) is False         # asked as it is: the model says no
    assert oracle._pipe.calls == 1
    oracle.refuted = [_GCI]
    assert oracle.MQ_without_H(_GCI) is False and oracle.MQ(_GCI) is False
    assert oracle._pipe.calls == 1                    # a refuted GCI is never asked


def test_58_repair_temperature_samples_repair_questions_afresh(tmp_path):
    import torch
    # Default (0): the repair question saturation already asked is replayed from the cache.
    (tmp_path / "off").mkdir()
    oracle = _oracle(tmp_path / "off", ["True", "False"])
    assert oracle.MQ(_GCI) is True
    assert oracle.MQ_without_H(_GCI) is True
    assert oracle._pipe.calls == 1

    # Above 0: generated afresh, sampled, and the global random stream is left as it was.
    (tmp_path / "on").mkdir()
    oracle = _oracle(
        tmp_path / "on",
        ["True", "False", "False"],
        settings=QuerySettings(mq=MQSettings(repair_temperature=0.6), max_new_tokens=16),
    )
    assert oracle.MQ(_GCI) is True
    torch.manual_seed(123)
    before = torch.get_rng_state()
    assert oracle.MQ_without_H(_GCI) is False
    assert oracle._pipe.calls == 2
    assert torch.equal(torch.get_rng_state(), before)
    assert oracle._engine._repair_rng is not None
    assert oracle.MQ(_GCI) is True                    # the other MQs still use the cache
    assert oracle._pipe.calls == 2
    assert oracle.MQ_without_H(_GCI) is False         # asked again: a fresh sample again
    assert oracle._pipe.calls == 3


def test_59_eq_none_answer(tmp_path):
    from learner.prompts.llm_prompts import NONE_LINE
    # Off: no "none" line, and "none" is an unusable answer.
    (tmp_path / "off").mkdir()
    oracle = _oracle(tmp_path / "off", ["none", "A SubClassOf B", "True"])
    oracle._eq = EQSettings(none=False)
    assert oracle.EQ(set()).counterexample == _GCI
    assert NONE_LINE not in oracle._pipe.prompts[0]
    assert oracle.eq_outcomes["unusable"] == 1

    # Default (on): the prompt offers it, and a bare "none" (after reasoning, any case) ends learning.
    (tmp_path / "on").mkdir()
    oracle = _oracle(tmp_path / "on", ["<think>nothing left</think>\n**None.**"])
    assert oracle.EQ(set()).kind == EQAnswerKind.COMPLETE
    assert NONE_LINE in oracle._pipe.prompts[0]
    assert oracle.eq_outcomes["none"] == 1 and oracle._failed_eqs == 0

    # With a label or Markdown, as a counterexample line may have, it is still "none".
    for reply in ("Answer: none", "**Answer:** None.", "Final answer: `none`", "Counterexample: none"):
        assert oracle._parse_counterexample(reply, allow_none=True) is None, reply

    # A statement that merely mentions "none" is still parsed as a statement.
    (tmp_path / "stmt").mkdir()
    oracle = _oracle(tmp_path / "stmt", ["none\nA SubClassOf B", "True"])
    assert oracle.EQ(set()).counterexample == _GCI

    # Masked phase: not offered (the prompt shows only part of H), so "none" is unusable.
    (tmp_path / "mask").mkdir()
    oracle = _oracle(tmp_path / "mask", ["A SubClassOf B", "True",
                                          "none", "B SubClassOf C", "True"])
    oracle._sig = {"A", "B", "C"}
    oracle._eq = EQSettings(none=True, mask=1)
    H = {oracle.EQ(set()).counterexample}
    assert oracle.EQ(H).counterexample == _gci("B SubClassOf C")       # A is masked
    assert NONE_LINE not in oracle._pipe.prompts[2]
    assert oracle.eq_outcomes["unusable"] == 1

    assert "'none' disabled" in EQSettings(none=False).describe()


def test_60_attempts_after_a_rejection_keep_their_label(tmp_path):
    oracle = _oracle(tmp_path, ["B SubClassOf A", "no", "A SubClassOf B", "True"])
    with step(Step.EQ):
        assert oracle.EQ(set()).counterexample == _GCI
    kinds = {kind for _, kind in oracle.query_stats}
    assert kinds == {"EQ (counterexample)", "MQ (check)"}
    assert oracle.query_stats[("EQ", "EQ (counterexample)")]["asked"] == 2


def test_61_eq_start_timestamp(tmp_path, capsys):
    oracle = _oracle(tmp_path, ["A SubClassOf B", "True"])
    oracle._verbose = True
    oracle.eq_count = 1
    assert oracle._EQ(set()) == _GCI
    line = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[EQ 1] started"))
    assert re.fullmatch(r"\[EQ 1\] started \d{4}-\d\d-\d\d \d\d:\d\d:\d\d, \d+ s after the model "
                        r"was loaded, \|H\| = 0", line)


def test_62_check_rejects_a_refuted_proposal(tmp_path):
    oracle = _oracle(tmp_path, ["A SubClassOf B", "B SubClassOf A", "True"])
    oracle.refuted = [_GCI]
    assert oracle.EQ(set()).counterexample == _gci("B SubClassOf A")
    assert oracle._pipe.calls == 3                    # two proposals, one check
    assert oracle.eq_outcomes["rejected"] == 1


@pytest.mark.parametrize("error, expected", [
    (_not_gci("A SubClassOf ¬(r_s some B)"), "no '¬'"),
    (_not_gci("B SubClassOf inverse(r_s) some A"), "no inverse roles"),
    (_not_gci("B SubClassOf (r_s^ some A)"), "no inverse roles"),
    (_not_gci("B SubClassOf r_s inv some A"), "no inverse roles"),
    (_not_gci("A DisjointWith B"), "share no members"),
    (_out_of_scope("A and B SubClassOf Nothing", names=["Nothing"]), "share no members"),
    (_out_of_scope("A SubClassOf Z", names=["Z"]), "concept names listed"),
    (_not_gci("BottomFeeder SubClassOf r_s some A"), "has the form"),
    (_out_of_scope("NothingBurger SubClassOf A", names=["NothingBurger"]), "concept names listed"),
    (_not_gci("A SubClassOf Disjointed"), "has the form"),
    (_not_gci("A SubClassOf ⊥"), "share no members"),
])
def test_63_explain_form(error, expected):
    assert expected in prompts.explain_unusable(error)
    assert "r_s" not in prompts.explain_unusable(error)     # no names of the signature


@pytest.mark.parametrize("returns", ["ids", "mapping", "batch"])
def test_64_prompt_tokens_counted_on_any_transformers(tmp_path, returns):
    ids = list(range(36))

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return {"ids": ids,
                    "mapping": {"input_ids": ids, "attention_mask": [1] * 36},   # transformers 5
                    "batch": {"input_ids": [ids], "attention_mask": [[1] * 36]}}[returns]

        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": text.split()}

    oracle = _oracle(tmp_path, [])
    oracle._pipe.tokenizer = Tokenizer()
    oracle._engine.template_kwargs = {}
    assert oracle._engine.count_tokens([], "two words") == {"prompt_tokens": 36, "new_tokens": 2}


def test_66_repaired_eq_starts_the_next_eq_clean(tmp_path):
    other = GCI(ELConcept({"B"}), ELConcept({"A"}))
    for repaired in (False, True):
        (tmp_path / str(repaired)).mkdir()
        oracle = _oracle(tmp_path / str(repaired), ["B SubClassOf A", "A SubClassOf B", "True"])
        oracle._eq = EQSettings(attempts=1)
        oracle._h_reasoner = lambda gci: gci == other
        if repaired:
            assert oracle.EQ({other}, repair=lambda g: RepairResult(True, "repaired")).kind == EQAnswerKind.REPAIRED
        else:
            with pytest.raises(OracleError):
                oracle.EQ({other})                   # its one proposal follows from H
        oracle._h_reasoner = lambda gci: False       # the repair weakened H
        assert oracle.EQ(set()).counterexample == _GCI
        counterexample = oracle._pipe.prompts[1]
        assert ("in a row gave no usable answer" in counterexample) is not repaired
        assert ("'B SubClassOf A' already follows from H" in counterexample) is not repaired


def test_68_repair_proposal_ends_the_eq_when_h_changed(tmp_path, capsys):
    other = GCI(ELConcept({"B"}), ELConcept({"A"}))
    # The repair changed H: the EQ ends cleanly (answers REPAIRED), as a success for the next EQ.
    (tmp_path / "changed").mkdir()
    oracle = _oracle(tmp_path / "changed", ["B SubClassOf A"])
    oracle._h_reasoner = lambda gci: gci == other
    oracle._verbose = True
    seen = []
    assert oracle.EQ(
        {other},
        repair=lambda g: seen.append(g) or RepairResult(True, "π confirmed: …"),
    ).kind == EQAnswerKind.REPAIRED
    assert seen == [other]
    assert "repair exit: π confirmed: …; this EQ ends" in capsys.readouterr().out
    assert oracle._pipe.calls == 1 and oracle.eq_outcomes["repaired H"] == 1
    assert oracle._failed == () and oracle._failed_eqs == 0
    # The repair changed nothing: the attempts go on, as without the option.
    (tmp_path / "same").mkdir()
    oracle = _oracle(tmp_path / "same", ["B SubClassOf A", "A SubClassOf B", "True"])
    oracle._h_reasoner = lambda gci: gci == other
    asked = []
    oracle._verbose = True
    assert oracle.EQ(
        {other},
        repair=lambda g: asked.append(g) or RepairResult(False, "H unchanged"),
    ).counterexample == _GCI
    assert "repair exit: H unchanged; the attempts go on" in capsys.readouterr().out
    assert asked == [other] and oracle.eq_outcomes["repaired H"] == 0


def test_69_vllm_backend_and_cache_isolation(tmp_path, monkeypatch):
    import sys
    import types

    calls = []

    class _FakeTok:
        pad_token_id = 0
        eos_token_id = 1

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
            text = "|".join(f"{m['role']}:{m['content']}" for m in messages)
            return [1, 2, 3] if tokenize else text

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1, 2]}

    class _FakeSamplingParams:
        def __init__(self, **kw):
            self.kw = kw

    class _FakeLLM:
        def __init__(self, model, enable_prefix_caching=False, gpu_memory_utilization=0.85,
                     max_model_len=None):
            self.model = model
            self.max_model_len = max_model_len
            self.enable_prefix_caching = enable_prefix_caching
            self.gpu_memory_utilization = gpu_memory_utilization
            self._replies = ["True", "False", "True"]

        def get_tokenizer(self):
            return _FakeTok()

        def generate(self, prompts, sp, use_tqdm=False):
            calls.append((prompts[0], sp.kw))
            reply = self._replies.pop(0)
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text=reply)])]

    fake_vllm = types.SimpleNamespace(LLM=_FakeLLM, SamplingParams=_FakeSamplingParams)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setenv("LLM_CACHE_DB", str(tmp_path / "vllm_cache.db"))
    monkeypatch.delenv("VLLM_MAX_MODEL_LEN", raising=False)
    # No config for "stub-model" (and no hub lookup in a test): the default cap applies.
    import utils.llm.llm_backend as llm_backend_mod
    monkeypatch.setattr(llm_backend_mod, "_model_native_max_len", lambda name: None)

    with LLMOracle(
        model_name_or_path="stub-model",
        signature={"A", "B"},
        h_reasoner=lambda gci: False,
        settings=QuerySettings(
            mq=MQSettings(repair_temperature=0.6),
            max_new_tokens=32,
            seed=7,
        ),
    ) as oracle:
        assert oracle._engine.name == "vllm"
        assert oracle._engine.llm.enable_prefix_caching is True
        assert oracle._engine.llm.max_model_len == 16384
        # Greedy MQ: temperature 0.0, cached on second call
        assert oracle.MQ(_GCI) is True
        assert oracle.MQ(_GCI) is True
        assert len(calls) == 1
        assert calls[0][1]["temperature"] == 0.0 and calls[0][1]["max_tokens"] == 32
        # Fresh repair sample: temperature 0.6, deterministic seed, never overwrites ordinary cache
        assert oracle.MQ_without_H(_GCI) is False
        assert len(calls) == 2
        assert calls[1][1]["temperature"] == 0.6 and "seed" in calls[1][1]
        # Ordinary MQ still hits the original cached True
        assert oracle.MQ(_GCI) is True
        assert len(calls) == 2

    # Cache isolation: same DB under hf backend must not replay the vllm entry
    oracle_hf = _oracle(tmp_path, ["False"])
    oracle_hf._model_name = "stub-model"
    oracle_hf._max_new_tokens = 32
    oracle_hf._cache = LLMCache(enabled=True, db_path=str(tmp_path / "vllm_cache.db"))
    assert oracle_hf.MQ(_GCI) is False
    assert oracle_hf._pipe.calls == 1

    # Invalid backend raises ValueError
    with pytest.raises(ValueError, match="backend must be one of"):
        LLMOracle("stub", {"A"}, lambda g: False, backend="invalid")


def test_70_refuted_checked_after_desaturation(tmp_path):
    # Code review #3: H = {A ⊑ B}, refuted = [A ⊑ ∃r.C]. MQ(A ⊓ B ⊑ ∃r.C) passes
    # Oracle.MQ's structural check, then _paper_MQ desaturates A ⊓ B to A and must
    # still block the refuted statement without hitting the cached "True".
    from learner.el_types import subsumed_without_axioms

    def hnorm(c):
        atoms = set(c.atoms) | ({"B"} if "A" in c.atoms else set())
        return ELConcept(frozenset(atoms), frozenset((r, hnorm(f)) for r, f in c.existentials))

    o = _oracle(tmp_path, ["True", "True"], roles={"r"},
                h_reasoner=lambda g: subsumed_without_axioms(hnorm(g.lhs), g.rhs))
    o._sig = {"A", "B", "C"}
    refuted_gci = GCI(ELConcept({"A"}), ELConcept(existentials={("r", ELConcept({"C"}))}))
    assert o.MQ(refuted_gci) is True
    calls = o._pipe.calls
    o.refuted = [refuted_gci]
    q = GCI(ELConcept({"A", "B"}), ELConcept(existentials={("r", ELConcept({"C"}))}))
    assert o.MQ(q) is False
    assert o._check_counterexample(q) is False
    assert o._pipe.calls == calls


def test_71_vllm_max_model_len_safeguard(tmp_path, monkeypatch):
    import json
    from utils.llm.llm_backend import _vllm_max_model_len

    monkeypatch.delenv("VLLM_MAX_MODEL_LEN", raising=False)

    # 128k model -> capped to default 16384 (enough for prompt + 8192 output)
    d128 = tmp_path / "m128k"
    d128.mkdir()
    (d128 / "config.json").write_text(json.dumps({"max_position_embeddings": 131072}))
    assert _vllm_max_model_len(str(d128), 4096, 8192) == 16384

    # Multimodal model with nested text_config (e.g., Gemma 3 / Mistral Small 3.2)
    dmm = tmp_path / "mm128k"
    dmm.mkdir()
    (dmm / "config.json").write_text(json.dumps({"text_config": {"max_position_embeddings": 131072}}))
    assert _vllm_max_model_len(str(dmm), 4096, 8192) == 16384

    # Small 4k/8k model -> None (never ask vLLM for more than native max)
    d8 = tmp_path / "m8k"
    d8.mkdir()
    (d8 / "config.json").write_text(json.dumps({"max_position_embeddings": 8192}))
    assert _vllm_max_model_len(str(d8), 4096, 8192) is None

    # Huge output budget scales ceiling up, still capped by native max
    assert _vllm_max_model_len(str(d128), 4096, 16384) == 20480

    # Explicit VLLM_MAX_MODEL_LEN env override, still clamped to native max
    monkeypatch.setenv("VLLM_MAX_MODEL_LEN", "12288")
    assert _vllm_max_model_len(str(d128), 4096, 8192) == 12288
    assert _vllm_max_model_len(str(d8), 4096, 8192) == 8192
    assert _vllm_max_model_len(str(tmp_path / "nonexistent"), 4096, 8192) == 12288


def test_73_vllm_max_model_len_for_a_hub_id(monkeypatch):
    # A hub id has no local config.json: the length is read through AutoConfig, and when
    # even that fails the default cap applies, not vLLM's full native context (review 29).
    import transformers
    from utils.llm import llm_backend

    monkeypatch.delenv("VLLM_MAX_MODEL_LEN", raising=False)

    class _Cfg:
        def __init__(self, d):
            self.d = d

        def to_dict(self):
            return self.d

    configs = {"org/long": {"max_position_embeddings": 131072},
               "org/short": {"text_config": {"max_position_embeddings": 8192}}}

    def from_pretrained(name, *a, **kw):
        if name not in configs:
            raise OSError(f"{name} not found")
        return _Cfg(configs[name])

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", from_pretrained)
    assert llm_backend._model_native_max_len("org/long") == 131072
    assert llm_backend._vllm_max_model_len("org/long", 4096, 8192) == 16384
    assert llm_backend._vllm_max_model_len("org/short", 4096, 8192) is None
    assert llm_backend._vllm_max_model_len("org/unknown", 4096, 8192) == 16384


def test_72_start_run_forgets_the_previous_run(tmp_path):
    from collections import Counter

    class _Reasoner:
        def __init__(self):
            self.axioms = {_gci("A SubClassOf B")}

        def __call__(self, gci):
            return False

        def reset(self, axioms):
            self.axioms = set(axioms)

    oracle = _oracle(tmp_path, ["True"])
    oracle._h_reasoner = _Reasoner()
    oracle._eq = EQSettings(mask=2)
    # What run 1 left behind: a used-up masked phase, feedback, records, repair state.
    oracle.mq_count, oracle.eq_count = 5, 3
    oracle._rejected, oracle._failed, oracle._failed_eqs = ("A SubClassOf B",), ("unusable",), 2
    oracle._accepted, oracle._mask_accepted = 3, 2
    oracle.eq_outcomes, oracle.eq_proposals = Counter(accepted=3), [{"eq": 1}]
    oracle.query_stats, oracle.truncated = {("MQ", "paper"): {}}, 1
    oracle.refuted = [_gci("A SubClassOf B")]
    H = {_gci("A SubClassOf B")}
    assert oracle._masked(H) is None                 # run 1 used the masked phase up

    oracle.start_run()
    # H's reasoner is the learner's to reset: a new run's Hypothesis starts it on the new H.
    assert oracle._h_reasoner.axioms == {_gci("A SubClassOf B")}
    from learner.hypothesis import Hypothesis
    Hypothesis(set(), oracle.h_reasoner)
    assert oracle._h_reasoner.axioms == set()
    assert (oracle.mq_count, oracle.eq_count) == (0, 0)
    assert (oracle._rejected, oracle._failed, oracle._failed_eqs) == ((), (), 0)
    assert (oracle._accepted, oracle._mask_accepted) == (0, 0)
    assert oracle.eq_outcomes == Counter() and oracle.eq_proposals == []
    assert oracle.query_stats == {} and oracle.truncated == 0
    assert oracle.refuted == []
    assert oracle.MQ(_gci("A SubClassOf B")) is True  # no longer refuted: the model is asked
    oracle._accepted = 1                              # the new run's first counterexample
    assert oracle._masked(H) == {"A"}                 # the masked phase comes again


def test_74_repair_proposal_invoked_only_with_repair(tmp_path):
    other = GCI(ELConcept({"B"}), ELConcept({"A"}))
    for repairing in (False, True):
        (tmp_path / str(repairing)).mkdir()
        oracle = _oracle(tmp_path / str(repairing), ["B SubClassOf A", "A SubClassOf B", "True"])
        oracle._h_reasoner = lambda gci: gci == other
        seen = []
        handler = (lambda g: seen.append(g) or RepairResult(False, "H unchanged")) if repairing else None
        assert oracle.EQ({other}, repair=handler).counterexample == _GCI
        assert seen == ([other] if repairing else [])


class _Template:
    """A tokenizer whose chat template renders system messages, drops them
    (Phi-4-reasoning), or raises on them (Gemma 2)."""

    def __init__(self, system: str):
        self.system = system

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        if self.system == "raise" and any(m["role"] == "system" for m in messages):
            raise ValueError("System role not supported")
        keep = ("system", "user") if self.system == "keep" else ("user",)
        return "".join(f"<{m['role']}>{m['content']}" for m in messages if m["role"] in keep)


@pytest.mark.parametrize("system, kept", [("keep", True), ("drop", False), ("raise", False)])
def test_75_template_keeps_system(system, kept):
    assert template_keeps_system(_Template(system)) is kept


def test_76_system_prompt_folded_into_user_when_template_drops_it(tmp_path):
    # Phi-4-reasoning's template dropped "Answer with only True or False",
    # every check MQ came back as prose and read as False.
    oracle = _oracle(tmp_path, ["True", "True"])
    assert oracle.MQ(_GCI) is True
    assert oracle._pipe.systems[0] == MQ_SYSTEM_PROMPT
    oracle._engine.system_dropped = True
    assert oracle.MQ(GCI(ELConcept({"B"}), ELConcept({"A"}))) is True
    # One user message, the system prompt on top.
    assert oracle._pipe.prompts[1] == oracle._pipe.systems[1]
    assert oracle._pipe.prompts[1].startswith(MQ_SYSTEM_PROMPT + "\n\n")


def test_77_backend_message_and_answer_helpers():
    plain = HFBackend.from_pipeline(None, template_kwargs={"enable_thinking": False})
    assert plain.build_messages("SYS", "USR") == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USR"},
    ]
    params = plain.cache_params(64, sampling_params(0.7, seed=5))
    assert params["seed"] == 5 and params["enable_thinking"] is False
    cfg = plain.generation_config(params)
    assert "seed" not in cfg and "enable_thinking" not in cfg and cfg["max_new_tokens"] == 64
    assert plain.extract_answer("True") == ("True", False)
    assert plain.extract_answer("<think>hmm</think> False") == ("False", False)
    assert plain.extract_answer("<think>cut off") == ("", True)

    thinker = HFBackend.from_pipeline(None, thinks=True, system_dropped=True)
    assert thinker.build_messages("SYS", "USR") == [{"role": "user", "content": "SYS\n\nUSR"}]
    assert thinker.extract_answer("still thinking") == ("", True)
    assert thinker.extract_answer("done</think>\nTrue") == ("True", False)


@pytest.mark.parametrize("response, expected", [
    ("True", True), ("true.", True), (" TRUE \\n", True),
    ("False", False), ("Yes", False), ("True, because", False), ("", False),
])
def test_78_is_true_parser(response, expected):
    assert prompts.is_true(response) is expected


def test_79_mq_h_shortcut_and_conjunction_splitting(tmp_path):
    # H entails A ⊑ B: answered without calling the model.
    oracle = _oracle(tmp_path, [], h_reasoner=lambda g: g == _GCI)
    assert oracle.MQ(_GCI) is True
    assert oracle._pipe.prompts == []

    # RHS conjunction: conjuncts entailed by H are skipped; remaining conjuncts are asked separately.
    (tmp_path / "split").mkdir()
    lhs = ELConcept({"A"})
    rhs = ELConcept({"B", "C"}, {("r", ELConcept({"D"}))})
    known = GCI(lhs, ELConcept({"B"}))
    oracle2 = _oracle(tmp_path / "split", ["True", "False"], roles={"r"}, h_reasoner=lambda g: g == known)
    oracle2._sig = {"A", "B", "C", "D"}
    assert oracle2.MQ(GCI(lhs, rhs)) is False
    assert oracle2._pipe.prompts == [
        prompts.mq_prompt(GCI(lhs, ELConcept({"C"}))),
        prompts.mq_prompt(GCI(lhs, ELConcept(existentials={("r", ELConcept({"D"}))}))),
    ]


def test_80_mq_natural_language_and_desaturate(tmp_path):
    E = lambda *atoms, **ex: ELConcept(set(atoms), {(r, f) for r, f in ex.items()})
    assert prompts.mq_prompt(GCI(E("Cat"), E("Animal"))) == "Can Cat be considered a subcategory of 'Animal'?"
    assert prompts.mq_prompt(GCI(E("A", r=E("B")), E("C"))) == (
        "Can A that is also something that (r some B) be considered a subcategory of 'C'?"
    )
    assert prompts.mq_prompt(GCI(E("A"), E(r=E("B", "C")))) == (
        "Can A be considered a subcategory of 'something that r some (B that is also C)'?"
    )

    # Desaturate drops redundant atoms implied by H before asking.
    def told(inclusions: set[tuple[str, str]]):
        def up(a):
            seen, todo = {a}, [a]
            while todo:
                x = todo.pop()
                for s, b in inclusions:
                    if s == x and b not in seen:
                        seen.add(b)
                        todo.append(b)
            return seen

        def sub(c: ELConcept, d: ELConcept) -> bool:
            implied = set().union(*(up(a) for a in c.atoms)) if c.atoms else set()
            return (d.atoms <= implied and
                    all(any(r == s and sub(e, f) for s, e in c.existentials) for r, f in d.existentials))
        return lambda g: sub(g.lhs, g.rhs)

    h = told({("Dog", "Mammal"), ("Mammal", "Animal")})
    concept = E("Animal", "Dog", "Mammal", r=E("Mammal", "Dog"))
    simplified = desaturate(concept, lambda c: h(GCI(c, concept)))
    assert simplified == E("Dog", r=E("Dog"))
    assert h(GCI(simplified, concept)) and h(GCI(concept, simplified))

    oracle = _oracle(tmp_path, ["True"], h_reasoner=h)
    oracle._sig = {"Dog", "Mammal", "Cat"}
    assert oracle.MQ(GCI(E("Dog", "Mammal"), E("Cat"))) is True
    assert oracle._pipe.prompts == ["Can Dog be considered a subcategory of 'Cat'?"]


def test_83_close_does_not_close_borrowed_h_reasoner(tmp_path):
    class BorrowedReasoner:
        def __init__(self):
            self.closed = False

        def __call__(self, gci):
            return False

        def close(self):
            self.closed = True

    borrowed = BorrowedReasoner()
    oracle = _oracle(tmp_path, ["True"], h_reasoner=borrowed)
    oracle.close()
    assert not borrowed.closed


def test_84_cache_store_prompts_writes_json(tmp_path):
    import json
    import sqlite3
    from utils.llm.llm_cache import LLMCache

    db_path = str(tmp_path / "prompts.db")
    cache = LLMCache(enabled=True, db_path=db_path, store_prompts=True)
    messages = [{"role": "system", "content": "Answer"}, {"role": "user", "content": "Bird ⊑ Animal"}]
    try:
        cache.set("stub", messages, "True")
    finally:
        cache.close()

    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT prompt FROM prompts").fetchone()
    assert row is not None
    assert json.loads(row[0]) == messages


@pytest.mark.parametrize("raw, expected", [
    # analysis, then final (the end token may or may not be in the decoded text)
    ("<|channel|>analysis<|message|>Cats are mammals.<|end|><|start|>assistant<|channel|>final<|message|>True<|return|>",
     "<think>\nCats are mammals.\n</think>\n\nTrue"),
    ("<|channel|>analysis<|message|>Hm.<|end|><|start|>assistant<|channel|>final<|message|>False",
     "<think>\nHm.\n</think>\n\nFalse"),
    # cut off while reasoning, or inside the final channel's header: <think> stays open
    ("<|channel|>analysis<|message|>Let me think", "<think>\nLet me think"),
    ("<|channel|>analysis<|message|>Done.<|end|><|start|>assistant<|channel|>fin", "<think>\nDone."),
    # final only, a constrained final, commentary counted as reasoning, spaces around markers
    ("<|channel|>final<|message|>True<|return|>", "<think>\n\n</think>\n\nTrue"),
    ("<|channel|>final <|constrain|>text<|message|>True", "<think>\n\n</think>\n\nTrue"),
    ("<|channel|>commentary<|message|>a<|end|><|start|>assistant<|channel|>analysis<|message|>b<|end|>"
     "<|start|>assistant<|channel|>final<|message|>A SubClassOf B",
     "<think>\na\n\nb\n</think>\n\nA SubClassOf B"),
    ("<|channel|> analysis <|message|> x <|end|><|start|> assistant <|channel|> final <|message|> True",
     "<think>\nx\n</think>\n\nTrue"),
    # no channels: unchanged
    ("True", "True"),
])
def test_85_harmony_to_think(raw, expected):
    from utils.llm.llm_backend import harmony_to_think
    out = harmony_to_think(raw)
    assert out == expected
    engine = HFBackend.from_pipeline(None)
    answer, cut_off = engine.extract_answer(out)
    assert cut_off == (out.startswith("<think>") and "</think>" not in out)
    if "</think>" in out:
        assert answer == expected.rsplit("\n\n", 1)[-1]


def test_86_harmony_decoding_and_reasoning_effort(monkeypatch):
    import sys
    import types
    import utils.llm.llm_backend as llm_backend_mod
    from utils.llm.llm_backend import create_backend, uses_harmony

    harmony_reply = ("<|channel|>analysis<|message|>Yes.<|end|><|start|>assistant"
                     "<|channel|>final<|message|>True<|return|>")
    sampled = []

    class _Tok:
        def __init__(self, vocab):
            self.vocab = vocab

        def get_vocab(self):
            return self.vocab

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
            return "|".join(m["content"] for m in messages) + f"|{sorted(kw.items())}"

    class _LLM:
        vocab = {}

        def __init__(self, model, **kw):
            pass

        def get_tokenizer(self):
            return _Tok(_LLM.vocab)

        def generate(self, prompts, sp, use_tqdm=False):
            sampled.append((prompts[0], sp.kw))
            text = harmony_reply if _LLM.vocab else "True"
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text=text)])]

    class _SP:
        def __init__(self, **kw):
            self.kw = kw

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=_LLM, SamplingParams=_SP))
    monkeypatch.setattr(llm_backend_mod, "_model_native_max_len", lambda name: None)
    assert not uses_harmony(object()) and uses_harmony(_Tok({"<|channel|>": 200005}))

    # Not a harmony model: the decoding settings and the reply are untouched.
    plain = create_backend("vllm", "stub", max_new_tokens=32)
    assert not plain.harmony and plain.template_kwargs == {}
    assert plain.generate([{"role": "user", "content": "q"}], {"max_new_tokens": 32}) == "True"
    assert "skip_special_tokens" not in sampled[-1][1]

    # A harmony model, at reasoning effort high: the effort is a template (and cache-key)
    # argument, the special tokens are kept, and the reply comes back in the <think> shape.
    _LLM.vocab = {"<|channel|>": 200005}
    oss = create_backend("vllm", "stub", max_new_tokens=32, reasoning_effort="high")
    assert oss.harmony and oss.template_kwargs == {"reasoning_effort": "high"}
    params = oss.cache_params(32, None)
    assert params["reasoning_effort"] == "high" and "reasoning_effort" not in oss.generation_config(params)
    reply = oss.generate([{"role": "user", "content": "q"}], {"max_new_tokens": 32})
    assert reply == "<think>\nYes.\n</think>\n\nTrue"
    assert oss.extract_answer(reply) == ("True", False)
    assert "('reasoning_effort', 'high')" in sampled[-1][0]
    assert sampled[-1][1]["skip_special_tokens"] is False
    oss.generate([{"role": "user", "content": "q"}], {"max_new_tokens": 32, "do_sample": True,
                                                      "temperature": 0.8})
    assert sampled[-1][1]["skip_special_tokens"] is False and sampled[-1][1]["temperature"] == 0.8

    # HF: the pipeline is asked to keep the special tokens too.
    class _Pipe:
        tokenizer = None

        def __init__(self):
            self.kwargs = None

        def __call__(self, messages, **kwargs):
            self.kwargs = kwargs
            return [{"generated_text": [*messages, {"role": "assistant", "content": harmony_reply}]}]

    pipe = _Pipe()
    hf = HFBackend.from_pipeline(pipe, harmony=True)
    assert hf.generate([{"role": "user", "content": "q"}], {"max_new_tokens": 8}) == reply
    assert pipe.kwargs["skip_special_tokens"] is False
    hf_plain = HFBackend.from_pipeline(pipe)
    hf_plain.generate([{"role": "user", "content": "q"}], {"max_new_tokens": 8})
    assert "skip_special_tokens" not in pipe.kwargs


def test_87_eq_check_override_refuted_releases_on_confirm(tmp_path):
    # Default (override_refuted=False): a refuted statement is rejected without asking.
    ab = GCI(ELConcept({"A"}), ELConcept({"B"}))
    ba = GCI(ELConcept({"B"}), ELConcept({"A"}))
    for sub in ("default", "yes", "no"):
        (tmp_path / sub).mkdir()
    oracle_default = _oracle(tmp_path / "default", ["A SubClassOf B", "none"],
                             settings=QuerySettings(max_new_tokens=16, eq=EQSettings(attempts=2)))
    oracle_default.refute(ab)
    assert oracle_default.EQ(set()).kind is EQAnswerKind.COMPLETE
    assert oracle_default._pipe.calls == 2            # EQ attempt 1 + EQ attempt 2; check never called LLM
    assert ab in oracle_default.refuted

    # override_refuted=True, model confirms: asks fresh, accepts proposal, releases ab, keeps ba in R.
    oracle_yes = _oracle(
        tmp_path / "yes",
        ["False", "A SubClassOf B", "True"],         # prime cache with False, then EQ proposes ab, check asks fresh -> True
        settings=QuerySettings(max_new_tokens=16, eq=EQSettings(attempts=2, override_refuted=True)),
    )
    assert oracle_yes.MQ(ab) is False                # cached False from earlier greedy MQ
    oracle_yes.refute(ab)
    oracle_yes.refute(ba)
    ans = oracle_yes.EQ(set())
    assert ans.counterexample == ab
    assert oracle_yes._pipe.calls == 3               # fresh check bypassed the cached False
    assert ab not in oracle_yes.refuted              # released by EQ confirmation
    assert ba in oracle_yes.refuted                  # unrelated refutation stays active for saturation MQs
    assert oracle_yes.MQ(ba) is False                # still blocked without asking
    assert oracle_yes._pipe.calls == 3

    # override_refuted=True, model denies: asks LLM, rejects proposal, keeps ab in R.
    oracle_no = _oracle(
        tmp_path / "no",
        ["A SubClassOf B", "False", "none"],
        settings=QuerySettings(max_new_tokens=16, eq=EQSettings(attempts=2, override_refuted=True)),
    )
    oracle_no.refute(ab)
    assert oracle_no.EQ(set()).kind is EQAnswerKind.COMPLETE
    assert oracle_no._pipe.calls == 3                # EQ propose + check MQ (False) + EQ none
    assert ab in oracle_no.refuted


def test_88_eq_check_override_refuted_desaturated_lhs(tmp_path):
    # H entails A ⊑ B and A ⊑ C is refuted; EQ proposes (A ⊓ B) ⊑ C. Desaturation generalizes
    # lhs from A ⊓ B to A, turning the check into A ⊑ C, which must be asked fresh and released from R.
    ab = GCI(ELConcept({"A"}), ELConcept({"B"}))
    ac = GCI(ELConcept({"A"}), ELConcept({"C"}))
    abc = GCI(ELConcept({"A", "B"}), ELConcept({"C"}))

    def h_entails(gci: GCI) -> bool:
        if gci.lhs == gci.rhs or gci.rhs.atoms <= gci.lhs.atoms and not gci.rhs.existentials:
            return True
        # With H = {A ⊑ B}, any lhs containing A entails B (and A ⊓ B).
        return "A" in gci.lhs.atoms and gci.rhs.atoms <= (gci.lhs.atoms | {"B"}) and not gci.rhs.existentials

    pipe = _StubPipe(["A and B SubClassOf C", "True"])
    oracle = LLMOracle(
        "stub",
        {"A", "B", "C"},
        h_entails,
        settings=QuerySettings(max_new_tokens=16, eq=EQSettings(attempts=2, override_refuted=True)),
        engine=HFBackend.from_pipeline(pipe),
        cache=LLMCache(enabled=True, db_path=str(tmp_path / "cache.db")),
    )
    oracle.refute(ac)
    ans = oracle.EQ({ab})
    assert ans.counterexample == abc
    assert pipe.calls == 2
    assert ac not in oracle.refuted


def test_89_follows_from_H_cites_justification_axioms(tmp_path):
    # Single-axiom entailment: cites the direct axiom from H.
    ab = GCI(ELConcept({"A"}), ELConcept({"B"}))
    abc = GCI(ELConcept({"A"}), ELConcept({"B", "C"}))
    bc = GCI(ELConcept({"B"}), ELConcept({"C"}))
    ac = GCI(ELConcept({"A"}), ELConcept({"C"}))

    (tmp_path / "single").mkdir()
    pipe_s = _StubPipe(["A SubClassOf B", "B SubClassOf C", "True"])
    oracle_s = LLMOracle(
        "stub", {"A", "B", "C"},
        lambda gci: gci in (ab, abc),
        settings=QuerySettings(max_new_tokens=16, eq=EQSettings(attempts=3, explain=True)),
        engine=HFBackend.from_pipeline(pipe_s),
        cache=LLMCache(enabled=True, db_path=str(tmp_path / "single" / "cache.db")),
    )
    assert oracle_s.EQ({abc}).counterexample == bc
    assert "directly from 'A SubClassOf B and C'" in pipe_s.prompts[1]

    # Multi-axiom chain entailment (from repair.culprits): cites both axioms combined.
    from learner.repair import RepairExit, RepairResult
    (tmp_path / "chain").mkdir()
    pipe_c = _StubPipe(["A SubClassOf C", "none"])
    oracle_c = LLMOracle(
        "stub", {"A", "B", "C"},
        lambda gci: gci in (ab, bc, ac),
        settings=QuerySettings(max_new_tokens=16, eq=EQSettings(attempts=3, explain=True)),
        engine=HFBackend.from_pipeline(pipe_c),
        cache=LLMCache(enabled=True, db_path=str(tmp_path / "chain" / "cache.db")),
    )
    ans = oracle_c.EQ({ab, bc}, repair=lambda p: RepairResult(False, RepairExit.UNCHANGED, culprits=(ab, bc)))
    assert ans.kind is EQAnswerKind.COMPLETE
    assert "by combining 'A SubClassOf B' + 'B SubClassOf C'" in pipe_c.prompts[1]


def test_90_eq_check_asks_fresh_and_updates_cache(tmp_path):
    # Earlier saturation MQ cached False for A ⊑ B; when the EQ explicitly proposes A ⊑ B,
    # the EQ check asks fresh (bypassing the cached False) and updates the cache to True so
    # subsequent saturation/decomposition MQs agree.
    ab = GCI(ELConcept({"A"}), ELConcept({"B"}))
    oracle = _oracle(tmp_path, ["False", "A SubClassOf B", "True"])
    assert oracle.MQ(ab) is False                    # caches False
    assert oracle._pipe.calls == 1
    ans = oracle.EQ(set())                           # proposes ab, fresh check returns True
    assert ans.counterexample == ab
    assert oracle._pipe.calls == 3
    assert oracle.MQ(ab) is True                     # reads updated cache (True) without another LLM call
    assert oracle._pipe.calls == 3
