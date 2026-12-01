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
47 natural-language EQs: a relative clause read as the template's conjunction, hedges cut (cex23)
48 ... but not a clause on a filler, not the left-hand side, not in Manchester syntax
49 EQ: why an answer failed, explained in one sentence naming nothing of the signature
50 EQ: the explain setting adds those sentences to the retry lines, and only it
51 EQ: a repeated unusable answer gets one retry line, saying how often (streaks of 10 from 2026-11-16)
52 EQ: every attempt lists the concept names sorted
53 EQ: mask: after the first accepted counterexample, N EQs show an empty H with H's left-side concepts out of scope, without the judge
54 thinking off: enable_thinking=False reaches the chat template, and keys the cache apart from thinking on
56 a sampled MQ asked again is replayed from the cache (one draw per question and seed), as a greedy one
57 repair: direct_MQ asks the model even where H entails the GCI (an MQ is answered from H); a refuted GCI is no without asking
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
72 start_run: a new run forgets the previous one: H-reasoner, feedback, masked phase, records, refutations
73 vLLM max_model_len for a hub id: read through AutoConfig; the default cap when unknown
74 a proposal that follows from H is recorded for the repair only in a run with repair
"""

from __future__ import annotations

import re

import pytest

from utils.cache.cache import LLMCache
from utils.llm_backend import HFBackend
from learner.el_algorithm import ELConcept, GCI, OracleError, step
from learner.prompts import llm_prompts as prompts
from utils.el_syntax import gci_to_nl, parse_manchester_gci, parse_nl_gci
from learner.oracles.llm_oracle import EQ_MIN_NEW_TOKENS, EQSettings, LLMOracle, query_kind, template_keeps_system
from learner.prompts.llm_prompts import CHECK_SYSTEM_PROMPTS
from learner.prompts.paper_prompts import OLLAMA_SAMPLING, PAPER_SYSTEM_PROMPTS, upstream_natural_language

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


def _oracle(tmp_path, responses: list[str]) -> LLMOracle:
    # Bypass __init__: it loads a model and needs a running H-reasoner.
    oracle = LLMOracle.__new__(LLMOracle)
    oracle.mq_count = oracle.eq_count = 0
    oracle._pipe = _StubPipe(responses)
    oracle._engine = HFBackend.from_pipeline(oracle._pipe)
    oracle._model_name = "stub"
    oracle._max_new_tokens = 16
    oracle._sampling = None
    oracle._prompt_style = "paper-advanced"      # the standard's MQ: True/False per conjunct
    oracle._mq_as_check = False
    oracle._verbose = False
    oracle._system_msg = PAPER_SYSTEM_PROMPTS["paper-advanced"]
    oracle._sig = {"A", "B"}
    oracle._roles = set()
    oracle._h_reasoner = lambda gci: False
    oracle._cache = LLMCache(enabled=True, db_path=str(tmp_path / "cache.db"))
    oracle._seed = 0
    oracle._eq = EQSettings()
    oracle._eq_language = "manchester"
    oracle._eq_system_msg = None          # None: the MQ system message
    oracle._rejected = ()
    oracle._failed = ()
    oracle._accepted = oracle._mask_accepted = 0
    oracle._scope = None
    return oracle


def _ask_yes_no(oracle, prompt: str = "Is it?") -> bool:
    """A query whose answer can fail to parse (as the EQ judge's): tests 1-3. A paper MQ
    cannot fail, since anything but "True" reads as False."""
    return oracle._query(prompt, parse=lambda r: oracle._parse_yes_no(r, "judge"), label="EQ (judge)")


def test_1_parseable_response_cached(tmp_path):
    oracle = _oracle(tmp_path, ["Thinking...\nyes"])
    assert _ask_yes_no(oracle) is True
    assert _ask_yes_no(oracle) is True       # second call served from the cache
    assert oracle._pipe.calls == 1
    (tmp_path / "mq").mkdir()
    oracle = _oracle(tmp_path / "mq", ["True"])
    assert oracle.MQ(_GCI) is True
    assert oracle.MQ(_GCI) is True           # the same for an MQ
    assert oracle._pipe.calls == 1


def test_2_unparseable_response_not_cached(tmp_path):
    oracle = _oracle(tmp_path, ["Let me think about whether", "no"])
    with pytest.raises(OracleError, match="Unparseable judge"):
        _ask_yes_no(oracle)
    assert _ask_yes_no(oracle) is False      # regenerated, not replayed
    assert oracle._pipe.calls == 2


def test_3_stale_cached_response_regenerated(tmp_path):
    oracle = _oracle(tmp_path, ["yes"])
    messages = [
        {"role": "system", "content": oracle._system_msg},
        {"role": "user", "content": "Is it?"},
    ]
    params = {"max_new_tokens": 16, "do_sample": False}
    oracle._cache.set("stub", messages, "cut off mid-sentence", params)   # as an older version cached it
    assert _ask_yes_no(oracle) is True
    assert oracle._cache.get("stub", messages, params) == "yes"


def test_4_eq_judge_and_counterexample(tmp_path):
    oracle = _oracle(tmp_path, ["yes"])
    assert oracle.EQ(set()) is None

    (tmp_path / "b").mkdir()
    # judge, counterexample, then the MQ confirming the counterexample
    oracle = _oracle(tmp_path / "b", ["no", "Reasoning...\nA SubClassOf B", "True"])
    assert oracle.EQ(set()) == _GCI


def test_5_inconsistent_counterexample_raises(tmp_path):
    # judge; then three counterexamples, each rejected by the model's own MQ
    # (the repeated A ⊑ B is answered from the MQ cache, so no third "no").
    oracle = _oracle(tmp_path, ["no", "A SubClassOf B", "no", "A SubClassOf B", "B SubClassOf A", "no"])
    with pytest.raises(OracleError, match="no usable counterexample in 3 attempts.*you answered no"):
        oracle.EQ(set())
    assert oracle._pipe.responses == []


def test_6_cache_separated_by_budget(tmp_path):
    oracle = _oracle(tmp_path, ["True", "False"])
    assert oracle.MQ(_GCI) is True
    oracle._max_new_tokens = 1024             # same prompt, larger budget
    assert oracle.MQ(_GCI) is False           # asked again, not replayed
    assert oracle._pipe.calls == 2


@pytest.mark.parametrize("response, expected", [
    ("yes", "yes"),
    ("No.", "no"),
    ("Yes — there is no axiom contradicting it.", "yes"),
    ("I think the answer is no.\nAnswer: Yes", "yes"),
    ("<think>Is it yes? Maybe no.</think>\n\nNo", "no"),
    ("<think>yes</think>\nThe ontology does not say.", None),
    ("Reasoning says yes.\nFinal verdict follows.", "yes"),
    ("I cannot tell.", None),
])
def test_7_extract_yes_no(response, expected):
    assert LLMOracle._extract_yes_no(response) == expected


def test_8_unusable_counterexample_asked_again(tmp_path):
    oracle = _oracle(tmp_path, ["no", "Cat SubClassOf Animal", "A SubClassOf B", "True"])
    assert oracle.EQ(set()) == _GCI
    first, retry = oracle._pipe.prompts[1], oracle._pipe.prompts[2]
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
    # A bracketed conjunction (Qwen brackets the whole right-hand side, cex25-cex27).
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



def test_14_natural_language(tmp_path):
    B, C = ELConcept({"B"}), ELConcept({"C"})
    for gci in [
        _GCI,
        GCI(ELConcept({"A"}), ELConcept(existentials={("r", B)})),
        GCI(ELConcept({"A"}, {("r", B)}), C),
        GCI(ELConcept(existentials={("r", ELConcept({"B", "C"}))}), ELConcept({"A"})),
        GCI(ELConcept({"A"}), ELConcept(existentials={("r", ELConcept(existentials={("s", B)}))})),
        GCI(ELConcept(existentials={("r", ELConcept())}), ELConcept({"A"})),
    ]:
        assert parse_nl_gci(gci_to_nl(gci)) == gci
    assert gci_to_nl(GCI(ELConcept(existentials={("r", ELConcept({"B", "C"}))}), ELConcept({"A"}))) \
        == "something that r some (B that is also C) is a subcategory of A"

    oracle = _oracle(tmp_path, ["no", "'A' is a subcategory of 'B'.", "True"])
    oracle._eq_language = "nl"
    assert oracle.EQ({GCI(ELConcept({"B"}), ELConcept({"A"}))}) == _GCI
    assert "  B is a subcategory of A\n" in oracle._pipe.prompts[0]
    with pytest.raises(ValueError, match="not of the form 'C is a subcategory of D'"):
        oracle._parse_counterexample("A SubClassOf B")


def test_15_h_entailed_counterexample_asked_again(tmp_path):
    other = GCI(ELConcept({"B"}), ELConcept({"A"}))
    oracle = _oracle(tmp_path, ["no", "B SubClassOf A", "A SubClassOf B", "True"])
    oracle._h_reasoner = lambda gci: gci == other
    assert oracle.EQ({other}) == _GCI
    assert "could not be used: 'B SubClassOf A' already follows from H" in oracle._pipe.prompts[2]


def test_16_eq_system_message_and_budget(tmp_path):
    oracle = _oracle(tmp_path, ["no", "A SubClassOf B", "True"])
    oracle._max_new_tokens = 2               # the paper's MQ budget
    oracle._eq_system_msg = "eq system"
    assert oracle.EQ(set()) == _GCI
    assert oracle._pipe.systems == ["eq system", "eq system", CHECK_SYSTEM_PROMPTS["s1"]]   # judge, counterexample, check
    assert oracle._pipe.budgets == [EQ_MIN_NEW_TOKENS, EQ_MIN_NEW_TOKENS, 2]


@pytest.mark.parametrize("language, response", [
    ("manchester", "An A SubClassOf the B."),
    ("manchester", "A A SubClassOf B"),          # the article, then the concept named A
    ("nl", "An A is a subcategory of a B."),
    ("nl", "A A is a subcategory of B"),
])
def test_17_leading_article_stripped(tmp_path, language, response):
    # Mistral wrote "A Professor SubClassOf Teacher", copying the example's A.
    oracle = _oracle(tmp_path, [])
    oracle._eq_language = language
    assert oracle._parse_counterexample(response) == _GCI


def test_18_article_kept_when_stripping_does_not_help(tmp_path):
    oracle = _oracle(tmp_path, [])
    with pytest.raises(ValueError, match="'A Cat SubClassOf B' is not of the form"):
        oracle._parse_counterexample("A Cat SubClassOf B")
    prompt = prompts.eq_counterexample_prompt({"A", "B"}, set(), set())
    assert "  Car SubClassOf Vehicle\n" in prompt and "A SubClassOf B" not in prompt


_A_R_B = GCI(ELConcept({"A"}), ELConcept(existentials={("r", ELConcept({"B"}))}))


@pytest.mark.parametrize("language, response, expected", [
    ("manchester", "A SubClassOf r B", _A_R_B),           # "Project SubClassOf employed_by University"
    ("manchester", "A r B", _A_R_B),                      # "Bird has_part Wing"
    ("manchester", "An A r a B.", _A_R_B),
    ("manchester", "A and r B SubClassOf B",
     GCI(ELConcept({"A"}, {("r", ELConcept({"B"}))}), ELConcept({"B"}))),
    ("manchester", "A SubClassOf r some B", _A_R_B),      # already right: unchanged
    ("nl", "A is r B", _A_R_B),                           # "Teacher is employed_by University"
    ("nl", "A is a subcategory of something that r B", _A_R_B),
])
def test_19_role_without_some(tmp_path, language, response, expected):
    oracle = _oracle(tmp_path, [])
    oracle._roles = {"r"}
    oracle._eq_language = language
    assert oracle._parse_counterexample(response) == expected


def test_20_role_repair_needs_a_role_in_scope(tmp_path):
    oracle = _oracle(tmp_path, [])
    oracle._roles = {"r"}
    with pytest.raises(ValueError, match="'A s B' is not of the form"):
        oracle._parse_counterexample("A s B")
    with pytest.raises(ValueError, match="not of the form"):  # an explanation stays unusable
        oracle._parse_counterexample("A r B but does not follow from H, as H says nothing")


def test_21_counterexample_check_in_natural_language(tmp_path):
    # paper-advanced: the counterexample in Manchester syntax, its check in the paper's
    # natural language (the MQ in the run's own form was removed on 2026-11-26).
    oracle = _oracle(tmp_path, ["no", "A SubClassOf B", "True"])
    assert oracle.EQ(set()) == _GCI
    assert oracle._pipe.prompts[2] == upstream_natural_language("A SubClassOf B")
    assert oracle.mq_count == 1


@pytest.mark.parametrize("response, expected", [
    # Olivia job 2703958: the statement, then an explanation.
    ("A r B\n\nThis statement is true in O (birds have wings) but does not follow from H.", _A_R_B),
    ("A r B\n(This statement is true in O, but does not follow from H.)", _A_R_B),
    ("Reasoning first.\nA SubClassOf B", _GCI),                 # the last line still comes first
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
    # The check asks under S1; an ordinary MQ keeps the paper's system prompt.
    oracle = _oracle(tmp_path, ["no", "A SubClassOf B", "True", "True"])
    assert oracle.EQ(set()) == _GCI
    assert oracle._pipe.systems[2] == CHECK_SYSTEM_PROMPTS["s1"] == "Answer with only True or False."
    assert oracle.MQ(GCI(ELConcept({"B"}), ELConcept({"A"}))) is True
    assert oracle._pipe.systems[3] == PAPER_SYSTEM_PROMPTS["paper-advanced"]


@pytest.mark.parametrize("memory", [False, True])
def test_25_rejections_remembered_across_eqs(tmp_path, memory):
    # EQ 1: A ⊑ B rejected, then B ⊑ A accepted.  Without eq_memory EQ 2 asks the
    # same prompts and replays EQ 1 from the cache, A ⊑ B first (as in cex8); with
    # it, EQ 2's first counterexample prompt lists A ⊑ B and is asked anew.
    oracle = _oracle(tmp_path, ["no", "A SubClassOf B", "no", "B SubClassOf A", "True",
                                "B SubClassOf A"])
    oracle._eq = EQSettings(memory=memory)
    assert oracle.EQ(set()) == GCI(ELConcept({"B"}), ELConcept({"A"}))
    assert oracle.EQ(set()) == GCI(ELConcept({"B"}), ELConcept({"A"}))
    assert oracle._pipe.calls == (6 if memory else 5)
    if memory:
        assert "do not propose it again: 'A SubClassOf B'" in oracle._pipe.prompts[5]
    assert oracle._rejected == (("A SubClassOf B",) if memory else ())


def test_26_only_counterexamples_sampled(tmp_path):
    configs = []
    oracle = _oracle(tmp_path, ["no", "A SubClassOf B", "True"])
    pipe = oracle._pipe
    oracle._engine.pipe = lambda messages, generation_config=None: (configs.append(generation_config),
                                                                    pipe(messages))[1]
    oracle._eq, oracle._seed = EQSettings(temperature=1.0), 3
    assert oracle.EQ(set()) == _GCI
    judge, counterexample, check = configs
    assert not judge.do_sample and not check.do_sample
    assert counterexample.do_sample and counterexample.temperature == 1.0


def test_27_eq_settings():
    with pytest.raises(ValueError, match="mode must be one of"):
        EQSettings(mode="guess")
    with pytest.raises(ValueError, match="check_system must be one of"):
        EQSettings(check_system="s9")
    with pytest.raises(ValueError, match="attempts must be at least 1"):
        EQSettings(attempts=0)
    with pytest.raises(ValueError, match="generation must be one of"):
        EQSettings(generation="g3")                      # removed 2026-11-26; g2b only
    with pytest.raises(ValueError, match="mode must be one of"):
        EQSettings(mode="combined")                      # removed 2026-11-26
    assert EQSettings().describe() == "judge"
    with pytest.raises(ValueError, match="check must be one of"):
        EQSettings(check="mq")                           # removed 2026-11-26
    assert EQSettings(memory=True, temperature=1.0).describe(3) == (
        "judge, rejections remembered across EQs, counterexamples sampled at temperature 1.0, seed 3")


def test_28_eq_attempts(tmp_path):
    # judge; one unusable answer, and with attempts=1 that is the end.
    oracle = _oracle(tmp_path, ["no", "not a statement"])
    oracle._eq = EQSettings(attempts=1)
    with pytest.raises(OracleError, match="no usable counterexample in 1 attempts"):
        oracle.EQ(set())


@pytest.mark.parametrize("language, present", [
    ("manchester", ["Car SubClassOf has_component some Wheel", "powered_by some Engine SubClassOf"]),
    ("nl", ["Car is a subcategory of something that has_component some Wheel"]),
])
def test_29_counterexample_prompt(language, present):
    # g2b, the only counterexample prompt since 2026-11-26: examples about cars, no brackets
    # (cex14: every answer to a bracketed prompt came in brackets), no placeholders.
    prompt = prompts.eq_counterexample_prompt({"A", "B"}, {"r"}, set(), language=language)
    for text in present:
        assert text in prompt
    question = prompt.split("Name one counterexample")[1]
    for text in ("(", "C SubClassOf", "C is a subcategory"):
        assert text not in question


@pytest.mark.parametrize("response, expected", [
    ("(Bird lives_in Water)", "Bird SubClassOf lives_in some Water"),
    ("(Cat, eats, Meat)", "Cat SubClassOf eats some Meat"),
    ("(Bird, Has_Part, Wing)", "Bird SubClassOf has_part some Wing"),
    ("(Elephant SubClassOf Herbivore)", "Elephant SubClassOf Herbivore"),
    ("(Elephant, is-a, Mammal)", "Elephant SubClassOf Mammal"),
])
def test_32_brackets_and_tuples(tmp_path, response, expected):
    # cex14: every G2 answer was wrapped in brackets, often as a tuple.
    oracle = _oracle(tmp_path, [])
    oracle._sig, oracle._roles = {"Bird", "Cat", "Elephant", "Herbivore", "Mammal", "Meat",
                                  "Water", "Wing"}, {"eats", "has_part", "lives_in"}
    assert oracle._parse_counterexample(response) == parse_manchester_gci(expected)


def test_35_check_question(tmp_path):
    # judge, counterexample, then the check: the paper's question ('every' and 'atonce'
    # were removed on 2026-11-26).
    oracle = _oracle(tmp_path, ["no", "A SubClassOf B", "True"])
    assert oracle.EQ(set()) == _GCI
    assert oracle._pipe.prompts[2] == "Can A be considered a subcategory of 'B'?"
    with pytest.raises(ValueError, match="check_question must be one of"):
        EQSettings(check_question="every")



@pytest.mark.parametrize("memory", [False, True])
def test_36_failed_eq_reasons_carried(tmp_path, memory):
    # EQ 1: an unusable answer and a rejected one (attempts=2), so it fails.  EQ 2's
    # first prompt names both (the rejection through the memory line when memory is on),
    # so it is not the cached EQ 1 prompt; its answer is accepted, which clears the carry.
    # EQ 2's judge is asked again too: after a failed EQ its prompt says so (test 40).
    oracle = _oracle(tmp_path, ["no", "not a statement", "A SubClassOf B", "no",
                                "no", "B SubClassOf A", "True"])
    oracle._eq = EQSettings(attempts=2, memory=memory)
    with pytest.raises(OracleError):
        oracle.EQ(set())
    assert oracle.EQ(set()) == GCI(ELConcept({"B"}), ELConcept({"A"}))
    second = oracle._pipe.prompts[5]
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
    oracle._prompt_style = "paper-advanced"
    oracle._system_msg = PAPER_SYSTEM_PROMPTS["paper-advanced"]
    oracle._engine.thinks = True
    assert oracle.MQ(_GCI) is True
    assert oracle.MQ(GCI(ELConcept({"B"}), ELConcept({"A"}))) is False
    assert oracle.truncated == 1


def test_38_model_generation_defaults_off(tmp_path):
    # transformers 4.50-4.57 fill settings left at the library default from the model's own
    # generation config (Olmo: sampling at T 0.6, cex20); use_model_defaults=False stops that.
    # A generate() without the parameter (transformers 5) gets nothing.
    from learner.oracles.llm_oracle import model_defaults_off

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
    oracle._prompt_style = "paper-advanced"
    oracle._system_msg = PAPER_SYSTEM_PROMPTS["paper-advanced"]
    oracle._engine.thinks = True
    assert oracle.MQ(_GCI) is False
    assert oracle.MQ(_GCI) is True            # asked again, not replayed as False
    assert oracle.MQ(_GCI) is True            # the full answer is cached
    assert (oracle._pipe.calls, oracle.truncated) == (2, 1)

    # A cut-off reply cached by an older version counts as a miss.
    (tmp_path / "stale").mkdir()
    stale = _oracle(tmp_path / "stale", ["Done. </think> True"])
    stale._prompt_style, stale._system_msg = "paper-advanced", PAPER_SYSTEM_PROMPTS["paper-advanced"]
    stale._engine.thinks = True
    from learner.prompts.paper_prompts import upstream_gci_text
    messages = [{"role": "system", "content": stale._system_msg},
                {"role": "user", "content": upstream_gci_text(_GCI)}]
    stale._cache.set("stub", messages, "cut off mid-thought", {"max_new_tokens": 16, "do_sample": False})
    assert stale.MQ(_GCI) is True and stale._pipe.calls == 1


def test_40_repeated_eq_is_a_new_prompt(tmp_path):
    # A failed EQ with the same reasons as the one before, or a judge reply that does not
    # parse, used to leave the next EQ's prompts unchanged: a greedy model (or the cache)
    # then failed the same way again.  Now the prompts say how many EQs failed in a row.
    oracle = _oracle(tmp_path, ["no", "not a statement", "not a statement", "not a statement",
                                "no", "not a statement", "not a statement", "not a statement",
                                "maybe", "no", "A SubClassOf B", "True"])
    for _ in range(2):
        with pytest.raises(OracleError, match="no usable counterexample"):
            oracle.EQ(set())
    first, second = oracle._pipe.prompts[:4], oracle._pipe.prompts[4:8]
    assert not any("in a row" in p for p in first)
    assert all("The previous equivalence query in a row gave no usable answer" in p for p in second)
    assert set(first).isdisjoint(second)
    with pytest.raises(OracleError, match="Unparseable EQ judge"):
        oracle.EQ(set())                                 # the judge says "maybe"
    assert "The previous 2 equivalence queries in a row" in oracle._pipe.prompts[8]
    assert oracle.EQ(set()) == _GCI                      # a usable counterexample resets the count
    assert "The previous 3 equivalence queries in a row" in oracle._pipe.prompts[9]
    assert oracle._failed_eqs == 0


@pytest.mark.parametrize("truth", [None, lambda gci: True, lambda gci: False])
def test_41_labels_never_change_a_decision(tmp_path, capsys, truth):
    # The model's own check decides; the labeller (ELK over O) only annotates the log
    # and eq_outcomes, whatever it says.
    responses = ["no", "not a statement", "B SubClassOf A", "no", "A SubClassOf B", "True"]
    oracle = _oracle(tmp_path, responses)
    oracle._truth, oracle._verbose = truth, True
    assert oracle.EQ(set()) == _GCI
    out = capsys.readouterr().out
    if truth is None:
        assert dict(oracle.eq_outcomes) == {"unusable": 1, "rejected": 1, "accepted": 1}
        assert "in O]" not in out
    else:
        word = "true" if truth(_GCI) else "false"
        assert dict(oracle.eq_outcomes) == {"unusable": 1, f"{word} rejected": 1, f"{word} accepted": 1}
        assert f"rejected by the model's own MQ [{word} in O]" in out
        assert f"counterexample A ⊑ B [{word} in O]" in out


def test_42_learners_notation_read_back():
    import random
    from utils.el_syntax import parse_dl_gci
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


@pytest.mark.parametrize("as_check", [False, True])
def test_43_mqs_asked_as_the_check(tmp_path, as_check):
    # mq_asked_as="check": the learner's MQs take the check's form (natural language, S1),
    # so one statement is not asked in two ways within a run (cex19).
    gci = GCI(ELConcept({"A"}), ELConcept(existentials={("r", ELConcept({"B"}))}))
    oracle = _oracle(tmp_path, ["True"])
    oracle._prompt_style = "paper-advanced"
    oracle._system_msg = PAPER_SYSTEM_PROMPTS["paper-advanced"]
    oracle._roles = {"r"}
    oracle._mq_as_check = as_check
    assert oracle.MQ(gci) is True
    assert oracle.mq_count == 1
    if as_check:
        assert oracle._pipe.prompts == ["Can A be considered a subcategory of 'something that r some B'?"]
        assert oracle._pipe.systems == [CHECK_SYSTEM_PROMPTS["s1"]]
    else:
        assert oracle._pipe.prompts == ["A SubClassOf r some B"]
        assert oracle._pipe.systems == [PAPER_SYSTEM_PROMPTS["paper-advanced"]]


def test_44_counterexample_budget(tmp_path):
    # A reasoning model needs room to think and then write a statement (cex20: 29 of
    # 38 attempts cut off); the judge and the check are yes/no answers and keep theirs.
    oracle = _oracle(tmp_path, ["no", "not a statement", "A SubClassOf B", "True"])
    oracle._eq = EQSettings(max_new_tokens=4096)
    assert oracle.EQ(set()) == _GCI
    assert oracle._pipe.budgets == [EQ_MIN_NEW_TOKENS, 4096, 4096, 16]   # judge, 2 attempts, check
    with pytest.raises(ValueError, match="max_new_tokens must be at least 1"):
        EQSettings(max_new_tokens=0)
    assert "4096 tokens per counterexample" in EQSettings(max_new_tokens=4096).describe()


def test_45_query_stats(tmp_path):
    # For estimating the cost on other models: model calls by step of the algorithm
    # and kind of query, with cache hits apart; MQs by step on the oracle.
    oracle = _oracle(tmp_path, ["no", "A SubClassOf B", "True", "True"])
    with step("EQ"):
        assert oracle.EQ(set()) == _GCI                 # judge, counterexample, check (an MQ)
    with step("saturation"):
        assert oracle.MQ(_GCI) is True                  # a paper MQ: its own prompt
        assert oracle.MQ(_GCI) is True                  # asked again: from the cache
    stats = oracle.query_stats
    assert set(stats) == {("EQ", "EQ (judge)"), ("EQ", "EQ (counterexample)"), ("EQ", "MQ (check)"),
                          ("saturation", "MQ")}
    assert stats[("EQ", "MQ (check)")]["generated"] == 1 and stats[("EQ", "MQ (check)")]["seconds"] >= 0
    assert (stats[("saturation", "MQ")]["asked"], stats[("saturation", "MQ")]["cached"],
            stats[("saturation", "MQ")]["generated"]) == (2, 1, 1)
    assert oracle.mq_by_step == {"EQ": 1, "saturation": 2}
    assert query_kind("MQ (check, s1 system prompt, names domain)") == "MQ (check)"
    assert query_kind("EQ (counterexample or yes)") == "EQ (counterexample or yes)"


def test_46_eq_language_apart_from_the_mq_style(tmp_path):
    # cex23: MQs under paper-advanced (Manchester), EQs in the paper's natural language,
    # with G2b's car examples in it; the answer is parsed in natural language.
    oracle = _oracle(tmp_path, ["no", "A is a subcategory of B", "True"])
    oracle._prompt_style = "paper-advanced"
    oracle._system_msg = PAPER_SYSTEM_PROMPTS["paper-advanced"]
    oracle._eq = EQSettings(language="nl")
    oracle._eq_language = "nl"
    oracle._sig, oracle._roles = {"A", "B", "C"}, {"r"}
    H = {GCI(ELConcept({"C"}), ELConcept(existentials={("r", ELConcept({"A"}))}))}
    assert oracle.EQ(H) == _GCI
    judge, counterexample = oracle._pipe.prompts[:2]
    assert "C is a subcategory of something that r some A" in judge
    assert "Car is a subcategory of something that has_component some Wheel" in counterexample
    assert "SubClassOf" not in judge + counterexample
    assert oracle._pipe.prompts[2] == "Can A be considered a subcategory of 'B'?"   # the check
    with pytest.raises(ValueError, match="language must be one of"):
        EQSettings(language="french")


_A_BRS_C = GCI(ELConcept({"A"}), ELConcept({"B"}, {("r_s", ELConcept({"C"}))}))


@pytest.mark.parametrize("response, expected", [
    # cex23 (Olivia 2845880-81): the template's "B that is also something that r some C"
    # written as a relative clause.
    ("A is a subcategory of B that r_s some C", _A_BRS_C),
    ("A is a subcategory of B that r_s C", _A_BRS_C),               # and without "some"
    ("A is a subcategory of B which is r_s some C", _A_BRS_C),
    ("A is a subcategory of B that is also r_s some C", _A_BRS_C),
    ("A is a subcategory of B that is r s some C", _A_BRS_C),       # the role with a space
    ("A is a subcategory of a B that r_s a C", _A_BRS_C),
    ("A is a subcategory of something r_s some C",
     GCI(ELConcept({"A"}), ELConcept(existentials={("r_s", ELConcept({"C"}))}))),
    ("B that r_s some C is a subcategory of A",
     GCI(ELConcept({"B"}, {("r_s", ELConcept({"C"}))}), ELConcept({"A"}))),
    # Hedges on the right-hand side are cut: what is cut could only narrow it.
    ("A is a subcategory of B, but it is not a C", GCI(ELConcept({"A"}), ELConcept({"B"}))),
    ("A is a subcategory of B that is not necessarily C", GCI(ELConcept({"A"}), ELConcept({"B"}))),
    ("A is a subcategory of B that r_s some C but not necessarily B (e.g. most)", _A_BRS_C),
    ("A is a subcategory of B. This follows from O, not from H.", GCI(ELConcept({"A"}), ELConcept({"B"}))),
    ("A is a subcategory of B that does not r_s some C", GCI(ELConcept({"A"}), ELConcept({"B"}))),
])
def test_47_nl_relative_clauses_and_hedges(tmp_path, response, expected):
    oracle = _oracle(tmp_path, [])
    oracle._sig, oracle._roles = {"A", "B", "C"}, {"r_s"}
    oracle._eq_language = "nl"
    assert oracle._parse_counterexample(response) == expected


@pytest.mark.parametrize("language, response", [
    # A clause after "some" belongs to the filler, which this reading would lose.
    ("nl", "A is a subcategory of something that r_s some B that r_s some C"),
    ("nl", "B that does not r_s some C is a subcategory of A"),    # left-hand side: never cut
    ("manchester", "A SubClassOf B that r_s some C"),              # natural language only
])
def test_48_nl_repairs_not_applied(tmp_path, language, response):
    oracle = _oracle(tmp_path, [])
    oracle._sig, oracle._roles = {"A", "B", "C"}, {"r_s"}
    oracle._eq_language = language
    with pytest.raises(ValueError):
        oracle._parse_counterexample(response)


@pytest.mark.parametrize("reason, expected", [
    ("'B and not A SubClassOf A' is not of the form 'C SubClassOf D' in Manchester syntax", "no 'not'"),
    ("'A intersectionOf B' is not of the form 'C SubClassOf D' in Manchester syntax", "'intersectionOf' cannot"),
    ("'A SubClassOf r_s only B' is not of the form 'C SubClassOf D' in Manchester syntax", "'only' cannot"),
    ("'A and r_s some B' is not of the form 'C SubClassOf D' in Manchester syntax", "names a concept"),
    ("'A SubClassOf employs some B': employs is not an object property in scope", "two sides swapped"),
    ("'A SubClassOf q some B': q is not an object property in scope", "object properties listed"),
    ("'A SubClassOf Z': Z is not a concept name in scope", "concept names listed"),
])
def test_49_failures_explained(reason, expected):
    explanation = prompts.explain_unusable(reason)
    assert expected in explanation
    assert "employed_by" not in explanation and "r_s" not in explanation   # no names of the signature
    # repr() puts an answer with an apostrophe in double quotes; it is explained as well.
    line = "Bird's wing SubClassOf not Fish"
    assert "no 'not'" in prompts.explain_unusable(f"{line!r} is not of the form 'C SubClassOf D' in Manchester syntax")
    line = "It's B and not A SubClassOf A, isn't \"it\""                 # both quotes: escaped
    assert "no 'not'" in prompts.explain_unusable(f"{line!r} is not of the form 'C SubClassOf D' in Manchester syntax")


def test_50_explain_setting_in_retry_lines(tmp_path):
    trivial = GCI(ELConcept({"A", "B"}), ELConcept({"A"}))
    other = GCI(ELConcept({"B"}), ELConcept({"A"}))
    responses = ["no", "A and B SubClassOf A", "B SubClassOf A", "A and not B SubClassOf A", "A SubClassOf B", "True"]
    for explain in (False, True):
        (tmp_path / str(explain)).mkdir()
        oracle = _oracle(tmp_path / str(explain), responses)
        oracle._eq = EQSettings(attempts=4, explain=explain)
        oracle._h_reasoner = lambda gci: gci in (trivial, other)
        assert oracle.EQ({other}) == _GCI
        last = oracle._pipe.prompts[-2]       # the last counterexample prompt; then the check
        assert "'A and B SubClassOf A' already follows from H" in last
        assert ("true of anything" in last) is explain
        assert ("H already implies it" in last) is explain
        assert ("no 'not'" in last) is explain


def test_51_repeated_reason_listed_once(tmp_path):
    # judge no; the same unusable answer twice, then a usable one the check accepts.
    oracle = _oracle(tmp_path, ["no", "not a statement", "not a statement", "A SubClassOf B", "True"])
    assert oracle.EQ(set()) == _GCI
    second, third = oracle._pipe.prompts[2], oracle._pipe.prompts[3]
    assert "(you gave this answer" not in second
    assert third.count("'not a statement'") == 1
    assert "could not be used (you gave this answer 2 times): 'not a statement'" in third


def _scope_line(prompt: str) -> list[str]:
    line = next(ln for ln in prompt.splitlines() if ln.startswith("Concept names in scope: "))
    return line.removeprefix("Concept names in scope: ").rstrip(".").split(", ")


def test_52_names_sorted_in_every_attempt(tmp_path):
    # judge no; an unusable answer, then a usable one the check accepts.  Each attempt
    # lists the concept names sorted (shuffling per attempt was removed on 2026-11-26).
    names = {"A", "B", "C", "D", "E", "F", "G", "H"}
    oracle = _oracle(tmp_path, ["no", "not a statement", "A SubClassOf B", "True"])
    oracle._sig = set(names)
    assert oracle.EQ(set()) == _GCI
    assert _scope_line(oracle._pipe.prompts[1]) == _scope_line(oracle._pipe.prompts[2]) == sorted(names)


def _gci(text: str) -> GCI:
    return parse_manchester_gci(text)


def test_53_eq_mask_phase(tmp_path):
    # mask=2 on Σ = {A, B, C, D}.  EQ 1 is as without the mask.  EQs 2 and 3 are the
    # masked phase: the prompts show an empty H, and the concepts on the left of H's
    # axioms (A, then A and C) are out of scope, so an answer about A is unusable; a
    # remembered rejection naming A is left out.  The masked EQs ask no judge (it would be
    # about the empty H shown).  EQ 4 is as without the mask again.
    oracle = _oracle(tmp_path, [
        "no", "A SubClassOf B", "True",                          # EQ 1
        "A SubClassOf C", "C SubClassOf D", "True",              # EQ 2: A masked
        "D SubClassOf B", "True",                                # EQ 3: A, C masked
        "no", "B SubClassOf D", "True",                          # EQ 4: phase over
    ])
    oracle._sig = {"A", "B", "C", "D"}
    oracle._eq = EQSettings(mask=2, memory=True)
    H: set[GCI] = set()

    assert oracle.EQ(H) == _gci("A SubClassOf B")
    assert _scope_line(oracle._pipe.prompts[1]) == ["A", "B", "C", "D"]
    H.add(_gci("A SubClassOf B"))
    oracle._rejected = ("A SubClassOf D",)

    start = len(oracle._pipe.prompts)
    assert oracle.EQ(H) == _gci("C SubClassOf D")
    eq2 = oracle._pipe.prompts[start:]
    assert len(eq2) == 3 and not any("Does H capture" in p for p in eq2)   # two attempts, the check
    for prompt in eq2[:2]:
        assert _scope_line(prompt) == ["B", "C", "D"]
        assert "A SubClassOf B" not in prompt                   # H shown empty
        assert "A SubClassOf D" not in prompt                   # rejection naming A left out
    assert "A is not a concept name in scope" in eq2[1]
    H.add(_gci("C SubClassOf D"))

    start = len(oracle._pipe.prompts)
    assert oracle.EQ(H) == _gci("D SubClassOf B")
    assert _scope_line(oracle._pipe.prompts[start]) == ["B", "D"]
    H.add(_gci("D SubClassOf B"))
    assert oracle._mask_accepted == 2

    start = len(oracle._pipe.prompts)
    assert oracle.EQ(H) == _gci("B SubClassOf D")
    last = oracle._pipe.prompts[start + 1]
    assert _scope_line(last) == ["A", "B", "C", "D"]
    assert "A SubClassOf B" in last and "C SubClassOf D" in last
    assert "A SubClassOf D" in last                             # the rejection is back
    assert "Does H capture" in oracle._pipe.prompts[start]      # the judge is back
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
    # 2026-11-17: the domain note follows the check's system prompt,
    # and lists the run's own signature, not any ontology's words.
    oracle = _oracle(tmp_path, ["no", "A SubClassOf B", "True", "True"])
    oracle._prompt_style = "paper-advanced"
    oracle._system_msg = PAPER_SYSTEM_PROMPTS["paper-advanced"]
    oracle._sig, oracle._roles = {"A", "B", "owl:Thing"}, {"r"}
    oracle._mq_as_check = True
    oracle._eq = EQSettings(check_domain="names")
    assert oracle.EQ(set()) == _GCI
    base = CHECK_SYSTEM_PROMPTS["s1"]
    note = ("The statements use these category names: A, B; and these relations: r. They all "
            "come from one domain. Read each name in the sense it has in that domain, together "
            "with the other names, and answer from your own knowledge of that domain.")
    assert oracle._pipe.systems[2] == f"{base}\n\n{note}"
    # The learner's MQs, asked as the check, get the note too.
    assert oracle.MQ(GCI(ELConcept({"B"}), ELConcept({"A"}))) is True
    assert oracle._pipe.systems[3] == f"{base}\n\n{note}"
    assert prompts.check_system("S", "off", {"A"}, set()) == "S"
    assert "(none)" in prompts.domain_note({"A"}, set())
    assert EQSettings(check_domain="names").describe() == "judge, check domain names"
    with pytest.raises(ValueError, match="check_domain must be one of"):
        EQSettings(check_domain="university")


def test_56_sampled_mq_replayed_from_cache(tmp_path):
    from learner.oracles.llm_oracle import sampling_params
    # Sampled: the second ask is replayed from the cache, so the answers behave like one
    # ontology within a run (oracle.resample, which sampled each repeat afresh, was
    # removed on 2026-11-26 after cex47).
    (tmp_path / "sampled").mkdir()
    oracle = _oracle(tmp_path / "sampled", ["True", "False"])
    oracle._sampling = sampling_params(0.6, 0)
    assert oracle.MQ(_GCI) is True
    assert oracle.MQ(_GCI) is True
    assert oracle._pipe.calls == 1


def test_57_direct_mq_skips_the_h_layer(tmp_path):
    oracle = _oracle(tmp_path, ["no", "yes"])
    oracle._prompt_style = "paper-advanced"
    oracle._h_reasoner = lambda gci: True             # H entails everything
    assert oracle.MQ(_GCI) is True                    # answered from H: the model is not asked
    assert oracle._pipe.calls == 0
    assert oracle.direct_MQ(_GCI) is False            # asked as it is: the model says no
    assert oracle._pipe.calls == 1
    oracle.refuted = [_GCI]
    assert oracle.direct_MQ(_GCI) is False and oracle.MQ(_GCI) is False
    assert oracle._pipe.calls == 1                    # a refuted GCI is never asked


def test_58_repair_temperature_samples_repair_questions_afresh(tmp_path):
    import torch
    from learner.oracles.llm_oracle import sampling_params
    # Default (0): the repair question saturation already asked is replayed from the cache.
    (tmp_path / "off").mkdir()
    oracle = _oracle(tmp_path / "off", ["True", "False"])
    oracle._prompt_style = "paper-advanced"
    assert oracle.MQ(_GCI) is True
    assert oracle.direct_MQ(_GCI) is True
    assert oracle._pipe.calls == 1

    # Above 0: generated afresh, sampled, and the global random stream is left as it was.
    (tmp_path / "on").mkdir()
    oracle = _oracle(tmp_path / "on", ["True", "False", "False"])
    oracle._prompt_style = "paper-advanced"
    oracle._repair_sampling = sampling_params(0.6, 0)
    assert oracle.MQ(_GCI) is True
    torch.manual_seed(123)
    before = torch.get_rng_state()
    assert oracle.direct_MQ(_GCI) is False
    assert oracle._pipe.calls == 2
    assert torch.equal(torch.get_rng_state(), before)
    assert oracle._engine._repair_rng is not None
    assert oracle.MQ(_GCI) is True                    # the other MQs still use the cache
    assert oracle._pipe.calls == 2
    assert oracle.direct_MQ(_GCI) is False            # asked again: a fresh sample again
    assert oracle._pipe.calls == 3


def test_59_eq_none_answer(tmp_path):
    from learner.prompts.llm_prompts import NONE_LINE
    # Default: no "none" line, and "none" is an unusable answer.
    (tmp_path / "off").mkdir()
    oracle = _oracle(tmp_path / "off", ["no", "none", "A SubClassOf B", "True"])
    assert oracle.EQ(set()) == _GCI
    assert NONE_LINE not in oracle._pipe.prompts[1]
    assert oracle.eq_outcomes["unusable"] == 1

    # On: the prompt offers it, and a bare "none" (after reasoning, any case) ends learning.
    (tmp_path / "on").mkdir()
    oracle = _oracle(tmp_path / "on", ["no", "<think>nothing left</think>\n**None.**"])
    oracle._eq = EQSettings(none=True)
    assert oracle.EQ(set()) is None
    assert NONE_LINE in oracle._pipe.prompts[1]
    assert oracle.eq_outcomes["none"] == 1 and oracle._failed_eqs == 0

    # With a label or Markdown, as a counterexample line may have, it is still "none".
    for reply in ("Answer: none", "**Answer:** None.", "Final answer: `none`", "Counterexample: none"):
        assert oracle._parse_counterexample_or_none(reply) is None, reply

    # A statement that merely mentions "none" is still parsed as a statement.
    (tmp_path / "stmt").mkdir()
    oracle = _oracle(tmp_path / "stmt", ["no", "none\nA SubClassOf B", "True"])
    oracle._eq = EQSettings(none=True)
    assert oracle.EQ(set()) == _GCI

    # Masked phase: not offered (the prompt shows only part of H), so "none" is unusable.
    (tmp_path / "mask").mkdir()
    oracle = _oracle(tmp_path / "mask", ["no", "A SubClassOf B", "True",
                                          "none", "B SubClassOf C", "True"])       # masked: no judge
    oracle._sig = {"A", "B", "C"}
    oracle._eq = EQSettings(none=True, mask=1)
    H = {oracle.EQ(set())}
    assert oracle.EQ(H) == _gci("B SubClassOf C")       # A is masked
    assert NONE_LINE not in oracle._pipe.prompts[3]
    assert oracle.eq_outcomes["unusable"] == 1

    assert "'none' allowed" in EQSettings(none=True).describe()


def test_60_attempts_after_a_rejection_keep_their_label(tmp_path):
    # The truth note of a rejected proposal (" [false in O]") once replaced the label of
    # every later attempt of the EQ in the log and in the stats.
    oracle = _oracle(tmp_path, ["no", "B SubClassOf A", "no", "A SubClassOf B", "True"])
    oracle._truth = lambda gci: gci == _GCI
    with step("EQ"):
        assert oracle.EQ(set()) == _GCI
    kinds = {kind for _, kind in oracle.query_stats}
    assert kinds == {"EQ (judge)", "EQ (counterexample)", "MQ (check)"}
    assert oracle.query_stats[("EQ", "EQ (counterexample)")]["asked"] == 2


def test_61_eq_start_timestamp(tmp_path, capsys):
    oracle = _oracle(tmp_path, ["no", "A SubClassOf B", "True"])
    oracle._verbose = True
    oracle.eq_count = 1
    assert oracle._EQ(set()) == _GCI
    line = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[EQ 1] started"))
    assert re.fullmatch(r"\[EQ 1\] started \d{4}-\d\d-\d\d \d\d:\d\d:\d\d, \d+ s after the model "
                        r"was loaded, \|H\| = 0", line)


def test_62_check_rejects_a_refuted_proposal(tmp_path):
    # cex53: the check asked the model directly, so a refuted statement came back as a
    # counterexample at every EQ. Now it is rejected like any no, and the next attempt counts.
    oracle = _oracle(tmp_path, ["no", "A SubClassOf B", "B SubClassOf A", "True"])
    oracle._prompt_style = "paper-advanced"
    oracle._eq = EQSettings(check="nl")
    oracle.refuted = [_GCI]
    assert oracle.EQ(set()) == _gci("B SubClassOf A")
    assert oracle._pipe.calls == 4                    # judge, two proposals, one check
    assert oracle.eq_outcomes["rejected"] == 1


@pytest.mark.parametrize("reason, expected", [
    ("'A SubClassOf ¬(r_s some B)' is not of the form 'C SubClassOf D' in Manchester syntax", "no '¬'"),
    ("'B SubClassOf inverse(r_s) some A' is not of the form 'C SubClassOf D' in Manchester syntax", "no inverse roles"),
    ("'B SubClassOf (r_s^ some A)' is not of the form 'C SubClassOf D' in Manchester syntax", "no inverse roles"),
    ("'B SubClassOf r_s inv some A' is not of the form 'C SubClassOf D' in Manchester syntax", "no inverse roles"),
    ("'A DisjointWith B' is not of the form 'C SubClassOf D' in Manchester syntax", "share no members"),
    ("'A and B SubClassOf Nothing': Nothing is not a concept name in scope", "share no members"),
    ("'A SubClassOf Z': Z is not a concept name in scope", "concept names listed"),   # unchanged
    # Whole names only: a name that merely contains Nothing/Bottom/Disjoint is no disjointness.
    ("'BottomFeeder SubClassOf r_s some A' is not of the form 'C SubClassOf D' in Manchester syntax",
     "has the form"),
    ("'NothingBurger SubClassOf A': NothingBurger is not a concept name in scope", "concept names listed"),
    ("'A SubClassOf Disjointed' is not of the form 'C SubClassOf D' in Manchester syntax", "has the form"),
    ("'A SubClassOf ⊥' is not of the form 'C SubClassOf D' in Manchester syntax", "share no members"),
])
def test_63_explain_form(reason, expected):
    assert expected in prompts.explain_unusable(reason, form=True)
    assert expected not in prompts.explain_unusable(reason) or expected in ("concept names listed", "has the form")
    assert "r_s" not in prompts.explain_unusable(reason, form=True)     # no names of the signature
    with pytest.raises(ValueError):
        EQSettings(explain_form=True)                                   # needs explain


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


def test_65_role_rejoining_independent_of_hash_seed(tmp_path):
    # A set of roles iterates in an order that changes with Python's hash seed; with
    # overlapping roles the rewrite used to follow it.  Both orders now give one result.
    class Ordered(set):
        def __init__(self, order):
            super().__init__(order)
            self.order = order

        def __iter__(self):
            return iter(self.order)

    oracle = _oracle(tmp_path, [])
    oracle._eq_language, oracle._sig = "nl", {"Bird", "Wing"}
    results = set()
    for order in (["has_part", "part_of", "eats"], ["part_of", "eats", "has_part"]):
        oracle._roles = Ordered(order)
        results.add(oracle._nl_relative_clauses("Bird is a subcategory of something that has part of some Wing"))
    assert results == {"Bird is a subcategory of something that has_part of some Wing"}


def test_66_failed_eq_repaired_starts_the_next_eq_clean(tmp_path):
    other = GCI(ELConcept({"B"}), ELConcept({"A"}))
    for repaired in (False, True):
        (tmp_path / str(repaired)).mkdir()
        oracle = _oracle(tmp_path / str(repaired), ["no", "B SubClassOf A", "no", "A SubClassOf B", "True"])
        oracle._eq = EQSettings(attempts=1)
        oracle._h_reasoner = lambda gci: gci == other
        with pytest.raises(OracleError):
            oracle.EQ({other})                       # its one proposal follows from H
        if repaired:
            oracle.failed_eq_repaired()
        oracle._h_reasoner = lambda gci: False       # the repair weakened H
        assert oracle.EQ(set()) == _GCI
        judge, counterexample = oracle._pipe.prompts[2:4]
        assert ("in a row gave no usable answer" in judge) is not repaired
        assert ("'B SubClassOf A' already follows from H" in counterexample) is not repaired


def test_67_judge_off(tmp_path):
    from learner.prompts.llm_prompts import NONE_LINE
    # "none" ends the EQ: one prompt, the counterexample prompt, offering "none".
    (tmp_path / "none").mkdir()
    oracle = _oracle(tmp_path / "none", ["none"])
    oracle._eq = EQSettings(judge=False, none=True)
    assert oracle.EQ(set()) is None
    assert oracle._pipe.calls == 1 and NONE_LINE in oracle._pipe.prompts[0]
    assert "Does H capture" not in oracle._pipe.prompts[0]
    assert oracle.eq_outcomes["none"] == 1
    # A counterexample: the attempt, then the check, as with the judge.
    (tmp_path / "cx").mkdir()
    oracle = _oracle(tmp_path / "cx", ["A SubClassOf B", "True"])
    oracle._eq = EQSettings(judge=False, none=True)
    assert oracle.EQ(set()) == _GCI
    assert oracle._pipe.calls == 2
    assert "no judge" in EQSettings(judge=False, none=True).describe()
    assert "no judge" not in EQSettings().describe()
    with pytest.raises(ValueError, match="judge off needs none"):
        EQSettings(judge=False)


def test_68_repair_now_ends_the_eq_when_h_changed(tmp_path, capsys):
    from learner.el_algorithm import HRepaired
    other = GCI(ELConcept({"B"}), ELConcept({"A"}))
    # The repair changed H: the EQ ends after the proposal, as a success for the next EQ.
    (tmp_path / "changed").mkdir()
    oracle = _oracle(tmp_path / "changed", ["no", "B SubClassOf A"])
    oracle._h_reasoner = lambda gci: gci == other
    oracle._verbose = True
    oracle.repair_now = lambda: oracle.__dict__.update(repair_exit="α confirmed: …") or True
    with pytest.raises(HRepaired):
        oracle.EQ({other})
    assert "repair exit: α confirmed: …; this EQ ends" in capsys.readouterr().out
    assert oracle._pipe.calls == 2 and oracle.eq_outcomes["repaired H"] == 1
    assert oracle._failed == () and oracle._failed_eqs == 0
    # The repair changed nothing: the attempts go on, as without the option.
    (tmp_path / "same").mkdir()
    oracle = _oracle(tmp_path / "same", ["no", "B SubClassOf A", "A SubClassOf B", "True"])
    oracle._h_reasoner = lambda gci: gci == other
    asked = []
    oracle._verbose = True
    oracle.repair_now = lambda: asked.append(1) or False
    assert oracle.EQ({other}) == _GCI
    assert "repair exit: H unchanged; the attempts go on" in capsys.readouterr().out
    assert asked == [1] and oracle.eq_outcomes["repaired H"] == 0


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
    import utils.llm_backend as llm_backend_mod
    monkeypatch.setattr(llm_backend_mod, "_model_native_max_len", lambda name: None)

    with LLMOracle(
        model_name_or_path="stub-model",
        signature={"A", "B"},
        h_reasoner=lambda gci: False,
        max_new_tokens=32,
        seed=7,
        repair_temperature=0.6,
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
        assert oracle.direct_MQ(_GCI) is False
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
    from learner.el_algorithm import subsumed_without_axioms

    def hnorm(c):
        atoms = set(c.atoms) | ({"B"} if "A" in c.atoms else set())
        return ELConcept(frozenset(atoms), frozenset((r, hnorm(f)) for r, f in c.existentials))

    o = _oracle(tmp_path, ["True", "True"])
    o._prompt_style = "paper-advanced"
    o._sig = {"A", "B", "C"}
    o._roles = {"r"}
    o._h_reasoner = lambda g: subsumed_without_axioms(hnorm(g.lhs), g.rhs)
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
    from utils.llm_backend import _vllm_max_model_len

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
    from utils import llm_backend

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
    oracle._accepted, oracle._mask_accepted, oracle._scope = 3, 2, {"B"}
    oracle.eq_outcomes, oracle.eq_proposals = Counter(accepted=3), [{"eq": 1}]
    oracle.query_stats, oracle.truncated = {("MQ", "paper"): {}}, 1
    oracle.refuted = [_gci("A SubClassOf B")]
    oracle.followed_from_H = [_gci("A SubClassOf B")]
    oracle.repair_log, oracle.repair_exit = [{"eq": 1}], "H changed"
    H = {_gci("A SubClassOf B")}
    assert oracle._masked(H) is None                 # run 1 used the masked phase up

    oracle.start_run()
    assert oracle._h_reasoner.axioms == set()
    assert (oracle.mq_count, oracle.eq_count) == (0, 0)
    assert (oracle._rejected, oracle._failed, oracle._failed_eqs) == ((), (), 0)
    assert (oracle._accepted, oracle._mask_accepted, oracle._scope) == (0, 0, None)
    assert oracle.eq_outcomes == Counter() and oracle.eq_proposals == []
    assert oracle.query_stats is None and oracle.truncated == 0
    for key in ("refuted", "followed_from_H", "repair_log", "repair_exit"):
        assert key not in oracle.__dict__
    assert oracle.take_followed_from_H() == []
    assert oracle.MQ(_gci("A SubClassOf B")) is True  # no longer refuted: the model is asked
    oracle._accepted = 1                              # the new run's first counterexample
    assert oracle._masked(H) == {"A"}                 # the masked phase comes again


def test_74_followed_from_H_recorded_only_with_repair(tmp_path):
    # Without repair nothing takes the proposals that follow from H, so none are kept
    # (code review 2026-12-01, 31); the learner sets collect_followed_from_H with repair.
    other = GCI(ELConcept({"B"}), ELConcept({"A"}))
    for collect in (False, True):
        (tmp_path / str(collect)).mkdir()
        oracle = _oracle(tmp_path / str(collect), ["no", "B SubClassOf A", "A SubClassOf B", "True"])
        oracle._h_reasoner = lambda gci: gci == other
        oracle.collect_followed_from_H = collect
        assert oracle.EQ({other}) == _GCI
        assert oracle.take_followed_from_H() == ([other] if collect else [])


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
    # cex67-69: Phi-4-reasoning's template dropped "Answer with only True or False",
    # every check MQ came back as prose and read as False.
    oracle = _oracle(tmp_path, ["True", "True"])
    assert oracle.MQ(_GCI) is True
    assert oracle._pipe.systems[0] == PAPER_SYSTEM_PROMPTS["paper-advanced"]
    oracle._engine.system_dropped = True
    assert oracle.MQ(GCI(ELConcept({"B"}), ELConcept({"A"}))) is True
    # One user message, the system prompt on top.
    assert oracle._pipe.prompts[1] == oracle._pipe.systems[1]
    assert oracle._pipe.prompts[1].startswith(PAPER_SYSTEM_PROMPTS["paper-advanced"] + "\n\n")
