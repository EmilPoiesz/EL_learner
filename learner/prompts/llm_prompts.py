"""
Prompt templates and answer parsers for LLMOracle membership queries,
equivalence queries, and retry feedback.  Pure functions, no model.
"""

from __future__ import annotations

import re
from typing import Sequence

from learner.el_types import ELConcept, GCI, rhs_conjuncts
from learner.prompts.counterexample_parser import CounterexampleParseError, ParseFailure
from utils.el.el_syntax import gci_to_manchester, hypothesis_to_manchester


def _scope(sig: set[str] | Sequence[str], roles: set[str]) -> tuple[str, str]:
    """Format concept names and roles for prompts (sorted unless *sig* is a sequence)."""
    names = list(sig) if isinstance(sig, (list, tuple)) else sorted(sig)
    return ", ".join(names), ", ".join(sorted(roles)) if roles else "(none)"


# ---------------------------------------------------------------------------
# System messages
# ---------------------------------------------------------------------------

_EQ_SYSTEM_INTRO = (
    "You are an expert in ontology engineering. You are helping to learn a target "
    "ontology O step by step. You will be shown the concept names and object "
    "properties in scope and the hypothesis H, the statements learned so far. A "
    "counterexample is a statement that is true in O but does not follow from H."
)
_EQ_SYSTEM_OUTRO = "Follow the output format exactly as specified, without explanation."
EQ_SYSTEM_PROMPT = (
    f"{_EQ_SYSTEM_INTRO} O describes the domain that these names are about; answer "
    f"from your own knowledge of that domain. {_EQ_SYSTEM_OUTRO}"
)


# ---------------------------------------------------------------------------
# Membership queries (natural-language True/False questions)
# ---------------------------------------------------------------------------

MQ_SYSTEM_PROMPT = "Answer with only True or False."
CHECK_DOMAINS = ("off", "names")


def _concept_order(concept: ELConcept) -> tuple:
    """Deterministic ordering of EL conjuncts (named classes, intersections, existentials;
    ``owl:Thing`` sorts after domain names)."""
    parts = rhs_conjuncts(concept)
    if not parts:
        return (1, 1, "")
    if len(parts) > 1:
        return (2, sorted(map(_concept_order, parts)))
    if concept.atoms:
        return (1, 0, next(iter(concept.atoms)))
    (role, filler), = concept.existentials
    return (3, role, _concept_order(filler))


def _manchester_for_nl(concept: ELConcept, nested: bool = False) -> str:
    """Render *concept* in the Manchester shape expected by :func:`_rewrite_natural_language`."""
    parts = rhs_conjuncts(concept)
    if not parts:
        return "Thing"
    if len(parts) > 1:
        text = " and ".join(_manchester_for_nl(p, nested=True) for p in sorted(parts, key=_concept_order))
    elif concept.atoms:
        return next(iter(concept.atoms))
    else:
        (role, filler), = concept.existentials
        text = f"{role} some {_manchester_for_nl(filler, nested=True)}"
    return f"({text})" if nested else text


def _rewrite_natural_language(message: str) -> str:
    """Rewrite a Manchester GCI into the natural-language MQ question.

    The string-splitting order (``SubClassOf`` → ``and`` → ``some`` → outer parens)
    is kept verbatim to preserve exact prompt phrasing and cache-key compatibility
    with earlier runs.
    """
    if " SubClassOf " in message:
        lhs, rhs = message.split(" SubClassOf ", 1)
        return (f"Can {_rewrite_natural_language(lhs)} be considered a subcategory of "
                f"'{_rewrite_natural_language(rhs)}'?")
    if " and " in message:
        first, rest = message.split(" and ", 1)
        return f"{_rewrite_natural_language(first)} that is also {_rewrite_natural_language(rest)}"
    if " some " in message:
        role, filler = message.split(" some ", 1)
        return f"something that {_rewrite_natural_language(role)} some {_rewrite_natural_language(filler)}"
    if message.startswith("(") and message.endswith(")"):
        return _rewrite_natural_language(message[1:-1])
    return message


def mq_prompt(gci: GCI) -> str:
    """Render *gci* as a natural-language membership query question."""
    return _rewrite_natural_language(f"{_manchester_for_nl(gci.lhs)} SubClassOf {_manchester_for_nl(gci.rhs)}")


def is_true(response: str) -> bool:
    """Strict True/False parser: True iff *response* (ignoring case, ``'.'``, and literal ``'\\n'``) is ``'true'``."""
    return response.lower().replace(".", "").replace("\\n", "").strip() == "true"


def domain_note(sig: set[str], roles: set[str]) -> str:
    """Domain-context note listing the signature's concepts (excluding owl:Thing) and roles."""
    concepts, relations = _scope(sorted(n for n in sig if n not in ("owl:Thing", "Thing")), roles)
    return ("The statements use these category names: " + concepts + "; and these relations: "
            + relations + ". They all come from one domain. Read each name in the sense it has "
            "in that domain, together with the other names, and answer from your own knowledge "
            "of that domain.")


def mq_system_prompt(domain: str, sig: set[str], roles: set[str]) -> str:
    """MQ system prompt, optionally followed by the domain-context note."""
    if domain == "off":
        return MQ_SYSTEM_PROMPT
    return f"{MQ_SYSTEM_PROMPT}\n\n{domain_note(sig, roles)}"


# ---------------------------------------------------------------------------
# Counterexample prompts and retry feedback
# ---------------------------------------------------------------------------

EQ_EXAMPLES_G2B = (
    "Car SubClassOf Vehicle",
    "Car SubClassOf has_component some Wheel",
    "Vehicle and powered_by some Engine SubClassOf MotorVehicle",
)

NONE_LINE = ("If every statement you know to be true in O already follows from H, reply with "
             "exactly one word instead: none.\n")

EL_RULES_LINE = ("Use only 'SubClassOf', 'and', and 'some' with the listed concept and property "
                 "names (no 'not', 'DisjointWith', 'owl:Nothing', 'only', 'or', 'inverse', "
                 "or cardinality restrictions).\n")


def _eq_context(sig: set[str], roles: set[str], H: set[GCI],
                feedback: Sequence[str] = ()) -> str:
    """Scope, hypothesis H, and any retry feedback lines."""
    sig_str, roles_str = _scope(sig, roles)
    h_str = hypothesis_to_manchester(H)
    retry = "".join(f"{line}\n" for line in feedback)
    return (
        f"Concept names in scope: {sig_str}.\n"
        f"Object properties in scope: {roles_str}.\n\n"
        "Hypothesis H:\n"
        f"{h_str}\n\n"
        + (f"{retry}\n" if retry else "")
    )


def eq_counterexample_prompt(sig: set[str], roles: set[str], H: set[GCI],
                             feedback: Sequence[str] = (),
                             allow_none: bool = True,
                             el_rules: bool = False) -> str:
    """Prompt asking for one Manchester-syntax counterexample (or ``"none"`` if *allow_none*)."""
    examples = "".join(f"  {e}\n" for e in EQ_EXAMPLES_G2B)
    return _eq_context(sig, roles, H, feedback) + (
        "Name one counterexample: a statement that is true in O but does not follow from H.\n"
        + (NONE_LINE if allow_none else "")
        + (EL_RULES_LINE if el_rules else "")
        + "Output exactly one line in Manchester syntax, for example, about cars:\n"
        f"{examples}Output nothing else."
    )


def repeated_feedback(failed: int) -> str:
    """Opening line for a new EQ after *failed* consecutive failed EQs."""
    queries = "equivalence query" if failed == 1 else f"{failed} equivalence queries"
    return f"The previous {queries} in a row gave no usable answer; this is a new one."


def unusable_feedback(reason: str, times: int = 1) -> str:
    """Retry line explaining why a previous attempt could not be used."""
    again = f" (you gave this answer {times} times)" if times > 1 else ""
    return f"Your previous answer could not be used{again}: {reason}."


_NOT_EL = ("not", "or", "only", "all", "exactly", "min", "max", "value", "that", "intersectionOf",
           "unionOf", "complementOf", "DisjointWith", "EquivalentTo", "Type")
_INVERSE = re.compile(r"\binverse\b|\binverseOf\b|\binv\b|\^|⁻", flags=re.I)
_NOTHING = {"Nothing", "owl:Nothing", "⊥"}
_DISJOINT_WORD = re.compile(r"(?<![\w:])disjoint(?:with|union(?:of)?)?(?![\w:])", flags=re.I)
_DISJOINT = ("EL statements cannot say that two classes share no members: there is no "
             "'Nothing' and no disjointness. Name something that is true of every member instead.")


def _names(text: str) -> set[str]:
    """Whole identifier tokens and ``⊥`` in *text*."""
    return set(re.findall(r"⊥|[\w:]+", text))


def _explain_not_a_gci(answer: str) -> str:
    """Corrective guidance when the answer did not parse as an EL GCI."""
    if "¬" in answer:
        return ("EL statements cannot say what is not the case: there is no 'not' and no '¬'. "
                "Name something that is true of every member instead.")
    if _DISJOINT_WORD.search(answer) or _names(answer) & _NOTHING:
        return _DISJOINT
    if _INVERSE.search(answer):
        return ("There are no inverse roles: a role can only be followed forward, from the left "
                "side. 'C SubClassOf r some D' says that every C has an r to some D; if what you "
                "mean is true of every member of the class on the other side, state it about that class.")
    words = set(re.findall(r"[A-Za-z]+", answer))
    if words & {"not", "Not", "NOT", "no", "No", "without"}:
        return ("EL statements cannot say what is not the case: there is no 'not'. "
                "Name something that is true of every member instead.")
    used = [w for w in _NOT_EL if w in words]
    if used:
        return (f"'{used[0]}' cannot be used: a statement may only use "
                "'SubClassOf', 'and' and 'some'.")
    if not re.search(r"subclassof", answer, flags=re.I):
        return ("That names a concept, not a statement: a statement has the form "
                "'C SubClassOf D', saying that every C is a D.")
    return "A statement has the form 'C SubClassOf D', written as in the examples."


def _explain_out_of_scope(error: CounterexampleParseError) -> str:
    """Corrective guidance when the answer used concepts or roles outside scope."""
    if _NOTHING.intersection(error.unknown_names):
        return _DISJOINT
    if error.unknown_roles:
        return ("Use only the object properties listed above. For a relation in the other "
                "direction than a listed one, use the listed one with the two sides swapped.")
    if error.unknown_names:
        return "Use only the concept names listed above; a statement about other names cannot be used."
    return ""


def explain_unusable(error: ValueError, allow_none: bool = True) -> str:
    """One corrective sentence for why an answer could not be used (*error*, from
    ``parse_counterexample``); "" for any other error."""
    if not isinstance(error, CounterexampleParseError):
        return ""
    if error.kind == ParseFailure.NO_ANSWER:
        if error.line:                  # only blank lines or backticks: nothing to add
            return ""
        tail = " or 'none' if nothing is missing." if allow_none else "."
        return (
            "Your previous response ended before giving an answer (likely cut off while reasoning). "
            f"Keep your reasoning brief and output one line in Manchester syntax{tail}"
        )
    if error.kind == ParseFailure.NOT_A_GCI:
        return _explain_not_a_gci(error.line)
    return _explain_out_of_scope(error)


def explain_follows(trivial: bool, because: Sequence[GCI] = ()) -> str:
    """One corrective sentence when a proposal already follows from H.

    When *because* names the minimal justification axiom(s) in H that entail the
    proposal, they are cited in Manchester syntax so the model can see how H implies it.
    """
    if trivial:
        return ("It is true of anything, since its right-hand side is already part of its "
                "left-hand side, so it says nothing new. Name a statement whose right-hand side "
                "adds something.")
    if len(because) == 1:
        why = f" (directly from '{gci_to_manchester(because[0])}')"
    elif len(because) > 1:
        joined = " + ".join(f"'{gci_to_manchester(g)}'" for g in because)
        why = f" (by combining {joined})"
    else:
        why = ""
    return (f"H already implies it{why}, so it is not a counterexample: name a statement that is "
            "true in O but that H does not imply.")


def explain_rejected() -> str:
    """One corrective sentence when the model's own check rejects its proposal."""
    return "By your own answer it is not true in O, so it is not a counterexample: name a different statement."


def rejected_earlier_feedback(statement: str) -> str:
    """Feedback line for a counterexample rejected in an earlier EQ (``memory``)."""
    return (f"Rejected at an earlier equivalence query, do not propose it again: "
            f"'{statement}' (asked whether it is true in O, you answered no).")
