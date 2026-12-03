"""
LLM counterexample response extraction, conservative Manchester syntax repair, and
scope checking.  Companion to ``learner/prompts/llm_prompts.py`` (whose
``explain_unusable`` inspects ``CounterexampleParseError``).  Pure functions, no model.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Sequence

from learner.el_types import GCI
from utils.el.el_syntax import (
    NAME_CHAR,
    NAME_PATTERN,
    gci_names,
    parse_manchester_gci,
    strip_outer_parens,
)
from utils.llm.llm_backend import after_think

# The relation of a tuple answer "(Cat, is-a, Mammal)" that means SubClassOf.
IS_A_PATTERN = r"is[\s_\-]?an?|isa|subclassof"


class ParseFailure(StrEnum):
    """Why an answer could not be read as a counterexample (``CounterexampleParseError``)."""
    NO_ANSWER = "no answer"           # the reply has no answer line
    NOT_A_GCI = "not a GCI"           # the line is not 'C SubClassOf D' in Manchester syntax
    OUT_OF_SCOPE = "out of scope"     # it uses concept or role names outside the scope


class CounterexampleParseError(ValueError):
    """An answer that could not be read as a counterexample.

    The message is shown to the model on a retry ("Your previous answer could not be
    used: ..."), so its wording is part of the prompt: rewording it changes the prompts
    and misses the LLM cache.  The fields say the same for code (the hint that
    ``learner.prompts.llm_prompts.explain_unusable`` adds):

      kind           a ``ParseFailure``
      line           the answer line (for NO_ANSWER: the whole reply)
      unknown_names  the concept names out of scope (OUT_OF_SCOPE)
      unknown_roles  the role names out of scope (OUT_OF_SCOPE)
    """

    def __init__(self, kind: ParseFailure, line: str,
                 unknown_names: Sequence[str] = (), unknown_roles: Sequence[str] = ()):
        self.kind, self.line = kind, line
        self.unknown_names, self.unknown_roles = list(unknown_names), list(unknown_roles)
        super().__init__(self._message())

    def _message(self) -> str:
        if self.kind == ParseFailure.NO_ANSWER:
            return f"no answer line in {self.line!r}"
        if self.kind == ParseFailure.NOT_A_GCI:
            return f"{self.line!r} is not of the form 'C SubClassOf D' in Manchester syntax"
        problems = []
        if names := self.unknown_names:
            problems.append(f"{', '.join(names)} "
                            f"{'is not a concept name' if len(names) == 1 else 'are not concept names'} in scope")
        if roles := self.unknown_roles:
            problems.append(f"{', '.join(roles)} "
                            f"{'is not an object property' if len(roles) == 1 else 'are not object properties'} in scope")
        return f"{self.line!r}: " + "; ".join(problems)


def _is_none_reply(response: str) -> bool:
    """Whether *response* is a single-line ``"none"`` reply after any ``</think>``."""
    raw_lines = [ln for ln in after_think(response).splitlines() if ln.strip()]
    if len(raw_lines) != 1:
        return False
    cleaned = re.sub(r"[*`]", "", raw_lines[0]).strip()
    cleaned = re.sub(r"^(?:final\s+answer|answer|counterexample)\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip("'\". ").lower() == "none"


def answer_lines(response: str) -> list[str]:
    """Candidate answer lines from *response* (after any ``</think>``), last line first,
    unwrapped from list bullets, labels, quotes, backticks, and trailing periods."""
    # Skip blank lines and bare Markdown code-fence lines (e.g. "```").
    lines = [
        stripped
        for raw in after_think(response).splitlines()
        if (stripped := raw.strip()) and stripped.strip("`")
    ]
    if not lines:
        raise CounterexampleParseError(ParseFailure.NO_ANSWER, response)

    def unwrap(line: str) -> str:
        line = re.sub(r'^[-*]\s+', '', line)
        line = re.sub(r'^(answer|counterexample|gci)\s*:\s*', '', line, flags=re.IGNORECASE)
        line = line.strip().strip('`"\'').strip()
        return line.rstrip('.').strip()

    return [unwrap(line) for line in [lines[-1], *lines[:-1]]]


def repaired_manchester_lines(line: str, roles: set[str]) -> list[str]:
    """Conservative repair candidates for an unparseable Manchester line:
    stripping leading articles, inserting missing ``some`` or ``SubClassOf`` for roles
    in scope, unwrapping outer parentheses, and reading 3-tuples ``(C, r, D)``."""
    def add_some(text: str) -> str:
        for role in sorted(roles, key=lambda r: (-len(r), r)):
            text = re.sub(rf"(?<!{NAME_CHAR}){re.escape(role)}\s+(?!some\b)(?=[\w(])",
                          f"{role} some ", text, flags=re.IGNORECASE)
        return text

    def add_subclass(text: str) -> str:
        if re.search(r"\bsubclassof\b", text, flags=re.IGNORECASE):
            return text
        match = re.match(rf"^({NAME_PATTERN})\s+(?:is\s+)?({NAME_PATTERN}\s+some\s+.+)$", text,
                         flags=re.IGNORECASE)
        if not match or match.group(2).split()[0] not in roles:
            return text
        return f"{match.group(1)} SubClassOf {match.group(2)}"

    keywords = "|".join(["subclassof", "and", "some", "is", "that", *map(re.escape, sorted(roles))])

    def strip_articles(text: str) -> str:
        return re.sub(rf"(?<!{NAME_CHAR})(?:a|an|the)\s+(?!(?:{keywords})(?!{NAME_CHAR}))(?=[\w(])",
                      "", text, flags=re.IGNORECASE)

    def tuple_reading(text: str) -> str | None:
        parts = [p.strip() for p in text.split(",")]
        if len(parts) != 3:
            return None
        subject, relation, obj = parts
        if re.fullmatch(IS_A_PATTERN, relation, flags=re.IGNORECASE):
            return f"{subject} SubClassOf {obj}"
        return add_subclass(add_some(f"{subject} {relation} {obj}"))

    candidates: list[str | None] = []
    for base in dict.fromkeys([line, strip_outer_parens(line, strict=False)]):
        stripped = strip_articles(base)
        candidates += [base, stripped, add_subclass(add_some(base)),
                       add_subclass(add_some(stripped)), tuple_reading(base)]
    return list(dict.fromkeys(c for c in candidates if c is not None and c != line))


def parse_manchester_in_scope(line: str, concepts: set[str], roles: set[str]) -> GCI:
    """Parse *line* as a Manchester GCI and verify all concept/role names are in scope."""
    try:
        gci = parse_manchester_gci(line)
    except ValueError:
        raise CounterexampleParseError(ParseFailure.NOT_A_GCI, line)
    atoms, used_roles = gci_names(gci)
    unknown = sorted(atoms - concepts)
    unknown_roles = sorted(used_roles - roles)
    if unknown or unknown_roles:
        raise CounterexampleParseError(ParseFailure.OUT_OF_SCOPE, line, unknown, unknown_roles)
    return gci


def parse_counterexample_line(line: str, concepts: set[str], roles: set[str]) -> GCI:
    """Parse one answer *line* as an in-scope Manchester GCI, trying repairs on failure."""
    try:
        return parse_manchester_in_scope(line, concepts, roles)
    except ValueError as error:
        for repaired in repaired_manchester_lines(line, roles):
            try:
                return parse_manchester_in_scope(repaired, concepts, roles)
            except ValueError:
                pass
        raise error


def parse_counterexample(
    response: str,
    concepts: set[str],
    roles: set[str],
    *,
    allow_none: bool = False,
) -> GCI | None:
    """Extract an in-scope Manchester counterexample GCI from *response*.

    When *allow_none* is True, a single-line ``"none"`` reply returns ``None``.
    Raises ``CounterexampleParseError`` (why the last line failed) if no line parses.
    """
    if allow_none and _is_none_reply(response):
        return None
    lines = answer_lines(response)
    try:
        return parse_counterexample_line(lines[0], concepts, roles)
    except ValueError as error:
        for line in lines[1:]:
            try:
                return parse_counterexample_line(line, concepts, roles)
            except ValueError:
                pass
        raise error
