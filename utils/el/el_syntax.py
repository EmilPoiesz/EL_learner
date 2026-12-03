"""
EL concepts and GCIs as text: Manchester syntax, learner DL notation, and LLM
counterexample response parsing/repair.  Pure functions, no model.
"""

from __future__ import annotations

import re
from enum import StrEnum
from itertools import combinations
from typing import Iterable, Iterator, Sequence

from learner.el_types import ELConcept, GCI, existential_key


# ---------------------------------------------------------------------------
# Manchester syntax serialization
# ---------------------------------------------------------------------------

def concept_to_manchester(concept: ELConcept) -> str:
    """Serialize an ELConcept to Manchester syntax."""
    parts: list[str] = []
    for atom in sorted(concept.atoms):
        parts.append(atom)
    
    # Sort existentials deterministically by (role, str(filler)).
    for role, filler in sorted(concept.existentials, key=existential_key):
        filler_str = concept_to_manchester(filler)
        if (len(filler.atoms) + len(filler.existentials)) > 1:
            filler_str = f"({filler_str})"
        parts.append(f"({role} some {filler_str})")
    if not parts:
        return "owl:Thing"
    return " and ".join(parts)


def gci_to_manchester(gci: GCI) -> str:
    return f"{concept_to_manchester(gci.lhs)} SubClassOf {concept_to_manchester(gci.rhs)}"



def gci_names(gci: GCI) -> tuple[set[str], set[str]]:
    """The concept names and the role names that occur in *gci*."""
    atoms: set[str] = set()
    roles: set[str] = set()

    def _walk(concept: ELConcept) -> None:
        atoms.update(concept.atoms)
        for role, filler in concept.existentials:
            roles.add(role)
            _walk(filler)

    _walk(gci.lhs)
    _walk(gci.rhs)
    return atoms, roles


def hypothesis_to_manchester(H: set[GCI]) -> str:
    if not H:
        return "  (empty)"
    return "\n".join(f"  {gci_to_manchester(gci)}" for gci in sorted(H, key=str))


def all_statements(classes: Iterable[str], roles: Iterable[str], top: bool = False) -> Iterator[GCI]:
    """The four statement shapes over the given names (and ⊤ with ``top``), in a fixed order:
    A ⊑ B, A ⊓ B ⊑ C, B ⊑ ∃r.A and ∃r.A ⊑ B.  The paper's evaluation scores H on them
    (``utils.experiment.evaluation``); the ELK teacher also draws counterexamples from them.
    """
    # ⊤ is the empty conjunction: ⊤ ⊓ B is B, and ∃r.⊤ is an ordinary existential.
    cs = [ELConcept({c}) for c in sorted(classes)] + ([ELConcept()] if top else [])
    rs = sorted(roles)
    for a in cs:
        for b in cs:
            if a != b:
                yield GCI(a, b)
    for a, b in combinations(cs, 2):
        for c in cs:
            if c not in (a, b):
                yield GCI(ELConcept(a.atoms | b.atoms), c)
    for b in cs:
        for r in rs:
            for a in cs:
                yield GCI(b, ELConcept(existentials={(r, a)}))
    for a in cs:
        for r in rs:
            for b in cs:
                yield GCI(ELConcept(existentials={(r, a)}), b)


# The relation of a tuple answer "(Cat, is-a, Mammal)" that means SubClassOf.
IS_A_PATTERN = r"is[\s_\-]?an?|isa|subclassof"


def without_brackets(text: str) -> str:
    """*text* without brackets that enclose all of it: "((A SubClassOf B))" → "A SubClassOf B"."""
    text = text.strip()
    while text.startswith("("):
        try:
            if _matching_paren(text, 0) != len(text) - 1:
                break
        except ValueError:              # an unmatched bracket: leave the text as it is
            break
        text = text[1:-1].strip()
    return text


# ---------------------------------------------------------------------------
# Manchester syntax parsing
# ---------------------------------------------------------------------------

def parse_manchester_gci(s: str) -> GCI:
    """
    Parse a GCI in Manchester syntax: "C SubClassOf D".  The keywords
    (SubClassOf, and, some) may be in any case, and "SubClassOf:" (Manchester
    frame syntax) is accepted too.

    Raises ValueError if the format is not recognised.
    """
    match = re.match(r'^(.+?)\s+SubClassOf:?\s+(.+)$', s.strip(), re.DOTALL | re.IGNORECASE)
    if not match:
        raise ValueError(f"Cannot parse GCI (expected 'C SubClassOf D'): {s!r}")
    lhs = parse_manchester_concept(match.group(1).strip())
    rhs = parse_manchester_concept(match.group(2).strip())
    return GCI(lhs=lhs, rhs=rhs)


# Characters allowed inside concept and role names.
_NAME_CHAR = r"[\w:.\-]"

# A concept or role name: word characters, with ':', '.' or '-' inside but not at
# either end (prefixed names such as ex:hasPart, hyphenated ones such as has-part;
# "B." is the name B and a full stop).
NAME_PATTERN = rf"\w(?:{_NAME_CHAR}*\w)?"


def _strip_outer_parens(text: str) -> str:
    """Strip matching parentheses enclosing all of *text*; raises ValueError if unmatched."""
    text = text.strip()
    while text.startswith("(") and text.endswith(")") and _matching_paren(text, 0) == len(text) - 1:
        text = text[1:-1].strip()
    return text


def parse_manchester_concept(s: str) -> ELConcept:
    """
    Parse a Manchester syntax EL concept expression into an ELConcept.

    Supports:
      owl:Thing
      A
      A and B
      r some C
      A and (r some C)
      (A and B) and (r some (C and D))
    """
    s = s.strip()
    if s.lower() == "owl:thing":
        return ELConcept()

    parts = _split_top_level(s, " and ", ignore_case=True)

    atoms: set[str] = set()
    existentials: set[tuple] = set()

    for part in parts:
        part = _strip_outer_parens(part)

        # A bracketed conjunction, "(A and B) and C" or "(A and (r some C))" (Qwen
        # brackets the whole right-hand side): its conjuncts are the
        # concept's, since conjunction is associative.
        if len(_split_top_level(part, " and ", ignore_case=True)) > 1:
            inner = parse_manchester_concept(part)
            atoms |= inner.atoms
            existentials |= inner.existentials
            continue

        some_match = re.match(rf'^({NAME_PATTERN})\s+some\s+(.+)$', part, re.DOTALL | re.IGNORECASE)
        if some_match:
            role = some_match.group(1)
            filler_str = some_match.group(2).strip()
            existentials.add((role, parse_manchester_concept(filler_str)))
        elif re.match(rf'^{NAME_PATTERN}$', part):
            if part.lower() != "owl:thing":
                atoms.add(part)
        else:
            raise ValueError(f"Cannot parse Manchester concept fragment: {part!r}")

    return ELConcept(atoms=frozenset(atoms), existentials=frozenset(existentials))


def _matching_paren(s: str, open_pos: int) -> int:
    """Return the index of the closing paren matching s[open_pos]=='('."""
    depth = 0
    for i in range(open_pos, len(s)):
        if s[i] == '(':
            depth += 1
        elif s[i] == ')':
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"Unmatched parenthesis in: {s!r}")


# ---------------------------------------------------------------------------
# The learner's own notation (str(GCI)), read back
# ---------------------------------------------------------------------------

def _split_top_level(s: str, sep: str, *, ignore_case: bool = False) -> list[str]:
    """Split *s* on *sep* occurrences outside parentheses."""
    haystack = s.lower() if ignore_case else s
    needle = sep.lower() if ignore_case else sep
    parts, depth, start, i = [], 0, 0, 0
    while i < len(s):
        if s[i] == "(":
            depth += 1
        elif s[i] == ")":
            depth -= 1
        elif depth == 0 and haystack.startswith(needle, i):
            parts.append(s[start:i])
            start = i = i + len(sep)
            continue
        i += 1
    parts.append(s[start:])
    return parts


def parse_dl_concept(s: str) -> ELConcept:
    """The concept written as ``str(ELConcept)`` writes it: "A ⊓ ∃r.(B ⊓ C)", "⊤"."""
    s = s.strip()
    if s == "⊤":
        return ELConcept()
    atoms, existentials = set(), set()
    for part in _split_top_level(s, " ⊓ "):
        part = part.strip()
        m = re.fullmatch(rf"∃({NAME_PATTERN})\.\((.*)\)", part, flags=re.DOTALL)
        if m:
            existentials.add((m.group(1), parse_dl_concept(m.group(2))))
        elif re.fullmatch(NAME_PATTERN, part):
            atoms.add(part)
        else:
            raise ValueError(f"not a concept in the learner's notation: {part!r}")
    return ELConcept(frozenset(atoms), frozenset(existentials))


def parse_dl_gci(s: str) -> GCI:
    """The GCI written as ``str(GCI)`` writes it, e.g. in a run log: "Cat ⊑ ∃eats.(Meat)"."""
    sides = _split_top_level(s.strip(), " ⊑ ")
    if len(sides) != 2:
        raise ValueError(f"not a GCI in the learner's notation: {s!r}")
    return GCI(parse_dl_concept(sides[0]), parse_dl_concept(sides[1]))


# ---------------------------------------------------------------------------
# LLM counterexample response parsing and repair
# ---------------------------------------------------------------------------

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


def _after_think(response: str) -> str:
    """Return the text after the last ``</think>`` tag (all of *response* if absent)."""
    return response.rsplit("</think>", 1)[-1]


def _is_none_reply(response: str) -> bool:
    """Whether *response* is a single-line ``"none"`` reply after any ``</think>``."""
    raw_lines = [ln for ln in _after_think(response).splitlines() if ln.strip()]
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
        for raw in _after_think(response).splitlines()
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
            text = re.sub(rf"(?<!{_NAME_CHAR}){re.escape(role)}\s+(?!some\b)(?=[\w(])",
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
        return re.sub(rf"(?<!{_NAME_CHAR})(?:a|an|the)\s+(?!(?:{keywords})(?!{_NAME_CHAR}))(?=[\w(])",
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
    for base in dict.fromkeys([line, without_brackets(line)]):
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

