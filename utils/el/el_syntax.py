"""
EL concepts and GCIs as text: Manchester syntax, learner DL notation, and statement
enumeration.  Pure functions, no model.

LLM counterexample response extraction and heuristic syntax repair live in
``learner/prompts/counterexample_parser.py``.
"""

from __future__ import annotations

import re
from itertools import combinations
from typing import Iterable, Iterator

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


# ---------------------------------------------------------------------------
# Manchester syntax parsing
# ---------------------------------------------------------------------------

# Characters allowed inside concept and role names.
NAME_CHAR = r"[\w:.\-]"

# A concept or role name: word characters, with ':', '.' or '-' inside but not at
# either end (prefixed names such as ex:hasPart, hyphenated ones such as has-part;
# "B." is the name B and a full stop).
NAME_PATTERN = rf"\w(?:{NAME_CHAR}*\w)?"


def strip_outer_parens(text: str, *, strict: bool = True) -> str:
    """Strip matching parentheses enclosing all of *text*: ``"((A))"`` → ``"A"``.

    With *strict=True*, an unmatched opening parenthesis raises ``ValueError``;
    with *strict=False*, unmatched parentheses are left unchanged.
    """
    text = text.strip()
    while text.startswith("(") and text.endswith(")"):
        try:
            if _matching_paren(text, 0) != len(text) - 1:
                break
        except ValueError:
            if strict:
                raise
            break
        text = text[1:-1].strip()
    return text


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
        part = strip_outer_parens(part)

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
