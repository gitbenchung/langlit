"""
Dictionary data models — pure data structures for lexeme and morphology entries.

These are the canonical representations used by the Dictionary page, the
lexc parser, and (eventually) a persistence layer.  No I/O lives here.

Metadata tags
-------------
Both :class:`LexemeEntry` and :class:`MorphEntry` carry a ``metadata``
dict whose values are lists of strings.  This is designed for
user-defined descriptive tags that render as small badges in the UI:

.. code-block:: python

    entry.metadata = {
        "origin":   ["Nahuatl loanword"],
        "register": ["archaic", "ceremonial"],
        "source":   ["Grammar sketch p.12"],
    }

Each key is a *tag category* (shown as a label) and each value list
contains one or more *tag values* (shown as badges).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any


def compute_fingerprint(
    lexicon: str, upper: str, lower: str, continuation: str,
) -> str:
    """Content-addressable key for a lexc entry.

    The fingerprint is a truncated SHA-256 hex digest (16 chars = 64 bits)
    computed from the four structural fields that define an entry's identity
    in the FST.  The definition / comment is deliberately excluded so that
    editing it in the DB does **not** orphan the overlay row.

    Parameters
    ----------
    lexicon : str
        Containing LEXICON name.
    upper : str
        Upper-side (analysis) string from the lexc line.
    lower : str
        Lower-side (surface) string.
    continuation : str
        Continuation class (or ``"#"``).
    """
    raw = f"{lexicon}\x00{upper}\x00{lower}\x00{continuation}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Lexeme (vocabulary root / stem)
# ---------------------------------------------------------------------------

@dataclass
class LexemeEntry:
    """A single vocabulary item extracted from a lexc lexicon.

    Attributes
    ----------
    form : str
        Surface / citation form (lower-side string from the lexc).
    gloss : str
        English (or gloss-language) gloss extracted from the upper-side.
    definition : str
        Full hint comment (the ``! …`` part of the lexc line).
    lexicon : str
        Name of the containing LEXICON in the lexc grammar.
    category : str
        Defaults to the lexicon name.  The Dictionary page maps this
        to a human-readable tab label via the language pack config.
    tags : list[str]
        Any ``[Tag]`` tokens found on the lexc line.
    metadata : dict[str, list[str]]
        User-defined descriptive tags rendered as badges in the UI.
        Keys are tag categories (e.g. ``"origin"``), values are lists
        of tag values (e.g. ``["Nahuatl loanword"]``).
    fingerprint : str
        Content-addressable key computed by :func:`compute_fingerprint`.
        Empty string until the parser populates it.
    """
    form: str
    gloss: str
    definition: str
    lexicon: str
    category: str
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, list[str]] = field(default_factory=dict)
    fingerprint: str = ""


# ---------------------------------------------------------------------------
# Morphology entry (affix / clitic / functional morpheme)
# ---------------------------------------------------------------------------

@dataclass
class MorphEntry:
    """A single functional morpheme (affix, clitic, particle).

    Attributes
    ----------
    form : str
        Surface form (lower-side, cleaned of flags and ``+``).
    tags : list[str]
        Bracketed tags found on the entry (e.g. ``["PRES", "S_1Sg"]``).
    tag_string : str
        Original tag string reassembled, e.g. ``"[PRES][S_1Sg]"``.
    description : str
        Hint comment from the lexc line.
    lexicon : str
        Containing LEXICON name.
    continuation : str
        The continuation lexicon (or ``"#"`` for word-final).
    inherited_tags : list[str]
        Tags deterministically implied by upstream FST transitions into
        this entry's lexicon, even when not written on this exact line.
    possible_tags : list[str]
        Tags seen on some upstream paths but not deterministically required.
    effective_tags : list[str]
        Local tags plus required inherited tags.  This is the preferred
        feature set for user-facing morphology labels and homograph
        disambiguation.
    effective_tag_string : str
        Bracketed rendering of ``effective_tags``.
    metadata : dict[str, list[str]]
        User-defined descriptive tags (same schema as LexemeEntry).
    fingerprint : str
        Content-addressable key computed by :func:`compute_fingerprint`.
    """
    form: str
    tags: list[str]
    tag_string: str
    description: str
    lexicon: str
    continuation: str
    inherited_tags: list[str] = field(default_factory=list)
    possible_tags: list[str] = field(default_factory=list)
    effective_tags: list[str] = field(default_factory=list)
    effective_tag_string: str = ""
    metadata: dict[str, list[str]] = field(default_factory=dict)
    fingerprint: str = ""


# ---------------------------------------------------------------------------
# Inventory — the full parsed result of a lexc grammar
# ---------------------------------------------------------------------------

@dataclass
class LexcInventory:
    """Complete parsed inventory of a lexc grammar.

    Attributes
    ----------
    lexemes : list[LexemeEntry]
        All vocabulary entries from lexeme-classified lexicons.
    morphology : list[MorphEntry]
        All functional morphemes from morphology-classified lexicons.
    lexicon_names : list[str]
        Every LEXICON name found in the file, in source order.
    lexeme_lexicons : list[str]
        Subset of *lexicon_names* classified as lexeme lexicons.
    morphology_lexicons : list[str]
        Subset classified as morphology lexicons.
    """
    lexemes: list[LexemeEntry]
    morphology: list[MorphEntry]
    lexicon_names: list[str]
    lexeme_lexicons: list[str]
    morphology_lexicons: list[str]
