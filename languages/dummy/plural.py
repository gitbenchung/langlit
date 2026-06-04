"""
Infix module template (dummy language).

This is a **template** — copy it into your own language pack and
edit it to implement your language's infix logic.

The module MUST export these generic functions:

    get_valid_positions(stem, infix) -> list[tuple[int, str, str, str]]
    apply_infix(stem, infix, position) -> str
    get_constraint_label(infix) -> str
    strip_brace_token(s) -> str
    contains_special_token(s, token) -> bool

Legacy names (``get_valid_plural_positions``, ``apply_plural_infix``,
``get_plural_constraint_label``) are also accepted.

These are called by the Wordbuilder when building a word that
contains a morpheme whose tag matches an ``infixes[].tag_pattern``
defined in ``language.yaml``.

Quick-start
-----------
1. Copy this file into ``languages/<your_language>/plural.py``
   (or any name — set ``infixes[].module`` in ``language.yaml``).
2. Implement the functions below.
3. In ``language.yaml``, add an infix entry::

       infixes:
         - concept: "Plural"
           tag_pattern: "[pl]"
           surface_tokens: ["PL"]
           allomorphs: [["Si", "si"]]
           module: "plural"

If your language does **not** use infixes, leave this file as-is —
all stubs return sensible no-op values.

See an existing language pack's ``plural.py`` for a full real-world
example with phonologically-conditioned allomorphs.
"""

from __future__ import annotations


def get_valid_positions(stem: str, infix: str) -> list:
    """Return valid positions for inserting an infix into *stem*.

    Each entry is a tuple of:
        (position_index, text_before, text_after, boundary_type)

    Return an empty list if this language doesn't use infixes.
    """
    return []


def apply_infix(stem: str, infix: str, position: int) -> str:
    """Insert *infix* into *stem* at *position* and return the result."""
    return stem


def get_constraint_label(infix: str) -> str:
    """Return a human-readable label for the infix constraint."""
    return ""


def strip_brace_token(s: str) -> str:
    """Remove brace-delimited special tokens like ``{PL}`` from *s*.

    Return the string with all ``{…}`` tokens stripped.
    """
    return ""


def contains_special_token(s: str, token: str) -> bool:
    """Return True if *s* contains the special token ``{<token>}``."""
    return False


# Legacy aliases for backward compatibility
get_valid_plural_positions = get_valid_positions
apply_plural_infix = apply_infix
get_plural_constraint_label = get_constraint_label
