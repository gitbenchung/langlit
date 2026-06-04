"""
Morpheme coloring engine for the Wordbuilder.

Assigns colors to morphemes and produces colored HTML for both the
surface-form display and the tag display.

Design principles
-----------------
1. Each morpheme with visible surface text gets a unique color.
2. Morphemes without visible surface inherit the current color.
3. Each active infix (plural, aspect, etc.) gets its own distinct color,
   shared with its triggering tag.
4. Underscores in surfaces represent word boundaries (→ spaces).
5. Tags and surface text from the same morpheme always share color.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

# ---------------------------------------------------------------------------
# Surface cleaning
# ---------------------------------------------------------------------------

_FLAG_RE = re.compile(r"@[^@]+@")
_TAG_RE = re.compile(r"(\[[^\]]+\])")

try:
    from config import SPECIALS_PHON, SPECIALS_INFIX
except ImportError:
    SPECIALS_PHON: set[str] = {"BC", "BV", "AC", "AV", "AP"}
    SPECIALS_INFIX: set[str] = {"PL", "ST"}

_ALL_SPECIALS = sorted(SPECIALS_PHON | SPECIALS_INFIX, key=len, reverse=True)


def clean_surface(s: str) -> str:
    """Remove flags, lexc markers (``|``, ``+``), and phonology/plural
    specials.  Preserves underscores (word boundaries).

    Returns ``""`` for empty / zero (``0``, ``#``) surfaces.
    """
    if not s or s in {"0", "#"}:
        return ""
    out = _FLAG_RE.sub("", s)
    out = out.replace("|", "").replace("+", "")
    for tok in _ALL_SPECIALS:
        out = out.replace(f"{{{tok}}}", "")
        out = out.replace(tok, "")
    out = re.sub(r"\s+", " ", out).strip()
    return out


def _has_visible_text(clean: str) -> bool:
    """True when *clean* contains at least one character besides ``_``."""
    return bool(clean.replace("_", "").strip())


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class MorphemeInput:
    """One morpheme step in the builder path."""

    raw_surface: str          # raw RHS from the lexc entry
    tags: str                 # concatenated tag string, e.g. "[PRES][S_3Sg]"
    is_root: bool = False     # True for the root morpheme


@dataclass
class ColoredSpan:
    """A contiguous span of text sharing one colour."""

    text: str
    color: int  # ≥0 for a morpheme colour; -1 for separator (space)

    def __eq__(self, other):
        if isinstance(other, ColoredSpan):
            return self.text == other.text and self.color == other.color
        return NotImplemented


# ---------------------------------------------------------------------------
# Infix spec — describes one active infix for colorize()
# ---------------------------------------------------------------------------

@dataclass
class InfixSpec:
    """Runtime description of one active infix to insert into the root."""

    text: str                # the infix string, e.g. "ak"
    position: int = -1       # char position in the root's clean surface
    tag_pattern: str = ""    # case-insensitive tag to match, e.g. "[pl]"

    # Populated by colorize() during Phase 1
    _color: int | None = field(default=None, init=False, repr=False)


# ---------------------------------------------------------------------------
# Core algorithm
# ---------------------------------------------------------------------------

def colorize(
    morphemes: list[MorphemeInput],
    *,
    infixes: list[InfixSpec] | None = None,
    plural_infix: str = "",
    plural_position: int = -1,
    apply_phonology_fn: Callable[[str], str] | None = None,
) -> tuple[str, list[ColoredSpan], list[list[tuple[str, int]]]]:
    """Produce a coloured word and coloured tag groups from raw morphemes.

    Parameters
    ----------
    morphemes
        Ordered list of morphemes (prefix → root → suffix).
    infixes
        List of :class:`InfixSpec` objects describing active infixes.
        Each one that has a matching ``tag_pattern`` in the morphemes
        gets its own colour and is inserted into the root at
        ``position``.  ``None`` or ``[]`` means no infixes.
    plural_infix
        **Deprecated** — legacy shorthand.  If ``infixes`` is empty and
        this is non-empty, a single ``InfixSpec`` is created with
        ``tag_pattern="[pl]"``.
    plural_position
        **Deprecated** — used with *plural_infix*.
    apply_phonology_fn
        Optional function ``str → str`` applied to the assembled surface
        string.  ``None`` means identity.

    Returns
    -------
    (plain_word, word_spans, tag_groups)
        *plain_word* – final surface string (spaces, no markers).
        *word_spans* – ``ColoredSpan`` list whose ``.text`` concatenation
        equals *plain_word*.
        *tag_groups* – ``list[list[(tag_str, color_idx)]]``; groups are
        separated by word boundaries and rendered with a space between them.
    """
    if not morphemes:
        return "", [], []

    # ---- Normalize infixes (support legacy params) ----
    active_infixes: list[InfixSpec] = list(infixes or [])
    if not active_infixes and plural_infix:
        active_infixes = [
            InfixSpec(text=plural_infix, position=plural_position, tag_pattern="[pl]")
        ]

    # ---- Phase 1: assign colours and build char→colour map ----
    char_colors: list[tuple[str, int]] = []  # (character, colour)
    tag_groups: list[list[tuple[str, int]]] = [[]]
    color_idx = 0
    current_color = 0
    root_start: int = -1

    for m in morphemes:
        clean = clean_surface(m.raw_surface)
        has_vis = _has_visible_text(clean)
        starts_boundary = clean.startswith("_") if clean else False
        ends_boundary = clean.endswith("_") if clean else False

        # Tag-group word boundaries
        if starts_boundary and tag_groups[-1]:
            tag_groups.append([])

        # Colour assignment
        if has_vis:
            current_color = color_idx
            color_idx += 1

        # Check if this morpheme's tag matches any active infix
        morph_color = current_color
        tag_lower = (m.tags or "").lower()
        for ix in active_infixes:
            if ix.text and ix.tag_pattern and ix.tag_pattern.lower() in tag_lower:
                ix._color = color_idx
                color_idx += 1
                morph_color = ix._color
                break

        # Register tags
        if m.tags:
            tag_groups[-1].append((m.tags, morph_color))

        # Track root start position in char_colors
        if m.is_root:
            root_start = len(char_colors)

        # Append characters
        for ch in clean:
            if ch == "_":
                char_colors.append((" ", -1))
            else:
                char_colors.append((ch, morph_color))

        if ends_boundary and tag_groups[-1]:
            tag_groups.append([])

    # ---- Phase 2: insert infixes into root ----
    for ix in active_infixes:
        if (
            ix.text
            and ix.position >= 0
            and root_start >= 0
            and ix._color is not None
        ):
            insert_at = root_start + ix.position
            infix_chars = [(ch, ix._color) for ch in ix.text]
            char_colors[insert_at:insert_at] = infix_chars
            # Shift root_start for subsequent infixes that follow this one
            root_start += len(ix.text)

    # ---- Phase 2b: strip leading/trailing separators ----
    # Word-boundary morphemes (e.g. Vroot ``_ST``) produce leading/trailing
    # ``(" ", -1)`` entries.  Phonology functions typically ``.strip()`` the
    # assembled string, which removes those spaces from the *output* but not
    # from *char_colors*.  The resulting length mismatch causes the
    # proportional-span fallback to mis-assign colours.  Stripping here
    # keeps char_colors in sync with whatever phonology returns.
    while char_colors and char_colors[0] == (" ", -1):
        char_colors.pop(0)
    while char_colors and char_colors[-1] == (" ", -1):
        char_colors.pop()

    # ---- Phase 3: apply phonology ----
    raw_word = "".join(ch for ch, _ in char_colors)
    if apply_phonology_fn is not None:
        final_word = apply_phonology_fn(raw_word)
    else:
        final_word = raw_word

    # ---- Phase 4: build spans ----
    if final_word == raw_word:
        word_spans = _merge_spans(char_colors)
    else:
        word_spans = _proportional_spans(final_word, char_colors)

    # Clean up empty tag groups
    tag_groups = [g for g in tag_groups if g]

    return final_word, word_spans, tag_groups


# ---------------------------------------------------------------------------
# Span merging
# ---------------------------------------------------------------------------

def _merge_spans(char_colors: list[tuple[str, int]]) -> list[ColoredSpan]:
    """Merge adjacent characters with the same colour into spans."""
    if not char_colors:
        return []
    spans: list[ColoredSpan] = []
    cur_text = char_colors[0][0]
    cur_color = char_colors[0][1]
    for ch, col in char_colors[1:]:
        if col == cur_color:
            cur_text += ch
        else:
            spans.append(ColoredSpan(cur_text, cur_color))
            cur_text = ch
            cur_color = col
    spans.append(ColoredSpan(cur_text, cur_color))
    return spans


def _proportional_spans(
    final_word: str,
    char_colors: list[tuple[str, int]],
) -> list[ColoredSpan]:
    """Proportional fallback when phonology changes the string length."""
    if not char_colors or not final_word:
        return [ColoredSpan(final_word or "", 0)]

    # Group consecutive same-colour chars in the original
    orig_segments: list[tuple[int, int]] = []
    cur_len = 1
    cur_col = char_colors[0][1]
    for _, col in char_colors[1:]:
        if col == cur_col:
            cur_len += 1
        else:
            orig_segments.append((cur_len, cur_col))
            cur_len = 1
            cur_col = col
    orig_segments.append((cur_len, cur_col))

    total_orig = sum(ln for ln, _ in orig_segments)
    total_final = len(final_word)

    spans: list[ColoredSpan] = []
    pos = 0
    for seg_len, col in orig_segments:
        proportion = seg_len / total_orig if total_orig else 1.0
        n = max(1, round(proportion * total_final))
        n = min(n, total_final - pos)
        if n > 0:
            spans.append(ColoredSpan(final_word[pos : pos + n], col))
            pos += n
    if pos < total_final:
        last_col = orig_segments[-1][1] if orig_segments else 0
        spans.append(ColoredSpan(final_word[pos:], last_col))

    return spans


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------

_COLOR_CLASSES = [f"morph-color-{i}" for i in range(10)]


def _css_class(color_idx: int) -> str:
    if color_idx < 0:
        return ""
    return _COLOR_CLASSES[color_idx % 10]


def build_word_html(spans: list[ColoredSpan]) -> str:
    """Turn word spans into an HTML string with colour classes."""
    parts: list[str] = []
    for sp in spans:
        if sp.color < 0:
            parts.append(sp.text)  # space / separator
        else:
            cls = _css_class(sp.color)
            parts.append(f'<span class="{cls}">{sp.text}</span>')
    return "".join(parts) or "\u2014"


def build_tags_html(
    tag_groups: list[list[tuple[str, int]]],
    tag_glosses: dict[str, str] | None = None,
) -> str:
    """Render tag groups as coloured HTML, separated by spaces.

    Individual ``[Tag]`` tokens receive a tooltip (title attribute) when a
    gloss is available in *tag_glosses*.
    """
    glosses = tag_glosses or {}
    group_parts: list[str] = []
    for group in tag_groups:
        html = ""
        for tag_str, color_idx in group:
            cls = _css_class(color_idx)
            # Split compound tags like "[Intr][Ind][M]" into individual tags
            individual = _TAG_RE.findall(tag_str)
            if individual:
                for tag in individual:
                    gloss = glosses.get(tag, "")
                    if gloss:
                        esc = gloss.replace('"', "&quot;").replace("'", "&#39;")
                        html += (
                            f'<span class="{cls} tag-with-tooltip" '
                            f'title="{esc}">{tag}</span>'
                        )
                    else:
                        html += f'<span class="{cls}">{tag}</span>'
            else:
                # Not a [Tag] pattern (e.g. root lex form) – colour it plainly
                html += f'<span class="{cls}">{tag_str}</span>'
        if html:
            group_parts.append(html)
    return " ".join(group_parts) or "Building\u2026"
