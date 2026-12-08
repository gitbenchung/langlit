"""
Lexc Parser — extract lexeme and morphology inventories from a .lexc grammar.

The parser reads a .lexc file and classifies every LEXICON into one of two
categories:

* **Lexeme lexicons** — contain vocabulary entries (roots / stems) whose
  upper-side strings encode a *gloss* before the ``|`` separator
  (e.g. ``eat|hām:hām  V ; ! to eat``).

* **Morphology lexicons** — contain affixes / clitics / functional morphemes
  whose upper-side strings contain bracketed tags
  (e.g. ``[PRES][S_1Sg]|naBV+:naBV  Vroot ;``).

The module is intentionally **language-agnostic**: it works with *any*
lexc file that follows the ``upper:lower  Continuation ;`` format used
across the project's language packs.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

# Data classes live in models/ — re-exported here for backward compat.
from models.dictionary import LexemeEntry, MorphEntry, LexcInventory, compute_fingerprint  # noqa: F401


# ---------------------------------------------------------------------------
# Regex helpers
# ---------------------------------------------------------------------------

_TAG_RE = re.compile(r"\[([^\]]+)\]")
_FLAG_RE = re.compile(r"@[A-Za-z0-9_.+-]+@")
_LEXICON_RE = re.compile(r"^LEXICON\s+(\S+)")


def _strip_flags(s: str) -> str:
    """Remove @...@ flag diacritics."""
    return _FLAG_RE.sub("", s)


def _extract_tags(s: str) -> list[str]:
    """Return list of tag bodies from ``[Tag]`` tokens."""
    return _TAG_RE.findall(s)


def _unique_preserve(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _clean_form(s: str) -> str:
    """Remove flags, +, leading/trailing underscores & whitespace."""
    s = _strip_flags(s)
    s = s.replace("+", "").replace("|", "")
    s = s.strip().strip("_").strip()
    return s


def _strip_specials(s: str, specials: set[str]) -> str:
    """Remove morphophonological marker tokens from a form string.

    These are short uppercase tokens (e.g. ``BC``, ``BV``, ``AC``, ``AV``,
    ``AP``, ``PL``, ``ST``) embedded in the lower-side string of ``.lexc``
    entries so the ``.xfscript`` can identify phonological rule contexts.
    They are internal to the FST and should not appear in user-facing forms.
    """
    if not specials:
        return s
    # Sort longest-first to avoid partial matches
    for token in sorted(specials, key=len, reverse=True):
        s = s.replace(token, "")
    return s.strip()


# ---------------------------------------------------------------------------
# Core parser
# ---------------------------------------------------------------------------

def _classify_lexicon(entries: list[tuple[str, str, str, str]]) -> str:
    """
    Decide whether the lines in a lexicon are lexeme-type or morph-type.

    A line is considered a *lexeme* if the upper side (after stripping flags)
    either:
      (a) contains ``|`` where the left part does NOT start with ``[``
          (e.g. ``give|aj`` in the main lexc), *or*
      (b) is a plain word with no ``[`` tag brackets and no ``+`` morpheme
          boundary — i.e. a bare gloss (e.g. ``give`` in the dediacritized
          downward lexc where ``give:aj``).

    If ≥50 % of non-empty entries look like lexemes, the whole lexicon is
    classified as a *lexeme* lexicon; otherwise *morphology*.
    """
    if not entries:
        return "morphology"

    lexeme_count = 0
    for upper, _lower, _cont, _cmt in entries:
        cleaned = _strip_flags(upper).strip()
        if not cleaned:
            continue

        # Case (a): pipe separator with non-tag left part
        if "|" in cleaned:
            left = cleaned.split("|", 1)[0]
            if not left.lstrip().startswith("["):
                lexeme_count += 1
                continue

        # Case (b): bare word — no tags and no morpheme boundary marker
        if "[" not in cleaned and "+" not in cleaned:
            lexeme_count += 1
            continue

    return "lexeme" if lexeme_count > len(entries) * 0.5 else "morphology"


def _parse_entry_line(line: str):
    """
    Parse a single lexc entry line into (upper, lower, continuation, comment).

    Returns *None* if the line is not an entry (blank, comment-only, etc.).
    """
    stripped = line.strip()
    if not stripped or stripped.startswith("!"):
        return None

    # Extract trailing inline comment
    comment = ""
    # Split on the FIRST '!' that is not inside quotes or brackets
    # Simple approach: last '!' preceded by ';'
    if "!" in stripped:
        # Everything after the first '!' that follows a ';'
        m = re.search(r";\s*!\s*(.*)", stripped)
        if m:
            comment = m.group(1).strip().strip('"').strip()

    # Remove comment portion for parsing the entry
    entry_part = stripped
    if "!" in entry_part:
        entry_part = entry_part[:entry_part.index("!")].strip()

    # Expect: upper:lower  continuation ;
    # or:   upper  continuation ;  (when upper == lower, lexc shorthand)
    # The continuation is followed by ;
    if ";" not in entry_part:
        return None

    before_semi = entry_part[:entry_part.index(";")].strip()
    if not before_semi:
        return None

    # Split into tokens.  The last token is the continuation class.
    # Everything before it is the upper:lower pair.
    parts = before_semi.rsplit(None, 1)
    if len(parts) == 2:
        mapping_str, continuation = parts
    elif len(parts) == 1:
        # A single token before ; is a *continuation-only* transition
        # (empty upper:lower → go straight to the named lexicon).
        # e.g. ``DeicticII ;`` means ε:ε → DeicticII.
        # We skip these — they carry no morphological content.
        return None
    else:
        return None

    # Handle continuation = "#" (end) or actual lexicon name
    if continuation == "#":
        continuation = "#"

    # Split upper:lower
    if ":" in mapping_str:
        upper, lower = mapping_str.split(":", 1)
    else:
        upper = lower = mapping_str

    return (upper.strip(), lower.strip(), continuation.strip(), comment)


def parse_lexc(
    path: str | Path,
    *,
    specials: set[str] | None = None,
) -> LexcInventory:
    """
    Parse a ``.lexc`` file and return a :class:`LexcInventory`.

    Parameters
    ----------
    path : str or Path
        Path to the ``.lexc`` file.
    specials : set of str, optional
        Morphophonological marker tokens (e.g. ``{"BC", "BV", "AC"}``)
        to strip from surface forms.  These are ``.xfscript`` rule-context
        hints that should not appear in user-facing dictionary entries.

    Returns
    -------
    LexcInventory
    """
    import pdb;pdb.set_trace()
    _specials: set[str] = specials or set()
    path = Path(path)
    print(path)
    text = path.read_text(encoding="utf-8")
    print(text)
    lexicons: dict[str, list[tuple[str, str, str, str]]] = {}
    lexicon_order: list[str] = []
    current_lexicon: str | None = None
    in_multichar = False

    for line in text.splitlines():
        stripped = line.strip()

        # Skip Multichar_Symbols section
        if stripped.startswith("Multichar_Symbols"):
            in_multichar = True
            current_lexicon = None
            continue

        m = _LEXICON_RE.match(stripped)
        if m:
            in_multichar = False
            current_lexicon = m.group(1)
            if current_lexicon not in lexicons:
                lexicons[current_lexicon] = []
                lexicon_order.append(current_lexicon)
            continue

        if in_multichar or current_lexicon is None:
            continue

        parsed = _parse_entry_line(line)
        if parsed:
            lexicons[current_lexicon].append(parsed)

    # Classify each lexicon
    lexeme_lexicons: list[str] = []
    morph_lexicons: list[str] = []

    for name in lexicon_order:
        kind = _classify_lexicon(lexicons[name])
        if kind == "lexeme":
            lexeme_lexicons.append(name)
        else:
            morph_lexicons.append(name)

    # Infer deterministic upstream context tags for each continuation lexicon.
    # If all incoming transitions into a lexicon carry [NM], for example, then
    # every entry displayed in that lexicon should be understood as effectively
    # non-matrix even if [NM] is not repeated on each local line.
    inherited_required_by_lexicon: dict[str, list[str]] = {}
    inherited_possible_by_lexicon: dict[str, list[str]] = {}
    incoming_tags: dict[str, list[list[str]]] = {}
    for src_name in lexicon_order:
        for upper, _lower, cont, _comment in lexicons[src_name]:
            if not cont or cont == "#":
                continue
            tags = _extract_tags(_strip_flags(upper))
            incoming_tags.setdefault(cont, []).append(tags)

    for lex_name, tag_lists in incoming_tags.items():
        if not tag_lists:
            continue
        required = set(tag_lists[0])
        possible: set[str] = set(tag_lists[0])
        for tag_list in tag_lists[1:]:
            tag_set = set(tag_list)
            required &= tag_set
            possible |= tag_set
        inherited_required_by_lexicon[lex_name] = _unique_preserve(
            tag for tag in tag_lists[0] if tag in required
        )
        inherited_possible_by_lexicon[lex_name] = _unique_preserve(
            tag for tag_list in tag_lists for tag in tag_list if tag in possible and tag not in required
        )

    # Build entry lists
    lexemes: list[LexemeEntry] = []
    morphology: list[MorphEntry] = []

    for name in lexeme_lexicons:
        for upper, lower, cont, comment in lexicons[name]:
            cleaned_upper = _strip_flags(upper)
            gloss = ""
            tags: list[str] = []
            if "|" in cleaned_upper:
                left, _ = cleaned_upper.split("|", 1)
                # Left side may have tags before the gloss
                tags = _extract_tags(left)
                # Remove tags to get the gloss
                gloss_part = _TAG_RE.sub("", left).replace("+", "").strip()
                gloss = gloss_part
            else:
                # No pipe — upper side is the gloss itself (dediacritized format)
                # or the upper side contains tags (morphology lines shouldn't
                # reach here, but be safe).
                gloss = _TAG_RE.sub("", cleaned_upper).replace("+", "").strip()
                tags = _extract_tags(cleaned_upper)

            form = _strip_specials(_clean_form(lower), _specials)
            if not form or form in ("0",):
                continue

            # Category defaults to the lexicon name.  The Dictionary page
            # (or any other consumer) maps lexicons → display categories
            # via the language-pack ``dictionary.tabs`` config.
            category = name

            lexemes.append(LexemeEntry(
                form=form,
                gloss=gloss,
                definition=comment or gloss,
                lexicon=name,
                category=category,
                tags=tags,
                fingerprint=compute_fingerprint(name, upper, lower, cont),
            ))

    for name in morph_lexicons:
        for upper, lower, cont, comment in lexicons[name]:
            cleaned_upper = _strip_flags(upper)
            tags = _extract_tags(cleaned_upper)
            tag_string = "".join(f"[{t}]" for t in tags)
            form = _strip_specials(_clean_form(lower), _specials)

            if not form and not tags:
                continue  # skip empty transitions

            inherited_tags = inherited_required_by_lexicon.get(name, [])
            possible_tags = inherited_possible_by_lexicon.get(name, [])
            effective_tags = _unique_preserve([*inherited_tags, *tags])
            effective_tag_string = "".join(f"[{t}]" for t in effective_tags)

            morphology.append(MorphEntry(
                form=form if form and form != "0" else "∅",
                tags=tags,
                tag_string=tag_string,
                description=comment,
                lexicon=name,
                continuation=cont,
                inherited_tags=inherited_tags,
                possible_tags=possible_tags,
                effective_tags=effective_tags,
                effective_tag_string=effective_tag_string,
                fingerprint=compute_fingerprint(name, upper, lower, cont),
            ))

    return LexcInventory(
        lexemes=lexemes,
        morphology=morphology,
        lexicon_names=lexicon_order,
        lexeme_lexicons=lexeme_lexicons,
        morphology_lexicons=morph_lexicons,
    )


# ---------------------------------------------------------------------------
# Convenience helpers for grouping
# ---------------------------------------------------------------------------

def group_lexemes_by_category(lexemes: Sequence[LexemeEntry]) -> dict[str, list[LexemeEntry]]:
    """Group lexemes by their high-level category (Verb, Noun, Other)."""
    groups: dict[str, list[LexemeEntry]] = {}
    for e in lexemes:
        groups.setdefault(e.category, []).append(e)
    return groups


def group_lexemes_by_gloss(lexemes: Sequence[LexemeEntry]) -> dict[str, list[LexemeEntry]]:
    """Group lexemes that share the same English gloss."""
    groups: dict[str, list[LexemeEntry]] = {}
    for e in lexemes:
        key = e.gloss.lower().strip() if e.gloss else "(no gloss)"
        groups.setdefault(key, []).append(e)
    return groups


def deduplicate_lexemes(lexemes: Sequence[LexemeEntry]) -> list[LexemeEntry]:
    """
    Remove duplicate entries (same form + gloss), keeping the first occurrence.
    Merges definitions when they differ.
    """
    seen: dict[tuple[str, str], LexemeEntry] = {}
    for e in lexemes:
        key = (e.form, e.gloss.lower())
        if key not in seen:
            seen[key] = e
        else:
            # If the existing definition is shorter, prefer the longer one
            if len(e.definition) > len(seen[key].definition):
                seen[key] = LexemeEntry(
                    form=seen[key].form,
                    gloss=seen[key].gloss,
                    definition=e.definition,
                    lexicon=seen[key].lexicon,
                    category=seen[key].category,
                    tags=seen[key].tags,
                    metadata={**seen[key].metadata, **e.metadata},
                    fingerprint=seen[key].fingerprint,  # keep first fingerprint
                )
    return list(seen.values())


def group_morphology_by_lexicon(morphs: Sequence[MorphEntry]) -> dict[str, list[MorphEntry]]:
    """Group morphology entries by their containing LEXICON name."""
    groups: dict[str, list[MorphEntry]] = {}
    for m in morphs:
        groups.setdefault(m.lexicon, []).append(m)
    return groups
