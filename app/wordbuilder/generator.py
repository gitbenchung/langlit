"""
WordBuilder-based surface form generator.

Given a root gloss and morphological feature tags (in FST tag format),
this module drives the WordBuilder engine to produce a valid target-language
surface form — effectively automating what a linguist would do manually
in the WordBuilder UI.

Architecture:
    Tags  →  match entries at each lexc layer  →  assemble path  →
    →  apply phonology  →  surface form

Usage:
    from wordbuilder.generator import generate_surface

    result = generate_surface("kneel", ["[Imp]", "[S.2Sg]"])
    print(result["surface_form"])   # "jak'makoj"

    result = generate_surface("confess", ["[Imp]", "[S.2Sg]", "[Comp]"])
    print(result["surface_form"])   # "jamalkuitasauj"

Integration:
    This replaces the ACE generation step in the reverse pipeline.
    Where the pipeline previously did:
        MRS → ACE -e → surface
    It can now do:
        MRS → extract features → generate_surface() → surface
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

from wordbuilder.core import (
    WordBuilder,
    LexiconEntry,
    clean_flags,
    clean_surface,
    parse_flag_ops,
    TAG_RE,
)

try:
    from config import LEXC_GRAMMAR_PATH as DEFAULT_LEXC_PATH
except ImportError:
    DEFAULT_LEXC_PATH = Path("./fst/grammar.lexc")

log = logging.getLogger(__name__)

# ── VerbInflection dispatch mapping ──────────────────────────────────
# Maps a frozenset of "dispatch tags" to the VerbInflection entry's
# tag line.  The entry in VerbInflection whose tags match determines
# which prefix paradigm lexicon we enter.

_VI_DISPATCH = {
    # tag tuple → VerbInflection entry tags (as they appear in lexc)
    frozenset(["[Intr]", "[Ind]", "[M]"]): {"[Intr]", "[Ind]", "[M]"},
    frozenset(["[Trns]", "[Ind]", "[M]"]): {"[Trns]", "[Ind]", "[M]"},
    frozenset(["[PAST]", "[Inter]", "[M]"]): {"[PAST]", "[Inter]", "[M]"},
    frozenset(["[Irr]"]): {"[Irr]"},
    frozenset(["[NM]"]): {"[NM]"},
    frozenset(["[Rflx]"]): {"[Rflx]"},
    frozenset(["[Imp]"]): {"[Imp]"},
}

# All dispatch tags (used to separate dispatch tags from paradigm tags)
_ALL_DISPATCH_TAGS = {"[Intr]", "[Ind]", "[Trns]", "[M]", "[PAST]",
                      "[Irr]", "[NM]", "[Rflx]", "[Imp]", "[Inter]"}

# Post-root suffix tags and which VPostRoot layer they live in
_POSTROOT_SUFFIX_TAGS = {
    # Layer 1: VPostRoot_1
    "[Caus]": 1, "[Comp]": 1, "[Dur]": 1, "[Pret]": 1,
    "[UNK]": 1, "[Pej]": 1,
    # Layer 2: VPostRoot_2
    "[Intns]": 2, "[Iter]": 2, "[Iter2]": 2, "[Rev]": 2,
    # Also S.2Pl and O.2Pl can appear in layer 2
    # Layer 3: VPostRoot_3
    "[Des]": 3,
    # Layer 4: VPostRoot_4
    "[Neg]": 4,
    # Layer 5: VPostRoot_5
    "[Dub]": 5,
    # Layer 6: VPostRoot_6  (tense markers as suffixes)
    "[FUT]": 6,
    "[PAST]": 6,  # ACyam past-tense marker for interrogative questions
    # Layer 7: VPostRoot_7
    "[aux]": 7,
    # Layer 8: VPostRoot_8
    "[Perf]": 8, "[Caus2]": 8,
    # Layer 9: VPostRoot_9
    "[Inter]": 9,  # Interrogative particle "e" at end of question
}


def _entry_tags(entry: LexiconEntry) -> set[str]:
    """Extract the set of FST tags from a lexc entry."""
    return set(entry.tags)


def _entry_has_all_tags(entry: LexiconEntry, required: set[str]) -> bool:
    """Check if entry has ALL of the required tags."""
    return required.issubset(_entry_tags(entry))


def _entry_has_any_tag(entry: LexiconEntry, tags: set[str]) -> bool:
    """Check if entry has ANY of the given tags."""
    return bool(_entry_tags(entry) & tags)


def _is_passthrough(entry: LexiconEntry) -> bool:
    """Check if this is a pass-through (no tags, continues to next layer)."""
    return entry.passthrough or (not entry.tags and not entry.lex_form)


def _has_unk_surface(entry: LexiconEntry) -> bool:
    """Check if entry has 'UNK-' as surface (unattested form)."""
    surf = clean_flags(entry.surface_form or "")
    return "UNK-" in surf or "UNK" == surf.strip()


def _fuzzy_find_root(
    wb: WordBuilder,
    query: str,
    target_lexicons: list[str],
    plural: bool = False,
) -> Optional[tuple[str, int]]:
    """Fuzzy-match a root gloss against lexc entries.

    Scoring (higher = better match):
      3 — query is a substring of the lex_form (e.g. "able" in "unable")
      2 — query word appears in the entry comment (e.g. "able" in "to be unable")
      1 — query is a prefix/suffix of the lex_form

    Returns the best (lexicon_name, entry_idx) or None.
    """
    query_lower = query.lower()
    candidates: list[tuple[int, str, int]] = []  # (score, lex_name, idx)

    for lex_name in target_lexicons + ["OtherWords"]:
        if lex_name not in wb.lexicons:
            continue
        for idx, entry in enumerate(wb.lexicons[lex_name]):
            lex_form = clean_flags(entry.lex_form or "").strip().lower()
            if not lex_form or lex_form == "0":
                continue

            score = 0

            # Substring of lex_form: "able" in "unable"
            if query_lower in lex_form and query_lower != lex_form:
                score = max(score, 3)

            # Comment word match: "able" in "to be unable"
            comment = (entry.comment or "").lower()
            if comment:
                # Tokenize comment, check for query as a word or substring
                comment_words = re.findall(r'[a-z]+', comment)
                if query_lower in comment_words:
                    score = max(score, 2)
                elif any(query_lower in w for w in comment_words):
                    score = max(score, 1)

            if score > 0:
                # Check plural compatibility
                flags = parse_flag_ops(entry.raw)
                has_plural_flag = any(f.feat == "PLURAL" for f in flags)
                if has_plural_flag:
                    is_plural_entry = any(
                        f.feat == "PLURAL" and f.val == "TRUE" and f.kind == "P"
                        for f in flags
                    )
                    if is_plural_entry != plural:
                        continue
                candidates.append((score, lex_name, idx))

    if not candidates:
        return None

    # Return highest-scoring match.  Break ties by preferring V_a_stem
    # over V_stem — a-stem roots are the canonical form for paradigms
    # that add the a- epenthetic prefix (past-question, etc.).
    candidates.sort(key=lambda x: (-x[0], 0 if x[1] == "V_a_stem" else 1))
    best = candidates[0]
    return (best[1], best[2])


def _find_root_entry(
    wb: WordBuilder,
    root_gloss: str,
    prefer_a_stem: bool = False,
    plural: bool = False,
) -> Optional[tuple[str, int]]:
    """Find a verb root entry by English gloss.

    Returns (lexicon_name, entry_idx) or None.
    Searches V_stem/V_a_stem first, then falls back to OtherWords
    (nouns/adjectives that can be verbalized via the Vroot path).
    """
    # Determine target lexicons
    target_lexicons = ["V_a_stem", "V_stem"] if prefer_a_stem else ["V_stem", "V_a_stem"]

    for lex_name in target_lexicons:
        if lex_name not in wb.lexicons:
            continue
        for idx, entry in enumerate(wb.lexicons[lex_name]):
            lex_form = clean_flags(entry.lex_form or "").strip()
            if lex_form.lower() == root_gloss.lower():
                # Check plural flag compatibility
                flags = parse_flag_ops(entry.raw)
                has_plural_flag = any(f.feat == "PLURAL" for f in flags)
                if has_plural_flag:
                    is_plural_entry = any(
                        f.feat == "PLURAL" and f.val == "TRUE" and f.kind == "P"
                        for f in flags
                    )
                    if is_plural_entry == plural:
                        return (lex_name, idx)
                elif not plural:
                    # No plural flag and we don't want plural
                    return (lex_name, idx)

    # Fallback: try without plural constraint
    for lex_name in target_lexicons:
        if lex_name not in wb.lexicons:
            continue
        for idx, entry in enumerate(wb.lexicons[lex_name]):
            lex_form = clean_flags(entry.lex_form or "").strip()
            if lex_form.lower() == root_gloss.lower():
                return (lex_name, idx)

    # Fallback: search OtherWords (nouns/adjectives used as verb roots)
    if "OtherWords" in wb.lexicons:
        for idx, entry in enumerate(wb.lexicons["OtherWords"]):
            lex_form = clean_flags(entry.lex_form or "").strip()
            if lex_form.lower() == root_gloss.lower():
                return ("OtherWords", idx)

    # ── Fuzzy fallback: search by comment text and substring ──────
    # When exact gloss match fails, try matching the query against
    # the comment/gloss text of lexc entries.  This handles cases
    # like "able" matching "unable: ! to be unable".
    match = _fuzzy_find_root(wb, root_gloss, target_lexicons, plural)
    if match:
        log.info("Fuzzy root match: %r → %s[%d]", root_gloss, match[0], match[1])
    return match


def _find_vroot_entry(
    wb: WordBuilder,
    root_lex: str,
    is_nm: bool,
    is_a_stem: bool,
    prefer_space: bool = False,
) -> Optional[tuple[str, int]]:
    """Find the Vroot entry that continues to the given root lexicon.

    The Vroot lexicon dispatches based on:
    - Matrix (@R.NMTYPE.NONE@) vs non-matrix (@R.NMTYPE.PA@ + [Subord])
    - A-stem ([a]) vs non-A-stem
    - Spaced (_ST) vs non-spaced (ST) variants
    """
    if "Vroot" not in wb.lexicons:
        return None

    # Some lexc layouts route Vroot through thin intermediate lexicons
    # (e.g. V_pref → V_stem, V_a_pref → V_a_stem) for optional prefixes.
    # Build a set of acceptable continuation classes for root_lex.
    _PREFIX_CHAINS = {"V_stem": "V_pref", "V_a_stem": "V_a_pref"}
    accept_conts = {root_lex}
    if root_lex in _PREFIX_CHAINS:
        accept_conts.add(_PREFIX_CHAINS[root_lex])

    candidates = []
    for idx, entry in enumerate(wb.lexicons["Vroot"]):
        if entry.continuation not in accept_conts:
            continue

        flags = parse_flag_ops(entry.raw)
        requires_pa = any(f.feat == "NMTYPE" and f.val == "PA" and f.kind == "R" for f in flags)
        requires_none = any(f.feat == "NMTYPE" and f.val == "NONE" and f.kind == "R" for f in flags)
        has_a_tag = "[a]" in entry.tags
        has_subord_tag = "[Subord]" in entry.tags

        surf = clean_flags(entry.surface_form or "")
        has_space = "_" in surf

        # Match NM/matrix
        if is_nm and not (requires_pa or has_subord_tag):
            continue
        if not is_nm and requires_pa:
            continue

        # Match a-stem
        if is_a_stem and not has_a_tag:
            continue
        if not is_a_stem and has_a_tag:
            continue

        # Score for preference
        space_match = (has_space == prefer_space)
        candidates.append((idx, space_match, requires_none, requires_pa))

    if not candidates:
        # Relax constraints and try again
        for idx, entry in enumerate(wb.lexicons["Vroot"]):
            if entry.continuation not in accept_conts:
                continue
            candidates.append((idx, False, False, False))

    if not candidates:
        return None

    # Prefer: space preference match, then first found
    candidates.sort(key=lambda x: (not x[1], x[0]))
    return ("Vroot", candidates[0][0])


def _find_paradigm_entry(
    wb: WordBuilder,
    paradigm_lex: str,
    subject_tag: Optional[str],
    object_tag: Optional[str],
    tense_tag: Optional[str],
    root_starts_ejective: bool = False,
) -> Optional[tuple[str, int]]:
    """Find the prefix paradigm entry matching subject/object/tense tags.

    Paradigm entries look like:
      [PRES][S.2Sg]+:jaBV  Vroot ;
      [S.1Sg][O.3Sg]+:na   Vroot ;
    """
    if paradigm_lex not in wb.lexicons:
        return None

    required_tags = set()
    if tense_tag:
        required_tags.add(tense_tag)
    if subject_tag:
        required_tags.add(subject_tag)
    if object_tag:
        required_tags.add(object_tag)

    if not required_tags:
        return None

    best = None
    best_score = -1

    # In the Irrealis paradigm, prefer simple forms (e.g. `mi`) over
    # context-dependent allomorphs (e.g. `mayBC` → mai/may) when both
    # match equally — but ONLY when the following root starts with an
    # ejective consonant (e.g. `p'akenmam`).  When the root starts with a
    # plain consonant, `mayBC` resolves correctly via phonology (e.g.
    # `mayBC + pewal` → `maipewal`), so no bonus is applied.
    # Gold evidence: `mip'akenmam` (ejective root → `mi`),
    #               `maipewal`   (plain root  → `mayBC→mai`).
    _irr_clean_bonus = (paradigm_lex == "Irrealis") and root_starts_ejective
    _PHON_RE = re.compile(r'(BC|BV|AC|AV)\b')

    for idx, entry in enumerate(wb.lexicons[paradigm_lex]):
        if _has_unk_surface(entry):
            continue

        entry_tags = _entry_tags(entry)
        # All required tags must be present
        if not required_tags.issubset(entry_tags):
            continue

        # Score: prefer exact match (fewer extra tags is better)
        extra = len(entry_tags - required_tags)
        score = len(required_tags) * 10 - extra

        # Irrealis-specific: bonus for forms without phonological markers
        if _irr_clean_bonus:
            surf = clean_flags(entry.surface_form or "")
            if not _PHON_RE.search(surf):
                score += 1

        if score > best_score:
            best_score = score
            best = idx

    if best is not None:
        return (paradigm_lex, best)
    return None


def _find_vi_entry(
    wb: WordBuilder,
    dispatch_tags: set[str],
    is_nm: bool,
) -> Optional[tuple[str, int]]:
    """Find the VerbInflection entry matching the dispatch tags."""
    if "VerbInflection" not in wb.lexicons:
        return None

    candidates = []
    for idx, entry in enumerate(wb.lexicons["VerbInflection"]):
        entry_tags = _entry_tags(entry)
        if dispatch_tags.issubset(entry_tags) and entry_tags.issubset(dispatch_tags):
            flags = parse_flag_ops(entry.raw)
            has_pa = any(f.feat == "NMTYPE" and f.val == "PA" and f.kind == "P" for f in flags)
            candidates.append((idx, has_pa))

    if not candidates:
        # Relaxed: just check superset
        for idx, entry in enumerate(wb.lexicons["VerbInflection"]):
            entry_tags = _entry_tags(entry)
            if dispatch_tags.issubset(entry_tags):
                flags = parse_flag_ops(entry.raw)
                has_pa = any(f.feat == "NMTYPE" and f.val == "PA" and f.kind == "P" for f in flags)
                candidates.append((idx, has_pa))

    if not candidates:
        return None

    # For NM verbs, prefer entry with @P.NMTYPE.PA@ flag
    if is_nm:
        pa_entries = [c for c in candidates if c[1]]
        if pa_entries:
            return ("VerbInflection", pa_entries[0][0])

    # Return first match (non-PA preferred for matrix verbs)
    return ("VerbInflection", candidates[0][0])


def _find_v_entry(
    wb: WordBuilder,
    tags: set[str],
    plural: bool,
) -> Optional[tuple[str, int]]:
    """Find the V lexicon entry (post-root, handles plural + postroot flags).

    The V lexicon typically has entries like:
      @D.PLURAL.TRUE@@R.POSTROOT.SIMPLE@+:...  VPostRoot ;  (singular)
      @D.PLURAL.FALSE@@R.POSTROOT.SIMPLE@[pl]+:...PL  VPostRoot ;  (plural)
    """
    if "V" not in wb.lexicons:
        return None

    # Check for special postroot patterns (S.2Pl, S_1S_O_2Pl)
    has_s2pl_postroot = "[S.2Pl]" in tags
    has_o2pl_postroot = "[O.2Pl]" in tags and "[S.1Sg]" in tags

    for idx, entry in enumerate(wb.lexicons["V"]):
        flags = parse_flag_ops(entry.raw)

        # Check plural compatibility
        disallows_plural_true = any(f.feat == "PLURAL" and f.val == "TRUE" and f.kind == "D" for f in flags)
        disallows_plural_false = any(f.feat == "PLURAL" and f.val == "FALSE" and f.kind == "D" for f in flags)

        if plural and disallows_plural_true:
            continue
        if not plural and disallows_plural_false:
            continue

        # Check postroot flag
        requires_simple = any(f.feat == "POSTROOT" and f.val == "SIMPLE" and f.kind == "R" for f in flags)
        requires_s2pl = any(f.feat == "POSTROOT" and f.val == "S_2Pl" and f.kind == "R" for f in flags)
        requires_s1_o2pl = any(f.feat == "POSTROOT" and f.val == "S_1S_O_2Pl" and f.kind == "R" for f in flags)

        if requires_s2pl and not has_s2pl_postroot:
            continue
        if requires_s1_o2pl and not has_o2pl_postroot:
            continue
        if requires_simple and (has_s2pl_postroot or has_o2pl_postroot):
            continue

        return ("V", idx)

    # Fallback: first non-UNK entry
    for idx, entry in enumerate(wb.lexicons["V"]):
        if not _has_unk_surface(entry):
            return ("V", idx)

    return None


def _find_suffix_entry(
    wb: WordBuilder,
    layer_lex: str,
    target_tag: str,
    prefer_no_space: bool = True,
    is_nm: bool = False,
) -> Optional[tuple[str, int]]:
    """Find a suffix entry by tag in a VPostRoot layer.

    Returns entry that has the target tag.  Prefers non-spaced variants.
    When *is_nm* is True, prefers entries gated by @R.NM.TRUE@ (e.g. 'san'
    for [FUT] in NM context) over ungated ones (e.g. 'kam' for matrix FUT).
    """
    if layer_lex not in wb.lexicons:
        return None

    candidates = []
    for idx, entry in enumerate(wb.lexicons[layer_lex]):
        if target_tag in entry.tags:
            surf = clean_flags(entry.surface_form or "")
            has_space = "_" in surf and surf.index("_") == 0
            # Check if this entry requires the NM flag (@R.NM.TRUE@)
            nm_gated = any(
                op.kind == "R" and op.feat == "NM" and op.val == "TRUE"
                for op in entry.flag_ops
            )
            candidates.append((idx, has_space, nm_gated))

    if not candidates:
        return None

    # Primary sort: prefer NM-gated when is_nm=True, non-gated otherwise.
    # Secondary: space preference. Tertiary: entry index (stable order).
    if prefer_no_space:
        candidates.sort(key=lambda x: (x[2] != is_nm, x[1], x[0]))
    else:
        candidates.sort(key=lambda x: (x[2] != is_nm, not x[1], x[0]))

    return (layer_lex, candidates[0][0])


def _find_passthrough(
    wb: WordBuilder,
    layer_lex: str,
) -> Optional[tuple[str, int]]:
    """Find the pass-through / 'complete' / 'continue' entry in a layer.

    Most VPostRoot layers have entries like:
        # ;                   (complete — word ends here)
                VPostRoot_N ; (continue — no morpheme added, go to next layer)
    We want the 'continue' one (the pass-through to the next layer).
    """
    if layer_lex not in wb.lexicons:
        return None

    # Prefer pass-through to next layer (not #/end)
    for idx, entry in enumerate(wb.lexicons[layer_lex]):
        if entry.passthrough and entry.continuation != "#":
            return (layer_lex, idx)

    # Fallback: any pass-through
    for idx, entry in enumerate(wb.lexicons[layer_lex]):
        if entry.passthrough:
            return (layer_lex, idx)

    return None


# ── Tag classification helpers ───────────────────────────────────────

_SUBJECT_TAGS = {"[S.1Sg]", "[S.2Sg]", "[S.3Sg]", "[S.1Pl]", "[S.2Pl]", "[S.3Pl]"}
_OBJECT_TAGS = {"[O.1Sg]", "[O.2Sg]", "[O.3Sg]", "[O.1Pl]", "[O.2Pl]", "[O.3Pl]"}
_TENSE_TAGS = {"[PRES]", "[PAST]", "[FUT]"}


def _classify_tags(tags: list[str]) -> dict:
    """Classify a flat tag list into semantic groups.

    Returns dict with keys:
        dispatch_tags: set — tags for VerbInflection (e.g. {[Intr],[Ind],[M]})
        subject: str|None — subject agreement tag
        object: str|None — object agreement tag
        tense_prefix: str|None — tense tag in prefix position ([PRES])
        suffix_tags: list — ordered suffix tags for post-root layers
        a_stem: bool — whether [a] tag is present
        plural: bool — whether [pl] tag is present
        is_nm: bool — whether [NM] tag is present
        has_subord: bool — whether [Subord] tag is present (NM PA-subordinator path)
        tense_suffix: str|None — tense tag in suffix position ([PAST],[FUT])
        inter_suffix: bool — whether [Inter] is a suffix (question particle at end)
    """
    tag_set = set(tags)

    # Dispatch tags
    dispatch = tag_set & _ALL_DISPATCH_TAGS

    # Subject / object
    subject = None
    for t in tags:
        if t in _SUBJECT_TAGS:
            subject = t
            break
    obj = None
    for t in tags:
        if t in _OBJECT_TAGS:
            obj = t
            break

    # A-stem
    a_stem = "[a]" in tag_set

    # Plural
    plural = "[pl]" in tag_set

    # NM
    is_nm = "[NM]" in tag_set

    # Subordinator (NM PA path)
    has_subord = "[Subord]" in tag_set

    # Determine which tense tags go in prefix vs suffix position
    # For Intransitive Indicative: tense is in the prefix paradigm ([PRES])
    # For PastMainInterrogative: [PAST] is dispatch + prefix, no separate tense prefix
    # For suffix position: [PAST] and [FUT] in post-root (VPostRoot_6)
    tense_prefix = None
    tense_suffix = None

    is_intr_ind = dispatch >= {"[Intr]", "[Ind]"}
    is_past_inter = dispatch >= {"[PAST]", "[Inter]"}

    if is_intr_ind:
        # Tense goes in prefix position
        for t in tags:
            if t in _TENSE_TAGS:
                tense_prefix = t
                break
    elif is_past_inter:
        # [PAST] is part of dispatch; also goes in suffix position
        # (layer 6: ACyam past-tense marker for questions)
        tense_suffix = "[PAST]"
    else:
        # Other types: tense goes in suffix position
        if "[PAST]" in tag_set:
            tense_suffix = "[PAST]"
        elif "[FUT]" in tag_set:
            tense_suffix = "[FUT]"

    # Suffix tags: ordered by layer
    suffix_tags = []
    for t in tags:
        if t in _POSTROOT_SUFFIX_TAGS:
            # Don't duplicate tense if it's in prefix position
            if t in _TENSE_TAGS and t == tense_prefix:
                continue
            suffix_tags.append(t)

    # Add tense suffix if determined
    if tense_suffix and tense_suffix not in suffix_tags:
        suffix_tags.append(tense_suffix)

    # [Inter] as suffix (question particle "e" at end).
    # For [PAST][Inter][M] interrogatives, [Inter] is both a dispatch tag
    # AND a suffix tag (the final 'e' particle in VPostRoot_9).
    inter_suffix = "[Inter]" in tag_set

    # Sort suffix tags by their layer order
    suffix_tags.sort(key=lambda t: _POSTROOT_SUFFIX_TAGS.get(t, 99))

    return {
        "dispatch_tags": dispatch,
        "subject": subject,
        "object": obj,
        "tense_prefix": tense_prefix,
        "tense_suffix": tense_suffix,
        "suffix_tags": suffix_tags,
        "a_stem": a_stem,
        "plural": plural,
        "is_nm": is_nm,
        "has_subord": has_subord,
        "inter_suffix": inter_suffix,
    }


# ── Deep-form string builder (upper tape of the generation FST) ────

# Maps dispatch tag sets to their canonical VerbInflection upper-tape prefix.
# Order must match the lexc entry exactly (e.g. "[Intr][Ind][M]" not "[M][Ind][Intr]").
_VI_UPPER_TAPE = {
    frozenset(["[Intr]", "[Ind]", "[M]"]): "[Intr][Ind][M]",
    frozenset(["[Trns]", "[Ind]", "[M]"]): "[Trns][Ind][M]",
    frozenset(["[PAST]", "[Inter]", "[M]"]): "[PAST][Inter][M]",
    frozenset(["[Irr]"]): "[Irr]",
    frozenset(["[NM]"]): "[NM]",
    frozenset(["[Rflx]"]): "[Rflx]",
    frozenset(["[Imp]"]): "[Imp]",
}


def _build_deep_form(root_gloss: str, classified: dict) -> str:
    """Build the upper-tape string for the generation (down) FST.

    Given the output of ``_classify_tags()``, assembles the deep form
    that the FST expects, e.g.::

        [Intr][Ind][M][PRES][S.3Sg]+eat+_[Comp]+

    The format is::

        {VerbInflection dispatch}{paradigm tags}+{root gloss}+{suffix tags}

    Where suffix tags include the leading ``_`` and trailing ``+`` that
    appear on the upper tape of the lexc VPostRoot entries.
    """
    # ── 1. VerbInflection dispatch prefix ──
    # Use _determine_vi_type to find the ACTUAL matched dispatch set,
    # not the raw dispatch which may include tags that are also suffixes
    # (e.g. [PAST] can be both a dispatch tag in [PAST][Inter][M] AND
    # a suffix tag in VPostRoot_6).
    dispatch = classified["dispatch_tags"]
    vi_match = _determine_vi_type(dispatch)
    if vi_match:
        vi_prefix = _VI_UPPER_TAPE.get(frozenset(vi_match), "")
    else:
        vi_prefix = ""

    # ── 2. Paradigm tags (tense prefix + subject + object) ──
    paradigm_parts = []
    if classified["tense_prefix"]:
        paradigm_parts.append(classified["tense_prefix"])
    if classified["subject"]:
        paradigm_parts.append(classified["subject"])
    if classified["object"]:
        paradigm_parts.append(classified["object"])
    paradigm_str = "".join(paradigm_parts)

    # ── 3. Subordinator (NM PA path) ──
    # In the lexc, the NM+PA path places [Subord] (and optionally [a])
    # on the upper tape at Vroot, between the subject-prefix and the root:
    #   @R.NMTYPE.PA@[Subord]+:@R.NMTYPE.PA@paBV_ST   V_pref
    #   @R.NMTYPE.PA@[Subord][a]+:@R.NMTYPE.PA@pa_ST   V_a_pref
    # When has_subord is True, we insert [Subord] (+ optional [a]) after
    # the '+' morpheme boundary that triggers the Vroot continuation.
    subord_str = ""
    if classified.get("has_subord", False):
        # Always use [Subord][a]+ — the Python walker routes NM through
        # the Vroot entry @R.NMTYPE.PA@[Subord][a]+:pa_ST (V_a_pref),
        # which produces the uncontracted 'pa' form (e.g. napaham).
        # The bare [Subord]+ path (paBV) would produce contracted forms
        # (e.g. napham) that the Python walker doesn't generate.
        subord_str = "[Subord][a]+"

    # ── 4. Root gloss ──
    root = root_gloss

    # ── 5. Suffix tags (already sorted by layer in _classify_tags) ──
    # Each suffix on the upper tape of the lexc looks like "_[Comp]+"
    # (underscore = morpheme boundary, + = lexc continuation delimiter).
    suffix_parts = []
    for st in classified["suffix_tags"]:
        suffix_parts.append(f"_[{st[1:-1]}]+")  # st is e.g. "[Comp]"

    # Tense suffix (layer 6) — may not be in suffix_tags if _classify_tags
    # handled it separately.
    if classified["tense_suffix"]:
        ts = classified["tense_suffix"]
        tense_key = f"_[{ts[1:-1]}]+"
        if tense_key not in suffix_parts:
            # Insert at the correct layer position (layer 6)
            insert_pos = 0
            for i, sp in enumerate(suffix_parts):
                # Extract tag from "_[TAG]+"
                tag_name = sp[2:-2]  # e.g. "Comp" from "_[Comp]+"
                tag_bracket = f"[{tag_name}]"
                layer = _POSTROOT_SUFFIX_TAGS.get(tag_bracket, 99)
                if layer > 6:
                    break
                insert_pos = i + 1
            suffix_parts.insert(insert_pos, tense_key)

    # [Inter] suffix (layer 9) — may be both dispatch and suffix.
    if classified["inter_suffix"]:
        inter_key = "_[Inter]+"
        if inter_key not in suffix_parts:
            suffix_parts.append(inter_key)

    suffix_str = "".join(suffix_parts)

    # ── Assemble ──
    # Format: {vi_dispatch}{paradigm}+{subord}{root}+{suffixes}
    # The '+' delimiter after root is mandatory (FST morpheme boundary).
    # When subord_str is present, it inserts [Subord]+ (or [Subord][a]+)
    # between the first '+' and the root gloss, matching the Vroot upper tape.
    deep = f"{vi_prefix}{paradigm_str}+{subord_str}{root}+{suffix_str}"

    return deep


# ── FST-based generation (fast path) ────────────────────────────────

def generate_surface_fst(
    root: str,
    tags: list[str],
) -> dict:
    """Generate a surface form using the FST directly (fast path).

    This is the three-tier design's middle tier: accepts unordered tags +
    a root gloss, uses ``_classify_tags()`` to determine ordering, builds
    the upper-tape string, and calls ``generate_via_fst()`` for a single
    C-level ``lookup()`` call.

    Returns the same dict shape as ``generate_surface()`` for API
    compatibility, but without morpheme-level decomposition or debug info.

    Falls back to the Python ``generate_surface()`` when the FST returns
    no results (e.g. root not in lexc, or unsupported tag combination).

    Parameters
    ----------
    root : str
        English gloss of the verb root (e.g. "kneel", "eat").
    tags : list[str]
        FST tags in any order, e.g. ``["[Imp]", "[S.2Sg]", "[Comp]"]``.

    Returns
    -------
    dict with at least:
        surface_form : str
        tag_line : str
        error : str | None
        via : str — ``"fst"`` if fast path succeeded, ``"python"`` if fallback
        deep_form : str — the upper-tape string that was looked up
    """
    from engine.fst.engine import generate_via_fst

    classified = _classify_tags(tags)
    deep = _build_deep_form(root, classified)

    surfaces = generate_via_fst(deep)

    if surfaces:
        return {
            "surface_form": surfaces[0],
            "all_surface_forms": surfaces,
            "tag_line": " ".join(tags),
            "morphemes": [],
            "is_complete": True,
            "error": None,
            "via": "fst",
            "deep_form": deep,
        }

    # Fallback to the full Python generation path.
    result = generate_surface(root, tags)
    result["via"] = "python"
    result["deep_form"] = deep
    return result


# ── Determine VerbInflection type ──────────────────────────────────

def _determine_vi_type(dispatch: set[str]) -> Optional[set[str]]:
    """Map dispatch tags to the matching VerbInflection entry tags."""
    for key_set, vi_tags in _VI_DISPATCH.items():
        if dispatch >= key_set:
            return vi_tags
    return None


# ── Main generation function ─────────────────────────────────────────

def generate_surface(
    root: str,
    tags: list[str],
    *,
    lexc_path: Optional[Path] = None,
    prefer_space: bool = False,
    prefer_space_suffix: Optional[bool] = None,
    spaced_suffix_tags: Optional[set] = None,
    _wb: Optional[WordBuilder] = None,
) -> dict:
    """Generate a surface form from a root gloss + FST tags.

    Parameters
    ----------
    root : str
        English gloss of the verb root (e.g. "kneel", "confess", "pray").
    tags : list[str]
        FST tags in bracket format, e.g. ["[Imp]", "[S.2Sg]", "[Comp]"].
        Order doesn't matter — the function determines the correct
        morpheme ordering from the lexc grammar.
    prefer_space_suffix : bool, optional
        If set, controls space preference for ALL suffix layers (VPostRoot_N)
        independently of the prefix→root boundary (Vroot).  Overridden
        per-tag by *spaced_suffix_tags* when that argument is provided.
    spaced_suffix_tags : set, optional
        Per-tag space control.  When provided, a suffix layer uses a spaced
        morpheme variant iff its tag is in this set — overriding
        *prefer_space_suffix*.  E.g. ``{"[Neg]"}`` spaces `[Neg]` but leaves
        `[Inter]` concatenated (producing ``yajame`` not ``yajam e``).
    lexc_path : Path, optional
        Path to the generation-direction .lexc file.
    prefer_space : bool
        If True, prefer spaced morpheme variants (with `_` separator).
    _wb : WordBuilder, optional
        Pre-initialized WordBuilder (for batch calls — avoids re-parsing lexc).

    Returns
    -------
    dict with keys:
        surface_form : str — the generated surface string
        tag_line : str — morphological tags
        morphemes : list — morpheme details
        is_complete : bool
        error : str|None — error message if generation failed
        debug : dict — internal debug info
    """
    wb = _wb or WordBuilder(lexc_path or DEFAULT_LEXC_PATH)

    # prefer_space_suffix overrides prefer_space for suffix layers only.
    # When not set, suffix layers use the same preference as prefix layers.
    # spaced_suffix_tags provides per-tag overrides (takes precedence).
    _suffix_prefer_space = prefer_space_suffix if prefer_space_suffix is not None else prefer_space

    debug = {"steps": [], "tags_classified": None}

    # ── Classify tags ─────────────────────────────────────────────
    classified = _classify_tags(tags)
    debug["tags_classified"] = classified
    log.debug("Tags classified: %s", classified)

    is_nm = classified["is_nm"]
    a_stem = classified["a_stem"]
    plural = classified["plural"]

    # ── Set template ──────────────────────────────────────────────
    if is_nm:
        wb.set_template("nonmatrix_verb")
    else:
        wb.set_template("matrix_verb")

    # ── Find root entry ───────────────────────────────────────────
    root_entry = _find_root_entry(wb, root, prefer_a_stem=a_stem, plural=plural)
    if root_entry is None:
        return {
            "surface_form": "",
            "tag_line": "",
            "morphemes": [],
            "is_complete": False,
            "error": f"Root not found: '{root}'",
            "debug": debug,
        }

    root_lex, root_idx = root_entry
    is_other_words_root = root_lex == "OtherWords"
    wb.set_root(root_lex, root_idx)
    debug["steps"].append(f"root: {root_lex}[{root_idx}] = {root}")

    # Determine if root is actually in V_a_stem
    actual_a_stem = root_lex == "V_a_stem"

    # Check if the root surface starts with an ejective consonant (e.g. `p'`).
    # Used to condition Irrealis allomorph selection: `mi` before ejectives,
    # `mayBC` (→ `mai`) before plain consonants.
    _root_surf = clean_flags(wb.lexicons[root_lex][root_idx].surface_form or "") \
        if root_lex in wb.lexicons else ""
    _root_starts_ejective = len(_root_surf) >= 2 and _root_surf[1] == "'"

    # ── Determine verb inflection type ────────────────────────────
    vi_match = _determine_vi_type(classified["dispatch_tags"])
    if vi_match is None:
        # Fallback: imperative for simple commands
        if not classified["dispatch_tags"]:
            vi_match = {"[Imp]"}
        else:
            return {
                "surface_form": "",
                "tag_line": "",
                "morphemes": [],
                "is_complete": False,
                "error": f"Cannot determine VerbInflection type from: {classified['dispatch_tags']}",
                "debug": debug,
            }

    # ── Build pre-path (reverse of surface order) ─────────────────
    # Surface order: Root → VerbInflection → Paradigm → Vroot [root]
    # pre_path storage: closest-to-root first = [Vroot, Paradigm, VI, Root]

    pre_path = []

    # 1. Find Vroot entry (connects paradigm to V_stem/V_a_stem or OtherWords)
    vroot_target = root_lex if is_other_words_root else root_lex
    # For OtherWords roots, Vroot continues directly to OtherWords
    # For V_stem roots, Vroot continues to V_pref which passes through to V_stem
    if is_other_words_root:
        # Vroot has entries like @R.NMTYPE.NONE@:... OtherWords ;
        vroot_entry = _find_vroot_entry(
            wb, "OtherWords", is_nm=is_nm, is_a_stem=False,
            prefer_space=prefer_space,
        )
    else:
        vroot_entry = _find_vroot_entry(
            wb, root_lex, is_nm=is_nm, is_a_stem=actual_a_stem,
            prefer_space=prefer_space,
        )
    if vroot_entry is None:
        return {
            "surface_form": "",
            "tag_line": "",
            "morphemes": [],
            "is_complete": False,
            "error": f"No Vroot entry found for {root_lex} (nm={is_nm}, a_stem={actual_a_stem})",
            "debug": debug,
        }
    pre_path.append({"lexicon": vroot_entry[0], "entry_idx": vroot_entry[1]})
    debug["steps"].append(f"vroot: {vroot_entry}")

    # 2. Find paradigm entry (subject/object/tense prefix)
    # First, determine which paradigm lexicon the VI entry points to
    vi_entry = _find_vi_entry(wb, vi_match, is_nm=is_nm)
    if vi_entry is None:
        return {
            "surface_form": "",
            "tag_line": "",
            "morphemes": [],
            "is_complete": False,
            "error": f"No VerbInflection entry for tags: {vi_match}",
            "debug": debug,
        }

    vi_lex_entry = wb.lexicons[vi_entry[0]][vi_entry[1]]
    paradigm_lex = vi_lex_entry.continuation
    debug["steps"].append(f"VI entry → paradigm: {paradigm_lex}")

    # Find paradigm entry by subject/object/tense
    paradigm_entry = _find_paradigm_entry(
        wb, paradigm_lex,
        subject_tag=classified["subject"],
        object_tag=classified["object"],
        tense_tag=classified["tense_prefix"],
        root_starts_ejective=_root_starts_ejective,
    )
    if paradigm_entry is None:
        # Fallback: try without tense (some paradigms don't have tense in prefix)
        paradigm_entry = _find_paradigm_entry(
            wb, paradigm_lex,
            subject_tag=classified["subject"],
            object_tag=classified["object"],
            tense_tag=None,
            root_starts_ejective=_root_starts_ejective,
        )

    if paradigm_entry is None:
        return {
            "surface_form": "",
            "tag_line": "",
            "morphemes": [],
            "is_complete": False,
            "error": (f"No paradigm entry in {paradigm_lex} for "
                      f"subj={classified['subject']}, obj={classified['object']}, "
                      f"tense={classified['tense_prefix']}"),
            "debug": debug,
        }
    pre_path.append({"lexicon": paradigm_entry[0], "entry_idx": paradigm_entry[1]})
    debug["steps"].append(f"paradigm: {paradigm_entry}")

    # 3. VerbInflection dispatch entry
    pre_path.append({"lexicon": vi_entry[0], "entry_idx": vi_entry[1]})
    debug["steps"].append(f"VI: {vi_entry}")

    # Note: Root dispatch entries (e.g. @P.NMTYPE.NONE@@P.POSTROOT.SIMPLE@ VerbInflection ;)
    # are NOT parsed by core.py (no ':' → passthrough check fails on @ characters).
    # They contribute no surface material, only flag diacritics, so we skip them.
    # The flag diacritics they set are handled implicitly by our entry selection logic.

    # Set pre_path on the builder
    wb.state.pre_path = pre_path

    # ── Build post-path (suffix chain) ────────────────────────────
    post_path = []

    # OtherWords roots terminate at OtherWordsEnd (no VPostRoot suffix chain)
    if is_other_words_root:
        if "OtherWordsEnd" in wb.lexicons:
            for idx, entry in enumerate(wb.lexicons["OtherWordsEnd"]):
                # Find the terminal passthrough: +: 0  # ;
                if entry.passthrough and entry.continuation == "#":
                    post_path.append({"lexicon": "OtherWordsEnd", "entry_idx": idx})
                    debug["steps"].append(f"OtherWordsEnd (terminal): ('OtherWordsEnd', {idx})")
                    break
        wb.state.post_path = post_path

        if plural:
            wb.set_plural_infix("ak")

        result = wb.get_current_word()
        result["error"] = None
        result["debug"] = debug
        return result

    # 1. V lexicon entry (plural marker + postroot flags)
    v_entry = _find_v_entry(wb, set(tags), plural=plural)
    if v_entry:
        post_path.append({"lexicon": v_entry[0], "entry_idx": v_entry[1]})
        debug["steps"].append(f"V: {v_entry}")

    # 2. VPostRoot: determine whether to complete or continue to suffix layers
    suffix_tags = classified["suffix_tags"]
    inter_suffix = classified["inter_suffix"]

    # Determine which layers have requested suffixes
    needed_layers: set[int] = set()
    for st in suffix_tags:
        layer = _POSTROOT_SUFFIX_TAGS.get(st)
        if layer:
            needed_layers.add(layer)
    if classified["tense_suffix"] == "[PAST]":
        needed_layers.add(6)
    elif classified["tense_suffix"] == "[FUT]":
        needed_layers.add(6)
    if inter_suffix:
        needed_layers.add(9)

    if not needed_layers:
        # No suffixes needed — complete at VPostRoot
        if "VPostRoot" in wb.lexicons:
            for idx, entry in enumerate(wb.lexicons["VPostRoot"]):
                if entry.passthrough and entry.continuation == "#":
                    post_path.append({"lexicon": "VPostRoot", "entry_idx": idx})
                    debug["steps"].append(f"VPostRoot (complete): ('VPostRoot', {idx})")
                    break
    else:
        # Continue through VPostRoot to suffix layers
        if "VPostRoot" in wb.lexicons:
            for idx, entry in enumerate(wb.lexicons["VPostRoot"]):
                if entry.passthrough and entry.continuation and entry.continuation.startswith("VPostRoot_"):
                    post_path.append({"lexicon": "VPostRoot", "entry_idx": idx})
                    debug["steps"].append(f"VPostRoot (continue): ('VPostRoot', {idx})")
                    break

        max_needed_layer = max(needed_layers) if needed_layers else 0

        # Walk through suffix layers 1-9
        for layer_num in range(1, 10):
            layer_lex = f"VPostRoot_{layer_num}"
            if layer_lex not in wb.lexicons:
                continue

            # Check if any requested suffix belongs to this layer
            layer_suffix = None
            for st in suffix_tags:
                if _POSTROOT_SUFFIX_TAGS.get(st) == layer_num:
                    layer_suffix = st
                    break

            # Special: tense suffix in layer 6
            if layer_num == 6 and classified["tense_suffix"] in ("[PAST]", "[FUT]"):
                layer_suffix = classified["tense_suffix"]

            # Special: [Inter] suffix in layer 9
            if layer_num == 9 and inter_suffix:
                layer_suffix = "[Inter]"

            if layer_suffix:
                # Per-tag spacing: if spaced_suffix_tags is provided, use it;
                # otherwise fall back to the global _suffix_prefer_space flag.
                if spaced_suffix_tags is not None:
                    _tag_prefers_space = layer_suffix in spaced_suffix_tags
                else:
                    _tag_prefers_space = _suffix_prefer_space
                suffix_entry = _find_suffix_entry(
                    wb, layer_lex, layer_suffix,
                    prefer_no_space=not _tag_prefers_space,
                    is_nm=is_nm,
                )
                if suffix_entry:
                    post_path.append({"lexicon": suffix_entry[0], "entry_idx": suffix_entry[1]})
                    debug["steps"].append(f"suffix {layer_lex} [{layer_suffix}]: {suffix_entry}")

                    # If this was the last needed layer, terminate at next available #
                    if layer_num >= max_needed_layer:
                        # The suffix entry continues to the next layer; find # there
                        next_lex = wb.lexicons[suffix_entry[0]][suffix_entry[1]].continuation
                        if next_lex and next_lex in wb.lexicons:
                            for nidx, nentry in enumerate(wb.lexicons[next_lex]):
                                if nentry.passthrough and nentry.continuation == "#":
                                    post_path.append({"lexicon": next_lex, "entry_idx": nidx})
                                    debug["steps"].append(f"{next_lex} (complete): ('{next_lex}', {nidx})")
                                    break
                        break  # done with suffix layers
                else:
                    debug["steps"].append(f"suffix {layer_lex} [{layer_suffix}]: NOT FOUND")
                    log.warning("Suffix entry not found: %s in %s", layer_suffix, layer_lex)
                    # Fall through to pass-through
                    if layer_num < max_needed_layer:
                        pt = _find_passthrough(wb, layer_lex)
                        if pt:
                            post_path.append({"lexicon": pt[0], "entry_idx": pt[1]})
            else:
                if layer_num < max_needed_layer:
                    # Pass through this layer (continue to next)
                    pt = _find_passthrough(wb, layer_lex)
                    if pt:
                        post_path.append({"lexicon": pt[0], "entry_idx": pt[1]})
                else:
                    # No more suffixes needed — complete here
                    for idx, entry in enumerate(wb.lexicons[layer_lex]):
                        if entry.passthrough and entry.continuation == "#":
                            post_path.append({"lexicon": layer_lex, "entry_idx": idx})
                            debug["steps"].append(f"{layer_lex} (complete): ('{layer_lex}', {idx})")
                            break
                    break

    # Set post_path on the builder
    wb.state.post_path = post_path

    # ── Handle plural infix ───────────────────────────────────────
    if plural:
        # The plural infix is encoded in the root entry itself via flag
        # diacritics; the WordBuilder uses set_plural_infix() for the PL
        # placeholder.  We need a default infix.
        wb.set_plural_infix("ak")

    # ── Get result ────────────────────────────────────────────────
    result = wb.get_current_word()
    result["error"] = None
    result["debug"] = debug

    return result


# ── Convenience: generate from HPSG features ────────────────────────

def hpsg_features_to_tags(
    *,
    sf: Optional[str] = None,
    tense: Optional[str] = None,
    mood: Optional[str] = None,
    aspect: Optional[str] = None,
    per: Optional[str] = None,
    num: Optional[str] = None,
    mc: Optional[str] = None,
    transitivity: Optional[str] = None,
    obj_per: Optional[str] = None,
    obj_num: Optional[str] = None,
    neg_past: bool = False,
) -> list[str]:
    """Convert HPSG grammar features to FST tag format.

    When *neg_past* is True the verb uses the negative-past-tense
    paradigm [NM]+[Neg]+[Inter], which appears in WH-questions for
    subordinate (non-INDEX) verbs.
    """
    tags = []

    # ── Negative past paradigm (WH-question subordinate verbs) ────
    if neg_past:
        tags.append("[NM]")
        tags.append("[Neg]")
        tags.append("[Inter]")

        # Subject agreement
        per_map = {"1st": "1", "2nd": "2", "3rd": "3"}
        num_map = {"singular": "Sg", "plural": "Pl"}
        if per and num:
            p = per_map.get(per, per[0])
            n = num_map.get(num, num[:2].title())
            tags.append(f"[S.{p}{n}]")
        # Object agreement
        if obj_per and obj_num:
            p = per_map.get(obj_per, obj_per[0])
            n = num_map.get(obj_num, obj_num[:2].title())
            tags.append(f"[O.{p}{n}]")
        return tags

    # Clause type — but NOT for [Irr] paradigm, which has its own
    # dispatch and should not include [M] or [NM].
    irr = (sf == "ques" and mood == "subjunctive")
    if irr:
        pass  # [Irr] will be added below
    elif mc == "-":
        tags.append("[NM]")
    else:  # mc == "+" or None
        tags.append("[M]")

    # Sentence force → verb inflection type
    # The mapping depends on both SF and MOOD from the MRS:
    #   SF=comm                       → [Imp]      (imperative)
    #   SF=ques + MOOD=subjunctive    → [Irr]      (irrealis interrogative)
    #   SF=ques + MOOD≠subjunctive    → [PAST][Inter][M] (main interrogative)
    #   SF=prop-or-ques / iforce      → [NM] only  (non-matrix subordinate)
    #   SF=prop (declarative)         → [Intr/Trns][Ind]
    if sf == "comm":
        tags.append("[Imp]")
    elif irr:
        # Irrealis paradigm (e.g. "maipewal am e" — remiss)
        tags.append("[Irr]")
        # Irrealis questions get the [Inter] suffix particle (layer 9).
        # The 'e' should be a SEPARATE token (spaced), not suffixed —
        # callers must include "[Inter]" in spaced_suffix_tags.
        tags.append("[Inter]")
    elif sf == "ques":
        # Main interrogative paradigm: [PAST][Inter][M]
        tags.append("[Inter]")
        tags.append("[PAST]")
    elif sf in ("prop-or-ques", "iforce"):
        # Non-matrix (subordinate) — [NM] is already added above via mc="-".
        # Don't add valence/indicative tags; [NM] dispatch is sufficient.
        pass
    elif sf is None and mc == "-":
        # Subordinate clause with no SF — pure [NM]
        pass
    else:
        # Declarative — determine intransitive/transitive
        if transitivity == "transitive":
            tags.append("[Trns]")
            tags.append("[Ind]")
        else:
            tags.append("[Intr]")
            tags.append("[Ind]")

    # Tense (if not already added via question form).
    # For [Irr] + tense=past: the PAST suffix is `ACyam` (→ `am` after consonants,
    # `yam` after vowels via phonology).  Add it here; `generate_surface` picks the
    # right allomorph through `apply_after_consonant_y`.
    if tense and "[PAST]" not in tags:
        if tense == "present":
            tags.append("[PRES]")
        elif tense == "past":
            tags.append("[PAST]")
        elif tense == "future":
            tags.append("[FUT]")

    # Aspect
    if aspect == "aorist":
        tags.append("[Comp]")

    # Mood
    # In this language, NM+[FUT] = subjunctive/irrealis (bridge decodes it as
    # mood=subjunctive).  Reverse: NM+subjunctive → generate [FUT] suffix 'san'.
    # For non-NM, non-Irr verbs: subjunctive → [Neg] suffix (negation).
    if mood == "subjunctive" and "[Irr]" not in tags:
        if "[NM]" in tags:
            # NM + subjunctive: the FST encodes this as NM+[FUT] → surface 'san'
            tags.append("[FUT]")
        else:
            tags.append("[Neg]")

    # Subject agreement
    per_map = {"1st": "1", "2nd": "2", "3rd": "3"}
    num_map = {"singular": "Sg", "plural": "Pl"}
    if per and num:
        p = per_map.get(per, per[0])
        n = num_map.get(num, num[:2].title())
        tags.append(f"[S.{p}{n}]")

    # Object agreement
    if obj_per and obj_num:
        p = per_map.get(obj_per, obj_per[0])
        n = num_map.get(obj_num, obj_num[:2].title())
        tags.append(f"[O.{p}{n}]")

    return tags


def generate_from_hpsg_features(
    root: str,
    *,
    sf: Optional[str] = None,
    tense: Optional[str] = None,
    mood: Optional[str] = None,
    aspect: Optional[str] = None,
    per: Optional[str] = None,
    num: Optional[str] = None,
    mc: Optional[str] = None,
    transitivity: Optional[str] = None,
    obj_per: Optional[str] = None,
    obj_num: Optional[str] = None,
    lexc_path: Optional[Path] = None,
    _wb: Optional[WordBuilder] = None,
) -> dict:
    """Generate surface form from root + HPSG feature names.

    Convenience wrapper that converts HPSG features to FST tags
    and calls generate_surface().
    """
    tags = hpsg_features_to_tags(
        sf=sf, tense=tense, mood=mood, aspect=aspect,
        per=per, num=num, mc=mc, transitivity=transitivity,
        obj_per=obj_per, obj_num=obj_num,
    )
    return generate_surface(root, tags, lexc_path=lexc_path, _wb=_wb)
