"""
Search engine for corpus queries.

Pure logic — no Streamlit dependency.  The page wraps these functions
with ``@st.cache_data`` for session-level caching.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

try:
    from util import remove_diacritics, remove_punctuation, replace_vowels_with_macrons
except Exception:
    try:
        from app.util import remove_diacritics, remove_punctuation, replace_vowels_with_macrons
    except Exception:
        remove_diacritics = remove_punctuation = replace_vowels_with_macrons = None


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

def normalize_morph(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


# ---------------------------------------------------------------------------
# Non-concatenative allomorph detection
# ---------------------------------------------------------------------------

_TAG_RE = re.compile(r"<([^>]+)>")
_ALLOMORPH_MAX_LEN = 5


def detect_surface_allomorph(
    bare_stem: str,
    surface_span: str,
    sibling_forms: frozenset[str] = frozenset(),
) -> str | None:
    """Detect surface material inserted into or adjacent to a stem.

    Works language-independently: compares the bare stem (analysis-side form
    with ``<tag>`` markers stripped) against surface words.  Returns the
    detected allomorph string, or *None* when the surface realization cannot
    be determined (suppletive forms, pre-fused lexicon entries, etc.).

    *sibling_forms* contains the lowercase morph forms of other morphemes in
    the same interpretation — candidates that match a sibling are rejected
    (they are adjacent morphs, not allomorphs).
    """
    words = surface_span.lower().split()
    stem = bare_stem.lower()
    if not stem or not words:
        return None

    best: str | None = None
    for word in words:
        word = word.strip("()")
        # If the stem IS a complete word, no allomorph is visible.
        if word == stem:
            return None

        # 1. Stem appears verbatim — check for adjacent allomorph
        idx = word.find(stem)
        if idx >= 0:
            after = word[idx + len(stem):]
            if (
                after
                and after.isalpha()
                and len(after) <= _ALLOMORPH_MAX_LEN
                and after not in sibling_forms
                and not any(s.startswith(after) for s in sibling_forms)
            ):
                if best is None or len(after) < len(best):
                    best = after
            continue

        # 2. Stem is split by inserted material (true infixation)
        for split_pos in range(1, len(stem)):
            prefix = stem[:split_pos]
            suffix = stem[split_pos:]
            p_idx = word.find(prefix)
            if p_idx < 0:
                continue
            remainder = word[p_idx + len(prefix):]
            s_idx = remainder.find(suffix)
            if s_idx <= 0:
                continue
            candidate = remainder[:s_idx]
            if (
                candidate.isalpha()
                and 0 < len(candidate) <= _ALLOMORPH_MAX_LEN
            ):
                if best is None or len(candidate) < len(best):
                    best = candidate

    return best


def normalize_tag(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def normalize_token(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def normalize_feature_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def feature_tokens(text: str) -> list[str]:
    text = normalize_feature_text(text)
    if not text:
        return []
    raw = re.findall(r"\[[^\]]+\]|[a-z0-9']+", text)
    tokens: list[str] = []
    for item in raw:
        item = item.strip().lower()
        if not item:
            continue
        if item.startswith("[") and item.endswith("]"):
            inner = item[1:-1].strip()
            if inner:
                tokens.append(f"[{inner}]")
                tokens.extend(p for p in re.split(r"[_+\-/]", inner) if p)
        else:
            tokens.extend(p for p in re.split(r"[_+\-/]", item) if p)
    seen: set[str] = set()
    out: list[str] = []
    for tok in tokens:
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _signature_slug(text: str) -> str:
    toks = feature_tokens(text)
    if not toks:
        return "default"
    keep: list[str] = []
    for tok in toks:
        cleaned = tok.strip("[]")
        if cleaned:
            keep.append(cleaned)
    return "+".join(keep[:6]) if keep else "default"


def _build_signature_key(family: str, form_key: str, subtype: str = "") -> str:
    if subtype:
        return f"{family}::{form_key}::{subtype}"
    return f"{family}::{form_key}"


def build_family_hint_map(rows: list[dict]) -> dict[str, list[dict]]:
    """Group feature hints by normalized form.

    Each row should contain at least:
      - form
      - family
      - features (free-text distinguishing cues, e.g. gloss/definition)
    """
    hints: dict[str, list[dict]] = defaultdict(list)
    for row in rows or []:
        form_key = normalize_morph(str(row.get("form", "") or ""))
        family = str(row.get("family", "") or "").strip()
        if not form_key or not family:
            continue
        subtype = normalize_feature_text(str(row.get("subtype", "") or "")) or _signature_slug(
            str(row.get("features", "") or "")
        )
        label = str(row.get("label", "") or "").strip()
        hint = {
            "family": family,
            "form_key": form_key,
            "subtype": subtype,
            "features": normalize_feature_text(str(row.get("features", "") or "")),
            "tokens": set(feature_tokens(str(row.get("features", "") or ""))),
            "signature_key": _build_signature_key(family, form_key, subtype),
            "label": label,
        }
        if not any(
            existing["family"] == hint["family"]
            and existing.get("subtype") == hint.get("subtype")
            and existing["features"] == hint["features"]
            for existing in hints[form_key]
        ):
            hints[form_key].append(hint)
    return dict(hints)


def choose_morph_family(
    morphologics: str,
    meaning: str,
    family_hints_by_form: Optional[dict[str, list[dict]]] = None,
    *,
    fallback_family: str = "Morphology",
) -> str:
    form_key = normalize_morph(morphologics)
    if not form_key or not family_hints_by_form:
        return fallback_family

    candidates = family_hints_by_form.get(form_key) or []
    if not candidates:
        return fallback_family

    meaning_tokens = set(feature_tokens(meaning))
    if not meaning_tokens:
        return fallback_family

    best_family = fallback_family
    best_score = 0
    for cand in candidates:
        overlap = len(meaning_tokens & set(cand.get("tokens") or set()))
        if overlap > best_score:
            best_score = overlap
            best_family = cand["family"]
    return best_family if best_score > 0 else fallback_family


def build_morph_signature_key(
    morphologics: str,
    meaning: str = "",
    family_hints_by_form: Optional[dict[str, list[dict]]] = None,
    *,
    fallback_family: str = "Morphology",
) -> str:
    form_key = normalize_morph(morphologics)
    if not family_hints_by_form:
        return form_key
    candidates = family_hints_by_form.get(form_key) or []
    if not candidates:
        return _build_signature_key(fallback_family, form_key)

    if len(candidates) == 1:
        return candidates[0].get("signature_key") or _build_signature_key(
            candidates[0].get("family", fallback_family), form_key,
        )

    meaning_tokens = set(feature_tokens(meaning))
    if not meaning_tokens:
        family = choose_morph_family(
            morphologics,
            meaning,
            family_hints_by_form,
            fallback_family=fallback_family,
        )
        return _build_signature_key(family, form_key, "__ambiguous__")

    scored: list[tuple[int, int, dict]] = []
    for cand in candidates:
        cand_tokens = set(cand.get("tokens") or set())
        overlap = len(meaning_tokens & cand_tokens)
        scored.append((overlap, len(cand_tokens), cand))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    best_overlap, _, best_cand = scored[0]
    tied_best = [cand for overlap, _, cand in scored if overlap == best_overlap and overlap > 0]
    if best_overlap > 0 and len(tied_best) == 1:
        return best_cand.get("signature_key") or _build_signature_key(
            best_cand.get("family", fallback_family), form_key, best_cand.get("subtype", ""),
        )

    family = choose_morph_family(
        morphologics,
        meaning,
        family_hints_by_form,
        fallback_family=fallback_family,
    )
    return _build_signature_key(family, form_key, "__ambiguous__")


def split_morph_signature_key(key: str) -> tuple[str, str, str]:
    if "::" not in key:
        return "", key, ""
    parts = key.split("::", 2)
    family = parts[0]
    form_key = parts[1] if len(parts) > 1 else ""
    subtype = parts[2] if len(parts) > 2 else ""
    return family, form_key, subtype


def format_morph_signature_label(key: str, example_form: str = "") -> str:
    family, form_key, subtype = split_morph_signature_key(key)
    display_form = example_form or form_key
    subtype_label = subtype.replace("+", " ") if subtype else ""
    if family and subtype and subtype != "__ambiguous__":
        return f"{display_form} · {family} · {subtype_label}"
    if family and subtype == "__ambiguous__":
        return f"{display_form} · {family} · ambiguous"
    if family:
        return f"{display_form} · {family}"
    return display_form


# ---------------------------------------------------------------------------
# Annotation helpers
# ---------------------------------------------------------------------------

def labeled_annotations(analysis, include_candidates: bool = False):
    """Yield gold annotations; fall back to candidate if *include_candidates*."""
    anns = getattr(analysis, "annotations", []) or []
    gold_anns = []
    cand_ann = None
    for ann in anns:
        labels = getattr(ann, "labels", {}) or {}
        if labels.get("gold"):
            gold_anns.append(ann)
        if labels.get("candidate"):
            cand_ann = ann
    if gold_anns:
        yield from gold_anns
    elif include_candidates and cand_ann is not None:
        yield cand_ann


def count_gold_morphemes(utt) -> int:
    count = 0
    stz = getattr(utt, "stanza", None)
    if not stz:
        return 0
    for analysis in getattr(stz, "analyses", []) or []:
        for ann in getattr(analysis, "annotations", []) or []:
            labels = getattr(ann, "labels", {}) or {}
            if not labels.get("gold"):
                continue
            interp = getattr(ann, "interpretation", None)
            if not interp:
                continue
            try:
                for const in interp.constituents:
                    count += len(const.morphemes)
            except Exception:
                pass
    return count


def summarize_gold_interps(utt):
    stz = getattr(utt, "stanza", None)
    if not stz:
        return "", ""
    stanza_surface = getattr(stz, "surface", "") or ""
    details = []
    for analysis in getattr(stz, "analyses", []) or []:
        for ann in getattr(analysis, "annotations", []) or []:
            labels = getattr(ann, "labels", {}) or {}
            if not labels.get("gold"):
                continue
            interp = getattr(ann, "interpretation", None)
            if not interp:
                continue
            try:
                span_text = " ".join(analysis.observed_span)
            except Exception:
                span_text = ""
            morph_strings = []
            try:
                for const in interp.constituents:
                    for morph in const.morphemes:
                        mtxt = getattr(morph, "morphologics", None)
                        if mtxt:
                            morph_strings.append(mtxt)
            except Exception:
                pass
            seen = set()
            morph_strings = [m for m in morph_strings if not (m in seen or seen.add(m))]
            details.append(
                f"[{analysis.start}-{analysis.end}] "
                f"span='{span_text}' | "
                f"morphologics='{interp.morphologics}' | "
                f"meaning='{interp.meaning}' | "
                f"morphs={'+'.join(morph_strings)}"
            )
    return stanza_surface, " || ".join(details)


# ---------------------------------------------------------------------------
# Index builders
# ---------------------------------------------------------------------------

def build_morph_index(
    corpus_data: list,
    include_candidates: bool = False,
    family_hints_by_form: Optional[dict[str, list[dict]]] = None,
    fallback_family: str = "Morphology",
):
    """Return (index, display_forms, morph_df)."""
    index: dict[str, set[int]] = defaultdict(set)
    display_forms: dict[str, set[str]] = defaultdict(set)
    meta_rows: dict[str, dict[str, str]] = {}
    for uid, utt in enumerate(corpus_data or []):
        stz = getattr(utt, "stanza", None)
        if not stz:
            continue
        for analysis in getattr(stz, "analyses", []) or []:
            surface_span = (
                " ".join(analysis.observed_span)
                if getattr(analysis, "observed_span", None)
                else ""
            )
            for ann in labeled_annotations(analysis, include_candidates):
                interp = getattr(ann, "interpretation", None)
                if not interp:
                    continue
                try:
                    for const in interp.constituents:
                        for morph in const.morphemes:
                            mtxt = getattr(morph, "morphologics", None)
                            if not mtxt:
                                continue
                            meaning = getattr(morph, "meaning", "") or ""
                            key = build_morph_signature_key(
                                mtxt,
                                meaning,
                                family_hints_by_form,
                                fallback_family=fallback_family,
                            )
                            index[key].add(uid)
                            display_forms[key].add(format_morph_signature_label(key, mtxt))
                            family, form_key, subtype = split_morph_signature_key(key)
                            meta_rows.setdefault(
                                key,
                                {
                                    "family": family,
                                    "form": mtxt,
                                    "form_key": form_key,
                                    "subtype": subtype.replace("+", " "),
                                },
                            )
                            # Non-concatenative morphology: when
                            # morphologics contains <tag> markers, try
                            # to detect the surface allomorph and add a
                            # supplementary index entry so users can
                            # search by specific allomorph (e.g. -atz-).
                            if "<" in mtxt and surface_span:
                                tags = _TAG_RE.findall(mtxt)
                                if tags:
                                    bare = _TAG_RE.sub("", mtxt)
                                    siblings = frozenset(
                                        _TAG_RE.sub("", getattr(m, "morphologics", "") or "").lower()
                                        for c in interp.constituents
                                        for m in c.morphemes
                                        if getattr(m, "morphologics", "") != mtxt
                                    )
                                    allo = detect_surface_allomorph(
                                        bare, surface_span, siblings,
                                    )
                                    if allo:
                                        tag_label = "+".join(tags)
                                        allo_family = family or fallback_family
                                        allo_subtype = f"<{tag_label}> allomorph"
                                        allo_key = _build_signature_key(
                                            allo_family,
                                            f"-{allo}-",
                                            allo_subtype,
                                        )
                                        index[allo_key].add(uid)
                                        allo_display = (
                                            f"-{allo}- · {allo_family}"
                                            f" · {allo_subtype}"
                                        )
                                        display_forms[allo_key].add(allo_display)
                                        meta_rows.setdefault(
                                            allo_key,
                                            {
                                                "family": allo_family,
                                                "form": f"-{allo}-",
                                                "form_key": f"-{allo}-",
                                                "subtype": allo_subtype,
                                            },
                                        )
                except Exception:
                    continue
    rows = []
    for key, ids in index.items():
        example = next(iter(display_forms[key])) if display_forms[key] else key
        meta = meta_rows.get(key, {})
        rows.append({
            "morph_key": key,
            "morph": example,
            "form": meta.get("form", meta.get("form_key", key)),
            "family": meta.get("family", ""),
            "subtype": meta.get("subtype", ""),
            "count": len(ids),
        })
    morph_df = pd.DataFrame(rows, columns=["morph_key", "morph", "form", "family", "subtype", "count"])
    if not morph_df.empty:
        morph_df = morph_df.sort_values(
            ["form", "family", "subtype", "count"], ascending=[True, True, True, False],
        ).reset_index(drop=True)
    return dict(index), dict(display_forms), morph_df


TAG_CATEGORIES = ["Any", "grammatical_tags", "local_tags", "topical_tags"]


def build_tag_index(corpus_data: list):
    """Return (index_all, index_by_cat, tag_df_by_cat, tag_df_any)."""
    index_all: dict[str, set[int]] = defaultdict(set)
    index_by_cat: dict[str, dict[str, set[int]]] = {
        "grammatical_tags": defaultdict(set),
        "local_tags": defaultdict(set),
        "topical_tags": defaultdict(set),
    }
    display_all: dict[str, set[str]] = defaultdict(set)
    display_by_cat: dict[str, dict[str, set[str]]] = {
        "grammatical_tags": defaultdict(set),
        "local_tags": defaultdict(set),
        "topical_tags": defaultdict(set),
    }
    for uid, utt in enumerate(corpus_data or []):
        md = getattr(utt, "metadata", {}) or {}
        for cat in ("grammatical_tags", "local_tags", "topical_tags"):
            for t in md.get(cat) or []:
                if not isinstance(t, str):
                    continue
                key = normalize_tag(t)
                index_by_cat[cat][key].add(uid)
                display_by_cat[cat][key].add(t)
                index_all[key].add(uid)
                display_all[key].add(t)

    tag_df_by_cat = {}
    for cat in ("grammatical_tags", "local_tags", "topical_tags"):
        rows = []
        for key, ids in index_by_cat[cat].items():
            example = next(iter(display_by_cat[cat][key])) if display_by_cat[cat][key] else key
            rows.append({"tag_key": key, "tag": example, "count": len(ids)})
        df = pd.DataFrame(rows, columns=["tag_key", "tag", "count"])
        if not df.empty:
            df = df.sort_values(
                ["tag", "count"], ascending=[True, False],
            ).reset_index(drop=True)
        tag_df_by_cat[cat] = df

    rows_any = []
    for key, ids in index_all.items():
        example = next(iter(display_all[key])) if display_all[key] else key
        rows_any.append({"tag_key": key, "tag": example, "count": len(ids)})
    tag_df_any = pd.DataFrame(rows_any, columns=["tag_key", "tag", "count"])
    if not tag_df_any.empty:
        tag_df_any = tag_df_any.sort_values(
            ["tag", "count"], ascending=[True, False],
        ).reset_index(drop=True)
    return dict(index_all), index_by_cat, tag_df_by_cat, tag_df_any


def build_token_index(corpus_data: list, include_candidates: bool = False):
    """Return (token_index, token_display, token_df)."""
    tok_index: dict[str, set[int]] = defaultdict(set)
    tok_display: dict[str, set[str]] = defaultdict(set)
    for uid, utt in enumerate(corpus_data or []):
        stz = getattr(utt, "stanza", None)
        if not stz:
            continue
        for analysis in getattr(stz, "analyses", []) or []:
            for ann in labeled_annotations(analysis, include_candidates):
                interp = getattr(ann, "interpretation", None)
                if not interp:
                    continue
                meaning = getattr(interp, "meaning", "") or ""
                morphologics = getattr(interp, "morphologics", "") or ""
                m_pieces = [p.strip() for p in meaning.split("+") if p and p.strip()]
                s_pieces = [p.strip() for p in morphologics.split("+") if p and p.strip()]
                for idx, tok in enumerate(m_pieces):
                    if "[unk]" in tok.lower() and idx < len(s_pieces):
                        display = f"{tok} ({s_pieces[idx]})"
                    else:
                        display = tok
                    key = normalize_token(tok)
                    tok_index[key].add(uid)
                    tok_display[key].add(display)
                    for sub in re.findall(r"\[[^\]]+\]", tok):
                        skey = normalize_token(sub)
                        tok_index[skey].add(uid)
                        if "[unk]" in sub.lower() and idx < len(s_pieces):
                            tok_display[skey].add(f"{sub} ({s_pieces[idx]})")
                        else:
                            tok_display[skey].add(sub)
    rows = []
    for key, ids in tok_index.items():
        example = next(iter(tok_display[key])) if tok_display[key] else key
        rows.append({"token_key": key, "token": example, "count": len(ids)})
    token_df = pd.DataFrame(rows, columns=["token_key", "token", "count"])
    if not token_df.empty:
        token_df = token_df.sort_values(
            ["token", "count"], ascending=[True, False],
        ).reset_index(drop=True)
    return dict(tok_index), dict(tok_display), token_df


# ---------------------------------------------------------------------------
# Morph position index  (for ordered search)
# ---------------------------------------------------------------------------

def build_morph_position_index(
    corpus_data: list, include_candidates: bool = False,
    family_hints_by_form: Optional[dict[str, list[dict]]] = None,
    fallback_family: str = "Morphology",
) -> dict[tuple[str, int], set[int]]:
    """Map (normalized_morph, position_in_interp) -> set of utterance IDs.

    *position* is the 0-based index within the flattened morpheme list
    of an interpretation (across all constituents).
    """
    index: dict[tuple[str, int], set[int]] = defaultdict(set)
    for uid, utt in enumerate(corpus_data or []):
        stz = getattr(utt, "stanza", None)
        if not stz:
            continue
        for analysis in getattr(stz, "analyses", []) or []:
            for ann in labeled_annotations(analysis, include_candidates):
                interp = getattr(ann, "interpretation", None)
                if not interp:
                    continue
                pos = 0
                try:
                    for const in interp.constituents:
                        for morph in const.morphemes:
                            if morph.morphologics:
                                key = build_morph_signature_key(
                                    morph.morphologics,
                                    getattr(morph, "meaning", "") or "",
                                    family_hints_by_form,
                                    fallback_family=fallback_family,
                                )
                                index[(key, pos)].add(uid)
                            pos += 1
                except Exception:
                    continue
    return dict(index)


# ---------------------------------------------------------------------------
# Gloss helpers
# ---------------------------------------------------------------------------

def build_gloss_table(corpus_data: list) -> tuple[list[int], list[str]]:
    ids, glosses = [], []
    for uid, utt in enumerate(corpus_data or []):
        g = (getattr(utt, "gloss", "") or "").strip()
        if g:
            ids.append(uid)
            glosses.append(g)
    return ids, glosses


# ---------------------------------------------------------------------------
# Query data structures
# ---------------------------------------------------------------------------

@dataclass
class MorphSlot:
    primary: str = ""
    alternatives: list[str] = field(default_factory=list)
    operator: str = "AND"  # "AND" | "NOT"


@dataclass
class SearchQuery:
    text_pattern: str = ""
    text_fields: list[str] = field(default_factory=lambda: ["surface", "gloss"])
    text_mode: str = "contains"  # "contains" | "regex" | "semantic"

    morph_slots: list[MorphSlot] = field(default_factory=list)
    morph_ordering: str = "unordered"  # "unordered" | "relative" | "adjacent"
    include_candidates: bool = False

    include_tags: list[str] = field(default_factory=list)
    exclude_tags: list[str] = field(default_factory=list)
    tag_category: str = "Any"


@dataclass
class SearchResult:
    ids: list[int] = field(default_factory=list)
    facets: Optional[dict] = None
    stage_counts: Optional[dict] = None


# ---------------------------------------------------------------------------
# Morph query parsing (legacy text format — still useful internally)
# ---------------------------------------------------------------------------

def parse_morph_query(text: str) -> list[set[str]]:
    """Parse multi-line morpheme query into constraint groups.

    Each non-blank line → one constraint.  ``|`` separates OR
    alternatives within a line.  All constraints are ANDed.
    """
    constraints = []
    for line in text.strip().splitlines():
        line = line.strip().rstrip(",")
        if not line:
            continue
        alts = {normalize_morph(m.strip()) for m in line.split("|") if m.strip()}
        if alts:
            constraints.append(alts)
    return constraints


def slots_to_constraints(slots: list[MorphSlot]) -> tuple[list[set[str]], list[set[str]]]:
    """Convert MorphSlots into (include_groups, exclude_groups).

    Each slot becomes a set of normalized morph alternatives.
    Slots with operator "NOT" go into exclude_groups.
    """
    def _constraint_key(value: str) -> str:
        value = value.strip()
        # Dictionary-aware morpheme catalog entries are already normalized
        # signature keys (Family::form::subtype). Preserve them exactly:
        # lowercasing the family would break lookups in build_morph_index().
        return value if "::" in value else normalize_morph(value)

    include: list[set[str]] = []
    exclude: list[set[str]] = []
    for slot in slots:
        if not slot.primary:
            continue
        alts = {_constraint_key(slot.primary)}
        for a in slot.alternatives:
            if a.strip():
                alts.add(_constraint_key(a))
        if slot.operator == "NOT":
            exclude.append(alts)
        else:
            include.append(alts)
    return include, exclude


# ---------------------------------------------------------------------------
# Core search functions
# ---------------------------------------------------------------------------

def _interp_morphs(
    interp,
    family_hints_by_form: Optional[dict[str, list[dict]]] = None,
    *,
    fallback_family: str = "Morphology",
) -> list[str]:
    """Extract flat list of normalized morpheme keys from an interpretation."""
    morphs = []
    try:
        for const in interp.constituents:
            for morph in const.morphemes:
                if morph.morphologics:
                    morphs.append(
                        build_morph_signature_key(
                            morph.morphologics,
                            getattr(morph, "meaning", "") or "",
                            family_hints_by_form,
                            fallback_family=fallback_family,
                        )
                    )
    except Exception:
        pass
    return morphs


def context_sensitive_search(
    constraints: list[set[str]],
    corpus_data: list,
    morph_index: dict[str, set[int]],
    include_candidates: bool = False,
    family_hints_by_form: Optional[dict[str, list[dict]]] = None,
    fallback_family: str = "Morphology",
) -> list[int]:
    """Find utterances where one interpretation satisfies ALL constraints."""
    if not constraints:
        return []
    candidate_sets = []
    for group in constraints:
        uids: set[int] = set()
        for m in group:
            uids.update(morph_index.get(m, set()))
        candidate_sets.append(uids)
    candidates = set.intersection(*candidate_sets) if candidate_sets else set()
    if not candidates:
        return []

    results = []
    for uid in sorted(candidates):
        utt = corpus_data[uid]
        stz = getattr(utt, "stanza", None)
        if not stz:
            continue
        found = False
        for analysis in getattr(stz, "analyses", []) or []:
            for ann in labeled_annotations(analysis, include_candidates):
                interp = getattr(ann, "interpretation", None)
                if not interp:
                    continue
                interp_morphs = set(_interp_morphs(
                    interp,
                    family_hints_by_form,
                    fallback_family=fallback_family,
                ))
                if all(any(m in interp_morphs for m in grp) for grp in constraints):
                    results.append(uid)
                    found = True
                    break
            if found:
                break
    return results


def ordered_search(
    include_groups: list[set[str]],
    exclude_groups: list[set[str]],
    ordering: str,
    corpus_data: list,
    morph_index: dict[str, set[int]],
    include_candidates: bool = False,
    family_hints_by_form: Optional[dict[str, list[dict]]] = None,
    fallback_family: str = "Morphology",
) -> list[int]:
    """Search with ordering and NOT constraints.

    *ordering*: "unordered", "relative", or "adjacent".
    """
    if not include_groups:
        return []

    # Pre-filter via morph index
    candidate_sets = []
    for group in include_groups:
        uids: set[int] = set()
        for m in group:
            uids.update(morph_index.get(m, set()))
        candidate_sets.append(uids)
    candidates = set.intersection(*candidate_sets) if candidate_sets else set()
    if not candidates:
        return []

    results = []
    for uid in sorted(candidates):
        utt = corpus_data[uid]
        stz = getattr(utt, "stanza", None)
        if not stz:
            continue
        found = False
        for analysis in getattr(stz, "analyses", []) or []:
            for ann in labeled_annotations(analysis, include_candidates):
                interp = getattr(ann, "interpretation", None)
                if not interp:
                    continue
                morph_list = _interp_morphs(
                    interp,
                    family_hints_by_form,
                    fallback_family=fallback_family,
                )
                morph_set = set(morph_list)

                # Check exclusions: reject if any exclude group is present
                if any(any(m in morph_set for m in eg) for eg in exclude_groups):
                    continue

                # Check inclusions
                if ordering == "unordered":
                    if all(any(m in morph_set for m in grp) for grp in include_groups):
                        found = True
                elif ordering in ("relative", "adjacent"):
                    positions = _find_ordered_positions(
                        include_groups, morph_list, adjacent=(ordering == "adjacent"),
                    )
                    if positions is not None:
                        found = True

                if found:
                    results.append(uid)
                    break
            if found:
                break
    return results


def _find_ordered_positions(
    groups: list[set[str]],
    morph_list: list[str],
    adjacent: bool = False,
) -> Optional[list[int]]:
    """Find a valid position assignment satisfying ordering constraints.

    Returns list of positions (one per group) or None if impossible.
    Uses greedy left-to-right assignment.
    """
    positions: list[int] = []
    min_pos = 0
    for group in groups:
        best_pos = None
        for i in range(min_pos, len(morph_list)):
            if morph_list[i] in group:
                best_pos = i
                break
        if best_pos is None:
            return None
        positions.append(best_pos)
        if adjacent:
            min_pos = best_pos + 1
        else:
            min_pos = best_pos + 1
    if adjacent and len(positions) >= 2:
        for i in range(1, len(positions)):
            if positions[i] != positions[i - 1] + 1:
                return None
    return positions


def compatible_corpus_morphemes(
    constraint_groups: list[set[str]],
    corpus_data: list,
    morph_index: dict[str, set[int]],
    include_candidates: bool = False,
    family_hints_by_form: Optional[dict[str, list[dict]]] = None,
    fallback_family: str = "Morphology",
) -> set[str]:
    """Return normalized morph keys that co-occur with all constraint groups
    in the same interpretation somewhere in the corpus."""
    if not constraint_groups:
        return set(morph_index.keys())

    candidate_sets = []
    for group in constraint_groups:
        uids: set[int] = set()
        for m in group:
            uids.update(morph_index.get(m, set()))
        candidate_sets.append(uids)
    candidates = set.intersection(*candidate_sets) if candidate_sets else set()

    compatible: set[str] = set()
    for uid in candidates:
        utt = corpus_data[uid]
        stz = getattr(utt, "stanza", None)
        if not stz:
            continue
        for analysis in getattr(stz, "analyses", []) or []:
            for ann in labeled_annotations(analysis, include_candidates):
                interp = getattr(ann, "interpretation", None)
                if not interp:
                    continue
                interp_morphs = set(_interp_morphs(
                    interp,
                    family_hints_by_form,
                    fallback_family=fallback_family,
                ))
                if all(any(m in interp_morphs for m in grp) for grp in constraint_groups):
                    compatible.update(interp_morphs)
    return compatible


# ---------------------------------------------------------------------------
# Text search
# ---------------------------------------------------------------------------

def text_search(
    corpus_data: list,
    pattern: str,
    fields: list[str],
    mode: str = "contains",
) -> list[int]:
    """Search corpus by text pattern.

    *fields*: subset of ["surface", "normalized", "gloss"].
    *mode*: "contains" | "regex".
    """
    if not pattern or len(pattern) < 2:
        return []

    hits = []
    if mode == "regex":
        try:
            pat = re.compile(pattern, re.IGNORECASE)
        except re.error:
            return []
        for uid, utt in enumerate(corpus_data or []):
            for f in fields:
                val = _get_text_field(utt, f)
                if val and pat.search(val):
                    hits.append(uid)
                    break
    else:
        for uid, utt in enumerate(corpus_data or []):
            for f in fields:
                val = _get_text_field(utt, f)
                q = _normalize_text_query(pattern) if f == "normalized" else pattern
                if val and q.lower() in val.lower():
                    hits.append(uid)
                    break
    return hits


def _normalize_text_query(text: str) -> str:
    """Normalize a user text-search query like Utterance.normalized."""
    if not text:
        return ""
    if remove_diacritics and remove_punctuation and replace_vowels_with_macrons:
        return remove_diacritics(replace_vowels_with_macrons(remove_punctuation(text.lower())))
    return re.sub(r"[\?\.\:\;\,]", "", text.lower())


def _get_text_field(utt, field_name: str) -> str:
    if field_name == "surface":
        return getattr(utt, "surface", "") or ""
    elif field_name == "normalized":
        stz = getattr(utt, "stanza", None)
        stanza_surface = getattr(stz, "surface", "") or ""
        if stanza_surface:
            return stanza_surface
        val = getattr(utt, "normalized", "") or ""
        if val:
            return val
        return _normalize_text_query(getattr(utt, "surface", "") or "")
    elif field_name == "gloss":
        return getattr(utt, "gloss", "") or ""
    return ""


# ---------------------------------------------------------------------------
# Tag search
# ---------------------------------------------------------------------------

def tag_search(
    selected_keys: list[str],
    match_mode: str,
    tag_index: dict[str, set[int]],
) -> list[int]:
    """Search by tags.  *match_mode*: 'Any' or 'All'."""
    tag_sets = [tag_index.get(k, set()) for k in selected_keys]
    if not tag_sets:
        return []
    if match_mode == "All":
        ids = set.intersection(*tag_sets)
    else:
        ids = set().union(*tag_sets)
    return sorted(ids)


# ---------------------------------------------------------------------------
# Unified query execution
# ---------------------------------------------------------------------------

def execute_query(
    query: SearchQuery,
    corpus_data: list,
    morph_index: dict[str, set[int]],
    tag_index_all: dict[str, set[int]],
    tag_index_by_cat: dict[str, dict[str, set[int]]],
    family_hints_by_form: Optional[dict[str, list[dict]]] = None,
) -> SearchResult:
    """Execute a cross-cutting search combining text, morpheme, and tag constraints."""
    all_ids = set(range(len(corpus_data or [])))
    result_ids = all_ids
    stage_counts = {}

    # Stage 1: text filter
    if query.text_pattern and len(query.text_pattern) >= 2:
        text_ids = set(text_search(
            corpus_data, query.text_pattern, query.text_fields, query.text_mode,
        ))
        result_ids = result_ids & text_ids
        stage_counts["text"] = len(text_ids)

    # Stage 2: morpheme constraints
    if query.morph_slots:
        include_groups, exclude_groups = slots_to_constraints(query.morph_slots)
        if include_groups or exclude_groups:
            morph_ids = set(ordered_search(
                include_groups, exclude_groups, query.morph_ordering,
                corpus_data, morph_index, query.include_candidates,
                family_hints_by_form=family_hints_by_form,
            ))
            result_ids = result_ids & morph_ids
            stage_counts["morphemes"] = len(morph_ids)

    # Stage 3: tag inclusion
    if query.include_tags:
        tag_idx = (tag_index_all if query.tag_category == "Any"
                   else tag_index_by_cat.get(query.tag_category, {}))
        tag_keys = [normalize_tag(t) for t in query.include_tags]
        tag_ids = set(tag_search(tag_keys, "All", tag_idx))
        result_ids = result_ids & tag_ids
        stage_counts["tags_include"] = len(tag_ids)

    # Stage 4: tag exclusion
    if query.exclude_tags:
        tag_idx = (tag_index_all if query.tag_category == "Any"
                   else tag_index_by_cat.get(query.tag_category, {}))
        exclude_keys = [normalize_tag(t) for t in query.exclude_tags]
        exclude_ids: set[int] = set()
        for k in exclude_keys:
            exclude_ids.update(tag_idx.get(k, set()))
        result_ids = result_ids - exclude_ids
        stage_counts["tags_exclude"] = len(exclude_ids)

    sorted_ids = sorted(result_ids)
    return SearchResult(
        ids=sorted_ids,
        stage_counts=stage_counts,
    )


# ---------------------------------------------------------------------------
# Facets
# ---------------------------------------------------------------------------

def compute_facets(
    result_ids: list[int],
    corpus_data: list,
    morph_index: dict[str, set[int]],
    morph_display: dict[str, set[str]],
    max_items: int = 20,
) -> dict:
    """Compute tag and morpheme distributions in a result set."""
    result_set = set(result_ids)
    tag_counts: Counter = Counter()
    morph_counts: Counter = Counter()

    for uid in result_ids:
        utt = corpus_data[uid]
        md = getattr(utt, "metadata", {}) or {}
        for cat in ("grammatical_tags", "local_tags", "topical_tags"):
            for t in md.get(cat) or []:
                if isinstance(t, str):
                    tag_counts[t] += 1

    for key, uids in morph_index.items():
        overlap = len(uids & result_set)
        if overlap > 0:
            morph_counts[key] = overlap

    top_morph_display = []
    for key, cnt in morph_counts.most_common(max_items):
        display = next(iter(morph_display.get(key, {key})))
        top_morph_display.append((display, cnt))

    return {
        "top_tags": tag_counts.most_common(max_items),
        "top_morphs": top_morph_display,
    }
