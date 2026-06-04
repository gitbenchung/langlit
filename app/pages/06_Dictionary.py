# pages/07_Dictionary.py
"""
Dictionary — browse the lexicon and morphology inventory extracted from
the language's ``.lexc`` grammar.

Tabs are **configurable** via the ``dictionary.tabs`` list in the
language pack's ``language.yaml``.  When no configuration is provided,
the page auto-generates two tabs (Lexemes / Morphology) from the
parser's heuristic classification.

Persistence
-----------
Structural data (form, gloss, continuation) always comes from the ``.lexc``
file — the FST source of truth.  User-editable metadata (tags, notes,
definition overrides) is stored in a **DB overlay** keyed by a
content-addressable fingerprint.  On each page load the two are merged:

    parse_lexc()  →  entries with fingerprints
    dict_meta DB  →  overlay rows keyed by fingerprint
    LEFT JOIN     →  merged entries shown in the UI
"""

from __future__ import annotations

import streamlit as st
from models.dictionary import LexcInventory, LexemeEntry, MorphEntry
from engine.fst.lexc_parser import (
    parse_lexc,
    deduplicate_lexemes,
    group_lexemes_by_gloss,
    group_morphology_by_lexicon,
)
from engine.search import (
    labeled_annotations,
    normalize_morph,
    build_family_hint_map,
    build_morph_signature_key,
    split_morph_signature_key,
)
from storage import get_corpus_store, get_dictionary_store
from ui.auth import (
    check_password,
    editing_enabled,
    get_username,
    is_logged_in,
    password_configured,
    persist_edit_unlocked,
    render_login_widget,
)
from ui.styles import inject_style, read_style
from typing import Sequence
from collections import defaultdict
import unicodedata
import html as _html

# ── Config ──────────────────────────────────────────────────────────
try:
    from config import (
        LANGUAGE_NAME,
        LEXC_GRAMMAR_PATH,
        LINGUISTIC_FONT_FAMILY,
        DICTIONARY_TABS,
        DictionaryTab,
        VOWELS,
        CONS_CLUSTERS,
        SPECIALS_PHON,
        SPECIALS_INFIX,
    )
except ImportError:
    from pathlib import Path
    from dataclasses import dataclass

    LANGUAGE_NAME = "Unknown Language"
    LEXC_GRAMMAR_PATH = Path("fst/grammar.lexc")
    LINGUISTIC_FONT_FAMILY = "'Charis SIL', 'Doulos SIL', Georgia, serif"
    DICTIONARY_TABS = []
    VOWELS: set[str] = set("aeiou")
    CONS_CLUSTERS: list[str] = []
    SPECIALS_PHON: set[str] = set()
    SPECIALS_INFIX: set[str] = set()

    @dataclass
    class DictionaryTab:
        label: str
        icon: str
        tab_type: str
        lexicons: list[str]


st.set_page_config(page_title=f"{LANGUAGE_NAME} Dictionary", page_icon="📖", layout="wide")

# ── Styles ──────────────────────────────────────────────────────────
inject_style("style.css")

try:
    css = read_style("style_dictionary.css")
    css += f"\n.lex-form {{ font-family: {LINGUISTIC_FONT_FAMILY}; }}\n"
    css += f".morph-form-cell {{ font-family: {LINGUISTIC_FONT_FAMILY}; }}\n"
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
except FileNotFoundError:
    pass


# ── Parse lexc (cached) ────────────────────────────────────────────
@st.cache_data(show_spinner="Parsing grammar…")
def _load_inventory(path: str):
    from engine.fst.lexc_parser import parse_lexc, deduplicate_lexemes
    inv = parse_lexc(path, specials=SPECIALS_PHON | SPECIALS_INFIX)
    inv.lexemes = deduplicate_lexemes(inv.lexemes)
    return inv


inv: LexcInventory = _load_inventory(str(LEXC_GRAMMAR_PATH))


# ── Phonological alphabet ───────────────────────────────────────────

def _build_alphabet() -> list[str]:
    """Build a sorted alphabet from language-pack vowels + consonant clusters.

    Returns a list sorted in Unicode order (NFD-normalised so macron
    vowels land next to their plain counterparts).
    """
    letters: set[str] = set()
    for v in VOWELS:
        letters.add(v)
    for c in CONS_CLUSTERS:
        letters.add(c)
    if not letters:
        return []
    return sorted(letters, key=lambda s: unicodedata.normalize("NFD", s.lower()))


_ALPHABET: list[str] = _build_alphabet()
# Pre-sort longest-first for greedy matching of digraphs/trigraphs
_ALPHA_MATCH_ORDER: list[str] = sorted(_ALPHABET, key=len, reverse=True)


def _classify_letter(form: str) -> str:
    """Return which alphabet letter/cluster *form* starts with."""
    fl = form.lower()
    for letter in _ALPHA_MATCH_ORDER:
        if fl.startswith(letter.lower()):
            return letter
    return "…"


# ── DB overlay ──────────────────────────────────────────────────────
dict_store = get_dictionary_store()

# Reconcile: detect new / orphaned entries
_all_fps = {e.fingerprint for e in inv.lexemes} | {m.fingerprint for m in inv.morphology}
_new_fps, _orphaned_fps = dict_store.reconcile(_all_fps)

# Load all overlay rows once
_overlays: dict[str, dict] = dict_store.get_all_overlays()


def _merge_lexeme(e: LexemeEntry) -> LexemeEntry:
    """Merge a parsed lexeme with its DB overlay (if any)."""
    ov = _overlays.get(e.fingerprint)
    if ov is None:
        return e
    return LexemeEntry(
        form=e.form,
        gloss=e.gloss,
        definition=ov["definition"] if ov["definition"] else e.definition,
        lexicon=e.lexicon,
        category=e.category,
        tags=e.tags,
        metadata={**e.metadata, **ov.get("metadata", {})},
        fingerprint=e.fingerprint,
    )


def _merge_morph(m: MorphEntry) -> MorphEntry:
    """Merge a parsed morph with its DB overlay (if any)."""
    ov = _overlays.get(m.fingerprint)
    if ov is None:
        return m
    return MorphEntry(
        form=m.form,
        tags=m.tags,
        tag_string=m.tag_string,
        description=ov["definition"] if ov["definition"] else m.description,
        lexicon=m.lexicon,
        continuation=m.continuation,
        inherited_tags=getattr(m, "inherited_tags", []),
        possible_tags=getattr(m, "possible_tags", []),
        effective_tags=getattr(m, "effective_tags", getattr(m, "tags", [])),
        effective_tag_string=getattr(m, "effective_tag_string", getattr(m, "tag_string", "")),
        metadata={**m.metadata, **ov.get("metadata", {})},
        fingerprint=m.fingerprint,
    )


# ── Resolve tabs ────────────────────────────────────────────────────
_PALETTE = [
    "#3b82f6",  # blue
    "#10b981",  # green
    "#f59e0b",  # amber
    "#8b5cf6",  # violet
    "#ef4444",  # red
    "#06b6d4",  # cyan
    "#ec4899",  # pink
    "#84cc16",  # lime
]


def _auto_tabs(inv: LexcInventory) -> list[DictionaryTab]:
    """Build default tabs when no YAML config is provided."""
    tabs: list[DictionaryTab] = []
    if inv.lexeme_lexicons:
        tabs.append(DictionaryTab(
            label="Lexemes",
            icon="📚",
            tab_type="lexeme",
            lexicons=[],
        ))
    if inv.morphology_lexicons:
        tabs.append(DictionaryTab(
            label="Morphology",
            icon="🔬",
            tab_type="morphology",
            lexicons=[],
        ))
    return tabs


tabs_config: list[DictionaryTab] = DICTIONARY_TABS if DICTIONARY_TABS else _auto_tabs(inv)


def _tab_lexicons(tab: DictionaryTab, inv: LexcInventory) -> list[str]:
    if tab.lexicons:
        return tab.lexicons
    if tab.tab_type == "lexeme":
        return inv.lexeme_lexicons
    return inv.morphology_lexicons


def _tab_lexemes(tab: DictionaryTab, inv: LexcInventory) -> list[LexemeEntry]:
    lex_set = set(_tab_lexicons(tab, inv))
    return [_merge_lexeme(e) for e in inv.lexemes if e.lexicon in lex_set]


def _tab_morphs(tab: DictionaryTab, inv: LexcInventory) -> list[MorphEntry]:
    lex_set = set(_tab_lexicons(tab, inv))
    return [_merge_morph(m) for m in inv.morphology if m.lexicon in lex_set]


@st.cache_data(show_spinner=False)
def _build_morph_family_hints() -> dict[str, list[dict]]:
    rows: list[dict] = []
    for tab in tabs_config:
        lexicons = set(_tab_lexicons(tab, inv))
        if getattr(tab, "tab_type", "") == "lexeme":
            for entry in inv.lexemes:
                if entry.lexicon not in lexicons:
                    continue
                gloss_sig = normalize_morph(entry.gloss or entry.definition or entry.lexicon).replace(" ", "+") or "default"
                rows.append({
                    "form": entry.form,
                    "family": tab.label,
                    "subtype": gloss_sig,
                    "label": f"{entry.form} · {tab.label} · {entry.gloss or entry.lexicon}",
                    "features": " ".join(x for x in [entry.gloss, entry.definition, " ".join(entry.tags), entry.lexicon] if x),
                })
        elif getattr(tab, "tab_type", "") == "morphology":
            for entry in inv.morphology:
                if entry.lexicon not in lexicons:
                    continue
                effective_tags = getattr(entry, "effective_tags", getattr(entry, "tags", []))
                feature_string = getattr(entry, "effective_tag_string", "") or entry.tag_string
                subtype_src = feature_string or entry.continuation or entry.lexicon or entry.description or "default"
                subtype = normalize_morph(subtype_src).replace(" ", "+") or "default"
                detail = feature_string or entry.continuation or entry.lexicon or entry.description or "default"
                rows.append({
                    "form": entry.form,
                    "family": tab.label,
                    "subtype": subtype,
                    "label": f"{entry.form} · {tab.label} · {detail}",
                    "features": " ".join(x for x in [feature_string, entry.continuation, entry.lexicon, entry.description, " ".join(effective_tags or entry.tags)] if x),
                })
    return build_family_hint_map(rows)


_MORPH_FAMILY_HINTS = _build_morph_family_hints()


def _entry_family_label(entry: LexemeEntry | MorphEntry) -> str:
    for tab in tabs_config:
        if isinstance(entry, LexemeEntry) and tab.tab_type != "lexeme":
            continue
        if isinstance(entry, MorphEntry) and tab.tab_type != "morphology":
            continue
        if entry.lexicon in set(_tab_lexicons(tab, inv)):
            return tab.label
    return "Morphology" if isinstance(entry, MorphEntry) else getattr(entry, "lexicon", "Lexemes")


@st.cache_data(show_spinner=False)
def _available_corpora() -> list[dict]:
    store = get_corpus_store()
    corpora: list[dict]
    if hasattr(store, "list_corpora"):
        corpora = store.list_corpora() or []
    else:
        meta = store.get_corpus_meta(1) if hasattr(store, "get_corpus_meta") else None
        corpora = [meta or {"id": 1, "name": "main"}]
    return sorted(corpora, key=lambda c: int(c.get("id", 0)))


@st.cache_data(show_spinner=False)
def _load_corpus_for_attestations(corpus_id: int) -> dict:
    store = get_corpus_store()
    meta = store.get_corpus_meta(corpus_id) if hasattr(store, "get_corpus_meta") else None
    try:
        data = store.load(corpus_id=corpus_id)
    except TypeError:
        data = store.load()
    return {
        "id": corpus_id,
        "name": (meta or {}).get("name", f"Corpus {corpus_id}"),
        "description": (meta or {}).get("description", ""),
        "data": data or [],
    }


@st.cache_data(show_spinner="Building dictionary corpus index…")
def _build_dictionary_attestations(
    corpus_ids: tuple[int, ...],
    include_candidates: bool = False,
) -> dict:
    index: dict[str, dict] = {}
    corpus_summaries: list[dict] = []
    total_utterances = 0

    for corpus_id in corpus_ids:
        payload = _load_corpus_for_attestations(corpus_id)
        corpus_name = payload["name"]
        utterances = payload["data"] or []
        corpus_summaries.append({
            "id": corpus_id,
            "name": corpus_name,
            "utterance_count": len(utterances),
        })
        total_utterances += len(utterances)

        for uid, utt in enumerate(utterances):
            stz = getattr(utt, "stanza", None)
            if not stz:
                continue

            per_utt_counts: dict[str, int] = defaultdict(int)
            per_utt_forms: dict[str, set[str]] = defaultdict(set)

            for analysis in getattr(stz, "analyses", []) or []:
                for ann in labeled_annotations(analysis, include_candidates):
                    interp = getattr(ann, "interpretation", None)
                    if not interp:
                        continue
                    try:
                        for const in interp.constituents:
                            for morph in const.morphemes:
                                morph_text = getattr(morph, "morphologics", "") or ""
                                if not morph_text:
                                    continue
                                morph_key = build_morph_signature_key(
                                    morph_text,
                                    getattr(morph, "meaning", "") or "",
                                    _MORPH_FAMILY_HINTS,
                                )
                                if not morph_key:
                                    continue
                                per_utt_counts[morph_key] += 1
                                per_utt_forms[morph_key].add(morph_text)
                    except Exception:
                        continue

            for morph_key, occ_count in per_utt_counts.items():
                slot = index.setdefault(
                    morph_key,
                    {
                        "utterance_count": 0,
                        "token_count": 0,
                        "corpus_ids": set(),
                        "utterance_refs": set(),
                        "display_forms": set(),
                        "corpus_breakdown": defaultdict(int),
                        "examples": [],
                    },
                )
                slot["utterance_count"] += 1
                slot["token_count"] += occ_count
                slot["corpus_ids"].add(corpus_id)
                slot["utterance_refs"].add((corpus_id, uid))
                slot["display_forms"].update(per_utt_forms[morph_key])
                slot["corpus_breakdown"][corpus_name] += 1
                if len(slot["examples"]) < 12:
                    slot["examples"].append({
                        "corpus_id": corpus_id,
                        "corpus_name": corpus_name,
                        "utterance_id": uid,
                        "surface": getattr(utt, "surface", "") or getattr(stz, "surface", "") or "",
                        "gloss": getattr(utt, "gloss", "") or "",
                        "occurrences": occ_count,
                        "matched_forms": sorted(per_utt_forms[morph_key]),
                    })

    by_key: dict[str, dict] = {}
    for morph_key, slot in index.items():
        breakdown_items = sorted(
            slot["corpus_breakdown"].items(),
            key=lambda item: (-item[1], item[0].lower()),
        )
        by_key[morph_key] = {
            "utterance_count": slot["utterance_count"],
            "token_count": slot["token_count"],
            "corpus_count": len(slot["corpus_ids"]),
            "utterance_refs": slot["utterance_refs"],
            "display_forms": sorted(slot["display_forms"]),
            "corpus_breakdown": [{"name": name, "count": count} for name, count in breakdown_items],
            "examples": slot["examples"],
        }

    return {
        "by_key": by_key,
        "total_utterances": total_utterances,
        "corpora": corpus_summaries,
    }


def _entry_attestation_key(entry: LexemeEntry | MorphEntry) -> str:
    form = getattr(entry, "form", "") or ""
    family = _entry_family_label(entry)
    if isinstance(entry, MorphEntry):
        effective_tags = getattr(entry, "effective_tags", getattr(entry, "tags", []))
        feature_string = getattr(entry, "effective_tag_string", "") or entry.tag_string
        feature_text = " ".join(
            x for x in [feature_string, entry.continuation, entry.lexicon, entry.description, " ".join(effective_tags or entry.tags)] if x
        )
    else:
        feature_text = " ".join(
            x for x in [entry.gloss, entry.definition, " ".join(entry.tags), entry.lexicon] if x
        )
    return build_morph_signature_key(
        form,
        feature_text,
        _MORPH_FAMILY_HINTS,
        fallback_family=family,
    )


def _entry_attestation(entry: LexemeEntry | MorphEntry, attestation_payload: dict) -> dict | None:
    by_key = attestation_payload.get("by_key") or {}
    exact_key = _entry_attestation_key(entry)
    exact = by_key.get(exact_key)
    if exact is not None:
        return exact

    family, form_key, _subtype = split_morph_signature_key(exact_key)
    family_matches = [
        value for key, value in by_key.items()
        if split_morph_signature_key(key)[:2] == (family, form_key)
    ]
    if family_matches:
        return _merge_attestation_values(family_matches)

    form_matches = [
        value for key, value in by_key.items()
        if split_morph_signature_key(key)[1] == form_key
    ]
    if form_matches:
        return _merge_attestation_values(form_matches)
    return None


def _merge_attestation_values(values: list[dict]) -> dict | None:
    if not values:
        return None
    utterance_refs: set[tuple[int, int]] = set()
    corpus_ids: set[int] = set()
    display_forms: set[str] = set()
    breakdown_counter: dict[str, int] = defaultdict(int)
    examples: list[dict] = []
    seen_examples: set[tuple[int, int]] = set()
    token_count = 0

    for value in values:
        token_count += int(value.get("token_count") or 0)
        corpus_ids.update(value.get("corpus_ids") or set())
        utterance_refs.update(value.get("utterance_refs") or set())
        display_forms.update(value.get("display_forms") or [])
        for row in value.get("corpus_breakdown") or []:
            name = row.get("name")
            count = int(row.get("count") or 0)
            if name:
                breakdown_counter[name] += count
        for ex in value.get("examples") or []:
            ref = (int(ex.get("corpus_id") or 0), int(ex.get("utterance_id") or -1))
            if ref in seen_examples:
                continue
            seen_examples.add(ref)
            examples.append(ex)

    breakdown_items = sorted(
        breakdown_counter.items(),
        key=lambda item: (-item[1], item[0].lower()),
    )
    return {
        "utterance_count": len(utterance_refs),
        "token_count": token_count,
        "corpus_count": len(corpus_ids),
        "corpus_ids": corpus_ids,
        "utterance_refs": utterance_refs,
        "display_forms": sorted(display_forms),
        "corpus_breakdown": [{"name": name, "count": count} for name, count in breakdown_items],
        "examples": examples[:12],
    }


def _open_in_discovery(corpus_id: int, utterance_id: int):
    st.session_state["main__corpus_id"] = corpus_id
    st.session_state["main__utterance_id"] = utterance_id
    try:
        st.switch_page("Discovery.py")
    except Exception:
        st.toast(f"Discovery set to corpus {corpus_id}, utterance #{utterance_id}")


def _render_corpus_usage(
    entry: LexemeEntry | MorphEntry,
    *,
    attestation_payload: dict,
    scope_label: str,
):
    include_candidates = bool(st.session_state.get("dict_include_candidate_attestations", True))
    st.caption(
        f"Corpus usage is matched by normalized morpheme form against annotated analyses in {scope_label.lower()}"
        f" ({'including' if include_candidates else 'excluding'} candidate labels)."
    )

    attestation = _entry_attestation(entry, attestation_payload)
    total_utterances = int(attestation_payload.get("total_utterances") or 0)
    utterance_count = int((attestation or {}).get("utterance_count") or 0)
    token_count = int((attestation or {}).get("token_count") or 0)
    corpus_count = int((attestation or {}).get("corpus_count") or 0)
    coverage = (100.0 * utterance_count / total_utterances) if total_utterances else 0.0

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Utterances", utterance_count)
    with m2:
        st.metric("Occurrences", token_count)
    with m3:
        if len(attestation_payload.get("corpora") or []) > 1:
            st.metric("Corpora", corpus_count)
        else:
            st.metric("Coverage", f"{coverage:.1f}%")

    if not attestation:
        st.warning("This entry is currently unattested in the selected corpus scope.")
        return

    display_forms = attestation.get("display_forms") or []
    if display_forms:
        st.caption(
            "Matched analyzed forms: "
            + ", ".join(display_forms[:8])
            + " — distinct morpheme strings found in corpus analyses that matched this entry."
        )

    breakdown = attestation.get("corpus_breakdown") or []
    if len(attestation_payload.get("corpora") or []) > 1 and breakdown:
        st.markdown("**Corpus breakdown**")
        for row in breakdown[:6]:
            st.markdown(f"- **{_html.escape(row['name'])}**: {row['count']} utterance(s)")

    st.markdown("**Examples in context**")
    for ex in attestation.get("examples") or []:
        with st.container(border=True):
            hdr_left, hdr_right = st.columns([5, 1])
            with hdr_left:
                ex_label = f"#{ex['utterance_id']}"
                if len(attestation_payload.get("corpora") or []) > 1:
                    ex_label = f"{_html.escape(ex['corpus_name'])} · {ex_label}"
                st.markdown(f"**{ex_label}**")
                if ex.get("surface"):
                    st.markdown(_html.escape(ex["surface"]))
                if ex.get("gloss"):
                    st.caption(ex["gloss"])
                matches = ex.get("matched_forms") or []
                match_text = ", ".join(matches[:6]) if matches else (getattr(entry, "form", "") or "")
                st.caption(
                    f"Matched analyzed form(s): {match_text} · occurrences in utterance: {ex.get('occurrences', 0)}"
                )
            with hdr_right:
                if st.button(
                    "Open",
                    key=f"dict_disc_{entry.fingerprint}_{ex['corpus_id']}_{ex['utterance_id']}",
                    help="Open this utterance in Discovery",
                    use_container_width=True,
                ):
                    _open_in_discovery(ex["corpus_id"], ex["utterance_id"])


# ── Header ──────────────────────────────────────────────────────────
st.title(f"📖 {LANGUAGE_NAME} Dictionary")

# Reconciliation banner
if _orphaned_fps:
    with st.expander(f"⚠️ {len(_orphaned_fps)} orphaned overlay(s) detected", expanded=False):
        st.caption(
            "These DB rows no longer match any entry in the .lexc file. "
            "The underlying FST entry was likely deleted or renamed."
        )
        if st.button("🗑️ Purge orphaned overlays"):
            for fp in _orphaned_fps:
                dict_store.delete_overlay(fp, user=get_username())
            st.success(f"Purged {len(_orphaned_fps)} orphaned overlay(s).")
            st.rerun()

# Dynamic stats row
stat_cols = st.columns(len(tabs_config) + 2)  # +1 total, +1 overlay
stat_cols[0].markdown(
    f'<div class="dict-stat-box"><div class="dict-stat-number">'
    f'{len(inv.lexemes) + len(inv.morphology)}</div>'
    f'<div class="dict-stat-label">Total entries</div></div>',
    unsafe_allow_html=True,
)
for i, tab in enumerate(tabs_config):
    n = len(_tab_lexemes(tab, inv)) if tab.tab_type == "lexeme" else len(_tab_morphs(tab, inv))
    stat_cols[i + 1].markdown(
        f'<div class="dict-stat-box"><div class="dict-stat-number">{n}</div>'
        f'<div class="dict-stat-label">{_html.escape(tab.label)}</div></div>',
        unsafe_allow_html=True,
    )
#stat_cols[-1].markdown(
#    f'<div class="dict-stat-box"><div class="dict-stat-number">'
#    f'{len(_overlays)}</div>'
#    f'<div class="dict-stat-label">DB overlays</div></div>',
#    unsafe_allow_html=True,
#)

_corpora = _available_corpora()
_current_corpus_id = int(st.session_state.get("main__corpus_id", 1) or 1)
_current_corpus = next((c for c in _corpora if int(c.get("id", 0)) == _current_corpus_id), None)
_current_corpus_name = (_current_corpus or {}).get("name", f"Corpus {_current_corpus_id}")

scope_col, scope_opts_col, scope_info_col = st.columns([2, 2, 3])
with scope_col:
    usage_scope = st.radio(
        "Corpus evidence source",
        options=["Current loaded corpus", "All corpora"],
        horizontal=True,
        key="dict_usage_scope",
    )
with scope_opts_col:
    include_candidate_attestations = st.checkbox(
        "Include candidate labels",
        value=True,
        key="dict_include_candidate_attestations",
        help="Count candidate analyses as attestations, matching the Search page's default morpheme explorer behavior.",
    )
with scope_info_col:
    st.caption(
        f"Current loaded corpus: **{_html.escape(_current_corpus_name)}** · "
        "unattested markers and usage examples update with this scope."
    )

if usage_scope == "All corpora":
    _attestation_corpus_ids = tuple(int(c.get("id", 0)) for c in _corpora if c.get("id") is not None)
    _attestation_scope_label = "all corpora"
else:
    _attestation_corpus_ids = (_current_corpus_id,)
    _attestation_scope_label = f"the current loaded corpus ({_current_corpus_name})"

attestation_payload = _build_dictionary_attestations(
    _attestation_corpus_ids,
    include_candidate_attestations,
)

# ── Build tabs dynamically ──────────────────────────────────────────
tab_labels = [f"{t.icon} {t.label}" for t in tabs_config]
if not tab_labels:
    st.info("No lexicons found in the grammar.")
    st.stop()

st_tabs = st.tabs(tab_labels)


# =====================================================================
# Rendering helpers
# =====================================================================

def _badge(label: str, color: str) -> str:
    return (
        f'<span class="cat-badge" style="background:{color};color:#fff;">'
        f'{_html.escape(label)}</span>'
    )


def _render_lexeme_card(
    e: LexemeEntry,
    badge_label: str,
    badge_color: str,
    *,
    selected: bool = False,
    attested: bool = True,
) -> str:
    """Return HTML for a single lexeme card."""
    has_overlay = e.fingerprint in _overlays
    ov = _overlays.get(e.fingerprint)
    if has_overlay and ov and ov.get("updated_by"):
        edited = (
            f' <span class="edited-badge" title="by {_html.escape(ov["updated_by"])}'
            f' on {_html.escape(ov.get("updated_at", "?"))}">'
            f'✎ {_html.escape(ov["updated_by"])}</span>'
        )
    elif has_overlay:
        edited = ' <span class="edited-badge">✎ edited</span>'
    else:
        edited = ""
    unattested = ' <span class="unattested-badge">Ø unattested</span>' if not attested else ""
    selected_cls = " lex-card-selected" if selected else ""
    parts = [
        f'<div class="lex-card{selected_cls}" style="border-left-color:{badge_color};">',
        f'  <div class="lex-header">{_badge(badge_label, badge_color)}'
        f'<span class="lex-form">{_html.escape(e.form)}</span>',
    ]
    if e.gloss:
        parts[-1] += f' <span class="lex-gloss">({_html.escape(e.gloss)})</span>'
    parts[-1] += f'{unattested}{edited}</div>'
    if e.definition and e.definition != e.gloss:
        parts.append(f'  <div class="lex-def">{_html.escape(e.definition)}</div>')
    if e.metadata:
        tag_spans = " ".join(
            f'<span class="meta-tag" title="{_html.escape(cat)}">'
            f'{_html.escape(cat)}: {_html.escape(v)}</span>'
            for cat, vals in e.metadata.items() for v in vals
        )
        if tag_spans:
            parts.append(f'  <div class="lex-meta-tags">{tag_spans}</div>')
    ov = _overlays.get(e.fingerprint)
    if ov and ov.get("notes"):
        parts.append(f'  <div class="lex-notes">📝 {_html.escape(ov["notes"])}</div>')
    parts.append('</div>')
    return "\n".join(parts)


def _render_morph_card(m: MorphEntry, *, selected: bool = False, attested: bool = True) -> str:
    display_tag_string = getattr(m, "effective_tag_string", "") or m.tag_string
    tag_html = (
        f'<span class="morph-tag">{_html.escape(display_tag_string)}</span>'
        if display_tag_string else '<span class="morph-tag morph-tag-empty">—</span>'
    )
    inherited_html = ""
    inherited_tags = getattr(m, "inherited_tags", [])
    if inherited_tags:
        inherited_html = (
            ' <span class="effective-feature-badge" title="Inherited from upstream FST context">'
            f'context {_html.escape(" ".join(f"[{t}]" for t in inherited_tags))}</span>'
        )
    form_html = f'<span class="morph-form-cell">{_html.escape(m.form)}</span>'
    desc = _html.escape(m.description) if m.description else ""
    cont = _html.escape(m.continuation) if m.continuation != "#" else "—"
    has_ov = m.fingerprint in _overlays
    ov_marker = (
        ' <span class="edited-badge morph-edited-inline" style="font-size:0.8em;">✎</span>'
        if has_ov else ""
    )
    unattested = ' <span class="unattested-badge morph-unattested-inline">Ø unattested</span>' if not attested else ""
    selected_cls = " morph-card-selected" if selected else ""
    return (
        f'<div class="morph-card{selected_cls}">'
        f'<div class="morph-cell morph-cell-tags">{tag_html}{inherited_html}</div>'
        f'<div class="morph-cell morph-cell-form">{form_html}</div>'
        f'<div class="morph-cell morph-cell-desc">{desc}{unattested}{ov_marker}</div>'
        f'<div class="morph-cell morph-cell-cont">{cont}</div>'
        f'</div>'
    )


def _filter_entries(
    entries: Sequence[LexemeEntry] | Sequence[MorphEntry],
    query: str,
) -> list:
    if not query:
        return list(entries)
    q = query.lower()
    out = []
    for e in entries:
        if isinstance(e, LexemeEntry):
            if q in e.form.lower() or q in e.gloss.lower() or q in e.definition.lower():
                out.append(e)
        else:
            effective_tag_string = getattr(e, "effective_tag_string", "") or e.tag_string
            effective_tags_text = " ".join(getattr(e, "effective_tags", getattr(e, "tags", [])))
            if (q in e.form.lower() or q in e.tag_string.lower()
                    or q in effective_tag_string.lower()
                    or q in effective_tags_text.lower()
                    or q in e.description.lower() or q in e.lexicon.lower()):
                out.append(e)
    return out


def _attestation_counts(
    entries: Sequence[LexemeEntry] | Sequence[MorphEntry],
    attestation_payload: dict,
) -> tuple[int, int]:
    attested = sum(1 for entry in entries if _entry_attestation(entry, attestation_payload) is not None)
    return attested, max(0, len(entries) - attested)


def _filter_by_attestation(
    entries: Sequence[LexemeEntry] | Sequence[MorphEntry],
    status: str,
    attestation_payload: dict,
) -> list:
    if status == "Attested":
        return [entry for entry in entries if _entry_attestation(entry, attestation_payload) is not None]
    if status == "Unattested":
        return [entry for entry in entries if _entry_attestation(entry, attestation_payload) is None]
    return list(entries)


def _selection_key(entry_type: str, tab_idx: int) -> str:
    return f"dict_selected_{entry_type}_{tab_idx}"


def _get_selected_entry(
    entries: Sequence[LexemeEntry] | Sequence[MorphEntry],
    selected_fp: str | None,
):
    if not selected_fp:
        return None
    for entry in entries:
        if entry.fingerprint == selected_fp:
            return entry
    return None


def _pick_entry(selected_key: str, fingerprint: str):
    st.session_state[selected_key] = fingerprint


def _clear_entry_selection(selected_key: str, fingerprint: str | None = None):
    st.session_state.pop(selected_key, None)
    if fingerprint:
        st.session_state.pop(f"meta_work_{fingerprint}", None)


def _render_entry_edit_button(
    entry: LexemeEntry | MorphEntry,
    *,
    selected_key: str,
    button_prefix: str,
    instance_key: str,
):
    is_selected = st.session_state.get(selected_key) == entry.fingerprint
    if st.button(
        "✓" if is_selected else "View",
        key=f"{button_prefix}_{selected_key}_{instance_key}_{entry.fingerprint}",
        type="primary" if is_selected else "secondary",
        help="Currently selected" if is_selected else "View details and editing options",
        use_container_width=True,
    ):
        _pick_entry(selected_key, entry.fingerprint)
        st.rerun()


def _render_lexeme_entry_list(
    entries: Sequence[LexemeEntry],
    *,
    badge_label: str,
    badge_color: str,
    selected_key: str,
    list_instance_key: str,
    attestation_payload: dict,
):
    for idx, entry in enumerate(entries):
        is_selected = st.session_state.get(selected_key) == entry.fingerprint
        attested = _entry_attestation(entry, attestation_payload) is not None
        row_left, row_right = st.columns([14, 2])
        with row_left:
            st.markdown(
                _render_lexeme_card(
                    entry,
                    badge_label,
                    badge_color,
                    selected=is_selected,
                    attested=attested,
                ),
                unsafe_allow_html=True,
            )
        with row_right:
            _render_entry_edit_button(
                entry,
                selected_key=selected_key,
                button_prefix="dict_edit_lex",
                instance_key=f"{list_instance_key}_{idx}",
            )


def _render_morph_entry_list(
    entries: Sequence[MorphEntry],
    *,
    selected_key: str,
    list_instance_key: str,
    attestation_payload: dict,
):
    if entries:
        st.markdown(
            '<div class="morph-list-header">'
            '<div>Effective features</div><div>Form</div><div>→ Continuation</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    for idx, entry in enumerate(entries):
        is_selected = st.session_state.get(selected_key) == entry.fingerprint
        attested = _entry_attestation(entry, attestation_payload) is not None
        row_left, row_right = st.columns([14, 2])
        with row_left:
            st.markdown(
                _render_morph_card(entry, selected=is_selected, attested=attested),
                unsafe_allow_html=True,
            )
        with row_right:
            _render_entry_edit_button(
                entry,
                selected_key=selected_key,
                button_prefix="dict_edit_morph",
                instance_key=f"{list_instance_key}_{idx}",
            )


def _render_edit_access_controls(key_prefix: str):
    if not is_logged_in():
        st.info("Log in to edit entries.")
        render_login_widget("main")
        return False

    if editing_enabled():
        return True

    st.warning("Editing is locked. Unlock it to make changes.")
    pw_key = f"dict_edit_unlock_pw_{key_prefix}"
    col_pw, col_btn = st.columns([3, 1])
    with col_pw:
        password = st.text_input("Password", type="password", key=pw_key)
    with col_btn:
        st.write("")
        if st.button("Unlock", key=f"dict_unlock_editing_{key_prefix}", use_container_width=True):
            if check_password(password or ""):
                persist_edit_unlocked(True)
                st.success("Editing unlocked")
                st.rerun()
            else:
                st.error("Incorrect password")
    if not password_configured():
        persist_edit_unlocked(True)
        return True
    return False


def _render_editor_panel(
    *,
    entries: Sequence[LexemeEntry] | Sequence[MorphEntry],
    visible_entries: Sequence[LexemeEntry] | Sequence[MorphEntry],
    selected_key: str,
    entry_type: str,
    panel_title: str,
    attestation_payload: dict,
    scope_label: str,
    show_empty: bool = True,
):
    with st.container(border=True):
        st.markdown(f"### {panel_title}")
        st.caption("Review corpus usage or edit overlay metadata. Structural FST fields still come from the `.lexc` grammar.")

        selected_fp = st.session_state.get(selected_key)
        if not selected_fp:
            if not show_empty:
                return
            st.info("Select **View** beside a dictionary entry to load it here.")
            return

        selected_entry = _get_selected_entry(entries, selected_fp)
        if selected_entry is None:
            st.warning("The selected entry is no longer available in this view.")
            if st.button("Clear selection", key=f"clear_{selected_key}"):
                _clear_entry_selection(selected_key, selected_fp)
                st.rerun()
            return

        visible_fps = {entry.fingerprint for entry in visible_entries}
        if selected_fp not in visible_fps:
            st.caption("Selected entry is hidden by the current filters, but can still be edited here.")

        header_left, header_right = st.columns([4, 1])
        with header_left:
            if isinstance(selected_entry, LexemeEntry):
                st.markdown(
                    f"**{_html.escape(selected_entry.form)}** — *{_html.escape(selected_entry.gloss)}*"
                )
            else:
                display_tag_string = getattr(selected_entry, "effective_tag_string", "") or selected_entry.tag_string
                st.markdown(
                    f"**{_html.escape(selected_entry.form)}** — `{_html.escape(display_tag_string)}`"
                )
        with header_right:
            if st.button("Close", key=f"close_{selected_key}", use_container_width=True):
                _clear_entry_selection(selected_key, selected_entry.fingerprint)
                st.rerun()

        edit_tab, usage_tab = st.tabs(["✏️ Edit overlay", "📊 Corpus usage"])
        with edit_tab:
            if _render_edit_access_controls(selected_key):
                _edit_entry_overlay(selected_entry, entry_type)
        with usage_tab:
            _render_corpus_usage(
                selected_entry,
                attestation_payload=attestation_payload,
                scope_label=scope_label,
            )


# =====================================================================
# Edit overlay dialog
# =====================================================================

def _edit_entry_overlay(entry: LexemeEntry | MorphEntry, entry_type: str):
    """Inline form to edit the DB overlay for an entry."""
    fp = entry.fingerprint
    ov = _overlays.get(fp, {})

    # Session-state key for the working metadata copy for this entry
    meta_ss_key = f"meta_work_{fp}"
    # Initialise from DB overlay whenever we (re-)open this entry
    if meta_ss_key not in st.session_state:
        saved_meta: dict[str, list[str]] = ov.get("metadata") or {}
        st.session_state[meta_ss_key] = {
            k: (vs if isinstance(vs, list) else [vs])
            for k, vs in saved_meta.items()
        }

    # Show last-edited attribution if available
    if ov.get("updated_by"):
        st.caption(
            f"Last edited by **{ov['updated_by']}** on {ov.get('updated_at', '?')}"
        )

    # ── Definition / Description + Notes (inside form so Enter == Save) ──
    with st.form(key=f"edit_{fp}"):
        if isinstance(entry, LexemeEntry):
            st.markdown(f"**{_html.escape(entry.form)}** — *{_html.escape(entry.gloss)}*")
            new_def = st.text_input(
                "Definition",
                value=ov.get("definition", "") or entry.definition,
            )
        else:
            st.markdown(
                f"**{_html.escape(entry.form)}** "
                f"`{_html.escape(entry.tag_string)}`"
            )
            new_def = st.text_input(
                "Description",
                value=ov.get("definition", "") or entry.description,
            )

        new_notes = st.text_area(
            "Notes", value=ov.get("notes", ""), height=68,
        )

        submitted = st.form_submit_button("💾 Save")
        if submitted:
            dict_store.upsert_overlay(
                fp,
                entry_type=entry_type,
                definition=new_def,
                metadata=dict(st.session_state[meta_ss_key]),
                notes=new_notes if new_notes else None,
                user=get_username(),
            )
            st.success("Saved!")
            # Drop session state so next open re-reads from DB
            del st.session_state[meta_ss_key]
            _overlays.update(dict_store.get_all_overlays())
            st.rerun()

    # ── Metadata editor (outside form so add/delete buttons work) ────────
    st.markdown("**Metadata tags**")

    working_meta: dict[str, list[str]] = st.session_state[meta_ss_key]

    if working_meta:
        for tag_key in list(working_meta.keys()):
            vals = working_meta[tag_key]
            col_tag, col_del = st.columns([5, 1])
            with col_tag:
                st.markdown(
                    f"`{_html.escape(tag_key)}` → "
                    + ",  ".join(f"**{_html.escape(v)}**" for v in vals)
                )
            with col_del:
                if st.button("✕", key=f"del_meta_{fp}_{tag_key}", help=f"Remove '{tag_key}'"):
                    del st.session_state[meta_ss_key][tag_key]
                    st.rerun()
    else:
        st.caption("No metadata tags yet.")

    # Add a single new key : value(s) pair
    with st.expander("➕ Add metadata tag", expanded=not bool(working_meta)):
        col_k, col_v, col_add = st.columns([2, 3, 1])
        with col_k:
            new_key = st.text_input(
                "Key", placeholder="e.g. origin", key=f"mk_{fp}",
                label_visibility="collapsed",
            )
        with col_v:
            new_val = st.text_input(
                "Value(s)", placeholder="e.g. Nahuatl", key=f"mv_{fp}",
                label_visibility="collapsed",
            )
        with col_add:
            if st.button("Add", key=f"add_meta_{fp}"):
                k = new_key.strip()
                v = new_val.strip()
                if k and v:
                    vals_list = [x.strip() for x in v.split(",") if x.strip()]
                    st.session_state[meta_ss_key][k] = vals_list
                    st.rerun()
                else:
                    st.warning("Both key and value are required.")


# =====================================================================
# Render each tab
# =====================================================================

for tab_idx, (st_tab, tab_cfg) in enumerate(zip(st_tabs, tabs_config)):
    color = _PALETTE[tab_idx % len(_PALETTE)]

    with st_tab:
        if tab_cfg.tab_type == "lexeme":
            # ── LEXEME TAB ──────────────────────────────────────────
            entries = _tab_lexemes(tab_cfg, inv)
            tab_lexicon_names = _tab_lexicons(tab_cfg, inv)

            col_search, col_lex, col_group, col_status = st.columns([3, 2, 2, 2])
            with col_search:
                lex_query = st.text_input(
                    "🔍 Search",
                    placeholder="Type a word, gloss, or definition…",
                    key=f"dict_lex_search_{tab_idx}",
                )
            with col_lex:
                selected_lexicons = st.multiselect(
                    "Lexicon",
                    options=tab_lexicon_names,
                    default=[],
                    key=f"dict_lex_lx_{tab_idx}",
                    placeholder="All lexicons",
                )
            with col_group:
                group_mode = st.selectbox(
                    "Group by",
                    options=["None", "Concept (English gloss)", "Lexicon"],
                    key=f"dict_lex_group_{tab_idx}",
                )
            with col_status:
                lex_status = st.pills(
                    "Corpus status",
                    options=["All", "Attested", "Unattested"],
                    default="All",
                    key=f"dict_lex_status_{tab_idx}",
                )

            filtered: list[LexemeEntry] = _filter_entries(entries, lex_query)  # type: ignore[assignment]
            if selected_lexicons:
                lex_set = set(selected_lexicons)
                filtered = [e for e in filtered if e.lexicon in lex_set]
            filtered = _filter_by_attestation(filtered, lex_status or "All", attestation_payload)

            sorted_entries = sorted(filtered, key=lambda x: x.form.lower())
            attested_count, unattested_count = _attestation_counts(sorted_entries, attestation_payload)
            selected_key = _selection_key("lexeme", tab_idx)
            list_col, editor_col = st.columns([5, 3], gap="large")

            with list_col:
                st.caption("Use **View** beside any entry to load details, corpus usage, and overlay editing.")
                st.caption(
                    f"Showing **{len(sorted_entries)}** of {len(entries)} entries · "
                    f"**{attested_count}** attested · **{unattested_count}** unattested"
                )

                if not sorted_entries:
                    st.info("No entries match the current filters.")
                elif group_mode == "None":
                    # ── Alphabetical letter navigation ───────────────
                    if _ALPHABET:
                        letter_groups: dict[str, list[LexemeEntry]] = defaultdict(list)
                        for e in sorted_entries:
                            letter_groups[_classify_letter(e.form)].append(e)

                        active_letters = [l for l in _ALPHABET if l in letter_groups]
                        if "…" in letter_groups:
                            active_letters.append("…")

                        pill_labels = [
                            f"{l} ({len(letter_groups[l])})" for l in active_letters
                        ]

                        letter_key = f"dict_letter_{tab_idx}"
                        selected_pill = st.pills(
                            "Browse by letter",
                            options=pill_labels,
                            key=letter_key,
                            default=pill_labels[0] if pill_labels else None,
                        )

                        pill_to_letter = dict(zip(pill_labels, active_letters))
                        sel_letter = pill_to_letter.get(selected_pill)  # type: ignore[arg-type]

                        if sel_letter:
                            page_entries = letter_groups[sel_letter]
                        else:
                            page_entries = sorted_entries

                        _render_lexeme_entry_list(
                            page_entries,
                            badge_label=tab_cfg.label,
                            badge_color=color,
                            selected_key=selected_key,
                            list_instance_key=f"lex_tab_{tab_idx}_letter_{sel_letter or 'all'}",
                            attestation_payload=attestation_payload,
                        )
                    else:
                        _render_lexeme_entry_list(
                            sorted_entries,
                            badge_label=tab_cfg.label,
                            badge_color=color,
                            selected_key=selected_key,
                            list_instance_key=f"lex_tab_{tab_idx}_all",
                            attestation_payload=attestation_payload,
                        )
                elif group_mode == "Concept (English gloss)":
                    by_gloss = group_lexemes_by_gloss(sorted_entries)
                    for gloss_key in sorted(by_gloss.keys()):
                        group = by_gloss[gloss_key]
                        label = gloss_key if gloss_key != "(no gloss)" else "— no gloss —"
                        with st.expander(f"{label} ({len(group)})", expanded=False):
                            _render_lexeme_entry_list(
                                sorted(group, key=lambda x: x.form.lower()),
                                badge_label=tab_cfg.label,
                                badge_color=color,
                                selected_key=selected_key,
                                list_instance_key=f"lex_tab_{tab_idx}_gloss_{gloss_key}",
                                attestation_payload=attestation_payload,
                            )
                elif group_mode == "Lexicon":
                    for lex_name in tab_lexicon_names:
                        group = [e for e in sorted_entries if e.lexicon == lex_name]
                        if not group:
                            continue
                        with st.expander(f"{lex_name} ({len(group)})", expanded=True):
                            _render_lexeme_entry_list(
                                sorted(group, key=lambda x: x.form.lower()),
                                badge_label=tab_cfg.label,
                                badge_color=color,
                                selected_key=selected_key,
                                list_instance_key=f"lex_tab_{tab_idx}_lex_{lex_name}",
                                attestation_payload=attestation_payload,
                            )

            with editor_col:
                _render_editor_panel(
                    entries=entries,
                    visible_entries=sorted_entries,
                    selected_key=selected_key,
                    entry_type="lexeme",
                    panel_title="🔎 Selected entry",
                    attestation_payload=attestation_payload,
                    scope_label=_attestation_scope_label,
                )

        else:
            # ── MORPHOLOGY TAB ──────────────────────────────────────
            morphs = _tab_morphs(tab_cfg, inv)
            tab_lexicon_names = _tab_lexicons(tab_cfg, inv)

            col_msearch, col_mlex, col_mstatus = st.columns([3, 2, 2])
            with col_msearch:
                morph_query = st.text_input(
                    "🔍 Search morphology",
                    placeholder="Type a tag, effective feature, form, or description…",
                    key=f"dict_morph_search_{tab_idx}",
                )
            with col_mlex:
                selected_morph_lx = st.multiselect(
                    "Lexicon",
                    options=tab_lexicon_names,
                    default=[],
                    key=f"dict_morph_lex_{tab_idx}",
                    placeholder="All lexicons",
                )
            with col_mstatus:
                morph_status = st.pills(
                    "Corpus status",
                    options=["All", "Attested", "Unattested"],
                    default="All",
                    key=f"dict_morph_status_{tab_idx}",
                )

            filtered_m: list[MorphEntry] = _filter_entries(morphs, morph_query)  # type: ignore[assignment]
            if selected_morph_lx:
                m_set = set(selected_morph_lx)
                filtered_m = [m for m in filtered_m if m.lexicon in m_set]
            filtered_m = _filter_by_attestation(filtered_m, morph_status or "All", attestation_payload)
            mattested_count, munattested_count = _attestation_counts(filtered_m, attestation_payload)
            selected_key = _selection_key("morph", tab_idx)
            list_col, editor_col = st.columns([5, 3], gap="large")

            with list_col:
                st.caption("Use **View** beside any row to load effective features, corpus usage, and overlay editing.")
                st.caption(
                    f"Showing **{len(filtered_m)}** of {len(morphs)} morphemes · "
                    f"**{mattested_count}** attested · **{munattested_count}** unattested"
                )

                if not filtered_m:
                    st.info("No morphemes match the current filters.")
                else:
                    by_lex = group_morphology_by_lexicon(filtered_m)
                    for lex_name in tab_lexicon_names:
                        if lex_name not in by_lex:
                            continue
                        group = by_lex[lex_name]
                        with st.expander(f"**{lex_name}** ({len(group)} entries)", expanded=False):
                            _render_morph_entry_list(
                                group,
                                selected_key=selected_key,
                                list_instance_key=f"morph_tab_{tab_idx}_lex_{lex_name}",
                                attestation_payload=attestation_payload,
                            )

            with editor_col:
                _render_editor_panel(
                    entries=morphs,
                    visible_entries=filtered_m,
                    selected_key=selected_key,
                    entry_type="morph",
                    panel_title="🔎 Selected morpheme",
                    attestation_payload=attestation_payload,
                    scope_label=_attestation_scope_label,
                )
