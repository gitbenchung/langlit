# pages/02_Search.py
import html
import json
import re
import time
import unicodedata
import pandas as pd
import streamlit as st

from corpus_loader import load_corpus
from engine.fst.lexc_parser import parse_lexc, deduplicate_lexemes
from engine.search import (
    normalize_morph, normalize_tag, normalize_token,
    labeled_annotations, count_gold_morphemes, summarize_gold_interps,
    build_morph_index, build_tag_index, build_token_index,
    build_morph_position_index, build_gloss_table,
    parse_morph_query, slots_to_constraints,
    context_sensitive_search, ordered_search,
    compatible_corpus_morphemes, text_search, tag_search,
    execute_query, compute_facets,
    MorphSlot, SearchQuery, SearchResult,
    TAG_CATEGORIES, build_family_hint_map, build_morph_signature_key, split_morph_signature_key,
)
from ui.auth import get_username, is_logged_in, render_login_widget
from models.claims import Evidence, CLAIM_CATEGORIES, CLAIM_STATUSES
from storage import get_claim_store
from ui.igt_data import extract_igt_data
from ui.igt import build_igt_html
from ui.tag_styles import build_tag_glossary
from ui.styles import inject_styles
from ui.multi_search import (
    MAX_SEARCHES,
    apply_set_op,
    highlight_multi,
    merge_results,
    next_search_id,
    palette_color,
    palette_index,
)

try:
    from config import TAGS_LIST_TEXT, DICTIONARY_TABS, LEXC_GRAMMAR_PATH, SPECIALS_PHON, SPECIALS_INFIX
except Exception:
    TAGS_LIST_TEXT = ""
    DICTIONARY_TABS = []
    LEXC_GRAMMAR_PATH = "fst/grammar.lexc"
    SPECIALS_PHON = set()
    SPECIALS_INFIX = set()

try:
    from config import EMBED_MODEL_SEARCH, LINGUISTIC_FONT_FAMILY
except ImportError:
    EMBED_MODEL_SEARCH = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    LINGUISTIC_FONT_FAMILY = "'Charis SIL', 'Doulos SIL', Georgia, serif"

try:
    from streamlit_sortables import sort_items
except Exception:  # optional drag/drop component; native controls remain usable
    sort_items = None

st.set_page_config(page_title="Search Corpus", page_icon="\U0001f50d", layout="wide")

inject_styles(
    "style.css",
    "style_search.css",
    "style_igt.css",
    replacements={
        "style_search.css": {
            "'Charis SIL', 'Doulos SIL', Georgia, serif": LINGUISTIC_FONT_FAMILY,
        }
    },
)

# --- Embedding libs (optional) ---
try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
except Exception:
    SentenceTransformer = None
    np = None

# ── Load corpus & build indexes ──

corpus = load_corpus()
_TAG_GLOSSARY = build_tag_glossary(TAGS_LIST_TEXT)
_DEFAULT_EMBED_MODEL = EMBED_MODEL_SEARCH


@st.cache_data(show_spinner=False)
def _load_dictionary_inventory(path: str):
    inv = parse_lexc(path, specials=SPECIALS_PHON | SPECIALS_INFIX)
    inv.lexemes = deduplicate_lexemes(inv.lexemes)
    return inv


@st.cache_data(show_spinner=False)
def _build_morph_family_hints():
    inv = _load_dictionary_inventory(str(LEXC_GRAMMAR_PATH))
    rows: list[dict] = []
    if DICTIONARY_TABS:
        for tab in DICTIONARY_TABS:
            if getattr(tab, "tab_type", "") == "lexeme":
                lexicons = set(tab.lexicons) if getattr(tab, "lexicons", None) else set(inv.lexeme_lexicons)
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
                lexicons = set(tab.lexicons) if getattr(tab, "lexicons", None) else set(inv.morphology_lexicons)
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
    else:
        for entry in inv.lexemes:
            rows.append({
                "form": entry.form,
                "family": entry.lexicon,
                "subtype": normalize_morph(entry.gloss or entry.lexicon).replace(" ", "+") or "default",
                "label": f"{entry.form} · {entry.lexicon} · {entry.gloss or entry.lexicon}",
                "features": " ".join(x for x in [entry.gloss, entry.definition, " ".join(entry.tags)] if x),
            })
        for entry in inv.morphology:
            effective_tags = getattr(entry, "effective_tags", getattr(entry, "tags", []))
            feature_string = getattr(entry, "effective_tag_string", "") or entry.tag_string
            subtype_src = feature_string or entry.continuation or entry.lexicon or entry.description or "default"
            subtype = normalize_morph(subtype_src).replace(" ", "+") or "default"
            detail = feature_string or entry.continuation or entry.lexicon or entry.description or "default"
            rows.append({
                "form": entry.form,
                "family": "Morphology",
                "subtype": subtype,
                "label": f"{entry.form} · Morphology · {detail}",
                "features": " ".join(x for x in [feature_string, entry.continuation, entry.lexicon, entry.description, " ".join(effective_tags or entry.tags)] if x),
            })
    return build_family_hint_map(rows)


_MORPH_FAMILY_HINTS = _build_morph_family_hints()


@st.cache_data(show_spinner=False)
def _build_morph_index(include_candidates: bool = False):
    return build_morph_index(
        corpus.data,
        include_candidates,
        family_hints_by_form=_MORPH_FAMILY_HINTS,
    )


@st.cache_data(show_spinner=False)
def _build_tag_index():
    return build_tag_index(corpus.data)


@st.cache_data(show_spinner=False)
def _build_token_index(include_candidates: bool = False):
    return build_token_index(corpus.data, include_candidates)


@st.cache_data(show_spinner=False)
def _build_morph_pos_index(include_candidates: bool = False):
    return build_morph_position_index(
        corpus.data,
        include_candidates,
        family_hints_by_form=_MORPH_FAMILY_HINTS,
    )


@st.cache_data(show_spinner=False)
def _build_gloss_table():
    return build_gloss_table(corpus.data)


@st.cache_resource
def _load_embedder(model_name: str):
    if SentenceTransformer is None:
        raise RuntimeError("sentence-transformers is not installed.")
    return SentenceTransformer(model_name)


@st.cache_data(show_spinner=False)
def _compute_gloss_embeddings(glosses: list[str], model_name: str):
    if SentenceTransformer is None or np is None:
        return None
    model = _load_embedder(model_name)
    embs = model.encode(glosses, show_progress_bar=False, normalize_embeddings=True)
    return np.asarray(embs, dtype="float32")


morph_index, morph_display, morph_df = _build_morph_index(False)
tag_index_all, tag_index_by_cat, tag_df_by_cat, tag_df_any = _build_tag_index()
token_index, token_display, token_df = _build_token_index(False)


# ── Collection state ──

if "collected_utterances" not in st.session_state:
    st.session_state["collected_utterances"] = {}


def _collect(uid: int):
    coll = st.session_state.setdefault("collected_utterances", {})
    if uid in coll or uid < 0 or uid >= len(corpus.data or []):
        return
    utt = corpus.data[uid]
    surface = getattr(utt, "surface", getattr(getattr(utt, "stanza", None), "surface", "")) or ""
    gloss = getattr(utt, "gloss", "") or ""
    coll[uid] = {"surface": surface[:100], "gloss": gloss[:100]}


def _uncollect(uid: int):
    st.session_state.setdefault("collected_utterances", {}).pop(uid, None)


def _collect_all(uids: list):
    for uid in uids:
        _collect(uid)
    st.toast(f"Collected {len(uids)} utterance(s)")


def _clear_collection():
    st.session_state["collected_utterances"] = {}
    st.toast("Collection cleared")


# ── Claim linking dialog ──

@st.dialog("Link to Claim")
def link_to_claim_dialog(uids: list):
    if not is_logged_in():
        st.error("Please log in to link evidence to claims")
        return
    st.markdown(f"**Linking {len(uids)} utterance(s) as evidence**")
    with st.expander("View utterances", expanded=len(uids) <= 3):
        for uid in uids[:15]:
            utt = corpus.data[uid]
            surface = (getattr(utt, "surface", "") or "")[:60]
            gloss = (getattr(utt, "gloss", "") or "")[:60]
            st.markdown(f"**#{uid}**: {surface} — *{gloss}*")
        if len(uids) > 15:
            st.caption(f"... and {len(uids) - 15} more")
    store = get_claim_store()
    claims = store.get_all_claims()
    if not claims:
        st.warning("No claims exist yet. Create one on the **Claims** page.")
        return
    claim_options = {
        c.id: f"{CLAIM_STATUSES[c.status]['icon']} {c.title} ({CLAIM_CATEGORIES[c.category]['name']})"
        for c in claims
    }
    selected_id = st.selectbox(
        "Claim", list(claim_options.keys()),
        format_func=lambda x: claim_options[x], key="dlg_claim_select",
    )
    evidence_type = st.radio(
        "Evidence type", ["supports", "contradicts", "neutral"],
        format_func=lambda x: {"supports": "Supports", "contradicts": "Contradicts", "neutral": "Neutral"}[x],
        horizontal=True, key="dlg_evidence_type",
    )
    note = st.text_area("Note", placeholder="How does this evidence relate to the claim?", key="dlg_evidence_note")
    if st.button(f"Link {len(uids)} item(s)", type="primary", use_container_width=True):
        if not note.strip():
            st.error("Please add a note")
        else:
            claim = store.get_claim(selected_id)
            for uid in uids:
                utt = corpus.data[uid]
                surface = (getattr(utt, "surface", "") or "")[:100]
                gloss = (getattr(utt, "gloss", "") or "")[:100]
                evidence = Evidence.create(
                    utterance_id=uid, evidence_type=evidence_type, note=note,
                    added_by=get_username(),
                    surface_preview=surface, gloss_preview=gloss,
                )
                claim.add_evidence(evidence)
            store.update_claim(claim)
            st.toast(f"Linked {len(uids)} item(s) to: {claim.title[:30]}...")
            st.rerun()


# ── Result rendering ──

def render_example_card(uid, surface, gloss, highlight_terms=None,
                        score=None, morph_count=None,
                        linked_to_claim=False,
                        highlight_map=None,
                        highlight_morph_map=None,
                        search_chips=None):
    """Render one result card.

    `highlight_map`: optional dict[search_id -> list[term]]. When provided,
    multiple terms get colored per-search via `<span class="hl-search-X">`.
    `highlight_terms` (legacy flat list) is supported for back-compat — it
    gets wrapped as `{"_default": [...]}` and styled with browser-default
    `<mark>`.

    `search_chips`: optional list of search ids ("A", "B", …) to render as
    color-coded chips next to the id badge.
    """
    display_surface = surface
    display_gloss = gloss
    if highlight_morph_map:
        display_surface = _highlight_indexed_morph_surface(surface, corpus.data[uid], highlight_morph_map)
        if highlight_map:
            clean_map = {sid: [t for t in terms if t]
                         for sid, terms in highlight_map.items()
                         if terms}
            display_gloss = highlight_multi(display_gloss, clean_map)
    elif highlight_map:
        # Filter empty term lists so we don't emit zero-width matches.
        clean_map = {sid: [t for t in terms if t]
                     for sid, terms in highlight_map.items()
                     if terms}
        display_surface = highlight_multi(display_surface, clean_map)
        display_gloss = highlight_multi(display_gloss, clean_map)
    elif highlight_terms:
        for term in highlight_terms:
            if term:
                pattern = re.compile(re.escape(term), re.IGNORECASE)
                display_surface = pattern.sub(f"<mark>{term}</mark>", display_surface)
                display_gloss = pattern.sub(f"<mark>{term}</mark>", display_gloss)

    chip_html = ""
    if search_chips:
        chip_html = " ".join(
            f"<span class='search-chip search-chip-{sid}'>{sid}</span>"
            for sid in search_chips
        )
    id_badge = f"<span class='example-id-badge'>#{uid}</span>"
    score_html = f"<span class='example-score'>Score: {score:.2f}</span> " if score is not None else ""
    morph_badge = f"<span class='example-morph-count'>{morph_count} morphs</span> " if morph_count is not None else ""
    claim_badge = "<span class='example-claim-badge'>Linked</span> " if linked_to_claim else ""
    st.markdown(f"""
    <div class='example-card'>
        <div class='example-badges'>
            {chip_html} {id_badge} {score_html} {morph_badge} {claim_badge}
        </div>
        <div class='example-surface'>{display_surface}</div>
        <div class='example-gloss'>'{display_gloss}'</div>
    </div>
    """, unsafe_allow_html=True)


def _interp_morph_keys(interp) -> set[str]:
    keys: set[str] = set()
    try:
        for const in interp.constituents:
            for morph in const.morphemes:
                if morph.morphologics:
                    keys.add(build_morph_signature_key(
                        morph.morphologics,
                        getattr(morph, "meaning", "") or "",
                        _MORPH_FAMILY_HINTS,
                    ))
    except Exception:
        return keys
    return keys


def _surface_word_spans(surface: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", surface or "")]


def _highlight_indexed_morph_surface(surface: str, utt, morph_map: dict[str, set[str]]) -> str:
    """Highlight only surface spans whose annotations contain selected morphs.

    This avoids naive single-character highlighting such as marking every `m`
    in an utterance when the selected catalog item is a specific indexed
    morpheme like `m [S.O.3P]`.
    """
    if not surface or not morph_map:
        return surface
    word_spans = _surface_word_spans(surface)
    spans: list[tuple[int, int, str]] = []
    stz = getattr(utt, "stanza", None)
    if not stz:
        return html.escape(surface)
    for sid, selected in morph_map.items():
        selected_keys = set(selected or set())
        if not selected_keys:
            continue
        for analysis in getattr(stz, "analyses", []) or []:
            start = getattr(analysis, "start", None)
            end = getattr(analysis, "end", None)
            if start is None or end is None or start < 0 or end <= start or end > len(word_spans):
                continue
            for ann in labeled_annotations(analysis, True):
                interp = getattr(ann, "interpretation", None)
                if interp and (_interp_morph_keys(interp) & selected_keys):
                    spans.append((word_spans[start][0], word_spans[end - 1][1], sid))
                    break

    if not spans:
        return html.escape(surface)
    spans.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    merged: list[tuple[int, int, str]] = []
    last_end = -1
    for start, end, sid in spans:
        if start < last_end:
            continue
        merged.append((start, end, sid))
        last_end = end

    out: list[str] = []
    cursor = 0
    for start, end, sid in merged:
        out.append(html.escape(surface[cursor:start]))
        out.append(f'<span class="hl-search hl-search-{sid} morph-span-hit">')
        out.append(html.escape(surface[start:end]))
        out.append("</span>")
        cursor = end
    out.append(html.escape(surface[cursor:]))
    return "".join(out)


def _morph_option_label(key: str, display: dict[str, set[str]]) -> str:
    """Human-friendly label for a morpheme signature key."""
    if not key:
        return ""
    return next(iter(display.get(key, {key})))


def _morph_row_label(row: pd.Series) -> str:
    parts = [str(row.get("morph") or row.get("form") or row.get("morph_key") or "")]
    context = " · ".join(
        str(row.get(col) or "")
        for col in ("family", "subtype")
        if str(row.get(col) or "").strip()
    )
    count = row.get("count", "")
    if context:
        parts.append(context)
    if count != "":
        parts.append(f"{int(count)} utterance{'s' if int(count) != 1 else ''}")
    return " — ".join(parts)


def _chip(text: str, kind: str = "neutral") -> str:
    """Small non-interactive chip used to summarize active query state."""
    return f"<span class='query-chip query-chip-{kind}'>{html.escape(str(text))}</span>"


def _filter_catalog_options(query: str, include_candidates: bool):
    """Return prefix-matching morpheme catalog rows for the omnibox.

    Matching is intentionally start-to-finish from the beginning of the
    indexed morpheme form, not a broad "contains" search. This makes typing
    predictable: `m` shows morphemes beginning with `m`, not every morpheme
    whose label contains an `m` somewhere in its family/subtype description.
    """
    if not query.strip():
        return [], {}
    _idx, display, df = _build_morph_index(include_candidates)
    if df.empty:
        return [], display
    df = df.copy()
    df["label"] = df.apply(_morph_row_label, axis=1)
    q = normalize_morph(query.strip())
    starts = (
        df["morph"].fillna("").map(normalize_morph).str.startswith(q)
        | df["form"].fillna("").map(normalize_morph).str.startswith(q)
    )
    return list(df[starts].to_dict("records")), display


def _filter_tag_options(query: str, category: str = "Any", limit: int = 6) -> list[str]:
    """Return matching tag labels for the omnibox."""
    if not query.strip():
        return []
    df = tag_df_any if category == "Any" else tag_df_by_cat.get(category, pd.DataFrame(columns=["tag"]))
    if df.empty or "tag" not in df:
        return []
    q = query.strip().lower()
    tags = [str(t) for t in df["tag"].tolist()]
    return [t for t in tags if q in t.lower()][:limit]


def _add_morph_condition(fs: dict, key: str, operator: str = "AND") -> None:
    slots: list[MorphSlot] = fs.setdefault("slots", [])
    if not any(s.primary == key and s.operator == operator for s in slots):
        slots.append(MorphSlot(primary=key, alternatives=[], operator=operator))
    fs["builder_input"] = ""


def _add_tag_condition(fs: dict, tag: str, include: bool = True) -> None:
    field = "include_tags" if include else "exclude_tags"
    tags = fs.setdefault(field, [])
    if tag not in tags:
        tags.append(tag)
    fs["builder_input"] = ""


def _morph_condition_label(slot: MorphSlot, display: dict[str, set[str]], idx: int | None = None) -> str:
    role = "exclude" if slot.operator == "NOT" else "require"
    prefix = f"{idx + 1}. " if idx is not None else ""
    return f"{prefix}{role}: {_morph_option_label(slot.primary, display)}"


def _tag_condition_label(tag: str, include: bool = True) -> str:
    return f"{'require' if include else 'exclude'} tag: {tag}"


def _describe_search(fs: dict, display_lookup: dict[str, set[str]]) -> tuple[str, str]:
    """Return lay explanation and compact formula for the active query."""
    text = (fs.get("text") or fs.get("builder_input") or "").strip()
    mode = fs.get("mode", "Contains")
    fields = fs.get("fields") or ["Surface", "Gloss"]
    slots: list[MorphSlot] = fs.get("slots") or []
    inc_slots = [s for s in slots if s.primary and s.operator != "NOT"]
    exc_slots = [s for s in slots if s.primary and s.operator == "NOT"]
    inc_tags = fs.get("include_tags") or []
    exc_tags = fs.get("exclude_tags") or []
    ordering = fs.get("ordering", "Unordered")

    explanations: list[str] = []
    formula_parts: list[str] = []
    if inc_slots:
        names = [_morph_option_label(s.primary, display_lookup) for s in inc_slots]
        if ordering == "Adjacent" and len(names) > 1:
            explanations.append("first find an analysis containing this exact adjacent morpheme sequence: " + " → ".join(names))
            formula_parts.append("ADJACENT(" + " → ".join(names) + ")")
        elif ordering == "Relative order" and len(names) > 1:
            explanations.append("first find an analysis containing these morphemes in this order, with gaps allowed: " + " → ".join(names))
            formula_parts.append("ORDERED(" + " … ".join(names) + ")")
        else:
            explanations.append("first find an analysis containing all these morphemes anywhere: " + ", ".join(names))
            formula_parts.append("MORPHEMES(" + " AND ".join(names) + ")")
    if text:
        explanations.append(
            f"then independently filter those utterances by {mode.lower()} text “{text}” in {', '.join(fields).lower()}"
        )
        formula_parts.append(f"TEXT[{mode}:{text}]")
    if exc_slots:
        names = [_morph_option_label(s.primary, display_lookup) for s in exc_slots]
        explanations.append("exclude utterances containing: " + ", ".join(names))
        formula_parts.append("NOT MORPHEMES(" + " OR ".join(names) + ")")
    if inc_tags:
        explanations.append("require utterance-level tags: " + ", ".join(inc_tags))
        formula_parts.append("TAGS(" + " AND ".join(inc_tags) + ")")
    if exc_tags:
        explanations.append("exclude utterances with tags: " + ", ".join(exc_tags))
        formula_parts.append("NOT TAGS(" + " OR ".join(exc_tags) + ")")
    if not explanations:
        return "No search conditions yet.", "∅"
    return "This search will " + "; ".join(explanations) + ".", " ∩ ".join(formula_parts)


def _move_required_slot(fs: dict, required_index: int, delta: int) -> None:
    """Move a required morpheme within the sequence lane, preserving exclusions."""
    slots: list[MorphSlot] = list(fs.get("slots") or [])
    required_positions = [i for i, slot in enumerate(slots) if slot.primary and slot.operator != "NOT"]
    target_index = required_index + delta
    if required_index < 0 or target_index < 0 or required_index >= len(required_positions) or target_index >= len(required_positions):
        return
    pos_a = required_positions[required_index]
    pos_b = required_positions[target_index]
    slots[pos_a], slots[pos_b] = slots[pos_b], slots[pos_a]
    fs["slots"] = slots


def _new_filter(filter_type: str = "Sequence") -> dict:
    """Create one visual filter container for the modern search canvas."""
    fid = f"F{int(time.time() * 1000)}"
    return {
        "id": fid,
        "type": filter_type,
        "op": "AND",
        "ordering": "Adjacent" if filter_type == "Sequence" else "Unordered",
        "match": "All",
        "slots": [],
        "composer_text": "",
        "composer_kind": "Text",
        "composer_field": "Surface",
        "composer_nonce": 0,
    }


def _ensure_filter_state(fs: dict) -> None:
    """Initialize/migrate the search state into abstract filter containers."""
    if isinstance(fs.get("filters"), list):
        return
    fs.setdefault("include_candidates", True)
    fs.setdefault("tag_category", "Any")
    filters: list[dict] = []
    legacy_slots = list(fs.get("slots") or [])
    required = [s for s in legacy_slots if s.primary and s.operator != "NOT"]
    excluded = [s for s in legacy_slots if s.primary and s.operator == "NOT"]
    if required:
        filters.append({
            "id": "F1",
            "type": "Sequence",
            "op": "AND",
            "ordering": "Adjacent",
            "match": "All",
            "slots": [{"kind": "morph", "value": s.primary, "field": "Surface"} for s in required],
            "composer_text": "",
            "composer_kind": "Morpheme",
            "composer_field": "Surface",
            "composer_nonce": 0,
        })
    utterance_slots: list[dict] = []
    if fs.get("text"):
        kind = "semantic" if fs.get("mode") == "Semantic" else ("regex" if fs.get("mode") == "Regex" else "text")
        field = "Normalized" if "Normalized" in (fs.get("fields") or []) else "Surface"
        utterance_slots.append({"kind": kind, "value": fs.get("text"), "field": field})
    utterance_slots.extend({"kind": "morph", "value": s.primary, "field": "Surface"} for s in excluded)
    utterance_slots.extend({"kind": "tag", "value": t, "field": "Any"} for t in (fs.get("include_tags") or []))
    utterance_slots.extend({"kind": "tag", "value": t, "field": "Any", "negated": True} for t in (fs.get("exclude_tags") or []))
    if utterance_slots:
        filters.append({
            "id": "F2" if filters else "F1",
            "type": "Utterance",
            "op": "AND",
            "ordering": "Unordered",
            "match": "All",
            "slots": utterance_slots,
            "composer_text": "",
            "composer_kind": "Text",
            "composer_field": "Surface",
            "composer_nonce": 0,
        })
    fs["filters"] = filters or [_new_filter("Sequence")]


def _filter_has_slots(flt: dict) -> bool:
    return bool(flt.get("slots"))


def _slot_label(slot: dict, display_lookup: dict[str, set[str]]) -> str:
    kind = (slot.get("kind") or "text").lower()
    value = str(slot.get("value") or "")
    field = slot.get("field") or "Surface"
    prefix = "NOT " if slot.get("negated") else ""
    if kind == "morph":
        return prefix + _morph_option_label(value, display_lookup)
    if kind == "tag":
        return prefix + f"tag: {value}"
    if kind == "regex":
        return prefix + f"/{value}/ in {field.lower()}"
    if kind == "semantic":
        return prefix + f"meaning like “{value}”"
    return prefix + f"{field.lower()} contains “{value}”"


def _filter_summary(flt: dict, display_lookup: dict[str, set[str]]) -> tuple[str, str]:
    slots = flt.get("slots") or []
    labels = [_slot_label(slot, display_lookup) for slot in slots]
    ftype = flt.get("type", "Sequence")
    if not labels:
        if ftype == "Sequence":
            return "Empty sequence filter.", "SEQUENCE(∅)"
        return "Empty utterance filter.", "UTTERANCE(∅)"
    if ftype == "Sequence":
        ordering = flt.get("ordering", "Relative order")
        if ordering == "Adjacent":
            return "match this exact adjacent sequence: " + " → ".join(labels), "ADJACENT(" + " → ".join(labels) + ")"
        if ordering == "Relative order":
            return "match these slots in order, allowing words or morphemes between them: " + " → ".join(labels), "ORDERED(" + " … ".join(labels) + ")"
        return "match all these sequence slots anywhere in the utterance: " + ", ".join(labels), "SEQUENCE-ANYWHERE(" + " AND ".join(labels) + ")"
    joiner = " OR " if flt.get("match") == "Any" else " AND "
    prose = "match any" if flt.get("match") == "Any" else "match all"
    return f"{prose} utterance-level conditions: " + ", ".join(labels), "UTTERANCE(" + joiner.join(labels) + ")"


def _search_filter_signature(fs: dict) -> str:
    """Stable signature for auto-running when actual filters change."""
    _ensure_filter_state(fs)
    filters: list[dict] = []
    for flt in fs.get("filters", []) or []:
        filters.append({
            "type": flt.get("type", "Sequence"),
            "op": flt.get("op", "AND"),
            "ordering": "Adjacent" if flt.get("type") == "Sequence" else flt.get("ordering", "Unordered"),
            "match": flt.get("match", "All"),
            "slots": [
                {
                    "kind": slot.get("kind", "text"),
                    "value": slot.get("value", ""),
                    "field": slot.get("field", "Surface"),
                    "negated": bool(slot.get("negated")),
                }
                for slot in (flt.get("slots") or [])
            ],
        })
    payload = {
        "filters": filters,
        "include_candidates": bool(fs.get("include_candidates", True)),
        "tag_category": fs.get("tag_category", "Any"),
        "sem_model": fs.get("sem_model", _DEFAULT_EMBED_MODEL),
        "sem_topk": int(fs.get("sem_topk", 20)),
        "sem_min": float(fs.get("sem_min", 0.3)),
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _describe_filter_search(fs: dict, display_lookup: dict[str, set[str]]) -> tuple[str, str]:
    _ensure_filter_state(fs)
    filters = [f for f in fs.get("filters", []) if _filter_has_slots(f)]
    if not filters:
        return "No search filters yet. Add a Sequence or Utterance filter, then add chips.", "∅"
    prose_parts: list[str] = []
    formula_parts: list[str] = []
    for i, flt in enumerate(filters):
        prose, formula = _filter_summary(flt, display_lookup)
        op = flt.get("op", "AND") if i > 0 else "START"
        if i == 0:
            prose_parts.append(prose)
            formula_parts.append(formula)
        elif op == "NOT":
            prose_parts.append("then remove utterances that " + prose)
            formula_parts.append("NOT " + formula)
        elif op == "OR":
            prose_parts.append("or also include utterances that " + prose)
            formula_parts.append("OR " + formula)
        else:
            prose_parts.append("and require utterances to " + prose)
            formula_parts.append("AND " + formula)
    return "This search will " + "; ".join(prose_parts) + ".", " ".join(formula_parts)


def _utterance_text(utt, field: str) -> str:
    field_name = "normalized" if field == "Normalized" else ("gloss" if field == "Gloss" else "surface")
    if field_name == "surface":
        return getattr(utt, "surface", "") or ""
    if field_name == "gloss":
        return getattr(utt, "gloss", "") or ""
    stz = getattr(utt, "stanza", None)
    stanza_surface = getattr(stz, "surface", "") or ""
    if stanza_surface:
        return stanza_surface
    return getattr(utt, "normalized", "") or normalize_token(getattr(utt, "surface", "") or "")


def _fold_text_with_map(text: str) -> tuple[str, list[int]]:
    """Return accent-insensitive lowercase text plus folded-char → original-char map."""
    folded: list[str] = []
    index_map: list[int] = []
    for idx, ch in enumerate(text or ""):
        decomposed = unicodedata.normalize("NFD", ch)
        for part in decomposed:
            if unicodedata.category(part) == "Mn":
                continue
            folded.append(part.lower())
            index_map.append(idx)
    return "".join(folded), index_map


def _literal_text_spans(text: str, value: str) -> list[tuple[int, int]]:
    """Accent-insensitive literal matches returned as original-text char spans."""
    folded_text, index_map = _fold_text_with_map(text)
    folded_value, _value_map = _fold_text_with_map(value)
    if not folded_text or not folded_value:
        return []
    spans: list[tuple[int, int]] = []
    for match in re.finditer(re.escape(folded_value), folded_text):
        if match.end() <= match.start():
            continue
        start = index_map[match.start()]
        end = index_map[match.end() - 1] + 1
        spans.append((start, end))
    return spans


def _text_slot_spans(utt, slot: dict) -> list[tuple[int, int]]:
    text = _utterance_text(utt, slot.get("field", "Surface"))
    value = str(slot.get("value") or "").strip()
    if not text or len(value) < 1:
        return []
    if (slot.get("kind") or "text").lower() != "regex":
        return _literal_text_spans(text, value)
    matches: list[tuple[int, int]] = []
    try:
        pattern = re.compile(value, re.IGNORECASE)
    except re.error:
        return []
    for match in pattern.finditer(text):
        matches.append((match.start(), match.end()))
    return matches


def _morph_spans_in_analysis_text(
    analysis_text: str,
    global_start: int,
    interp,
    selected_key: str,
) -> list[tuple[int, int]]:
    """Approximate selected morpheme surface spans inside one analysis span.

    Stanza analyses expose word spans, not per-morpheme character spans. For a
    mixed Sequence filter such as text `mamai` followed by morpheme `ja`, using
    the whole analyzed word span for `ja` makes the morpheme appear to start at
    the beginning of `mamáijâ`. This helper walks morphemes in interpretation
    order and locates observable morpheme forms inside the folded analysis text.
    """
    folded_analysis, index_map = _fold_text_with_map(analysis_text)
    if not folded_analysis:
        return []
    spans: list[tuple[int, int]] = []
    cursor = 0
    try:
        morphs = [m for const in interp.constituents for m in const.morphemes]
    except Exception:
        return spans
    for morph in morphs:
        form = getattr(morph, "morphologics", "") or ""
        key = build_morph_signature_key(
            form,
            getattr(morph, "meaning", "") or "",
            _MORPH_FAMILY_HINTS,
        )
        folded_form, _form_map = _fold_text_with_map(form)
        found = folded_analysis.find(folded_form, cursor) if folded_form else -1
        if key == selected_key:
            if found >= 0:
                start = global_start + index_map[found]
                end = global_start + index_map[found + len(folded_form) - 1] + 1
                spans.append((start, end))
            return spans
        if found >= 0:
            cursor = found + max(1, len(folded_form))
    return spans


def _morph_slot_spans(utt, slot: dict, include_candidates: bool) -> list[tuple[int, int]]:
    key = str(slot.get("value") or "")
    if not key:
        return []
    stz = getattr(utt, "stanza", None)
    if not stz:
        return []
    surface = getattr(utt, "surface", "") or getattr(stz, "surface", "") or ""
    word_spans = _surface_word_spans(surface)
    spans: list[tuple[int, int]] = []
    for analysis in getattr(stz, "analyses", []) or []:
        start = getattr(analysis, "start", None)
        end = getattr(analysis, "end", None)
        if start is None or end is None or start < 0 or end <= start or end > len(word_spans):
            continue
        for ann in labeled_annotations(analysis, include_candidates):
            interp = getattr(ann, "interpretation", None)
            if interp and key in _interp_morph_keys(interp):
                span_start = word_spans[int(start)][0]
                span_end = word_spans[int(end) - 1][1]
                analysis_text = surface[span_start:span_end]
                local_spans = _morph_spans_in_analysis_text(analysis_text, span_start, interp, key)
                spans.extend(local_spans or [(span_start, span_end)])
                break
    return spans


def _ordered_span_match(span_lists: list[list[tuple[int, int]]], adjacent: bool = False, text: str = "") -> bool:
    if not span_lists:
        return False

    def _search(idx: int, prev_end: int | None) -> bool:
        if idx >= len(span_lists):
            return True
        for start, end in sorted(span_lists[idx]):
            ordered = prev_end is None or start >= prev_end
            if not ordered:
                continue
            if adjacent and prev_end is not None:
                gap = text[prev_end:start] if text else ""
                if gap.strip():
                    continue
                if not text and start != prev_end:
                    continue
            if _search(idx + 1, end):
                return True
        return False

    return _search(0, None)


def _sequence_filter_ids(flt: dict, include_candidates: bool, morph_idx: dict[str, set[int]]) -> set[int]:
    slots = flt.get("slots") or []
    if not slots:
        return set()
    ordering = flt.get("ordering", "Relative order")
    if all((slot.get("kind") or "text").lower() == "morph" for slot in slots):
        morph_slots = [MorphSlot(primary=str(slot.get("value") or "")) for slot in slots]
        include_groups, exclude_groups = slots_to_constraints(morph_slots)
        engine_ordering = {
            "Unordered": "unordered",
            "Relative order": "relative",
            "Adjacent": "adjacent",
        }.get(ordering, "relative")
        return set(ordered_search(
            include_groups,
            exclude_groups,
            engine_ordering,
            corpus.data,
            morph_idx,
            include_candidates,
            family_hints_by_form=_MORPH_FAMILY_HINTS,
        ))
    results: set[int] = set()
    for uid, utt in enumerate(corpus.data or []):
        sequence_text = getattr(utt, "surface", "") or getattr(getattr(utt, "stanza", None), "surface", "") or ""
        span_lists: list[list[tuple[int, int]]] = []
        for slot in slots:
            kind = (slot.get("kind") or "text").lower()
            spans = _morph_slot_spans(utt, slot, include_candidates) if kind == "morph" else _text_slot_spans(utt, slot)
            if not spans:
                break
            span_lists.append(spans)
        if len(span_lists) != len(slots):
            continue
        if ordering == "Unordered" or len(span_lists) == 1:
            results.add(uid)
        elif _ordered_span_match(span_lists, adjacent=(ordering == "Adjacent"), text=sequence_text):
            results.add(uid)
    return results


def _semantic_slot_ids(slot: dict, fs: dict) -> tuple[set[int], dict[int, float]]:
    text = str(slot.get("value") or "").strip()
    if not text or SentenceTransformer is None or np is None:
        return set(), {}
    ids_all, all_glosses = _build_gloss_table()
    if not all_glosses:
        return set(), {}
    embs = _compute_gloss_embeddings(all_glosses, fs.get("sem_model", _DEFAULT_EMBED_MODEL))
    if embs is None:
        return set(), {}
    model = _load_embedder(fs.get("sem_model", _DEFAULT_EMBED_MODEL))
    q_vec = model.encode([text], show_progress_bar=False, normalize_embeddings=True)[0]
    q_vec = np.asarray(q_vec, dtype="float32")
    q_norm = q_vec / (np.linalg.norm(q_vec) + 1e-12)
    cos = embs @ q_norm
    topk = min(int(fs.get("sem_topk", 20)), len(ids_all))
    order = np.argsort(-cos)[:topk]
    min_s = float(fs.get("sem_min", 0.3))
    scores = {ids_all[i]: float(cos[i]) for i in order if cos[i] >= min_s}
    return set(scores), scores


def _utterance_filter_ids(flt: dict, fs: dict, morph_idx: dict[str, set[int]]) -> tuple[set[int], dict[int, float]]:
    slots = flt.get("slots") or []
    if not slots:
        return set(), {}
    slot_sets: list[set[int]] = []
    scores: dict[int, float] = {}
    for slot in slots:
        kind = (slot.get("kind") or "text").lower()
        if kind == "morph":
            ids = set(morph_idx.get(str(slot.get("value") or ""), set()))
        elif kind == "tag":
            tag_idx = tag_index_all if fs.get("tag_category", "Any") == "Any" else tag_index_by_cat.get(fs.get("tag_category"), {})
            ids = set(tag_idx.get(normalize_tag(str(slot.get("value") or "")), set()))
        elif kind == "semantic":
            ids, sem_scores = _semantic_slot_ids(slot, fs)
            scores.update(sem_scores)
        else:
            field = "normalized" if slot.get("field") == "Normalized" else ("gloss" if slot.get("field") == "Gloss" else "surface")
            mode = "regex" if kind == "regex" else "contains"
            ids = set(text_search(corpus.data, str(slot.get("value") or ""), [field], mode))
        if slot.get("negated"):
            ids = set(range(len(corpus.data or []))) - ids
        slot_sets.append(ids)
    if not slot_sets:
        return set(), scores
    if flt.get("match") == "Any":
        return set().union(*slot_sets), scores
    return set.intersection(*slot_sets), scores


def _evaluate_filter(flt: dict, fs: dict, morph_idx: dict[str, set[int]]) -> tuple[set[int], dict[int, float]]:
    if flt.get("type") == "Utterance":
        return _utterance_filter_ids(flt, fs, morph_idx)
    return _sequence_filter_ids(flt, bool(fs.get("include_candidates", True)), morph_idx), {}


def _search_summary(sid: str, search: dict) -> str:
    fs = search.get("form_state", {})
    parts: list[str] = []
    if isinstance(fs.get("filters"), list):
        active_filters = [f for f in fs.get("filters", []) if _filter_has_slots(f)]
        n_slots = sum(len(f.get("slots") or []) for f in active_filters)
        if active_filters:
            parts.append(f"{len(active_filters)} filter")
        if n_slots:
            parts.append(f"{n_slots} chip")
    else:
        text = (fs.get("text") or fs.get("builder_input") or "").strip()
        if text:
            parts.append(f"text: {text[:18]}")
        slots = fs.get("slots") or []
        if slots:
            parts.append(f"{len(slots)} morph")
        n_tags = len(fs.get("include_tags") or []) + len(fs.get("exclude_tags") or [])
        if n_tags:
            parts.append(f"{n_tags} tag")
    n_results = len(search.get("result_ids") or [])
    label = f"{sid} · {n_results} result{'s' if n_results != 1 else ''}"
    return label + (" · " + ", ".join(parts) if parts else "")


# ── Search-card form renderer ──
#
# One unified form per card. The user fills in any combination of three
# filters — text, morphology, tags — and the search returns utterances
# matching everything provided. Leaving a section blank skips that filter.
# `_run_search()` (below) runs the resulting query when Run is clicked.


def render_search_form(sid: str, search: dict) -> None:
    """Render a visual filter canvas made of Sequence and Utterance filters."""
    fs = search["form_state"]
    _ensure_filter_state(fs)
    fs.setdefault("include_candidates", True)
    fs.setdefault("tag_category", "Any")
    fs.setdefault("sem_model", _DEFAULT_EMBED_MODEL)
    fs.setdefault("sem_topk", 20)
    fs.setdefault("sem_min", 0.3)

    _idx, display_lookup, _df = _build_morph_index(bool(fs.get("include_candidates", True)))

    st.markdown("<div class='filter-canvas'>", unsafe_allow_html=True)
    st.markdown("#### Search Query")
    st.caption("Sequence filters are adjacent by default; Utterance filters mean contains-anywhere. Results update automatically.")

    add_cols = st.columns([1.25, 1.25, 1.1, 3.2])
    with add_cols[0]:
        if st.button("＋ Sequence filter", key=f"add_sequence_filter__{sid}", use_container_width=True):
            fs.setdefault("filters", []).append(_new_filter("Sequence"))
            st.rerun()
    with add_cols[1]:
        if st.button("＋ Utterance filter", key=f"add_utterance_filter__{sid}", use_container_width=True):
            fs.setdefault("filters", []).append(_new_filter("Utterance"))
            st.rerun()
    with add_cols[2]:
        if st.button("Clear", key=f"clear_filters_inline__{sid}", use_container_width=True):
            fs["filters"] = [_new_filter("Sequence")]
            st.rerun()
    with add_cols[3]:
        st.caption("Add chips; Search will refresh after every filter change.")

    for fidx, flt in enumerate(list(fs.get("filters") or [])):
        fid = flt.get("id") or f"F{fidx + 1}"
        flt["id"] = fid
        ftype = flt.get("type", "Sequence")
        card_class = "filter-sequence" if ftype == "Sequence" else "filter-utterance"
        icon = "⟶" if ftype == "Sequence" else "◎"
        st.markdown(f"<div class='filter-card {card_class}'>", unsafe_allow_html=True)

        hcols = st.columns([0.75, 1.4, 2.2, 1])
        with hcols[0]:
            st.markdown(f"<div class='filter-icon'>{icon}</div>", unsafe_allow_html=True)
        with hcols[1]:
            st.markdown(f"**Filter {fidx + 1}: {ftype}**")
            if ftype == "Sequence":
                flt["ordering"] = "Adjacent"
                st.caption("adjacent ordered filter")
            else:
                st.caption("contains / utterance-level filter")
        with hcols[2]:
            if fidx > 0:
                flt["op"] = st.segmented_control(
                    "Combine with previous filters",
                    ["AND", "OR", "NOT"],
                    default=flt.get("op", "AND"),
                    key=f"filter_op__{sid}__{fid}",
                    help="AND narrows results; OR adds more results; NOT subtracts this filter's matches.",
                )
            else:
                st.caption("First filter starts the result set.")
        with hcols[3]:
            if st.button("Remove", key=f"remove_filter__{sid}__{fid}", disabled=len(fs.get("filters") or []) <= 1, use_container_width=True):
                fs["filters"] = [f for f in fs.get("filters", []) if f is not flt]
                st.rerun()

        if ftype != "Sequence":
            flt["match"] = st.segmented_control(
                "Inside this utterance filter",
                ["All", "Any"],
                default=flt.get("match", "All"),
                key=f"filter_match__{sid}__{fid}",
                help="All = every chip in this container must match. Any = at least one chip may match.",
            )

        slots = flt.setdefault("slots", [])
        flt.setdefault("composer_nonce", 0)
        if slots:
            st.markdown("<div class='filter-chip-flow'>", unsafe_allow_html=True)
            for sidx, slot in enumerate(list(slots)):
                kind = (slot.get("kind") or "text").lower()
                chip_kind = "morph" if kind == "morph" else ("tag" if kind == "tag" else ("semantic" if kind == "semantic" else "text"))
                c0, c1, c2, c3 = st.columns([5.4, 0.58, 0.58, 0.58])
                with c0:
                    st.markdown(_chip(_slot_label(slot, display_lookup), chip_kind), unsafe_allow_html=True)
                with c1:
                    if st.button("←", key=f"filter_slot_left__{sid}__{fid}__{sidx}", disabled=sidx == 0, help="Move chip earlier"):
                        slots[sidx - 1], slots[sidx] = slots[sidx], slots[sidx - 1]
                        st.rerun()
                with c2:
                    if st.button("→", key=f"filter_slot_right__{sid}__{fid}__{sidx}", disabled=sidx >= len(slots) - 1, help="Move chip later"):
                        slots[sidx + 1], slots[sidx] = slots[sidx], slots[sidx + 1]
                        st.rerun()
                with c3:
                    if st.button("×", key=f"filter_slot_delete__{sid}__{fid}__{sidx}", help="Delete chip"):
                        slots.pop(sidx)
                        st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.caption("No chips in this filter yet.")

        st.markdown("<div class='filter-composer'>", unsafe_allow_html=True)
        kind_options = ["Text", "Morpheme", "Regex"] if ftype == "Sequence" else ["Text", "Morpheme", "Regex", "Tag", "Semantic"]
        if flt.get("composer_kind") not in kind_options:
            flt["composer_kind"] = kind_options[0]
        cc = st.columns([1.25, 1.25, 3.5, 1.1])
        with cc[0]:
            flt["composer_kind"] = st.selectbox("Chip type", kind_options, index=kind_options.index(flt.get("composer_kind", kind_options[0])), key=f"composer_kind__{sid}__{fid}")
        with cc[1]:
            field_options = ["Surface", "Normalized"] if ftype == "Sequence" else ["Surface", "Normalized", "Gloss"]
            disabled_field = flt.get("composer_kind") in ("Morpheme", "Tag", "Semantic")
            flt["composer_field"] = st.selectbox("Text field", field_options, index=field_options.index(flt.get("composer_field", "Surface")) if flt.get("composer_field", "Surface") in field_options else 0, disabled=disabled_field, key=f"composer_field__{sid}__{fid}")
        with cc[2]:
            placeholder = {
                "Text": "Type text to find…",
                "Morpheme": "Start typing an indexed morpheme…",
                "Regex": "Type a regular expression…",
                "Tag": "Type a tag…",
                "Semantic": "Describe a meaning in plain language…",
            }.get(flt.get("composer_kind"), "Type…")
            composer_key = f"composer_text__{sid}__{fid}__{flt.get('composer_nonce', 0)}"
            flt["composer_text"] = st.text_input("Chip value", value=flt.get("composer_text", ""), placeholder=placeholder, key=composer_key, label_visibility="collapsed")
        with cc[3]:
            add_plain = st.button("Add chip", key=f"add_plain_slot__{sid}__{fid}", use_container_width=True)

        composer_text = (flt.get("composer_text") or "").strip()
        composer_kind = flt.get("composer_kind", "Text")
        if add_plain and composer_text and composer_kind not in ("Morpheme", "Tag"):
            slots.append({"kind": composer_kind.lower(), "value": composer_text, "field": flt.get("composer_field", "Surface")})
            flt["composer_text"] = ""
            flt["composer_nonce"] = int(flt.get("composer_nonce", 0)) + 1
            st.rerun()

        if composer_text and composer_kind == "Morpheme":
            morph_matches, catalog_display = _filter_catalog_options(composer_text, bool(fs.get("include_candidates", True)))
            if morph_matches:
                morph_options = [row["morph_key"] for row in morph_matches]
                selected_morph = st.selectbox(
                    f"{len(morph_options)} morphemes begin with “{composer_text}”",
                    morph_options,
                    key=f"filter_morph_pick__{sid}__{fid}",
                    format_func=lambda k: _morph_option_label(k, catalog_display),
                )
                if st.button("Add selected morpheme", key=f"filter_add_morph__{sid}__{fid}", use_container_width=True):
                    slots.append({"kind": "morph", "value": selected_morph, "field": "Surface"})
                    flt["composer_text"] = ""
                    flt["composer_nonce"] = int(flt.get("composer_nonce", 0)) + 1
                    st.rerun()
            else:
                st.caption("No indexed morphemes begin with that text.")

        if composer_text and composer_kind == "Tag":
            tag_matches = _filter_tag_options(composer_text, fs.get("tag_category", "Any"), limit=8)
            if tag_matches:
                tag = st.selectbox("Matching tags", tag_matches, key=f"filter_tag_pick__{sid}__{fid}")
                tcols = st.columns([1, 1, 4])
                with tcols[0]:
                    if st.button("Add tag", key=f"filter_add_tag__{sid}__{fid}", use_container_width=True):
                        slots.append({"kind": "tag", "value": tag, "field": "Any"})
                        flt["composer_text"] = ""
                        flt["composer_nonce"] = int(flt.get("composer_nonce", 0)) + 1
                        st.rerun()
                with tcols[1]:
                    if st.button("Exclude tag", key=f"filter_exclude_tag__{sid}__{fid}", use_container_width=True):
                        slots.append({"kind": "tag", "value": tag, "field": "Any", "negated": True})
                        flt["composer_text"] = ""
                        flt["composer_nonce"] = int(flt.get("composer_nonce", 0)) + 1
                        st.rerun()
            else:
                st.caption("No tags match that text.")

        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    description, formula = _describe_filter_search(fs, display_lookup)
    st.markdown(
        f"<div class='search-explanation'><strong>Plain English:</strong> {html.escape(description)}<br>"
        f"<strong>Formula:</strong> <code>{html.escape(formula)}</code></div>",
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)


# ── Search execution ──

def _run_search(sid: str, search: dict) -> None:
    """Execute the visual filter canvas and stash result fields onto `search`."""
    fs = search["form_state"]
    _ensure_filter_state(fs)
    search["result_ids"] = []
    search["highlight_terms"] = []
    search["highlight_morphs"] = set()
    search["scores"] = None
    search["query"] = None
    search["ts"] = time.time()

    filters = [f for f in fs.get("filters", []) if _filter_has_slots(f)]
    if not filters:
        search["_msg"] = "Add at least one chip to a Sequence or Utterance filter."
        return

    active_morph_index = _build_morph_index(bool(fs.get("include_candidates", True)))[0]
    all_ids = set(range(len(corpus.data or [])))
    combined: set[int] | None = None
    combined_scores: dict[int, float] = {}
    stage_counts: dict[str, int] = {}
    terms: list[str] = []
    morph_keys: set[str] = set()

    for fidx, flt in enumerate(filters):
        for slot in flt.get("slots") or []:
            kind = (slot.get("kind") or "text").lower()
            value = str(slot.get("value") or "")
            if kind == "morph" and value:
                morph_keys.add(value)
            elif kind in ("text", "semantic") and value:
                terms.append(value)

        ids, scores = _evaluate_filter(flt, fs, active_morph_index)
        combined_scores.update(scores)
        stage_counts[f"filter_{fidx + 1}_{flt.get('type', 'filter').lower()}"] = len(ids)
        op = flt.get("op", "AND") if fidx > 0 else "START"
        if combined is None:
            combined = all_ids - ids if op == "NOT" else set(ids)
        elif op == "OR":
            combined |= ids
        elif op == "NOT":
            combined -= ids
        else:
            combined &= ids

    result_ids = sorted(combined or set())
    if combined_scores:
        result_ids = sorted(result_ids, key=lambda uid: combined_scores.get(uid, 0.0), reverse=True)
        search["scores"] = {uid: combined_scores[uid] for uid in result_ids if uid in combined_scores}
    search["result_ids"] = result_ids
    search["highlight_terms"] = terms
    search["highlight_morphs"] = morph_keys
    search["_stage_counts"] = stage_counts

    _hist = st.session_state.setdefault("search_history", [])
    desc = (", ".join(search["highlight_terms"]) or f"{len(filters)} filter query") if search["result_ids"] else "(no match)"
    _hist.append({
        "type": "combined",
        "query": desc,
        "count": len(search["result_ids"]),
        "ts": search["ts"],
        "search_id": sid,
    })
    st.session_state["search_history"] = _hist[-20:]


# ── Per-card chrome ──

def render_search_card(sid: str, search: dict) -> None:
    color = palette_color(sid)
    n_results = len(search.get("result_ids") or [])
    st.markdown(
        f"""
        <div class='active-search-heading' style='border-left-color:{color};'>
            <div><span class='search-chip search-chip-{sid}'>{sid}</span> <strong>Search {sid}</strong></div>
            <span>{n_results} result{'s' if n_results != 1 else ''}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_search_form(sid, search)

    current_signature = _search_filter_signature(search["form_state"])
    if search.get("_auto_signature") != current_signature:
        search["_auto_signature"] = current_signature
        if any(_filter_has_slots(f) for f in search["form_state"].get("filters", []) or []):
            _run_search(sid, search)
            st.rerun()
        else:
            search["result_ids"] = []
            search["highlight_terms"] = []
            search["highlight_morphs"] = set()
            search["scores"] = None
            search["_stage_counts"] = None
            st.rerun()

    action_cols = st.columns([1, 5])
    with action_cols[0]:
        remove_clicked = st.button("Remove", key=f"card_remove__{sid}",
                                   disabled=len(st.session_state.get("searches", {})) <= 1,
                                   use_container_width=True,
                                   help="Remove this search")
    with action_cols[1]:
        st.caption("Search updates automatically after chips, filters, or set operations change.")

    msg = search.pop("_msg", None)
    if msg:
        st.info(msg)
    sc = search.pop("_stage_counts", None)
    if sc:
        n_results = len(search.get("result_ids") or [])
        parts = " → ".join(f"**{k.replace('_', ' ').title()}**: {v}" for k, v in sc.items())
        st.caption(f"Filtering: {parts} → **{n_results} final**")

    if remove_clicked:
        st.session_state["searches"].pop(sid, None)
        st.rerun()


# ── Unified results pane ──

def render_unified_results(searches: dict, *,
                           selected_uids: set, set_op: str,
                           filter_to_selected: bool) -> None:
    if filter_to_selected:
        visible: set[int] = set(selected_uids) if selected_uids else set()
    else:
        visible = apply_set_op(searches, set_op, selected_uids=selected_uids)
    if st.session_state.get("search_within_collection", False):
        coll = set(st.session_state.get("collected_utterances", {}).keys())
        visible &= coll

    rows = merge_results(searches, visible_uids=visible)
    any_run = any((s.get("result_ids") or []) for s in searches.values())

    head_cols = st.columns([3, 1, 1, 1])
    with head_cols[0]:
        coll_count = len(st.session_state.get("collected_utterances", {}))
        coll_badge = (f" &nbsp;<span class='example-morph-count'>{coll_count} collected</span>"
                      if coll_count else "")
        if any_run:
            st.markdown(
                f"<span class='result-count'>{len(rows)} unique results</span>{coll_badge}",
                unsafe_allow_html=True,
            )
        else:
            st.caption("Add a chip to a filter above to see results automatically.")
            return

    if not rows:
        st.info("No utterances match the current filter.")
        return

    with head_cols[1]:
        csv_rows = []
        for r in rows:
            uid = r["uid"]
            utt = corpus.data[uid]
            surface = getattr(utt, "surface", getattr(getattr(utt, "stanza", None), "surface", ""))
            gloss = getattr(utt, "gloss", "")
            stanza_surface, gold_details = summarize_gold_interps(utt)
            row = {
                "utterance_id": uid, "surface": surface, "gloss": gloss,
                "stanza": stanza_surface, "gold_details": gold_details,
                "matched_searches": ",".join(r["hits"]),
            }
            if r["max_score"] is not None:
                row["score"] = round(r["max_score"], 4)
            csv_rows.append(row)
        st.download_button(
            "CSV", pd.DataFrame(csv_rows).to_csv(index=False).encode("utf-8"),
            file_name="search_results.csv", mime="text/csv",
            use_container_width=True,
        )
    with head_cols[2]:
        st.button("Collect All", key="unified_collect_all",
                  on_click=_collect_all,
                  args=([r["uid"] for r in rows],),
                  use_container_width=True)
    with head_cols[3]:
        if st.button("Link…", key="unified_link_all",
                     use_container_width=True,
                     help="Link all visible utterances to a claim"):
            link_to_claim_dialog([r["uid"] for r in rows])

    pag_cols = st.columns([2, 1, 1])
    with pag_cols[0]:
        page_size = st.select_slider(
            "Per page", [10, 25, 50, 100], value=10, key="unified_page_size",
        )
    total_pages = max(1, (len(rows) + page_size - 1) // page_size)
    with pag_cols[1]:
        page = st.number_input(
            "Page", 1, total_pages, 1, key="unified_page",
            label_visibility="collapsed",
        )
    with pag_cols[2]:
        st.caption(f"Page {page} of {total_pages}")

    start = (page - 1) * page_size
    end = min(start + page_size, len(rows))
    page_rows = rows[start:end]

    st.markdown(
        f"<div class='pagination-info'>Showing {start + 1}–{end} of {len(rows)}</div>",
        unsafe_allow_html=True,
    )

    page_uids = [r["uid"] for r in page_rows]
    uids_with_claims = get_claim_store().get_utterance_ids_with_claims(page_uids)
    collected = st.session_state.get("collected_utterances", {})

    for r in page_rows:
        uid = r["uid"]
        utt = corpus.data[uid]
        surface = getattr(utt, "surface", getattr(getattr(utt, "stanza", None), "surface", ""))
        gloss = getattr(utt, "gloss", "")
        score = r["max_score"]
        mc = count_gold_morphemes(utt)
        cols = st.columns([0.4, 5, 0.6, 0.6])
        with cols[0]:
            checked = uid in selected_uids
            new_checked = st.checkbox(
                "select", value=checked,
                key=f"sel__{uid}",
                label_visibility="collapsed",
            )
            if new_checked != checked:
                if new_checked:
                    selected_uids.add(uid)
                else:
                    selected_uids.discard(uid)
                st.session_state["selected_uids"] = selected_uids
                st.rerun()
        with cols[1]:
            render_example_card(
                uid, surface, gloss,
                highlight_map=r["highlight_terms"],
                highlight_morph_map=r.get("highlight_morphs"),
                score=score,
                morph_count=mc if mc > 0 else None,
                linked_to_claim=uid in uids_with_claims,
                search_chips=r["hits"],
            )
            stz = getattr(utt, "stanza", None)
            with st.expander("IGT", expanded=False):
                _igt = (extract_igt_data(stz, _TAG_GLOSSARY)
                        if stz and getattr(stz, "analyses", None) else None)
                # Show the colorized IGT table only if at least one token
                # is bound to a real analysis; otherwise an all-"???" row
                # is just visual noise — say so plainly.
                has_analyzed = bool(
                    _igt and any(idx >= 0 for idx in _igt.token_analysis_idx)
                )
                if has_analyzed:
                    st.markdown(build_igt_html(
                        tokens=_igt.tokens, morph_line=_igt.morph_line,
                        meaning_line=_igt.meaning_line,
                        token_analysis_idx=_igt.token_analysis_idx,
                        token_status=_igt.token_status,
                        current_sel=None, current_gap=None,
                        tag_glossary=_TAG_GLOSSARY,
                    ), unsafe_allow_html=True)
                else:
                    st.caption(
                        "No glossed analysis is available for this "
                        "utterance yet. Open it on the **Discovery** page "
                        "to run the FST analyzer or label morphemes "
                        "manually — the IGT table will populate once at "
                        "least one token has a gold or candidate analysis."
                    )
        with cols[2]:
            is_coll = uid in collected
            st.button(
                "★" if is_coll else "☆",
                key=f"coll__{uid}",
                on_click=_uncollect if is_coll else _collect,
                args=(uid,),
                help="Remove from collection" if is_coll else "Add to collection",
                use_container_width=True,
            )
        with cols[3]:
            with st.popover("⋯"):
                if st.button("Link to Claim", key=f"link__{uid}",
                             use_container_width=True):
                    link_to_claim_dialog([uid])
                if st.button("Open in Discovery", key=f"disc__{uid}",
                             use_container_width=True):
                    st.session_state["main__utterance_id"] = uid
                    try:
                        st.switch_page("Discovery.py")
                    except Exception:
                        st.toast(f"Discovery set to #{uid}")


# ── Corpus stats ──

def get_corpus_stats():
    n_total = len(corpus.data or [])
    n_with_gold = 0
    for utt in corpus.data or []:
        stz = getattr(utt, "stanza", None)
        if not stz:
            continue
        for analysis in getattr(stz, "analyses", []) or []:
            if any((ann.labels or {}).get("gold") for ann in (analysis.annotations or [])):
                n_with_gold += 1
                break
    return {
        "total": n_total,
        "with_gold": n_with_gold,
        "unique_morphs": len(morph_index),
        "unique_tags": len(tag_index_all),
    }


# ── Sidebar ──

with st.sidebar:
    render_login_widget("sidebar_search")
    st.markdown("---")

    coll = st.session_state.get("collected_utterances", {})
    with st.expander(f"★ Collection ({len(coll)})", expanded=len(coll) > 0):
        if coll:
            for _uid in list(coll.keys())[:10]:
                _info = coll[_uid]
                _c1, _c2 = st.columns([4, 1])
                with _c1:
                    st.markdown(f"**#{_uid}** {_info['surface'][:35]}")
                with _c2:
                    st.button("✕", key=f"uncoll_sb_{_uid}",
                              on_click=_uncollect, args=(_uid,))
            if len(coll) > 10:
                st.caption(f"... and {len(coll) - 10} more")
            st.markdown("---")
            _sb1, _sb2 = st.columns(2)
            with _sb1:
                if st.button("Link to Claim", type="primary",
                             use_container_width=True, key="sb_link_coll"):
                    link_to_claim_dialog(list(coll.keys()))
            with _sb2:
                st.button("Clear", use_container_width=True, key="sb_clear_coll",
                          on_click=_clear_collection)
            _exp_rows = [{"id": _uid, **_info} for _uid, _info in coll.items()]
            st.download_button(
                "CSV", pd.DataFrame(_exp_rows).to_csv(index=False).encode("utf-8"),
                file_name="collection.csv", mime="text/csv", use_container_width=True,
            )
        else:
            st.caption("Use ☆ on search results to collect utterances")

    st.checkbox("Search within collection only", key="search_within_collection",
                help="Restrict all searches to collected utterances")

    with st.expander("Search Help", expanded=False):
        from ui.shared import render_role_tips
        render_role_tips("search", key_prefix="user_role_search")

    if st.button("Rebuild Indexes", use_container_width=True,
                 help="Refresh all search indexes from current corpus"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.success("Indexes rebuilt!")
        st.rerun()


# ══════════════════════════════════════════════════════════════════════
#  Main content
# ══════════════════════════════════════════════════════════════════════

stats = get_corpus_stats()
st.markdown(
        f"""
        <div class="search-page-hero">
            <div>
                <h1>🔍 Search Corpus</h1>
                <p>Compose Sequence and Utterance filters from text, regex, morphemes, tags, and semantic chips.</p>
            </div>
            <div class="search-stats-grid">
                <div class="search-stat-card"><strong>{stats['total']:,}</strong><span>utterances</span></div>
                <div class="search-stat-card"><strong>{stats['with_gold']:,}</strong><span>with gold</span></div>
                <div class="search-stat-card"><strong>{stats['unique_morphs']:,}</strong><span>morphemes</span></div>
                <div class="search-stat-card"><strong>{stats['unique_tags']:,}</strong><span>tags</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
)

_BLANK_FORM_STATE: dict[str, dict] = {}  # placeholder for new searches


def _make_search(sid: str) -> dict:
    return {
        "label": sid,
        "color": palette_color(sid),
        "form_state": {},
        "query": None,
        "result_ids": [],
        "highlight_terms": [],
        "highlight_morphs": set(),
        "scores": None,
        "ts": 0.0,
    }


# Initialize search registry on first load.
if "searches" not in st.session_state or not isinstance(st.session_state.get("searches"), dict):
    st.session_state["searches"] = {"A": _make_search("A")}
if "selected_uids" not in st.session_state:
    st.session_state["selected_uids"] = set()
if "filter_to_selected" not in st.session_state:
    st.session_state["filter_to_selected"] = False
if "set_op" not in st.session_state:
    st.session_state["set_op"] = "union"

searches: dict = st.session_state["searches"]
selected_uids: set[int] = st.session_state["selected_uids"]


# ══════════════════════════════════════════════════════════════════════
#  Search-card list
# ══════════════════════════════════════════════════════════════════════

st.markdown(
    "<div class='search-intro'>Build filters like small query blocks: <b>Sequence</b> means “this before that,” "
    "while <b>Utterance</b> means “contains this anywhere.” Add chips, combine filters with AND/OR/NOT, then press "
    "watch results update automatically.</div>",
    unsafe_allow_html=True,
)

if "active_search_id" not in st.session_state or st.session_state["active_search_id"] not in searches:
    st.session_state["active_search_id"] = next(iter(searches.keys()))

tab_cols = st.columns([5, 1.2])
with tab_cols[0]:
    search_ids = list(searches.keys())
    active_label = st.radio(
        "Searches",
        [_search_summary(sid, searches[sid]) for sid in search_ids],
        index=search_ids.index(st.session_state["active_search_id"]),
        horizontal=True,
        key="active_search_picker",
        help="Switch between saved query builders. Results from all searches are merged below.",
    )
    st.session_state["active_search_id"] = search_ids[[
        _search_summary(sid, searches[sid]) for sid in search_ids
    ].index(active_label)]
with tab_cols[1]:
    can_add = next_search_id(searches) is not None
    if st.button("Add search", key="add_search_btn",
                 disabled=not can_add, use_container_width=True):
        new_sid = next_search_id(searches)
        if new_sid:
            searches[new_sid] = _make_search(new_sid)
            st.session_state["active_search_id"] = new_sid
            st.rerun()
    if not can_add:
        st.caption(f"Max {MAX_SEARCHES}")

with st.container(border=True):
    render_search_card(st.session_state["active_search_id"], searches[st.session_state["active_search_id"]])


# ══════════════════════════════════════════════════════════════════════
#  Unified results pane
# ══════════════════════════════════════════════════════════════════════

st.markdown("### Unified results")

# How-to-combine + select-filter strip.
# When there's only one search there's nothing to combine, so we skip the
# picker and treat results as plain "all results from that search".
n_sel = len(selected_uids)
multi = len(searches) > 1
op_cols = st.columns([4, 2, 2, 2]) if multi else st.columns([6, 2, 2])
if multi:
    with op_cols[0]:
        # Plain-English labels for the lay reader. Internally still maps to
        # union / intersection / only:X / exclusive:X.
        op_mode_options: list[tuple[str, str]] = [
            ("union", "Match any search"),
            ("intersection", "Match every search"),
        ]
        for _sid in searches.keys():
            op_mode_options.append((f"only:{_sid}", f"In search {_sid}"))
            op_mode_options.append((f"exclusive:{_sid}", f"In search {_sid} only"))
        op_keys = [k for k, _ in op_mode_options]
        op_labels = [lbl for _, lbl in op_mode_options]
        cur_idx = op_keys.index(st.session_state["set_op"]) if st.session_state["set_op"] in op_keys else 0
        chosen_label = st.radio(
            "Show",
            op_labels,
            index=cur_idx,
            horizontal=True,
            key="unified_set_op",
            help=(
                "Match any search = any utterance returned by ≥ 1 search.\n"
                "Match every search = utterances returned by all searches.\n"
                "In search X = just X's results.\n"
                "In search X only = X's results that no other search returned."
            ),
        )
        st.session_state["set_op"] = op_keys[op_labels.index(chosen_label)]
else:
    with op_cols[0]:
        st.caption("Add another search to compare result sets side by side.")
    # Force union when only one search exists, so a stale set_op from a
    # previous session can't blank the results.
    st.session_state["set_op"] = "union"

with op_cols[-3]:
    if st.button(
        f"☑ Show only my picks ({n_sel})" if not st.session_state["filter_to_selected"]
        else f"✓ Showing {n_sel} picked",
        key="filter_to_selected_btn",
        disabled=(n_sel == 0 and not st.session_state["filter_to_selected"]),
        use_container_width=True,
        help="Tick checkboxes on result rows below, then click here to "
             "narrow the view to just your picks.",
    ):
        st.session_state["filter_to_selected"] = not st.session_state["filter_to_selected"]
        st.rerun()
with op_cols[-2]:
    if st.button("Clear picks", key="clear_selection_btn",
                 disabled=(n_sel == 0), use_container_width=True):
        st.session_state["selected_uids"] = set()
        st.session_state["filter_to_selected"] = False
        st.rerun()
with op_cols[-1]:
    st.caption(f"{n_sel} picked" if n_sel else "")

render_unified_results(
    searches,
    selected_uids=selected_uids,
    set_op=st.session_state["set_op"],
    filter_to_selected=st.session_state["filter_to_selected"],
)


# ── Sidebar: search history ──

_hist = st.session_state.get("search_history", [])
if _hist:
    _type_icons = {
        "text": "\U0001f50e",
        "morph": "\U0001f9ec",
        "tag": "\U0001f3f7️",
        "combined": "\U0001f9e9",
    }
    with st.sidebar:
        st.markdown("---")
        st.caption("Recent Searches")
        for _h in reversed(_hist[-5:]):
            _icon = _type_icons.get(_h["type"], "\U0001f50d")
            _q = _h["query"][:30] + ("..." if len(_h["query"]) > 30 else "")
            _sid_chip = (
                f"<span class='search-chip search-chip-{_h['search_id']}'>{_h['search_id']}</span> "
                if _h.get("search_id") else ""
            )
            st.markdown(
                f"<div style='font-size:0.85em;padding:2px 0;'>"
                f"{_sid_chip}{_icon} <b>{_q}</b> &mdash; {_h['count']} results</div>",
                unsafe_allow_html=True,
            )
