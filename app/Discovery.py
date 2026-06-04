"""
# My first app
Here's our first attempt at using data to create a table:
"""

import streamlit as st
import streamlit.components.v1 as stc
import pandas as pd
from html import escape as _html_escape
import logging
import re
from pathlib import Path
import os
import datetime as dt
import json

_logger = logging.getLogger(__name__)

# Internal modules
from util import (
    remove_diacritics, replace_vowels_with_macrons, remove_punctuation,
    token_span_to_char_span, char_span_to_token_span,
    find_best_analysis_overlap, expand_gap_range, find_overlapping_analyses,
)
from models.linguistic import Analysis, Interpretation, Annotation, Morph, Stanza, Corpus
from engine.fst import get_fst_engine, analyze_surface, analyze_spans_with_splits, remove_overlapping_analyses, analyze_stanza as fst_analyze_stanza
engine = get_fst_engine()
from engine.transliteration import get_transliterator
from engine.llm.helpers import (
    get_openai_client, is_openai_available, load_prompt_parts, load_tags_list,
    call_openai_json, format_interps_for_llm, call_openai_choose_interpretation,
    generate_ai_translation, guess_index_from_payload, DEFAULT_MODEL,
    format_stanza_for_llm, call_openai_choose_stanza_candidates,
)
from engine.annotation.batch_candidates import _resolve_a_morpheme
from engine.annotation.metrics import (
    ann_status, analysis_status, sort_analyses, compute_corpus_metrics,
)
from engine.corpus_manager import (
    load_corpus as _load_corpus,
    ensure_stanzas,
    save_corpus as _save_corpus,
    save_to_gdrive as _save_to_gdrive,
    load_from_gdrive as _load_from_gdrive,
)

# User authentication for tracking who makes annotations
from ui.auth import (
    get_username, is_logged_in, render_login_widget,
    password_configured, check_password, editing_enabled,
    persist_edit_unlocked,
)
from ui.tag_styles import build_tag_glossary, tag_color, tag_css, SEMANTIC_COLOR, TAG_PALETTE
from ui.igt import build_igt_html, analysis_color, ANALYSIS_PALETTE
from ui.interp_cards import render_interp_cards

# Claims system for linking utterances to hypotheses
from models.claims import Evidence, CLAIM_CATEGORIES, CLAIM_STATUSES
from storage import get_claim_store, get_corpus_store

try:
    from config import (
        LANGUAGE_NAME, FST_SCRIPT_PATH, CORPUS_PICKLE_FILENAME,
        SQLITE_DB_PATH, TAGS_LIST_TEXT, CORPUS_DEFINITIONS,
    )
except ImportError:
    LANGUAGE_NAME = "Unknown Language"
    TAGS_LIST_TEXT = ""
    FST_SCRIPT_PATH = Path("./fst/grammar.xfscript")
    CORPUS_PICKLE_FILENAME = "corpus.pkl"
    SQLITE_DB_PATH = Path("app/corpus.db")
    CORPUS_DEFINITIONS = []

from storage.gdrive import is_gdrive_configured as _is_gdrive_configured

_DISCOVERY_JS = (Path(__file__).parent / "static" / "discovery.js").read_text()

_TAG_GLOSSARY = build_tag_glossary(TAGS_LIST_TEXT)

# Get transliterator (cached in shared module)
translit_manual = get_transliterator()

# token_span_to_char_span and char_span_to_token_span are now in util.py



# ---------------------------
# Link to Claim Helper
# ---------------------------

def _render_link_to_claim_ui(utterance_id: int, surface: str, gloss: str):
    """Render the inline UI for linking an utterance to a claim."""
    if not is_logged_in():
        st.caption("🔒 Log in to link to claims")
        return
    
    store = get_claim_store()
    claims = store.get_all_claims()
    
    # Show existing links for this utterance
    linked_claims = store.get_claims_by_utterance(utterance_id)
    if linked_claims:
        st.markdown("**Already linked to:**")
        for c in linked_claims:
            icon = CLAIM_STATUSES.get(c.status, {}).get("icon", "📝")
            st.caption(f"{icon} {c.title}")
        st.markdown("---")
    
    if not claims:
        st.info("No claims yet. Create one on the Claims page.")
        return
    
    # Claim selection dropdown
    claim_options = {
        c.id: f"{CLAIM_STATUSES[c.status]['icon']} {c.title} ({CLAIM_CATEGORIES[c.category]['name']})"
        for c in claims
    }
    selected_claim_id = st.selectbox(
        "Select claim",
        options=list(claim_options.keys()),
        format_func=lambda x: claim_options[x],
        key=f"discovery_link_claim_{utterance_id}",
        label_visibility="collapsed",
    )
    
    # Evidence type
    evidence_type = st.radio(
        "Evidence type",
        options=["supports", "contradicts", "neutral"],
        format_func=lambda x: {"supports": "✅ Supports", "contradicts": "❌ Contradicts", "neutral": "➖ Neutral"}[x],
        horizontal=True,
        key=f"discovery_evidence_type_{utterance_id}",
        label_visibility="collapsed",
    )
    
    # Note
    note = st.text_area(
        "Note (how does this example relate to the claim?)",
        placeholder="e.g., Shows the expected vowel harmony pattern...",
        key=f"discovery_evidence_note_{utterance_id}",
        height=80,
        label_visibility="collapsed",
    )
    
    # Link button
    if st.button("📎 Link to Claim", use_container_width=True, key=f"btn_link_claim_{utterance_id}"):
        if not note.strip():
            st.error("Please add a note explaining how this example relates to the claim")
        else:
            claim = store.get_claim(selected_claim_id)
            if claim:
                evidence = Evidence.create(
                    utterance_id=utterance_id,
                    evidence_type=evidence_type,
                    note=note.strip(),
                    added_by=get_username(),
                    surface_preview=surface[:100],
                    gloss_preview=gloss[:100],
                )
                claim.add_evidence(evidence)
                store.update_claim(claim)
                st.success(f"📎 Linked to: {claim.title[:30]}...")
                st.rerun()


# ---- Google Drive availability (delegates to the storage.gdrive module) ----
_GDRIVE_AVAILABLE = _is_gdrive_configured()


def save_corpus_to_gdrive(corpus) -> bool:
    """Save corpus to SQLite + Google Drive, updating session state."""
    cid = st.session_state.get("main__corpus_id", 1)
    ok, err = _save_to_gdrive(corpus.data, cid)
    if not ok:
        st.error(err)
        return False
    st.session_state["unsaved_changes"] = False
    st.session_state["last_saved_at"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return True


def load_corpus_from_gdrive():
    """Download from Google Drive and return corpus data."""
    data = _load_from_gdrive()
    if data is None:
        st.warning("Drive download failed or returned empty.")
    return data

# Where your corpus lives
CORPUS_PATH = Path("app") / CORPUS_PICKLE_FILENAME   # kept for legacy fallback
BACKUP_DIR = SQLITE_DB_PATH.parent / "backups"
BACKUP_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
        page_title="Annotation",
        page_icon="🏠",  # Optional: set a favicon for the browser tab
        layout="wide"  # Optional: set the page layout
    )
#with open( "app/style.css" ) as css:
#    st.markdown( f'<style>{css.read()}</style>' , unsafe_allow_html= True)

# ---------- Annotation helpers ----------

def _persist_current_utterance():
    """Save the current utterance to the database so label changes survive reruns."""
    try:
        _uid = st.session_state.get("main__utterance_id", 0)
        _cid = st.session_state.get("main__corpus_id", 1)
        _utt = corpus.data[_uid]
        _corpus_store.update_utterance(_uid, _utt, corpus_id=_cid)
    except Exception:
        pass


def set_annotation(annotation, label=None, input_annot=None, gold=False, candidate=False):
    if not editing_enabled():
        return
    if gold:
        annotation.set_label("gold", 1)
        annotation.set_label("gold_by", get_username())
        annotation.set_label("gold_at", dt.datetime.now().isoformat())
    elif candidate:
        annotation.set_label("candidate", 1)
        annotation.set_label("candidate_by", get_username())
        annotation.set_label("candidate_at", dt.datetime.now().isoformat())
    else:
        annotation.set_label(label, input_annot)
    _persist_current_utterance()
    st.session_state["unsaved_changes"] = True


def remove_annotation(annotation):
    if not editing_enabled():
        return
    for key in ("gold", "gold_by", "gold_at",
                "candidate", "candidate_by", "candidate_at"):
        try:
            annotation.delete_label(key)
        except Exception:
            (annotation.labels or {}).pop(key, None)
    _persist_current_utterance()
    st.session_state["unsaved_changes"] = True


# ---------- LLM (OpenAI) helpers (see llm_helpers.py) ----------
# Most LLM functions have been moved to llm_helpers.py
# Keep app-specific helper that uses Streamlit for UI feedback

def _format_interps_for_llm(analysis) -> list[dict]:
    """Local wrapper using shared function."""
    return format_interps_for_llm(analysis)

def _guess_index_from_payload(result: dict, interps: list[dict]):
    """Local wrapper using shared function."""
    return guess_index_from_payload(result, interps)

def apply_gold_choice(analysis, chosen_index: int):
    """
    Clear any existing gold labels on this analysis' annotations, then set the chosen one.
    """
    if not editing_enabled():
        return False
    anns = getattr(analysis, "annotations", []) or []
    if not isinstance(chosen_index, int) or not (0 <= chosen_index < len(anns)):
        st.warning("Chosen index is out of range for this analysis.")
        return False

    # Clear gold from ALL annotations (use pop to avoid KeyError)
    for ann in anns:
        try:
            ann.labels.pop("gold", None)
        except Exception:
            # in case labels isn't a plain dict
            if hasattr(ann, "delete_label"):
                try:
                    ann.delete_label("gold")
                except Exception:
                    pass

    # Set gold on the chosen one (with provenance)
    set_annotation(anns[chosen_index], gold=True)
    return True

# --- TAGS PANEL HELPERS ---

TAG_CATEGORIES = [
    ("grammatical_tags", "Grammatical tags"),
    ("local_tags", "Local tags"),
    ("topical_tags", "Topical tags"),
]

# ANALYSIS_PALETTE and analysis_color imported from ui.igt

def _ensure_tag_lists(md: dict):
    """Make sure metadata has the three tag lists."""
    if md is None:
        md = {}
    for k, _label in TAG_CATEGORIES:
        md.setdefault(k, [])
        if md[k] is None:
            md[k] = []
    return md

def _all_known_tags(corpus, category_key: str) -> list[str]:
    """Collect all unique tags across the corpus for suggestions."""
    seen = set()
    for u in corpus.data:
        md = getattr(u, "metadata", {}) or {}
        vals = md.get(category_key) or []
        for t in vals:
            if isinstance(t, str):
                seen.add(t)
    return sorted(seen)

def _add_tag_action(cat_key: str, utt_idx: int):
    utt = corpus.data[utt_idx]
    md = _ensure_tag_lists(getattr(utt, "metadata", {}) or {})
    setattr(utt, "metadata", md)
    st.session_state["unsaved_changes"] = True

    typed = (st.session_state.get(f"tag_add_{cat_key}_{utt_idx}", "") or "").strip()
    picked = st.session_state.get(f"tag_pick_{cat_key}_{utt_idx}", "") or ""
    new_tag = typed or picked
    if new_tag and new_tag not in md[cat_key]:
        md[cat_key].append(new_tag)
        # clear inputs
        st.session_state[f"tag_add_{cat_key}_{utt_idx}"] = ""
        st.session_state[f"tag_pick_{cat_key}_{utt_idx}"] = ""
        st.toast(f"Added tag “{new_tag}”")

def _remove_tags_action(cat_key: str, utt_idx: int):
    utt = corpus.data[utt_idx]
    md = _ensure_tag_lists(getattr(utt, "metadata", {}) or {})
    setattr(utt, "metadata", md)
    st.session_state["unsaved_changes"] = True

    selected = st.session_state.get(f"tag_rm_{cat_key}_{utt_idx}", []) or []
    if selected:
        md[cat_key] = [t for t in md[cat_key] if t not in set(selected)]
        st.session_state[f"tag_rm_{cat_key}_{utt_idx}"] = []
        st.toast("Removed selected tags")

# --- Generic metadata helpers (key/value) ---

def _kv_add(owner, key_in: str, val_in: str):
    if not editing_enabled():
        return False
    if not isinstance(key_in, str) or not key_in.strip():
        return False
    md = getattr(owner, "metadata", None) or {}
    setattr(owner, "metadata", md)
    md[key_in] = val_in
    st.session_state["unsaved_changes"] = True
    return True


def _kv_remove(owner, keys):
    if not editing_enabled():
        return False
    md = getattr(owner, "metadata", None) or {}
    setattr(owner, "metadata", md)
    changed = False
    for k in (keys or []):
        if k in md:
            md.pop(k, None)
            changed = True
    if changed:
        st.session_state["unsaved_changes"] = True
    return changed


# ann_status, analysis_status, sort_analyses imported from engine.annotation.metrics

# ---------- APP LAYOUT ----------

def _sidebar_corpus_info(corpus):
    """Show corpus metrics inside a single collapsible Metrics group."""
    with st.sidebar.expander("📊 Metrics", expanded=False):
        if not corpus.data:
            st.info("No data loaded.")
            return

        # ── Count annotation progress ──
        n_total = len(corpus.data)
        n_with_analyses = 0
        n_fully_gold = 0
        n_fully_candidate = 0
        n_candidate_only = 0

        total_analyses = 0
        analyses_with_gold = 0
        analyses_with_candidate = 0
        analyses_declined = 0
        analyses_both = 0
        analyses_agree = 0
        analyses_disagree = 0

        for u in corpus.data:
            analyses = getattr(u.stanza, "analyses", []) or []
            if analyses:
                n_with_analyses += 1
                all_gold = True
                all_candidate = True
                any_candidate_only = False
                for a in analyses:
                    total_analyses += 1
                    anns = a.annotations or []
                    gold_idxs = set()
                    cand_idx = None
                    for ann_i, ann in enumerate(anns):
                        _lbl = ann.labels or {}
                        if _lbl.get("gold"):
                            gold_idxs.add(ann_i)
                        if _lbl.get("candidate"):
                            cand_idx = ann_i

                    has_gold = bool(gold_idxs)
                    has_cand = cand_idx is not None

                    if has_gold:
                        analyses_with_gold += 1
                    else:
                        all_gold = False
                    if has_cand:
                        analyses_with_candidate += 1
                    else:
                        all_candidate = False
                    if has_cand and not has_gold:
                        any_candidate_only = True

                    _a_md = getattr(a, "metadata", None) or {}
                    if _a_md.get("candidate_declined") and not has_cand:
                        analyses_declined += 1

                    if has_gold and has_cand:
                        analyses_both += 1
                        if cand_idx in gold_idxs:
                            analyses_agree += 1
                        else:
                            analyses_disagree += 1

                if all_gold:
                    n_fully_gold += 1
                if all_candidate:
                    n_fully_candidate += 1
                if any_candidate_only and not all_gold:
                    n_candidate_only += 1

        # ── Compact display ──
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Utterances", n_total)
            st.metric("With Analyses", n_with_analyses)
        with col2:
            st.metric("Total Analyses", total_analyses)
            st.metric("⭐ Gold Analyses", analyses_with_gold)

        gold_pct = n_fully_gold / n_total if n_total > 0 else 0
        st.progress(gold_pct, text=f"⭐ Gold complete: {n_fully_gold}/{n_total} ({gold_pct:.0%})")

        cand_pct = n_fully_candidate / n_total if n_total > 0 else 0
        st.progress(cand_pct, text=f"🔵 Candidate complete: {n_fully_candidate}/{n_total} ({cand_pct:.0%})")

        if n_candidate_only:
            st.caption(f"🔵 {n_candidate_only} utterance(s) with candidates only (no gold)")

        # Analysis breakdown
        if total_analyses > 0:
            st.markdown("**Per-analysis:**")
            m1, m2 = st.columns(2)
            with m1:
                st.metric("🔵 Candidate", analyses_with_candidate)
            with m2:
                _unannotated = total_analyses - max(analyses_with_gold, analyses_with_candidate)
                st.metric("🔴 Unannotated", _unannotated)
            if analyses_declined:
                st.caption(f"⚪ {analyses_declined} declined by LLM")

        # Agreement
        if analyses_both > 0:
            st.markdown("**Gold ↔ Candidate Agreement:**")
            agree_pct = analyses_agree / analyses_both
            st.progress(agree_pct, text=f"{analyses_agree}/{analyses_both} agree ({agree_pct:.0%})")
            if analyses_disagree > 0:
                st.caption(f"❌ {analyses_disagree} disagree — review for reconciliation")

# --- MAIN APP LOGIC ---

FST_SCRIPT = str(FST_SCRIPT_PATH)

@st.cache_resource
def init_fst(script_path: str = FST_SCRIPT) -> bool:
    """Load the FST grammar into the shared engine."""
    try:
        script = Path(script_path).read_text(encoding="utf-8")
    except Exception as e:
        st.error(f"Could not read FST script at {script_path}: {e}")
        return False
    # HFST resolves 'read lexc' paths relative to CWD, so temporarily
    # switch to the script's directory so relative paths work.
    script_dir = str(Path(script_path).resolve().parent)
    prev_cwd = os.getcwd()
    try:
        os.chdir(script_dir)
        engine.parse_line(script)
        return True
    except Exception as e:
        st.error(f"Failed to load FST into engine: {e}")
        return False
    finally:
        os.chdir(prev_cwd)

fst_ok = init_fst()

# Check if transliterator loaded successfully
if translit_manual is None:
    st.warning("⚠️ Transliterator not loaded. Editing utterances may not work correctly.", icon="⚠️")

def load_corpus(corpus_id: int = 1):
    corpus, warning = _load_corpus(
        corpus_id=corpus_id,
        corpus_pickle_path=CORPUS_PATH,
        gdrive_available=_GDRIVE_AVAILABLE,
    )
    if warning:
        st.warning(warning)
    return corpus

# ── Sync YAML-declared corpora to DB ──
_corpus_store = get_corpus_store()
from dataclasses import asdict as _asdict
_synced_corpora = []
for _cdef in CORPUS_DEFINITIONS:
    _fields = {k: v for k, v in _asdict(_cdef).items() if v}
    _name = _fields.pop("name")
    _cid = _corpus_store.ensure_corpus(_name, **_fields)
    _synced_corpora.append({"id": _cid, "name": _name, **_fields})

# ── Corpus selector (session state + store query) ──
if hasattr(_corpus_store, "list_corpora"):
    _available_corpora = _corpus_store.list_corpora()
else:
    _logger.warning(
        "Corpus store %s has no list_corpora(); using compatibility fallback.",
        type(_corpus_store).__name__,
    )
    _available_corpora = sorted(_synced_corpora, key=lambda c: c["id"])
_corpus_sel_key = "main__corpus_id"
if _corpus_sel_key not in st.session_state:
    st.session_state[_corpus_sel_key] = 1
_active_corpus_id = st.session_state[_corpus_sel_key]

corpus = load_corpus(corpus_id=_active_corpus_id)

ensure_stanzas(corpus)

#with st.sidebar:
#    st.image("img/map.png", width=600)

# Local save helper and sidebar menu (defined before first use)

def save_corpus_now(corpus):
    """Save corpus.data via the SQLite storage layer and a timestamped .db backup."""
    corpus_id = st.session_state.get("main__corpus_id", 1)
    ok, err = _save_corpus(corpus.data, corpus_id, SQLITE_DB_PATH, BACKUP_DIR)
    if ok:
        st.session_state["unsaved_changes"] = False
        st.session_state["last_saved_at"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.sidebar.success("Saved successfully")
        return True
    else:
        st.sidebar.error(err)
        return False


def render_app_menu():
    """Sidebar controls organized in 3 groups: Account, Sync, Metrics."""
    # Quick navigation to read-only Corpus Viewer.
    try:
        st.sidebar.page_link("pages/01_Corpus.py", label="Corpus Viewer", icon="📖")
        st.sidebar.markdown("---")
    except Exception:
        # Older Streamlit: page_link may not exist; skip silently.
        pass

    # ── Group 1: Account (login + edit lock) ──
    with st.sidebar.expander("👤 Account", expanded=True):
        render_login_widget("sidebar_discovery")

        if not password_configured():
            st.success("Editing enabled (no password configured)")
            persist_edit_unlocked(True)
        elif not editing_enabled():
            pw = st.text_input("Password", type="password", key="llm_pw")
            if st.button("Unlock editing", key="btn_unlock_editing"):
                if check_password(pw or ""):
                    persist_edit_unlocked(True)
                    st.rerun()
                else:
                    st.error("Incorrect password")
        else:
            st.success("Editing unlocked")
            if st.button("Lock editing", key="btn_lock_editing"):
                persist_edit_unlocked(False)
                st.rerun()

    # ── Group 2: Sync (save / load / GDrive) ──
    with st.sidebar.expander("💾 Sync", expanded=True):
        if st.session_state.get("unsaved_changes", False):
            st.warning("Unsaved changes pending")
        else:
            st.caption(f"Last saved: {st.session_state.get('last_saved_at', '—')}")

        if st.button("Save locally", key="btn_save_local", width="stretch"):
            save_corpus_now(corpus)

        if _GDRIVE_AVAILABLE:
            if st.button("Save to Google Drive", key="btn_save_drive", width="stretch"):
                save_corpus_to_gdrive(corpus)
        else:
            st.caption("Google Drive sync not configured.")

        st.markdown("---")

        if st.button("Reload corpus (clear cache)", key="btn_reload_clear", width="stretch"):
            st.cache_resource.clear()
            st.cache_data.clear()
            st.session_state["unsaved_changes"] = False
            st.rerun()

        if _GDRIVE_AVAILABLE:
            if st.button("Load latest from Google Drive", key="btn_load_drive", width="stretch"):
                data = load_corpus_from_gdrive()
                if data is not None:
                    corpus.data = data
                    st.session_state["unsaved_changes"] = False
                    st.success("Loaded from Drive")
                else:
                    st.info("No file found on Drive")


_sidebar_corpus_info(corpus)
render_app_menu()

# --- Unsaved changes warning banner ---
if st.session_state.get("unsaved_changes", False):
    _save_msg = ("You have unsaved changes! Use the sidebar to save."
                 if not _GDRIVE_AVAILABLE else
                 "You have unsaved changes! Use the sidebar to save to Google Drive.")
    st.warning(_save_msg, icon="⚠️")

# --- Compute annotation progress metrics ---
utterance_coverages, gold_complete, n_complete = compute_corpus_metrics(corpus.data)
n_total = len(corpus.data)


# --- Move progress metrics to sidebar ---
with st.sidebar:
    avg_cov = sum(utterance_coverages) / len(utterance_coverages) if utterance_coverages else 0
    st.caption(f"📊 Coverage: {avg_cov:.0%} · Gold: {n_complete}/{n_total} · Needs work: {n_total - n_complete}")

# --- Load Discovery + shared IGT CSS ---
_css_dir = Path(__file__).parent / "style"
_css_path = _css_dir / "style_discovery.css"
_igt_css_path = _css_dir / "style_igt.css"
if _css_path.exists():
    from config import SURFACE_FONT_IMPORT_URL, SURFACE_FONT_FAMILY
    _font_import = f"@import url('{SURFACE_FONT_IMPORT_URL}');" if SURFACE_FONT_IMPORT_URL else ""
    _font_vars = f":root {{ --surface-font: {SURFACE_FONT_FAMILY}; }}"
    _igt_css = _igt_css_path.read_text() if _igt_css_path.exists() else ""
    st.markdown(f"<style>{_font_import}\n{_font_vars}\n{_igt_css}\n{_css_path.read_text()}</style>", unsafe_allow_html=True)

# ── Corpus selector bar ──
_corpus_names = {c["id"]: c["name"] for c in _available_corpora}
_corpus_ids = list(_corpus_names.keys())

def _on_corpus_change():
    new_id = st.session_state["_corpus_select_widget"]
    if new_id != st.session_state.get(_corpus_sel_key):
        st.session_state[_corpus_sel_key] = new_id
        st.session_state["main__utterance_id"] = 0

_show_corpus_bar = len(_corpus_ids) > 1 or st.session_state.get("_show_new_corpus")
if _show_corpus_bar:
    _cc1, _cc2, _cc3 = st.columns([3, 3, 1])
    with _cc1:
        st.selectbox(
            "Corpus",
            options=_corpus_ids,
            format_func=lambda cid: _corpus_names.get(cid, f"#{cid}"),
            key="_corpus_select_widget",
            on_change=_on_corpus_change,
            index=_corpus_ids.index(_active_corpus_id) if _active_corpus_id in _corpus_ids else 0,
            label_visibility="collapsed",
        )
    with _cc2:
        _active_meta = next(
            (c for c in _available_corpora if c["id"] == _active_corpus_id), {})
        _desc_parts = []
        if _active_meta.get("description"):
            _desc_parts.append(_active_meta["description"])
        if _active_meta.get("source_type"):
            _desc_parts.append(_active_meta["source_type"])
        if _active_meta.get("date"):
            _desc_parts.append(_active_meta["date"])
        if _desc_parts:
            st.caption(" · ".join(_desc_parts))
        else:
            _active_n = len(corpus.data)
            st.caption(f"{_active_n} utterance{'s' if _active_n != 1 else ''}")
    with _cc3:
        if st.button("＋", key="btn_new_corpus", help="Create new corpus"):
            st.session_state["_show_new_corpus"] = True
            st.rerun()

if st.session_state.get("_show_new_corpus"):
    from models.linguistic import CORPUS_SOURCE_TYPES, CORPUS_MEDIA
    with st.container(border=True):
        st.markdown("**New corpus**")
        _nc1, _nc2 = st.columns(2)
        with _nc1:
            _new_name = st.text_input("Name *", key="_new_corpus_name",
                                      placeholder="e.g. fieldwork_2024")
            _new_desc = st.text_input("Description",
                                      key="_new_corpus_desc",
                                      placeholder="Elicitation sessions, June 2024")
            _new_source = st.selectbox("Source type", [""] + CORPUS_SOURCE_TYPES,
                                       key="_new_corpus_source")
            _new_date = st.text_input("Date", key="_new_corpus_date",
                                      placeholder="c. 1760 or 2026-03-15")
        with _nc2:
            _new_speaker = st.text_input("Speaker / consultant",
                                         key="_new_corpus_speaker",
                                         placeholder="e.g. Consultant A")
            _new_variety = st.text_input("Variety / dialect",
                                         key="_new_corpus_variety")
            _new_medium = st.selectbox("Medium", [""] + CORPUS_MEDIA,
                                       key="_new_corpus_medium")
            _new_citation = st.text_input("Citation",
                                          key="_new_corpus_citation",
                                          placeholder="How to cite this corpus")
        _btn1, _btn2, _ = st.columns([1, 1, 4])
        with _btn1:
            if st.button("Create", key="btn_create_corpus", type="primary"):
                _nn = (_new_name or "").strip()
                if not _nn:
                    st.error("Name is required")
                elif _nn in _corpus_names.values():
                    st.error(f"Corpus '{_nn}' already exists")
                else:
                    _create_kw = dict(
                        description=(_new_desc or "").strip(),
                        source_type=_new_source or "",
                        date=(_new_date or "").strip(),
                        speaker=(_new_speaker or "").strip(),
                        variety=(_new_variety or "").strip(),
                        medium=_new_medium or "",
                        citation=(_new_citation or "").strip(),
                    )
                    _new_cid = _corpus_store.create_corpus(_nn, **_create_kw)
                    st.session_state[_corpus_sel_key] = _new_cid
                    st.session_state["main__utterance_id"] = 0
                    st.session_state.pop("_show_new_corpus", None)
                    st.rerun()
        with _btn2:
            if st.button("Cancel", key="btn_cancel_new_corpus"):
                st.session_state.pop("_show_new_corpus", None)
                st.rerun()

st.title(f"{LANGUAGE_NAME} Annotation Workbench")

if not corpus.data:
    st.info(
        "No utterances loaded yet. Load a corpus from Google Drive or import "
        "data via the storage layer, then refresh this page. "
        "In the meantime, the **📖 Corpus Viewer** in the sidebar will also be empty."
    )
    st.stop()

# --- Navigation setup (callbacks defined before widgets) ---
max_idx = max(0, len(corpus.data) - 1)
sel_key = "main__utterance_id"

# Initialize session state — restore from query params on fresh session
if sel_key not in st.session_state:
    _qp_utt = st.query_params.get("utt")
    if _qp_utt is not None:
        try:
            st.session_state[sel_key] = int(_qp_utt)
        except (ValueError, TypeError):
            st.session_state[sel_key] = 0
    else:
        st.session_state[sel_key] = 0

# Clamp the value to valid range
current_val = st.session_state[sel_key]
if not isinstance(current_val, int):
    current_val = 0
current_val = min(max(current_val, 0), max_idx)
if st.session_state[sel_key] != current_val:
    st.session_state[sel_key] = current_val

# Sync utterance index to query params (only if changed, to avoid rerun loop)
if st.query_params.get("utt") != str(current_val):
    st.query_params["utt"] = str(current_val)

def go_first():
    st.session_state[sel_key] = 0

def go_prev():
    st.session_state[sel_key] = max(0, st.session_state.get(sel_key, 0) - 1)

def go_next():
    st.session_state[sel_key] = min(max_idx, st.session_state.get(sel_key, 0) + 1)

def go_last():
    st.session_state[sel_key] = max_idx

# Find next incomplete
next_incomplete = None
for i in range(current_val + 1, n_total):
    if not gold_complete[i]:
        next_incomplete = i
        break
if next_incomplete is None:
    for i in range(0, current_val):
        if not gold_complete[i]:
            next_incomplete = i
            break

def go_next_incomplete():
    current = st.session_state.get(sel_key, 0)
    for i in range(current + 1, n_total):
        if not gold_complete[i]:
            st.session_state[sel_key] = i
            return
    for i in range(0, current):
        if not gold_complete[i]:
            st.session_state[sel_key] = i
            return

# ── Compact nav bar ──
_n1, _n2, _n3, _n4 = st.columns([0.8, 2, 2, 3])
with _n1:
    _nl, _nr = st.columns(2)
    with _nl:
        st.button("◀️", help="Previous (← or H)", use_container_width=True,
                   disabled=current_val <= 0, on_click=go_prev, key="nav_prev")
    with _nr:
        st.button("▶️", help="Next (→ or L)", use_container_width=True,
                   disabled=current_val >= max_idx, on_click=go_next, key="nav_next")
with _n2:
    st.number_input("Utterance", min_value=0, max_value=max_idx, key=sel_key, label_visibility="collapsed")
with _n3:
    st.button("⏩ Next incomplete", help="Next incomplete (N)",
              disabled=next_incomplete is None, use_container_width=True,
              on_click=go_next_incomplete, key="nav_incomplete")
with _n4:
    _nav_placeholder = st.empty()

# Get current utterance data
utterance_id = current_val
if not corpus.data:
    st.info(f'Corpus **{corpus.name}** is empty. Add utterances or switch to another corpus.')
    st.stop()

stz = corpus.data[utterance_id].stanza
utt = corpus.data[utterance_id]
md = _ensure_tag_lists(getattr(utt, "metadata", {}) or {})
setattr(utt, "metadata", md)

# ============================================================
# MAIN LAYOUT — Restructured: nav → utterance → analyses
# ============================================================

from text_highlighter import text_highlighter

# --- Pre-compute per-token analysis status + analysis index for unified IGT ---
from ui.igt_data import extract_igt_data
_igt = extract_igt_data(stz, _TAG_GLOSSARY)
tokens = _igt.tokens
morph_line, meaning_line = _igt.morph_line, _igt.meaning_line
token_analysis_idx, token_status = _igt.token_analysis_idx, _igt.token_status
_sorted_analyses = _igt.sorted_analyses
has_gaps = _igt.has_gaps

# Build status summary and render into nav bar placeholder
_ed = editing_enabled()
_status_parts = []
if gold_complete[utterance_id]:
    _status_parts.append("✅ All gold set")
else:
    _statuses = [analysis_status(a) for a in (stz.analyses or [])]
    if "candidate" in _statuses:
        _status_parts.append("🔵 Has candidates")
    elif "declined" in _statuses:
        _status_parts.append("⚪ LLM reviewed")
    else:
        _status_parts.append("⚠️ Needs annotation")
_status_parts.append(f"{len(stz.analyses or [])} analyses")
_status_parts.append(f"Coverage: {utterance_coverages[utterance_id]:.0%}")
if has_gaps:
    _status_parts.append("🔴 Gaps")
_lock = "🔒 " if not _ed else ""
# Progress bar data
_n_with_cov = sum(1 for c in utterance_coverages if c > 0)
_n_partial = _n_with_cov - n_complete
_gold_pct = (n_complete / n_total * 100) if n_total else 0
_partial_pct = (_n_partial / n_total * 100) if n_total else 0
_nav_placeholder.markdown(
    f'<div class="nav-info">'
    f'<strong>{LANGUAGE_NAME}</strong> · <em>{corpus.name}</em> · {current_val} of {n_total}<br>'
    f'{_lock}{" · ".join(_status_parts)}'
    f'<div class="nav-progress" title="Gold: {n_complete} · Analyzed: {_n_partial} · Total: {n_total}">'
    f'<div class="prog-gold" style="width:{_gold_pct:.1f}%"></div>'
    f'<div class="prog-cand" style="width:{_partial_pct:.1f}%"></div>'
    f'</div>'
    f'</div>',
    unsafe_allow_html=True,
)

# Number of analyses for palette assignment
_n_analyses = len(stz.analyses or [])

_acol = analysis_color

# Session key for selected analysis span (defined early for IGT highlight)
_inline_sel_key = f"inline_span_sel_{utterance_id}"
_current_sel = st.session_state.get(_inline_sel_key)
# Gap-selection: token range with no analysis (tok_start, tok_end)
_gap_sel_key = f"gap_span_sel_{utterance_id}"
_current_gap = st.session_state.get(_gap_sel_key)  # (tok_start, tok_end) or None

# ── Build IGT HTML (delegated to ui.igt) ──
_token_tips = _igt.token_tips

igt_html = build_igt_html(
    tokens=tokens,
    morph_line=morph_line,
    meaning_line=meaning_line,
    token_analysis_idx=token_analysis_idx,
    token_status=token_status,
    current_sel=_current_sel,
    current_gap=_current_gap,
    tag_glossary=_TAG_GLOSSARY,
    token_tips=_token_tips,
)


# --- Granular dirty tracking ---
if "dirty_utterance_ids" not in st.session_state:
    st.session_state["dirty_utterance_ids"] = set()

def _mark_dirty(uid=None):
    """Mark an utterance as dirty (unsaved). Uses current utterance_id if uid is None."""
    _uid = uid if uid is not None else utterance_id
    st.session_state.setdefault("dirty_utterance_ids", set()).add(_uid)
    st.session_state["unsaved_changes"] = True

# Edit mode state
edit_mode_key = "edit_mode_active"
editing_utterance_key = "editing_utterance_id"
if edit_mode_key not in st.session_state:
    st.session_state[edit_mode_key] = False
if editing_utterance_key not in st.session_state:
    st.session_state[editing_utterance_key] = None

is_editing_current = (
    st.session_state[edit_mode_key]
    and st.session_state[editing_utterance_key] == utterance_id
    and editing_enabled()
)

# ── Utterance card: surface + IGT + gloss ──
st.markdown('<div class="section-hdr">📖 Utterance</div>', unsafe_allow_html=True)
_surface_display = utt.surface
_gloss_display = utt.gloss or '—'
_src_id = (utt.metadata or {}).get('source') or (utt.metadata or {}).get('doc_id') or (utt.metadata or {}).get('document') or None
_src_chip = f'<span class="utt-source-id">📄 {_src_id}</span>' if _src_id else ''
st.markdown(
    f'<div class="utt-card">'
    f'<div class="utt-surface">{_surface_display}</div>'
    f'{_src_chip}'
    f'</div>',
    unsafe_allow_html=True,
)
# Single-shot highlighter: only the most recent highlight is kept.
# Changing the key forces a fresh React mount, clearing old annotations.
_hl_gen_key = f"_hl_gen_{utterance_id}"
_hl_ann_key = f"_hl_ann_{utterance_id}"
if _hl_gen_key not in st.session_state:
    st.session_state[_hl_gen_key] = 0
_prev_ann = st.session_state.get(_hl_ann_key)
_init_anns = [_prev_ann] if _prev_ann else []

highlighted_text = text_highlighter(
    text=stz.normalized_surface,
    labels=[("📍", "#ff9900")],
    show_label_selector=False,
    annotations=_init_anns,
    key=f"hl_{utterance_id}_{st.session_state[_hl_gen_key]}",
)

# Detect new highlight → keep only latest, auto-select matching analysis,
# bump generation to reset component, then rerun once.
if (isinstance(highlighted_text, (list, tuple))
        and len(highlighted_text) > len(_init_anns)):
    _new_ann = highlighted_text[-1]
    st.session_state[_hl_ann_key] = _new_ann
    st.session_state[_hl_gen_key] += 1
    if isinstance(_new_ann, dict) and "start" in _new_ann and "end" in _new_ann:
        try:
            _ht_cs = int(_new_ann["start"])
            _ht_ce = int(_new_ann["end"])
            _ht_ts, _ht_te = char_span_to_token_span(stz.normalized_surface, _ht_cs, _ht_ce)
            _auto_sel_idx = find_best_analysis_overlap(_sorted_analyses, _ht_ts, _ht_te)
            if _auto_sel_idx is not None:
                st.session_state[_inline_sel_key] = _auto_sel_idx
                st.session_state.pop(_gap_sel_key, None)
            else:
                st.session_state[_gap_sel_key] = (_ht_ts, _ht_te)
                st.session_state.pop(_inline_sel_key, None)
        except Exception:
            pass
    st.rerun()
st.markdown(igt_html, unsafe_allow_html=True)
st.markdown(
    f'<div class="utt-gloss">\u2018{_gloss_display}\u2019</div>',
    unsafe_allow_html=True,
)
_utt_notes = (utt.metadata or {}).get('notes', '') or ''
if _utt_notes:
    st.markdown(
        f'<div class="utt-notes">{_utt_notes}</div>',
        unsafe_allow_html=True,
    )

# Hidden click-targets for IGT cell JS delegation (moved into _analysis_fragment)
_gap_tok_indices = [i for i in range(len(tokens)) if token_analysis_idx[i] < 0]

# JS: event delegation, tag filtering, button hiding (loaded from static/discovery.js)
_has_any_clickable = bool(_sorted_analyses) or bool(_gap_tok_indices)
if _has_any_clickable:
    stc.html(f"<script>{_DISCOVERY_JS}/* u{utterance_id} */</script>", height=0)

# ── Parse span selection (needed before action bar) ──
_last_sel = None
try:
    if isinstance(highlighted_text, (list, tuple)) and highlighted_text:
        _last_sel = highlighted_text[-1]
except Exception:
    pass

_valid_sel = isinstance(_last_sel, dict) and all(k in _last_sel for k in ("start", "end"))
_sel_tok_start = _sel_tok_end = 0
_sel_text = ""
_sel_overlapping = []
if _valid_sel:
    try:
        _sel_cs = int(_last_sel["start"])
        _sel_ce = int(_last_sel["end"])
        _sel_tok_start, _sel_tok_end = char_span_to_token_span(stz.normalized_surface, _sel_cs, _sel_ce)
        _sel_tokens = stz.surface.split()[_sel_tok_start:_sel_tok_end]
        _sel_text = " ".join(_sel_tokens)
        _sel_overlapping = find_overlapping_analyses(stz.analyses, _sel_tok_start, _sel_tok_end)
    except Exception:
        _valid_sel = False

# ── Pre-build IGT export data (used in action bar) ──
from ui.export_utils import build_utterance_igt_text, build_utterance_igt_latex, build_pdf_from_latex
_igt_text = build_utterance_igt_text(
    surface=utt.surface, tokens=tokens,
    morph_line=morph_line, meaning_line=meaning_line,
    gloss=utt.gloss or "",
)
_igt_latex = build_utterance_igt_latex(
    surface=utt.surface, tokens=tokens,
    morph_line=morph_line, meaning_line=meaning_line,
    gloss=utt.gloss or "", utterance_id=utterance_id,
)

# ── Action bar (compact) — grouped by purpose ──
# Group 1: Metadata/Edit | Group 2: Probe + Annotation Tools | Group 3: Export
st.markdown('<div class="section-hdr">⚡ Actions</div>', unsafe_allow_html=True)

def _action_caption(label: str):
    st.markdown(f'<div class="action-btn-caption">{label}</div>', unsafe_allow_html=True)

def _action_slot(render_control, label: str):
    _sp_l, _mid, _sp_r = st.columns([0.18, 0.64, 0.18], gap="small")
    with _mid:
        _value = render_control()
    _action_caption(label)
    return _value

total_tags = sum(len(md.get(cat_key, []) or []) for cat_key, _ in TAG_CATEGORIES)
_probe_text = (_sel_text or "").strip() if _valid_sel else (utt.surface or "").strip()
_probe_caption = "Probe span" if _valid_sel else "Probe"
_probe_btn = False
_do_reanalyze = False
_do_add_manual = False

_grp_meta, _grp_annot, _grp_export = st.columns([1.05, 1.45, 0.78], gap="medium")

# ─────── GROUP 1: METADATA/EDIT ───────
with _grp_meta:
    _bar_c1, _bar_c2, _bar_c3 = st.columns([1, 1, 1], gap="small")
    with _bar_c1:
        def enter_edit_mode():
            st.session_state[edit_mode_key] = True
            st.session_state[editing_utterance_key] = utterance_id
        _action_slot(
            lambda: st.button("✏️", help="Edit utterance (surface & gloss)", disabled=not _ed,
                              key=f"btn_edit_utt_{utterance_id}", on_click=enter_edit_mode,
                              use_container_width=True),
            "Edit",
        )
    with _bar_c2:
        _tag_btn = _action_slot(
            lambda: st.button("🏷️", help=f"View & manage tags ({total_tags} assigned)" if total_tags else "View available tags",
                              key=f"btn_tags_{utterance_id}", disabled=(total_tags == 0),
                              use_container_width=True),
            "Tags",
        )
    with _bar_c3:
        _claim_btn = _action_slot(
            lambda: st.button("📎", help="Link utterance to linguistic claim", key=f"btn_claim_{utterance_id}",
                              use_container_width=True),
            "Claim",
        )

# ─────── GROUP 2: PROBE + ANNOTATION TOOLS ───────
with _grp_annot:
    _bar_c4, _bar_c5, _bar_c6, _bar_c7 = st.columns([1.05, 1, 1.15, 1.15], gap="small")
    with _bar_c4:
        if _probe_text:
            _probe_btn = _action_slot(
                lambda: st.button(
                    "🔍",
                    key=f"btn_probe_analyzer_{utterance_id}",
                    use_container_width=True,
                    help="Open the Analyzer page with this text prefilled and run the FST there.",
                ),
                _probe_caption,
            )
        else:
            _action_slot(lambda: st.button("🔍", disabled=True, key=f"btn_probe_analyzer_disabled_{utterance_id}", use_container_width=True), "Probe")
    with _bar_c5:
        _ai_btn = _action_slot(
            lambda: st.button("🤖", help="Use LLM to suggest candidate interpretations for all analyses",
                              key=f"btn_ai_{utterance_id}", use_container_width=True),
            "Suggest",
        )
    with _bar_c6:
        _do_reanalyze = _action_slot(
            lambda: st.button(
                "🔄",
                disabled=not (_ed and _valid_sel),
                use_container_width=True,
                key="btn_reanalyze_top",
                help="Run morphological FST analysis on selected span",
            ),
            "Analyze",
        )
    with _bar_c7:
        _do_add_manual = _action_slot(
            lambda: st.button(
                "➕",
                disabled=not (_ed and _valid_sel),
                use_container_width=True,
                key="btn_add_manual_top",
                help="Create manual annotation for selected span (e.g., if FST fails)",
            ),
            "Manual",
        )

# ─────── GROUP 3: EXPORT ───────
with _grp_export:
    _bar_c8, _bar_c9 = st.columns([1, 1], gap="small")
    with _bar_c8:
        _action_slot(
            lambda: st.download_button(
                "📋", data=_igt_text.encode("utf-8"),
                file_name=f"utterance_{utterance_id}_igt.txt",
                mime="text/plain", help="Download IGT as plain text",
                key=f"dl_igt_txt_{utterance_id}",
                use_container_width=True,
            ),
            "Text",
        )
    with _bar_c9:
        _action_slot(
            lambda: st.download_button(
                "📝", data=_igt_latex.encode("utf-8"),
                file_name=f"utterance_{utterance_id}_igt.tex",
                mime="text/x-tex", help="Download IGT as LaTeX (gb4e \\gll format)",
                key=f"dl_igt_tex_{utterance_id}",
                use_container_width=True,
            ),
            "LaTeX",
        )

if _probe_btn:
    st.session_state.pop("adhoc__stanza", None)
    st.session_state.pop("adhoc__raw_text", None)
    st.session_state.pop("adhoc__analysis_focus_idx", None)
    st.session_state.pop("adhoc__ai_translation", None)
    st.session_state["adhoc__prefill_text"] = _probe_text
    st.session_state["adhoc__prefill_run"] = True
    st.switch_page("pages/03_Analyzer.py")

# ── Inline edit panel (expandable, below bar) ──
if is_editing_current:
    with st.container(border=True):
        st.markdown("##### ✏️ Edit Utterance")
        edit_surface_key = f"edit_surface_{utterance_id}"
        edit_gloss_key = f"edit_gloss_{utterance_id}"
        if edit_surface_key not in st.session_state:
            st.session_state[edit_surface_key] = utt.surface
        if edit_gloss_key not in st.session_state:
            st.session_state[edit_gloss_key] = utt.gloss

        ec1, ec2 = st.columns(2)
        with ec1:
            new_surface = st.text_area("Surface form", value=st.session_state[edit_surface_key],
                                       key=f"input_surface_{utterance_id}", height=68)
        with ec2:
            new_gloss = st.text_area("Gloss", value=st.session_state[edit_gloss_key],
                                     key=f"input_gloss_{utterance_id}", height=68)

        edit_notes_key = f"edit_notes_{utterance_id}"
        if edit_notes_key not in st.session_state:
            st.session_state[edit_notes_key] = (utt.metadata or {}).get('notes', '') or ''
        new_notes = st.text_input(
            "Notes", value=st.session_state[edit_notes_key],
            key=f"input_notes_{utterance_id}",
            placeholder="Internal annotation note (not exported)",
        )

        surface_changed = new_surface.strip() != utt.surface
        gloss_changed = new_gloss.strip() != (utt.gloss or "")
        notes_changed = new_notes.strip() != ((utt.metadata or {}).get('notes', '') or '')
        has_changes = surface_changed or gloss_changed or notes_changed

        if has_changes and surface_changed:
            st.warning("⚠️ Changing the surface will replace all existing analyses.")
        do_reanalyze = False
        if surface_changed:
            do_reanalyze = st.checkbox("Re-analyze after saving", value=True,
                                       key=f"chk_reanalyze_main_{utterance_id}")

        btn_c1, btn_c2, _ = st.columns([1, 1, 3])
        with btn_c1:
            if st.button("💾 Save", disabled=not has_changes, use_container_width=True,
                         key=f"btn_save_main_{utterance_id}"):
                try:
                    if gloss_changed:
                        utt.gloss = new_gloss.strip()
                    if notes_changed:
                        if not isinstance(utt.metadata, dict):
                            utt.metadata = dict(utt.metadata or {})
                        utt.metadata['notes'] = new_notes.strip() or None
                        if not utt.metadata['notes']:
                            utt.metadata.pop('notes', None)
                    if surface_changed:
                        new_surface_clean = new_surface.strip()
                        utt.surface = new_surface_clean
                        if "normalized" in utt.__dict__:
                            del utt.__dict__["normalized"]
                        if do_reanalyze:
                            transliterated = (translit_manual.transliterate(utt.normalized)
                                              if translit_manual else utt.normalized)
                            utt.stanza = fst_analyze_stanza(transliterated)
                        else:
                            transliterated = (translit_manual.transliterate(utt.normalized)
                                              if translit_manual else utt.normalized)
                            if utt.stanza:
                                utt.stanza.surface = transliterated
                                if "normalized_surface" in utt.stanza.__dict__:
                                    del utt.stanza.__dict__["normalized_surface"]
                                utt.stanza.analyses = []
                            else:
                                utt.stanza = Stanza.__new__(Stanza)
                                utt.stanza.surface = transliterated
                                utt.stanza.analyses = []
                    _mark_dirty()
                    _persist_current_utterance()
                    st.session_state[edit_surface_key] = utt.surface
                    st.session_state[edit_gloss_key] = utt.gloss
                    st.session_state[edit_notes_key] = (utt.metadata or {}).get('notes', '') or ''
                    st.session_state[edit_mode_key] = False
                    st.session_state[editing_utterance_key] = None
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed: {e}")
        with btn_c2:
            def cancel_edit():
                st.session_state[edit_surface_key] = utt.surface
                st.session_state[edit_gloss_key] = utt.gloss
                st.session_state[edit_notes_key] = (utt.metadata or {}).get('notes', '') or ''
                st.session_state[edit_mode_key] = False
                st.session_state[editing_utterance_key] = None
            st.button("❌ Cancel", use_container_width=True,
                     key=f"btn_cancel_edit_{utterance_id}", on_click=cancel_edit)

# ── Panel toggles (updated when buttons clicked) ──
_tags_key = f"show_tags_{utterance_id}"
if _tag_btn:
    st.session_state[_tags_key] = not st.session_state.get(_tags_key, False)

_claim_key = f"show_claim_{utterance_id}"
if _claim_btn:
    st.session_state[_claim_key] = not st.session_state.get(_claim_key, False)

_ai_key = f"show_ai_{utterance_id}"
if _ai_btn:
    st.session_state[_ai_key] = not st.session_state.get(_ai_key, False)

# ══════════════════════════════════════════════════════════════
# SPAN SELECTION — actions (buttons rendered in action bar above)
# ══════════════════════════════════════════════════════════════
# Handle re-analyze action
if _do_reanalyze and _valid_sel:
    try:
        _sel_toks = (stz.surface or "").split()[_sel_tok_start:_sel_tok_end]
        _sel_surf = " ".join(_sel_toks)
        _span_analyses = analyze_spans_with_splits(_sel_surf)
        _span_analyses = remove_overlapping_analyses(_span_analyses)
        _preview_list = []
        for _pa in _span_analyses:
            _adj_meta = dict(_pa.metadata) if _pa.metadata else {}
            _split_info = _adj_meta.get("sub_token_split")
            if _split_info:
                _split_info = dict(_split_info)
                _split_info["token_index"] = _split_info["token_index"] + _sel_tok_start
                _adj_meta["sub_token_split"] = _split_info
            _preview_list.append(Analysis(
                surface=stz.surface,
                start=(_pa.start or 0) + _sel_tok_start,
                end=(_pa.end or 0) + _sel_tok_start,
                interpretations=_pa.interpretations,
                metadata=_adj_meta,
            ))
        _pk = f"reanalyze_preview_{utterance_id}_{_sel_tok_start}_{_sel_tok_end}"
        st.session_state[_pk] = {
            "analyses": _preview_list,
            "tok_start": _sel_tok_start, "tok_end": _sel_tok_end,
        }
        st.session_state["_reanalyze_params"] = {
            "tok_start": _sel_tok_start, "tok_end": _sel_tok_end,
            "span_text": _sel_text, "overlapping": _sel_overlapping,
        }
        st.rerun()
    except Exception as e:
        st.error(f"Re-analysis failed: {e}")

# Handle add manual analysis action — compute elide variants
_manual_preview_key = f"_manual_preview_{utterance_id}"

if _do_add_manual and _valid_sel and _manual_preview_key not in st.session_state:
    try:
        _elide_orig_ids = []
        _variant_lists = []
        if _sel_overlapping:
            _ovl_sorted = sorted(_sel_overlapping, key=lambda x: x[1].start or 0)
            for _oi, _oa, _ohuman in _ovl_sorted:
                _elide_orig_ids.append((_oa.start, _oa.end))
                _sorted_anns = sorted(
                    _oa.annotations or [],
                    key=lambda a: (0 if (a.labels or {}).get("gold") else
                                   1 if (a.labels or {}).get("candidate") else 2,
                                   a.index))
                _choices = [
                    (a.interpretation.morphologics or "???",
                     a.interpretation.meaning or "???")
                    for a in _sorted_anns
                ]
                if not _choices:
                    _obs = "_".join(_oa.observed_span) if _oa.observed_span else "???"
                    _choices = [(_obs, "???")]
                _variant_lists.append(_choices)

        _n_variants = 1
        for _vl in _variant_lists:
            _n_variants *= len(_vl)

        if _n_variants > 1:
            from itertools import product as _iproduct
            _all_variants = [list(v) for v in _iproduct(*_variant_lists)][:200]
            st.session_state[_manual_preview_key] = {
                "variants": _all_variants,
                "idx": 0,
                "tok_start": _sel_tok_start,
                "tok_end": _sel_tok_end,
                "elide_orig_ids": _elide_orig_ids,
            }
            st.rerun()
        else:
            # Single variant or no overlapping → create immediately
            if stz.analyses is None:
                stz.analyses = []
            if _variant_lists:
                _elide_m = "_".join(vl[0][0] for vl in _variant_lists)
                _elide_g = "_".join(vl[0][1] for vl in _variant_lists)
            else:
                _elide_m, _elide_g = "", ""
            _new_a = Analysis(stz.normalized_surface, _sel_tok_start, _sel_tok_end)
            _new_a.metadata = {"human_added": True}
            if _elide_orig_ids:
                _new_a.metadata["elided_from"] = _elide_orig_ids
            if _elide_m or _elide_g:
                _new_a.interpretations = [Interpretation(morphologics=_elide_m, meaning=_elide_g)]
            stz.analyses.append(_new_a)
            sort_analyses(stz)
            _mark_dirty()
            _persist_current_utterance()
            st.session_state[f"_auto_select_span_{utterance_id}"] = (_sel_tok_start, _sel_tok_end)
            if _elide_orig_ids:
                st.session_state[f"_elide_delete_prompt_{utterance_id}"] = _elide_orig_ids
            st.toast(f"Added manual analysis for tokens [{_sel_tok_start}, {_sel_tok_end})")
            st.rerun()
    except Exception as e:
        st.error(f"Failed: {e}")

# ── Manual variant selector ──
if _manual_preview_key in st.session_state:
    _mpd = st.session_state[_manual_preview_key]
    _mp_vars = _mpd["variants"]
    _mp_idx = _mpd["idx"]
    _mp_cur = _mp_vars[_mp_idx]
    _mp_m = "_".join(m for m, g in _mp_cur)
    _mp_g = "_".join(g for m, g in _mp_cur)
    _mp_ts, _mp_te = _mpd["tok_start"], _mpd["tok_end"]
    _mp_eids = _mpd["elide_orig_ids"]
    _mp_toks = (stz.surface or "").split()[_mp_ts:_mp_te]

    with st.container(border=True):
        st.markdown(
            f'**➕ Manual annotation for** ***{" ".join(_mp_toks)}*** '
            f'— variant **{_mp_idx + 1}** of **{len(_mp_vars)}**')
        st.code(f"{_mp_m}\n{_mp_g}", language=None)
        _vc1, _vc2, _vc3, _vc4, _ = st.columns([1, 1, 1, 1, 4])
        with _vc1:
            if st.button("◀", key="manual_prev_var", use_container_width=True,
                         disabled=(len(_mp_vars) <= 1)):
                _mpd["idx"] = (_mp_idx - 1) % len(_mp_vars)
                st.rerun()
        with _vc2:
            if st.button("▶", key="manual_next_var", use_container_width=True,
                         disabled=(len(_mp_vars) <= 1)):
                _mpd["idx"] = (_mp_idx + 1) % len(_mp_vars)
                st.rerun()
        with _vc3:
            if st.button("✅ Create", type="primary", key="manual_create_var",
                         use_container_width=True, disabled=not editing_enabled()):
                if stz.analyses is None:
                    stz.analyses = []
                _new_a = Analysis(stz.normalized_surface, _mp_ts, _mp_te)
                _new_a.metadata = {"human_added": True}
                if _mp_eids:
                    _new_a.metadata["elided_from"] = _mp_eids
                if _mp_m or _mp_g:
                    _new_a.interpretations = [Interpretation(morphologics=_mp_m, meaning=_mp_g)]
                stz.analyses.append(_new_a)
                sort_analyses(stz)
                _mark_dirty()
                _persist_current_utterance()
                st.session_state[f"_auto_select_span_{utterance_id}"] = (_mp_ts, _mp_te)
                if _mp_eids:
                    st.session_state[f"_elide_delete_prompt_{utterance_id}"] = _mp_eids
                del st.session_state[_manual_preview_key]
                st.toast(f"Added manual analysis for tokens [{_mp_ts}, {_mp_te})")
                st.rerun()
        with _vc4:
            if st.button("Cancel", key="manual_cancel_var", use_container_width=True):
                del st.session_state[_manual_preview_key]
                st.rerun()

# ── Elide: "delete original analyses?" prompt ──
_elide_del_key = f"_elide_delete_prompt_{utterance_id}"
if _elide_del_key in st.session_state:
    _elide_ids = st.session_state[_elide_del_key]  # list of (start, end) tuples
    # Find matching analyses by identity (start, end) — stable after re-sort
    _elide_match_indices = []
    _elide_labels = []
    for _i, _a in enumerate(stz.analyses or []):
        if (_a.start, _a.end) in _elide_ids:
            # Skip the newly-created elided analysis itself
            if not (getattr(_a, "metadata", None) or {}).get("elided_from"):
                _elide_match_indices.append(_i)
                _elide_labels.append(" ".join(_a.observed_span) if _a.observed_span else f"[{_a.start}:{_a.end}]")
    if _elide_labels:
        with st.container(border=True):
            st.markdown(
                f"**🔗 Elided {len(_elide_labels)} analysis/es** into the new manual span. "
                f"Delete the originals?"
            )
            st.caption(f"Spans: {', '.join(_elide_labels)}")
            _edc1, _edc2, _ = st.columns([1.5, 1.5, 4])
            with _edc1:
                if st.button("🗑️ Delete originals", type="primary",
                             use_container_width=True, key="btn_elide_delete",
                             disabled=not editing_enabled()):
                    # Find the manual analysis span before deleting (for auto-select)
                    _manual_span = None
                    for _ma in (stz.analyses or []):
                        if (getattr(_ma, "metadata", {}) or {}).get("elided_from"):
                            _manual_span = (_ma.start, _ma.end)
                            break
                    # Delete in reverse index order to preserve positions
                    for _ei in sorted(_elide_match_indices, reverse=True):
                        if stz.analyses and 0 <= _ei < len(stz.analyses):
                            del stz.analyses[_ei]
                    _mark_dirty()
                    _persist_current_utterance()
                    del st.session_state[_elide_del_key]
                    if _manual_span:
                        st.session_state[f"_auto_select_span_{utterance_id}"] = _manual_span
                    st.session_state.pop(_inline_sel_key, None)
                    st.rerun()
            with _edc2:
                if st.button("Keep all", use_container_width=True,
                             key="btn_elide_keep"):
                    del st.session_state[_elide_del_key]
                    st.rerun()
    else:
        del st.session_state[_elide_del_key]

# Re-analyze preview (if pending from a previous action)
_ra_params = st.session_state.get("_reanalyze_params")
if _ra_params:
    _ra_ts, _ra_te = _ra_params["tok_start"], _ra_params["tok_end"]
    _ra_span = _ra_params["span_text"]
    _ra_pk = f"reanalyze_preview_{utterance_id}_{_ra_ts}_{_ra_te}"
    if _ra_pk in st.session_state:
        _ra_d = st.session_state[_ra_pk]
        _ra_analyses = _ra_d.get("analyses") or ([_ra_d["analysis"]] if "analysis" in _ra_d else [])
        _ra_with_interps = [a for a in _ra_analyses if a.interpretations]
        _total_interps = sum(len(a.interpretations) for a in _ra_with_interps)
        with st.container(border=True):
            st.markdown(f"**🔄 Re-analysis preview:** _{_ra_span}_ — {len(_ra_with_interps)} span(s), {_total_interps} interpretation(s)")
            if not _ra_with_interps:
                st.warning("No interpretations found.")
            else:
                for _ra_a in _ra_with_interps:
                    _ra_label = " ".join(_ra_a.observed_span)
                    _ra_anns = _ra_a.annotations or []
                    st.markdown(f"**{_ra_label}** — {len(_ra_anns)} interpretation(s)")
                    _rcols = st.columns(min(4, max(1, len(_ra_anns))))
                    for _ri, _rann in enumerate(_ra_anns[:8]):
                        with _rcols[_ri % len(_rcols)]:
                            st.markdown(f"**{_rann.interpretation.morphologics}**")
                            st.caption(_rann.interpretation.meaning)
                    if len(_ra_anns) > 8:
                        st.caption(f"... and {len(_ra_anns) - 8} more")
            _cc1, _cc2, _ = st.columns([2, 2, 5])
            with _cc1:
                if st.button("✅ Commit", type="primary",
                             disabled=not editing_enabled() or not _ra_with_interps,
                             use_container_width=True, key="btn_commit_reanalysis"):
                    _commit_ts, _commit_te = _ra_d["tok_start"], _ra_d["tok_end"]
                    _overlapping = find_overlapping_analyses(
                        stz.analyses, _commit_ts, _commit_te)
                    _rm = {i for i, _, _ in _overlapping}
                    stz.analyses = [a for i, a in enumerate(stz.analyses or []) if i not in _rm] if stz.analyses else []
                    stz.analyses.extend(_ra_with_interps)
                    sort_analyses(stz)
                    _corpus_store.update_utterance(
                        utterance_id, utt,
                        corpus_id=_active_corpus_id)
                    _mark_dirty()
                    del st.session_state[_ra_pk]
                    st.session_state.pop("_reanalyze_params", None)
                    st.rerun()
            with _cc2:
                if st.button("❌ Discard", use_container_width=True, key="btn_discard_reanalysis"):
                    del st.session_state[_ra_pk]
                    st.session_state.pop("_reanalyze_params", None)
                    st.rerun()

# ══════════════════════════════════════════════════════════════
# ANNOTATION ZONE — AI suggest (toggle) + analysis view
# ══════════════════════════════════════════════════════════════



# ══════════════════════════════════════════════════════════════
# INLINE ANALYSIS VIEW — selected via clickable IGT cells
# ══════════════════════════════════════════════════════════════

# Helper to add an interpretation to a human analysis
def _add_interpretation(analysis_obj, morphologics: str, meaning: str):
    if not editing_enabled():
        return False
    m = (morphologics or "").strip()
    g = (meaning or "").strip()
    if not m and not g:
        st.warning("Provide morphologics and/or meaning.")
        return False
    try:
        existing = list(getattr(analysis_obj, "interpretations", []) or [])
        existing.append(Interpretation(morphologics=m, meaning=g))
        analysis_obj.interpretations = existing
        if hasattr(analysis_obj, "annotations"):
            try:
                delattr(analysis_obj, "annotations")
            except Exception:
                pass
        _mark_dirty()
        _persist_current_utterance()
        return True
    except Exception as e:
        st.error(f"Could not add interpretation: {e}")
        return False


# render_interp_cards imported from ui.interp_cards



# ═══════════════════════════════════════════════════════════════════════
# METADATA PANELS — shown conditionally when buttons clicked
# ═══════════════════════════════════════════════════════════════════════

# Tags panel
if st.session_state.get(_tags_key, False) and total_tags:
    with st.container(border=True):
        st.caption("🏷️ **Grammatical & Topical Tags**")
        for cat_key, label in TAG_CATEGORIES:
            current = md.get(cat_key, []) or []
            if current:
                st.caption(f"**{label}:** {', '.join(current)}")

# Claims panel
if st.session_state.get(_claim_key, False):
    with st.container(border=True):
        st.caption("📎 **Link to Linguistic Claim**")
        _render_link_to_claim_ui(utterance_id, utt.surface, utt.gloss or "")

# ═══════════════════════════════════════════════════════════════════════
# AI SUGGESTIONS PANEL — shown when button clicked
# ═══════════════════════════════════════════════════════════════════════

if st.session_state.get(_ai_key, False):
  with st.container(border=True):
    st.caption("🤖 **LLM Suggestions**")
    st.caption("Ask an LLM to select candidate interpretations for **all** analyses in this stanza.")
    ai_result_key = f"ai_stanza_result_{utterance_id}"

    _reasoning_opts = {"None (fast)": None, "Low": "low", "Medium": "medium", "High": "high"}
    _reasoning_label = st.selectbox(
        "Reasoning effort",
        options=list(_reasoning_opts.keys()),
        index=0,
        key=f"reasoning_effort_{utterance_id}",
        help="Enable chain-of-thought reasoning via the Responses API. "
             "Higher effort → better accuracy but slower and more tokens.",
    )
    _reasoning_effort = _reasoning_opts[_reasoning_label]

    if st.button("🧠 Suggest candidates for stanza", disabled=not _ed, use_container_width=True, key="ai_stanza_suggest"):
        _gloss = corpus.data[utterance_id].gloss
        _analyses_data = format_stanza_for_llm(stz)
        if not _analyses_data:
            st.warning("No analyses with interpretations to evaluate.")
        elif not _gloss:
            st.warning("No gloss/translation available for this utterance.")
        else:
            # Auto-select single-interpretation analyses
            _auto_choices = []
            _llm_analyses = []
            for _ad in _analyses_data:
                if _ad.get("auto_selected"):
                    _auto_choices.append({
                        "analysis_id": _ad["analysis_id"],
                        "chosen_index": _ad["interpretations"][0]["index"],
                        "justification": "auto-selected (single interpretation)",
                    })
                else:
                    _llm_analyses.append(_ad)

            _ai_result = None
            if _llm_analyses:
                with st.spinner("Querying LLM…"):
                    _ai_result = call_openai_choose_stanza_candidates(
                        gloss=_gloss,
                        analyses_data=_llm_analyses,
                        model=DEFAULT_MODEL,
                        temperature=0.1,
                        reasoning_effort=_reasoning_effort,
                    )

            # Merge auto-selected + LLM choices
            _merged = {"choices": _auto_choices + (_ai_result or {}).get("choices", [])}
            if _merged["choices"]:
                st.session_state[ai_result_key] = _merged
                _auto_n = len(_auto_choices)
                _llm_n = len(_merged["choices"]) - _auto_n
                st.success(f"Done — {_auto_n} auto-selected, {_llm_n} from LLM. Review below, then Apply.")
            else:
                st.error("LLM call failed or returned empty.")

    _ai_stored = st.session_state.get(ai_result_key)
    if _ai_stored:
        choices = _ai_stored.get("choices", [])
        if choices:
            for ch in choices:
                a_id = ch.get("analysis_id")
                c_idx = ch.get("chosen_index")
                just = ch.get("justification", "")
                if a_id is not None and 0 <= a_id < len(stz.analyses or []):
                    span_label = " ".join((stz.analyses[a_id].observed_span or []))
                    if c_idx is not None and int(c_idx) == -1:
                        st.markdown(f"**Analysis {a_id}** ({span_label}): ⏭️ **skip** — _{just}_")
                    else:
                        st.markdown(f"**Analysis {a_id}** ({span_label}): pick **#{c_idx}** — _{just}_")
                else:
                    st.caption(f"Analysis {a_id}: #{c_idx} — {just}")
        else:
            st.json(_ai_stored)

        if st.button("✅ Apply as candidates", disabled=not _ed, use_container_width=True, key="ai_stanza_apply"):
            _applied = 0
            _skipped = []
            for ch in choices:
                a_id = ch.get("analysis_id")
                c_idx = ch.get("chosen_index")
                try:
                    a_id = int(a_id) if a_id is not None else None
                except (TypeError, ValueError):
                    _skipped.append(f"analysis_id={a_id!r}: not an int")
                    continue
                try:
                    c_idx = int(c_idx) if c_idx is not None else None
                except (TypeError, ValueError):
                    _skipped.append(f"chosen_index={c_idx!r}: not an int")
                    continue
                if a_id is None or c_idx is None:
                    _skipped.append(f"a_id={a_id}, c_idx={c_idx}: None")
                    continue
                if c_idx == -1:
                    if 0 <= a_id < len(stz.analyses or []):
                        _declined_a = stz.analyses[a_id]
                        _d_md = getattr(_declined_a, "metadata", None) or {}
                        _d_md["candidate_declined"] = True
                        _d_md["candidate_declined_justification"] = ch.get("justification", "")
                        _d_md["candidate_declined_at"] = dt.datetime.now().isoformat()
                        setattr(_declined_a, "metadata", _d_md)
                    _skipped.append(f"a_id={a_id}: LLM declined (no accurate interpretation)")
                    continue
                if not (0 <= a_id < len(stz.analyses or [])):
                    _skipped.append(f"a_id={a_id}: out of range (max {len(stz.analyses or [])-1})")
                    continue
                _a = stz.analyses[a_id]
                _anns = _a.annotations or []
                if not (0 <= c_idx < len(_anns)):
                    _skipped.append(f"a_id={a_id}, c_idx={c_idx}: index out of range (max {len(_anns)-1})")
                    continue
                c_idx = _resolve_a_morpheme(_a, c_idx)
                for _oa in _anns:
                    if (_oa.labels or {}).get("candidate"):
                        try:
                            _oa.labels.pop("candidate", None)
                        except Exception:
                            pass
                set_annotation(_anns[c_idx], candidate=True)
                _a_md = getattr(_a, "metadata", None) or {}
                _a_md.pop("candidate_declined", None)
                _a_md.pop("candidate_declined_justification", None)
                _a_md.pop("candidate_declined_at", None)
                setattr(_a, "metadata", _a_md)
                _applied += 1
            if _applied:
                st.success(f"Set {_applied} candidate(s).")
                _mark_dirty()
                _persist_current_utterance()
                del st.session_state[ai_result_key]
                st.rerun()
            else:
                st.error(f"No valid choices could be applied. Skipped: {_skipped}")

# ── Inline analysis display ──  (fragment: only this section reruns on span switch)
@st.fragment
def _analysis_fragment():
    # Hidden click-targets for IGT cell JS delegation
    if _sorted_analyses:
        _hcols = st.columns(len(_sorted_analyses))
        for _si, (_oi2, _a2) in enumerate(_sorted_analyses):
            with _hcols[_si]:
                if st.button(f"\u2300s{_si}\u2300",
                             key=f"ispan_{utterance_id}_{_si}"):
                    st.session_state[_inline_sel_key] = _si
                    st.session_state.pop(_gap_sel_key, None)
                    try:
                        _cs, _ce = token_span_to_char_span(
                            stz.normalized_surface or "",
                            _a2.start or 0, _a2.end or 0)
                        st.session_state[_hl_ann_key] = {
                            "start": _cs, "end": _ce, "tag": "📍"}
                    except (ValueError, IndexError):
                        pass
                    st.session_state[_hl_gen_key] = st.session_state.get(_hl_gen_key, 0) + 1
                    st.rerun(scope="app")
    if _gap_tok_indices:
        _gcols = st.columns(len(_gap_tok_indices))
        for _gi_col, _gi_tok in enumerate(_gap_tok_indices):
            with _gcols[_gi_col]:
                if st.button(f"\u2301g{_gi_tok}\u2301",
                             key=f"gspan_{utterance_id}_{_gi_tok}"):
                    _gs, _ge = expand_gap_range(token_analysis_idx, _gi_tok)
                    st.session_state[_gap_sel_key] = (_gs, _ge)
                    st.session_state.pop(_inline_sel_key, None)
                    try:
                        _norm = stz.normalized_surface or ""
                        _toks = _norm.split()
                        _pos = 0
                        _gcs = _gce = -1
                        for _ti, _tk in enumerate(_toks):
                            if _ti == _gs: _gcs = _pos
                            _pos += len(_tk)
                            if _ti == _ge - 1: _gce = _pos
                            _pos += 1
                        if _gcs >= 0 and _gce > _gcs:
                            st.session_state[_hl_ann_key] = {
                                "start": _gcs, "end": _gce, "tag": "📍"}
                    except (ValueError, IndexError):
                        pass
                    st.session_state[_hl_gen_key] = st.session_state.get(_hl_gen_key, 0) + 1
                    st.rerun(scope="app")

    st.markdown('<div class="section-hdr" title="⭐ Gold = confirmed interpretation · 🔵 Candidate = LLM-suggested · ⚠ Gap = unanalyzed token">🔬 Analysis ℹ</div>', unsafe_allow_html=True)

    _frag_sel = st.session_state.get(_inline_sel_key)
    _frag_gap = st.session_state.get(_gap_sel_key)

    # Auto-select a newly created manual analysis
    _auto_sel_key = f"_auto_select_span_{utterance_id}"
    if _auto_sel_key in st.session_state and _sorted_analyses:
        _as_start, _as_end = st.session_state.pop(_auto_sel_key)
        for _asi, (_aoi, _aa) in enumerate(_sorted_analyses):
            if _aa.start == _as_start and _aa.end == _as_end and (getattr(_aa, "metadata", {}) or {}).get("human_added"):
                _frag_sel = _asi
                st.session_state[_inline_sel_key] = _asi
                st.session_state.pop(_gap_sel_key, None)
                break

    # Span pill selector
    if _sorted_analyses or _gap_tok_indices:
        _pill_parts = []
        for _si, (_oi, _a) in enumerate(_sorted_analyses):
            _a_label = " ".join(_a.observed_span) if getattr(_a, 'observed_span', None) else f"span {_si}"
            _a_col = _acol(_si)
            _a_active = 'pill-active' if _si == _frag_sel else ''
            _a_st_icon = {"gold": "⭐", "candidate": "🔵", "declined": "⚪"}.get(analysis_status(_a), "")
            _a_human = (getattr(_a, "metadata", {}) or {}).get("human_added", False)
            _a_prov = "✋" if _a_human else ""
            _pill_parts.append(
                f'<span class="span-pill igt-clickable {_a_active}" data-aidx="{_si}" '
                f'style="color:{_a_col}; background:rgba(128,128,128,0.06);">'
                f'{_a_st_icon}{_a_prov} {_a_label}</span>'
            )
        _gap_runs = []
        if _gap_tok_indices:
            _grs = _gap_tok_indices[0]
            _gre = _grs + 1
            for _gri in _gap_tok_indices[1:]:
                if _gri == _gre:
                    _gre = _gri + 1
                else:
                    _gap_runs.append((_grs, _gre))
                    _grs = _gri
                    _gre = _gri + 1
            _gap_runs.append((_grs, _gre))
        for _grs, _gre in _gap_runs:
            _gap_lbl = " ".join(tokens[_grs:_gre])
            _gap_act = 'pill-active' if _frag_gap == (_grs, _gre) else ''
            _pill_parts.append(
                f'<span class="span-pill pill-gap igt-clickable {_gap_act}" data-tidx="{_grs}" '
                f'style="color:#cc0000; background:rgba(204,0,0,0.06);">'
                f'⚠ {_gap_lbl}</span>'
            )
        st.markdown(f'<div class="span-pills">{"".join(_pill_parts)}</div>', unsafe_allow_html=True)

    all_analyses_indexed = list(enumerate(stz.analyses or []))
    if _frag_gap:
        _gap_ts, _gap_te = _frag_gap
        _gap_tokens = tokens[_gap_ts:_gap_te]
        _gap_label = " ".join(_gap_tokens) if _gap_tokens else f"tokens {_gap_ts}–{_gap_te - 1}"
        _gap_overlapping = []
        for _gi, _ga in enumerate(stz.analyses or []):
            _ga_s, _ga_e = _ga.start or 0, _ga.end or 0
            if not (_ga_e <= _gap_ts or _ga_s >= _gap_te):
                _gap_overlapping.append((_gi, _ga))
        if _gap_overlapping:
            for _gi, _ga in _gap_overlapping:
                _ga_anns = _ga.annotations or []
                _ga_st = analysis_status(_ga)
                _ga_label = " ".join(_ga.observed_span)
                _st_map_g = {
                    "gold": ("⭐", "Gold", "rgba(255,215,0,0.12)"),
                    "candidate": ("🔵", "Candidate", "rgba(59,130,246,0.10)"),
                    "declined": ("⚪", "Declined", "rgba(128,128,128,0.08)"),
                }
                _gi_icon, _gi_lbl, _gi_bg = _st_map_g.get(_ga_st, ("⚠️", "Needs annotation", "rgba(255,165,0,0.10)"))
                _ga_tok_s = _ga.start or 0
                _ga_tok_e = (_ga.end or 0) - 1
                _ga_tok_range = f"tokens {_ga_tok_s}–{_ga_tok_e}" if _ga_tok_s != _ga_tok_e else f"token {_ga_tok_s}"
                st.markdown(
                    f'<div class="analysis-bar" style="border-left:4px solid #cc0000; '
                    f'background:{_gi_bg};" '
                    f'title="{len(_ga_anns)} interpretation(s) · {_ga_tok_range}">'
                    f'<span class="bar-label" style="color:#cc0000;">{_ga_label}</span>'
                    f'<span class="bar-badge">{_gi_icon} {_gi_lbl}</span>'
                    f'</div>',
                    unsafe_allow_html=True)
                if _ga_anns:
                    _gap_tab = 1000 + _gi
                    render_interp_cards(_ga_anns, _ga_st, _ed, _gap_tab, _TAG_GLOSSARY, set_annotation, remove_annotation)
        else:
            _gap_tok_range = f"tokens {_gap_ts}–{_gap_te - 1}" if _gap_ts != _gap_te - 1 else f"token {_gap_ts}"
            st.markdown(
                f'<div class="analysis-bar" style="border-left:4px solid #cc0000; '
                f'background:rgba(204,0,0,0.06);" '
                f'title="No analysis for this span · {_gap_tok_range}">'
                f'<span class="bar-label" style="color:#cc0000;">{_gap_label}</span>'
                f'<span class="bar-badge">⚠️ Gap</span>'
                f'</div>',
                unsafe_allow_html=True)
            st.caption("Highlight this span and click **🔄 Re-analyze** or **➕ Manual** to add an analysis.")
    elif not all_analyses_indexed:
        st.info("No analyses yet. Highlight a span above and click **➕ Manual** or **🔄 Re-analyze**.")
    else:
        _sel_sidx = _frag_sel
        if _sel_sidx is None and _sorted_analyses:
            _sel_sidx = 0
            st.session_state[_inline_sel_key] = 0
            if not st.session_state.get(_hl_ann_key):
                try:
                    _a0 = _sorted_analyses[0][1]
                    _cs0, _ce0 = token_span_to_char_span(
                        stz.normalized_surface or "",
                        _a0.start or 0, _a0.end or 0)
                    st.session_state[_hl_ann_key] = {
                        "start": _cs0, "end": _ce0, "tag": "\U0001f4cd"}
                except (ValueError, IndexError):
                    pass
        if _sel_sidx is not None and 0 <= _sel_sidx < len(_sorted_analyses):
            _sel_orig_idx, _sel_cur = _sorted_analyses[_sel_sidx]
            _sel_anns = _sel_cur.annotations or []
            _sel_n = len(_sel_anns)
            _sel_st = analysis_status(_sel_cur)
            _sel_human = (getattr(_sel_cur, "metadata", {}) or {}).get("human_added", False)
            _acol_hex = _acol(_sel_sidx)
            _span_label = " ".join(_sel_cur.observed_span)

            _st_map = {
                "gold": ("⭐", "Gold", "rgba(255,215,0,0.12)"),
                "candidate": ("🔵", "Candidate", "rgba(59,130,246,0.10)"),
                "declined": ("⚪", "Declined", "rgba(128,128,128,0.08)"),
            }
            _st_icon, _st_lbl, _st_bg = _st_map.get(_sel_st, ("⚠️", "Needs annotation", "rgba(255,165,0,0.10)"))
            _prov_badge = ' <span class="bar-badge" style="opacity:0.7;">✋ Manual</span>' if _sel_human else ""
            _tok_s = _sel_cur.start or 0
            _tok_e = (_sel_cur.end or 0) - 1
            _tok_range = f"tokens {_tok_s}–{_tok_e}" if _tok_s != _tok_e else f"token {_tok_s}"
            st.markdown(
                f'<div class="analysis-bar" style="border-left:4px solid {_acol_hex}; '
                f'background:{_st_bg};" '
                f'title="{_sel_n} interpretation(s) · {_tok_range}">'
                f'<span class="bar-label" style="color:{_acol_hex};">{_span_label}</span>'
                f'{_prov_badge}'
                f'<span class="bar-badge">{_st_icon} {_st_lbl}</span>'
                f'</div>',
                unsafe_allow_html=True)

            if _sel_human and _ed:
                with st.expander("➕ Add interpretation", expanded=(_sel_n == 0)):
                    _hc1, _hc2, _hc3 = st.columns([2, 2, 1])
                    with _hc1:
                        _hm = st.text_input("Morphologics", key=f"hum_morph_{utterance_id}_{_sel_orig_idx}", disabled=not _ed)
                    with _hc2:
                        _hg = st.text_input("Meaning", key=f"hum_mean_{utterance_id}_{_sel_orig_idx}", disabled=not _ed)
                    with _hc3:
                        if st.button("Add", key=f"hum_add_{utterance_id}_{_sel_orig_idx}", disabled=not _ed, use_container_width=True):
                            if _add_interpretation(_sel_cur, _hm, _hg):
                                st.toast("Interpretation added")

            if _sel_anns:
                render_interp_cards(_sel_anns, _sel_st, _ed, _sel_sidx, _TAG_GLOSSARY, set_annotation, remove_annotation)
            elif not _sel_human:
                st.caption("No interpretations yet for this span.")

            with st.expander("🗑️ Delete this analysis", expanded=False):
                st.warning(f"Permanently remove analysis for **{_span_label}**")
                _dc1, _dc2 = st.columns([3, 1])
                with _dc2:
                    if st.button("🗑️ Delete", key=f"del_{utterance_id}_{_sel_orig_idx}",
                                 type="primary", use_container_width=True, disabled=not _ed):
                        if stz.analyses and 0 <= _sel_orig_idx < len(stz.analyses):
                            del stz.analyses[_sel_orig_idx]
                            _mark_dirty()
                            _persist_current_utterance()
                            st.session_state.pop(_inline_sel_key, None)
                            st.rerun(scope="app")
                if not _ed:
                    st.caption("🔒 Unlock to delete")

    # Sync IGT cell highlighting client-side (IGT is outside this fragment).
    _sync_aidx = st.session_state.get(_inline_sel_key)
    _sync_gap = st.session_state.get(_gap_sel_key)
    _sync_aidx_js = "null" if _sync_aidx is None else str(_sync_aidx)
    if _sync_gap:
        _sync_gap_js = f"[{_sync_gap[0]},{_sync_gap[1]}]"
    else:
        _sync_gap_js = "null"
    stc.html(f"""<script>
(function() {{
  var doc = window.parent.document;
  var aidx = {_sync_aidx_js};
  var gap = {_sync_gap_js};
  var cells = doc.querySelectorAll('.igt-unified .igt-clickable');
  for (var i = 0; i < cells.length; i++) {{
    var c = cells[i];
    var a = c.getAttribute('data-aidx');
    var t = c.getAttribute('data-tidx');
    var sel = false;
    if (a !== null && aidx !== null && parseInt(a) === aidx) sel = true;
    if (t !== null && gap !== null) {{
      var ti = parseInt(t);
      if (ti >= gap[0] && ti < gap[1]) sel = true;
    }}
    if (sel) c.classList.add('igt-selected');
    else c.classList.remove('igt-selected');
  }}
}})();
</script>""", height=0)

_analysis_fragment()



st.markdown("""
<details class="kbd-shortcuts">
  <summary>⌨️ Shortcuts</summary>
  <span style="margin-left:6px;">
    <kbd>←</kbd> Prev
    <kbd>→</kbd> Next
    <kbd>N</kbd> Incomplete
    <kbd>E</kbd> Edit
    <kbd>G</kbd> Gold
  </span>
</details>
""", unsafe_allow_html=True)

