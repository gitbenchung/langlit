import re
import os
import logging
from dataclasses import dataclass
from collections import defaultdict
from pathlib import Path
from typing import Optional
import yaml
import streamlit as st
import importlib as _importlib
import json

# Import phonology & infix modules dynamically via config
try:
    from config import PHONOLOGY_MODULE, INFIX_CONFIGS
    _phon_mod = _importlib.import_module(PHONOLOGY_MODULE)
    apply_phonology = _phon_mod.apply_phonology

    # Load each infix module and attach callables to its config object.
    # We look for generic names first, then legacy plural-specific names.
    for _ic in INFIX_CONFIGS:
        _ix_mod = _importlib.import_module(_ic.module)
        _ic._mod = _ix_mod  # stash for later use
        _ic._get_valid_positions = getattr(
            _ix_mod, "get_valid_positions",
            getattr(_ix_mod, "get_valid_plural_positions", lambda s, i: []),
        )
        _ic._apply_infix = getattr(
            _ix_mod, "apply_infix",
            getattr(_ix_mod, "apply_plural_infix", lambda s, i, p: s),
        )
        _ic._get_constraint_label = getattr(
            _ix_mod, "get_constraint_label",
            getattr(_ix_mod, "get_plural_constraint_label", lambda i: ""),
        )
        _ic._strip_brace_token = getattr(_ix_mod, "strip_brace_token", lambda s: "")
        _ic._contains_special_token = getattr(_ix_mod, "contains_special_token", lambda s, t: False)

    # Use the first infix module's utilities as the default (backward compat)
    if INFIX_CONFIGS:
        _strip_brace_token = INFIX_CONFIGS[0]._strip_brace_token
        _contains_special_token = INFIX_CONFIGS[0]._contains_special_token
    else:
        from wordbuilder.plural_noop import (
            strip_brace_token as _strip_brace_token,
            contains_special_token as _contains_special_token,
        )
except (ImportError, AttributeError):
    from engine.fst.phonology import apply_phonology
    from wordbuilder.plural_noop import (
        strip_brace_token as _strip_brace_token,
        contains_special_token as _contains_special_token,
    )
    INFIX_CONFIGS = []

from wordbuilder.ui import (
    wb_log as _wb_log,
    wb_log_clear as _wb_log_clear,
    MORPH_COLOR_CSS,
    WORDBUILDER_CSS,
    get_color_class,
    wrap_in_color_span,
    render_surface_piece as _render_surface_piece,
    inject_css,
    clean_flags,
    clean_surface,
    clean_surface_for_display,
    format_surface_for_label,
)
from wordbuilder.coloring import (
    MorphemeInput as _MorphemeInput,
    InfixSpec as _InfixSpec,
    colorize as _colorize,
    build_word_html as _build_word_html,
    build_tags_html as _build_tags_html,
)

# Import export utilities for bookmark/export functionality
from ui.export_utils import (
    render_bookmark_button,
    render_bookmark_queue_sidebar,
    render_export_section_inline,
    BookmarkedWord,
    add_to_bookmark_queue,
    get_bookmark_queue,
    build_multi_word_latex_document,
    build_pdf_from_latex,
    clear_bookmark_queue,
    remove_from_bookmark_queue,
    move_bookmark_up,
)
from ui.styles import inject_style

try:
    from config import (
        LANGUAGE_NAME, LEXC_GRAMMAR_PATH, EMBED_MODEL_WORDBUILDER,
        LINGUISTIC_FONT_FAMILY, EXPORT_FILENAME_PREFIX,
        START_LEXICON as _CFG_START_LEXICON,
        VERB_CORE as _CFG_VERB_CORE,
        NOUN_CORE as _CFG_NOUN_CORE,
        OTHER_CORE as _CFG_OTHER_CORE,
        DET_CORE as _CFG_DET_CORE,
        NOUN_ROOT_LEXICONS as _CFG_NOUN_ROOT_LEXICONS,
        VERB_ROOT_LEXICONS as _CFG_VERB_ROOT_LEXICONS,
        DET_ROOT_LEXICONS as _CFG_DET_ROOT_LEXICONS,
        VINFLECTION_LEXICON_FAMILIES,
        VERB_INFLECTION_GATE_LEXICON,
        WORD_TYPE_TEMPLATES,
        QUESTION_PRESETS,
        REQUIREMENT_TO_QUESTION,
        TAG_QUESTION_MAP,
        VERB_TAG_REQUIREMENTS,
        QUESTION_TAG_LINKS,
        WB_AUTO_ADVANCE_LEXICONS,
    )
except ImportError:
    LANGUAGE_NAME = "Unknown Language"
    LEXC_GRAMMAR_PATH = Path("./fst/grammar.lexc")
    EMBED_MODEL_WORDBUILDER = "all-MiniLM-L6-v2"
    LINGUISTIC_FONT_FAMILY = "'Charis SIL', 'Doulos SIL', Georgia, serif"
    EXPORT_FILENAME_PREFIX = "export"
    _CFG_START_LEXICON = "Root"
    _CFG_VERB_CORE = ""
    _CFG_NOUN_CORE = ""
    _CFG_OTHER_CORE = ""
    _CFG_DET_CORE = ""
    _CFG_NOUN_ROOT_LEXICONS = []
    _CFG_VERB_ROOT_LEXICONS = []
    _CFG_DET_ROOT_LEXICONS = []
    VINFLECTION_LEXICON_FAMILIES = {}
    VERB_INFLECTION_GATE_LEXICON = ""
    WORD_TYPE_TEMPLATES = {}
    QUESTION_PRESETS = {}
    REQUIREMENT_TO_QUESTION = {}
    TAG_QUESTION_MAP = {}
    VERB_TAG_REQUIREMENTS = {}
    QUESTION_TAG_LINKS = []
    WB_AUTO_ADVANCE_LEXICONS = set()

# ------------------------------------------------------------------
# LOGGING SETUP: Detailed tracing of word building process
# ------------------------------------------------------------------
# Configure logging for detailed debugging
# Configure logging for detailed debugging (uses module from wordbuilder_ui)
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)

# --- Embedding libs (optional, same pattern as Search page) ---
try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
except Exception as _e:
    SentenceTransformer = None
    np = None
    _EMB_IMPORT_ERR = _e

import pandas as pd  # for path table

# Optional shared styles (same pattern as other pages)
inject_style("style_wordbuilder.css")

# Inject CSS from the UI module
inject_css()

DEFAULT_EMBED_MODEL = EMBED_MODEL_WORDBUILDER


@st.cache_resource
def load_embedder(model_name: str = DEFAULT_EMBED_MODEL):
    if SentenceTransformer is None:
        raise RuntimeError(
            "sentence-transformerØs is not installed. "
            "Install it with: pip install sentence-transformers"
        )
    return SentenceTransformer(model_name)


@st.cache_resource(show_spinner=False)
def compute_text_embeddings(texts: list[str], model_name: str):
    if SentenceTransformer is None or np is None:
        return None
    model = load_embedder(model_name)
    embs = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    return np.asarray(embs, dtype="float32")


def cosine_scores(query_vec, matrix):
    """Compute cosine similarity scores between query vector and matrix rows."""
    q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
    return matrix @ q


st.set_page_config(page_title="Word Builder", page_icon="🧱", layout="wide")

# ------------------------------------------------------------------
# CONFIG – adjust paths / lexicon names in config.py
# ------------------------------------------------------------------
LEXC_PATH = LEXC_GRAMMAR_PATH

VERB_CORE = _CFG_VERB_CORE
OTHER_CORE = _CFG_OTHER_CORE
DET_CORE = _CFG_DET_CORE

# (Optional) for "Start from Root (debug mode)"
START_LEXICON = _CFG_START_LEXICON


# ------------------------------------------------------------------
# FLAG DIACRITICS: parsing + semantics
# ------------------------------------------------------------------

FLAG_TOKEN_RE = re.compile(r"@[^@]+@")
FLAG_OP_RE = re.compile(r"@(?P<op>[A-Z])\.(?P<feat>[^.@]+)(?:\.(?P<val>[^@]+))?@")

TAG_RE = re.compile(r"(\[[^\]]+\])")  # [S.1Sg]
# NOTE: we don’t use the old FLAG_RE anymore for semantics; we parse with FLAG_OP


@dataclass(frozen=True)
class FlagOp:
    op: str                 # P N R D C U
    feat: str
    val: Optional[str]      # may be None for @R.FEAT@ / @D.FEAT@ / @C.FEAT@
    raw: str


@dataclass(frozen=True)
class FeatureVal:
    kind: str               # "neutral" | "pos" | "neg"
    val: Optional[str] = None


FlagState = dict[str, FeatureVal]


def _feat_neutral() -> FeatureVal:
    return FeatureVal("neutral", None)


def _feat_pos(v: str) -> FeatureVal:
    return FeatureVal("pos", v)


def _feat_neg(v: str) -> FeatureVal:
    return FeatureVal("neg", v)


def parse_flag_ops_in_order(text: str) -> list[FlagOp]:
    """Extract flag ops in left-to-right order from a string."""
    ops: list[FlagOp] = []
    for tok in FLAG_TOKEN_RE.findall(text or ""):
        m = FLAG_OP_RE.match(tok)
        if not m:
            continue
        ops.append(
            FlagOp(
                op=m.group("op"),
                feat=m.group("feat"),
                val=m.group("val"),
                raw=tok,
            )
        )
    return ops


# clean_flags, clean_surface, clean_surface_for_display, format_surface_for_label
# are now imported from wordbuilder_ui module


def _get(state: FlagState, feat: str) -> FeatureVal:
    return state.get(feat, _feat_neutral())


def _set(state: FlagState, feat: str, fv: FeatureVal) -> None:
    state[feat] = fv


def _compatible(cur: FeatureVal, value: str) -> bool:
    """Whether current feature setting is compatible with value."""
    if cur.kind == "neutral":
        return True
    if cur.kind == "pos":
        return cur.val == value
    if cur.kind == "neg":
        return cur.val != value
    return False


def apply_flag_op(state: FlagState, op: FlagOp) -> tuple[bool, list[str]]:
    """
    Apply a single flag op to state.
    Returns (ok, reasons_if_failed). On success, state is mutated.
    """
    reasons: list[str] = []
    feat = op.feat
    cur = _get(state, feat)

    if op.op == "P":
        if op.val is None:
            return True, []
        _set(state, feat, _feat_pos(op.val))
        return True, []

    if op.op == "N":
        if op.val is None:
            return True, []
        _set(state, feat, _feat_neg(op.val))
        return True, []

    if op.op == "C":
        _set(state, feat, _feat_neutral())
        return True, []

    if op.op == "R":
        if op.val is None:
            if cur.kind == "neutral":
                reasons.append(f"{op.raw} failed (feature {feat} is neutral)")
                return False, reasons
            return True, []
        else:
            if cur.kind == "pos" and cur.val == op.val:
                return True, []
            reasons.append(
                f"{op.raw} failed (need {feat}={op.val}, have {cur.kind}{'='+cur.val if cur.val else ''})"
            )
            return False, reasons

    if op.op == "D":
        if op.val is None:
            if cur.kind == "neutral":
                return True, []
            reasons.append(f"{op.raw} failed (feature {feat} is set)")
            return False, reasons
        else:
            if cur.kind == "neutral":
                return True, []
            if cur.kind == "pos":
                if cur.val != op.val:
                    return True, []
                reasons.append(f"{op.raw} failed (feature {feat} is {op.val})")
                return False, reasons
            if cur.kind == "neg":
                if cur.val == op.val:
                    return True, []
                reasons.append(
                    f"{op.raw} failed (feature {feat} is NOT {cur.val}, compatible with {op.val})"
                )
                return False, reasons

    if op.op == "U":
        if op.val is None:
            return True, []
        if cur.kind == "neutral":
            _set(state, feat, _feat_pos(op.val))
            return True, []
        if _compatible(cur, op.val):
            _set(state, feat, _feat_pos(op.val))
            return True, []
        reasons.append(
            f"{op.raw} failed (value {op.val} incompatible with {feat}={cur.kind}{'='+cur.val if cur.val else ''})"
        )
        return False, reasons

    return True, []


def apply_flag_ops(state: FlagState, ops: list[FlagOp]) -> tuple[bool, list[str], FlagState]:
    """
    Apply ops sequentially to a COPY of state.
    Returns (ok, reasons, new_state).
    """
    new_state: FlagState = dict(state)
    reasons_all: list[str] = []
    for op in ops:
        ok, reasons = apply_flag_op(new_state, op)
        if not ok:
            reasons_all.extend(reasons)
            return False, reasons_all, new_state
    return True, [], new_state


def seed_to_state(seed: dict[str, str]) -> FlagState:
    """
    seed maps feature -> "(neutral)" | "VAL" | "NOT VAL"
    """
    stt: FlagState = {}
    for feat, setting in (seed or {}).items():
        setting = (setting or "").strip()
        if not setting or setting == "(neutral)":
            stt[feat] = _feat_neutral()
        elif setting.startswith("NOT "):
            stt[feat] = _feat_neg(setting.replace("NOT ", "", 1).strip())
        else:
            stt[feat] = _feat_pos(setting)
    return stt


def state_to_rows(stt: FlagState) -> list[dict]:
    rows = []
    for feat in sorted(stt.keys()):
        v = stt[feat]
        if v.kind == "neutral":
            s = "(neutral)"
        elif v.kind == "pos":
            s = v.val or ""
        else:
            s = f"NOT {v.val}"
        rows.append({"Feature": feat, "Value": s})
    return rows


# ---------- LLM (OpenAI) helpers (using shared module) ----------
from engine.llm.helpers import (
    get_openai_client,
    generate_wordbuilder_gloss,
    DEFAULT_TRANSLATION_MODEL as DEFAULT_MODEL,
    select_word_type_for_phrase,
    select_root_for_phrase,
    select_morpheme_for_phrase,
    select_verb_inflection_for_phrase,
    select_flag_answer_for_phrase,
    select_plural_infix_for_phrase,
    select_plural_position_for_phrase,
    get_recent_llm_logs,
    clear_llm_logs,
)

def gloss_with_openai(igt: str,
                model: str = DEFAULT_MODEL, temperature: float = 1.0):
    """
    Ask model to generate English and Spanish glosses.
    Returns parsed dict like {"en_gloss": "...", "es_gloss": "..."} or None.
    
    Includes tag definitions from the lexc Multichar_Symbols section
    as context for the LLM.
    """
    # tag_gloss is a module-level variable parsed from the lexc file
    return generate_wordbuilder_gloss(igt, model=model, tag_glosses=tag_gloss)

# ------------------------------------------------------------------
# LEXC PARSER (supports pass-through lines like "OtherNoun ;")
# ------------------------------------------------------------------

ENTRY_RE = re.compile(
    r"""
    ^\s*
    (?P<lhs>[^:;!]+?)      # left side up to colon
    :
    (?P<rhs>\S*)           # right side (surface), no spaces
    \s+
    (?P<cont>[^;!]+?)      # continuation lexicon
    \s*;
    """,
    re.VERBOSE,
)

PASS_RE = re.compile(r"^\s*(?P<cont>[^;!]+?)\s*;\s*$")


@dataclass(frozen=True)
class LexiconEntry:
    lexicon: str
    raw: str

    tags: list[str]
    flag_ops: list[FlagOp]  # flags in order across lhs + ":" + rhs

    lex_form: str
    surface_form: str
    continuation: str

    passthrough: bool = False
    comment: Optional[str] = None


TagGlossMap = dict[str, str]

# ------------------------------------------------------------------
# Builder label helpers
# ------------------------------------------------------------------

# TAG_QUESTION_MAP is now imported from config.py


def tag_questions_for_entry(e: "LexiconEntry") -> list[str]:
    """Return question prompts implied by the entry's tags (in tag order)."""
    qs: list[str] = []
    for t in (e.tags or []):
        q = TAG_QUESTION_MAP.get(t)
        if q and q not in qs:
            qs.append(q)
    return qs


@st.cache_resource
def parse_lexc(path: Path) -> tuple[dict[str, list[LexiconEntry]], TagGlossMap, dict[str, set[str]]]:
    lexicons_dd: dict[str, list[LexiconEntry]] = defaultdict(list)
    tag_gloss: TagGlossMap = {}
    feat_vals: dict[str, set[str]] = defaultdict(set)

    if not path.exists():
        st.error(f".lexc file not found at {path}")
        return {}, {}, {}

    current_lex: Optional[str] = None
    in_multichar = False

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        raw = raw_line.rstrip("\n")
        line = raw.strip()

        if not line:
            continue
        if line.startswith("!"):
            continue

        if line.startswith("Multichar_Symbols"):
            in_multichar = True
            continue

        if in_multichar:
            if line.startswith("LEXICON"):
                in_multichar = False
            else:
                m = re.match(r"(\[[^\]]+\])\s*(?:!+\s*(.*))?$", line)
                if m:
                    sym = m.group(1).strip()
                    gloss = (m.group(2) or "").strip()
                    if gloss:
                        tag_gloss[sym] = gloss
                continue

        if line.startswith("LEXICON"):
            parts = line.split()
            current_lex = parts[1] if len(parts) >= 2 else None
            continue

        if current_lex is None:
            continue

        body = raw
        comment = None
        if "!" in raw:
            body, comment = raw.split("!", 1)
            body = body.rstrip()
            comment = comment.strip() or None

        body_stripped = body.strip()
        if not body_stripped:
            continue

        # Pass-through line: "OtherNoun ;"
        if ":" not in body_stripped and ";" in body_stripped:
            mpass = PASS_RE.match(body_stripped.replace("\t", " "))
            if mpass:
                cont = mpass.group("cont").strip()
                entry = LexiconEntry(
                    lexicon=current_lex,
                    raw=raw,
                    tags=[],
                    flag_ops=[],
                    lex_form="0",
                    surface_form="0",
                    continuation=cont,
                    passthrough=True,
                    comment=comment,
                )
                lexicons_dd[current_lex].append(entry)
            continue

        if ":" not in body_stripped or ";" not in body_stripped:
            continue

        m = ENTRY_RE.match(body_stripped)
        if not m:
            continue

        lhs = m.group("lhs").strip()
        rhs = m.group("rhs").strip()
        cont = m.group("cont").strip()

        tags = TAG_RE.findall(lhs)

        flag_text = f"{lhs}:{rhs}"
        flag_ops = parse_flag_ops_in_order(flag_text)
        for op in flag_ops:
            if op.val:
                feat_vals[op.feat].add(op.val)

        lex_form = TAG_RE.sub("", lhs)
        lex_form = clean_flags(lex_form).strip()

        entry = LexiconEntry(
            lexicon=current_lex,
            raw=raw,
            tags=tags,
            flag_ops=flag_ops,
            lex_form=lex_form,
            surface_form=rhs,
            continuation=cont,
            passthrough=False,
            comment=comment,
        )
        lexicons_dd[current_lex].append(entry)

    return dict(lexicons_dd), tag_gloss, dict(feat_vals)


lexicons, tag_gloss, feat_vals = parse_lexc(LEXC_PATH)


# ------------------------------------------------------------------
# REVERSE INDEX FOR BACKWARD TRAVERSAL
# ------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def build_reverse_index(lexicons_: dict[str, list[LexiconEntry]]) -> dict[str, list[tuple[str, int]]]:
    prev: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for lex_name, entries in lexicons_.items():
        for idx, e in enumerate(entries):
            prev[e.continuation].append((lex_name, idx))
    return dict(prev)


reverse_index = build_reverse_index(lexicons)


# ------------------------------------------------------------------
# ROOT INVENTORY FOR SEMANTIC SEARCH
# ------------------------------------------------------------------

# Root lexicons per POS (semantic search)
NOUN_ROOT_LEXICONS = _CFG_NOUN_ROOT_LEXICONS
VERB_ROOT_LEXICONS = _CFG_VERB_ROOT_LEXICONS
DET_ROOT_LEXICONS = _CFG_DET_ROOT_LEXICONS

@dataclass(frozen=True)
class RootItem:
    pos: str
    lexicon: str
    entry_idx: int
    form: str
    gloss: str

# --- Determiner mode: start without selecting a concrete root ---
# We model this as a synthetic "root" step that has no surface form and
# whose continuation is `StemI` (DET_CORE). This lets the rest of the builder
# logic (post-root traversal, flag simulation, etc.) work unchanged.
DET_SYNTH_ROOT_LEXICON = "__DET_START__"
DET_SYNTH_ROOT_IDX = 0


@st.cache_resource(show_spinner=False)
def build_root_inventory(lexicons_: dict[str, list[LexiconEntry]]) -> list[RootItem]:
    items: list[RootItem] = []

    # Use explicit sets to avoid any accidental reuse/aliasing.
    noun_set = set(NOUN_ROOT_LEXICONS)
    verb_set = set(VERB_ROOT_LEXICONS)
    det_set = set(DET_ROOT_LEXICONS)

    for lex_name, entries in lexicons_.items():
        if lex_name in noun_set:
            pos = "Noun"
        elif lex_name in verb_set:
            pos = "Verb"
        elif lex_name in det_set:
            pos = "Determiner"
        else:
            continue

        for idx, e in enumerate(entries):
            surf = (e.surface_form or "").strip()
            if not surf or surf in {"0", "#"}:
                continue
            form = clean_surface(surf)
            gloss = (e.comment or "").strip() or (e.lex_form or "")
            items.append(RootItem(pos=pos, lexicon=lex_name, entry_idx=idx, form=form, gloss=gloss))
    return items


@st.cache_resource(show_spinner=False)
def build_root_search_table(pos: str) -> tuple[list[RootItem], list[str]]:
    # Build once, then filter by POS.
    all_items = build_root_inventory(lexicons)
    filtered = [r for r in all_items if r.pos == pos]

    # Extra safety: enforce lexicon filter even if something upstream mislabels.
    if pos == "Noun":
        filtered = [r for r in filtered if r.lexicon in set(NOUN_ROOT_LEXICONS)]
    elif pos == "Verb":
        filtered = [r for r in filtered if r.lexicon in set(VERB_ROOT_LEXICONS)]
    elif pos == "Determiner":
        filtered = [r for r in filtered if r.lexicon in set(DET_ROOT_LEXICONS)]

    texts = [(r.gloss or r.form or "") for r in filtered]
    return filtered, texts


# ------------------------------------------------------------------
# PATH SIMULATION WITH FLAGS
# ------------------------------------------------------------------

def simulate_forward_steps(
    seed: FlagState,
    steps: list[tuple[str, int]],
) -> tuple[bool, list[str], FlagState]:
    stt = dict(seed)
    for (lex_name, idx) in steps:
        e = lexicons.get(lex_name, [])[idx]
        ok, reasons, stt2 = apply_flag_ops(stt, e.flag_ops)
        if not ok:
            ctx = f"At {lex_name}[{idx}]"
            return False, [ctx] + reasons, stt2
        stt = stt2
    return True, [], stt


def build_forward_steps_from_builder_state() -> list[tuple[str, int]]:
    ss = st.session_state
    root = ss.get("wb_root")
    if root is None:
        return []

    pre_path = ss.get("wb_pre_path", [])   # stored closest→furthest
    post_path = ss.get("wb_post_path", []) # stored earliest→latest

    steps: list[tuple[str, int]] = []
    for step in reversed(pre_path):
        steps.append((step["lexicon"], step["entry_idx"]))

    # Synthetic root is not a real lexc entry.
    if root.get("lexicon") != DET_SYNTH_ROOT_LEXICON:
        steps.append((root["lexicon"], root["entry_idx"]))

    for step in post_path:
        steps.append((step["lexicon"], step["entry_idx"]))
    return steps


def current_state_after_chosen_path() -> tuple[bool, list[str], FlagState]:
    ss = st.session_state
    seed_state = seed_to_state(ss.get("wb_feature_seed", {}))
    steps = build_forward_steps_from_builder_state()
    if not steps:
        return True, [], seed_state
    return simulate_forward_steps(seed_state, steps)


def state_before_post_choices() -> tuple[bool, list[str], FlagState, str]:
    ss = st.session_state
    root = ss.get("wb_root")
    if root is None:
        return True, [], seed_to_state(ss.get("wb_feature_seed", {})), ""

    seed_state = seed_to_state(ss.get("wb_feature_seed", {}))

    pre_path = ss.get("wb_pre_path", [])
    post_path = ss.get("wb_post_path", [])

    steps: list[tuple[str, int]] = []
    for step in reversed(pre_path):
        steps.append((step["lexicon"], step["entry_idx"]))

    # Synthetic root contributes no flags, so we skip it in simulation.
    if root.get("lexicon") != DET_SYNTH_ROOT_LEXICON:
        steps.append((root["lexicon"], root["entry_idx"]))

    for step in post_path:
        steps.append((step["lexicon"], step["entry_idx"]))

    ok, reasons, stt = simulate_forward_steps(seed_state, steps)

    post_lex = ss.get("wb_post_lex")
    if post_lex is None:
        if root.get("lexicon") == DET_SYNTH_ROOT_LEXICON:
            post_lex = DET_CORE
        else:
            e_root = lexicons[root["lexicon"]][root["entry_idx"]]
            post_lex = e_root.continuation or ""
        ss["wb_post_lex"] = post_lex

    return ok, reasons, stt, post_lex



def evaluate_post_candidate(entry: LexiconEntry, stt: FlagState) -> tuple[bool, list[str], FlagState]:
    return apply_flag_ops(stt, entry.flag_ops)


def evaluate_pre_candidate(candidate_lex: str, candidate_idx: int) -> tuple[bool, list[str]]:
    ss = st.session_state
    root = ss.get("wb_root")
    if root is None:
        return False, ["No root selected"]

    seed_state = seed_to_state(ss.get("wb_feature_seed", {}))

    pre_path = ss.get("wb_pre_path", [])  # closest→furthest
    post_path = ss.get("wb_post_path", [])

    steps: list[tuple[str, int]] = [(candidate_lex, candidate_idx)]
    for step in reversed(pre_path):
        steps.append((step["lexicon"], step["entry_idx"]))

    # Determiner synthetic start: include a real StemI entry for flags if present,
    # but never include the synthetic placeholder lexicon.
    if root.get("lexicon") == DET_SYNTH_ROOT_LEXICON:
        try:
            stem_idx = int(root.get("entry_idx", 0) or 0)
        except Exception:
            stem_idx = 0
        if DET_CORE in lexicons and 0 <= stem_idx < len(lexicons.get(DET_CORE, [])):
            steps.append((DET_CORE, stem_idx))
    else:
        steps.append((root["lexicon"], root["entry_idx"]))

    for step in post_path:
        steps.append((step["lexicon"], step["entry_idx"]))

    ok, reasons, _ = simulate_forward_steps(seed_state, steps)
    return ok, reasons


def _apply_pre_choice():
    """
    ✅ FIX: commit using the *filtered allowed mapping*, not raw reverse_index.

    Also: when building *before* the root we traverse the reverse-index graph.
    The “current lexicon (pre-root)” should become the *candidate lexicon we just chose*
    (since we are now choosing entries that lead into that lexicon next).
    """
    ss = st.session_state
    if ss.get("wb_root") is None:
        return

    allowed = ss.get("wb_pre_allowed_candidates", [])
    pick = ss.get("wb_choice_idx_pre")

    if not allowed:
        st.toast("No allowed candidates to apply.", icon="⚠️")
        return
    if pick is None or not (0 <= pick < len(allowed)):
        st.toast("Pick a valid allowed option first.", icon="⚠️")
        return

    lex_name, entry_idx = allowed[pick]

    ok, _reasons = evaluate_pre_candidate(lex_name, entry_idx)
    if not ok:
        st.toast("That choice is blocked by flag constraints.", icon="⛔")
        return

    pre = ss.get("wb_pre_path", [])
    pre.append({"lexicon": lex_name, "entry_idx": entry_idx})
    ss["wb_pre_path"] = pre

    # Advance the pre-root cursor (including in synthetic determiner mode).
    ss["wb_pre_lex"] = lex_name

    ss["wb_choice_idx_pre"] = 0
    ss["_wb_auto_advance_count"] = 0  # reset after manual choice


def _apply_post_choice():
    """
    ✅ FIX: selectbox stores the *real entry index* (not 0..K in allowed list),
    so we can safely commit without index mismatch.
    """
    ss = st.session_state
    if ss.get("wb_root") is None:
        return

    ok_so_far, reasons_so_far, stt, current_lex = state_before_post_choices()
    if not ok_so_far:
        st.toast("Current path is inconsistent with flags. Adjust feature presets.", icon="⚠️")
        return

    entries = lexicons.get(current_lex, [])
    if not entries:
        return

    entry_idx = ss.get("wb_choice_idx_post")
    if entry_idx is None or not (0 <= entry_idx < len(entries)):
        st.toast("Pick an allowed option first.", icon="⚠️")
        return

    entry = entries[entry_idx]
    ok, reasons, _stt2 = evaluate_post_candidate(entry, stt)
    if not ok:
        st.toast("That option is blocked by flag constraints.", icon="⛔")
        return

    post = ss.get("wb_post_path", [])
    post.append({"lexicon": current_lex, "entry_idx": entry_idx})
    ss["wb_post_path"] = post
    ss["wb_post_lex"] = entry.continuation or None
    ss["wb_choice_idx_post"] = None  # will default to first allowed next render
    ss["_wb_auto_advance_count"] = 0  # reset after manual choice


# ------------------------------------------------------------------
# UX: question-driven presets (replaces per-feature fix buttons)
# ------------------------------------------------------------------

# Treat certain VerbInflection tags as if they were feature-like constraints.
# These are stored in session state under wb_tag_requirements and are applied
# as *additional gating* (not flag-diacritic gating).
#
# VERB_TAG_REQUIREMENTS is now imported from config.py (loaded from language YAML).
# Structure: {req_key: {prompt: str, choices: {label: {required_tags, forbidden_tags, description}}}}


def _init_tag_requirements():
    ss = st.session_state
    ss.setdefault("wb_tag_requirements", {})


def set_tag_requirement(req_key: str, choice_label: str) -> None:
    """Set a tag-requirement bundle in session state."""
    _init_tag_requirements()
    cfg = VERB_TAG_REQUIREMENTS.get(req_key) or {}
    choice_cfg = (cfg.get("choices") or {}).get(choice_label) or {}
    cur = dict(st.session_state.get("wb_tag_requirements", {}))
    cur[req_key] = {
        "choice": choice_label,
        "required_tags": sorted(set(choice_cfg.get("required_tags") or set())),
        "forbidden_tags": sorted(set(choice_cfg.get("forbidden_tags") or set())),
    }
    st.session_state["wb_tag_requirements"] = cur


def set_tag_requirement_exclusive(req_key: str, choice_label: str, *, clear_others: bool = True) -> None:
    """Set a tag-requirement bundle in session state.

    If clear_others is True, this also clears every other VerbInflection requirement,
    so the six VerbInflection classes behave as mutually exclusive buttons.
    """
    _init_tag_requirements()

    if clear_others:
        st.session_state["wb_tag_requirements"] = {}

    set_tag_requirement(req_key, choice_label)


def clear_tag_requirement(req_key: str) -> None:
    _init_tag_requirements()
    st.session_state["wb_tag_requirements"].pop(req_key, None)


def clear_all_tag_requirements() -> None:
    st.session_state["wb_tag_requirements"] = {}


def _render_inflection_buttons(key_prefix: str) -> None:
    """Render verb inflection buttons dynamically from VERB_TAG_REQUIREMENTS.

    This creates a grid of buttons (3 per row) for each choice in the
    language pack's verb_tag_requirements.  Fully language-agnostic.
    """
    # Flatten all choices into a list of (req_key, choice_label, display_label)
    all_choices: list[tuple[str, str, str]] = []
    for req_key, req_data in VERB_TAG_REQUIREMENTS.items():
        for choice_label in (req_data.get("choices") or {}):
            # Create a shorter display label by stripping "Yes (...)" wrapper
            display = choice_label
            if display.startswith("Yes (") and display.endswith(")"):
                display = display[5:-1]
            all_choices.append((req_key, choice_label, display))

    if not all_choices:
        st.caption("No verb inflection options defined for this language.")
        return

    cols_per_row = 3
    for i in range(0, len(all_choices), cols_per_row):
        cols = st.columns(min(cols_per_row, len(all_choices) - i))
        for j, col in enumerate(cols):
            idx = i + j
            if idx < len(all_choices):
                req_key, choice_label, display = all_choices[idx]
                safe = re.sub(r"[^a-zA-Z0-9]", "_", choice_label).lower()
                with col:
                    st.button(
                        display,
                        key=f"{key_prefix}_{safe}",
                        on_click=set_tag_requirement_exclusive,
                        args=(req_key, choice_label),
                        use_container_width=True,
                    )


# ------------------------------------------------------------------
# VerbInflection-driven filtering for reverse traversal (Before root)
# ------------------------------------------------------------------

# VINFLECTION_LEXICON_FAMILIES is now imported from config.py


def _vinflection_family_gate_for_pre(current_lex: str, candidate_lex: str) -> tuple[bool, list[str]]:
    """Filter *pre-root* candidates based on selected VerbInflection properties.

    We only apply this when the user is choosing entries that lead into `Vroot`
    (reverse traversal), because that's where VerbInflection branches converge.

    Args:
        current_lex: the lexicon we're trying to reach (pre-root current lexicon)
        candidate_lex: the lexicon that the presented candidate entry belongs to
    """
    if current_lex != VERB_INFLECTION_GATE_LEXICON:
        return True, []

    reqs = st.session_state.get("wb_tag_requirements", {}) or {}
    if not reqs:
        return True, []

    # Generically iterate over all active requirements and union their families.
    allowed_families: set[str] = set()
    for req_key, req in reqs.items():
        choice = (req or {}).get("choice", "")
        if choice:
            allowed_families |= VINFLECTION_LEXICON_FAMILIES.get(choice, set())

    # No mapped selections -> don't filter.
    if not allowed_families:
        return True, []

    if candidate_lex in allowed_families:
        return True, []

    return False, [
        f"blocked by VerbInflection filter: {candidate_lex} not in {sorted(allowed_families)}"
    ]


def verbinflection_tag_gate(entry: "LexiconEntry") -> tuple[bool, list[str]]:
    """Extra gating for VerbInflection options based on selected tag requirements.

    NOTE: Tags like [Imp], [Irr], [PAST], [Inter] live on VerbInflection entries,
    not on Vroot entries.
    """
    reqs = st.session_state.get("wb_tag_requirements", {}) or {}
    if not reqs:
        return True, []

    etags = set(entry.tags or [])
    reasons: list[str] = []

    for req_key, req in reqs.items():
        required = set(req.get("required_tags") or [])
        forbidden = set(req.get("forbidden_tags") or [])

        missing = sorted(required - etags)
        present_forbidden = sorted(forbidden & etags)

        if missing:
            reasons.append(f"need {req_key}={req.get('choice','(unspecified)')}")
        if present_forbidden:
            reasons.append(f"blocked by {req_key}: contains {''.join(present_forbidden)}")

    return (len(reasons) == 0), reasons



# QUESTION_PRESETS and REQUIREMENT_TO_QUESTION are now imported from config.py


def apply_question_answer(question_key: str, answer_label: str) -> None:
    """Apply a question preset answer by overwriting wb_feature_seed with its feature settings."""
    ss = st.session_state
    qcfg = QUESTION_PRESETS.get(question_key) or {}
    answers = qcfg.get("answers") or {}
    preset = answers.get(answer_label) or {}

    # Tag-based question presets: the answer maps to a tag requirement, not a feature seed.
    # Detected via the ``tag_based: true`` flag set in language.yaml question_presets.
    if qcfg.get("tag_based"):
        # Find which requirement key this answer belongs to
        for req_key, req_data in VERB_TAG_REQUIREMENTS.items():
            if answer_label in (req_data.get("choices") or {}):
                set_tag_requirement(req_key, answer_label)
                return
        return

    # Check question_tag_links: some question answers also set a tag requirement
    # on top of the normal feature seed update.
    for link in QUESTION_TAG_LINKS:
        if link.get("question") == question_key and link.get("answer") == answer_label:
            if link.get("exclusive"):
                set_tag_requirement_exclusive(link["req_key"], link["choice"])
            else:
                set_tag_requirement(link["req_key"], link["choice"])

    cur = dict(ss.get("wb_feature_seed", {}))
    # Overwrite the relevant feature settings
    for feat, setting in preset.items():
        cur[feat] = setting
    ss["wb_feature_seed"] = cur


# ------------------------------------------------------------------
# LIFECYCLE: word building + traversal
# ------------------------------------------------------------------

# NOTE: most of this is similar to the old `builder.py`, but with significant
# simplifications and unification of the pre-root / post-root paths.

def all_features_sorted() -> list[str]:
    feats = set(feat_vals.keys())
    for lex_name, entries in lexicons.items():
        for e in entries:
            for op in e.flag_ops:
                feats.add(op.feat)
    return sorted(feats)


def _seed_set(feat: str, setting: str):
    ss = st.session_state
    cur = dict(ss.get("wb_feature_seed", {}))
    cur[feat] = setting
    ss["wb_feature_seed"] = cur

def suggestion_card(missing: list[tuple[str, str]], blocked_reasons: Optional[list[str]] = None):
    """Render a constraint-fixing UI.

    `missing` is preferred (parsed requirements), but if it's empty we can fall back
    to showing the blocked reasons and still surface high-level preset questions.
    """
    if not missing:
        # If we have explicit blocked reasons, show them to the user.
        if blocked_reasons:
            st.markdown(
                """
                <div class="wb-fix-card">
                  <div class="wb-fix-title">Fix constraints</div>
                  <div class="wb-fix-subtitle">
                    Everything is currently blocked. Here are a few of the blocking reasons:
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.code("\n".join(blocked_reasons[:40]), language="text")
        else:
            st.markdown(
                """
                <div class="wb-fix-card">
                  <div class="wb-fix-title">Fix constraints</div>
                  <div class="wb-fix-subtitle">
                    Everything is currently blocked, but I can't extract a specific required feature.
                    Try one of these common preset bundles.
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Offer a small, stable set of question bundles even without a (feat,val) trigger.
        # (This is intentionally conservative: it just renders a couple of curated questions.)
        for qk in ["verb_type", "postroot", "nonmatrix"]:
            qcfg = QUESTION_PRESETS.get(qk)
            if not qcfg:
                continue
            prompt = qcfg.get("prompt", qk)
            answers = list((qcfg.get("answers") or {}).keys())
            if not answers:
                continue

            st.markdown(f"**{prompt}**")
            a_cols = st.columns(min(3, max(1, len(answers))))
            for i, ans in enumerate(answers):
                col = a_cols[i % len(a_cols)]
                with col:
                    st.button(
                        ans,
                        key=f"fix_q_fallback_{qk}_{ans}",
                        on_click=lambda q=qk, a=ans: apply_question_answer(q, a),
                        use_container_width=True,
                    )

        st.caption("Tip: also open **Show blocked options** to see the exact flag failures.")
        return

    # 1) Try to detect which high-level question best explains the missing requirements
    qfreq: dict[str, int] = defaultdict(int)
    for feat, val in missing:
        qk = REQUIREMENT_TO_QUESTION.get((feat, val))
        if qk:
            qfreq[qk] += 1

    ranked_qs = sorted(qfreq.items(), key=lambda kv: -kv[1])

    # 2) If we have a matching question, show the question(s) + answers
    if ranked_qs:
        for qk, _count in ranked_qs[:2]:
            qcfg = QUESTION_PRESETS.get(qk)
            if not qcfg:
                continue
            prompt = qcfg.get("prompt", qk)
            answers = list((qcfg.get("answers") or {}).keys())
            if not answers:
                continue

            st.markdown(f"**{prompt}**")
            a_cols = st.columns(min(3, max(1, len(answers))))
            for i, ans in enumerate(answers):
                col = a_cols[i % len(a_cols)]
                with col:
                    st.button(
                        ans,
                        key=f"fix_q_{qk}_{ans}",
                        on_click=lambda q=qk, a=ans: apply_question_answer(q, a),
                        use_container_width=True,
                    )
        st.caption("These buttons apply a bundle of feature presets at once.")
        return

    # 3) Fallback: old behavior (per-feature suggestions)
    freq: dict[tuple[str, str], int] = defaultdict(int)
    for fv in missing:
        freq[fv] += 1
    ranked = sorted(freq.items(), key=lambda kv: -kv[1])[:5]

    st.caption("No high-level question matched; showing raw feature fixes.")
    for j, ((feat, val), _count) in enumerate(ranked):
        c1, c2, c3 = st.columns([2, 2, 2])
        with c1:
            st.write(f"**{feat}**")
        with c2:
            st.button(
                f"Set {val}",
                key=f"fix_set_{feat}_{val}_{j}",
                on_click=lambda f=feat, v=val: _seed_set(f, v),
                use_container_width=True,
            )
        with c3:
            st.button(
                "Clear",
                key=f"fix_clear_{feat}_{j}",
                on_click=lambda f=feat: _seed_set(f, "(neutral)"),
                use_container_width=True,
            )


# ------------------------------------------------------------------
# STATE + HELPERS (BIDIRECTIONAL BUILDER)
# ------------------------------------------------------------------

def _init_state():
    ss = st.session_state

    # ✅ IMPORTANT: set defaults BEFORE widgets with those keys are created
    ss.setdefault("wb_mode", "Build around a root")

    ss.setdefault("wb_root", None)
    ss.setdefault("wb_pre_path", [])
    ss.setdefault("wb_pre_lex", None)
    ss.setdefault("wb_post_path", [])
    ss.setdefault("wb_post_lex", None)
    ss.setdefault("wb_side", "After root")

    ss.setdefault("wb_feature_seed", {})
    ss.setdefault("wb_show_feature_panel", False)

    # Tag-as-feature requirements (used for verb Vroot gating)
    ss.setdefault("wb_tag_requirements", {})


    # Default root POS for semantic search UI
    ss.setdefault("wb_root_pos", "Verb")


def _start_determiner_from_stemi():
    """Start a new build in Determiner mode without picking a concrete root.

    This sets up a synthetic root whose continuation is `DET_CORE` (StemI), so the
    user can immediately add post-root elements.
    """
    ss = st.session_state
    ss.update(
        {
            "wb_root": {"lexicon": DET_SYNTH_ROOT_LEXICON, "entry_idx": DET_SYNTH_ROOT_IDX},
            "wb_pre_path": [],
            "wb_post_path": [],
            "wb_pre_lex": DET_SYNTH_ROOT_LEXICON,
            "wb_post_lex": DET_CORE,
            "wb_side": "After root",
            "wb_root_pos": "Determiner",
        }
    )

    # Clear any semantic-search state so it doesn't look like we still need a root.
    ss.pop("wb_root_candidates", None)
    ss.pop("wb_root_pick", None)
    ss.pop("wb_root_query", None)


def _set_root(root_lexicon: str, root_idx: int):
    entry = lexicons[root_lexicon][root_idx]
    ss = st.session_state
    ensures = {
        "wb_root": {"lexicon": root_lexicon, "entry_idx": root_idx},
        "wb_pre_path": [],
        "wb_post_path": [],
        "wb_pre_lex": root_lexicon,
        "wb_post_lex": entry.continuation or None,
        "wb_side": "After root",
    }
    ss.update(ensures)

    ss.pop("wb_root_candidates", None)
    ss.pop("wb_root_pick", None)


# ------------------------------------------------------------------
# Display helpers: brace-tokens + infix UI (generic, multi-slot)
# ------------------------------------------------------------------
# Infix logic is driven by INFIX_CONFIGS (list[InfixConfig]) loaded from
# the language YAML.  Each InfixConfig carries its own concept name,
# tag_pattern, allomorphs, surface_tokens, and dynamically-loaded module
# callables (_get_valid_positions, _apply_infix, _get_constraint_label,
# _strip_brace_token, _contains_special_token).
#
# Session-state keys are namespaced per infix index:
#   wb_infix_{idx}_text, wb_infix_{idx}_position, wb_infix_{idx}_confirmed,
#   wb_infix_{idx}_morpheme_count
# _render_surface_piece is imported from wordbuilder_ui.


def _infix_ss_key(idx: int, field: str) -> str:
    """Build a per-infix session-state key."""
    return f"wb_infix_{idx}_{field}"


def _iter_chosen_steps() -> list[tuple[str, int]]:
    """All chosen steps, in forward order (pre -> root -> post)."""
    ss = st.session_state
    root = ss.get("wb_root")
    if root is None:
        return []

    pre_path = ss.get("wb_pre_path", [])
    post_path = ss.get("wb_post_path", [])

    steps: list[tuple[str, int]] = []
    for step in reversed(pre_path):
        steps.append((step["lexicon"], step["entry_idx"]))

    if root.get("lexicon") != DET_SYNTH_ROOT_LEXICON:
        steps.append((root["lexicon"], root["entry_idx"]))

    for step in post_path:
        steps.append((step["lexicon"], step["entry_idx"]))
    return steps


def _path_includes_token(token: str) -> bool:
    """Check whether *any* chosen step's surface contains *token*.

    Tries every InfixConfig's strip/contains helpers so that the check
    works regardless of which infix module defines the token.
    """
    token = (token or "").strip()
    if not token:
        return False
    for lex_name, idx in _iter_chosen_steps():
        try:
            e = lexicons[lex_name][idx]
        except Exception:
            continue
        surf = e.surface_form or ""
        # Check with each infix module's helpers
        for ic in INFIX_CONFIGS:
            if ic._strip_brace_token(surf) == token or ic._contains_special_token(surf, token):
                return True
        # Fallback for when no INFIX_CONFIGS exist
        if not INFIX_CONFIGS:
            if _strip_brace_token(surf) == token or _contains_special_token(surf, token):
                return True
    return False


def _path_includes_any_infix_token(ic) -> bool:
    """Return True if the current path contains any surface token for *ic*."""
    return any(_path_includes_token(tok) for tok in ic.surface_tokens)


def _last_step_has_token(token: str) -> bool:
    """Check if the LAST morpheme in the current path contains the given token.
    
    This is used to detect if the user just selected a plural morpheme.
    """
    token = (token or "").strip()
    if not token:
        return False
    
    ss = st.session_state
    side = ss.get("wb_side", "After root")
    
    # Get the last step based on which side we're building
    if side == "Before root":
        pre_path = ss.get("wb_pre_path", [])
        if not pre_path:
            return False
        last_step = pre_path[-1]  # Most recently added prefix
    else:
        post_path = ss.get("wb_post_path", [])
        if not post_path:
            return False
        last_step = post_path[-1]  # Most recently added suffix
    
    try:
        e = lexicons[last_step["lexicon"]][last_step["entry_idx"]]
    except Exception:
        return False
    
    surf = e.surface_form or ""
    return _strip_brace_token(surf) == token or _contains_special_token(surf, token)


def _toggle_infix(cfg_idx: int, choice_value: str) -> None:
    """Toggle-to-clear behavior for an infix allomorph selection.

    IMPORTANT: When switching to a different allomorph, reset position to -1.
    """
    ss = st.session_state
    key_text = _infix_ss_key(cfg_idx, "text")
    key_pos  = _infix_ss_key(cfg_idx, "position")
    key_conf = _infix_ss_key(cfg_idx, "confirmed")
    cur = ss.get(key_text, "") or ""
    new_val = choice_value or ""
    if cur == new_val:
        ss[key_text] = ""
        ss[key_pos]  = -1
    else:
        ss[key_text] = new_val
        ss[key_pos]  = -1
    ss[key_conf] = False


def _confirm_infix(cfg_idx: int) -> None:
    """Confirm an infix selection and collapse the expander."""
    ss = st.session_state
    ss[_infix_ss_key(cfg_idx, "confirmed")] = True
    post_path = ss.get("wb_post_path", [])
    pre_path  = ss.get("wb_pre_path", [])
    ss[_infix_ss_key(cfg_idx, "morpheme_count")] = len(post_path) + len(pre_path)


def _set_infix_position(cfg_idx: int, position: int) -> None:
    """Set the infix insertion position."""
    st.session_state[_infix_ss_key(cfg_idx, "position")] = position


def _get_stem_for_infix() -> str:
    """Get the root surface form for infix position analysis.

    Infixes modify the ROOT only, not pre-root morphemes.
    """
    ss = st.session_state
    root = ss.get("wb_root")
    if root and root.get("lexicon") != DET_SYNTH_ROOT_LEXICON:
        try:
            e = lexicons[root["lexicon"]][root["entry_idx"]]
            piece = _render_surface_piece(e.surface_form)
            return piece or ""
        except Exception:
            pass
    return ""


# Backward-compat shims (used by legacy call sites / tests)
def _toggle_plural_infix(choice_value: str) -> None:
    _toggle_infix(0, choice_value)

def _confirm_plural_selection() -> None:
    _confirm_infix(0)

def _set_plural_position(position: int) -> None:
    _set_infix_position(0, position)

def _get_stem_for_plural() -> str:
    return _get_stem_for_infix()


def _single_infix_ui_and_value(cfg_idx: int, ic) -> tuple[str, int]:
    """Render infix UI for one InfixConfig; return (allomorph_text, position).

    The UI is hidden once confirmed AND the user has added more morphemes.
    *ic* is an ``InfixConfig`` instance with attached module callables.
    """
    ss = st.session_state
    k_text  = _infix_ss_key(cfg_idx, "text")
    k_pos   = _infix_ss_key(cfg_idx, "position")
    k_conf  = _infix_ss_key(cfg_idx, "confirmed")
    k_mc    = _infix_ss_key(cfg_idx, "morpheme_count")

    # If none of this infix's surface tokens are in the path, clear & skip
    if not _path_includes_any_infix_token(ic):
        for k in (k_text, k_pos, k_conf, k_mc):
            ss.pop(k, None)
        return "", -1

    ss.setdefault(k_text, "")
    ss.setdefault(k_pos, -1)
    ss.setdefault(k_conf, False)

    cur_infix    = ss.get(k_text, "") or ""
    cur_position = ss.get(k_pos, -1)
    is_confirmed = ss.get(k_conf, False)

    post_path = ss.get("wb_post_path", [])
    pre_path  = ss.get("wb_pre_path", [])
    current_morpheme_count = len(post_path) + len(pre_path)

    confirmed_at_count = ss.get(k_mc, -1)
    if is_confirmed and confirmed_at_count >= 0 and current_morpheme_count > confirmed_at_count:
        return cur_infix, ss.get(k_pos, -1)

    stem = _get_stem_for_infix()
    allomorphs = ic.allomorphs  # list[(label, value)]

    nonce_key = f"_wb_infix_{cfg_idx}_nonce"
    ss[nonce_key] = int(ss.get(nonce_key, 0)) + 1
    nonce = ss[nonce_key]

    concept = ic.concept  # e.g. "Plural"
    with st.expander(f"🔢 {concept} Infix", expanded=not is_confirmed):
        st.markdown(f"**Step 1: Choose the {concept.lower()} infix**")
        st.caption("Based on phonological environment. Click the same option again to clear.")

        cols = st.columns(min(7, max(1, len(allomorphs))))
        for i, (label, val) in enumerate(allomorphs):
            is_active = (cur_infix == val)
            with cols[i % len(cols)]:
                st.button(
                    label,
                    key=f"wb_ix{cfg_idx}_{nonce}_{label}",
                    type="primary" if is_active else "secondary",
                    on_click=lambda v=val, ci=cfg_idx: _toggle_infix(ci, v),
                    use_container_width=True,
                )

        col_none = st.columns([1, 3, 1])[0]
        with col_none:
            st.button(
                "∅ None",
                key=f"wb_ix{cfg_idx}_{nonce}_notset",
                type="secondary" if cur_infix else "primary",
                on_click=lambda ci=cfg_idx: _toggle_infix(ci, ""),
                use_container_width=True,
            )

        if cur_infix and stem:
            st.markdown("---")
            st.markdown("**Step 2: Choose where to insert the infix**")
            st.caption(f"Current stem: **{stem}**")

            positions = ic._get_valid_positions(stem, cur_infix)
            st.info(ic._get_constraint_label(cur_infix))

            if positions:
                st.markdown("Click on a position to see where the infix will be inserted:")
                for p_idx, (pos, before, after, boundary) in enumerate(positions):
                    boundary_label = {'V': 'vowel', 'N': 'nasal', 'C': 'consonant'}.get(boundary, 'consonant')
                    is_selected = (cur_position == pos)
                    col1, col2 = st.columns([1, 3])
                    with col1:
                        st.button(
                            f"Position {p_idx + 1}" if p_idx < len(positions) - 1 else "End",
                            key=f"wb_ix{cfg_idx}_pos_{nonce}_{p_idx}",
                            type="primary" if is_selected else "secondary",
                            on_click=lambda p=pos, ci=cfg_idx: _set_infix_position(ci, p),
                            use_container_width=True,
                        )
                    with col2:
                        result_word = ic._apply_infix(stem, cur_infix, pos)
                        if is_selected:
                            st.markdown(f"→ **{result_word}**")
                        else:
                            st.caption(f"→ {result_word}")

                valid_pos_values = [p[0] for p in positions]
                if cur_position not in valid_pos_values and positions:
                    ss[k_pos] = positions[0][0]
                    cur_position = positions[0][0]
            else:
                st.warning(f"No valid positions for '{cur_infix}' in stem '{stem}'. Try a different infix.")

        elif cur_infix:
            st.caption("(Infix will be added at the end by default)")

        st.markdown("---")
        confirm_col1, confirm_col2 = st.columns([1, 2])
        with confirm_col1:
            confirm_label = "✓ Confirm Selection" if not is_confirmed else "✓ Confirmed"
            st.button(
                confirm_label,
                key=f"wb_ix{cfg_idx}_confirm_{nonce}",
                type="primary" if not is_confirmed else "secondary",
                on_click=lambda ci=cfg_idx: _confirm_infix(ci),
                use_container_width=True,
                disabled=is_confirmed,
            )
        with confirm_col2:
            if is_confirmed:
                st.success(f"{concept} infix confirmed. Add morphemes to continue.")
            elif cur_infix:
                st.caption(f"Click to confirm: **{cur_infix}**")
            else:
                st.caption(f"No infix selected (will use no {concept.lower()} marking)")

    return cur_infix, ss.get(k_pos, -1)


def _all_infix_ui_and_values() -> list[tuple[int, str, int]]:
    """Render infix UIs for all active InfixConfigs.

    Returns list of (cfg_idx, allomorph_text, position) for each active infix.
    """
    results: list[tuple[int, str, int]] = []
    for idx, ic in enumerate(INFIX_CONFIGS):
        text, pos = _single_infix_ui_and_value(idx, ic)
        if text:
            results.append((idx, text, pos))
    return results


def _plural_infix_ui_and_value() -> tuple[str, int]:
    """Backward-compat wrapper — returns (infix, position) for the first infix."""
    for idx, text, pos in _all_infix_ui_and_values():
        return text, pos
    # If no infixes active but called via legacy path, still render first config
    if INFIX_CONFIGS:
        return _single_infix_ui_and_value(0, INFIX_CONFIGS[0])
    return "", -1


def _ensure_valid_infix_positions() -> None:
    """Ensure every active infix's position is valid.

    Called before word calculation.  For each InfixConfig whose surface
    tokens appear in the path, verifies the stored position is among the
    valid options returned by the infix module and corrects if needed.
    """
    ss = st.session_state
    stem = _get_stem_for_infix()
    if not stem:
        return
    for idx, ic in enumerate(INFIX_CONFIGS):
        k_text = _infix_ss_key(idx, "text")
        k_pos  = _infix_ss_key(idx, "position")
        infix_text = ss.get(k_text, "") or ""
        if not infix_text or not _path_includes_any_infix_token(ic):
            continue
        positions = ic._get_valid_positions(stem, infix_text)
        if not positions:
            continue
        valid_pos_values = [p[0] for p in positions]
        if ss.get(k_pos, -1) not in valid_pos_values:
            ss[k_pos] = positions[0][0]


# Backward-compat alias
def _ensure_valid_plural_position() -> None:
    _ensure_valid_infix_positions()



def _current_word_and_gloss():
    """Build the current word, tag line, and gloss.

    Uses :func:`wordbuilder.coloring.colorize` to assign colours to
    morpheme spans and tags.  Stores ``wb_word_spans`` and
    ``wb_tag_groups_colored`` in session state for
    :func:`_build_colored_word_html`.

    Returns:
        tuple: (word, tag_line, gloss_line)
    """
    ss = st.session_state
    _wb_log_clear()
    _wb_log("BUILD", "Starting word build cycle")

    _ensure_valid_infix_positions()

    # Build InfixSpec list for all active infix configs
    active_infixes: list[_InfixSpec] = []
    for idx, ic in enumerate(INFIX_CONFIGS):
        k_text = _infix_ss_key(idx, "text")
        k_pos  = _infix_ss_key(idx, "position")
        ix_text = ss.get(k_text, "") or ""
        ix_pos  = ss.get(k_pos, -1)
        if ix_text and _path_includes_any_infix_token(ic):
            active_infixes.append(
                _InfixSpec(text=ix_text, position=ix_pos, tag_pattern=ic.tag_pattern)
            )

    # ---- collect morphemes ----
    morpheme_inputs: list[_MorphemeInput] = []
    gloss_chunks: list[str] = []

    # Pre-root (reversed → chronological order)
    for step in reversed(ss.get("wb_pre_path", [])):
        e = lexicons[step["lexicon"]][step["entry_idx"]]
        tag_str = "".join(e.tags) if e.tags else ""
        morpheme_inputs.append(_MorphemeInput(e.surface_form or "", tag_str))

    # Root
    root = ss.get("wb_root")
    if root:
        if root.get("lexicon") == DET_SYNTH_ROOT_LEXICON:
            morpheme_inputs.append(_MorphemeInput("", "", is_root=True))
            gloss_chunks.append("Determiner (start from StemI)")
        else:
            e = lexicons[root["lexicon"]][root["entry_idx"]]
            root_tag_bits: list[str] = []
            lf = ""
            if e.tags:
                root_tag_bits.extend(e.tags)
            else:
                lf = (e.lex_form or "").strip()
                if lf:
                    root_tag_bits.append(lf)
            root_tag_bits = [clean_flags(t).strip() for t in root_tag_bits]
            root_tag_bits = [t for t in root_tag_bits if t]
            morpheme_inputs.append(
                _MorphemeInput(e.surface_form or "", "".join(root_tag_bits), is_root=True)
            )
            if root_tag_bits:
                if lf:
                    gloss_chunks.append(
                        " / ".join(tag_gloss.get(t, t) for t in root_tag_bits[1:])
                    )
                else:
                    gloss_chunks.append(
                        " / ".join(tag_gloss.get(t, t) for t in root_tag_bits)
                    )
            if e.comment:
                gloss_chunks.append(e.comment)

    # Post-root
    for step in ss.get("wb_post_path", []):
        e = lexicons[step["lexicon"]][step["entry_idx"]]
        tag_str = "".join(e.tags) if e.tags else ""
        morpheme_inputs.append(_MorphemeInput(e.surface_form or "", tag_str))

    # ---- colorize ----
    word, spans, tag_groups = _colorize(
        morpheme_inputs,
        infixes=active_infixes,
        apply_phonology_fn=apply_phonology,
    )

    # Final surface cleanup
    word = word.replace("_", " ")
    word = re.sub(r"\s+", " ", word).strip()

    ss["wb_word_spans"] = spans
    ss["wb_tag_groups_colored"] = tag_groups

    # Plain tag line (for LLM gloss)
    tag_line = " ".join("".join(t for t, _ in g) for g in tag_groups)
    gloss_line = gloss_with_openai(igt=tag_line)

    _wb_log("BUILD", "Word build complete", {
        "final_word": word, "tag_line": tag_line, "gloss": gloss_line,
    })

    return word, tag_line, gloss_line


def _build_colored_word_html(word: str, tag_line: str) -> tuple[str, str]:
    """Build HTML strings with color-coded morpheme segments.

    Delegates to :mod:`wordbuilder.coloring` helpers using spans and
    tag groups stored in session state by :func:`_current_word_and_gloss`.

    Returns:
        tuple: (colored_word_html, colored_tags_html)
    """
    ss = st.session_state
    spans = ss.get("wb_word_spans", [])
    tag_groups = ss.get("wb_tag_groups_colored", [])

    if not spans:
        return word or "\u2014", tag_line or "Building\u2026"

    return (
        _build_word_html(spans),
        _build_tags_html(tag_groups, tag_glosses=tag_gloss),
    )


def _reset_builder():
    ss = st.session_state
    ss["wb_root"] = None
    ss["wb_pre_path"] = []
    ss["wb_post_path"] = []
    ss["wb_pre_lex"] = None
    ss["wb_post_lex"] = None
    ss["wb_side"] = "After root"

    # Feature/preset state should reset too.
    ss["wb_feature_seed"] = {}
    ss["wb_tag_requirements"] = {}
    ss.pop("wb_last_missing_requirements", None)
    ss.pop("wb_last_blocked_reasons", None)

    # Root-search UI/caches
    ss.pop("wb_root_candidates", None)
    ss.pop("wb_root_pick", None)
    ss.pop("wb_root_pick_idx", None)

    # Choice widgets + cached candidate sets
    ss.pop("wb_choice_idx_pre", None)
    ss.pop("wb_choice_idx_post", None)
    ss["wb_pre_allowed_candidates"] = []
    ss["wb_post_allowed_entry_idxs"] = []
    ss.pop("_wb_auto_advance_count", None)

    # Query/pos UI
    ss.pop("wb_root_query", None)
    ss.setdefault("wb_root_pos", "Verb")
    
    # Reset the wizard step 1 flag
    ss.pop("_wb_word_type_selected", None)
    
    # Reset all infix state (generic, multi-slot)
    for _ix_idx in range(len(INFIX_CONFIGS)):
        for _field in ("text", "position", "confirmed", "morpheme_count"):
            ss.pop(_infix_ss_key(_ix_idx, _field), None)


def _reset_builder_keep_root_pos(pos: Optional[str] = None) -> None:
    """Reset builder state (word + features) and optionally force a root POS.

    This is used for UI controls (template buttons / lexical class radio) where
    switching modes should always start from a clean slate.
    """
    _reset_builder()
    if pos is not None:
        st.session_state["wb_root_pos"] = pos


def _on_root_pos_change():
    """Callback for the lexical class radio.

    Changing lexical class should reset the active build and presets.
    """
    pos = st.session_state.get("wb_root_pos")
    _reset_builder_keep_root_pos(pos)

    # If user switches to Determiner, start immediately from StemI.
    if pos == "Determiner":
        _start_determiner_from_stemi()


def _undo_last():
    ss = st.session_state
    if ss.get("wb_root") is None:
        return

    side = ss.get("wb_side", "After root")

    if side == "Before root":
        pre = ss.get("wb_pre_path", [])
        if not pre:
            return
        pre.pop()
        ss["wb_pre_path"] = pre

        # If we're in synthetic determiner mode, keep pre-lex consistent.
        if not pre:
            root = ss.get("wb_root") or {}
            if root.get("lexicon") == DET_SYNTH_ROOT_LEXICON:
                ss["wb_pre_lex"] = DET_SYNTH_ROOT_LEXICON
            else:
                ss["wb_pre_lex"] = root.get("lexicon")
        else:
            ss["wb_pre_lex"] = pre[-1]["lexicon"]

    else:
        post = ss.get("wb_post_path", [])
        if not post:
            return
        post.pop()
        ss["wb_post_path"] = post
        if post:
            last = post[-1]
            e = lexicons[last["lexicon"]][last["entry_idx"]]
            ss["wb_post_lex"] = e.continuation or None
        else:
            root = ss.get("wb_root") or {}
            if root.get("lexicon") == DET_SYNTH_ROOT_LEXICON:
                ss["wb_post_lex"] = DET_CORE
            else:
                e_root = lexicons[root["lexicon"]][root["entry_idx"]]
                ss["wb_post_lex"] = e_root.continuation or None
    
    # Check if we've undone back to or before any infix confirmation point
    # If so, re-open the infix UI so user can edit it again
    post_path = ss.get("wb_post_path", [])
    pre_path  = ss.get("wb_pre_path", [])
    current_count = len(post_path) + len(pre_path)
    for _ix_idx in range(len(INFIX_CONFIGS)):
        k_mc   = _infix_ss_key(_ix_idx, "morpheme_count")
        k_conf = _infix_ss_key(_ix_idx, "confirmed")
        confirmed_at_count = ss.get(k_mc, -1)
        if confirmed_at_count >= 0 and current_count <= confirmed_at_count:
            ss[k_conf] = False


def _apply_pre_choice():
    """
    ✅ FIX: commit using the *filtered allowed mapping*, not raw reverse_index.

    Also: when building *before* the root we traverse the reverse-index graph.
    The “current lexicon (pre-root)” should become the *candidate lexicon we just chose*
    (since we are now choosing entries that lead into that lexicon next).
    """
    ss = st.session_state
    if ss.get("wb_root") is None:
        return

    allowed = ss.get("wb_pre_allowed_candidates", [])
    pick = ss.get("wb_choice_idx_pre")

    if not allowed:
        st.toast("No allowed candidates to apply.", icon="⚠️")
        return
    if pick is None or not (0 <= pick < len(allowed)):
        st.toast("Pick a valid allowed option first.", icon="⚠️")
        return

    lex_name, entry_idx = allowed[pick]

    ok, _reasons = evaluate_pre_candidate(lex_name, entry_idx)
    if not ok:
        st.toast("That choice is blocked by flag constraints.", icon="⛔")
        return

    pre = ss.get("wb_pre_path", [])
    pre.append({"lexicon": lex_name, "entry_idx": entry_idx})
    ss["wb_pre_path"] = pre

    # Advance the pre-root cursor (including in synthetic determiner mode).
    ss["wb_pre_lex"] = lex_name

    ss["wb_choice_idx_pre"] = 0
    ss["_wb_auto_advance_count"] = 0  # reset after manual choice


def _apply_post_choice():
    """
    ✅ FIX: selectbox stores the *real entry index* (not 0..K in allowed list),
    so we can safely commit without index mismatch.
    """
    ss = st.session_state
    if ss.get("wb_root") is None:
        return

    ok_so_far, reasons_so_far, stt, current_lex = state_before_post_choices()
    if not ok_so_far:
        st.toast("Current path is inconsistent with flags. Adjust feature presets.", icon="⚠️")
        return

    entries = lexicons.get(current_lex, [])
    if not entries:
        return

    entry_idx = ss.get("wb_choice_idx_post")
    if entry_idx is None or not (0 <= entry_idx < len(entries)):
        st.toast("Pick an allowed option first.", icon="⚠️")
        return

    entry = entries[entry_idx]
    ok, reasons, _stt2 = evaluate_post_candidate(entry, stt)
    if not ok:
        st.toast("That option is blocked by flag constraints.", icon="⛔")
        return

    post = ss.get("wb_post_path", [])
    post.append({"lexicon": current_lex, "entry_idx": entry_idx})
    ss["wb_post_path"] = post
    ss["wb_post_lex"] = entry.continuation or None
    ss["wb_choice_idx_post"] = None  # will default to first allowed next render
    ss["_wb_auto_advance_count"] = 0  # reset after manual choice


# ------------------------------------------------------------------
# UX: feature templates + fix-suggestions
# ------------------------------------------------------------------

def _check_word_completeness() -> dict:
    """
    Check whether the current word is complete on both sides.
    Returns a dict with:
      - 'has_root': bool - whether a root has been selected
      - 'post_complete': bool - whether suffix side is complete
      - 'pre_complete': bool - whether prefix side is complete  
      - 'fully_complete': bool - both sides complete
      - 'status_message': str - user-friendly status message
    """
    ss = st.session_state
    result = {
        'has_root': False,
        'post_complete': False,
        'pre_complete': False,
        'fully_complete': False,
        'status_message': '',
    }
    
    root = ss.get("wb_root")
    if not root:
        result['status_message'] = "Select a word type and root to begin"
        return result
    
    result['has_root'] = True
    
    # Check POST (suffix) side completion
    post_path = ss.get("wb_post_path", [])
    if post_path:
        last_post = post_path[-1]
        e = lexicons[last_post["lexicon"]][last_post["entry_idx"]]
        post_lex = e.continuation
    else:
        # No post morphemes yet, check root's continuation
        if root.get("lexicon") == DET_SYNTH_ROOT_LEXICON:
            post_lex = DET_CORE
        else:
            e_root = lexicons[root["lexicon"]][root["entry_idx"]]
            post_lex = e_root.continuation
    
    # Post is complete if there are no more entries in that lexicon
    if not post_lex or not lexicons.get(post_lex, []):
        result['post_complete'] = True
    
    # Check PRE (prefix) side completion
    if root.get("lexicon") == DET_SYNTH_ROOT_LEXICON:
        pre_lex = ss.get("wb_pre_lex") or DET_CORE
    else:
        pre_lex = ss.get("wb_pre_lex") or root.get("lexicon")
    
    # Pre is complete if there are no more candidates in reverse_index
    if not reverse_index.get(pre_lex, []):
        result['pre_complete'] = True
    
    # Determine overall status
    if result['post_complete'] and result['pre_complete']:
        result['fully_complete'] = True
        result['status_message'] = "✅ Your word is complete!"
    else:
        # Build helpful message
        incomplete_parts = []
        if not result['post_complete']:
            incomplete_parts.append("suffixes")
        if not result['pre_complete']:
            incomplete_parts.append("prefixes")
        result['status_message'] = f"⏳ Word in progress — more {' and '.join(incomplete_parts)} can be added"
    
    return result


def _get_path_signature() -> str:
    """Generate a signature string representing the current morpheme path.
    
    This is used to detect when the word has actually changed (morphemes added/removed)
    vs. just UI interactions like dropdown selections.
    """
    ss = st.session_state
    root = ss.get("wb_root")
    pre_path = ss.get("wb_pre_path", [])
    post_path = ss.get("wb_post_path", [])
    
    parts = []
    
    # Root
    if root:
        parts.append(f"root:{root.get('lexicon')}:{root.get('entry_idx')}")
    
    # Pre-path
    for step in pre_path:
        parts.append(f"pre:{step.get('lexicon')}:{step.get('entry_idx')}")
    
    # Post-path
    for step in post_path:
        parts.append(f"post:{step.get('lexicon')}:{step.get('entry_idx')}")
    
    # All active infixes (each affects the rendered word)
    for _ix_idx, ic in enumerate(INFIX_CONFIGS):
        ix_text = ss.get(_infix_ss_key(_ix_idx, "text"), "")
        ix_pos  = ss.get(_infix_ss_key(_ix_idx, "position"), -1)
        if ix_text:
            parts.append(f"ix{_ix_idx}:{ix_text}@{ix_pos}")
    
    return "|".join(parts)


def _get_cached_word_and_gloss():
    """Get the current word and gloss, using cache when morpheme path hasn't changed.
    
    This prevents expensive recalculations (especially OpenAI calls) on every 
    dropdown selection or UI interaction.
    """
    ss = st.session_state
    
    current_sig = _get_path_signature()
    cached_sig = ss.get("wb_word_cache_sig", "")
    
    # If signature matches, return cached values
    if current_sig == cached_sig and "wb_word_cache" in ss:
        cache = ss["wb_word_cache"]
        return cache.get("word", ""), cache.get("tag_line", ""), cache.get("gloss_line", {})
    
    # Otherwise, recalculate and cache
    word, tag_line, gloss_line = _current_word_and_gloss()
    
    ss["wb_word_cache_sig"] = current_sig
    ss["wb_word_cache"] = {
        "word": word,
        "tag_line": tag_line,
        "gloss_line": gloss_line,
    }
    
    return word, tag_line, gloss_line


def apply_template_to_seed(template_seed: dict[str, str]) -> None:
    """Merge a template dict into wb_feature_seed."""
    ss = st.session_state
    cur = dict(ss.get("wb_feature_seed", {}))
    for k, v in (template_seed or {}).items():
        cur[k] = v
    ss["wb_feature_seed"] = cur


def extract_missing_requirements(reasons: list[str]) -> list[tuple[str, str]]:
     out: list[tuple[str, str]] = []
     for r in reasons:
         m = re.search(r"need\s+([A-Za-z0-9_]+)=([A-Za-z0-9_]+)", r)
         if m:
             out.append((m.group(1), m.group(2)))
     return out


# ------------------------------------------------------------------
# AUTO MODE: LLM-driven word building
# ------------------------------------------------------------------

def _get_allowed_post_morphemes_for_auto() -> list[dict]:
    """Get list of allowed post-root morphemes with their metadata for LLM selection."""
    ss = st.session_state
    ok_so_far, _reasons, stt, current_lex = state_before_post_choices()
    if not ok_so_far or not current_lex:
        return []
    
    entries = lexicons.get(current_lex, [])
    if not entries:
        return []
    
    morphemes = []
    for i, e in enumerate(entries):
        ok, _rs, _stt2 = evaluate_post_candidate(e, stt)
        if ok:
            tags = e.tags or []
            # Build comprehensive gloss: comment + ALL tag meanings
            gloss_parts = []
            if e.comment:
                gloss_parts.append(e.comment)
            for t in tags:
                if t in tag_gloss:
                    gloss_parts.append(tag_gloss[t])
            if not gloss_parts:
                # Fallback: clean up lexicon name
                clean_name = e.continuation.replace("Suffix", "").replace("_", " ").strip() if e.continuation else ""
                if clean_name and clean_name != "#":
                    gloss_parts.append(clean_name)
            gloss = "; ".join(gloss_parts) if gloss_parts else ""
            
            tag_str = "".join(tags)
            is_end = e.continuation == "#" or e.continuation == ""
            
            morphemes.append({
                "index": i,
                "tags": tags,
                "tag_str": tag_str,
                "gloss": gloss,
                "is_end": is_end,
                "continuation": e.continuation,
            })
    
    return morphemes


def _get_allowed_pre_morphemes_for_auto() -> list[dict]:
    """Get list of allowed pre-root morphemes with their metadata for LLM selection."""
    ss = st.session_state
    root = ss.get("wb_root")
    if not root:
        return []
    
    # Determine current pre-root lexicon
    current_lex = ss.get("wb_pre_lex")
    if not current_lex:
        if root.get("lexicon") == DET_SYNTH_ROOT_LEXICON:
            current_lex = DET_CORE
        else:
            current_lex = root["lexicon"]
    
    # Debug: Log the current lexicon being used
    ss.setdefault("wb_auto_log", [])
    ss["wb_auto_log"].append({
        "step": "pre_morpheme_debug",
        "choice": f"Looking in: {current_lex}",
        "justification": f"wb_pre_lex={ss.get('wb_pre_lex')}, root_lex={root.get('lexicon')}",
    })
    
    candidates = reverse_index.get(current_lex, [])
    if not candidates:
        ss["wb_auto_log"].append({
            "step": "pre_morpheme_debug",
            "choice": f"No candidates in reverse_index for {current_lex}",
            "justification": f"reverse_index has {len(reverse_index)} total keys",
        })
        return []
    
    morphemes = []
    blocked_count = 0
    for lex_name, idx in candidates:
        # Apply VerbInflection-family gating
        ok_v, _rs_v = _vinflection_family_gate_for_pre(current_lex=current_lex, candidate_lex=lex_name)
        if not ok_v:
            blocked_count += 1
            continue
        
        e = lexicons[lex_name][idx]
        ok, _reasons = evaluate_pre_candidate(lex_name, idx)
        if ok:
            tags = e.tags or []
            tag_str = "".join(tags)
            
            # Build a more informative gloss from multiple sources
            # NEVER include surface forms - only semantic/grammatical information
            gloss_parts = []
            
            # 1. Entry comment (most specific - grammatical meaning)
            if e.comment:
                gloss_parts.append(e.comment)
            
            # 2. Tag glosses for all tags (grammatical function)
            for tag in tags:
                tg = tag_gloss.get(tag, "")
                if tg and tg not in gloss_parts:
                    gloss_parts.append(tg)
            
            # 3. Lexicon name (often indicates grammatical function)
            if not gloss_parts:
                # Use lexicon name as fallback - it often contains useful info
                # Clean up the lexicon name to be more readable
                readable_lex = lex_name.replace("_", " ")
                gloss_parts.append(f"from {readable_lex}")
            
            gloss = " | ".join(gloss_parts) if gloss_parts else f"grammatical morpheme from {lex_name}"
            
            morphemes.append({
                "index": idx,
                "lexicon": lex_name,
                "tags": tags,
                "tag_str": tag_str,
                "gloss": gloss,
            })
    
    # Debug: Log counts
    ss["wb_auto_log"].append({
        "step": "pre_morpheme_debug",
        "choice": f"Found {len(morphemes)} allowed, {blocked_count} blocked by vinfl gate",
        "justification": f"Total candidates: {len(candidates)}",
    })
    
    return morphemes


def _get_root_candidates_for_auto(pos: str, query: str = "") -> list[dict]:
    """Get root candidates with their glosses for LLM selection."""
    try:
        roots, texts = build_root_search_table(pos)
    except Exception:
        return []
    
    if not roots:
        return []
    
    # If there's a query, do a semantic search to narrow down
    # For now, return all roots (LLM will pick the best one)
    # In practice, you might want to limit this to top-N by semantic similarity
    candidates = []
    for i, r in enumerate(roots[:50]):  # Limit to 50 to avoid token limits
        candidates.append({
            "index": i,
            "gloss": r.gloss or r.form,
            "lexicon": r.lexicon,
            "entry_idx": r.entry_idx,
        })
    
    return candidates


def _set_inflection_by_choice_label(choice_label: str) -> bool:
    """Set a verb inflection tag requirement by looking up the choice label
    in VERB_TAG_REQUIREMENTS.  Returns True if the label was found."""
    for req_key, req_data in VERB_TAG_REQUIREMENTS.items():
        if choice_label in (req_data.get("choices") or {}):
            set_tag_requirement_exclusive(req_key, choice_label)
            return True
    return False


def _auto_step_select_word_type(target_phrase: str) -> Optional[str]:
    """LLM selects the word type for the target phrase."""
    available_types = list(WORD_TYPE_TEMPLATES.keys())
    
    result = select_word_type_for_phrase(target_phrase, available_types)
    if not result:
        return None
    
    chosen = result.get("chosen_type", "")
    justification = result.get("justification", "")
    
    # Log the decision
    st.session_state.setdefault("wb_auto_log", [])
    st.session_state["wb_auto_log"].append({
        "step": "word_type",
        "choice": chosen,
        "justification": justification,
    })
    
    return chosen


def _auto_step_select_verb_inflection(target_phrase: str) -> Optional[str]:
    """LLM selects the verb inflection type.

    The available inflection choices and their descriptions are derived from
    VERB_TAG_REQUIREMENTS (loaded from the language YAML), so this function
    is fully language-agnostic.
    """
    # Build the inflection list and descriptions from VERB_TAG_REQUIREMENTS
    available_inflections: list[str] = []
    descriptions: dict[str, str] = {}
    for _req_key, _req_data in VERB_TAG_REQUIREMENTS.items():
        for choice_label, choice_data in (_req_data.get("choices") or {}).items():
            available_inflections.append(choice_label)
            desc = choice_data.get("description", "")
            if desc:
                descriptions[choice_label] = desc

    if not available_inflections:
        return None

    result = select_verb_inflection_for_phrase(
        target_phrase, available_inflections, descriptions=descriptions,
    )
    if not result:
        return None
    
    chosen = result.get("chosen_inflection", "")
    justification = result.get("justification", "")
    
    st.session_state.setdefault("wb_auto_log", [])
    st.session_state["wb_auto_log"].append({
        "step": "verb_inflection",
        "choice": chosen,
        "justification": justification,
    })
    
    return chosen


def _auto_step_select_root(target_phrase: str, pos: str) -> bool:
    """LLM selects the best root. Returns True if successful."""
    ss = st.session_state
    
    candidates = _get_root_candidates_for_auto(pos)
    if not candidates:
        return False
    
    # Get current tags
    _, tag_line, _ = _current_word_and_gloss()
    
    result = select_root_for_phrase(
        target_phrase,
        [{"index": c["index"], "gloss": c["gloss"]} for c in candidates],
        tag_line,
    )
    
    if not result:
        return False
    
    chosen_idx = result.get("chosen_index")
    justification = result.get("justification", "")
    
    if chosen_idx is None or chosen_idx < 0 or chosen_idx >= len(candidates):
        return False
    
    chosen = candidates[chosen_idx]
    
    # Apply the root selection
    _set_root(chosen["lexicon"], chosen["entry_idx"])
    
    ss.setdefault("wb_auto_log", [])
    ss["wb_auto_log"].append({
        "step": "root",
        "choice": chosen["gloss"],
        "justification": justification,
    })
    
    return True


def _auto_step_select_post_morpheme(target_phrase: str) -> tuple[bool, bool]:
    """LLM selects the next post-root morpheme.
    
    Returns: (success, is_complete) - success indicates if a choice was made,
    is_complete indicates if the LLM thinks the word is done.
    """
    ss = st.session_state
    
    morphemes = _get_allowed_post_morphemes_for_auto()
    if not morphemes:
        return False, True  # No more morphemes available = complete
    
    # Get current word state
    word, tag_line, gloss_line = _current_word_and_gloss()
    current_gloss = ""
    if isinstance(gloss_line, dict):
        current_gloss = gloss_line.get("en_gloss", "")
    
    # Build morpheme list - LLM will use list position as ID
    morpheme_list = []
    for i, m in enumerate(morphemes):
        morpheme_list.append({
            "id": i,  # List position as unique ID
            "tags": m["tags"],
            "gloss": m["gloss"],
            "is_end": m["is_end"],
        })
    
    result = select_morpheme_for_phrase(
        target_phrase,
        morpheme_list,
        tag_line,
        current_gloss,
        "after",
        tag_glosses=tag_gloss,
    )
    
    if not result:
        # LLM failed - try to pick a reasonable default (first available morpheme)
        if morphemes:
            chosen_idx = 0
            justification = "(LLM failed, using first available morpheme)"
        else:
            return False, False
    else:
        chosen_idx = result.get("chosen_index", -1)
        justification = result.get("justification", "")
    
    # If LLM returns -1, it thinks word is complete, but we should still check
    # if there are valid morphemes and force a selection
    if chosen_idx == -1:
        # Check if any morphemes are available - if so, force selection of first one
        if morphemes:
            # Prefer an ending morpheme if available
            end_morph_idx = None
            for i, m in enumerate(morphemes):
                if m.get("is_end"):
                    end_morph_idx = i
                    break
            if end_morph_idx is not None:
                chosen_idx = end_morph_idx
                justification = "(Auto-selected ending morpheme)"
            else:
                chosen_idx = 0
                justification = "(Forced selection of first morpheme)"
        else:
            ss.setdefault("wb_auto_log", [])
            ss["wb_auto_log"].append({
                "step": "complete",
                "choice": "No more morphemes",
                "justification": justification,
            })
            return True, True
    
    # Find the morpheme by list position (not entry index)
    if chosen_idx < 0 or chosen_idx >= len(morphemes):
        # Fallback to first morpheme
        chosen_idx = 0
        justification = f"(Index out of range, using first morpheme)"
    
    chosen = morphemes[chosen_idx]
    actual_entry_idx = chosen["index"]  # The real entry index in the lexicon
    
    # Apply the selection
    ok_so_far, _reasons, stt, current_lex = state_before_post_choices()
    if ok_so_far:
        post = ss.get("wb_post_path", [])
        post.append({"lexicon": current_lex, "entry_idx": actual_entry_idx})
        ss["wb_post_path"] = post
        
        # Update post_lex to the continuation
        entry = lexicons[current_lex][actual_entry_idx]
        ss["wb_post_lex"] = entry.continuation or None
    
    ss.setdefault("wb_auto_log", [])
    ss["wb_auto_log"].append({
        "step": "post_morpheme",
        "choice": chosen.get("gloss") or chosen.get("tag_str", ""),
        "justification": justification,
    })
    
    # Only stop if this morpheme ends the word (terminal continuation)
    if chosen.get("is_end"):
        return True, True
    
    # Continue - don't trust LLM's is_complete
    return True, False


def _auto_step_select_pre_morpheme(target_phrase: str) -> tuple[bool, bool]:
    """LLM selects a pre-root morpheme.
    
    Returns: (success, should_stop) - success indicates if a choice was made,
    should_stop indicates if we should stop adding pre-root morphemes.
    """
    ss = st.session_state
    
    morphemes = _get_allowed_pre_morphemes_for_auto()
    if not morphemes:
        # Log that no morphemes are available
        ss.setdefault("wb_auto_log", [])
        ss["wb_auto_log"].append({
            "step": "pre_morpheme",
            "choice": "(no options available)",
            "justification": "No pre-root morphemes available from current position",
        })
        return False, True  # No more morphemes available
    
    # Get current word state
    word, tag_line, gloss_line = _current_word_and_gloss()
    current_gloss = ""
    if isinstance(gloss_line, dict):
        current_gloss = gloss_line.get("en_gloss", "")
    
    # Build morpheme list with unique IDs (combine lexicon:index)
    morpheme_list = []
    for i, m in enumerate(morphemes):
        morpheme_list.append({
            "id": i,  # Use list position as unique ID
            "tags": m["tags"],
            "gloss": m["gloss"],
            "is_end": False,
        })
    
    result = select_morpheme_for_phrase(
        target_phrase,
        morpheme_list,
        tag_line,
        current_gloss,
        "before",
        tag_glosses=tag_gloss,
    )
    
    if not result:
        ss.setdefault("wb_auto_log", [])
        ss["wb_auto_log"].append({
            "step": "pre_morpheme",
            "choice": "(LLM returned no result)",
            "justification": "LLM call failed or returned empty",
        })
        return False, True
    
    chosen_idx = result.get("chosen_index", -1)
    justification = result.get("justification", "")
    # NOTE: We ignore is_complete from LLM - only stop when no more options
    
    if chosen_idx == -1:
        # LLM chose nothing, but we HAVE morphemes available
        # For prefix selection, we should FORCE a selection since verbs need agreement
        # Pick the first available morpheme as a fallback
        available_summary = "; ".join([
            f"{m.get('gloss') or m.get('tag_str', '?')}" 
            for m in morphemes[:10]  # First 10 for brevity
        ])
        if len(morphemes) > 10:
            available_summary += f" ... and {len(morphemes) - 10} more"
        
        # Force selection of first morpheme
        chosen_idx = 0
        ss.setdefault("wb_auto_log", [])
        ss["wb_auto_log"].append({
            "step": "pre_morpheme",
            "choice": f"(LLM said none, forcing first of {len(morphemes)} options)",
            "justification": f"LLM reason: {justification}. Forcing selection because verbs need prefixes. Available: {available_summary}",
        })
    
    # Find the morpheme by list index (not entry index)
    if chosen_idx < 0 or chosen_idx >= len(morphemes):
        ss.setdefault("wb_auto_log", [])
        ss["wb_auto_log"].append({
            "step": "pre_morpheme",
            "choice": f"(invalid index {chosen_idx})",
            "justification": f"Index out of range (0-{len(morphemes)-1})",
        })
        return False, True
    
    chosen = morphemes[chosen_idx]
    
    # Apply the selection
    pre = ss.get("wb_pre_path", [])
    pre.append({"lexicon": chosen["lexicon"], "entry_idx": chosen["index"]})
    ss["wb_pre_path"] = pre
    ss["wb_pre_lex"] = chosen["lexicon"]
    
    ss.setdefault("wb_auto_log", [])
    ss["wb_auto_log"].append({
        "step": "pre_morpheme",
        "choice": chosen.get("gloss") or chosen.get("tag_str", ""),
        "justification": justification,
    })
    
    # Keep going - never return complete=True while we're still adding
    return True, False


def _auto_step_answer_flag_question(target_phrase: str, question_key: str) -> bool:
    """LLM answers a flag/constraint question.
    
    Returns True if successful, False otherwise.
    """
    ss = st.session_state
    
    qcfg = QUESTION_PRESETS.get(question_key)
    if not qcfg:
        ss.setdefault("wb_auto_log", [])
        ss["wb_auto_log"].append({
            "step": f"flag_{question_key}",
            "choice": "FAILED",
            "justification": f"No question preset found for '{question_key}'",
        })
        return False
    
    prompt = qcfg.get("prompt", question_key)
    answers = qcfg.get("answers", {})
    if not answers:
        ss.setdefault("wb_auto_log", [])
        ss["wb_auto_log"].append({
            "step": f"flag_{question_key}",
            "choice": "FAILED",
            "justification": "No answers defined for this question",
        })
        return False
    
    # Build available answers with meanings
    available = []
    for answer_label, feature_settings in answers.items():
        # Create a human-readable meaning from the feature settings
        meaning = answer_label
        if feature_settings:
            meaning = f"{answer_label} → sets {feature_settings}"
        available.append({"answer": answer_label, "meaning": meaning})
    
    result = select_flag_answer_for_phrase(target_phrase, prompt, available)
    
    if not result:
        ss.setdefault("wb_auto_log", [])
        ss["wb_auto_log"].append({
            "step": f"flag_{question_key}",
            "choice": "FAILED",
            "justification": f"LLM returned no result for prompt: '{prompt}'",
        })
        return False
    
    chosen_answer = result.get("chosen_answer", "")
    justification = result.get("justification", "")
    
    # Find matching answer
    if chosen_answer not in answers:
        # Try fuzzy match
        original_answer = chosen_answer
        for ans in answers:
            if ans.lower() in chosen_answer.lower() or chosen_answer.lower() in ans.lower():
                chosen_answer = ans
                break
        else:
            ss.setdefault("wb_auto_log", [])
            ss["wb_auto_log"].append({
                "step": f"flag_{question_key}",
                "choice": "FAILED",
                "justification": f"LLM answer '{original_answer}' doesn't match any of: {list(answers.keys())}",
            })
            return False
    
    # Apply the answer
    apply_question_answer(question_key, chosen_answer)
    
    ss.setdefault("wb_auto_log", [])
    ss["wb_auto_log"].append({
        "step": f"flag_{question_key}",
        "choice": chosen_answer,
        "justification": justification,
    })
    
    return True


def _auto_step_select_infix(target_phrase: str, cfg_idx: int, ic) -> bool:
    """LLM selects infix allomorph and position for one InfixConfig.

    Returns True if successful or not needed, False on failure.
    """
    ss = st.session_state
    k_text = _infix_ss_key(cfg_idx, "text")
    k_pos  = _infix_ss_key(cfg_idx, "position")
    k_conf = _infix_ss_key(cfg_idx, "confirmed")

    if not _path_includes_any_infix_token(ic):
        return True  # Not relevant

    stem = _get_stem_for_infix()
    if not stem:
        return True

    # Build available allomorphs
    available_infixes = [{"infix": val, "label": label} for label, val in ic.allomorphs]
    available_infixes.append({"infix": "", "label": f"None (no {ic.concept.lower()} marking)"})

    # Ask LLM to select allomorph
    result = select_plural_infix_for_phrase(target_phrase, stem, available_infixes)

    if not result:
        ss[k_text] = ""
        ss[k_conf] = True
        return True

    needs_infix   = result.get("needs_plural", False)  # key name kept for LLM compat
    chosen_infix  = result.get("chosen_infix", "")
    justification = result.get("justification", "")

    concept_lower = ic.concept.lower()

    if not needs_infix or not chosen_infix:
        ss[k_text] = ""
        ss[k_conf] = True
        ss.setdefault("wb_auto_log", [])
        ss["wb_auto_log"].append({
            "step": f"{concept_lower}_infix",
            "choice": f"None (no {concept_lower})",
            "justification": justification,
        })
        return True

    ss[k_text] = chosen_infix
    ss.setdefault("wb_auto_log", [])
    ss["wb_auto_log"].append({
        "step": f"{concept_lower}_infix",
        "choice": chosen_infix,
        "justification": justification,
    })

    # Select position
    positions = ic._get_valid_positions(stem, chosen_infix)

    if not positions:
        ss[k_pos]  = -1
        ss[k_conf] = True
        return True

    if len(positions) == 1:
        ss[k_pos]  = positions[0][0]
        ss[k_conf] = True
        return True

    position_options = []
    for pos, before, after, boundary in positions:
        result_word = ic._apply_infix(stem, chosen_infix, pos)
        position_options.append({
            "position": pos,
            "before": before,
            "after": after,
            "result_word": result_word,
        })

    pos_result = select_plural_position_for_phrase(
        target_phrase, stem, chosen_infix, position_options
    )

    if pos_result:
        chosen_pos = pos_result.get("chosen_position", positions[0][0])
        pos_justification = pos_result.get("justification", "")
        ss[k_pos] = chosen_pos

        result_word = stem
        for opt in position_options:
            if opt["position"] == chosen_pos:
                result_word = opt["result_word"]
                break

        ss["wb_auto_log"].append({
            "step": f"{concept_lower}_position",
            "choice": f"Position {chosen_pos} → {result_word}",
            "justification": pos_justification,
        })
    else:
        ss[k_pos] = positions[0][0]

    ss[k_conf] = True
    return True


def _auto_step_select_plural_infix(target_phrase: str) -> bool:
    """Backward-compat wrapper — runs the generic infix auto-step for every config."""
    for idx, ic in enumerate(INFIX_CONFIGS):
        if not _auto_step_select_infix(target_phrase, idx, ic):
            return False
    return True


def _auto_check_and_fix_blocked(target_phrase: str) -> bool:
    """Check if all morphemes are blocked and try to fix by answering flag questions.
    
    Returns True if fixed or not blocked, False if couldn't fix.
    """
    ss = st.session_state
    
    ok_so_far, reasons_so_far, stt, current_lex = state_before_post_choices()
    
    if not ok_so_far:
        # Current path has issues - try to fix
        missing = extract_missing_requirements(reasons_so_far)
        return _auto_try_fix_missing_requirements(target_phrase, missing)
    
    # Check if any morphemes are available
    entries = lexicons.get(current_lex, [])
    if not entries:
        return True  # Word is complete
    
    # Count allowed vs blocked
    allowed_count = 0
    blocked_reasons = []
    for idx, e in enumerate(entries):
        entry_ok, entry_reasons, _ = apply_flag_ops(stt, e.flag_ops)
        if entry_ok:
            allowed_count += 1
        else:
            blocked_reasons.extend(entry_reasons)
    
    if allowed_count > 0:
        return True  # Some morphemes are available
    
    # All blocked - try to fix
    missing = extract_missing_requirements(blocked_reasons)
    return _auto_try_fix_missing_requirements(target_phrase, missing)


def _auto_try_fix_missing_requirements(target_phrase: str, missing: list[tuple[str, str]]) -> bool:
    """Try to fix missing requirements by answering flag questions.
    
    Returns True if fixed, False otherwise.
    """
    ss = st.session_state
    
    if not missing:
        return False
    
    # Track which questions we've already answered in this auto-build session
    # to avoid infinite loops where the same question keeps getting triggered
    answered_questions = ss.get("wb_auto_answered_questions", set())
    
    # Log what requirements are missing
    ss.setdefault("wb_auto_log", [])
    ss["wb_auto_log"].append({
        "step": "fix_requirements",
        "choice": f"Missing: {missing[:5]}",  # Show first 5
        "justification": f"Total missing: {len(missing)}",
    })
    
    # Find which questions can fix the missing requirements
    # Skip questions we've already answered
    qfreq: dict[str, int] = {}
    for feat, val in missing:
        qk = REQUIREMENT_TO_QUESTION.get((feat, val))
        if qk and qk not in answered_questions:
            qfreq[qk] = qfreq.get(qk, 0) + 1
    
    if not qfreq:
        # Check if we have questions but they're all already answered
        all_mapped = [REQUIREMENT_TO_QUESTION.get((f, v)) for f, v in missing if REQUIREMENT_TO_QUESTION.get((f, v))]
        if all_mapped:
            ss["wb_auto_log"].append({
                "step": "fix_requirements",
                "choice": "Already answered",
                "justification": f"Questions {set(all_mapped)} already answered, can't fix {missing[:3]}",
            })
        else:
            ss["wb_auto_log"].append({
                "step": "fix_requirements",
                "choice": "No mapped question",
                "justification": f"Missing {missing} not in REQUIREMENT_TO_QUESTION",
            })
        return False
    
    # Answer the most relevant question
    best_question = max(qfreq.items(), key=lambda kv: kv[1])[0]
    
    ss["wb_auto_log"].append({
        "step": "fix_requirements",
        "choice": f"Answering: {best_question}",
        "justification": f"Question frequency: {qfreq}",
    })
    
    # Mark this question as answered (before we try, to prevent infinite retries)
    answered_questions = set(answered_questions)  # Copy to avoid mutation issues
    answered_questions.add(best_question)
    ss["wb_auto_answered_questions"] = answered_questions
    
    return _auto_step_answer_flag_question(target_phrase, best_question)


def _run_auto_build(target_phrase: str, max_steps: int = 15) -> bool:
    """Run the full auto-build process for a target phrase.
    
    Returns True if successful, False otherwise.
    """
    ss = st.session_state
    ss["wb_auto_log"] = []
    ss["wb_auto_target"] = target_phrase
    ss["wb_auto_running"] = True
    ss["wb_auto_answered_questions"] = set()  # Track which flag questions we've answered
    
    try:
        # Step 1: Select word type
        from engine.llm.helpers import is_openai_available
        if not is_openai_available():
            st.error("Auto-build requires an OpenAI API key. Set `OPENAI_API_KEY` in your "
                     "environment or add it to `.streamlit/secrets.toml` under `[openai]`.")
            return False
        word_type = _auto_step_select_word_type(target_phrase)
        if not word_type:
            st.error("Could not determine word type for the phrase.")
            return False
        
        # Apply the word type template
        _templates = WORD_TYPE_TEMPLATES
        
        # Reset and apply template
        _reset_builder()
        
        if word_type == "Matrix verb":
            ss["wb_root_pos"] = "Verb"
            apply_template_to_seed(_templates.get("Matrix verb", {}))
            
            # Select verb inflection — dispatch generically via VERB_TAG_REQUIREMENTS
            inflection = _auto_step_select_verb_inflection(target_phrase)
            if inflection:
                _set_inflection_by_choice_label(inflection)
                    
        elif word_type == "Non-matrix verb":
            ss["wb_root_pos"] = "Verb"
            apply_template_to_seed(_templates.get("Non-matrix verb", {}))
            # Look up the non-matrix requirement from VERB_TAG_REQUIREMENTS
            for _rk, _rd in VERB_TAG_REQUIREMENTS.items():
                for _cl in (_rd.get("choices") or {}):
                    if "non-matrix" in _cl.lower() or "nonmatrix" in _cl.lower():
                        set_tag_requirement_exclusive(_rk, _cl)
                        break
            
        elif word_type == "Noun":
            ss["wb_root_pos"] = "Noun"
            apply_template_to_seed(_templates.get("Noun", {}))
            
        elif word_type == "Determiner":
            ss["wb_root_pos"] = "Determiner"
            apply_template_to_seed(_templates.get("Determiner", {}))
            _start_determiner_from_stemi()
        
        # Step 2: Select root (unless Determiner)
        if word_type != "Determiner":
            if not _auto_step_select_root(target_phrase, ss["wb_root_pos"]):
                st.warning("Could not find an appropriate root. You may need to select one manually.")
                return False
        
        # Step 3: Add post-root morphemes (suffixes) with flag question handling
        post_steps = 0
        blocked_fix_attempts = 0
        max_fix_attempts = 3  # Limit how many times we try to fix blocked constraints
        
        while post_steps < max_steps:
            # Check if we need to handle any infix that isn't yet confirmed
            _any_unconfirmed = any(
                _path_includes_any_infix_token(ic) and not ss.get(_infix_ss_key(i, "confirmed"), False)
                for i, ic in enumerate(INFIX_CONFIGS)
            )
            if _any_unconfirmed:
                _auto_step_select_plural_infix(target_phrase)
            
            # Check if all morphemes are blocked and try to fix
            if not _auto_check_and_fix_blocked(target_phrase):
                blocked_fix_attempts += 1
                if blocked_fix_attempts >= max_fix_attempts:
                    # Can't fix - might be complete or stuck
                    break
            else:
                blocked_fix_attempts = 0  # Reset counter on success
            
            success, is_complete = _auto_step_select_post_morpheme(target_phrase)
            if not success or is_complete:
                break
            post_steps += 1
        
        # Step 4: Add pre-root morphemes (prefixes) for ALL word types
        # This includes subject/object markers for verbs, determiners for nouns, etc.
        ss.setdefault("wb_auto_log", [])
        ss["wb_auto_log"].append({
            "step": "pre_morpheme",
            "choice": "--- Starting prefix phase ---",
            "justification": f"Post-root complete with {post_steps} suffixes added",
        })
        
        pre_steps = 0
        max_pre_steps = 8  # Allow more pre-root steps for complex forms
        
        while pre_steps < max_pre_steps:
            # Check available pre-root morphemes
            pre_morphemes = _get_allowed_pre_morphemes_for_auto()
            if not pre_morphemes:
                # No more pre-root options available - log this
                ss["wb_auto_log"].append({
                    "step": "pre_morpheme",
                    "choice": "(done)",
                    "justification": f"No more prefix options from {ss.get('wb_pre_lex', 'unknown')}",
                })
                break
            
            success, should_stop = _auto_step_select_pre_morpheme(target_phrase)
            if not success or should_stop:
                break
            pre_steps += 1
        
        ss["wb_auto_running"] = False
        return True
        
    except Exception as e:
        ss["wb_auto_running"] = False
        st.error(f"Auto-build error: {e}")
        return False


# ------------------------------------------------------------------
# UI
# ------------------------------------------------------------------

_init_state()

# ------------------------------------------------------------------
# SIDEBAR: Role-based tips + Controls
# ------------------------------------------------------------------

# Import auth for login widget
from ui.auth import render_login_widget

with st.sidebar:
    # User login widget
    render_login_widget("sidebar_wordbuilder")
    st.markdown("---")
    
    ss = st.session_state
    st.markdown("## 🧱 Word Builder")
    
    # Role-based tips
    st.markdown("### 💡 Tips by Role")
    from ui.shared import render_role_tips
    render_role_tips("wordbuilder")
    
    st.markdown("---")
    
    # Controls section
    st.markdown("### 🎛️ Controls")
    st.button("🔁 Reset word", on_click=_reset_builder, use_container_width=True)
    st.button("↩️ Undo last step", on_click=_undo_last, use_container_width=True)
    
    # Bookmark and Copy section (only show when we have a word)
    sidebar_word, sidebar_tags, sidebar_gloss = _get_cached_word_and_gloss()
    if sidebar_word and sidebar_word != "—":
        st.markdown("---")
        st.markdown("### 📤 Export")
        
        sidebar_en = sidebar_gloss.get('en_gloss', '') if isinstance(sidebar_gloss, dict) else ''
        sidebar_es = sidebar_gloss.get('es_gloss', '') if isinstance(sidebar_gloss, dict) else ''
        
        # Extract morpheme-level data for IGT-style export
        # Use the coloring module's tag_groups (already grouped by word boundary)
        tag_groups = ss.get("wb_tag_groups_colored", [])
        word_parts = sidebar_word.split() if sidebar_word else []
        morph_surfaces = []
        morph_tags = []
        morph_meanings = []

        for i, group in enumerate(tag_groups):
            # Surface: use corresponding word part if available
            morph_surfaces.append(word_parts[i] if i < len(word_parts) else "-")

            # Tags: combine all tag strings in this group
            all_tags = [t for t, _ in group]
            morph_tags.append("-".join(all_tags) if all_tags else "-")

            # Meanings: look up each individual [Tag] token
            meanings_list = []
            for tag_str, _ in group:
                individual = TAG_RE.findall(tag_str)
                for t in (individual or [tag_str]):
                    meaning = tag_gloss.get(t, "")
                    if meaning:
                        meanings_list.append(meaning)
            morph_meanings.append(" / ".join(meanings_list) if meanings_list else "")
        
        # Editable translation fields - allow override of AI-generated glosses
        st.caption("Edit translations before bookmarking:")
        
        # English translation - editable, defaults to AI gloss
        export_en = st.text_input(
            "🇺🇸 English",
            value=sidebar_en,
            placeholder="Enter English translation...",
            key="wb_export_gloss_en",
            label_visibility="collapsed",
        )
        
        # Spanish translation - editable, defaults to AI gloss
        export_es = st.text_input(
            "🇲🇽 Spanish",
            value=sidebar_es,
            placeholder="Enter Spanish translation...",
            key="wb_export_gloss_es",
            label_visibility="collapsed",
        )
        
        # Show AI suggestions if user has changed the value
        if sidebar_en and export_en != sidebar_en:
            st.caption(f"💡 AI: *{sidebar_en}*")
        if sidebar_es and export_es != sidebar_es:
            st.caption(f"💡 AI: *{sidebar_es}*")
        
        # Bookmark button with morpheme data (use edited translations)
        render_bookmark_button(
            word=sidebar_word,
            tags=sidebar_tags,
            gloss_en=export_en,
            gloss_es=export_es,
            source="wordbuilder",
            morphs=morph_surfaces,
            morph_tags=morph_tags,
            meanings=morph_meanings,
            key=f"sidebar_bookmark_{sidebar_word}",
        )
        
        # Copy as plain text (use edited translations)
        plain_text = f"{sidebar_word}\n{sidebar_tags}"
        if export_en:
            plain_text += f"\n{export_en}"
        if export_es:
            plain_text += f"\n{export_es}"
        st.download_button(
            "📋 Copy as Text",
            data=plain_text,
            file_name=f"{sidebar_word}.txt",
            mime="text/plain",
            use_container_width=True,
        )
        
        # Export Queue section (integrated into Export)
        st.markdown("---")
        queue = get_bookmark_queue()
        
        if queue:
            st.caption(f"📚 **Export Queue** ({len(queue)} word{'s' if len(queue) != 1 else ''})")
            
            # List bookmarked words compactly
            for i, w in enumerate(queue):
                col1, col2 = st.columns([4, 1])
                with col1:
                    src_icon = "🧱" if w.source == "wordbuilder" else "🔬"
                    st.caption(f"{src_icon} {w.word}")
                with col2:
                    if st.button("🗑️", key=f"bm_del_{i}", help="Remove"):
                        remove_from_bookmark_queue(i)
                        st.rerun()
            
            # Export buttons for queue
            latex_src = build_multi_word_latex_document(queue)
            
            col_tex, col_pdf = st.columns(2)
            with col_tex:
                st.download_button(
                    "⬇️ LaTeX",
                    data=latex_src.encode("utf-8"),
                    file_name=f"{EXPORT_FILENAME_PREFIX}_words.tex",
                    mime="text/x-tex",
                    use_container_width=True,
                )
            
            with col_pdf:
                pdf_bytes = build_pdf_from_latex(latex_src)
                if pdf_bytes:
                    st.download_button(
                        "⬇️ PDF",
                        data=pdf_bytes,
                        file_name=f"{EXPORT_FILENAME_PREFIX}_words.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
                else:
                    st.button("📄 PDF", disabled=True, use_container_width=True,
                              help="pdflatex not available")
            
            if st.button("🗑️ Clear Queue", use_container_width=True):
                clear_bookmark_queue()
                st.rerun()
        else:
            st.caption("📚 No words in export queue yet.")
    
    st.markdown("---")
    
    # Auto Mode section
    st.markdown("### 🤖 Auto Mode")
    st.caption("Let AI build a word from your phrase")
    
    # Mode toggle
    ss.setdefault("wb_build_mode", "Manual")
    build_mode = st.radio(
        "Build mode",
        ["Manual", "Auto"],
        horizontal=True,
        key="wb_build_mode",
        label_visibility="collapsed",
    )
    
    if build_mode == "Auto":
        # Target phrase input
        target_phrase = st.text_area(
            "Phrase to translate",
            placeholder="e.g., 'I eat the food' or 'Yo como la comida'",
            key="wb_auto_phrase_input",
            height=80,
        )
        
        # Run button
        if st.button("🚀 Build Word", type="primary", use_container_width=True, disabled=not target_phrase):
            if target_phrase.strip():
                with st.spinner("AI is building the word..."):
                    success = _run_auto_build(target_phrase.strip())
                if success:
                    st.toast("✅ Word built successfully!", icon="🎉")
                    st.rerun()
                else:
                    st.toast("⚠️ Could not complete the word. Try manual adjustments.", icon="⚠️")
        
        # Show auto-build log if available
        auto_log = ss.get("wb_auto_log", [])
        if auto_log:
            with st.expander("📋 AI Decision Log", expanded=False):
                for entry in auto_log:
                    step = entry.get("step", "")
                    choice = entry.get("choice", "")
                    just = entry.get("justification", "")
                    
                    step_emoji = {
                        "word_type": "📝",
                        "verb_inflection": "🔧",
                        "root": "🌱",
                        "post_morpheme": "➕",
                        "pre_morpheme": "⬅️",
                        "complete": "✅",
                        "plural_infix": "🔢",
                        "plural_position": "📍",
                        "flag_nonmatrix": "🚩",
                        "flag_postroot": "🚩",
                        "flag_verb_type": "🚩",
                        "flag_v_inflection_tags": "🚩",
                    }.get(step, "•")
                    
                    st.markdown(f"{step_emoji} **{step.replace('_', ' ').title()}**: {choice}")
                    if just:
                        st.caption(f"   _{just}_")
        
        # Show LLM prompt logs
        with st.expander("🔍 View LLM Prompts (Debug)", expanded=False):
            col1, col2 = st.columns([1, 1])
            with col1:
                if st.button("🔄 Refresh Logs", key="refresh_llm_logs", use_container_width=True):
                    st.rerun()
            with col2:
                if st.button("🗑️ Clear Logs", key="clear_llm_logs", use_container_width=True):
                    clear_llm_logs()
                    st.toast("Logs cleared", icon="🗑️")
            
            logs = get_recent_llm_logs(200)
            st.code(logs, language="text")
    
    st.markdown("---")
    
    # Progress summary
    ss = st.session_state
    root = ss.get("wb_root")
    pre_path = ss.get("wb_pre_path", [])
    post_path = ss.get("wb_post_path", [])
    
    st.markdown("### 📊 Build Progress")
    if root is None:
        st.caption("No root selected yet")
    else:
        # Show the current word in the sidebar
        sidebar_word, sidebar_tags, sidebar_gloss = _get_cached_word_and_gloss()
        if sidebar_word and sidebar_word != "—":
            st.markdown(f"**Current word:**")
            st.markdown(f"### {sidebar_word}")
            if sidebar_tags:
                st.caption(sidebar_tags)
            sidebar_en = sidebar_gloss.get('en_gloss', '') if isinstance(sidebar_gloss, dict) else ''
            if sidebar_en:
                st.caption(f"🇺🇸 {sidebar_en}")
        
        st.markdown("---")
        total_steps = len(pre_path) + 1 + len(post_path)
        st.metric("Total build steps", total_steps)
        
        if pre_path:
            st.caption(f"Before root: {len(pre_path)} step(s)")
        if post_path:
            st.caption(f"After root: {len(post_path)} step(s)")
    
    st.markdown("---")
    
    # Debug log viewer
    with st.expander("🔧 Debug: Build Trace", expanded=False):
        st.caption("Detailed trace of word building process")
        debug_log = ss.get("wb_debug_log", [])
        
        if not debug_log:
            st.info("No build trace yet. Build a word to see the trace.")
        else:
            # Filter options
            categories = sorted(set(entry.get("category", "") for entry in debug_log))
            selected_cats = st.multiselect(
                "Filter by category",
                categories,
                default=categories,
                key="debug_log_filter"
            )
            
            # Display log entries
            for entry in debug_log:
                cat = entry.get("category", "")
                if cat not in selected_cats:
                    continue
                    
                msg = entry.get("message", "")
                data = entry.get("data", {})
                
                # Color-code by category
                cat_colors = {
                    "BUILD": "🔵",
                    "MORPHEME": "🟢",
                    "SURFACE": "🟡",
                    "FST": "🔴",
                    "TAGS": "🟣",
                    "COLOR": "🟠",
                    "FLAG": "⚪",
                }
                emoji = cat_colors.get(cat, "⚫")
                
                st.markdown(f"{emoji} **[{cat}]** {msg}")
                if data:
                    # Show data in a compact format
                    data_str = json.dumps(data, ensure_ascii=False, default=str, indent=2)
                    if len(data_str) > 200:
                        with st.expander("📦 Data", expanded=False):
                            st.code(data_str, language="json")
                    else:
                        st.code(data_str, language="json")
            
            # Clear button
            if st.button("🗑️ Clear Trace", key="clear_debug_log"):
                ss["wb_debug_log"] = []
                st.rerun()
    
    st.markdown("---")
    
    # How to use
    with st.expander("📖 How to use this tool"):
        st.markdown("""
        **Step 1: Choose a word type**
        Click Matrix verb, Noun, etc. to set the morphological template.
        
        **Step 2: Find a root**
        Search by meaning (e.g., "eat", "water", "person") to find the base form.
        
        **Step 3: Add morphemes**
        - **After root**: Add suffixes (most common)
        - **Before root**: Add prefixes
        
        **Step 4: Review & Export**
        Check the word form and gloss, then copy for your work.
        """)

# ------------------------------------------------------------------
# MAIN CONTENT: Word Builder
# ------------------------------------------------------------------
st.markdown("# 🧱 Word Builder")
st.caption(f"Build morphologically complex words in {LANGUAGE_NAME} step-by-step")

# Get current word state (cached - only recalculates when morphemes change)
word, tag_line, gloss_line = _get_cached_word_and_gloss()

# Build colored HTML for word and tags
colored_word_html, colored_tags_html = _build_colored_word_html(word, tag_line)

en_gloss_line = gloss_line.get('en_gloss', '') if isinstance(gloss_line, dict) else ''
es_gloss_line = gloss_line.get('es_gloss', '') if isinstance(gloss_line, dict) else ''

# Determine current wizard step
ss = st.session_state
_current_root = ss.get("wb_root")
_has_word_type = ss.get("wb_root_pos") is not None and (
    ss.get("wb_feature_seed") or ss.get("wb_tag_requirements") or _current_root
)

# Word display card - prominent and central (only show when we have a root)
if _current_root:
    st.markdown(
        f"""
        <div class="wb-word-card">
            <div class="wb-word-form">{colored_word_html}</div>
            <div class="wb-word-tags">
            {colored_tags_html}
            </div>
            {f'<div class="wb-word-gloss">🇺🇸 {en_gloss_line}</div>' if en_gloss_line else ""}
            {f'<div class="wb-word-gloss">🇲🇽 {es_gloss_line}</div>' if es_gloss_line else ""}
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    # Show word completion status below the card
    completion_status = _check_word_completeness()
    if completion_status['has_root']:
        if completion_status['fully_complete']:
            st.success(completion_status['status_message'])
        else:
            st.warning(completion_status['status_message'])


if not lexicons:
    st.error("No lexicons were parsed from the .lexc file.")
    st.stop()

# Mode selector (recommended vs debug)
wb_mode = "Build around a root"

# ------------------------------------------------------------------
# DEBUG MODE: Start from Root (forward-only)
# ------------------------------------------------------------------
if wb_mode == "Start from Root (debug)":
    st.info(
        "Debug mode follows the *normal* lexc flow from `LEXICON Root`. "
        "This is useful for confirming that flag constraints behave as expected."
    )

    ss = st.session_state
    ss.setdefault("wb_dbg_lex", START_LEXICON)
    ss.setdefault("wb_dbg_path", [])

    with st.expander("Feature presets (seed)", expanded=False):
        st.caption("These initialize the feature memory before traversal begins.")
        feats = all_features_sorted()
        shown = feats[:30]
        seed = dict(ss.get("wb_feature_seed", {}))
        for feat in shown:
            options = ["(neutral)"] + sorted(feat_vals.get(feat, set()))
            options += [f"NOT {v}" for v in sorted(feat_vals.get(feat, set()))]
            cur = seed.get(feat, "(neutral)")
            pick = st.selectbox(
                f"{feat}",
                options=options,
                index=options.index(cur) if cur in options else 0,
                key=f"dbg_seed_{feat}",
            )
            seed[feat] = pick
        ss["wb_feature_seed"] = seed

    dbg_seed = seed_to_state(ss.get("wb_feature_seed", {}))
    dbg_steps = [(x["lexicon"], x["entry_idx"]) for x in ss["wb_dbg_path"]]
    ok, reasons, stt = simulate_forward_steps(dbg_seed, dbg_steps)

    if not ok:
        st.warning("Current debug path violates flag constraints.")
        st.code("\n".join(reasons), language="text")

    cur_lex = ss["wb_dbg_lex"]
    #st.write(f"**Current lexicon:** `LEXICON {cur_lex}`")

    entries = lexicons.get(cur_lex, [])
    if not entries:
        st.info("No entries. You may be at a terminal lexicon.")
    else:
        allowed = []
        blocked = []
        for i, e in enumerate(entries):
            ok2, rs, _stt2 = apply_flag_ops(stt, e.flag_ops)
            (allowed if ok2 else blocked).append((i, e, rs))

        labels = []
        idx_map = []
        for i, e, _ in allowed:
            tag_str = "".join(e.tags)
            surf = format_surface_for_label(e.surface_form)
            if e.passthrough:
                label = f"↪ Pass through → {e.continuation}"
            else:
                label = " ".join([tag_str, f"→ {surf}" if surf and surf != "0" else ""]).strip()
            if e.comment:
                label += f"   ! {e.comment}"
            labels.append("✅ " + (label or e.raw.strip()))
            idx_map.append(i)

        chosen = st.selectbox(
            "Allowed choices",
            options=list(range(len(idx_map))),
            format_func=lambda k: labels[k],
            key="wb_dbg_choice",
        )

        def _dbg_apply():
            i = idx_map[chosen]
            e = entries[i]
            ss["wb_dbg_path"].append({"lexicon": cur_lex, "entry_idx": i})
            ss["wb_dbg_lex"] = e.continuation

        st.button("Apply choice", type="primary", on_click=_dbg_apply)

        #with st.expander("Show blocked choices + reasons", expanded=False):
        #    for i, e, rs in blocked[:200]:
        #        st.write(f"⛔ `{cur_lex}[{i}]` → `{e.continuation}`")
        #        st.code("\n".join(rs), language="text")

    st.stop()

# ------------------------------------------------------------------
# RECOMMENDED MODE: Build around a root
# ------------------------------------------------------------------

# Determine current wizard state
ss = st.session_state
_wizard_root = ss.get("wb_root")
# Check if word type was selected - either via feature_seed, tag_requirements, 
# OR if wb_root_pos was explicitly set by a template button (needed for Noun which has empty template)
_wizard_has_word_type = (
    bool(ss.get("wb_feature_seed")) or 
    bool(ss.get("wb_tag_requirements")) or 
    ss.get("_wb_word_type_selected", False)
)

# For Determiners, selecting the template also sets the root, so Step 1 is complete
_wizard_step1_complete = _wizard_has_word_type or _wizard_root is not None
_wizard_step2_complete = _wizard_root is not None

# ------------------------------------------------------------------
# Step 1: Choose word type (only show if not yet completed)
# ------------------------------------------------------------------
if not _wizard_step1_complete:
    st.markdown("---")
    st.markdown("### Step 1: Choose Word Type")
    st.caption("Select what kind of word you want to build. This sets up the right morphological template.")
    
    # Template buttons with descriptions
    _templates = WORD_TYPE_TEMPLATES
    
    template_cols = st.columns(4)
    with template_cols[0]:
        st.markdown("**🔹 Matrix Verb**")
        st.caption("Main clause verbs with full agreement")
        if st.button("Select", key="tmpl_matrix", use_container_width=True, type="secondary"):
            _reset_builder_keep_root_pos("Verb")
            apply_template_to_seed(_templates.get("Matrix verb", {}))
            st.session_state["_wb_word_type_selected"] = True
            st.toast("✅ Selected: Matrix verb")
            st.rerun()
    
    with template_cols[1]:
        st.markdown("**🔸 Non-matrix Verb**")
        st.caption("Subordinate/embedded verbs")
        if st.button("Select", key="tmpl_nonmatrix", use_container_width=True):
            _reset_builder_keep_root_pos("Verb")
            apply_template_to_seed(_templates.get("Non-matrix verb", {}))
            # Automatically set the Non-matrix verb inflection filter (generic lookup)
            for _rk, _rd in VERB_TAG_REQUIREMENTS.items():
                for _cl in (_rd.get("choices") or {}):
                    if "non-matrix" in _cl.lower() or "nonmatrix" in _cl.lower():
                        set_tag_requirement_exclusive(_rk, _cl)
                        break
            st.session_state["_wb_word_type_selected"] = True
            st.toast("✅ Selected: Non-matrix verb")
            st.rerun()
    
    with template_cols[2]:
        st.markdown("**📦 Noun**")
        st.caption("Nouns and noun phrases")
        if st.button("Select", key="tmpl_noun", use_container_width=True, type="secondary"):
            _reset_builder_keep_root_pos("Noun")
            apply_template_to_seed(_templates.get("Noun", {}))
            st.session_state["_wb_word_type_selected"] = True
            st.toast("✅ Selected: Noun phrase")
            st.rerun()
    
    with template_cols[3]:
        st.markdown("**👆 Determiner**")
        st.caption("Demonstratives, articles")
        if st.button("Select", key="tmpl_determiner", use_container_width=True, type="secondary"):
            _reset_builder_keep_root_pos("Determiner")
            apply_template_to_seed(_templates.get("Determiner", {}))
            _start_determiner_from_stemi()
            st.session_state["_wb_word_type_selected"] = True
            st.toast("✅ Started determiner phrase")
            st.rerun()
    
    st.stop()  # Don't show further steps until word type is chosen

# ------------------------------------------------------------------
# Step 2: Find a root (only show if Step 1 complete but Step 2 not complete)
# ------------------------------------------------------------------
if not _wizard_step2_complete:
    st.markdown("---")
    st.markdown("### Step 2: Find a Root")
    
    ss = st.session_state
    root_pos = ss.get("wb_root_pos", "Verb")
    
    if SentenceTransformer is None or np is None:
        st.warning("Semantic root search requires `sentence-transformers`. Install with: `pip install sentence-transformers`")
        st.stop()
    
    # --- Determiner: one-click start ---
    if root_pos == "Determiner":
        st.info("Determiners are built from a special stem. Click below to begin.")
        if st.button("▶️ Begin making a determiner", key="wb_det_start", type="primary", use_container_width=True):
            _start_determiner_from_stemi()
            st.toast("✅ Started determiner phrase")
            st.rerun()
        st.stop()
    
    # --- Noun / Verb: search UI ---
    # Helpful hints
    if root_pos == "Verb":
        placeholder_text = "e.g., eat, know, run, see..."
    else:
        placeholder_text = "e.g., person, animal, water..."
    
    # Search input - prominent and inline
    q = st.text_input(
        f"🔍 Search for a {root_pos.lower()} root by meaning",
        key="wb_root_query",
        placeholder=placeholder_text,
    )
    
    # Defaults (hidden from most users)
    ss.setdefault("wb_root_model", DEFAULT_EMBED_MODEL)
    ss.setdefault("wb_root_topk", 8)  # show more results
    ss.setdefault("wb_root_minscore", 0.25)  # slightly lower threshold
    
    model_name = ss.get("wb_root_model", DEFAULT_EMBED_MODEL)
    top_k = int(ss.get("wb_root_topk", 8))
    min_score = float(ss.get("wb_root_minscore", 0.25))
    
    # Auto-search when query changes (or on button click)
    prev_query = ss.get("_wb_prev_root_query", "")
    query_changed = q.strip() != prev_query.strip()
    
    if q.strip() and query_changed:
        ss["_wb_prev_root_query"] = q.strip()
        # Clear previous results
        ss.pop("wb_root_candidates", None)
        ss.pop("wb_root_pick_idx", None)
        
        items, texts = build_root_search_table(root_pos)
        if items and texts:
            embs = compute_text_embeddings(texts, model_name)
            if embs is not None:
                model = load_embedder(model_name)
                q_vec = model.encode([q], show_progress_bar=False, normalize_embeddings=True)
                q_vec = np.asarray(q_vec[0], dtype="float32")
                scores = cosine_scores(q_vec, embs)
                
                order = np.argsort(-scores)[:top_k]
                candidates = []
                for i in order:
                    if float(scores[i]) < min_score:
                        continue
                    r = items[i]
                    candidates.append({
                        "lexicon": r.lexicon,
                        "entry_idx": int(r.entry_idx),
                        "form": r.form,
                        "gloss": r.gloss,
                        "score": float(scores[i]),
                    })
                if candidates:
                    ss["wb_root_candidates"] = candidates
    
    # Display results as clickable cards
    candidates = ss.get("wb_root_candidates", [])
    
    if q.strip() and not candidates:
        st.info("No matching roots found. Try a different search term.")
    elif candidates:
        st.markdown(f"**Found {len(candidates)} root(s)** — click to select:")
        
        # CSS for card styling
        _root_css = """
        <style>
        .root-card {
            border: 1px solid #ddd;
            border-radius: 8px;
            padding: 12px 16px;
            margin: 6px 0;
            background: linear-gradient(135deg, #f8f9fa 0%, #ffffff 100%);
            transition: all 0.2s ease;
        }
        .root-card:hover {
            border-color: #4CAF50;
            box-shadow: 0 2px 8px rgba(76, 175, 80, 0.15);
        }
        .root-form {
            font-size: 1.2em;
            font-weight: 600;
            color: #1a1a2e;
            font-family: 'Charis SIL', 'Doulos SIL', serif;
        }
        .root-gloss {
            color: #555;
            margin-top: 4px;
        }
        .root-score {
            font-size: 0.8em;
            color: #888;
            float: right;
        }
        </style>
        """
        _root_css = _root_css.replace("'Charis SIL', 'Doulos SIL', serif", LINGUISTIC_FONT_FAMILY)
        st.markdown(_root_css, unsafe_allow_html=True)
        
        # Render each candidate as a button styled as a card
        for idx, c in enumerate(candidates):
            form_display = c['form']
            gloss_display = c.get('gloss') or '(no gloss)'
            score_pct = int(c['score'] * 100)
            
            # Create columns for card layout
            col1, col2 = st.columns([5, 1])
            with col1:
                # Use a button that looks like a card
                btn_label = f"**{form_display}** — {gloss_display}"
                if st.button(
                    btn_label,
                    key=f"wb_root_card_{idx}",
                    use_container_width=True,
                ):
                    _set_root(c["lexicon"], c["entry_idx"])
                    st.toast(f"✅ Selected root: {form_display}")
                    # Clear search state
                    ss.pop("wb_root_candidates", None)
                    ss.pop("_wb_prev_root_query", None)
                    st.rerun()
            with col2:
                # Show match quality as a badge
                if score_pct >= 70:
                    st.success(f"{score_pct}%")
                elif score_pct >= 50:
                    st.warning(f"{score_pct}%")
                else:
                    st.caption(f"{score_pct}%")
    
    elif not q.strip():
        # Show helpful prompt when no query yet
        st.caption(f"Type a meaning above to search for {root_pos.lower()} roots.")
    
    st.stop()  # Don't show Step 3 until a root is selected

# ------------------------------------------------------------------
# Step 3: Add Morphemes (only show when Step 2 is complete)
# ------------------------------------------------------------------
st.markdown("---")

ss = st.session_state
root = ss.get("wb_root")
pre_path = ss.get("wb_pre_path", [])
post_path = ss.get("wb_post_path", [])
side = ss.get("wb_side", "After root")

steps_count = len(pre_path) + len(post_path) + (1 if root is not None else 0)

# We only get here if root is set, so calculate the current lexicon
if side == "Before root":
    current_lex_for_metric = ss.get("wb_pre_lex") or root["lexicon"]
else:
    post_lex = ss.get("wb_post_lex")
    if post_lex is None:
        e_root = lexicons[root["lexicon"]][root["entry_idx"]]
        current_lex_for_metric = e_root.continuation or "—"
    else:
        current_lex_for_metric = post_lex or "—"

# Check if any infix UI is needed:
# Show an infix UI if its surface tokens appear in the path AND
# either the last morpheme added was one of those tokens, or the infix
# is not yet confirmed.
_show_any_infix_ui = False
for _ix_idx, _ix_ic in enumerate(INFIX_CONFIGS):
    _has_tok = _path_includes_any_infix_token(_ix_ic)
    _ix_confirmed = ss.get(_infix_ss_key(_ix_idx, "confirmed"), False)
    _last_was_tok = any(_last_step_has_token(t) for t in _ix_ic.surface_tokens) if _has_tok else False
    if _has_tok and (_last_was_tok or not _ix_confirmed):
        _show_any_infix_ui = True
        break

if _show_any_infix_ui:
    # Show compact preview when plural UI will push content down
    _preview_word, _preview_tags, _preview_gloss = _get_cached_word_and_gloss()
    _preview_word_html, _preview_tags_html = _build_colored_word_html(_preview_word, _preview_tags)
    _preview_en = _preview_gloss.get('en_gloss', '') if isinstance(_preview_gloss, dict) else ''
    
    st.markdown(
        f"""
        <div class="wb-word-preview">
            <div class="wb-preview-label">Current word:</div>
            <div class="wb-preview-form">{_preview_word_html}</div>
            <div class="wb-preview-tags">{_preview_tags_html}</div>
            {f'<div class="wb-preview-gloss">{_preview_en}</div>' if _preview_en else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )
    _all_infix_ui_and_values()
    st.markdown("---")

# Compact header with side toggle on the same line
col_header, col_toggle = st.columns([1, 2])
with col_header:
    st.markdown("### Step 3: Add Morphemes")
with col_toggle:
    side = st.radio(
        "Side:",
        ["After root", "Before root"],
        horizontal=True,
        key="wb_side",
        label_visibility="collapsed",
    )

if side == "Before root":
    # Determiner synthetic start: the synthetic root is not a real lexc lexicon.
    # When editing BEFORE root, we want to find entries that lead into StemI
    # (i.e., DET_CORE), not entries that lead into "__DET_START__".
    if (root or {}).get("lexicon") == DET_SYNTH_ROOT_LEXICON:
        # Start at StemI, then advance upward as the user adds pre-root steps.
        current_lex = ss.get("wb_pre_lex")
        if not current_lex or current_lex == DET_SYNTH_ROOT_LEXICON:
            current_lex = DET_CORE
    else:
        current_lex = ss.get("wb_pre_lex") or root["lexicon"]
    ss["wb_pre_lex"] = current_lex

    # VerbInflection filters apply to reverse traversal into Vroot.
    if st.session_state.get("wb_root_pos") == "Verb":
        _init_tag_requirements()
        reqs = st.session_state.get("wb_tag_requirements", {}) or {}
        feature_seed = st.session_state.get("wb_feature_seed", {}) or {}
        
        # Check if we're in Non-matrix mode (set via template button)
        is_nonmatrix_mode = feature_seed.get("NM") == "TRUE"

        def _req_label(k: str) -> str:
            v = reqs.get(k, {}).get("choice")
            return v if v else "(not set)"
        
        # Get current selection for display — iterate VERB_TAG_REQUIREMENTS generically
        current_selection = "(not set)"
        for _rk in VERB_TAG_REQUIREMENTS:
            _lbl = _req_label(_rk)
            if _lbl != "(not set)":
                current_selection = _lbl
                break

        if is_nonmatrix_mode:
            # Non-matrix mode: VNM is already set, just show compact status
            st.caption("🔸 Non-matrix verb — inflection preset")
        elif current_lex == VERB_INFLECTION_GATE_LEXICON and current_selection == "(not set)":
            # Must select inflection before proceeding - show compact picker
            st.warning("⚠️ Select verb inflection:")
            _render_inflection_buttons("pre_vinfl")
            st.stop()
        else:
            # Already have inflection selected - show compact with option to change
            with st.expander(
                f"Inflection: {current_selection} (click to change)",
                expanded=False,
            ):
                _render_inflection_buttons("pre_vinfl_filter")

    candidates = reverse_index.get(current_lex, [])

    if not candidates:
        st.info("No prefix morphemes available for this position.")
    else:
        allowed: list[tuple[str, int]] = []
        allowed_labels: list[str] = []
        blocked = []
        missing = []

        for (lex_name, idx) in candidates:
            # Apply VerbInflection-family gating when applicable.
            ok_v, rs_v = _vinflection_family_gate_for_pre(current_lex=current_lex, candidate_lex=lex_name)
            if not ok_v:
                e = lexicons[lex_name][idx]
                blocked.append((lex_name, idx, e, rs_v))
                missing.extend(extract_missing_requirements(rs_v))
                continue

            e = lexicons[lex_name][idx]
            ok, reasons = evaluate_pre_candidate(lex_name, idx)
            if ok:
                allowed.append((lex_name, idx))

                # Label rule:
                # 1) If entry has a comment, show ONLY the comment.
                # 2) Otherwise, fall back to the old label behavior.
                if e.comment:
                    label = e.comment.strip()
                else:
                    tag_str = "".join(e.tags)
                    surf = format_surface_for_label(e.surface_form)
                    if e.passthrough:
                        label = f"↪ Pass through → {e.continuation}"
                    else:
                        label = " ".join([tag_str, f"→ {surf}" if surf and surf != "0" else ""]).strip()

                # Append tag-based questions if present
                questions = tag_questions_for_entry(e)
                if questions:
                    joined_qs = " and ".join(questions)
                    label = f"{label}  ⚠️  {joined_qs}"

                allowed_labels.append(label or e.raw.strip())
            else:
                blocked.append((lex_name, idx, e, reasons))
                missing.extend(extract_missing_requirements(reasons))

        # ✅ store allowed mapping for the click handler
        ss["wb_pre_allowed_candidates"] = allowed

        if not allowed:
            # Build a readable summary of blocked reasons to feed the helper.
            blocked_reason_lines: list[str] = []
            for _lex_name, _idx, _e, reasons in blocked[:60]:
                blocked_reason_lines.extend(reasons[:6])
            suggestion_card(missing, blocked_reasons=blocked_reason_lines)
            st.warning("No valid prefix options with current settings.")
            st.stop()

        # AUTO-SELECT: If only one option, apply it automatically
        if len(allowed) == 1:
            ss["wb_choice_idx_pre"] = 0
            _apply_pre_choice()
            st.rerun()

        # AUTO-ADVANCE: If *all* allowed candidates come from auto-advance
        # router lexicons, pick the passthrough (or first) and advance.
        _aa_count = ss.get("_wb_auto_advance_count", 0)
        if (
            allowed
            and _aa_count < 5
            and all(lex in WB_AUTO_ADVANCE_LEXICONS for lex, _ in allowed)
        ):
            pick = 0  # fallback: first allowed
            for i, (lex, idx) in enumerate(allowed):
                if lexicons[lex][idx].passthrough:
                    pick = i
                    break
            ss["wb_choice_idx_pre"] = pick
            ss["_wb_auto_advance_count"] = _aa_count + 1
            _apply_pre_choice()
            st.rerun()

        # Compact layout: dropdown and button on same row
        default_idx = ss.get("wb_choice_idx_pre", 0)
        default_idx = 0 if default_idx is None or default_idx >= len(allowed_labels) else default_idx

        col_select, col_btn = st.columns([3, 1])
        with col_select:
            ss["wb_choice_idx_pre"] = st.selectbox(
                f"Add prefix ({len(allowed)} options):",
                options=list(range(len(allowed_labels))),
                format_func=lambda i: "✅ " + allowed_labels[i],
                index=default_idx,
                label_visibility="collapsed",
            )
        with col_btn:
            st.button("➕ Add", type="primary", on_click=_apply_pre_choice, use_container_width=True)

else:
    ok_so_far, reasons_so_far, stt, current_lex = state_before_post_choices()
    
    # More friendly display
    # st.caption(f"Adding suffixes from lexicon: `{current_lex}`")

    if not ok_so_far:
        st.warning("⚠️ The current path has constraint issues. Try adjusting your selections.")
        suggestion_card(extract_missing_requirements(reasons_so_far))
        with st.expander("Technical details"):
            st.code("\n".join(reasons_so_far), language="text")
        st.stop()

    entries = lexicons.get(current_lex, [])
    if not entries:
        st.success("🎉 **Word complete!** No more morphemes can be added from here.")
        st.info("Your word is ready. You can copy it from the card above, or use Reset to start a new word.")
    else:
        allowed_entry_idxs: list[int] = []
        label_by_idx: dict[int, str] = {}
        blocked: list[tuple[int, LexiconEntry, list[str]]] = []
        missing: list[tuple[str, str]] = []

        for i, e in enumerate(entries):
            ok, rs, _stt2 = evaluate_post_candidate(e, stt)
            if ok:
                allowed_entry_idxs.append(i)

                # Label rule:
                # 1) If entry has a comment, show ONLY the comment.
                # 2) Otherwise, fall back to the old label behavior.
                if e.comment:
                    label = e.comment.strip()
                else:
                    tag_str = "".join(e.tags)
                    surf = format_surface_for_label(e.surface_form)
                    if e.passthrough:
                        label = f"↪ Pass through → {e.continuation}"
                    else:
                        pieces = []
                        if tag_str:
                            pieces.append(tag_str)
                        if surf and surf not in {"0", "#"}:
                            pieces.append(f"→ {surf}")
                        label = " ".join(pieces).strip()

                # Append tag-based questions if present
                questions = tag_questions_for_entry(e)
                if questions:
                    joined_qs = " and ".join(questions)
                    label = f"{label}  ⚠️  {joined_qs}"

                label_by_idx[i] = label or e.raw.strip()
            else:
                blocked.append((i, e, rs))
                missing.extend(extract_missing_requirements(rs))

        # ✅ store allowed mapping for the click handler
        ss["wb_post_allowed_entry_idxs"] = allowed_entry_idxs

        if not allowed_entry_idxs:
            # Aggregate a few blocked reason lines so the helper can surface
            # actionable prompts even when the regex extractor finds nothing.
            post_blocked_reason_lines: list[str] = []
            for _i, _entry, rs in blocked[:60]:
                post_blocked_reason_lines.extend(rs[:6])

            suggestion_card(missing, blocked_reasons=post_blocked_reason_lines)
            st.warning("No valid options available. Try the suggestions above.")
            st.stop()

        # AUTO-SELECT: If only one option, apply it automatically
        if len(allowed_entry_idxs) == 1:
            ss["wb_choice_idx_post"] = allowed_entry_idxs[0]
            _apply_post_choice()
            st.rerun()

        # AUTO-ADVANCE: Router lexicons configured to be skipped automatically.
        # Selects the passthrough entry (or first allowed) and advances without
        # showing the user a choice.  Guarded by a simple safety counter to
        # prevent infinite reruns in case of misconfigured chained routers.
        _aa_count = ss.get("_wb_auto_advance_count", 0)
        if current_lex in WB_AUTO_ADVANCE_LEXICONS and _aa_count < 5:
            pick_idx = allowed_entry_idxs[0]  # fallback: first allowed
            for idx in allowed_entry_idxs:
                if entries[idx].passthrough:
                    pick_idx = idx
                    break
            ss["wb_choice_idx_post"] = pick_idx
            ss["_wb_auto_advance_count"] = _aa_count + 1
            _apply_post_choice()
            st.rerun()

        # Compact layout: dropdown and button on same row
        prev_choice = ss.get("wb_choice_idx_post")
        if prev_choice not in allowed_entry_idxs:
            prev_choice = allowed_entry_idxs[0]

        col_select, col_btn = st.columns([3, 1])
        with col_select:
            ss["wb_choice_idx_post"] = st.selectbox(
                f"Add suffix ({len(allowed_entry_idxs)} options):",
                options=allowed_entry_idxs,
                format_func=lambda i: "✅ " + label_by_idx[i],
                index=allowed_entry_idxs.index(prev_choice),
                label_visibility="collapsed",
            )
        with col_btn:
            st.button("➕ Add", type="primary", on_click=_apply_post_choice, use_container_width=True)

# ------------------------------------------------------------------
# Path visualization (optional)
# ------------------------------------------------------------------
ok_path, reasons_path, stt_path = current_state_after_chosen_path()
