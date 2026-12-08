"""
Language Configuration for the Corpus Analysis App.

All language-specific constants are loaded from a YAML language pack.
The active language is chosen by (in priority order):

  1. Environment variable  ``LANGUAGE_PACK``   (path to a language directory)
  2. ``st.secrets["app"]["language_pack"]``     (same)
  3. Fallback: ``languages/dummy``               (the default pack shipped with the repo)

Each language pack is a directory containing:
  language.yaml           — main config (identity, paths, lexicon constants, ...)
  grammar_reference.yaml  — structured grammar spec fed into LLM prompts
  fst/                    — FST grammars (.lexc, .xfscript)
  transliterators/        — transliteration YAML rules

See ``languages/README.md`` for full documentation on creating a new pack.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_logger = logging.getLogger(__name__)

# =====================================================================
# Resolve the active language pack directory
# =====================================================================

def _resolve_language_pack_dir() -> Path:
    """Return the absolute path of the active language pack directory."""
    # 1. Env var
    env = os.environ.get("LANGUAGE_PACK", "").strip()
    if env:
        p = Path(env)
        if p.is_absolute():
            return p
        # Relative paths are resolved from the repo root (parent of app/)
        return (Path(__file__).resolve().parent.parent / p).resolve()

    # 2. Streamlit secrets
    try:
        import streamlit as st
        val = st.secrets["app"]["language_pack"]
        if isinstance(val, str) and val.strip():
            p = Path(val.strip())
            if p.is_absolute():
                return p
            return (Path(__file__).resolve().parent.parent / p).resolve()
    except Exception:
        pass

    # 3. Fallback
    return (Path(__file__).resolve().parent.parent / "languages" / "dummy").resolve()


LANGUAGE_PACK_DIR: Path = _resolve_language_pack_dir()

# Add the language pack directory to sys.path so that language-specific
# Python modules (phonology, plural, etc.) living inside the pack can be
# imported by their bare module name (e.g. phonology_module: "phonology").
import sys as _sys
_pack_str = str(LANGUAGE_PACK_DIR)
if _pack_str not in _sys.path:
    _sys.path.insert(0, _pack_str)


def _load_yaml(filename: str) -> dict:
    """Load a YAML file from the language pack directory."""
    path = LANGUAGE_PACK_DIR / filename
    if not path.exists():
        _logger.warning("Language pack file not found: %s", path)
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


_cfg: dict[str, Any] = _load_yaml("language.yaml")
_grammar: dict[str, Any] = _load_yaml("grammar_reference.yaml")


def _get(key: str, default: Any = None) -> Any:
    """Get a value from the loaded language config."""
    return _cfg.get(key, default)


# =====================================================================
# LANGUAGE IDENTITY
# =====================================================================

LANGUAGE_NAME: str = _get("language_name", "Unknown Language")
LANGUAGE_ISO: str = _get("language_iso", "und")
LANGUAGE_DESCRIPTION: str = _get("language_description", "")
GLOSS_LANGUAGE: str = _get("gloss_language", "English")


# =====================================================================
# FILE PATHS  (resolved relative to the language pack directory)
# =====================================================================

def _lang_path(key: str, default: str = "") -> Path:
    """Resolve a path relative to the language pack directory."""
    rel = _get(key, default)
    if not rel:
        return Path()
    return LANGUAGE_PACK_DIR / rel


FST_SCRIPT_PATH: Path = _lang_path("fst_script")
LEXC_GRAMMAR_PATH: Path = _lang_path("lexc_grammar")
print(LEXC_GRAMMAR_PATH)
TRANSLITERATOR_YAML_PATH: Path = _lang_path("transliterator_yaml")

# HPSG / ACE paths — relative to the *app* directory (not the language pack)
# because the compiled grammar binary is architecture-specific and lives
# alongside the engine code, not inside the portable language pack.
_app_dir = Path(__file__).resolve().parent

def _app_path(key: str, default: str = "") -> Path:
    """Resolve a path relative to the app directory."""
    rel = _get(key, default)
    if not rel:
        return Path()
    return _app_dir / rel

HPSG_GRAMMAR_DIR: Path = _app_path("hpsg_grammar_dir")
HPSG_ACE_BIN: Path = _app_path("hpsg_ace_bin")
HPSG_GRAMMAR_DAT: Path = _app_path("hpsg_grammar_dat")

# Storage file names (just filenames) and resolved paths
CORPUS_PICKLE_FILENAME: str = _get("corpus_pickle", "corpus.pkl")
CLAIMS_PICKLE_FILENAME: str = _get("claims_pickle", "claims.pkl")
SQLITE_DB_FILENAME: str = _get("sqlite_db", "corpus.db")

# Full path to the SQLite DB.  We first check the language pack directory;
# if the file doesn't exist there yet, fall back to app/<filename>.
# The environment variable CORPUS_DB_PATH overrides everything (useful for
# launching the app against a test copy).
_env_db = os.environ.get("CORPUS_DB_PATH", "").strip()
_lang_db = _lang_path("sqlite_db") if _cfg.get("sqlite_db") else None
_app_db = Path(__file__).resolve().parent / SQLITE_DB_FILENAME
if _env_db:
    SQLITE_DB_PATH: Path = Path(_env_db)
else:
    SQLITE_DB_PATH: Path = _lang_db if (_lang_db and _lang_db.exists()) else _app_db


# =====================================================================
# LEXICON CONSTANTS
# =====================================================================

START_LEXICON: str = _get("start_lexicon", "Root")

VERB_CORE: str = _get("verb_core", "")
NOUN_CORE: str = _get("noun_core", "")
OTHER_CORE: str = _get("other_core", "")
DET_CORE: str = _get("det_core", "")

NOUN_ROOT_LEXICONS: list[str] = _get("noun_root_lexicons", [])
VERB_ROOT_LEXICONS: list[str] = _get("verb_root_lexicons", [])
DET_ROOT_LEXICONS: list[str] = _get("det_root_lexicons", [])

# Wordbuilder — lexicons to auto-advance through (router/passthrough)
WB_AUTO_ADVANCE_LEXICONS: set[str] = set(_get("wb_auto_advance_lexicons", []))


# =====================================================================
# UI CONFIGURATION
# =====================================================================

LINGUISTIC_FONT_FAMILY: str = _get(
    "linguistic_font_family", "'Charis SIL', 'Doulos SIL', Georgia, serif"
)

# Surface font — optional web font for the orthographic utterance line.
_surface_font_cfg: dict = _get("surface_font", {})
SURFACE_FONT_IMPORT_URL: str | None = _surface_font_cfg.get("google_fonts_url")
SURFACE_FONT_FAMILY: str = _surface_font_cfg.get("family", LINGUISTIC_FONT_FAMILY)

EXAMPLE_WORDS: list[str] = _get("example_words", [])
EMBED_MODEL_SEARCH: str = _get(
    "embed_model_search", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
EMBED_MODEL_WORDBUILDER: str = _get("embed_model_wordbuilder", "all-MiniLM-L6-v2")
EXPORT_FILENAME_PREFIX: str = _get("export_filename_prefix", "export")


# =====================================================================
# CORPUS VIEWER: TEXTS
# =====================================================================
# Optional list of text/corpus entries for the Corpus Viewer page.
# Each entry: {id: str, title: str, description?: str}
# Utterances are filtered by metadata["text_id"] == entry["id"].
# If empty or unset, the Corpus Viewer falls back to a single implicit
# text containing all utterances.

TEXTS: list[dict[str, Any]] = _get("texts", []) or []


# =====================================================================
# DICTIONARY PAGE
# =====================================================================
# Each tab defines a section on the Dictionary page.
# Configured via the ``dictionary.tabs`` list in language.yaml.
# If the list is empty (or the key is absent) the page will auto-
# generate two tabs (Lexemes / Morphology) from the parser's heuristic.

@dataclass
class DictionaryTab:
    """One tab on the Dictionary page."""
    label: str              # display label (e.g. "Verbs")
    icon: str               # emoji prefix (e.g. "📗")
    tab_type: str           # "lexeme" or "morphology"
    lexicons: list[str]     # empty → all lexicons of this type


def _build_dictionary_tabs() -> list[DictionaryTab]:
    raw: dict = _get("dictionary", {}) or {}
    tabs_raw: list[dict] = raw.get("tabs") or []
    if not tabs_raw:
        return []  # empty → auto-generate in the page
    return [
        DictionaryTab(
            label=t.get("label", "Untitled"),
            icon=t.get("icon", "📄"),
            tab_type=t.get("type", "lexeme"),
            lexicons=t.get("lexicons") or [],
        )
        for t in tabs_raw
    ]


DICTIONARY_TABS: list[DictionaryTab] = _build_dictionary_tabs()


# =====================================================================
# ORTHOGRAPHY
# =====================================================================

VOWEL_TO_MACRON: dict[str, str] = _get("vowel_to_macron", {})


# =====================================================================
# WORDBUILDER: VERB INFLECTION
# =====================================================================

# YAML stores lists for readability; convert to sets for fast lookup
_vinf_raw: dict[str, list[str]] = _get("vinflection_lexicon_families", {})
VINFLECTION_LEXICON_FAMILIES: dict[str, set[str]] = {
    k: set(v) for k, v in _vinf_raw.items()
}

VERB_INFLECTION_GATE_LEXICON: str = _get("verb_inflection_gate_lexicon", "")


# =====================================================================
# WORDBUILDER: WORD-TYPE TEMPLATES
# =====================================================================

WORD_TYPE_TEMPLATES: dict[str, dict[str, str]] = _get("word_type_templates", {})


# =====================================================================
# WORDBUILDER: QUESTION PRESETS & REQUIREMENT MAPPING
# =====================================================================

QUESTION_PRESETS: dict[str, dict] = _get("question_presets", {})

# Convert [[feat, val, key], ...] triples into {(feat, val): key}
_req_raw: list[list[str]] = _get("requirement_to_question", [])
REQUIREMENT_TO_QUESTION: dict[tuple[str, str], str] = {
    (r[0], r[1]): r[2] for r in _req_raw if len(r) >= 3
}


# =====================================================================
# WORDBUILDER: TAG QUESTION MAP
# =====================================================================

TAG_QUESTION_MAP: dict[str, str] = _get("tag_question_map", {})


# =====================================================================
# WORDBUILDER: VERB INFLECTION TAG MAP
# =====================================================================

_vitm_raw: dict[str, dict] = _get("verb_inflection_tag_map", {})
VERB_INFLECTION_TAG_MAP: dict[str, tuple[str, dict]] = {}
for _k, _v in _vitm_raw.items():
    _fk = _v.get("feature_key", "")
    _req = {
        "required_tags": set(_v.get("required_tags", [])),
    }
    if "forbidden_tags" in _v:
        _req["forbidden_tags"] = set(_v.get("forbidden_tags", []))
    VERB_INFLECTION_TAG_MAP[_k] = (_fk, _req)


# =====================================================================
# WORDBUILDER: VERB TAG REQUIREMENTS  (loaded from language YAML)
# =====================================================================
# Structure: {req_key: {prompt: str, choices: {label: {required_tags: set, ...}}}}

_vtr_raw: dict[str, dict] = _get("verb_tag_requirements", {})
VERB_TAG_REQUIREMENTS: dict[str, dict] = {}
for _req_key, _req_data in _vtr_raw.items():
    _choices: dict[str, dict] = {}
    for _choice_label, _choice_data in (_req_data.get("choices") or {}).items():
        _cd: dict = {
            "required_tags": set(_choice_data.get("required_tags", [])),
        }
        if "forbidden_tags" in _choice_data:
            _cd["forbidden_tags"] = set(_choice_data.get("forbidden_tags", []))
        if "description" in _choice_data:
            _cd["description"] = _choice_data["description"]
        _choices[_choice_label] = _cd
    VERB_TAG_REQUIREMENTS[_req_key] = {
        "prompt": _req_data.get("prompt", ""),
        "choices": _choices,
    }


# =====================================================================
# WORDBUILDER: QUESTION-TO-TAG LINKS
# =====================================================================
# List of dicts: {question, answer, req_key, choice, exclusive}

QUESTION_TAG_LINKS: list[dict] = _get("question_tag_links", [])


# =====================================================================
# PHONOLOGICAL INVENTORY
# =====================================================================

VOWELS: set[str] = set(_get("vowels", "aeiou"))

CONS_CLUSTERS: list[str] = _get("consonant_clusters", [])

CONS_CLUST_TOKENIZE: set[str] = set(_get("consonant_clusters_tokenize", []))

CONSONANT_CHARS: set[str] = set(_get("consonant_chars", ""))

NASALS: set[str] = set(_get("nasals", []))
GLIDES: set[str] = set(_get("glides", []))
SEMI_VOWELS: set[str] = set(_get("semi_vowels", []))


# =====================================================================
# MORPHOPHONOLOGICAL MARKERS
# =====================================================================

SPECIALS_PHON: set[str] = set(_get("specials_phon", []))


# =====================================================================
# INFIXES  (generic, multi-slot)
# =====================================================================
# Each infix config is a dict with keys:
#   concept        – str, human label (e.g. "Plural")
#   tag_pattern    – str, lexc tag matched case-insensitively (e.g. "[pl]")
#   surface_tokens – list[str], markers cleaned by phonology (e.g. ["PL","ST"])
#   allomorphs     – list of [display_label, value] pairs
#   module         – str, importable Python module name
#
# Backward compatibility: if `infixes` is absent but the legacy keys
# `specials_plural`, `pl_infix_options`, `plural_module` are present,
# they are auto-converted into a single infix entry with concept "Plural".

@dataclass
class InfixConfig:
    """Describes one root-internal morphological infix process."""
    concept: str
    tag_pattern: str
    surface_tokens: list[str]
    allomorphs: list[tuple[str, str]]
    module: str


def _build_infix_configs() -> list[InfixConfig]:
    raw: list[dict] = _get("infixes", []) or []
    if raw:
        return [
            InfixConfig(
                concept=entry.get("concept", "Infix"),
                tag_pattern=entry.get("tag_pattern", ""),
                surface_tokens=entry.get("surface_tokens", []),
                allomorphs=[tuple(p) for p in entry.get("allomorphs", [])],
                module=entry.get("module", ""),
            )
            for entry in raw
        ]
    # ---- Legacy fallback ----
    legacy_specials = _get("specials_plural", [])
    legacy_options = _get("pl_infix_options", [])
    legacy_module = _get("plural_module", "")
    if legacy_specials or legacy_options or legacy_module:
        return [
            InfixConfig(
                concept="Plural",
                tag_pattern="[pl]",
                surface_tokens=list(legacy_specials),
                allomorphs=[tuple(p) for p in legacy_options],
                module=legacy_module or "plural",
            )
        ]
    return []


INFIX_CONFIGS: list[InfixConfig] = _build_infix_configs()

# Aggregate all infix surface tokens for phonology stripping
SPECIALS_INFIX: set[str] = set()
for _ic in INFIX_CONFIGS:
    SPECIALS_INFIX.update(_ic.surface_tokens)


# =====================================================================
# PLUGGABLE LANGUAGE MODULES
# =====================================================================
# These name the Python modules that implement language-specific rules.
# For a new language, write replacement modules with the same API and
# set the module paths in language.yaml.
#
# PHONOLOGY_MODULE must export:
#   apply_phonology(s: str, *, to_surface: bool = True) -> str
#
# Each infix module (referenced by InfixConfig.module) must export:
#   get_valid_positions(stem, infix) -> list[tuple[int,str,str,str]]
#   apply_infix(stem, infix, position) -> str
#   get_constraint_label(infix) -> str
#   strip_brace_token(s) -> str
#   contains_special_token(s, token) -> bool
#
# Legacy names (get_valid_plural_positions, etc.) are also accepted;
# the loader checks for both.

PHONOLOGY_MODULE: str = _get("phonology_module", "phonology")


# =====================================================================
# TRANSLATOR CONFIGURATION
# =====================================================================
# Loaded from the ``translator:`` section of language.yaml.
# A language pack that does not define this section will get safe
# defaults (empty lists, generic labels).

_translator_cfg: dict[str, Any] = _get("translator", {}) or {}

TRANSLATOR_SKIP_PARTICLES: set[str] = set(
    _translator_cfg.get("skip_particles", [])
)
TRANSLATOR_WORD_ORDER: str = _translator_cfg.get("word_order", "")
TRANSLATOR_EXAMPLES: list[dict[str, str]] = _translator_cfg.get(
    "translator_examples", []
)
TRANSLATOR_DETECTION_MARKERS: list[str] = _translator_cfg.get(
    "detection_markers", []
)


# =====================================================================
# CORPUS DEFINITIONS  (declared in language.yaml, synced to DB on load)
# =====================================================================
# Each entry in the ``corpora`` list declares a corpus that should exist
# in the SQLite database.  The app ensures these exist on startup via
# ``ensure_corpus(name, ...)``.  Reordering the list has no effect on
# DB identity — matching is by ``name``.

@dataclass
class CorpusDefinition:
    """A corpus declared in the language pack YAML."""
    name: str
    description: str = ""
    source_type: str = ""
    date: str = ""
    speaker: str = ""
    citation: str = ""
    variety: str = ""
    medium: str = ""
    transcriber: str = ""
    license: str = ""
    notes: str = ""


def _build_corpus_definitions() -> list[CorpusDefinition]:
    raw: list[dict] = _get("corpora", []) or []
    return [
        CorpusDefinition(**{
            k: v for k, v in entry.items()
            if k in CorpusDefinition.__dataclass_fields__
        })
        for entry in raw
        if entry.get("name")
    ]


CORPUS_DEFINITIONS: list[CorpusDefinition] = _build_corpus_definitions()


# =====================================================================
# GRAMMAR REFERENCE (loaded from grammar_reference.yaml)
# =====================================================================

GRAMMAR_REFERENCE: dict[str, Any] = _grammar


# =====================================================================
# TAG LIST  (extracted from the _down lexc Multichar_Symbols section)
# =====================================================================

def _extract_tags_from_lexc(lexc_path: Path) -> str:
    """
    Extract tag definitions from the ``Multichar_Symbols`` section of a
    ``.lexc`` file.

    Returns a string of lines like::

        [V]                         ! Verbal
        [S.1Sg]                     ! Subject - 1st Person - Singular

    Only lines whose first non-whitespace token starts with ``[`` are
    kept (flag diacritics like ``@U.…@`` and bare comment lines are
    skipped).
    """
    if not lexc_path or not lexc_path.exists():
        return ""

    try:
        text = lexc_path.read_text(encoding="utf-8")
    except Exception:
        return ""

    in_multichar = False
    tag_lines: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()

        # Detect start of Multichar_Symbols section
        if stripped.startswith("Multichar_Symbols"):
            in_multichar = True
            continue

        # End at the first LEXICON declaration
        if in_multichar and stripped.startswith("LEXICON"):
            break

        if not in_multichar:
            continue

        # Keep lines that begin with a bracketed tag
        if stripped.startswith("["):
            tag_lines.append(line.rstrip())

    return "\n".join(tag_lines)


TAGS_LIST_TEXT: str = _extract_tags_from_lexc(LEXC_GRAMMAR_PATH)
print(TAGS_LIST_TEXT)

def get_tags_list() -> str:
    """Return the tag list text for LLM prompts.

    Reads from the ``_down`` lexc ``Multichar_Symbols`` section.
    Falls back to an empty string if the lexc is unavailable.
    """
    return TAGS_LIST_TEXT


def get_grammar_inventory_text() -> str:
    """
    Build the grammar inventory text block for LLM prompts from the
    structured YAML grammar reference.

    Returns a human-readable string suitable for embedding in system
    prompts.  If no grammar reference is loaded, returns "".
    """
    categories = _grammar.get("categories", [])
    if not categories:
        return ""

    lines: list[str] = [f"{LANGUAGE_NAME.upper()} GRAMMATICAL CATEGORIES (from the language's grammar):\n"]

    for i, cat in enumerate(categories, 1):
        header = cat.get("name", "")
        note = cat.get("note", "")
        if note:
            lines.append(f"{i}. {header.upper()} ({note}):")
        else:
            lines.append(f"{i}. {header.upper()}:")
        for tag_info in cat.get("tags", []):
            lines.append(f"   - {tag_info['tag']} = {tag_info['gloss']}")
        lines.append("")

    # Semantic triggers
    triggers = _grammar.get("semantic_triggers", [])
    if triggers:
        lines.append("SEMANTIC TRIGGERS - look for these in the target phrase:")
        for t in triggers:
            phrases = t.get("trigger", "")
            tag = t.get("tag", "")
            label = t.get("label", "")
            # Format: - "phrase1", "phrase2" → [Tag] Label
            parts = [f'"{p.strip()}"' for p in phrases.split("|")]
            lines.append(f'- {", ".join(parts)} \u2192 {tag} {label}')

    return "\n".join(lines)
