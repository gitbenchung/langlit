"""
Wordbuilder Engine - Programmatic interface for building words.

This module provides a non-UI interface for morphological word building,
suitable for use by scripts, APIs, or LLM agents.

Key Features:
- Load and parse .lexc grammar files
- Navigate morpheme choices with flag diacritic simulation
- Build words by selecting roots and adding pre/post morphemes
- Apply phonology rules to generate surface forms

Example usage:
    from wordbuilder import WordBuilder
    
    # Create a builder
    wb = WordBuilder()
    
    # Search for a verb root
    roots = wb.search_roots("eat", pos="Verb")
    
    # Select a root and start building
    wb.set_root(roots[0]['lexicon'], roots[0]['entry_idx'])
    
    # Get available post-root morphemes
    options = wb.get_post_options()
    
    # Add a morpheme
    wb.add_post_morpheme(options[0]['lexicon'], options[0]['entry_idx'])
    
    # Get the final word
    result = wb.get_current_word()
    print(result['surface_form'], result['tag_line'])
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Any

# Import phonology for surface form generation (module name from config)
try:
    from config import PHONOLOGY_MODULE
    import importlib as _importlib
    _phon_mod = _importlib.import_module(PHONOLOGY_MODULE)
    apply_phonology = _phon_mod.apply_phonology
except (ImportError, AttributeError):
    def apply_phonology(s: str, **kw) -> str:
        return s

# Import LLM helpers for gloss generation (optional)
try:
    from engine.llm.helpers import generate_wordbuilder_gloss
    _HAS_LLM = True
except ImportError:
    _HAS_LLM = False
    def generate_wordbuilder_gloss(igt: str, model: str = None):
        return None

# Import embedding search (optional)
try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
    _HAS_EMBEDDINGS = True
except ImportError:
    _HAS_EMBEDDINGS = False
    SentenceTransformer = None
    np = None


# ---------- Configuration ----------

try:
    from config import (
        LEXC_GRAMMAR_PATH as DEFAULT_LEXC_PATH,
        EMBED_MODEL_WORDBUILDER as DEFAULT_EMBED_MODEL,
        START_LEXICON, VERB_CORE, NOUN_CORE, OTHER_CORE, DET_CORE,
        NOUN_ROOT_LEXICONS, VERB_ROOT_LEXICONS, DET_ROOT_LEXICONS,
        WORD_TYPE_TEMPLATES,
        VERB_INFLECTION_TAG_MAP,
    )
except ImportError:
    DEFAULT_LEXC_PATH = Path("./fst/grammar.lexc")
    DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"
    START_LEXICON = "Root"
    VERB_CORE = ""
    NOUN_CORE = ""
    OTHER_CORE = ""
    DET_CORE = ""
    NOUN_ROOT_LEXICONS = []
    VERB_ROOT_LEXICONS = []
    DET_ROOT_LEXICONS = []
    WORD_TYPE_TEMPLATES = {}
    VERB_INFLECTION_TAG_MAP = {}

# Synthetic root for determiners
DET_SYNTH_ROOT_LEXICON = "__DET_START__"
DET_SYNTH_ROOT_IDX = 0


# ---------- Data Classes ----------

@dataclass
class FlagOp:
    """A single flag diacritic operation parsed from lexc."""
    kind: str      # P, N, R, D, C, U
    feat: str      # feature name
    val: Optional[str] = None  # value (optional for some ops)


@dataclass
class LexiconEntry:
    """One entry parsed from a LEXICON block."""
    lexicon: str
    raw: str
    tags: list[str]
    flag_ops: list[FlagOp]
    lex_form: str
    surface_form: str
    continuation: str
    passthrough: bool = False
    comment: Optional[str] = None


@dataclass
class RootItem:
    """A root entry for semantic search."""
    pos: str
    lexicon: str
    entry_idx: int
    form: str
    gloss: str


@dataclass
class BuilderState:
    """Current state of the word builder."""
    root: Optional[dict] = None  # {"lexicon": str, "entry_idx": int}
    pre_path: list[dict] = field(default_factory=list)  # prefixes (closest to root first)
    post_path: list[dict] = field(default_factory=list)  # suffixes (in order)
    feature_seed: dict[str, str] = field(default_factory=dict)  # initial feature values
    tag_requirements: dict[str, dict] = field(default_factory=dict)  # verb inflection filters
    plural_infix: str = ""


# Type alias for flag state
FlagState = dict[str, Any]


# ---------- Flag Diacritic Logic ----------

FLAG_RE = re.compile(r"@([PNRDCU])\.([A-Za-z0-9_]+)(?:\.([A-Za-z0-9_]+))?@")


def parse_flag_ops(text: str) -> list[FlagOp]:
    """Extract flag diacritic operations from a string."""
    ops = []
    for m in FLAG_RE.finditer(text):
        kind, feat, val = m.groups()
        ops.append(FlagOp(kind=kind, feat=feat, val=val))
    return ops


def parse_flag_ops_in_order(text: str) -> list[FlagOp]:
    """Parse flags preserving order for simulation."""
    return parse_flag_ops(text)


def clean_flags(s: str) -> str:
    """Remove flag diacritics from a string."""
    return FLAG_RE.sub("", s) if s else ""


def clean_surface(s: str) -> str:
    """Clean surface form for display."""
    if not s:
        return ""
    out = clean_flags(s)
    out = out.replace("|", "").replace("+", "")
    return out.strip()


def seed_to_state(seed: dict[str, str]) -> FlagState:
    """Convert feature seed settings to initial flag state."""
    state: FlagState = {}
    for feat, setting in seed.items():
        if setting == "(neutral)":
            continue
        elif setting.startswith("NOT "):
            val = setting[4:]
            state[feat] = {"positive": None, "negative": {val}}
        else:
            state[feat] = {"positive": setting, "negative": set()}
    return state


def apply_flag_ops(state: FlagState, ops: list[FlagOp]) -> tuple[bool, list[str], FlagState]:
    """
    Apply flag operations to state, returning (success, reasons, new_state).
    """
    state = {k: dict(v) if isinstance(v, dict) else v for k, v in state.items()}
    reasons = []
    
    for op in ops:
        feat = op.feat
        val = op.val
        
        if feat not in state:
            state[feat] = {"positive": None, "negative": set()}
        
        entry = state[feat]
        if not isinstance(entry, dict):
            entry = {"positive": entry, "negative": set()}
            state[feat] = entry
        
        if op.kind == "P":  # Set positive
            entry["positive"] = val
        elif op.kind == "N":  # Set negative
            if "negative" not in entry:
                entry["negative"] = set()
            entry["negative"].add(val)
        elif op.kind == "R":  # Require
            if val:
                if entry.get("positive") != val:
                    reasons.append(f"R: need {feat}={val}, have {entry.get('positive')}")
                    return False, reasons, state
            else:
                if entry.get("positive") is None:
                    reasons.append(f"R: {feat} must be set")
                    return False, reasons, state
        elif op.kind == "D":  # Disallow
            if val:
                if entry.get("positive") == val:
                    reasons.append(f"D: {feat}={val} is disallowed")
                    return False, reasons, state
            else:
                if entry.get("positive") is not None:
                    reasons.append(f"D: {feat} must be unset")
                    return False, reasons, state
        elif op.kind == "C":  # Clear
            state[feat] = {"positive": None, "negative": set()}
        elif op.kind == "U":  # Unify
            current = entry.get("positive")
            if current is None:
                entry["positive"] = val
            elif current != val:
                reasons.append(f"U: {feat} conflict: {current} vs {val}")
                return False, reasons, state
    
    return True, [], state


# ---------- Lexc Parser ----------

ENTRY_RE = re.compile(
    r"""
    ^\s*
    (?P<lhs>[^:]+)
    :
    (?P<rhs>[^;]+?)
    \s+
    (?P<cont>[A-Za-z0-9_#]+)
    \s*;\s*$
    """,
    re.VERBOSE,
)

PASS_RE = re.compile(r"^\s*(?P<cont>[A-Za-z0-9_#]+)\s*;\s*$")
TAG_RE = re.compile(r"\[[^\]]+\]")


def parse_lexc(path: Path) -> tuple[dict[str, list[LexiconEntry]], dict[str, str], dict[str, set[str]]]:
    """
    Parse a .lexc file into structured data.
    
    Returns:
        (lexicons, tag_gloss, feat_vals) where:
        - lexicons: dict mapping lexicon name to list of entries
        - tag_gloss: dict mapping tag to gloss from Multichar_Symbols
        - feat_vals: dict mapping feature to set of possible values
    """
    if not path.exists():
        return {}, {}, {}
    
    lexicons_dd: dict[str, list[LexiconEntry]] = defaultdict(list)
    tag_gloss: dict[str, str] = {}
    feat_vals: dict[str, set[str]] = defaultdict(set)
    
    current_lex: Optional[str] = None
    in_multichar = False
    
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        raw = raw_line.rstrip("\n")
        line = raw.strip()
        
        if not line or line.startswith("!"):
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
        
        # Pass-through line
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


def build_reverse_index(lexicons: dict[str, list[LexiconEntry]]) -> dict[str, list[tuple[str, int]]]:
    """Build reverse index for backward traversal (pre-root morphemes)."""
    prev: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for lex_name, entries in lexicons.items():
        for idx, e in enumerate(entries):
            if e.continuation:
                prev[e.continuation].append((lex_name, idx))
    return dict(prev)


# ---------- Embedding Search ----------

_embedder_cache: dict[str, Any] = {}
_embedding_cache: dict[str, Any] = {}


def load_embedder(model_name: str = DEFAULT_EMBED_MODEL):
    """Load sentence transformer model (cached)."""
    if not _HAS_EMBEDDINGS:
        return None
    if model_name not in _embedder_cache:
        _embedder_cache[model_name] = SentenceTransformer(model_name)
    return _embedder_cache[model_name]


def compute_embeddings(texts: list[str], model_name: str = DEFAULT_EMBED_MODEL):
    """Compute embeddings for texts (cached)."""
    if not _HAS_EMBEDDINGS:
        return None
    
    cache_key = (model_name, tuple(texts))
    if cache_key in _embedding_cache:
        return _embedding_cache[cache_key]
    
    model = load_embedder(model_name)
    if model is None:
        return None
    
    embs = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    embs = np.asarray(embs, dtype="float32")
    _embedding_cache[cache_key] = embs
    return embs


def cosine_scores(query_vec, embeddings):
    """Compute cosine similarity scores."""
    if not _HAS_EMBEDDINGS:
        return []
    return np.dot(embeddings, query_vec)


# ---------- Word Builder Class ----------

class WordBuilder:
    """
    Programmatic interface for building words.
    
    This class manages the state of word building and provides methods
    for navigating morpheme choices without requiring a UI.
    """
    
    def __init__(self, lexc_path: Path = DEFAULT_LEXC_PATH):
        """
        Initialize the word builder.
        
        Args:
            lexc_path: Path to the .lexc grammar file
        """
        self.lexc_path = lexc_path
        self.lexicons, self.tag_gloss, self.feat_vals = parse_lexc(lexc_path)
        self.reverse_index = build_reverse_index(self.lexicons)
        self.state = BuilderState()
        
        # Build root inventory
        self._root_inventory: Optional[list[RootItem]] = None
    
    def reset(self) -> None:
        """Reset the builder to initial state."""
        self.state = BuilderState()
    
    # ---------- Feature/Preset Management ----------
    
    def set_feature(self, feature: str, value: str) -> None:
        """
        Set a feature value in the seed state.
        
        Args:
            feature: Feature name (e.g., "NM", "POSTROOT")
            value: Value to set, or "(neutral)" to clear
        """
        if value == "(neutral)":
            self.state.feature_seed.pop(feature, None)
        else:
            self.state.feature_seed[feature] = value
    
    def set_template(self, template: str) -> None:
        """
        Apply a predefined template for common word types.

        Args:
            template: One of "matrix_verb", "nonmatrix_verb", "noun", "determiner"
                      (or a key from WORD_TYPE_TEMPLATES like "Matrix verb")
        """
        # Map snake_case API keys to WORD_TYPE_TEMPLATES display keys
        _api_to_display = {
            "matrix_verb": "Matrix verb",
            "nonmatrix_verb": "Non-matrix verb",
            "noun": "Noun",
            "determiner": "Determiner",
        }
        display_key = _api_to_display.get(template, template)
        preset = WORD_TYPE_TEMPLATES.get(display_key, {})
        for feat, val in preset.items():
            self.set_feature(feat, val)
        
        # For determiners, auto-start from StemI
        if template == "determiner":
            self.state.root = {
                "lexicon": DET_SYNTH_ROOT_LEXICON,
                "entry_idx": DET_SYNTH_ROOT_IDX
            }
    
    def set_verb_inflection(self, inflection_type: str) -> None:
        """
        Set verb inflection filter (for pre-root morpheme filtering).

        Args:
            inflection_type: One of "intransitive", "transitive", "past_interrogative",
                           "irrealis", "reflexive", "imperative", "nonmatrix"
        """
        if inflection_type in VERB_INFLECTION_TAG_MAP:
            key, config = VERB_INFLECTION_TAG_MAP[inflection_type]
            self.state.tag_requirements[key] = {
                "choice": inflection_type,
                **config
            }
    
    def clear_verb_inflection(self) -> None:
        """Clear all verb inflection filters."""
        self.state.tag_requirements = {}
    
    # ---------- Root Selection ----------
    
    def _build_root_inventory(self) -> list[RootItem]:
        """Build inventory of searchable roots."""
        if self._root_inventory is not None:
            return self._root_inventory
        
        items: list[RootItem] = []
        
        noun_set = set(NOUN_ROOT_LEXICONS)
        verb_set = set(VERB_ROOT_LEXICONS)
        det_set = set(DET_ROOT_LEXICONS)
        
        for lex_name, entries in self.lexicons.items():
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
        
        self._root_inventory = items
        return items
    
    def search_roots(
        self,
        query: str,
        pos: str = "Verb",
        top_k: int = 5,
        min_score: float = 0.3,
        model_name: str = DEFAULT_EMBED_MODEL,
    ) -> list[dict]:
        """
        Search for roots by semantic similarity.
        
        Args:
            query: Search query (meaning/gloss)
            pos: Part of speech ("Verb", "Noun", "Determiner")
            top_k: Maximum number of results
            min_score: Minimum similarity score
            model_name: Embedding model to use
        
        Returns:
            List of dicts with keys: lexicon, entry_idx, form, gloss, score
        """
        if not _HAS_EMBEDDINGS:
            # Fall back to simple substring matching
            return self._search_roots_substring(query, pos, top_k)
        
        items = self._build_root_inventory()
        filtered = [r for r in items if r.pos == pos]
        
        if not filtered:
            return []
        
        texts = [(r.gloss or r.form or "") for r in filtered]
        embs = compute_embeddings(texts, model_name)
        
        if embs is None:
            return self._search_roots_substring(query, pos, top_k)
        
        model = load_embedder(model_name)
        q_vec = model.encode([query], show_progress_bar=False, normalize_embeddings=True)
        q_vec = np.asarray(q_vec[0], dtype="float32")
        scores = cosine_scores(q_vec, embs)
        
        order = np.argsort(-scores)[:top_k]
        results = []
        for i in order:
            if float(scores[i]) < min_score:
                continue
            r = filtered[i]
            results.append({
                "lexicon": r.lexicon,
                "entry_idx": r.entry_idx,
                "form": r.form,
                "gloss": r.gloss,
                "score": float(scores[i]),
            })
        
        return results
    
    def _search_roots_substring(self, query: str, pos: str, top_k: int) -> list[dict]:
        """Fallback substring search when embeddings unavailable."""
        items = self._build_root_inventory()
        filtered = [r for r in items if r.pos == pos]
        
        query_lower = query.lower()
        results = []
        for r in filtered:
            text = (r.gloss or r.form or "").lower()
            if query_lower in text:
                results.append({
                    "lexicon": r.lexicon,
                    "entry_idx": r.entry_idx,
                    "form": r.form,
                    "gloss": r.gloss,
                    "score": 1.0 if text == query_lower else 0.5,
                })
        
        results.sort(key=lambda x: -x["score"])
        return results[:top_k]
    
    def list_roots(self, pos: str = "Verb") -> list[dict]:
        """
        List all available roots for a part of speech.
        
        Args:
            pos: Part of speech ("Verb", "Noun", "Determiner")
        
        Returns:
            List of dicts with keys: lexicon, entry_idx, form, gloss
        """
        items = self._build_root_inventory()
        return [
            {"lexicon": r.lexicon, "entry_idx": r.entry_idx, "form": r.form, "gloss": r.gloss}
            for r in items if r.pos == pos
        ]
    
    def set_root(self, lexicon: str, entry_idx: int) -> bool:
        """
        Set the root for word building.
        
        Args:
            lexicon: Lexicon name containing the root
            entry_idx: Index of the entry in the lexicon
        
        Returns:
            True if successful, False if invalid
        """
        if lexicon not in self.lexicons:
            return False
        if entry_idx < 0 or entry_idx >= len(self.lexicons[lexicon]):
            return False
        
        self.state.root = {"lexicon": lexicon, "entry_idx": entry_idx}
        self.state.pre_path = []
        self.state.post_path = []
        return True
    
    def get_root_info(self) -> Optional[dict]:
        """Get information about the current root."""
        if self.state.root is None:
            return None
        
        lex = self.state.root["lexicon"]
        idx = self.state.root["entry_idx"]
        
        if lex == DET_SYNTH_ROOT_LEXICON:
            return {
                "lexicon": lex,
                "entry_idx": idx,
                "form": "",
                "gloss": "Determiner (synthetic start)",
                "continuation": DET_CORE,
            }
        
        entry = self.lexicons[lex][idx]
        return {
            "lexicon": lex,
            "entry_idx": idx,
            "form": clean_surface(entry.surface_form),
            "gloss": entry.comment or entry.lex_form or "",
            "tags": entry.tags,
            "continuation": entry.continuation,
        }
    
    # ---------- Path Simulation ----------
    
    def _get_seed_state(self) -> FlagState:
        """Get the initial flag state from feature seed."""
        return seed_to_state(self.state.feature_seed)
    
    def _build_forward_steps(self) -> list[tuple[str, int]]:
        """Build list of steps in forward order."""
        if self.state.root is None:
            return []
        
        steps = []
        
        # Pre-path (reversed - closest to root first in storage)
        for step in reversed(self.state.pre_path):
            steps.append((step["lexicon"], step["entry_idx"]))
        
        # Root (skip synthetic)
        if self.state.root["lexicon"] != DET_SYNTH_ROOT_LEXICON:
            steps.append((self.state.root["lexicon"], self.state.root["entry_idx"]))
        
        # Post-path
        for step in self.state.post_path:
            steps.append((step["lexicon"], step["entry_idx"]))
        
        return steps
    
    def _simulate_path(self, steps: list[tuple[str, int]]) -> tuple[bool, list[str], FlagState]:
        """Simulate flag operations along a path."""
        state = self._get_seed_state()
        
        for lex_name, idx in steps:
            entries = self.lexicons.get(lex_name, [])
            if idx >= len(entries):
                return False, [f"Invalid entry {lex_name}[{idx}]"], state
            
            entry = entries[idx]
            ok, reasons, state = apply_flag_ops(state, entry.flag_ops)
            if not ok:
                return False, [f"At {lex_name}[{idx}]: " + r for r in reasons], state
        
        return True, [], state
    
    def validate_current_path(self) -> tuple[bool, list[str]]:
        """
        Validate the current path against flag constraints.
        
        Returns:
            (is_valid, list of error messages)
        """
        steps = self._build_forward_steps()
        ok, reasons, _ = self._simulate_path(steps)
        return ok, reasons
    
    # ---------- Post-Root Morpheme Selection ----------
    
    def get_current_post_lexicon(self) -> Optional[str]:
        """Get the current lexicon for post-root morpheme selection."""
        if self.state.root is None:
            return None
        
        if self.state.post_path:
            last = self.state.post_path[-1]
            entry = self.lexicons[last["lexicon"]][last["entry_idx"]]
            return entry.continuation
        else:
            if self.state.root["lexicon"] == DET_SYNTH_ROOT_LEXICON:
                return DET_CORE
            entry = self.lexicons[self.state.root["lexicon"]][self.state.root["entry_idx"]]
            return entry.continuation
    
    def get_post_options(self) -> list[dict]:
        """
        Get available post-root (suffix) morpheme options.
        
        Returns:
            List of dicts with keys: lexicon, entry_idx, surface, tags, gloss, is_allowed
        """
        current_lex = self.get_current_post_lexicon()
        if not current_lex or current_lex not in self.lexicons:
            return []
        
        # Get current state after existing path
        steps = self._build_forward_steps()
        ok, _, state = self._simulate_path(steps)
        if not ok:
            return []
        
        entries = self.lexicons[current_lex]
        options = []
        
        for i, entry in enumerate(entries):
            entry_ok, reasons, _ = apply_flag_ops(state, entry.flag_ops)
            
            options.append({
                "lexicon": current_lex,
                "entry_idx": i,
                "surface": clean_surface(entry.surface_form),
                "tags": entry.tags,
                "gloss": entry.comment or "",
                "continuation": entry.continuation,
                "is_allowed": entry_ok,
                "block_reasons": reasons if not entry_ok else [],
            })
        
        return options
    
    def add_post_morpheme(self, lexicon: str, entry_idx: int) -> tuple[bool, list[str]]:
        """
        Add a post-root (suffix) morpheme.
        
        Args:
            lexicon: Lexicon name
            entry_idx: Entry index
        
        Returns:
            (success, error messages)
        """
        # Validate that this is the current lexicon
        current_lex = self.get_current_post_lexicon()
        if lexicon != current_lex:
            return False, [f"Expected lexicon {current_lex}, got {lexicon}"]
        
        # Validate entry index
        entries = self.lexicons.get(lexicon, [])
        if entry_idx < 0 or entry_idx >= len(entries):
            return False, [f"Invalid entry index {entry_idx}"]
        
        # Check if allowed by flags
        steps = self._build_forward_steps()
        ok, _, state = self._simulate_path(steps)
        if not ok:
            return False, ["Current path is invalid"]
        
        entry = entries[entry_idx]
        entry_ok, reasons, _ = apply_flag_ops(state, entry.flag_ops)
        if not entry_ok:
            return False, reasons
        
        # Add to path
        self.state.post_path.append({"lexicon": lexicon, "entry_idx": entry_idx})
        return True, []
    
    # ---------- Pre-Root Morpheme Selection ----------
    
    def get_current_pre_lexicon(self) -> Optional[str]:
        """Get the current lexicon for pre-root morpheme selection."""
        if self.state.root is None:
            return None
        
        if self.state.pre_path:
            last = self.state.pre_path[-1]
            return last["lexicon"]
        else:
            if self.state.root["lexicon"] == DET_SYNTH_ROOT_LEXICON:
                return DET_CORE
            return self.state.root["lexicon"]
    
    def get_pre_options(self) -> list[dict]:
        """
        Get available pre-root (prefix) morpheme options.
        
        Uses reverse index to find entries that lead into current lexicon.
        
        Returns:
            List of dicts with keys: lexicon, entry_idx, surface, tags, gloss, is_allowed
        """
        current_lex = self.get_current_pre_lexicon()
        if not current_lex:
            return []
        
        candidates = self.reverse_index.get(current_lex, [])
        if not candidates:
            return []
        
        options = []
        
        for lex_name, idx in candidates:
            entry = self.lexicons[lex_name][idx]
            
            # Simulate with this candidate prepended
            test_steps = [(lex_name, idx)]
            for step in reversed(self.state.pre_path):
                test_steps.append((step["lexicon"], step["entry_idx"]))
            if self.state.root["lexicon"] != DET_SYNTH_ROOT_LEXICON:
                test_steps.append((self.state.root["lexicon"], self.state.root["entry_idx"]))
            for step in self.state.post_path:
                test_steps.append((step["lexicon"], step["entry_idx"]))
            
            ok, reasons, _ = self._simulate_path(test_steps)
            
            options.append({
                "lexicon": lex_name,
                "entry_idx": idx,
                "surface": clean_surface(entry.surface_form),
                "tags": entry.tags,
                "gloss": entry.comment or "",
                "is_allowed": ok,
                "block_reasons": reasons if not ok else [],
            })
        
        return options
    
    def add_pre_morpheme(self, lexicon: str, entry_idx: int) -> tuple[bool, list[str]]:
        """
        Add a pre-root (prefix) morpheme.
        
        Args:
            lexicon: Lexicon name
            entry_idx: Entry index
        
        Returns:
            (success, error messages)
        """
        # Validate
        entries = self.lexicons.get(lexicon, [])
        if entry_idx < 0 or entry_idx >= len(entries):
            return False, [f"Invalid entry {lexicon}[{entry_idx}]"]
        
        # Check if allowed
        entry = entries[entry_idx]
        test_steps = [(lexicon, entry_idx)]
        for step in reversed(self.state.pre_path):
            test_steps.append((step["lexicon"], step["entry_idx"]))
        if self.state.root["lexicon"] != DET_SYNTH_ROOT_LEXICON:
            test_steps.append((self.state.root["lexicon"], self.state.root["entry_idx"]))
        for step in self.state.post_path:
            test_steps.append((step["lexicon"], step["entry_idx"]))
        
        ok, reasons, _ = self._simulate_path(test_steps)
        if not ok:
            return False, reasons
        
        # Add to path (prepend - closest to root first)
        self.state.pre_path.append({"lexicon": lexicon, "entry_idx": entry_idx})
        return True, []
    
    # ---------- Undo ----------
    
    def undo_last(self, side: str = "post") -> bool:
        """
        Undo the last morpheme addition.
        
        Args:
            side: "pre" or "post"
        
        Returns:
            True if something was undone
        """
        if side == "pre":
            if self.state.pre_path:
                self.state.pre_path.pop()
                return True
        else:
            if self.state.post_path:
                self.state.post_path.pop()
                return True
        return False
    
    # ---------- Word Generation ----------
    
    def _render_surface_piece(self, s: str) -> str:
        """Render one surface piece for display."""
        if not s or s in {"0", "#"}:
            return ""
        out = clean_surface(s)
        out = re.sub(r"\s+", " ", out).strip()
        return out
    
    def get_current_word(self, generate_gloss: bool = False) -> dict:
        """
        Get the current word being built.
        
        Args:
            generate_gloss: Whether to generate AI gloss (requires LLM)
        
        Returns:
            Dict with keys:
            - surface_form: The generated word
            - tag_line: Morphological tags
            - morphemes: List of morpheme info dicts
            - en_gloss: English gloss (if generate_gloss=True and LLM available)
            - es_gloss: Spanish gloss (if generate_gloss=True and LLM available)
            - is_complete: Whether word building is complete
        """
        surface_parts = []
        tag_chunks = []
        morphemes = []
        
        # Pre-path (reversed to get correct order)
        for step in reversed(self.state.pre_path):
            entry = self.lexicons[step["lexicon"]][step["entry_idx"]]
            piece = self._render_surface_piece(entry.surface_form)
            if piece:
                surface_parts.append(piece)
            if entry.tags:
                tag_chunks.append("".join(entry.tags))
            morphemes.append({
                "position": "pre",
                "lexicon": step["lexicon"],
                "surface": piece,
                "tags": entry.tags,
            })
        
        # Root
        if self.state.root:
            if self.state.root["lexicon"] != DET_SYNTH_ROOT_LEXICON:
                entry = self.lexicons[self.state.root["lexicon"]][self.state.root["entry_idx"]]
                piece = self._render_surface_piece(entry.surface_form)
                
                # Handle plural infix
                if "PL" in (entry.surface_form or "") and self.state.plural_infix:
                    surface_parts.append(self.state.plural_infix)
                
                if piece:
                    surface_parts.append(piece)
                
                root_tags = entry.tags if entry.tags else [entry.lex_form] if entry.lex_form else []
                root_tags = [clean_flags(t).strip() for t in root_tags if clean_flags(t).strip()]
                if root_tags:
                    tag_chunks.append("".join(root_tags))
                
                morphemes.append({
                    "position": "root",
                    "lexicon": self.state.root["lexicon"],
                    "surface": piece,
                    "tags": root_tags,
                    "gloss": entry.comment or "",
                })
        
        # Post-path
        for step in self.state.post_path:
            entry = self.lexicons[step["lexicon"]][step["entry_idx"]]
            surf = entry.surface_form or ""
            
            # Handle plural infix
            if "PL" in surf and self.state.plural_infix:
                surface_parts.append(self.state.plural_infix)
            
            piece = self._render_surface_piece(surf)
            if piece:
                surface_parts.append(piece)
            if entry.tags:
                tag_chunks.append("".join(entry.tags))
            
            morphemes.append({
                "position": "post",
                "lexicon": step["lexicon"],
                "surface": piece,
                "tags": entry.tags,
            })
        
        # Generate surface form
        word = "".join(surface_parts)
        word = apply_phonology(word)
        word = word.replace("_", " ")
        word = re.sub(r"\s+", " ", word).strip()
        
        tag_line = " ".join(tag_chunks)
        
        # Check completeness
        post_lex = self.get_current_post_lexicon()
        is_complete = not post_lex or post_lex not in self.lexicons or not self.lexicons[post_lex]
        
        result = {
            "surface_form": word,
            "tag_line": tag_line,
            "morphemes": morphemes,
            "is_complete": is_complete,
            "en_gloss": None,
            "es_gloss": None,
        }
        
        # Generate AI gloss if requested
        if generate_gloss and _HAS_LLM and tag_line:
            gloss_result = generate_wordbuilder_gloss(tag_line)
            if gloss_result:
                result["en_gloss"] = gloss_result.get("en_gloss")
                result["es_gloss"] = gloss_result.get("es_gloss")
        
        return result
    
    def set_plural_infix(self, infix: str) -> None:
        """Set the plural infix (e.g., "ak", "ka", "ke")."""
        self.state.plural_infix = infix
    
    # ---------- State Serialization ----------
    
    def get_state(self) -> dict:
        """Get the current builder state as a serializable dict."""
        return {
            "root": self.state.root,
            "pre_path": self.state.pre_path,
            "post_path": self.state.post_path,
            "feature_seed": self.state.feature_seed,
            "tag_requirements": self.state.tag_requirements,
            "plural_infix": self.state.plural_infix,
        }
    
    def set_state(self, state_dict: dict) -> None:
        """Restore builder state from a dict."""
        self.state.root = state_dict.get("root")
        self.state.pre_path = state_dict.get("pre_path", [])
        self.state.post_path = state_dict.get("post_path", [])
        self.state.feature_seed = state_dict.get("feature_seed", {})
        self.state.tag_requirements = state_dict.get("tag_requirements", {})
        self.state.plural_infix = state_dict.get("plural_infix", "")
    
    # ---------- Convenience Methods for Agents ----------
    
    def describe_options(self, side: str = "post", max_options: int = 10) -> str:
        """
        Get a human-readable description of available options.
        
        Useful for LLM agents to understand current choices.
        
        Args:
            side: "pre" or "post"
            max_options: Maximum number of options to show
        
        Returns:
            Formatted string describing options
        """
        if side == "pre":
            options = self.get_pre_options()
            direction = "prefix"
        else:
            options = self.get_post_options()
            direction = "suffix"
        
        allowed = [o for o in options if o["is_allowed"]]
        
        if not allowed:
            return f"No {direction} options available."
        
        lines = [f"Available {direction} options ({len(allowed)} total):"]
        for i, opt in enumerate(allowed[:max_options]):
            tags = " ".join(opt["tags"]) if opt["tags"] else "(no tags)"
            surface = opt["surface"] or "(no surface)"
            gloss = opt["gloss"] or ""
            lines.append(f"  {i}: {surface} {tags} {gloss}")
        
        if len(allowed) > max_options:
            lines.append(f"  ... and {len(allowed) - max_options} more")
        
        return "\n".join(lines)
    
    def describe_current_word(self) -> str:
        """
        Get a human-readable description of the current word.
        
        Useful for LLM agents to understand current state.
        """
        result = self.get_current_word()
        
        lines = ["Current word:"]
        lines.append(f"  Surface: {result['surface_form'] or '(empty)'}")
        lines.append(f"  Tags: {result['tag_line'] or '(none)'}")
        lines.append(f"  Complete: {'Yes' if result['is_complete'] else 'No'}")
        
        if result['morphemes']:
            lines.append("  Morphemes:")
            for m in result['morphemes']:
                pos = m['position']
                surf = m['surface'] or "(empty)"
                tags = " ".join(m['tags']) if m['tags'] else ""
                lines.append(f"    [{pos}] {surf} {tags}")
        
        return "\n".join(lines)


# ---------- Convenience Functions ----------

def build_word(
    root_query: str,
    pos: str = "Verb",
    template: Optional[str] = None,
    post_morpheme_indices: Optional[list[int]] = None,
    lexc_path: Path = DEFAULT_LEXC_PATH,
) -> dict:
    """
    Convenience function to build a word in one call.
    
    Args:
        root_query: Search query for root
        pos: Part of speech
        template: Optional template ("matrix_verb", "nonmatrix_verb", "noun", "determiner")
        post_morpheme_indices: List of indices to select for post-root morphemes
        lexc_path: Path to grammar file
    
    Returns:
        Word result dict from WordBuilder.get_current_word()
    """
    wb = WordBuilder(lexc_path)
    
    if template:
        wb.set_template(template)
    
    # Find and set root
    roots = wb.search_roots(root_query, pos=pos)
    if not roots:
        return {"error": f"No roots found for query '{root_query}'"}
    
    wb.set_root(roots[0]["lexicon"], roots[0]["entry_idx"])
    
    # Add post morphemes
    if post_morpheme_indices:
        for idx in post_morpheme_indices:
            options = wb.get_post_options()
            allowed = [o for o in options if o["is_allowed"]]
            if idx < len(allowed):
                opt = allowed[idx]
                wb.add_post_morpheme(opt["lexicon"], opt["entry_idx"])
    
    return wb.get_current_word()
