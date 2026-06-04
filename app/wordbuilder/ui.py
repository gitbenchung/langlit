"""
Wordbuilder UI Helpers Module

Contains UI-related utilities for the Wordbuilder Streamlit page:
- Color palette and HTML generation for morpheme highlighting
- Surface rendering helpers
- Debug logging utilities
"""

from __future__ import annotations
import re
import json
import logging
from typing import Optional, Any
import streamlit as st

# ------------------------------------------------------------------
# LOGGING SETUP
# ------------------------------------------------------------------

# Configure logging for detailed debugging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
wb_logger = logging.getLogger("wordbuilder")
wb_logger.setLevel(logging.DEBUG)


def wb_log(category: str, message: str, data: dict = None):
    """Log a word builder event with optional structured data.
    
    Categories:
        - MORPHEME: Morpheme selection/processing
        - SURFACE: Surface form extraction/rendering
        - FST: FST/phonology processing
        - TAGS: Tag extraction and glossing
        - COLOR: Color assignment for display
        - BUILD: Overall word building steps
        - FLAG: Flag diacritic operations
    """
    ss = st.session_state
    
    # Store in session state for UI display
    ss.setdefault("wb_debug_log", [])
    log_entry = {
        "category": category,
        "message": message,
        "data": data or {}
    }
    ss["wb_debug_log"].append(log_entry)
    
    # Also log to Python logger for console output
    if data:
        wb_logger.debug(f"[{category}] {message} | {json.dumps(data, ensure_ascii=False, default=str)}")
    else:
        wb_logger.debug(f"[{category}] {message}")


def wb_log_clear():
    """Clear the debug log for a fresh build cycle."""
    st.session_state["wb_debug_log"] = []


# ------------------------------------------------------------------
# COLOR PALETTE
# ------------------------------------------------------------------

# CSS classes for morpheme coloring
MORPH_COLOR_CSS = """
<style>
/* Color coding for morpheme-gloss alignment */
.morph-color-0 { color: #FFD700; }  /* Gold */
.morph-color-1 { color: #98FB98; }  /* Pale Green */
.morph-color-2 { color: #87CEEB; }  /* Sky Blue */
.morph-color-3 { color: #DDA0DD; }  /* Plum */
.morph-color-4 { color: #F0E68C; }  /* Khaki */
.morph-color-5 { color: #E6E6FA; }  /* Lavender */
.morph-color-6 { color: #FFDAB9; }  /* Peach */
.morph-color-7 { color: #B0E0E6; }  /* Powder Blue */
.morph-color-8 { color: #FFB6C1; }  /* Light Pink */
.morph-color-9 { color: #90EE90; }  /* Light Green */

/* Tag tooltip styling */
.tag-with-tooltip {
    cursor: help;
    border-bottom: 1px dotted currentColor;
    position: relative;
}
.tag-with-tooltip:hover {
    opacity: 0.85;
}
</style>
"""

# Color names for reference
MORPH_COLORS = [
    "#FFD700",  # Gold
    "#98FB98",  # Pale Green
    "#87CEEB",  # Sky Blue
    "#DDA0DD",  # Plum
    "#F0E68C",  # Khaki
    "#E6E6FA",  # Lavender
    "#FFDAB9",  # Peach
    "#B0E0E6",  # Powder Blue
    "#FFB6C1",  # Light Pink
    "#90EE90",  # Light Green
]


def get_color_class(color_idx: int) -> str:
    """Get the CSS class for a morpheme color index."""
    return f"morph-color-{color_idx % 10}"


def get_color_hex(color_idx: int) -> str:
    """Get the hex color for a morpheme color index."""
    return MORPH_COLORS[color_idx % 10]


def wrap_in_color_span(text: str, color_idx: int) -> str:
    """Wrap text in a colored span element."""
    color_class = get_color_class(color_idx)
    return f'<span class="{color_class}">{text}</span>'


# ------------------------------------------------------------------
# SURFACE RENDERING
# ------------------------------------------------------------------

# Tokens that should *not* surface in the displayed word
try:
    from config import SPECIALS_PHON, SPECIALS_INFIX
except ImportError:
    SPECIALS_PHON: set[str] = {"BC", "BV", "AC", "AV", "AP"}
    SPECIALS_INFIX: set[str] = {"PL", "ST"}

# Regex for flag tokens
FLAG_TOKEN_RE = re.compile(r"@[^@]+@")


def clean_flags(text: str) -> str:
    """Remove all flag diacritics from text."""
    return FLAG_TOKEN_RE.sub("", text)


def clean_surface(text: str) -> str:
    """Clean a surface form: remove flags, remove lexc markers | and +."""
    if not text:
        return ""
    out = clean_flags(text)
    out = out.replace("|", "").replace("+", "")
    return out


def clean_surface_for_display(text: str) -> str:
    """Clean for display: remove flags, | and +, and render _ as space."""
    if not text:
        return ""
    out = clean_flags(text)
    out = out.replace("|", "").replace("+", "")
    out = out.replace("_", " ")
    return out.strip()


def format_surface_for_label(text: str) -> str:
    """Format surface for display in option labels.
    
    Remove flags, preserve underscores (shown as visible underscores),
    strip 0 and # which mean empty surface.
    """
    if not text or text in {"0", "#"}:
        return "(no surface)"
    out = clean_flags(text)
    out = out.replace("|", "").replace("+", "")
    # Remove special tokens
    for tok in sorted(SPECIALS_PHON | SPECIALS_INFIX, key=len, reverse=True):
        out = out.replace(f"{{{tok}}}", "")
        out = out.replace(tok, "")
    out = out.strip()
    if not out or out in {"0", "#"}:
        return "(no surface)"
    return out


def render_surface_piece_with_boundaries(s: str) -> tuple[str, bool, bool]:
    """Render one RHS surface piece for display, also returning boundary info.

    Returns:
        (rendered_piece, starts_boundary, ends_boundary)
        
    This is needed because the boundary markers (_) are removed during rendering,
    but we need to know if they were present for word grouping.
    
    NOTE: The returned piece PRESERVES underscores for FST processing.
    Underscores are converted to spaces later when displaying the final word.
    """
    if not s or s in {"0", "#"}:
        return ("", False, False)

    out = clean_surface(s)
    # Remove special tokens like {PL}, {ST}, {BC}, {BV}, {AC}, {AV}, {AP}
    for tok in sorted(SPECIALS_PHON | SPECIALS_INFIX, key=len, reverse=True):
        out = out.replace(f"{{{tok}}}", "")  # Remove braced form like {PL}
        out = out.replace(tok, "")  # Remove bare form like PL
    out = re.sub(r"\s+", " ", out).strip()
    
    # Detect boundaries - the _ at start/end indicates word boundaries
    starts_boundary = out.startswith("_")
    ends_boundary = out.endswith("_")
    
    # NOTE: We do NOT strip the underscores from the piece.
    # The underscores are needed for FST processing (they become spaces later).
    # We only detect them here so we know where word boundaries are for tag grouping.
    
    return (out, starts_boundary, ends_boundary)


def render_surface_piece(s: str) -> str:
    """Render one RHS surface piece for display.

    Rules:
    - remove lexc markers | and + (via clean_surface)
    - remove special tokens (phon/infix markers) anywhere in the string
    - render '_' as a space
    - treat 0/# as empty
    """
    piece, _, _ = render_surface_piece_with_boundaries(s)
    return piece


# ------------------------------------------------------------------
# NOTE: color_word_part_simple and color_word_part_with_infix have been
# replaced by the wordbuilder.coloring module (build_word_html / colorize).
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# UI COMPONENT CSS
# ------------------------------------------------------------------

WORDBUILDER_CSS = """
<style>
/* Reduce Streamlit's default top padding to maximize working space */
.stMainBlockContainer {
    padding-top: 1rem !important;
}
.block-container {
    padding-top: 1rem !important;
}
/* Make header transparent/minimal */
.stAppHeader {
    background-color: rgba(255, 255, 255, 0.0);
    visibility: hidden;
}
header[data-testid="stHeader"] {
    height: 0 !important;
    min-height: 0 !important;
    visibility: hidden;
}

/* Word card - prominent display, compact layout */
.wb-word-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 12px;
    padding: 14px 20px;
    margin: 8px 0;
    text-align: center;
    box-shadow: 0 3px 12px rgba(102, 126, 234, 0.25);
}
.wb-word-form {
    font-size: 2.2em;
    font-weight: bold;
    color: white;
    text-shadow: 0 2px 4px rgba(0,0,0,0.2);
    margin-bottom: 4px;
    font-family: 'Charis SIL', 'Doulos SIL', serif;
}
.wb-word-tags {
    font-size: 1em;
    color: rgba(255,255,255,0.9);
    font-family: 'Consolas', monospace;
    margin-bottom: 4px;
}
.wb-word-gloss {
    font-size: 0.95em;
    color: rgba(255,255,255,0.85);
    font-style: italic;
}

/* Compact inline word preview for Step 3 (when plural UI is showing) */
.wb-word-preview {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 10px;
    padding: 8px 16px;
    margin: 4px 0 12px 0;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    box-shadow: 0 2px 6px rgba(102, 126, 234, 0.2);
}
.wb-preview-label {
    font-size: 0.8em;
    color: rgba(255,255,255,0.7);
    font-weight: 500;
}
.wb-preview-form {
    font-size: 1.4em;
    font-weight: bold;
    color: white;
    font-family: 'Charis SIL', 'Doulos SIL', serif;
    text-shadow: 0 1px 2px rgba(0,0,0,0.2);
}
.wb-preview-tags {
    font-size: 0.85em;
    color: rgba(255,255,255,0.85);
    font-family: 'Consolas', monospace;
}
.wb-preview-gloss {
    font-size: 0.85em;
    color: rgba(255,255,255,0.8);
    font-style: italic;
    margin-left: auto;
}

/* Fix Streamlit container overflow to allow sticky to work */
.stMainBlockContainer, .block-container, [data-testid="stVerticalBlock"] {
    overflow: visible !important;
}

/* Step indicator */
.step-indicator {
    display: flex;
    justify-content: center;
    gap: 8px;
    margin: 16px 0;
}
.step-dot {
    width: 12px;
    height: 12px;
    border-radius: 50%;
    background: #dee2e6;
}
.step-dot.active {
    background: #667eea;
}
.step-dot.complete {
    background: #28a745;
}

/* Category cards */
.category-card {
    background: #f8f9fa;
    border: 2px solid #e9ecef;
    border-radius: 12px;
    padding: 16px;
    margin: 8px 0;
    transition: all 0.2s;
}
.category-card:hover {
    border-color: #667eea;
    box-shadow: 0 2px 12px rgba(102, 126, 234, 0.15);
}
.category-title {
    font-weight: bold;
    color: #495057;
    margin-bottom: 8px;
}

/* Progress path */
.path-display {
    background: #f1f3f5;
    border-radius: 8px;
    padding: 12px;
    margin: 8px 0;
    font-family: 'Consolas', monospace;
    font-size: 0.9em;
}
.path-segment {
    display: inline-block;
    background: white;
    border: 1px solid #dee2e6;
    border-radius: 4px;
    padding: 2px 8px;
    margin: 2px;
}
.path-segment.root {
    background: #667eea;
    color: white;
    border-color: #667eea;
}

/* Tip boxes */
.tip-box {
    background: #e7f3ff;
    border-left: 4px solid #2196F3;
    padding: 12px 16px;
    margin: 10px 0;
    border-radius: 0 8px 8px 0;
}
.tip-box.success {
    background: #d4edda;
    border-left-color: #28a745;
}
.tip-box.warning {
    background: #fff3cd;
    border-left-color: #ffc107;
}
</style>
"""


def inject_css():
    """Inject all required CSS into the Streamlit page."""
    st.markdown(MORPH_COLOR_CSS, unsafe_allow_html=True)
    st.markdown(WORDBUILDER_CSS, unsafe_allow_html=True)
