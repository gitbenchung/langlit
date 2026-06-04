# pages/03_Analyze_Text.py

import streamlit as st
import annotated_text
from pathlib import Path
import re
import os
import json
import pandas as pd
import textwrap

from util import remove_diacritics, replace_vowels_with_macrons, remove_punctuation
from models.linguistic import Stanza, Analysis, Interpretation, Annotation, Morph
from engine.fst import get_fst_engine, analyze_stanza as fst_analyze_stanza
engine = get_fst_engine()
from engine.transliteration import get_transliterator as get_shared_transliterator
from engine.llm.helpers import (
    generate_ai_translation,
    DEFAULT_TRANSLATION_MODEL,
)

# Import export utilities for bookmark/export functionality
from ui.export_utils import (
    render_bookmark_button,
    render_bookmark_queue_sidebar,
    BookmarkedWord,
    add_to_bookmark_queue,
    get_bookmark_queue,
    # Note: build_pdf_from_latex is defined locally in this file
)
from ui.styles import inject_style

try:
    from config import LANGUAGE_NAME, FST_SCRIPT_PATH, EXAMPLE_WORDS
except ImportError:
    LANGUAGE_NAME = "Unknown Language"
    FST_SCRIPT_PATH = Path("./fst/grammar.xfscript")
    EXAMPLE_WORDS = []

st.set_page_config(page_title="Morphological Analyzer", page_icon="🧪", layout="wide")

FST_SCRIPT = str(FST_SCRIPT_PATH)

# Get transliterator from shared module
translit_manual = get_shared_transliterator()

# Custom CSS for better visual hierarchy
inject_style("style_analyzer.css")

# OpenAI translation is now in llm_helpers.py
# Transliterator is now in transliteration.py

@st.cache_resource
def get_transliterator():
    """Return the shared transliterator (cached)."""
    return translit_manual

@st.cache_resource
def init_fst(script_path: str = FST_SCRIPT) -> bool:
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


# ---------------------------
# Helpers
# ---------------------------

def preprocess(text: str, do_lower=True, do_punct=True, do_macrons=True, do_diacritics=True) -> str:
    """Mimic your corpus normalization pipeline (configurable)."""
    s = text or ""
    if do_lower:
        s = s.lower()
    if do_punct:
        s = remove_punctuation(s)
    # Your normalized() in Corpus uses both macrons + diacritics removal
    # Keep same order you use elsewhere:
    if do_macrons:
        s = replace_vowels_with_macrons(s)
    if do_diacritics:
        s = remove_diacritics(s)
    return s.strip()

def build_stanza_from_input(user_text: str, **pp_flags) -> Stanza:
    """Create a Stanza from user input after preprocessing and FST analysis."""
    norm = preprocess(user_text, **pp_flags)
    # If later you need transliteration (like in your corpus build), do it here:
    translit_manual = get_transliterator()
    if translit_manual is not None:
        norm = translit_manual.transliterate(norm)
    # Run FST analysis to populate analyses on the Stanza
    return fst_analyze_stanza(norm)

def _analysis_titles(stz: Stanza):
    titles = []
    for a in getattr(stz, "analyses", []) or []:
        label = " ".join(getattr(a, "observed_span", []) or []) or f"{a.start}-{a.end}"
        titles.append(label)
    return titles

def _init_or_clamp_focus(stz, key="adhoc__analysis_focus_idx"):
    n = len(getattr(stz, "analyses", []) or [])
    v = st.session_state.get(key, 0)
    if not isinstance(v, int): v = 0
    if n == 0: v = 0
    elif v < 0 or v >= n: v = 0
    st.session_state[key] = v
    return v

def set_gold_for_annotation(analysis, annotation):
    """Clear gold on this analysis, then mark `annotation` as gold."""
    for ann in getattr(analysis, "annotations", []) or []:
        try:
            ann.labels.pop("gold", None)
        except Exception:
            if hasattr(ann, "delete_label"):
                try:
                    ann.delete_label("gold")
                except Exception:
                    pass
    annotation.set_label("gold", 1)
    st.session_state["unsaved_changes"] = True

def set_annotation(annotation, label=None, input_annot=None, gold=False):
    if gold:
        # Clear any prior gold on this analysis before setting (typical “one gold per analysis”)
        parent_ann_list = getattr(st.session_state.get("adhoc__live_analysis"), "annotations", []) or []
        for ann in parent_ann_list:
            try:
                ann.labels.pop("gold", None)
            except Exception:
                if hasattr(ann, "delete_label"):
                    try:
                        ann.delete_label("gold")
                    except Exception:
                        pass
        annotation.set_label("gold", 1)
    else:
        annotation.set_label(label, input_annot)

def remove_annotation(annotation):
    try:
        annotation.delete_label("gold")
    except Exception:
        annotation.labels.pop("gold", None)

def _igt_lines(stz: Stanza):
    tokens = (getattr(stz, "normalized_surface", "") or "").split()
    morph_line = ["???" for _ in tokens]
    meaning_line = ["???" for _ in tokens]

    def _find_unbalanced(tokens):
        bad = []
        for t in tokens:
            if "[" in t and "]" not in t:
                bad.append(t)
        return bad

    problem_tokens = _find_unbalanced(meaning_line)
    if problem_tokens:
        st.caption(f"⚠️ Unbalanced bracket tokens (from source): {', '.join(problem_tokens[:5])}...")

    for analysis in (getattr(stz, "analyses", []) or []):
        # find the first GOLD annotation for this analysis
        gold_ann = next(
            (ann for ann in (analysis.annotations or []) if (ann.labels or {}).get("gold")),
            None
        )
        if not gold_ann:
            continue

        interp = getattr(gold_ann, "interpretation", None)
        if not interp:
            continue

        constituents = getattr(interp, "constituents", []) or []
        span_len = max(0, (analysis.end or 0) - (analysis.start or 0))

        # align each constituent to its token in the span
        for j in range(min(span_len, len(constituents))):
            idx = (analysis.start or 0) + j
            if 0 <= idx < len(tokens) and morph_line[idx] == "???":
                c = constituents[j]
                morph_line[idx]   = getattr(c, "morphologics", None) or "???"
                meaning_line[idx] = getattr(c, "meaning", None) or "???"

    return tokens, morph_line, meaning_line

# ---------------------------
# Sidebar: Settings & Help
# ---------------------------
with st.sidebar:
    st.header("🧪 Morphological Analyzer")
    
    # User role selection for tips
    from ui.shared import render_role_tips
    render_role_tips("analyzer", key_prefix="playground_user_role")
    
    st.markdown("---")
    st.subheader("⚙️ Preprocessing")
    do_lower = st.checkbox("Lowercase", True, help="Convert input to lowercase")
    do_punct = st.checkbox("Remove punctuation", True, help="Strip punctuation marks")
    do_macr  = st.checkbox("Replace vowels with macrons", True, help="Apply macron normalization")
    do_diac  = st.checkbox("Remove diacritics", True, help="Remove accent marks and diacritics")

    st.markdown("---")
    st.subheader("🤖 AI Features")
    enable_ai_translation = st.checkbox(
        "Enable AI Translation", 
        value=False,
        help="Use OpenAI to generate translations based on the morphological analysis"
    )
    if enable_ai_translation:
        ai_target_lang = st.selectbox(
            "Target language",
            ["Spanish", "English"],
            index=0,
            help="Language to translate into"
        )
    else:
        ai_target_lang = "Spanish"
    
    st.markdown("---")
    st.caption("💡 The FST analyzer processes your input and returns possible morphological analyses.")

# ---------------------------
# Main UI
# ---------------------------
st.title("🧪 Morphological Analyzer")
st.caption(f"Analyze {LANGUAGE_NAME} text and explore morphological structure interactively")

# Quick workflow guide (collapsible)
with st.expander("📋 How to use this page", expanded=False):
    st.markdown(f"""
    <div class='tip-box'>
    <div class='workflow-step'><span class='step-number'>1</span> <strong>Enter text</strong> — Type or paste {LANGUAGE_NAME} text in the input box</div>
    <div class='workflow-step'><span class='step-number'>2</span> <strong>Analyze</strong> — Click the Analyze button to process with the FST</div>
    <div class='workflow-step'><span class='step-number'>3</span> <strong>Review spans</strong> — Each recognized span shows possible analyses</div>
    <div class='workflow-step'><span class='step-number'>4</span> <strong>Mark gold</strong> — Click "Set gold" on the correct interpretation</div>
    <div class='workflow-step'><span class='step-number'>5</span> <strong>Export</strong> — Download the IGT as LaTeX or PDF</div>
    </div>
    """, unsafe_allow_html=True)

# Check if we already have an analysis
stz = st.session_state.get("adhoc__stanza")
raw = st.session_state.get("adhoc__raw_text", "")

# Render the bookmark queue in sidebar (after the main sidebar content)
render_bookmark_queue_sidebar()

# Track button clicks
analyze_clicked = False
clear_clicked = False

# ============================================================
# VIEW MODE: Show input OR results (not both)
# ============================================================

if not stz:
    # ----- INPUT MODE: Show the search/input interface -----
    input_col1, input_col2 = st.columns([4, 1])

    with input_col1:
        st.subheader("📝 Input Text")
        user_text = st.text_area(
            f"Enter text in {LANGUAGE_NAME}",
            value="",
            placeholder=f"Type a word or phrase to analyze…\nExamples:\n• Single word: {EXAMPLE_WORDS[0]}\n• Phrase: {EXAMPLE_WORDS[1] if len(EXAMPLE_WORDS) > 1 else EXAMPLE_WORDS[0]}",
            height=120,
            label_visibility="collapsed"
        )

    with input_col2:
        st.markdown("##### Actions")
        analyze_clicked = st.button("🔍 Analyze", use_container_width=True, type="primary")
        
        # Quick examples dropdown
        st.caption("Quick example:")
        example = st.selectbox(
            "Try example",
            ["(select)"] + EXAMPLE_WORDS,
            key="quick_example",
            label_visibility="collapsed"
        )
        if example != "(select)" and st.button("Load", use_container_width=True):
            st.session_state["adhoc__load_example"] = example
            st.rerun()

    if "adhoc__prefill_text" in st.session_state:
        user_text = st.session_state.pop("adhoc__prefill_text")
        analyze_clicked = bool(st.session_state.pop("adhoc__prefill_run", False))

    # Handle loading example
    if "adhoc__load_example" in st.session_state:
        user_text = st.session_state.pop("adhoc__load_example")
        analyze_clicked = True

    # Build stanza if Analyze clicked
    if analyze_clicked:
        if not user_text.strip():
            st.warning("⚠️ Please enter some text to analyze.")
        else:
            with st.spinner("🔄 Analyzing with FST..."):
                st.session_state["adhoc__stanza"] = build_stanza_from_input(
                    user_text,
                    do_lower=do_lower, do_punct=do_punct, do_macrons=do_macr, do_diacritics=do_diac,
                )
            st.session_state["adhoc__raw_text"] = user_text
            st.session_state.pop("adhoc__ai_translation", None)
            st.session_state["adhoc__analysis_focus_idx"] = 0
            st.toast("✅ Analysis complete!")
            st.rerun()  # Rerun to switch to results view

    # Show helpful info for new users
    st.markdown("---")
    st.info("👆 Enter text above and click **Analyze** to see morphological analyses.")
    
    with st.expander("ℹ️ About this tool"):
        st.markdown(f"""
        **The Morphological Analyzer** lets you analyze any {LANGUAGE_NAME} text using a 
        Finite State Transducer (FST). The analyzer will:
        
        - **Tokenize** the input into spans
        - **Generate** possible morphological analyses for each span
        - **Display** interpretations with morpheme breakdowns and meanings
        
        You can then **mark the correct ("gold") interpretation** for each span, 
        which builds an Interlinear Glossed Text (IGT) that can be exported.
        """)
    st.stop()

# ============================================================
# RESULTS MODE: Show the analysis results (stz exists)
# ============================================================

# ---------------------------
# IGT Display Section (top of results - replaces input box)
# ---------------------------

# IGT-style lines (gold-only; ??? if no gold)
tokens, morph_line, meaning_line = _igt_lines(stz)

ZW = re.compile(r'[\u200B-\u200D\u2060]')  # zero-width space, joiners, word-joiner

def _clean(s: str) -> str:
    if not s:
        return ""
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    return ZW.sub("", s)

LATEX_SPECIALS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}

def _latex_escape(s: str) -> str:
    if not s:
        return ""
    # Remove zero-width characters and other invisible Unicode
    out = ZW.sub("", s)
    # Normalize newlines and remove them (single cell shouldn't have newlines)
    out = out.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    for ch, repl in LATEX_SPECIALS.items():
        out = out.replace(ch, repl)
    return out

def build_igt_latex_document(
    tokens,
    morphs,
    glosses,
    title=None,
    translation=None,
) -> str:
    """
    Build a minimal standalone LaTeX document with a 3-line IGT:
    surface / morph / gloss, aligned by columns.
    Optionally includes a centered free translation below.
    """
    n = min(len(tokens), len(morphs), len(glosses))
    if n == 0:
        n = len(tokens)
        morphs = morphs + [""] * (len(tokens) - len(morphs))
        glosses = glosses + [""] * (len(tokens) - len(glosses))

    col_spec = " ".join(["l"] * n)

    def row(cells):
        esc = [_latex_escape(c) for c in cells[:n]]
        return " & ".join(esc) + r" \\\relax"

    rows = "\n".join(
        [
            row(tokens),
            row(morphs),
            row(glosses),
        ]
    )

    title_line = ""
    if title:
        title_line = _latex_escape(title) + "\n\n"

    # Build the translation line (centered, in quotes)
    translation_block = ""
    if translation and translation.strip():
        escaped_trans = _latex_escape(translation.strip())
        translation_block = r"""
`__TRANSLATION__'
""".replace("__TRANSLATION__", escaped_trans)

    template = r"""
    \documentclass[12pt]{article}
    \usepackage[margin=1in]{geometry}
    \usepackage[T1]{fontenc}
    \usepackage[utf8]{inputenc}
    \usepackage{tipa}
    \usepackage{array}

    \begin{document}
    \thispagestyle{empty}

    __TITLE__

    \bigskip

    \begin{center}
    \begin{tabular}{__COLSPEC__}
    __ROWS__
    \end{tabular}
    __TRANSLATION__
    \end{center}

    \end{document}
    """

    doc = textwrap.dedent(template).strip()
    doc = doc.replace("__TITLE__", title_line)
    doc = doc.replace("__COLSPEC__", col_spec)
    doc = doc.replace("__ROWS__", rows)
    doc = doc.replace("__TRANSLATION__", translation_block)

    return doc

def build_pdf_from_latex(latex_src: str) -> bytes | None:
    """
    Try to run pdflatex in a temp dir and return the PDF bytes.
    If pdflatex is missing or fails, return None, but also surface debug info.
    """
    try:
        import tempfile
        import subprocess
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            tex_path = tmpdir_path / "igt_export.tex"
            pdf_path = tmpdir_path / "igt_export.pdf"
            tex_path.write_text(latex_src, encoding="utf-8")

            proc = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", tex_path.name],
                cwd=tmpdir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            if pdf_path.exists():
                return pdf_path.read_bytes()
            else:
                # Surface pdflatex output for debugging
                out = proc.stdout.decode("utf-8", errors="replace") if proc.stdout else ""
                err = proc.stderr.decode("utf-8", errors="replace") if proc.stderr else ""
                st.error("pdflatex did not produce a PDF.")
                if out:
                    st.write("pdflatex stdout:")
                    st.code(out)
                if err:
                    st.write("pdflatex stderr:")
                    st.code(err)
                return None
    except FileNotFoundError as e:
        st.error("pdflatex executable not found. Please install TeX Live/MacTeX.")
        st.exception(e)
        return None
    except Exception as e:
        st.error("Unexpected error while running pdflatex.")
        st.exception(e)
        return None

# Show IGT lines with nice formatting
token_str   = _clean(" ".join(tokens))
morph_str   = _clean(" ".join(morph_line))
meaning_str = _clean(" ".join(meaning_line))

# Check if we have any gold annotations
has_gold = not all(m == "???" for m in morph_line)

# Header row with title and New Analysis button
header_col1, header_col2 = st.columns([4, 1])

with header_col1:
    st.subheader("📋 Interlinear Gloss (IGT)")
    st.caption(f"Analyzing: `{raw}` • Normalized: `{stz.normalized_surface}`")

with header_col2:
    if st.button("🔄 New Analysis", use_container_width=True, type="secondary"):
        st.session_state.pop("adhoc__stanza", None)
        st.session_state.pop("adhoc__raw_text", None)
        st.session_state.pop("adhoc__analysis_focus_idx", None)
        st.session_state.pop("adhoc__ai_translation", None)
        st.rerun()

if has_gold:
    # Nice HTML display for IGT
    st.markdown(f"""
    <div class='igt-container'>
        <div class='igt-row'>
            <span class='igt-label'>Surface:</span>
            <span class='igt-content surface-form'>{token_str}</span>
        </div>
        <div class='igt-row'>
            <span class='igt-label'>Morphs:</span>
            <span class='igt-content morph-line'>{morph_str}</span>
        </div>
        <div class='igt-row'>
            <span class='igt-label'>Gloss:</span>
            <span class='igt-content meaning-line'>{meaning_str}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    st.info("👇 Mark some analyses as **gold** below to build the IGT lines.")
    st.markdown(f"```\n{token_str}\n(no morphological analysis selected yet)\n```")

# ---------------------------
# Translation Section
# ---------------------------
st.markdown("##### 🌐 Translation")

trans_col1, trans_col2 = st.columns([3, 1])

with trans_col1:
    # Get any existing AI translation
    ai_translation = st.session_state.get("adhoc__ai_translation", "")
    
    translation_input = st.text_input(
        "Free translation",
        value=ai_translation,
        placeholder="Enter a free translation (or use AI to generate one from the linguistic gloss (only))…",
        help="This will appear as a centered translation line below the gloss in the LaTeX/PDF output.",
        key="translation_input"
    )

with trans_col2:
    st.markdown("&nbsp;")  # Spacing
    if enable_ai_translation:
        if st.button("🤖 AI Translate", use_container_width=True, 
                     help=f"Generate {ai_target_lang} translation using AI"):
            if has_gold:
                with st.spinner(f"Generating {ai_target_lang} translation..."):
                    ai_result = generate_ai_translation(
                        meaning_line=meaning_str,
                        target_lang=ai_target_lang
                    )
                    if ai_result:
                        st.session_state["adhoc__ai_translation"] = ai_result
                        st.toast(f"✅ {ai_target_lang} translation generated!")
                        st.rerun()
            else:
                st.warning("Mark some analyses as gold first to generate a translation.")
    else:
        st.caption("Enable AI in sidebar")

# Show AI translation if available and different from input
if ai_translation and ai_translation != translation_input:
    st.caption(f"💡 AI suggested: *{ai_translation}*")

# ---------------------------
# Export Section
# ---------------------------
st.markdown("##### 📤 Export IGT")

# Use the manual translation if provided, otherwise AI translation
final_translation = translation_input or ai_translation

# --- LaTeX export for the current IGT (gold-only) ---
latex_src = build_igt_latex_document(
    tokens=tokens,
    morphs=morph_line,
    glosses=meaning_line,
    title=f"{LANGUAGE_NAME} IGT (input: {raw})",
    translation=final_translation,
)

export_cols = st.columns([1, 1, 1, 2])

with export_cols[0]:
    st.download_button(
        "⬇️ LaTeX (.tex)",
        data=latex_src.encode("utf-8"),
        file_name="igt_export.tex",
        mime="text/x-tex",
        help="Standalone LaTeX file with a 3-line IGT tabular.",
        use_container_width=True
    )

with export_cols[1]:
    pdf_bytes = build_pdf_from_latex(latex_src)
    if pdf_bytes:
        st.download_button(
            "⬇️ PDF",
            data=pdf_bytes,
            file_name="igt_export.pdf",
            mime="application/pdf",
            help="Requires pdflatex to be installed on the server.",
            use_container_width=True
        )
    else:
        st.button("📄 PDF (unavailable)", disabled=True, use_container_width=True,
                  help="pdflatex not found - install TeX Live/MacTeX")

with export_cols[2]:
    # Bookmark button for adding to export queue
    if has_gold:
        render_bookmark_button(
            word=token_str,
            tags=morph_str,
            gloss_en=meaning_str,
            gloss_es="",
            source="analyzer",
            morphs=morph_line,
            meanings=meaning_line,
            key=f"analyzer_bookmark_{raw}",
        )
    else:
        st.button("🔖 Bookmark", disabled=True, use_container_width=True,
                  help="Mark analyses as gold first")

with export_cols[3]:
    # Plain text copy option
    plain_igt = f"{token_str}\n{morph_str}\n{meaning_str}"
    if final_translation:
        plain_igt += f"\n'{final_translation}'"
    st.code(plain_igt, language=None)

st.markdown("---")

# Compact stats row
n_analyses = len(getattr(stz, "analyses", []) or [])
n_gold = sum(1 for a in (stz.analyses or []) 
             for ann in (a.annotations or []) 
             if (ann.labels or {}).get("gold"))
st.caption(f"📊 {n_analyses} span(s) found | {n_gold} gold annotation(s) set")

# Token coverage visualization
st.markdown("##### Token Coverage")
highlight_tokens_list = []
added = set()
for index, token in enumerate(stz.normalized_surface.split()):
    indicator = False
    for analysis in (stz.analyses or []):
        if index in range(analysis.start, analysis.end) and index not in added:
            for i in range(analysis.start, analysis.end):
                added.add(i)
            indicator = True
            highlight_tokens_list.append((" ".join(analysis.observed_span), "✅ analyzed"))
            break
    if not indicator and index not in added:
        highlight_tokens_list.append((token, "❓ unknown"))
        highlight_tokens_list.append(" ")

annotated_text.annotated_text(highlight_tokens_list)

# ---------------------------
# Analysis Selection Section (MOVED UP - primary user action)
# ---------------------------
st.markdown("---")
st.subheader("🔍 Select Interpretations")

# How many analyses did we get?
n_analyses_count = len(getattr(stz, "analyses", []) or [])

# Guard: stop here if there are none
if n_analyses_count == 0:
    st.warning("**No analyses found.** Try adjusting preprocessing options or different text.")
    st.stop()

st.caption(f"Found **{n_analyses_count}** span(s). Click **Set gold** on the correct interpretation for each.")

# Analyses shown in tabs (one per span)
tab_titles = _analysis_titles(stz)

# Add status indicators to tab titles
def _tab_title_with_status(analysis, title):
    has_gold_inner = any((ann.labels or {}).get("gold") for ann in (analysis.annotations or []))
    return f"✅ {title}" if has_gold_inner else f"❓ {title}"

tab_titles_with_status = [_tab_title_with_status(stz.analyses[i], t) for i, t in enumerate(tab_titles)]
analysis_tabs = st.tabs(tab_titles_with_status)

for analysis_id, tab in enumerate(analysis_tabs):
    with tab:
        analysis = stz.analyses[analysis_id]
        span_text = ' '.join(analysis.observed_span)
        n_interps = len(analysis.annotations or [])
        
        # Compact header
        st.markdown(f"**`{span_text}`** • {n_interps} interpretation(s)")
        
        if not analysis.annotations:
            st.info("No interpretations for this span.")
            continue
        
        # Grid of interpretations - more compact
        n_cols = min(3, len(analysis.annotations))
        cols = st.columns(n_cols)

        for annot_i, annotation in enumerate(analysis.annotations):
            c_idx = annot_i % n_cols
            with cols[c_idx]:
                is_gold = bool((annotation.labels or {}).get("gold"))
                
                # Card styling - use streamlit native components for reliability
                if is_gold:
                    st.success(f"⭐ **GOLD**\n\n**{annotation.interpretation.morphologics}**\n\n*{annotation.interpretation.meaning}*")
                else:
                    st.info(f"**{annotation.interpretation.morphologics}**\n\n*{annotation.interpretation.meaning}*")

                btn_cols = st.columns(2)
                with btn_cols[0]:
                    if not is_gold:
                        st.button("✅ Set gold", key=f"adhoc_setgold_{analysis_id}_{annot_i}",
                                  on_click=set_gold_for_annotation, args=(analysis, annotation),
                                  use_container_width=True, type="primary")
                with btn_cols[1]:
                    if is_gold:
                        st.button("❌ Clear", key=f"adhoc_cleargold_{analysis_id}_{annot_i}",
                                  on_click=lambda a=annotation: remove_annotation(a),
                                  use_container_width=True)

                with st.expander("🏷️ Labels", expanded=False):
                    t1, t2 = st.columns(2)
                    with t1:
                        lbl = st.text_input("Label", key=f"adhoc_lbl_{analysis_id}_{annot_i}")
                    with t2:
                        val = st.text_input("Value", key=f"adhoc_val_{analysis_id}_{annot_i}")
                    st.button("Add", key=f"adhoc_freelabel_{analysis_id}_{annot_i}",
                              on_click=lambda a=annotation, l=lbl, v=val: set_annotation(a, l, v, False))
                    if annotation.labels:
                        st.caption(f"Labels: {annotation.labels}")
