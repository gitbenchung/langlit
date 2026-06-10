"""
Export Utilities Module

Shared export and bookmark functionality for Analyzer and Wordbuilder pages.
Provides:
- Bookmark queue management (add/remove words)
- LaTeX document generation for single and multiple IGT entries
- PDF generation from LaTeX
"""

from __future__ import annotations
import re
import textwrap
import tempfile
import subprocess
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional
import streamlit as st
import json
from datetime import datetime

try:
    from config import LANGUAGE_NAME, EXPORT_FILENAME_PREFIX
except ImportError:
    LANGUAGE_NAME = "Unknown Language"
    EXPORT_FILENAME_PREFIX = "export"


# ------------------------------------------------------------------
# BOOKMARK DATA STRUCTURES
# ------------------------------------------------------------------

@dataclass
class BookmarkedWord:
    """A bookmarked word for export."""
    word: str                    # The surface form
    tags: str                    # Tag line (e.g., "eat-CAUS-PL")
    gloss_en: str = ""           # English gloss
    gloss_es: str = ""           # Spanish gloss
    source: str = "wordbuilder"  # "analyzer" or "wordbuilder"
    morphs: list[str] = field(default_factory=list)  # Morph segments (surfaces)
    meanings: list[str] = field(default_factory=list)  # Meaning/gloss for each morph
    morph_tags: list[str] = field(default_factory=list)  # Tag for each morph (e.g., "[Caus]")
    timestamp: str = ""          # When bookmarked
    
    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, d: dict) -> "BookmarkedWord":
        # Handle older bookmarks that don't have morph_tags
        if "morph_tags" not in d:
            d["morph_tags"] = []
        return cls(**d)


# ------------------------------------------------------------------
# BOOKMARK QUEUE MANAGEMENT
# ------------------------------------------------------------------

def get_bookmark_queue() -> list[BookmarkedWord]:
    """Get the current bookmark queue from session state."""
    raw_queue = st.session_state.get("export_bookmark_queue", [])
    # Convert dicts back to BookmarkedWord objects
    queue = []
    for item in raw_queue:
        if isinstance(item, BookmarkedWord):
            queue.append(item)
        elif isinstance(item, dict):
            queue.append(BookmarkedWord.from_dict(item))
    return queue


def save_bookmark_queue(queue: list[BookmarkedWord]) -> None:
    """Save the bookmark queue to session state."""
    # Store as dicts for JSON serialization
    st.session_state["export_bookmark_queue"] = [w.to_dict() for w in queue]


def add_to_bookmark_queue(word: BookmarkedWord) -> bool:
    """Add a word to the bookmark queue. Returns True if added, False if duplicate."""
    queue = get_bookmark_queue()
    
    # Check for duplicates (same word and tags)
    for existing in queue:
        if existing.word == word.word and existing.tags == word.tags:
            return False
    
    queue.append(word)
    save_bookmark_queue(queue)
    return True


def remove_from_bookmark_queue(index: int) -> bool:
    """Remove a word from the bookmark queue by index."""
    queue = get_bookmark_queue()
    if 0 <= index < len(queue):
        queue.pop(index)
        save_bookmark_queue(queue)
        return True
    return False


def clear_bookmark_queue() -> None:
    """Clear all bookmarks."""
    st.session_state["export_bookmark_queue"] = []


def move_bookmark_up(index: int) -> bool:
    """Move a bookmark up in the queue."""
    queue = get_bookmark_queue()
    if 0 < index < len(queue):
        queue[index], queue[index - 1] = queue[index - 1], queue[index]
        save_bookmark_queue(queue)
        return True
    return False


def move_bookmark_down(index: int) -> bool:
    """Move a bookmark down in the queue."""
    queue = get_bookmark_queue()
    if 0 <= index < len(queue) - 1:
        queue[index], queue[index + 1] = queue[index + 1], queue[index]
        save_bookmark_queue(queue)
        return True
    return False


# ------------------------------------------------------------------
# LATEX HELPERS
# ------------------------------------------------------------------

def _latex_escape(s: str) -> str:
    """Escape special LaTeX characters."""
    if not s:
        return ""
    # Order matters: escape backslash first
    replacements = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
        ("[", r"{[}"),  # Brackets can cause issues in tabular/optional args
        ("]", r"{]}"),
        ("<", r"\textless{}"),
        (">", r"\textgreater{}"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    return s


def _clean_for_latex(text: str) -> str:
    """Clean text for LaTeX output."""
    if not text:
        return ""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return _latex_escape(text)


# ------------------------------------------------------------------
# SINGLE WORD LATEX GENERATION
# ------------------------------------------------------------------

def build_single_word_latex(
    word: str,
    tags: str,
    gloss_en: str = "",
    gloss_es: str = "",
    morphs: list[str] = None,
    meanings: list[str] = None,
    title: str = None,
) -> str:
    """Build LaTeX for a single word (from Wordbuilder or Analyzer).
    
    For Wordbuilder: word + tags + glosses
    For Analyzer: morphs/meanings as IGT rows
    """
    morphs = morphs or []
    meanings = meanings or []
    
    title_line = ""
    if title:
        title_line = _latex_escape(title) + r"\\" + "\n"
    
    # Build the gloss line
    gloss_parts = []
    if gloss_en:
        gloss_parts.append(f"EN: {gloss_en}")
    if gloss_es:
        gloss_parts.append(f"ES: {gloss_es}")
    gloss_line = " / ".join(gloss_parts) if gloss_parts else ""
    
    # If we have morphs/meanings (analyzer-style), build a tabular IGT
    if morphs and meanings:
        n = max(len(morphs), len(meanings))
        morphs = morphs + [""] * (n - len(morphs))
        meanings = meanings + [""] * (n - len(meanings))
        
        col_spec = " ".join(["l"] * n)
        
        def row(cells):
            esc = [_latex_escape(c) for c in cells[:n]]
            return " & ".join(esc) + r" \\"
        
        rows = "\n".join([
            row([word] + [""] * (n - 1)),  # Word spans conceptually
            row(morphs),
            row(meanings),
        ])
        
        content = f"""
\\begin{{tabular}}{{{col_spec}}}
{rows}
\\end{{tabular}}
"""
    else:
        # Wordbuilder-style: simple display
        content = f"""
\\textbf{{{_latex_escape(word)}}}

\\textit{{{_latex_escape(tags)}}}

{_latex_escape(gloss_line)}
"""
    
    return content.strip()


# ------------------------------------------------------------------
# MULTI-WORD LATEX DOCUMENT
# ------------------------------------------------------------------

def build_multi_word_latex_document(
    words: list[BookmarkedWord],
    title: str = None,
    include_timestamps: bool = False,
) -> str:
    """Build a complete LaTeX document with multiple bookmarked words.

    For words with morpheme data (morphs/morph_tags/meanings), produces
    aligned IGT-style output with morphemes in separate columns.
    """
    if title is None:
        title = f"{LANGUAGE_NAME} Word Export"

    if not words:
        return ""
    
    def _is_valid_value(val: str) -> bool:
        """Check if a value is valid (not garbage like 'tr>tr')."""
        if not val or val == "-":
            return True  # Empty or placeholder is fine
        # Filter out values that look like internal markers or garbage
        invalid_patterns = ["tr>tr", ">>", "<<", "???"]
        for pattern in invalid_patterns:
            if pattern in val:
                return False
        return True
    
    def _clean_value(val: str) -> str:
        """Clean a value, removing garbage."""
        if not _is_valid_value(val):
            return ""
        return val
    
    # Build entries
    entries = []
    for i, w in enumerate(words, 1):
        entry_parts = []
        
        # Word number and form - centered
        entry_parts.append(f"\\begin{{center}}\\textbf{{{i}. {_latex_escape(w.word)}}}\\end{{center}}")
        
        # Check if we have morpheme-level data for IGT-style display
        has_morpheme_data = w.morphs and (w.morph_tags or w.meanings)
        
        if has_morpheme_data:
            # IGT-style: aligned columns for morphs, tags, meanings
            n = len(w.morphs)
            morphs = [_clean_value(m) for m in w.morphs]
            tags = [_clean_value(t) for t in ((w.morph_tags or []) + [""] * (n - len(w.morph_tags or [])))]
            meanings = [_clean_value(m) for m in ((w.meanings or []) + [""] * (n - len(w.meanings or [])))]
            
            col_spec = " ".join(["l"] * n)
            
            def igt_row(cells):
                esc = [_latex_escape(c) for c in cells[:n]]
                return " & ".join(esc) + r" \\[0.3em]"  # Add vertical spacing between rows
            
            # Build 3-line IGT: morphs, tags, meanings
            igt_lines = []
            igt_lines.append(igt_row(morphs))      # Line 1: surface morphemes
            igt_lines.append(igt_row(tags))        # Line 2: grammatical tags
            if any(meanings):
                igt_lines.append(igt_row(meanings))  # Line 3: meanings/glosses
            
            # Centered IGT table
            entry_parts.append(f"""
\\begin{{center}}
\\begin{{tabular}}{{{col_spec}}}
{chr(10).join(igt_lines)}
\\end{{tabular}}
\\end{{center}}
""")
        else:
            # Fallback: simple tag line display - centered
            if w.tags:
                entry_parts.append(f"\\begin{{center}}\\textit{{{_latex_escape(w.tags)}}}\\end{{center}}")
        
        # Glosses (sentence-level translation) - centered below IGT, no EN/ES prefix
        translations = []
        if w.gloss_en:
            translations.append(f"`{_latex_escape(w.gloss_en)}'")
        if w.gloss_es:
            translations.append(f"`{_latex_escape(w.gloss_es)}'")
        
        if translations:
            # Each translation on its own centered line
            for trans in translations:
                entry_parts.append(f"\\begin{{center}}\\textit{{{trans}}}\\end{{center}}")
        
        # Timestamp (optional) - centered
        if include_timestamps and w.timestamp:
            try:
                dt = datetime.fromisoformat(w.timestamp)
                ts_str = dt.strftime("%Y-%m-%d %H:%M")
                entry_parts.append(f"\\begin{{center}}{{\\small\\textit{{Added: {ts_str}}}}}\\end{{center}}")
            except (ValueError, TypeError):
                pass  # unparseable timestamp: omit it from the export
        
        # Source indicator
        source_label = "Wordbuilder" if w.source == "wordbuilder" else "Analyzer"
        # entry_parts.append(f"\\\\{{\\footnotesize[{source_label}]}}")
        
        entries.append("\n".join(entry_parts))
    
    # Join entries with spacing
    entries_tex = "\n\n\\bigskip\n\n".join(entries)
    
    template = r"""
\documentclass[12pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{array}

\begin{document}
\thispagestyle{empty}

\begin{center}
{\Large\textbf{__TITLE__}}
\end{center}

\bigskip

__ENTRIES__

\end{document}
"""
    
    doc = textwrap.dedent(template).strip()
    doc = doc.replace("__TITLE__", _latex_escape(title))
    doc = doc.replace("__ENTRIES__", entries_tex)
    
    return doc


# ------------------------------------------------------------------
# PDF GENERATION
# ------------------------------------------------------------------

# Common pdflatex paths on different systems
PDFLATEX_PATHS = [
    "/Library/TeX/texbin/pdflatex",  # macOS TeX Live / MacTeX
    "/usr/local/texlive/2025/bin/universal-darwin/pdflatex",  # TeX Live 2025 macOS
    "/usr/local/texlive/2024/bin/universal-darwin/pdflatex",  # TeX Live 2024 macOS
    "/usr/bin/pdflatex",  # Linux system install (Streamlit Cloud, Ubuntu)
    "/usr/local/bin/pdflatex",  # Homebrew or local install
    "pdflatex",  # Fallback to PATH lookup
]


def _find_pdflatex() -> str | None:
    """Find the pdflatex executable."""
    import shutil
    
    for path in PDFLATEX_PATHS:
        if path == "pdflatex":
            # Check if it's in PATH
            found = shutil.which("pdflatex")
            if found:
                return found
        elif Path(path).exists():
            return path
    return None


def build_pdf_from_latex(latex_src: str) -> bytes | None:
    """
    Run pdflatex in a temp dir and return the PDF bytes.
    Returns None if pdflatex is missing or fails.
    """
    pdflatex_cmd = _find_pdflatex()
    if not pdflatex_cmd:
        return None
    
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            tex_path = tmpdir_path / "export.tex"
            pdf_path = tmpdir_path / "export.pdf"
            tex_path.write_text(latex_src, encoding="utf-8")

            # Ensure TeX bin is in PATH for any child processes pdflatex might spawn
            env = dict(subprocess.os.environ)
            tex_bin_dir = str(Path(pdflatex_cmd).parent)
            if tex_bin_dir not in env.get("PATH", ""):
                env["PATH"] = tex_bin_dir + ":" + env.get("PATH", "")

            proc = subprocess.run(
                [pdflatex_cmd, "-interaction=nonstopmode", tex_path.name],
                cwd=tmpdir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                check=False,
            )
            if pdf_path.exists():
                return pdf_path.read_bytes()
            else:
                return None
    except FileNotFoundError:
        return None
    except Exception:
        return None


# ------------------------------------------------------------------
# UTTERANCE-LEVEL IGT EXPORT
# ------------------------------------------------------------------

def build_utterance_igt_text(
    surface: str,
    tokens: list[str],
    morph_line: list[str],
    meaning_line: list[str],
    gloss: str = "",
) -> str:
    """Build a plain-text Leipzig-style IGT block for an utterance.

    Output format::

        Japamâlcûita san má mameyâjatam am é?
        ja+pa+malkuita  san  ma  mamey+a+jat+yam  a+m  e
        [NM][S.2Sg]+[a]+confess  [FUT]  [O.S.2]  [PAST][Inter][M][S.2Sg]+[a]+be_able+[PAST]  [Prox]+[O.S.2]  [Inter]
        'No te pudiste confessar?'
    """
    morph_strs = []
    gloss_strs = []
    for m, g in zip(morph_line, meaning_line):
        morph_strs.append(m.replace(" ", ""))
        gloss_strs.append(g.replace(" ", ""))

    # Compute per-column width for aligned display
    widths = []
    for t, m, g in zip(tokens, morph_strs, gloss_strs):
        widths.append(max(len(t), len(m), len(g)))

    def _pad_row(items):
        return "  ".join(it.ljust(w) for it, w in zip(items, widths)).rstrip()

    lines = [
        surface,
        _pad_row(morph_strs),
        _pad_row(gloss_strs),
    ]
    if gloss:
        lines.append(f"\u2018{gloss}\u2019")
    return "\n".join(lines) + "\n"


def build_utterance_igt_latex(
    surface: str,
    tokens: list[str],
    morph_line: list[str],
    meaning_line: list[str],
    gloss: str = "",
    utterance_id: int | None = None,
) -> str:
    r"""Build a LaTeX document with a Leipzig-style gloss using ``gb4e`` + ``\gll``.

    Produces a complete document that can be compiled with pdflatex.
    """
    morph_strs = []
    gloss_strs = []
    for m, g in zip(morph_line, meaning_line):
        morph_strs.append(m.replace(" ", ""))
        gloss_strs.append(g.replace(" ", ""))

    esc_surface = _latex_escape(surface)
    esc_morph = "  ".join(_latex_escape(m) for m in morph_strs)
    esc_gloss = "  ".join(_latex_escape(g) for g in gloss_strs)
    esc_translation = _latex_escape(gloss) if gloss else ""

    label = f"ex:u{utterance_id}" if utterance_id is not None else "ex:utt"

    # Build the gb4e exe block
    exe_body = textwrap.dedent(f"""\
        \\ex\\label{{{label}}}
        \\gll {esc_morph} \\\\
             {esc_gloss} \\\\
        \\glt \\textit{{{esc_surface}}}""")

    if esc_translation:
        exe_body += f"\n        \\trans `{esc_translation}'"

    doc = textwrap.dedent(f"""\
        \\documentclass[12pt]{{article}}
        \\usepackage[margin=1in]{{geometry}}
        \\usepackage[T1]{{fontenc}}
        \\usepackage[utf8]{{inputenc}}
        \\usepackage{{gb4e}}

        \\begin{{document}}
        \\thispagestyle{{empty}}

        \\begin{{exe}}
        {exe_body}
        \\end{{exe}}

        \\end{{document}}
    """)
    return doc


# ------------------------------------------------------------------
# UI COMPONENTS
# ------------------------------------------------------------------

def render_bookmark_button(
    word: str,
    tags: str,
    gloss_en: str = "",
    gloss_es: str = "",
    source: str = "wordbuilder",
    morphs: list[str] = None,
    morph_tags: list[str] = None,
    meanings: list[str] = None,
    key: str = "bookmark_btn",
) -> bool:
    """Render a bookmark button. Returns True if clicked and added."""
    
    # Check if already bookmarked
    queue = get_bookmark_queue()
    is_bookmarked = any(w.word == word and w.tags == tags for w in queue)
    
    if is_bookmarked:
        if st.button("🔖 Bookmarked", key=key, type="secondary", disabled=True,
                     help="Already in export queue"):
            return False
    else:
        if st.button("🔖 Bookmark", key=key, type="secondary",
                     help="Add to export queue"):
            new_word = BookmarkedWord(
                word=word,
                tags=tags,
                gloss_en=gloss_en,
                gloss_es=gloss_es,
                source=source,
                morphs=morphs or [],
                morph_tags=morph_tags or [],
                meanings=meanings or [],
            )
            if add_to_bookmark_queue(new_word):
                st.session_state["_bookmark_toast"] = f"✅ Added '{word}' to export queue!"
                st.rerun()
                return True
            else:
                st.toast("Already bookmarked", icon="ℹ️")
    return False


def render_bookmark_queue_sidebar() -> None:
    if "_bookmark_toast" in st.session_state:
        st.toast(st.session_state.pop("_bookmark_toast"))
    """Render the bookmark queue in the sidebar."""
    queue = get_bookmark_queue()
    
    with st.sidebar:
        st.markdown("---")
        st.markdown("### 📚 Export Queue")
        
        if not queue:
            st.caption("No words bookmarked yet.")
            st.caption("Use 🔖 Bookmark to add words.")
            return
        
        st.caption(f"{len(queue)} word(s) in queue")
        
        # List bookmarked words
        for i, w in enumerate(queue):
            col1, col2, col3 = st.columns([3, 1, 1])
            with col1:
                src_icon = "🧱" if w.source == "wordbuilder" else "🔬"
                st.markdown(f"{src_icon} **{w.word}**")
            with col2:
                if st.button("⬆️", key=f"bm_up_{i}", help="Move up"):
                    move_bookmark_up(i)
                    st.rerun()
            with col3:
                if st.button("🗑️", key=f"bm_del_{i}", help="Remove"):
                    remove_from_bookmark_queue(i)
                    st.rerun()
        
        st.markdown("---")
        
        # Export buttons
        if queue:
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
            
            if st.button("🗑️ Clear All", use_container_width=True):
                clear_bookmark_queue()
                st.rerun()


def render_export_section_inline(
    word: str,
    tags: str,
    gloss_en: str = "",
    gloss_es: str = "",
    source: str = "wordbuilder",
) -> None:
    """Render an inline export section for a single word."""
    
    st.markdown("##### 📤 Export")
    
    # Build single-word LaTeX
    latex_content = build_single_word_latex(
        word=word,
        tags=tags,
        gloss_en=gloss_en,
        gloss_es=gloss_es,
        title=f"{LANGUAGE_NAME}: {word}",
    )
    
    # Wrap in document
    full_latex = f"""
\\documentclass[12pt]{{article}}
\\usepackage[margin=1in]{{geometry}}
\\usepackage[T1]{{fontenc}}
\\usepackage[utf8]{{inputenc}}

\\begin{{document}}
\\thispagestyle{{empty}}

\\begin{{center}}
{latex_content}
\\end{{center}}

\\end{{document}}
"""
    
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        st.download_button(
            "⬇️ LaTeX",
            data=full_latex.encode("utf-8"),
            file_name=f"{word}_export.tex",
            mime="text/x-tex",
            use_container_width=True,
        )
    
    with col2:
        pdf_bytes = build_pdf_from_latex(full_latex)
        if pdf_bytes:
            st.download_button(
                "⬇️ PDF",
                data=pdf_bytes,
                file_name=f"{word}_export.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        else:
            st.button("📄 PDF", disabled=True, use_container_width=True,
                      help="pdflatex not available")
    
    with col3:
        # Bookmark button
        render_bookmark_button(
            word=word,
            tags=tags,
            gloss_en=gloss_en,
            gloss_es=gloss_es,
            source=source,
            key=f"export_bookmark_{word}_{tags}",
        )


# ------------------------------------------------------------------
# CLAIMS EXPORT
# ------------------------------------------------------------------

def extract_gold_igt_from_utterance(utterance):
    """Extract gold-labeled IGT data from an Utterance's stanza.

    Returns a list of dicts, each with keys:
        span   – the observed surface span text
        morphs – list of morpheme surface forms
        meanings – list of morpheme meanings
    """
    results = []
    stz = getattr(utterance, "stanza", None)
    if not stz:
        return results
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
            morphs = []
            meanings = []
            try:
                for const in interp.constituents:
                    for morph in const.morphemes:
                        morphs.append(getattr(morph, "morphologics", "") or "")
                        meanings.append(getattr(morph, "meaning", "") or "")
            except Exception:
                pass
            if morphs:
                results.append({
                    "span": span_text,
                    "morphs": morphs,
                    "meanings": meanings,
                })
    return results


def _build_evidence_latex_block(evidence, corpus_data=None):
    """Build a LaTeX fragment for a single Evidence item."""
    type_labels = {"supports": "Supporting", "contradicts": "Contradicting", "neutral": "Neutral"}
    type_label = type_labels.get(evidence.evidence_type, "Evidence")

    parts = []
    parts.append(
        f"\\subsubsection*{{{_latex_escape(type_label)} Evidence "
        f"--- Utterance \\#{evidence.utterance_id}}}"
    )

    if evidence.note:
        parts.append(f"\\textit{{{_clean_for_latex(evidence.note)}}}")

    added_date = evidence.added_at[:10] if evidence.added_at else "---"
    parts.append(
        f"{{\\small Added by {_latex_escape(evidence.added_by)} "
        f"on {_latex_escape(added_date)}}}"
    )
    parts.append("")

    # Try to get gold IGT from the corpus
    gold_igt = []
    if corpus_data is not None:
        try:
            uid = evidence.utterance_id
            if 0 <= uid < len(corpus_data):
                utterance = corpus_data[uid]
                gold_igt = extract_gold_igt_from_utterance(utterance)
        except Exception:
            pass

    if gold_igt:
        for igt in gold_igt:
            n = len(igt["morphs"])
            if n == 0:
                continue
            col_spec = " ".join(["l"] * n)
            morph_row = " & ".join(_latex_escape(m) for m in igt["morphs"]) + r" \\[0.3em]"
            meaning_row = " & ".join(_latex_escape(m) for m in igt["meanings"]) + r" \\"
            parts.append("\\begin{center}")
            parts.append(f"\\begin{{tabular}}{{{col_spec}}}")
            parts.append(morph_row)
            parts.append(meaning_row)
            parts.append("\\end{tabular}")
            parts.append("\\end{center}")
    else:
        # Fallback: cached surface + gloss previews
        surface = evidence.surface_preview or "(no surface)"
        gloss = evidence.gloss_preview or "(no gloss)"
        parts.append(f"\\noindent\\textbf{{{_clean_for_latex(surface)}}}")
        parts.append("")
        parts.append(f"\\textit{{``{_clean_for_latex(gloss)}''}}")

    parts.append("")
    parts.append("\\medskip")
    return "\n".join(parts)


def _build_claim_body(claim, corpus_data=None):
    """Build the LaTeX body (no document wrapper) for a single Claim."""

    def _fmt_dt(iso_str):
        if not iso_str:
            return "---"
        try:
            return iso_str[:19].replace("T", " ")
        except Exception:
            return iso_str

    parts = []
    parts.append(f"\\section*{{{_clean_for_latex(claim.title)}}}")
    parts.append("")

    # Metadata description list
    parts.append("\\begin{description}")
    parts.append(f"  \\item[Status] {_latex_escape(claim.status.capitalize())}")
    parts.append(f"  \\item[Category] {_latex_escape(claim.category.capitalize())}")
    if getattr(claim, "subcategory", None):
        parts.append(f"  \\item[Subcategory] {_latex_escape(claim.subcategory)}")
    if getattr(claim, "tags", None):
        parts.append(f"  \\item[Tags] {_latex_escape(', '.join(claim.tags))}")
    parts.append(
        f"  \\item[Created] by {_latex_escape(claim.created_by)} "
        f"on {_latex_escape(_fmt_dt(claim.created_at))}"
    )
    parts.append(
        f"  \\item[Modified] by {_latex_escape(claim.modified_by)} "
        f"on {_latex_escape(_fmt_dt(claim.modified_at))}"
    )
    parts.append("\\end{description}")
    parts.append("")

    # Description
    parts.append("\\subsection*{Description}")
    parts.append(_clean_for_latex(claim.description))
    parts.append("")

    # Notes
    if getattr(claim, "notes", None):
        parts.append("\\subsection*{Notes}")
        parts.append(_clean_for_latex(claim.notes))
        parts.append("")

    # Evidence
    evidence = getattr(claim, "evidence", []) or []
    if evidence:
        parts.append(f"\\subsection*{{Evidence ({len(evidence)} items)}}")
        parts.append("")
        for ev in evidence:
            parts.append(_build_evidence_latex_block(ev, corpus_data))
            parts.append("")

    return "\n".join(parts)


def build_claim_latex_document(claim, corpus_data=None):
    """Build a complete LaTeX document for a single Claim."""
    body = _build_claim_body(claim, corpus_data)
    return textwrap.dedent(f"""\
        \\documentclass[12pt]{{article}}
        \\usepackage[margin=1in]{{geometry}}
        \\usepackage[T1]{{fontenc}}
        \\usepackage[utf8]{{inputenc}}
        \\usepackage{{array}}

        \\begin{{document}}

        {body}

        \\end{{document}}
    """)


def build_multi_claim_latex_document(claims, corpus_data=None, title="Claims Export"):
    """Build a complete LaTeX document for multiple Claims, separated by page breaks."""
    if not claims:
        return ""

    claim_bodies = []
    for claim in claims:
        claim_bodies.append(_build_claim_body(claim, corpus_data))

    entries = "\n\n\\newpage\n\n".join(claim_bodies)

    return textwrap.dedent(f"""\
        \\documentclass[12pt]{{article}}
        \\usepackage[margin=1in]{{geometry}}
        \\usepackage[T1]{{fontenc}}
        \\usepackage[utf8]{{inputenc}}
        \\usepackage{{array}}

        \\begin{{document}}

        \\begin{{center}}
        {{\\Large\\textbf{{{_latex_escape(title)}}}}}
        \\end{{center}}

        \\bigskip

        {entries}

        \\end{{document}}
    """)
