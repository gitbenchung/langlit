"""PDF + plain-text exports for the Corpus Viewer.

`build_corpus_pdf` renders the same IGT HTML the page shows, plus the IGT
stylesheet, into a standalone PDF via WeasyPrint. WeasyPrint is an optional
runtime dep — if its system libraries (Cairo, Pango) are unavailable,
`build_corpus_pdf` raises `PdfExportUnavailable`, and callers should fall
back to the browser's print-to-PDF.
"""

from __future__ import annotations

import html as _html
from pathlib import Path
from typing import Any, Iterable

try:
    from config import LANGUAGE_NAME, GLOSS_LANGUAGE, LINGUISTIC_FONT_FAMILY
except Exception:
    LANGUAGE_NAME = "Corpus"
    GLOSS_LANGUAGE = "English"
    LINGUISTIC_FONT_FAMILY = "'Charis SIL', 'Doulos SIL', Georgia, serif"

from ui.corpus_igt import render_utterance_igt


_CSS_PATH = Path(__file__).resolve().parent.parent / "style" / "igt.css"


class PdfExportUnavailable(RuntimeError):
    """Raised when WeasyPrint isn't importable on this machine."""


def _load_css() -> str:
    try:
        css = _CSS_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""
    return css.replace("{{FONT}}", LINGUISTIC_FONT_FAMILY)


def _build_html_document(text_title: str, utterances: Iterable[Any]) -> str:
    body_parts = [
        render_utterance_igt(u, anchor_id=f"utt-{i}", sentence_number=i + 1)
        for i, u in enumerate(utterances)
    ]
    body = "".join(body_parts) or '<div class="igt-empty">No utterances.</div>'
    css = _load_css()
    title = _html.escape(f"{LANGUAGE_NAME} — {text_title}")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
@page {{ size: letter; margin: 0.75in; }}
body {{ font-family: {LINGUISTIC_FONT_FAMILY}; }}
h1 {{ font-size: 18pt; margin-bottom: 4pt; }}
.subtitle {{ font-size: 10pt; color: #666; margin-bottom: 18pt; }}
{css}
</style>
</head>
<body>
<h1>{title}</h1>
<div class="subtitle">Glossed in {_html.escape(GLOSS_LANGUAGE)}.</div>
{body}
</body>
</html>"""


def build_corpus_pdf(text_title: str, utterances: list[Any]) -> bytes:
    """Render `utterances` as a PDF. Raises `PdfExportUnavailable` on import error."""
    try:
        from weasyprint import HTML  # type: ignore
    except Exception as e:
        raise PdfExportUnavailable(str(e)) from e
    html_doc = _build_html_document(text_title, utterances)
    return HTML(string=html_doc).write_pdf()


def build_corpus_txt(text_title: str, utterances: list[Any]) -> str:
    """Render utterances as a simple three-line plain-text IGT format."""
    from ui.corpus_igt import utterance_to_igt_parts

    out: list[str] = [f"{LANGUAGE_NAME} — {text_title}", "=" * 60, ""]
    for i, u in enumerate(utterances, start=1):
        words, glosses, translation = utterance_to_igt_parts(u)
        widths = [max(len(w), len(g)) for w, g in zip(words, glosses)]
        word_line = " ".join(w.ljust(width) for w, width in zip(words, widths))
        gloss_line = " ".join(g.ljust(width) for g, width in zip(glosses, widths))
        out.append(f"#{i:>4}  {word_line}")
        out.append(f"       {gloss_line}")
        if translation:
            out.append(f"       — {translation}")
        out.append("")
    return "\n".join(out)
