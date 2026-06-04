"""Corpus Viewer — read-only browse of a language pack's texts as IGT.

Renders a whole text on one page with word-over-gloss columns and a
translation per sentence. Supports multiple texts per language via
`metadata["text_id"]` + the `texts:` block in `language.yaml`; when no
texts are configured (or no utterances are tagged), falls back to a
single implicit text containing every utterance.
"""

from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components

from corpus_loader import load_corpus  # side-effect-free; won't render Discovery's UI
from ui.corpus_igt import inject_igt_css, render_utterance_igt
from ui.igt_pdf import build_corpus_txt

try:
    from config import (
        LANGUAGE_NAME,
        GLOSS_LANGUAGE,
        TEXTS,
        EXPORT_FILENAME_PREFIX,
    )
except ImportError:
    LANGUAGE_NAME = "Corpus"
    GLOSS_LANGUAGE = "English"
    TEXTS = []
    EXPORT_FILENAME_PREFIX = "export"


CORPUS_VIEWER_FLAT_LIMIT = 500


st.set_page_config(
    page_title=f"{LANGUAGE_NAME} — Corpus",
    page_icon="📖",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Data plumbing
# ---------------------------------------------------------------------------


def _resolve_texts(corpus_data: list) -> list[dict]:
    """Return the list of text entries to expose in the selector.

    Strategy:
      1. If `TEXTS` is configured, keep entries that have at least one
         matching utterance (so a half-configured pack doesn't show empty
         tabs).
      2. Otherwise, group by `metadata["text_id"]` if any utterance has one.
      3. Otherwise, return a single implicit "all" entry.
    """
    has_text_id = any(
        (getattr(u, "metadata", {}) or {}).get("text_id") for u in corpus_data
    )

    if TEXTS and has_text_id:
        configured_ids = {t["id"] for t in TEXTS}
        present_ids = {
            (getattr(u, "metadata", {}) or {}).get("text_id") for u in corpus_data
        }
        return [t for t in TEXTS if t["id"] in present_ids and t["id"] in configured_ids]

    if has_text_id:
        seen: dict[str, dict] = {}
        for u in corpus_data:
            tid = (getattr(u, "metadata", {}) or {}).get("text_id")
            if tid and tid not in seen:
                seen[tid] = {"id": tid, "title": tid}
        return list(seen.values())

    return [{"id": "__all__", "title": f"{LANGUAGE_NAME} Corpus"}]


def _filter_for_text(corpus_data: list, text_id: str) -> list:
    if text_id == "__all__":
        return list(corpus_data)
    return [
        u
        for u in corpus_data
        if (getattr(u, "metadata", {}) or {}).get("text_id") == text_id
    ]


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

inject_igt_css()

_current_corpus_id = int(st.session_state.get("main__corpus_id", 1) or 1)
corpus = load_corpus(corpus_id=_current_corpus_id)
corpus_data = corpus.data or []

texts = _resolve_texts(corpus_data)

# Sidebar: text selector (hidden if only one entry)
st.sidebar.header(f"{LANGUAGE_NAME} Corpus")
if len(texts) > 1:
    titles = [t["title"] for t in texts]
    chosen_title = st.sidebar.selectbox("Text", titles, key="corpus_text_choice")
    chosen = next(t for t in texts if t["title"] == chosen_title)
else:
    chosen = texts[0]
    st.sidebar.caption(chosen["title"])

# Sidebar: reading controls
show_glosses = st.sidebar.toggle("Show glosses", value=True, key="corpus_show_glosses")
search_needle = st.sidebar.text_input(
    "Search within this text", value="", key="corpus_search"
).strip()


utterances = _filter_for_text(corpus_data, chosen["id"])

# Empty state
if not utterances:
    st.title(f"{LANGUAGE_NAME} — Corpus")
    st.markdown(
        '<div class="corpus-igt-empty">'
        f"No utterances available for <strong>{chosen['title']}</strong> yet."
        "</div>",
        unsafe_allow_html=True,
    )
    st.stop()


# Apply search filter (keeps original numbering — we just hide non-matches)
def _matches(u, needle: str) -> bool:
    if not needle:
        return True
    n = needle.lower()
    surface = (getattr(u, "surface", "") or "").lower()
    gloss = (getattr(u, "gloss", "") or "").lower()
    translation = ((getattr(u, "metadata", {}) or {}).get("translation") or "").lower()
    return n in surface or n in gloss or n in translation


numbered = list(enumerate(utterances, start=1))
visible = [(i, u) for i, u in numbered if _matches(u, search_needle)]

_target_utt: int | None = None
if "utt" in st.query_params:
    try:
        _target_utt = int(st.query_params["utt"])
    except (TypeError, ValueError):
        _target_utt = None


# Pagination guard: very long texts get a slider window instead of one giant render.
if len(visible) > CORPUS_VIEWER_FLAT_LIMIT:
    st.sidebar.markdown("### View window")
    page_size = CORPUS_VIEWER_FLAT_LIMIT
    max_page = (len(visible) + page_size - 1) // page_size
    default_page = 1
    if _target_utt is not None:
        for pos, (utt_no, _utt) in enumerate(visible):
            if utt_no == _target_utt:
                default_page = (pos // page_size) + 1
                break
    page = st.sidebar.number_input(
        "Page", min_value=1, max_value=max_page, value=default_page, step=1, key="corpus_page"
    )
    start = (page - 1) * page_size
    visible_window = visible[start : start + page_size]
    st.sidebar.caption(f"Showing {start + 1}–{start + len(visible_window)} of {len(visible)}")
else:
    visible_window = visible


# ToC
st.sidebar.markdown("### Contents")
toc_links = " · ".join(
    f'<a href="#utt-{i}">#{i}</a>' for i, _ in visible_window[:300]
)
if len(visible_window) > 300:
    toc_links += f" · …({len(visible_window) - 300} more)"
st.sidebar.markdown(f'<div class="corpus-igt-toc">{toc_links}</div>', unsafe_allow_html=True)


# Main column header
st.title(f"{LANGUAGE_NAME} — Corpus")
st.caption(
    f"{chosen['title']} · {len(utterances)} utterance(s) · "
    f"glossed in {GLOSS_LANGUAGE}"
)
if search_needle:
    st.caption(f"Filter: '{search_needle}' → {len(visible)} match(es)")


# Render the IGT body — wrapped in `igt-gloss-hidden` when the user toggles glosses off.
gloss_class = "" if show_glosses else " igt-gloss-hidden"
body_html_parts = [
    render_utterance_igt(
        u, anchor_id=f"utt-{i}", sentence_number=i, search_needle=search_needle
    )
    for i, u in visible_window
]
body_html = f'<div class="corpus-igt-body{gloss_class}">' + "".join(body_html_parts) + "</div>"
st.markdown(body_html, unsafe_allow_html=True)

if _target_utt is not None:
        components.html(
                f"""
                <script>
                    const target = window.parent.document.getElementById('utt-{_target_utt}');
                    if (target) {{
                        target.scrollIntoView({{behavior: 'instant', block: 'start'}});
                        window.parent.history.replaceState(null, '', '#utt-{_target_utt}');
                    }}
                </script>
                """,
                height=0,
        )


# ---------------------------------------------------------------------------
# Sidebar: export
# ---------------------------------------------------------------------------
st.sidebar.markdown("### Export")

txt_filename = (
    f"{EXPORT_FILENAME_PREFIX or LANGUAGE_NAME.lower()}-{chosen['id']}.txt"
)

st.sidebar.download_button(
    "📄 Plain text",
    data=build_corpus_txt(chosen["title"], utterances),
    file_name=txt_filename,
    mime="text/plain",
    width="stretch",
)

st.sidebar.caption(
    "For a PDF, click the button below to open your browser's print dialog "
    "and choose 'Save as PDF'. Only what's currently on screen is captured — "
    "use the Page selector above if the text is paginated."
)

# Browser print: must live inside the component iframe so the click-handler
# has direct access to `window.top`. Streamlit's own `st.button` is outside
# the iframe, and a post-click `components.html(<script>)` injection is
# unreliable because browsers treat programmatic `print()` calls from a
# freshly-mounted frame as uninitiated by the user.
with st.sidebar:
    components.html(
        """
        <button id="print-btn"
            style="width:100%; padding:0.5rem; border-radius:0.5rem;
                   border:1px solid rgba(49,51,63,0.2);
                   background:rgb(255,255,255); cursor:pointer;
                   font-family:'Source Sans Pro', sans-serif; font-size:14px;">
          🖨️ Print / Save as PDF (browser)
        </button>
        <script>
          document.getElementById('print-btn').addEventListener('click',
            () => { window.top.print(); });
        </script>
        """,
        height=46,
    )

st.sidebar.caption(
    "Shortcut: Cmd-P (macOS) / Ctrl-P (Windows, Linux) also opens the browser dialog."
)
