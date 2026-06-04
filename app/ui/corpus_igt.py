"""Read-only IGT renderer for the Corpus Viewer page."""

from __future__ import annotations

import html as _html
import re as _re
from pathlib import Path
from typing import Any

import streamlit as st

try:
    from config import GLOSS_LANGUAGE, LINGUISTIC_FONT_FAMILY
except Exception:
    GLOSS_LANGUAGE = "English"
    LINGUISTIC_FONT_FAMILY = "'Charis SIL', 'Doulos SIL', Georgia, serif"

_CSS_PATH = Path(__file__).resolve().parent.parent / "style" / "igt.css"
_GAP = "—"


def inject_igt_css() -> None:
    """Inject Corpus Viewer IGT CSS."""
    try:
        css = _CSS_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        return
    st.markdown(
        f"<style>{css.replace('{{FONT}}', LINGUISTIC_FONT_FAMILY)}</style>",
        unsafe_allow_html=True,
    )


def _highlight(text: str, needle: str) -> str:
    escaped = _html.escape(text or "")
    if not needle:
        return escaped
    needle_escaped = _html.escape(needle)
    if not needle_escaped:
        return escaped
    return _re.sub(
        _re.escape(needle_escaped),
        lambda m: f"<mark>{m.group(0)}</mark>",
        escaped,
        flags=_re.IGNORECASE,
    )


def _pick_annotation(analysis: Any) -> Any | None:
    anns = getattr(analysis, "annotations", None) or []
    return (
        next((a for a in anns if (getattr(a, "labels", {}) or {}).get("gold")), None)
        or next((a for a in anns if (getattr(a, "labels", {}) or {}).get("candidate")), None)
        or (anns[0] if anns else None)
    )


def _build_chunks_from_stanza(stz: Any) -> tuple[list[str], list[dict]]:
    if stz is None:
        return [], []
    normalized = getattr(stz, "normalized_surface", None) or getattr(stz, "surface", "") or ""
    normalized = _re.sub(r"([(\[{])\s+", r"\1", normalized)
    normalized = _re.sub(r"\s+([)\]}])", r"\1", normalized)
    tokens = normalized.split()
    if not tokens:
        return [], []

    covered = [False] * len(tokens)
    chunks: list[dict] = []
    analyses = sorted(
        list(getattr(stz, "analyses", None) or []),
        key=lambda a: (a.start if a.start is not None else 0, a.end if a.end is not None else 0),
    )
    for analysis in analyses:
        start = analysis.start if analysis.start is not None else -1
        end = analysis.end if analysis.end is not None else -1
        if start < 0 or end > len(tokens) or start >= end or any(covered[start:end]):
            continue
        ann = _pick_annotation(analysis)
        interp = getattr(ann, "interpretation", None) if ann else None
        if interp is None:
            continue

        span = end - start
        constituents = list(getattr(interp, "constituents", None) or [])
        morph_parts = (getattr(interp, "morphologics", "") or "").split("_")
        gloss_parts = (getattr(interp, "meaning", "") or "").split("_")
        clean_split = len(constituents) == span and len(morph_parts) == span and len(gloss_parts) == span
        if clean_split:
            for offset, const in enumerate(constituents):
                idx = start + offset
                chunks.append({
                    "start": idx,
                    "end": idx + 1,
                    "tokens": [tokens[idx]],
                    "morph": getattr(const, "morphologics", "") or "",
                    "gloss": getattr(const, "meaning", "") or "",
                    "kind": "token",
                })
                covered[idx] = True
        else:
            chunks.append({
                "start": start,
                "end": end,
                "tokens": tokens[start:end],
                "morph": getattr(interp, "morphologics", "") or "",
                "gloss": getattr(interp, "meaning", "") or "",
                "kind": "compound",
            })
            for idx in range(start, end):
                covered[idx] = True

    idx = 0
    while idx < len(tokens):
        if covered[idx]:
            idx += 1
            continue
        end = idx
        while end < len(tokens) and not covered[end]:
            end += 1
        chunks.append({"start": idx, "end": end, "tokens": tokens[idx:end], "morph": "", "gloss": "", "kind": "gap"})
        idx = end
    chunks.sort(key=lambda c: c["start"])
    return tokens, chunks


def _build_chunks_from_wordlevel(utt: Any) -> tuple[list[str], list[dict]]:
    surface_tokens = (getattr(utt, "surface", "") or "").split()
    gloss_tokens = (getattr(utt, "gloss", "") or "").split()
    if not surface_tokens or len(surface_tokens) != len(gloss_tokens) or surface_tokens == gloss_tokens:
        return [], []
    return surface_tokens, [
        {"start": i, "end": i + 1, "tokens": [surface], "morph": "", "gloss": gloss, "kind": "token"}
        for i, (surface, gloss) in enumerate(zip(surface_tokens, gloss_tokens))
    ]


def _build_chunks(utt: Any) -> tuple[list[str], list[dict], str]:
    tokens, chunks = _build_chunks_from_stanza(getattr(utt, "stanza", None))
    if chunks and any(ch.get("kind") != "gap" for ch in chunks):
        return tokens, chunks, "analyses"
    tokens, chunks = _build_chunks_from_wordlevel(utt)
    if chunks:
        return tokens, chunks, "wordlevel"
    return [], [], "none"


def _render_chunks(chunks: list[dict], search_needle: str, *, show_morph: bool) -> str:
    out: list[str] = []
    for ch in chunks:
        tokens = "".join(f'<span class="igt-tok">{_highlight(t, search_needle)}</span>' for t in ch["tokens"])
        morph = ch.get("morph") or ""
        gloss = ch.get("gloss") or ""
        morph_row = ""
        if show_morph:
            morph_row = f'<div class="igt-morph{"" if morph else " igt-gap"}">{_highlight(morph, search_needle) if morph else _GAP}</div>'
        out.append(
            f'<div class="igt-chunk igt-kind-{_html.escape(ch.get("kind", "token"))}">'
            f'<div class="igt-chunk-tokens">{tokens}</div>'
            f'{morph_row}'
            f'<div class="igt-gloss{"" if gloss else " igt-gap"}">{_highlight(gloss, search_needle) if gloss else _GAP}</div>'
            f'</div>'
        )
    return f'<div class="igt-chunks">{"".join(out)}</div>'


def _lang_tag(primary: bool) -> str:
    short = {"english": "en", "spanish": "es", "french": "fr", "german": "de"}
    default = short.get(str(GLOSS_LANGUAGE).strip().lower(), "gl")
    return default if primary else ("en" if default != "en" else "gl")


def render_utterance_igt(utt: Any, *, anchor_id: str | None = None, sentence_number: int | None = None, search_needle: str = "") -> str:
    metadata = getattr(utt, "metadata", {}) or {}
    surface = getattr(utt, "surface", "") or ""
    raw_gloss = getattr(utt, "gloss", "") or ""
    tokens, chunks, mode = _build_chunks(utt)
    meta_translation = metadata.get("translation") or metadata.get("translation_en") or metadata.get("english_translation") or ""
    if mode == "wordlevel":
        primary_translation, secondary_translation = meta_translation, ""
    elif mode == "analyses":
        primary_translation = raw_gloss
        secondary_translation = metadata.get("translation_en") or metadata.get("english_translation") or ""
    else:
        primary_translation = raw_gloss
        secondary_translation = meta_translation if meta_translation != raw_gloss else ""

    anchor_attr = f' id="{_html.escape(anchor_id)}"' if anchor_id else ""
    num_html = f'<span class="igt-num">({sentence_number})</span>' if sentence_number is not None else ""
    parts = [f'<div class="igt-display"{anchor_attr}>']
    parts.append(f'<div class="igt-header">{num_html}<span class="igt-orig">{_highlight(surface, search_needle)}</span></div>')

    line_no = 0
    if tokens:
        show_morph = mode == "analyses"
        tier_count = 3 if show_morph else 2
        labels = "".join(f'<span class="igt-linenum">{line_no + 1 + i}</span>' for i in range(tier_count))
        parts.append(f'<div class="igt-grid-wrap"><div class="igt-tier-labels">{labels}</div>{_render_chunks(chunks, search_needle, show_morph=show_morph)}</div>')
        line_no += tier_count

    for is_primary, translation in ((True, primary_translation), (False, secondary_translation)):
        if translation:
            line_no += 1
            cls = "primary" if is_primary else "secondary"
            parts.append(
                f'<div class="igt-trans igt-trans-{cls}">'
                f'<span class="igt-linenum">{line_no}</span>'
                f'<span class="igt-quote">‘{_highlight(translation, search_needle)}’</span>'
                f'<span class="igt-lang-tag">{_lang_tag(is_primary)}</span>'
                f'</div>'
            )

    if metadata.get("media_url"):
        parts.append(f'<div class="igt-audio"><audio controls preload="none" src="{_html.escape(metadata["media_url"])}"></audio></div>')
    parts.append("</div>")
    return "".join(parts)


def utterance_to_igt_parts(utt: Any) -> tuple[list[str], list[str], str]:
    tokens, chunks, _mode = _build_chunks(utt)
    gloss_line = [""] * len(tokens)
    for ch in chunks:
        for idx in range(ch["start"], ch["end"]):
            if 0 <= idx < len(gloss_line):
                gloss_line[idx] = ch.get("gloss") or ""
    return tokens, gloss_line, getattr(utt, "gloss", "") or ""