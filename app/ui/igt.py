"""
IGT (Interlinear Glossed Text) HTML builder.

Produces a clickable, color-banded morph/gloss table where each cell
delegates clicks to hidden Streamlit buttons via data-aidx / data-tidx
attributes.
"""
from __future__ import annotations

import re
from html import escape as _html_escape
from typing import Optional

ANALYSIS_PALETTE = [
    "#c23b22",  # brick red
    "#3a86a8",  # teal blue
    "#6b8e23",  # olive
    "#d4761c",  # burnt orange
    "#7b2d8e",  # plum
    "#2e8b74",  # sea green
    "#c7553b",  # terracotta
    "#456990",  # slate blue
]


def analysis_color(idx: int) -> str:
    return ANALYSIS_PALETTE[idx % len(ANALYSIS_PALETTE)] if idx >= 0 else "#888"


def _in_gap(tok_i: int, gap: Optional[tuple[int, int]]) -> bool:
    return gap is not None and gap[0] <= tok_i < gap[1]


def _gloss_html(g: str, tag_glossary: dict[str, str]) -> str:
    """Render a gloss string with bracketed features as pill chips with hover titles."""
    if not g or g == "???":
        return g
    parts = re.findall(r'\[[^\]]*\]|[^\[]+', g)
    spans = []
    for p in parts:
        if not p:
            continue
        m = re.match(r'^\[([^\]]+)\]$', p)
        if m:
            tag = m.group(1)
            desc = _html_escape(tag_glossary.get(tag, ""), quote=True)
            title = f' title="{desc}"' if desc else ""
            spans.append(f'<span class="igt-feat"{title}>{p}</span>')
        else:
            spans.append(p)
    return "".join(spans)


def build_igt_html(
    tokens: list[str],
    morph_line: list[str],
    meaning_line: list[str],
    token_analysis_idx: list[int],
    token_status: list[str],
    current_sel: Optional[int],
    current_gap: Optional[tuple[int, int]],
    tag_glossary: dict[str, str],
    token_tips: Optional[dict[int, str]] = None,
) -> str:
    """Build the full IGT HTML table string.

    Args:
        token_tips: pre-computed tooltip text per token index. Falls back to
            a generic "Unanalyzed" tooltip for missing entries.

    Returns an HTML string like ``<div class="igt-unified"><table>...</table></div>``.
    """
    n_tokens = len(tokens)
    if token_tips is None:
        token_tips = {}

    # Pre-compute per-token morpheme splits for + alignment
    tok_sub: list[tuple[list[str], list[str], int]] = []
    for ti in range(n_tokens):
        m, g = morph_line[ti], meaning_line[ti]
        if m == "???" or g == "???":
            tok_sub.append(([m], [g], 1))
        else:
            mp = m.split("+") if "+" in m else [m]
            gp = g.split("+") if "+" in g else [g]
            ns = max(len(mp), len(gp))
            mp += [""] * (ns - len(mp))
            gp += [""] * (ns - len(gp))
            tok_sub.append((mp, gp, ns))

    morph_cells: list[str] = []
    gloss_cells: list[str] = []

    for i in range(n_tokens):
        mp, gp, nsub = tok_sub[i]
        aidx = token_analysis_idx[i]
        gap_hit = _in_gap(i, current_gap) and aidx < 0
        tip = token_tips.get(i, f"Unanalyzed · token {i}: {tokens[i] if i < n_tokens else '?'}")

        tag_descs = []
        for gpart in gp:
            for tm in re.findall(r'\[([^\]]+)\]', gpart):
                if tm in tag_glossary:
                    tag_descs.append(f"[{tm}] = {tag_glossary[tm]}")
        if tag_descs:
            tip = tip + " · " + ", ".join(tag_descs)
        tip = _html_escape(tip, quote=True)

        for j in range(nsub):
            if j > 0:
                if aidx >= 0:
                    col = analysis_color(aidx)
                    sel = ' igt-selected' if aidx == current_sel else ''
                    morph_cells.append(
                        f'<td data-aidx="{aidx}" class="igt-clickable igt-plus{sel}" '
                        f'style="color:{col}; border-bottom:2px solid {col};">+</td>')
                    gloss_cells.append(
                        f'<td data-aidx="{aidx}" class="igt-clickable igt-plus{sel}" '
                        f'style="color:{col}; opacity:0.8; font-style:italic;">+</td>')
                else:
                    gsel = ' igt-selected' if gap_hit else ''
                    cls = f'igt-clickable igt-plus{gsel} tok-{token_status[i]}'
                    morph_cells.append(f'<td data-tidx="{i}" class="{cls}">+</td>')
                    gloss_cells.append(f'<td data-tidx="{i}" class="{cls}">+</td>')

            pad = 'padding:3px 3px;' if nsub > 1 else 'padding:3px 10px;'
            g_rendered = _gloss_html(gp[j], tag_glossary)
            if mp[j] == "???" or (aidx < 0 and gp[j] == "???"):
                gsel = ' igt-selected' if gap_hit else ''
                morph_cells.append(
                    f'<td data-tidx="{i}" title="{tip}" class="igt-gap igt-clickable{gsel}" '
                    f'style="{pad}">{mp[j]}</td>')
                gloss_cells.append(
                    f'<td data-tidx="{i}" title="{tip}" class="igt-gap igt-clickable{gsel}" '
                    f'style="{pad}">{g_rendered}</td>')
            elif aidx >= 0:
                col = analysis_color(aidx)
                sel = ' igt-selected' if aidx == current_sel else ''
                morph_cells.append(
                    f'<td data-aidx="{aidx}" title="{tip}" class="igt-clickable{sel}" '
                    f'style="color:{col}; border-bottom:2px solid {col}; {pad}">{mp[j]}</td>')
                gloss_cells.append(
                    f'<td data-aidx="{aidx}" title="{tip}" class="igt-clickable{sel} igt-gloss-stack" '
                    f'style="color:{col}; opacity:0.8; font-style:italic; {pad}">{g_rendered}</td>')
            else:
                gsel = ' igt-selected' if gap_hit else ''
                morph_cells.append(
                    f'<td data-tidx="{i}" title="{tip}" class="igt-clickable{gsel} tok-{token_status[i]}" '
                    f'style="{pad}">{mp[j]}</td>')
                gloss_cells.append(
                    f'<td data-tidx="{i}" title="{tip}" class="igt-clickable{gsel} tok-{token_status[i]} igt-gloss-stack" '
                    f'style="{pad}">{g_rendered}</td>')

        if i < n_tokens - 1:
            morph_cells.append('<td class="igt-tok-sep"></td>')
            gloss_cells.append('<td class="igt-tok-sep"></td>')

    rows = [
        '<tr class="igt-morph">' + "".join(morph_cells) + "</tr>",
        '<tr class="igt-gloss">' + "".join(gloss_cells) + "</tr>",
    ]
    return f'<div class="igt-unified"><table>{"".join(rows)}</table></div>'