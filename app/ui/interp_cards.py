"""
Interpretation card renderer for the Discovery page.

Renders gold/candidate/neutral annotation cards with action strips,
tag filter bar, and notes panels.
"""
from __future__ import annotations

import re
from typing import Callable, Optional

import streamlit as st

from models.linguistic import _align_constituents
from ui.tag_styles import tag_color, tag_css, SEMANTIC_COLOR
from ui.igt import analysis_color


def _split_features(s: str) -> list[str]:
    """Split '[A][B]word[C]' into ['[A]', '[B]', 'word', '[C]']."""
    parts = re.findall(r'\[[^\]]*\]|[^\[]+', s)
    return [p for p in parts if p]


def _feat_span(
    f: str,
    tag_glossary: dict[str, str],
) -> str:
    """Render a feature pill — clickable for tags, plain for glosses."""
    m = re.match(r'^\[([^\]]+)\]$', f)
    if m:
        inner = m.group(1)
        rgb = tag_color(inner)
        bg, bdr, txt = tag_css(rgb)
        title = f' title="{tag_glossary[inner]}"' if inner in tag_glossary else ''
        return (f'<span class="interp-feat interp-feat-tag" '
                f'data-tag="{inner}" '
                f'style="background:{bg}; border-color:{bdr}; color:{txt};'
                f'"{title}>{f}</span>')
    sr, sg, sb = SEMANTIC_COLOR
    return (f'<span class="interp-feat" style="background:rgba({sr},{sg},{sb},0.08); '
            f'border-color:rgba({sr},{sg},{sb},0.18); color:rgb({sr},{sg},{sb});">{f}</span>')


def render_interp_cards(
    anns: list,
    a_st: str,
    ed: bool,
    tab_idx: int,
    tag_glossary: dict[str, str],
    set_annotation: Callable,
    remove_annotation: Callable,
) -> None:
    """Render interpretation cards with toggle buttons.

    Args:
        anns: list of Annotation objects for this analysis
        a_st: analysis status string ('gold', 'candidate', etc.)
        ed: whether editing is enabled
        tab_idx: sorted analysis index (for palette color and key uniqueness)
        tag_glossary: tag inner text → human description
        set_annotation: callback to set annotation labels
        remove_annotation: callback to remove annotation (gold status)
    """
    n_interps = len(anns)
    if n_interps == 0:
        return

    # ── Collect all unique tags across interpretations ──
    all_tags: list[str] = []
    seen_tags: set[str] = set()
    for ann in anns:
        raw_g = ann.interpretation.meaning or ""
        for tm in re.findall(r'\[[^\]]+\]', raw_g):
            if tm not in seen_tags:
                seen_tags.add(tm)
                all_tags.append(tm)

    # ── Pure-HTML tag filter bar ──
    if all_tags:
        bar_pills = []
        for tag in all_tags:
            inner_m = re.match(r'^\[([^\]]+)\]$', tag)
            if inner_m:
                inner = inner_m.group(1)
                rgb = tag_color(inner)
                bg, bdr, txt = tag_css(rgb)
                title = f' title="{tag_glossary[inner]}"' if inner in tag_glossary else ''
                bar_pills.append(
                    f'<span class="interp-feat interp-feat-tag tag-bar-pill" '
                    f'data-tag="{inner}" '
                    f'style="background:{bg}; border-color:{bdr}; color:{txt}; '
                    f'cursor:pointer; font-size:0.72em; padding:1px 6px;'
                    f'"{title}>{tag}</span>')
        if bar_pills:
            st.markdown(
                '<div class="tag-filter-bar" style="display:flex; flex-wrap:wrap; '
                'gap:4px; padding:2px 0 6px 0;">'
                + "".join(bar_pills) + '</div>',
                unsafe_allow_html=True,
            )

    nc = min(3, max(1, n_interps))
    icols = st.columns(nc)
    for aid, ann in enumerate(anns):
        with icols[aid % nc]:
            lbl = ann.labels or {}
            ig = bool(lbl.get("gold"))
            ic = bool(lbl.get("candidate"))
            acol_border = analysis_color(tab_idx)
            border_css = f"border-left: 4px solid {acol_border};"
            if ig:
                bg = "rgba(255,215,0,0.13)"
                badge = '<span class="interp-badge-gold">⭐ Gold</span>'
                border_css += " border-left-width: 5px;"
            elif ic:
                bg = "rgba(59,130,246,0.10)"
                badge = '<span class="interp-badge-cand">🔵 Cand</span>'
                border_css += " border-left-width: 5px;"
            else:
                bg = "rgba(128,128,128,0.06)"
                badge = ""

            raw_m = ann.interpretation.morphologics or ""
            raw_g = ann.interpretation.meaning or ""
            const_pairs = _align_constituents(raw_m, raw_g)
            const_m = [p[0] for p in const_pairs]
            const_g = [p[1] for p in const_pairs]
            n_const = len(const_pairs)

            morph_groups: list[tuple[str, list[str]]] = []
            for ci in range(n_const):
                if ci > 0:
                    morph_groups.append(("_sep", []))
                cm = const_m[ci].split("+") if "+" in const_m[ci] else [const_m[ci]]
                cg = const_g[ci].split("+") if "+" in const_g[ci] else [const_g[ci]]
                ns = max(len(cm), len(cg))
                cm += [""] * (ns - len(cm))
                cg += [""] * (ns - len(cg))
                for mi in range(ns):
                    if mi > 0:
                        morph_groups.append(("+sep", []))
                    morph_groups.append((cm[mi], _split_features(cg[mi])))

            card_parts = []
            for mg_form, mg_feats in morph_groups:
                if mg_form == "_sep":
                    card_parts.append('<span class="interp-delim">_</span>')
                elif mg_form == "+sep":
                    card_parts.append('<span class="interp-delim">+</span>')
                else:
                    feat_html = "".join(
                        _feat_span(f, tag_glossary) for f in mg_feats
                    ) if mg_feats else '<span class="interp-feat">&nbsp;</span>'
                    card_parts.append(
                        f'<span class="interp-stack">'
                        f'<span class="interp-form">{mg_form}</span>'
                        f'{feat_html}'
                        f'</span>'
                    )

            aligned_html = f'<div class="interp-flex">{"".join(card_parts)}</div>'

            # ── Compact action row ──
            status_cls = "interp-m-gold" if ig else ("interp-m-cand" if ic else "interp-m-neutral")
            uid_cls = f"icm-{tab_idx}-{aid}"
            bw = "5px" if (ig or ic) else "4px"
            st.markdown(
                f'<div class="interp-actions-marker {status_cls} {uid_cls}"></div>'
                f'<style>[data-testid="stElementContainer"]:has(.{uid_cls}) + [data-testid="stLayoutWrapper"]'
                f'{{ border-left: {bw} solid {acol_border} !important; }}</style>',
                unsafe_allow_html=True,
            )
            notes_key = f"show_notes_{tab_idx}_{aid}"
            user_labels = {k: v for k, v in (ann.labels or {}).items()
                          if k not in ("gold", "gold_by", "gold_at",
                                       "candidate", "candidate_by", "candidate_at")}
            has_notes = bool(user_labels)
            ar_num, ar1, ar2, ar3, ar_prov = st.columns([0.45, 0.55, 0.55, 0.55, 5.5], gap="small")
            with ar_num:
                st.markdown(
                    f'<span style="font-size:0.72em; font-weight:600; color:#9a8a7d; '
                    f'line-height:2.3; user-select:none;">{aid + 1}</span>',
                    unsafe_allow_html=True,
                )
            with ar1:
                if ig:
                    if st.button("⭐", key=f"rm_gold_{tab_idx}_{aid}",
                                 help="Remove gold status",
                                 use_container_width=True, disabled=not ed):
                        remove_annotation(ann)
                        st.rerun(scope="fragment")
                else:
                    if st.button("☆", key=f"set_gold_{tab_idx}_{aid}",
                                 type="secondary", use_container_width=True, disabled=not ed,
                                 help="Mark as gold (confirmed correct)"):
                        for oa in anns:
                            if (oa.labels or {}).get("gold"):
                                for _k in ("gold", "gold_by", "gold_at"):
                                    oa.labels.pop(_k, None)
                        set_annotation(ann, gold=True)
                        st.rerun(scope="fragment")
            with ar2:
                if ic:
                    if st.button("🔵", key=f"rm_cand_{tab_idx}_{aid}",
                                 help="Remove candidate status",
                                 use_container_width=True, disabled=not ed):
                        remove_annotation(ann)
                        st.rerun(scope="fragment")
                else:
                    if st.button("○", key=f"set_cand_{tab_idx}_{aid}",
                                 type="secondary", use_container_width=True, disabled=not ed,
                                 help="Mark as candidate (LLM-suggested)"):
                        for oa in anns:
                            if (oa.labels or {}).get("candidate"):
                                for _k in ("candidate", "candidate_by", "candidate_at"):
                                    oa.labels.pop(_k, None)
                        set_annotation(ann, candidate=True)
                        st.rerun(scope="fragment")
            with ar3:
                note_icon = "🏷" if has_notes else "🏷️"
                if st.button(note_icon, key=f"btn_notes_{tab_idx}_{aid}",
                             help="Notes & labels" + (f" ({len(user_labels)})" if has_notes else ""),
                             use_container_width=True):
                    st.session_state[notes_key] = not st.session_state.get(notes_key, False)
            with ar_prov:
                prov_parts = []
                if ig and lbl.get("gold_by"):
                    at_s = lbl.get("gold_at", "")[:10]
                    prov_parts.append(f"⭐ by **{lbl['gold_by']}**" + (f" · {at_s}" if at_s else ""))
                elif ic and lbl.get("candidate_by"):
                    at_s = lbl.get("candidate_at", "")[:10]
                    prov_parts.append(f"🔵 by **{lbl['candidate_by']}**" + (f" · {at_s}" if at_s else ""))
                if prov_parts:
                    st.caption(" ".join(prov_parts))

            # ── Card HTML ──
            card_tags = " ".join(
                m.group(1) for m in re.finditer(r'\[([^\]]+)\]', raw_g)
            )
            st.markdown(
                f'<div class="interp-card" data-tags="{card_tags}" '
                f'style="{border_css} background: {bg};">'
                f'{badge}'
                f'{aligned_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

            # ── Notes panel ──
            if st.session_state.get(notes_key, False):
                with st.container(border=True):
                    if user_labels:
                        for lk, lv in user_labels.items():
                            st.caption(f"**{lk}**: {lv}")
                    if ed:
                        fc1, fc2 = st.columns(2)
                        with fc1:
                            fl = st.text_input("Label key", key=f"lbl_{tab_idx}_{aid}",
                                               placeholder="e.g., uncertain")
                        with fc2:
                            fv = st.text_input("Value", key=f"val_{tab_idx}_{aid}")
                        if st.button("✏️ Add", key=f"addlbl_{tab_idx}_{aid}",
                                     use_container_width=True):
                            set_annotation(ann, fl, fv, False)
                    elif not user_labels:
                        st.caption("No labels.")
            st.markdown('<div style="margin-bottom:6px;"></div>', unsafe_allow_html=True)
