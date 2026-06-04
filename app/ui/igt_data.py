"""
IGT data extraction from Stanza objects.

Pure function that builds per-token arrays for IGT rendering.
Used by both Discovery.py and Search to produce input for build_igt_html().
"""
from __future__ import annotations

from typing import Any, NamedTuple, Optional

from engine.annotation.metrics import analysis_status


class IgtData(NamedTuple):
    tokens: list[str]
    morph_line: list[str]
    meaning_line: list[str]
    token_analysis_idx: list[int]
    token_status: list[str]
    sorted_analyses: list[tuple[int, Any]]
    token_tips: dict[int, str]
    has_gaps: bool


def extract_igt_data(
    stz: Any,
    tag_glossary: Optional[dict[str, str]] = None,
) -> IgtData:
    """Build per-token IGT arrays from a Stanza.

    Returns an IgtData namedtuple with all arrays needed by build_igt_html().
    """
    tokens = (getattr(stz, "normalized_surface", "") or "").split()
    n = len(tokens)
    morph_line = ["???"] * n
    meaning_line = ["???"] * n
    token_status = ["unanalyzed"] * n
    token_analysis_idx = [-1] * n

    analyses = getattr(stz, "analyses", []) or []
    sorted_analyses = sorted(
        enumerate(analyses),
        key=lambda x: (x[1].start or 0, -(x[1].end or 0), x[0]),
    )
    analysis_order = {orig_idx: pos for pos, (orig_idx, _) in enumerate(sorted_analyses)}

    for analysis in analyses:
        a_st = analysis_status(analysis)
        gold_ann = next(
            (ann for ann in (analysis.annotations or [])
             if (ann.labels or {}).get("gold")),
            None,
        )
        if not gold_ann:
            gold_ann = next(
                (ann for ann in (analysis.annotations or [])
                 if (ann.labels or {}).get("candidate")),
                None,
            )
        interp = getattr(gold_ann, "interpretation", None) if gold_ann else None
        constituents = (getattr(interp, "constituents", []) or []) if interp else []
        span_len = max(0, (analysis.end or 0) - (analysis.start or 0))

        expanded_morph: list[str] = []
        expanded_meaning: list[str] = []
        if constituents and len(constituents) < span_len:
            for c in constituents:
                cm = (getattr(c, "morphologics", "") or "").split("+")
                cg = (getattr(c, "meaning", "") or "").split("+")
                ns = max(len(cm), len(cg))
                cm += [""] * (ns - len(cm))
                cg += [""] * (ns - len(cg))
                for k in range(ns):
                    expanded_morph.append(cm[k])
                    expanded_meaning.append(cg[k])
            if len(expanded_morph) > span_len:
                expanded_morph = expanded_morph[:span_len - 1] + [
                    "+".join(expanded_morph[span_len - 1:])]
                expanded_meaning = expanded_meaning[:span_len - 1] + [
                    "+".join(expanded_meaning[span_len - 1:])]
            elif len(expanded_morph) < span_len:
                expanded_morph += ["???"] * (span_len - len(expanded_morph))
                expanded_meaning += ["???"] * (span_len - len(expanded_meaning))
        elif constituents:
            for c in constituents:
                expanded_morph.append(getattr(c, "morphologics", None) or "???")
                expanded_meaning.append(getattr(c, "meaning", None) or "???")
        else:
            expanded_morph = ["???"] * span_len
            expanded_meaning = ["???"] * span_len

        for j in range(span_len):
            idx = (analysis.start or 0) + j
            if 0 <= idx < n:
                if a_st == "gold" and token_status[idx] != "gold":
                    token_status[idx] = "gold"
                elif a_st == "candidate" and token_status[idx] != "gold":
                    token_status[idx] = "candidate"
                elif token_status[idx] == "unanalyzed":
                    token_status[idx] = "analyzed"
                if j < len(expanded_morph) and morph_line[idx] == "???":
                    morph_line[idx] = expanded_morph[j] or "???"
                    meaning_line[idx] = expanded_meaning[j] or "???"

        a_idx_in_list = list(analyses).index(analysis)
        sorted_pos = analysis_order.get(a_idx_in_list, -1)
        for j in range(span_len):
            idx = (analysis.start or 0) + j
            if 0 <= idx < n and token_analysis_idx[idx] == -1:
                token_analysis_idx[idx] = sorted_pos

    token_tips: dict[int, str] = {}
    for si, (_oi, a) in enumerate(sorted_analyses):
        a_lbl = " ".join(a.observed_span) if getattr(a, "observed_span", None) else f"span {si}"
        a_st_tip = analysis_status(a)
        for j in range(max(0, (a.end or 0) - (a.start or 0))):
            idx = (a.start or 0) + j
            if 0 <= idx < n:
                parts = [p for p in [a_lbl, a_st_tip, f"token {idx}"] if p]
                token_tips[idx] = " · ".join(parts)

    has_gaps = "???" in morph_line or "???" in meaning_line

    return IgtData(
        tokens=tokens,
        morph_line=morph_line,
        meaning_line=meaning_line,
        token_analysis_idx=token_analysis_idx,
        token_status=token_status,
        sorted_analyses=sorted_analyses,
        token_tips=token_tips,
        has_gaps=has_gaps,
    )
