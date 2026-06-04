"""
Annotation status and coverage metrics.

Pure functions for computing annotation status (gold/candidate/declined),
per-utterance coverage ratios, and gold-completeness flags.
"""
from __future__ import annotations

from typing import Any


def ann_status(ann: Any) -> str:
    """Return 'gold', 'candidate', or '' for a single annotation."""
    labels = ann.labels or {}
    if labels.get("gold"):
        return "gold"
    if labels.get("candidate"):
        return "candidate"
    return ""


def analysis_status(analysis: Any) -> str:
    """Return the best status across all annotations of an analysis.

    Priority: gold > candidate > declined > '' (unannotated).
    'declined' means the LLM reviewed the analysis but found no
    accurate interpretation.
    """
    dominated = ""
    for ann in (analysis.annotations or []):
        s = ann_status(ann)
        if s == "gold":
            return "gold"
        if s == "candidate":
            dominated = "candidate"
    if dominated:
        return dominated
    md = getattr(analysis, "metadata", None) or {}
    if md.get("candidate_declined"):
        return "declined"
    return ""


def sort_analyses(stz: Any) -> None:
    """Sort stanza analyses by span position (start, end) in place."""
    if stz.analyses:
        stz.analyses.sort(key=lambda a: (a.start if a.start is not None else 0,
                                          a.end if a.end is not None else 0))


def compute_corpus_metrics(
    corpus_data: list,
) -> tuple[list[float], list[bool], int]:
    """Compute per-utterance coverage ratios and gold-completeness flags.

    Args:
        corpus_data: list of utterance objects with .stanza attribute.

    Returns:
        (utterance_coverages, gold_complete, n_complete) where:
        - utterance_coverages: list of floats in [0, 1]
        - gold_complete: list of bools per utterance
        - n_complete: count of True entries in gold_complete
    """
    utterance_coverages: list[float] = []
    gold_complete: list[bool] = []

    for utterance in corpus_data:
        utterance_length = len(utterance.stanza.surface.split())
        analyses = utterance.stanza.analyses or []
        all_gold = True

        covered_tokens: set[int] = set()

        for a in analyses:
            for tok_idx in range(a.start, a.end):
                covered_tokens.add(tok_idx)

            annotations = a.annotations or []
            if annotations:
                if analysis_status(a) != "gold":
                    all_gold = False

        coverage = len(covered_tokens) / utterance_length if utterance_length > 0 else 0
        coverage = min(coverage, 1.0)
        utterance_coverages.append(coverage)

        has_full_coverage = coverage >= 1.0
        gold_complete.append(all_gold and has_full_coverage and bool(analyses))

    n_complete = sum(gold_complete)
    return utterance_coverages, gold_complete, n_complete
