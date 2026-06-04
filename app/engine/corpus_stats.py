"""
Shared corpus-level annotation statistics.

Used by batch_analyze, batch_candidates, and (could be used by) Discovery.py
to produce consistent statistics about the annotation state of the corpus.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CorpusStats:
    """All the metrics shown in the Discovery sidebar."""

    # Utterance-level
    n_total: int = 0
    n_with_analyses: int = 0
    n_fully_gold: int = 0
    n_fully_candidate: int = 0
    n_candidate_only: int = 0      # has candidate but not fully gold

    # Analysis-level
    total_analyses: int = 0
    analyses_with_gold: int = 0
    analyses_with_candidate: int = 0
    analyses_declined: int = 0
    analyses_unannotated: int = 0

    # Agreement
    analyses_both: int = 0
    analyses_agree: int = 0
    analyses_disagree: int = 0

    @property
    def gold_pct(self) -> float:
        return self.n_fully_gold / self.n_total if self.n_total else 0.0

    @property
    def cand_pct(self) -> float:
        return self.n_fully_candidate / self.n_total if self.n_total else 0.0

    @property
    def agree_pct(self) -> float:
        return self.analyses_agree / self.analyses_both if self.analyses_both else 0.0


def compute_corpus_stats(corpus_data: list, start: int = 0, end: int | None = None) -> CorpusStats:
    """
    Compute annotation statistics over corpus_data[start:end].

    Mirrors the logic in Discovery._sidebar_corpus_info() exactly.
    """
    if end is None:
        end = len(corpus_data)

    s = CorpusStats()
    s.n_total = end - start

    for i in range(start, min(end, len(corpus_data))):
        utt = corpus_data[i]
        stz = utt.stanza
        analyses = (getattr(stz, "analyses", []) or []) if stz else []
        if not analyses:
            continue
        s.n_with_analyses += 1

        all_gold = True
        all_candidate = True
        any_candidate_only = False

        for a in analyses:
            s.total_analyses += 1
            anns = getattr(a, "annotations", []) or []

            gold_idxs: set[int] = set()
            cand_idx: int | None = None
            for ann_i, ann in enumerate(anns):
                _lbl = getattr(ann, "labels", None) or {}
                if _lbl.get("gold"):
                    gold_idxs.add(ann_i)
                if _lbl.get("candidate"):
                    cand_idx = ann_i

            has_gold = bool(gold_idxs)
            has_cand = cand_idx is not None

            if has_gold:
                s.analyses_with_gold += 1
            else:
                all_gold = False
            if has_cand:
                s.analyses_with_candidate += 1
            else:
                all_candidate = False
            if has_cand and not has_gold:
                any_candidate_only = True

            # Declined tracking
            _a_md = getattr(a, "metadata", None) or {}
            if _a_md.get("candidate_declined") and not has_cand:
                s.analyses_declined += 1

            # Agreement tracking
            if has_gold and has_cand:
                s.analyses_both += 1
                if cand_idx in gold_idxs:
                    s.analyses_agree += 1
                else:
                    s.analyses_disagree += 1

        if all_gold:
            s.n_fully_gold += 1
        if all_candidate:
            s.n_fully_candidate += 1
        if any_candidate_only and not all_gold:
            s.n_candidate_only += 1

    # Unannotated = analyses with neither gold nor candidate
    s.analyses_unannotated = (
        s.total_analyses
        - max(s.analyses_with_gold, s.analyses_with_candidate)
    )

    return s


def format_corpus_stats(stats: CorpusStats, *, section_label: str = "CORPUS ANNOTATION SNAPSHOT") -> list[str]:
    """
    Format CorpusStats into report lines matching the Discovery sidebar layout.
    Returns a list of strings (no trailing newlines).
    """
    lines: list[str] = []
    lines.append("─" * 72)
    lines.append(f"  {section_label}")
    lines.append("─" * 72)

    # Utterance-level
    lines.append(f"  Total Utterances:             {stats.n_total}")
    lines.append(f"  With Analyses:                {stats.n_with_analyses}")
    lines.append(f"  ⭐ Gold complete:              {stats.n_fully_gold}/{stats.n_total}"
                 f"  ({stats.gold_pct:.0%})")
    lines.append(f"  🔵 Candidate complete:         {stats.n_fully_candidate}/{stats.n_total}"
                 f"  ({stats.cand_pct:.0%})")
    if stats.n_candidate_only:
        lines.append(f"  🔵 Candidate-only (no gold):   {stats.n_candidate_only}")
    lines.append("")

    # Analysis-level
    lines.append("  ┌─────────────────────────────────────────────────────┐")
    lines.append("  │  ANALYSIS-LEVEL METRICS                            │")
    lines.append("  ├─────────────────────────────────────────────────────┤")
    lines.append(f"  │  Total analyses:           {stats.total_analyses:>5}                   │")
    lines.append(f"  │  ⭐ Gold:                   {stats.analyses_with_gold:>5}                   │")
    lines.append(f"  │  🔵 Candidate:              {stats.analyses_with_candidate:>5}                   │")
    lines.append(f"  │  🔴 Unannotated:            {stats.analyses_unannotated:>5}                   │")
    if stats.analyses_declined:
        lines.append(f"  │  ⚪ Declined by LLM:       {stats.analyses_declined:>5}                   │")
    lines.append("  └─────────────────────────────────────────────────────┘")
    lines.append("")

    # Agreement
    lines.append("  ┌─────────────────────────────────────────────────────┐")
    lines.append("  │  GOLD ↔ CANDIDATE AGREEMENT                       │")
    lines.append("  ├─────────────────────────────────────────────────────┤")
    if stats.analyses_both > 0:
        lines.append(f"  │  Analyses with both:       {stats.analyses_both:>5}                   │")
        lines.append(f"  │    ✅ Agree:                {stats.analyses_agree:>5}                   │")
        lines.append(f"  │    ❌ Disagree:             {stats.analyses_disagree:>5}                   │")
        lines.append(f"  │  Agreement rate:           {stats.agree_pct:>5.0%}                   │")
    else:
        lines.append("  │  No analyses have both gold and candidate yet.    │")
    lines.append("  └─────────────────────────────────────────────────────┘")
    lines.append("")

    return lines
