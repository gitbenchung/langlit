#!/usr/bin/env python3
"""
Batch FST morphological analysis for the corpus.

Two modes:
    gap-fill    — Only analyze token spans that have no existing computational
                  analyses (safe to run repeatedly).
    full        — Re-analyze every utterance, producing a diff report and
                  optionally merging new analyses while preserving human labels.

Usage (from app/):
    # Gap-fill: analyze only uncovered spans
    python -m engine.annotation.batch_analyze --mode gap-fill --n 25

    # Full re-analysis with diff report (dry-run, no save)
    python -m engine.annotation.batch_analyze --mode full --n 25 --dry-run

    # Full re-analysis, auto-merge, save
    python -m engine.annotation.batch_analyze --mode full --n 25 --merge

    # Customize the sliding-window width
    python -m engine.annotation.batch_analyze --mode gap-fill --max-window 4

    # Start from utterance 100
    python -m engine.annotation.batch_analyze --mode gap-fill --start 100 --n 50
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
import re
import sys
import time
from dataclasses import field
from pathlib import Path
from typing import Optional

from engine.corpus_stats import compute_corpus_stats, format_corpus_stats

# ── Ensure app/ on sys.path ──
_APP_DIR = Path(__file__).resolve().parent.parent.parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

# Force SQLite
if "CORPUS_BACKEND" not in os.environ:
    os.environ["CORPUS_BACKEND"] = "sqlite"

from models.linguistic import (
    Interpretation, Annotation, Analysis, Stanza, Utterance,
)
from storage import get_corpus_store, BACKEND
from engine.fst import (
    get_fst_engine, analyze_surface, is_fst_available,
    analyze_spans, remove_overlapping_analyses,
)
from engine.transliteration import get_transliterator


# ======================================================================
# Helpers
# ======================================================================

def _get_labels(analysis: Analysis) -> dict[tuple[str, str], dict]:
    """Build a lookup: (morphologics, meaning) → labels dict for an analysis."""
    result = {}
    for ann in getattr(analysis, "annotations", []) or []:
        interp = ann.interpretation
        key = (interp.morphologics, interp.meaning)
        result[key] = dict(getattr(ann, "labels", {}) or {})
    return result


def _has_human_labels(analysis: Analysis) -> bool:
    """True if any annotation on this analysis has gold or candidate labels."""
    for ann in getattr(analysis, "annotations", []) or []:
        labels = getattr(ann, "labels", {}) or {}
        if labels.get("gold") or labels.get("candidate"):
            return True
    return False


def _analysis_key(analysis: Analysis) -> tuple:
    """Hashable identity of an analysis: (start, end, frozenset of interp keys)."""
    interp_keys = frozenset(
        (i.morphologics, i.meaning) for i in (analysis.interpretations or [])
    )
    return (analysis.start, analysis.end, interp_keys)


def _covered_ranges(stanza: Stanza) -> set[tuple[int, int]]:
    """Set of (start, end) ranges already covered by existing analyses."""
    if not stanza or not stanza.analyses:
        return set()
    return {(a.start, a.end) for a in stanza.analyses if a.start is not None}


def _covered_tokens(stanza: Stanza) -> set[int]:
    """Set of token indices already covered by existing analyses."""
    covered = set()
    if not stanza or not stanza.analyses:
        return covered
    for a in stanza.analyses:
        if a.start is not None and a.end is not None:
            for t in range(a.start, a.end):
                covered.add(t)
    return covered


# ======================================================================
# Merge logic
# ======================================================================

class MergeResult:
    """Tracks what happened when merging new analyses into an existing stanza."""

    def __init__(self):
        self.kept: list[Analysis] = []          # old analyses carried forward as-is
        self.new: list[Analysis] = []           # brand-new analyses (no old equivalent)
        self.merged: list[tuple[Analysis, Analysis]] = []  # (old, new) where labels transferred
        self.dropped_old: list[Analysis] = []   # old analyses whose span was re-covered
        self.dropped_new: list[Analysis] = []   # new analyses discarded (old preferred)

    @property
    def total_kept(self): return len(self.kept)
    @property
    def total_new(self): return len(self.new)
    @property
    def total_merged(self): return len(self.merged)
    @property
    def total_dropped_old(self): return len(self.dropped_old)
    @property
    def total_dropped_new(self): return len(self.dropped_new)


def merge_analyses(
    old_analyses: list[Analysis],
    new_analyses: list[Analysis],
    surface: str,
) -> tuple[list[Analysis], MergeResult]:
    """Merge new FST analyses into an existing analysis list.

    Strategy:
      1. For each old analysis that has human labels (gold/candidate), keep it.
         If a new analysis covers the exact same span and has a superset of
         interpretations, transfer the labels to the new analysis and use that
         instead (label-carry merge).
      2. For old analyses without human labels, replace with new if the new
         analysis covers the same span (even with different interpretations).
      3. New analyses covering previously uncovered spans are always added.
      4. Old analyses whose spans are not covered by any new analysis are kept.

    Returns:
        (merged_list, MergeResult)
    """
    result = MergeResult()

    # Index old analyses by (start, end)
    old_by_span: dict[tuple[int, int], list[Analysis]] = {}
    for a in old_analyses:
        span = (a.start, a.end)
        old_by_span.setdefault(span, []).append(a)

    # Index new analyses by (start, end)
    new_by_span: dict[tuple[int, int], list[Analysis]] = {}
    for a in new_analyses:
        if a.interpretations:  # only keep new analyses that have results
            span = (a.start, a.end)
            new_by_span.setdefault(span, []).append(a)

    # Track which old spans have been processed
    processed_old_spans: set[tuple[int, int]] = set()
    merged_list: list[Analysis] = []

    # Process spans that appear in both old and new
    all_spans = set(old_by_span.keys()) | set(new_by_span.keys())

    for span in sorted(all_spans):
        old_group = old_by_span.get(span, [])
        new_group = new_by_span.get(span, [])

        if old_group and not new_group:
            # Old analyses only — no new coverage → keep old
            for a in old_group:
                merged_list.append(a)
                result.kept.append(a)
            continue

        if new_group and not old_group:
            # New analyses only — add them
            for a in new_group:
                merged_list.append(a)
                result.new.append(a)
            continue

        # Both old and new exist for this span → merge
        # Track which old analyses at this span were kept/merged (not dropped)
        kept_old_keys: set[tuple] = set()
        for old_a in old_group:
            if _has_human_labels(old_a):
                # Try to find a new analysis we can transfer labels to
                old_labels = _get_labels(old_a)
                best_new = _find_label_compatible_analysis(old_a, new_group)

                if best_new is not None:
                    # Transfer labels from old to new
                    transferred = _transfer_labels(old_a, best_new)
                    merged_list.append(transferred)
                    result.merged.append((old_a, transferred))
                    kept_old_keys.add(_analysis_key(old_a))
                else:
                    # No compatible new analysis — keep old as-is
                    merged_list.append(old_a)
                    result.kept.append(old_a)
                    kept_old_keys.add(_analysis_key(old_a))
            else:
                # No human labels — prefer new
                result.dropped_old.append(old_a)

        # Add new analyses (ones not used as merge targets are still added)
        merged_new_keys = {_analysis_key(m[1]) for m in result.merged}
        for new_a in new_group:
            if _analysis_key(new_a) not in merged_new_keys:
                # Only skip if the identical analysis was *kept* (had labels).
                # If old was dropped (unlabeled), the new FST version replaces it.
                if _analysis_key(new_a) in kept_old_keys:
                    result.dropped_new.append(new_a)
                else:
                    merged_list.append(new_a)
                    result.new.append(new_a)

    # Sort by start index for clean ordering
    merged_list.sort(key=lambda a: (a.start or 0, a.end or 0))

    return merged_list, result


def _find_label_compatible_analysis(
    old: Analysis, candidates: list[Analysis]
) -> Analysis | None:
    """Find a new analysis that contains all of the old's interpretations (superset)."""
    old_interps = {(i.morphologics, i.meaning) for i in old.interpretations}

    best = None
    best_overlap = -1

    for new_a in candidates:
        new_interps = {(i.morphologics, i.meaning) for i in new_a.interpretations}
        overlap = len(old_interps & new_interps)
        if overlap > best_overlap:
            best = new_a
            best_overlap = overlap

    # Only use if there's at least some overlap (all old interps present in new)
    if best is not None and best_overlap > 0:
        return best
    return None


def _transfer_labels(old: Analysis, new: Analysis) -> Analysis:
    """Create a copy of *new* with labels carried over from matching interpretations in *old*."""
    old_labels = _get_labels(old)
    old_metadata = dict(getattr(old, "metadata", {}) or {})

    # Build new annotations with labels transferred
    annotations = []
    for idx, interp in enumerate(new.interpretations):
        key = (interp.morphologics, interp.meaning)
        labels = dict(old_labels.get(key, {}))  # copy labels if this interp existed before
        annotations.append(Annotation(interpretation=interp, index=idx, labels=labels))

    # Merge metadata (old metadata takes precedence for keys that exist)
    new_metadata = dict(getattr(new, "metadata", {}) or {})
    merged_meta = {**new_metadata, **old_metadata}

    result = Analysis(
        surface=new.surface,
        start=new.start,
        end=new.end,
        interpretations=new.interpretations,
        metadata=merged_meta,
    )
    # Inject our pre-built annotations
    result.__dict__["annotations"] = annotations
    return result


def _get_span_reseg(mr: "MergeResult") -> list[tuple[list[tuple], list[tuple]]]:
    """Find resegmented spans: old-only ↔ new-only with token overlap.

    Returns list of (old_span_list, new_span_list) tuples grouping
    overlapping spans whose boundaries changed between old and FST output.
    """
    old_set: set[tuple[int, int]] = set()
    fst_set: set[tuple[int, int]] = set()

    for a in mr.kept:
        old_set.add((a.start, a.end))
    for old_a, _ in mr.merged:
        old_set.add((old_a.start, old_a.end))
    for a in mr.dropped_old:
        old_set.add((a.start, a.end))

    for _, new_a in mr.merged:
        fst_set.add((new_a.start, new_a.end))
    for a in mr.new:
        fst_set.add((a.start, a.end))
    for a in mr.dropped_new:
        fst_set.add((a.start, a.end))

    old_only = old_set - fst_set
    new_only = fst_set - old_set

    if not old_only and not new_only:
        return []

    # Group old-only spans by their overlapping new-only spans
    groups: dict[tuple, list[tuple]] = {}
    orphans_old: list[tuple] = []
    explained_new: set[tuple[int, int]] = set()

    for os, oe in sorted(old_only):
        news = tuple(sorted((ns, ne) for ns, ne in new_only if os < ne and ns < oe))
        if news:
            groups.setdefault(news, []).append((os, oe))
            explained_new.update(news)
        else:
            orphans_old.append((os, oe))

    changes: list[tuple[list[tuple], list[tuple]]] = []
    for new_group, old_group in sorted(groups.items(), key=lambda x: x[1][0]):
        changes.append((sorted(old_group), list(new_group)))
    for span in orphans_old:
        changes.append(([span], []))
    for ns, ne in sorted(new_only - explained_new):
        changes.append(([], [(ns, ne)]))

    return changes


def _span_tokens(analysis: Analysis) -> str:
    """Return the token text covered by an analysis span."""
    if analysis.surface:
        return ' '.join(analysis.surface.split()[analysis.start:analysis.end])
    return ''


# ======================================================================
# Diff / report generation
# ======================================================================

class UtteranceDiff:
    """Summary of changes for one utterance."""

    def __init__(self, utt_idx: int, surface: str):
        self.utt_idx = utt_idx
        self.surface = surface
        self.old_analysis_count = 0
        self.new_analysis_count = 0
        self.merge_result: MergeResult | None = None
        # gap-fill specifics
        self.gaps_found = 0
        self.gaps_filled = 0
        self.gap_analyses_added: list[Analysis] = []


def generate_diff_report(diffs: list[UtteranceDiff], mode: str, elapsed: float,
                         corpus_data: list | None = None,
                         start: int = 0, end: int | None = None) -> str:
    """Generate a human-readable diff report."""
    lines = []
    lines.append("=" * 80)
    lines.append(f"  BATCH ANALYSIS REPORT — mode={mode}")
    lines.append(f"  {dt.datetime.now().isoformat()}")
    lines.append(f"  {len(diffs)} utterances processed in {elapsed:.1f}s")
    lines.append("=" * 80)
    lines.append("")

    # Aggregate stats
    total_old = total_new = total_gaps = total_gaps_filled = 0
    total_kept = total_merged = total_new_added = total_dropped_old = 0
    total_reseg = 0
    utts_with_changes = 0

    for d in diffs:
        total_old += d.old_analysis_count
        total_new += d.new_analysis_count

        if mode == "gap-fill":
            total_gaps += d.gaps_found
            total_gaps_filled += d.gaps_filled
            if d.gaps_filled > 0:
                utts_with_changes += 1
        elif d.merge_result:
            mr = d.merge_result
            total_kept += mr.total_kept
            total_merged += mr.total_merged
            total_new_added += mr.total_new
            total_dropped_old += mr.total_dropped_old
            reseg = _get_span_reseg(mr)
            total_reseg += sum(len(olds) for olds, _ in reseg)
            if mr.total_new > 0 or mr.total_merged > 0 or mr.total_dropped_old > 0 or reseg:
                utts_with_changes += 1

    lines.append("SUMMARY")
    lines.append("-" * 40)
    lines.append(f"  Utterances processed:    {len(diffs)}")
    lines.append(f"  Utterances with changes: {utts_with_changes}")
    lines.append(f"  Old analyses (total):    {total_old}")

    if mode == "gap-fill":
        lines.append(f"  Token gaps found:        {total_gaps}")
        lines.append(f"  Gaps filled (w/ FST):    {total_gaps_filled}")
    else:
        lines.append(f"  FST analyses produced:   {total_new}")
        lines.append(f"  Kept unchanged:          {total_kept}")
        lines.append(f"  Label-carry merged:      {total_merged}")
        lines.append(f"  Added (new spans):       {total_new_added}")
        lines.append(f"  Resegmented:             {total_reseg}")
        lines.append(f"  Old dropped (no labels): {total_dropped_old}")

    lines.append("")

    # Per-utterance detail (only for those with changes)
    for d in diffs:
        changed = False
        if mode == "gap-fill" and d.gaps_filled > 0:
            changed = True
        elif mode == "full" and d.merge_result:
            mr = d.merge_result
            if mr.total_new > 0 or mr.total_merged > 0 or mr.total_dropped_old > 0 or _get_span_reseg(mr):
                changed = True

        if not changed:
            continue

        surface_short = (d.surface or "")[:60]
        lines.append(f"--- Utt {d.utt_idx}: {surface_short!r}")

        if mode == "gap-fill":
            lines.append(f"    Old analyses: {d.old_analysis_count}")
            lines.append(f"    Gaps: {d.gaps_found} tokens uncovered → {d.gaps_filled} filled")
            for ga in d.gap_analyses_added:
                span = ga.surface.split()[ga.start:ga.end] if ga.surface else []
                n_interps = len(ga.interpretations)
                lines.append(f"      + [{ga.start}:{ga.end}] {' '.join(span)!r} → {n_interps} interpretations")
        else:
            mr = d.merge_result
            lines.append(f"    Old: {d.old_analysis_count}  FST: {d.new_analysis_count}")
            lines.append(f"    Kept: {mr.total_kept}  Merged: {mr.total_merged}  "
                         f"Added: {mr.total_new}  Dropped: {mr.total_dropped_old}")
            for a in mr.kept:
                span_t = _span_tokens(a)
                lines.append(f"      = [{a.start}:{a.end}] {span_t!r}: "
                             f"{len(a.interpretations)} interps (kept)")
            for old_a, new_a in mr.merged:
                span_t = _span_tokens(old_a)
                old_n = len(old_a.interpretations)
                new_n = len(new_a.interpretations)
                transferred = sum(1 for ann in (getattr(new_a, "annotations", []) or [])
                                  if (ann.labels or {}).get("gold") or (ann.labels or {}).get("candidate"))
                lines.append(f"      ↔ [{old_a.start}:{old_a.end}] {span_t!r}: "
                             f"{old_n}→{new_n} interps, {transferred} labels transferred")
            for new_a in mr.new:
                span_t = _span_tokens(new_a)
                lines.append(f"      + [{new_a.start}:{new_a.end}] {span_t!r}: "
                             f"{len(new_a.interpretations)} interps")
            for old_a in mr.dropped_old:
                span_t = _span_tokens(old_a)
                lines.append(f"      − [{old_a.start}:{old_a.end}] {span_t!r}: "
                             f"{len(old_a.interpretations)} interps (no labels, replaced)")
            # Span resegmentation detail
            reseg = _get_span_reseg(mr)
            if reseg:
                # Build span→text lookup from all analyses in merge result
                stxt: dict[tuple, str] = {}
                for a in mr.kept:
                    stxt.setdefault((a.start, a.end), _span_tokens(a))
                for oa, na in mr.merged:
                    stxt.setdefault((oa.start, oa.end), _span_tokens(oa))
                    stxt.setdefault((na.start, na.end), _span_tokens(na))
                for a in mr.new:
                    stxt.setdefault((a.start, a.end), _span_tokens(a))
                for a in mr.dropped_old:
                    stxt.setdefault((a.start, a.end), _span_tokens(a))
                for a in mr.dropped_new:
                    stxt.setdefault((a.start, a.end), _span_tokens(a))
                lines.append("    Span changes:")
                for old_spans, new_spans in reseg:
                    old_parts = [f"[{s}:{e}] {stxt.get((s,e),'?')!r}" for s, e in old_spans]
                    new_parts = [f"[{s}:{e}] {stxt.get((s,e),'?')!r}" for s, e in new_spans]
                    if old_parts and new_parts:
                        lines.append(f"      {' + '.join(old_parts)} ⟶ {' + '.join(new_parts)}")
                    elif old_parts:
                        lines.append(f"      {' + '.join(old_parts)} (old only, no FST match)")
                    else:
                        lines.append(f"      {' + '.join(new_parts)} (new, no old equivalent)")

        lines.append("")

    # ── Corpus annotation snapshot (mirrors Discovery sidebar) ──
    if corpus_data is not None:
        stats = compute_corpus_stats(corpus_data, start=start, end=end)
        lines.extend(format_corpus_stats(stats))

    return "\n".join(lines)


# ======================================================================
# Main processing
# ======================================================================

def process_utterance_gap_fill(
    utt: Utterance,
    idx: int,
    transliterator,
    max_window: int = 6,
) -> UtteranceDiff:
    """Gap-fill mode: analyze only uncovered token positions."""
    diff = UtteranceDiff(idx, utt.surface)

    stz = utt.stanza
    if stz is None:
        # Create a stanza from scratch
        if transliterator is not None:
            transliterated = transliterator.transliterate(utt.normalized)
        else:
            transliterated = utt.normalized
        stz = Stanza(surface=transliterated, analyses=[])
        utt.stanza = stz

    diff.old_analysis_count = len(stz.analyses or [])

    # Determine which tokens are uncovered
    surface = stz.surface or ""
    tokens = re.sub(r"[\?\.\:\;\,]", "", surface).split()
    n_tokens = len(tokens)
    covered = _covered_tokens(stz)
    uncovered = {t for t in range(n_tokens) if t not in covered}

    diff.gaps_found = len(uncovered)

    if not uncovered:
        return diff

    # Run FST on uncovered token positions only
    new_analyses = analyze_spans(surface, max_window=max_window, only_tokens=uncovered)

    # Filter to only those with actual interpretations
    filled = [a for a in new_analyses if a.interpretations]
    diff.gaps_filled = len(filled)
    diff.gap_analyses_added = filled

    # Append to existing analyses, remove overlaps, and re-sort
    if filled:
        existing = list(stz.analyses or [])
        existing.extend(filled)
        existing = remove_overlapping_analyses(existing, label_scorer=_has_human_labels)
        stz.analyses = existing

    return diff


def process_utterance_full(
    utt: Utterance,
    idx: int,
    transliterator,
    max_window: int = 6,
) -> UtteranceDiff:
    """Full mode: re-analyze everything and merge with existing."""
    diff = UtteranceDiff(idx, utt.surface)

    # Get the transliterated surface for FST
    if transliterator is not None:
        transliterated = transliterator.transliterate(utt.normalized)
    else:
        transliterated = utt.normalized

    old_stz = utt.stanza
    old_analyses = list((old_stz.analyses or []) if old_stz else [])
    diff.old_analysis_count = len(old_analyses)

    # Run full FST analysis
    new_analyses = analyze_spans(transliterated, max_window=max_window)
    diff.new_analysis_count = len([a for a in new_analyses if a.interpretations])

    # Merge
    merged, merge_result = merge_analyses(old_analyses, new_analyses, transliterated)
    diff.merge_result = merge_result

    # Remove any overlapping spans that survived the merge
    merged = remove_overlapping_analyses(merged, label_scorer=_has_human_labels)

    # Update the stanza
    stz_surface = transliterated if not old_stz else (old_stz.surface or transliterated)
    utt.stanza = Stanza(surface=stz_surface, analyses=merged)

    return diff


# ======================================================================
# CLI
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Batch FST morphological analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--mode", choices=["gap-fill", "full"], default="gap-fill",
        help="gap-fill: only uncovered spans; full: re-analyze everything (default: gap-fill)",
    )
    parser.add_argument("--start", type=int, default=0, help="First utterance index (default: 0)")
    parser.add_argument("--n", type=int, default=None, help="Number of utterances to process (default: all)")
    parser.add_argument("--max-window", type=int, default=6,
                        help="Max consecutive tokens in FST sliding window (default: 6)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Don't save — just generate the diff report")
    parser.add_argument("--merge", action="store_true",
                        help="(full mode) Auto-merge and save without confirmation")
    parser.add_argument("--report-dir", type=str, default=None,
                        help="Directory to save the report (default: results/<timestamp>_analyze/)")
    parser.add_argument("--db", type=str, default=None,
                        help="Path to SQLite DB file (default: use config)")
    args = parser.parse_args()

    # ── Load FST engine ──
    print("Initializing FST engine…")
    eng = get_fst_engine()
    if eng is None:
        print("ERROR: FST engine could not be loaded.")
        sys.exit(1)
    print("  FST engine ready.")

    # ── Load transliterator ──
    print("Loading transliterator…")
    transliterator = get_transliterator()
    if transliterator is None:
        print("  WARNING: Transliterator not available — using normalized form directly.")
    else:
        print("  Transliterator ready.")

    # ── Load corpus ──
    db_arg = args.db
    print(f"Loading corpus from {BACKEND.upper()} backend…" + (f" ({db_arg})" if db_arg else ""))
    store = get_corpus_store(filepath=db_arg)
    corpus_data = store.load()
    if not corpus_data:
        print("ERROR: corpus empty.")
        sys.exit(1)
    print(f"  {len(corpus_data)} utterances loaded.\n")

    # ── Determine range ──
    end = len(corpus_data) if args.n is None else min(args.start + args.n, len(corpus_data))

    print(f"Mode: {args.mode}")
    print(f"Range: utterances {args.start}–{end - 1} ({end - args.start} total)")
    print(f"Max window: {args.max_window}")
    print(f"Dry-run: {args.dry_run}")
    print()

    # ── Process ──
    t0 = time.time()
    diffs: list[UtteranceDiff] = []

    for i in range(args.start, end):
        utt = corpus_data[i]
        surface_short = (utt.surface or "")[:50]
        print(f"  [{i:>4}] {surface_short!r}…", end="", flush=True)

        try:
            if args.mode == "gap-fill":
                diff = process_utterance_gap_fill(utt, i, transliterator, args.max_window)
                if diff.gaps_filled > 0:
                    print(f"  +{diff.gaps_filled} gaps filled (of {diff.gaps_found} uncovered)")
                elif diff.gaps_found > 0:
                    print(f"  {diff.gaps_found} gaps, 0 filled by FST")
                else:
                    print(f"  fully covered ({diff.old_analysis_count} analyses)")
            else:
                diff = process_utterance_full(utt, i, transliterator, args.max_window)
                mr = diff.merge_result
                reseg = _get_span_reseg(mr)
                reseg_n = sum(len(olds) for olds, _ in reseg)
                print(f"  old={diff.old_analysis_count} fst={diff.new_analysis_count} "
                      f"kept={mr.total_kept} merged={mr.total_merged} "
                      f"added={mr.total_new} dropped={mr.total_dropped_old}"
                      f"{f' reseg={reseg_n}' if reseg_n else ''}")
        except Exception as e:
            print(f"  ERROR: {e}")
            diff = UtteranceDiff(i, utt.surface or "")
            diff.old_analysis_count = len((utt.stanza.analyses or []) if utt.stanza else [])

        diffs.append(diff)

    elapsed = time.time() - t0
    print()

    # ── Generate report ──
    report = generate_diff_report(diffs, args.mode, elapsed,
                                   corpus_data=corpus_data, start=args.start, end=end)
    print(report)

    # ── Save report ──
    if args.report_dir:
        out_dir = Path(args.report_dir)
    else:
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path("results") / f"{ts}_analyze"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"analyze_{args.mode}.txt"
    report_path.write_text(report, encoding="utf-8")
    print(f"\nReport saved: {report_path}")

    # ── Save corpus ──
    if args.dry_run:
        print("\nDry-run — no changes saved.")
        return

    if args.mode == "full" and not args.merge:
        print("\nFull mode requires --merge to save. Review the report above first.")
        print("Re-run with --merge to apply changes.")
        return

    answer = input("\nSave merged analyses to the database? [y/N]: ").strip().lower()
    if answer in ("y", "yes"):
        print("Saving…", end="", flush=True)
        ok = store.save(corpus_data)
        if ok:
            print(" done ✓")
        else:
            print(" FAILED ✗")
            sys.exit(1)
    else:
        print("Not saved. Changes exist only in memory and will be lost.")


if __name__ == "__main__":
    main()
