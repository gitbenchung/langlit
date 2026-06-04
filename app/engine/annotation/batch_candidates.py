#!/usr/bin/env python3
"""
Batch LLM candidate labelling from the command line.

Usage:
    # Label the first 20 stanzas
    python -m engine.annotation.batch_candidates --n 20

    # Label stanzas 100–149
    python -m engine.annotation.batch_candidates --start 100 --n 50

    # Dry-run (no save prompt)
    python -m engine.annotation.batch_candidates --n 10 --dry-run

    # Use a different model / temperature
    python -m engine.annotation.batch_candidates --n 20 --model gpt-5.4 --temperature 0.2

Run from the app/ directory (or set PYTHONPATH to include it).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

from engine.corpus_stats import compute_corpus_stats, format_corpus_stats

# Ensure app/ is on sys.path so relative imports work
_APP_DIR = Path(__file__).resolve().parent.parent.parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

# ── Force SQLite backend (secrets.toml may say "pickle") ──
# This must happen BEFORE importing storage, which reads the env var at import time.
if "CORPUS_BACKEND" not in os.environ:
    os.environ["CORPUS_BACKEND"] = "sqlite"

# ── Imports from the project ──
from models.linguistic import Corpus, Stanza
from storage import get_corpus_store, BACKEND
from engine.llm.helpers import (
    is_openai_available,
    format_stanza_for_llm,
    call_openai_choose_stanza_candidates,
    DEFAULT_MODEL,
)


# ──────────────────────────────────────────────────────────────────
# Helpers (mirror Discovery.py logic, but without Streamlit)
# ──────────────────────────────────────────────────────────────────

def _ann_status(ann) -> str:
    """Return 'gold', 'candidate', or '' for an annotation."""
    labels = ann.labels or {}
    if labels.get("gold"):
        return "gold"
    if labels.get("candidate"):
        return "candidate"
    return ""


def _analysis_status(analysis) -> str:
    """Return best status across all annotations of an analysis."""
    dominated = ""
    for ann in (analysis.annotations or []):
        s = _ann_status(ann)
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


def _gold_indices(analysis) -> set:
    """Return the set of annotation indices that carry a gold label."""
    return {i for i, ann in enumerate(analysis.annotations or [])
            if (ann.labels or {}).get("gold")}


def _candidate_index(analysis) -> Optional[int]:
    """Return the annotation index that carries a candidate label, or None."""
    for i, ann in enumerate(analysis.annotations or []):
        if (ann.labels or {}).get("candidate"):
            return i
    return None


def _apply_candidate(analysis, chosen_index: int, username: str = "batch_cli"):
    """Set the candidate label on the chosen annotation (clear others)."""
    anns = analysis.annotations or []
    if not (0 <= chosen_index < len(anns)):
        return False
    # Clear existing candidate on all annotations
    for ann in anns:
        if (ann.labels or {}).get("candidate"):
            ann.labels.pop("candidate", None)
            ann.labels.pop("candidate_by", None)
            ann.labels.pop("candidate_at", None)
    # Set candidate on the chosen one
    target = anns[chosen_index]
    target.set_label("candidate", 1)
    target.set_label("candidate_by", username)
    target.set_label("candidate_at", dt.datetime.now().isoformat())
    # Clear any prior declined flag
    md = getattr(analysis, "metadata", None) or {}
    md.pop("candidate_declined", None)
    md.pop("candidate_declined_justification", None)
    md.pop("candidate_declined_at", None)
    setattr(analysis, "metadata", md)
    return True


def _mark_declined(analysis, justification: str = ""):
    """Record that the LLM declined to choose for this analysis."""
    md = getattr(analysis, "metadata", None) or {}
    md["candidate_declined"] = True
    md["candidate_declined_justification"] = justification
    md["candidate_declined_at"] = dt.datetime.now().isoformat()
    setattr(analysis, "metadata", md)


import re as _re

_A_MORPHEME_RE = _re.compile(r"\+\[a\]\+")


def _strip_a_morpheme(meaning: str) -> str:
    """Collapse ``+[a]+`` → ``++`` for equivalence comparison."""
    return _A_MORPHEME_RE.sub("++", meaning)


def _resolve_a_morpheme(analysis, chosen_idx: int) -> int:
    """If the chosen interpretation has an [a]-equivalent sibling, prefer the
    variant **with** ``[a]`` (gold consistently selects it).

    Two interpretations are [a]-equivalent when their meanings become
    identical after collapsing every ``+[a]+`` to ``++``.

    Returns the (possibly adjusted) annotation index to apply.
    """
    anns = analysis.annotations or []
    if not (0 <= chosen_idx < len(anns)):
        return chosen_idx

    chosen_meaning = getattr(
        getattr(anns[chosen_idx], "interpretation", None), "meaning", ""
    )
    if not chosen_meaning:
        return chosen_idx

    chosen_norm = _strip_a_morpheme(chosen_meaning)

    # Already the [a] variant — nothing to resolve
    if "+[a]+" in chosen_meaning:
        return chosen_idx

    # Look for a sibling that (a) has [a] and (b) normalises to the same string
    for i, ann in enumerate(anns):
        if i == chosen_idx:
            continue
        sib_meaning = getattr(
            getattr(ann, "interpretation", None), "meaning", ""
        )
        if "+[a]+" in sib_meaning and _strip_a_morpheme(sib_meaning) == chosen_norm:
            return i  # prefer the [a] variant

    return chosen_idx


# ──────────────────────────────────────────────────────────────────
# Batch processing
# ──────────────────────────────────────────────────────────────────

def process_stanza(utt, idx: int, model: str, temperature: float, username: str,
                   reasoning_effort: str | None = None) -> dict:
    """
    Call the LLM for one stanza and apply candidate labels.

    Returns a result dict with per-analysis outcomes.
    """
    stz = utt.stanza
    if stz is None or not stz.analyses:
        return {"utterance_id": idx, "status": "skip", "reason": "no analyses"}

    gloss = utt.gloss
    if not gloss:
        return {"utterance_id": idx, "status": "skip", "reason": "no gloss"}

    analyses_data = format_stanza_for_llm(stz)
    if not analyses_data:
        return {"utterance_id": idx, "status": "skip", "reason": "no interpretations"}

    # ── Auto-select single-interpretation analyses ──
    auto_applied = 0
    llm_analyses = []
    for ad in analyses_data:
        if ad.get("auto_selected"):
            a_id = ad["analysis_id"]
            if 0 <= a_id < len(stz.analyses):
                _apply_candidate(stz.analyses[a_id], ad["interpretations"][0]["index"], username=username)
                auto_applied += 1
        else:
            llm_analyses.append(ad)

    # If everything was auto-selected, skip LLM call entirely
    if not llm_analyses:
        return {
            "utterance_id": idx, "status": "ok",
            "applied": auto_applied, "auto_applied": auto_applied,
            "declined": 0, "skipped": [], "n_analyses": len(analyses_data),
        }

    result = call_openai_choose_stanza_candidates(
        gloss=gloss,
        analyses_data=llm_analyses,
        model=model,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
    )

    if not result:
        return {"utterance_id": idx, "status": "error", "reason": "LLM returned None",
                "auto_applied": auto_applied}

    choices = result.get("choices", [])
    applied = auto_applied
    declined = 0
    skipped_details = []

    for ch in choices:
        a_id = ch.get("analysis_id")
        c_idx = ch.get("chosen_index")
        just = ch.get("justification", "")

        try:
            a_id = int(a_id) if a_id is not None else None
        except (TypeError, ValueError):
            skipped_details.append(f"analysis_id={a_id!r}: not int")
            continue
        try:
            c_idx = int(c_idx) if c_idx is not None else None
        except (TypeError, ValueError):
            skipped_details.append(f"chosen_index={c_idx!r}: not int")
            continue

        if a_id is None or c_idx is None:
            skipped_details.append(f"a_id={a_id}, c_idx={c_idx}: None")
            continue

        if not (0 <= a_id < len(stz.analyses)):
            skipped_details.append(f"a_id={a_id}: out of range")
            continue

        if c_idx == -1:
            _mark_declined(stz.analyses[a_id], just)
            declined += 1
            continue

        anns = stz.analyses[a_id].annotations or []
        if not (0 <= c_idx < len(anns)):
            skipped_details.append(f"a_id={a_id}, c_idx={c_idx}: index out of range")
            continue

        # Resolve [a]-morpheme equivalents: prefer the [a] variant
        c_idx = _resolve_a_morpheme(stz.analyses[a_id], c_idx)

        _apply_candidate(stz.analyses[a_id], c_idx, username=username)
        applied += 1

    return {
        "utterance_id": idx,
        "status": "ok",
        "applied": applied,
        "declined": declined,
        "skipped": skipped_details,
        "n_analyses": len(analyses_data),
    }


# ──────────────────────────────────────────────────────────────────
# Report generation
# ──────────────────────────────────────────────────────────────────

def generate_report(corpus_data: list, start: int, end: int) -> str:
    """
    Build a detailed agreement report for utterances[start:end].

    Reports on:
    - Per-analysis gold/candidate co-occurrence
    - Null/NA/empty breakdowns
    - Stanza-level 100% match rate
    """
    lines = []
    lines.append("=" * 72)
    lines.append("  CANDIDATE / GOLD AGREEMENT REPORT")
    lines.append(f"  Utterances {start}–{end - 1}  ({end - start} stanzas)")
    lines.append("=" * 72)
    lines.append("")

    # ── Counters ──
    total_stanzas = 0
    stanzas_with_analyses = 0
    stanzas_100_match = 0       # every analysis has gold==candidate
    stanzas_any_disagree = 0
    stanzas_incomplete = 0      # at least one analysis missing gold or candidate

    total_analyses = 0
    analyses_gold_only = 0
    analyses_candidate_only = 0
    analyses_both = 0
    analyses_agree = 0
    analyses_disagree = 0
    analyses_neither = 0
    analyses_declined = 0

    # Per-utterance detail rows
    detail_rows = []

    for i in range(start, min(end, len(corpus_data))):
        utt = corpus_data[i]
        stz = utt.stanza
        total_stanzas += 1

        analyses = getattr(stz, "analyses", []) or [] if stz else []
        if not analyses:
            detail_rows.append((i, "—", "—", "—", "no analyses"))
            continue
        stanzas_with_analyses += 1

        all_match = True
        any_incomplete = False
        utt_details = []

        for a_idx, a in enumerate(analyses):
            total_analyses += 1
            g_idxs = _gold_indices(a)
            c_idx = _candidate_index(a)
            md = getattr(a, "metadata", None) or {}
            is_declined = bool(md.get("candidate_declined"))

            g_str = ",".join(str(x) for x in sorted(g_idxs)) if g_idxs else "∅"
            c_str = str(c_idx) if c_idx is not None else ("⏭" if is_declined else "∅")

            has_gold = bool(g_idxs)
            has_cand = c_idx is not None

            if has_gold and has_cand:
                analyses_both += 1
                if c_idx in g_idxs:
                    analyses_agree += 1
                    match_str = "✅"
                else:
                    analyses_disagree += 1
                    match_str = "❌"
                    all_match = False
            elif has_gold and not has_cand:
                analyses_gold_only += 1
                match_str = "gold-only"
                all_match = False
                any_incomplete = True
            elif not has_gold and has_cand:
                analyses_candidate_only += 1
                match_str = "cand-only"
                all_match = False
                any_incomplete = True
            elif is_declined:
                analyses_declined += 1
                match_str = "declined"
                all_match = False
                any_incomplete = True
            else:
                analyses_neither += 1
                match_str = "∅/∅"
                all_match = False
                any_incomplete = True

            utt_details.append(f"  A{a_idx}: gold={g_str}  cand={c_str}  → {match_str}")

        if all_match and not any_incomplete and len(analyses) > 0:
            # All analyses have both labels and they agree
            if all(_gold_indices(a) and _candidate_index(a) is not None
                   for a in analyses):
                stanzas_100_match += 1
            else:
                stanzas_incomplete += 1
                any_incomplete = True
        if any_incomplete:
            stanzas_incomplete += 1
        elif not all_match:
            stanzas_any_disagree += 1

        detail_rows.append((i, len(analyses), utt_details))

    # ── Summary section ──
    lines.append("─" * 72)
    lines.append("  SUMMARY")
    lines.append("─" * 72)
    lines.append(f"  Stanzas examined:       {total_stanzas}")
    lines.append(f"  Stanzas with analyses:  {stanzas_with_analyses}")
    lines.append(f"  Total analyses:         {total_analyses}")
    lines.append("")

    lines.append("  ┌─────────────────────────────────────────────────────┐")
    lines.append("  │  ANALYSIS-LEVEL BREAKDOWN                          │")
    lines.append("  ├─────────────────────────────────────────────────────┤")
    lines.append(f"  │  Both gold & candidate:   {analyses_both:>5}                   │")
    lines.append(f"  │    ✅ Agree (same index):  {analyses_agree:>5}                   │")
    lines.append(f"  │    ❌ Disagree:            {analyses_disagree:>5}                   │")
    lines.append(f"  │  Gold only (no cand):     {analyses_gold_only:>5}                   │")
    lines.append(f"  │  Candidate only (no gold):{analyses_candidate_only:>5}                   │")
    lines.append(f"  │  Declined by LLM:         {analyses_declined:>5}                   │")
    lines.append(f"  │  Neither (∅/∅):           {analyses_neither:>5}                   │")
    lines.append("  └─────────────────────────────────────────────────────┘")
    lines.append("")

    if analyses_both > 0:
        pct = analyses_agree / analyses_both * 100
        lines.append(f"  Agreement rate (where both exist): {analyses_agree}/{analyses_both} = {pct:.1f}%")
    else:
        lines.append("  Agreement rate: N/A (no analyses have both gold and candidate)")
    lines.append("")

    # ── Stanza-level 100% match ──
    lines.append("  ┌─────────────────────────────────────────────────────┐")
    lines.append("  │  STANZA-LEVEL 100% MATCH                           │")
    lines.append("  ├─────────────────────────────────────────────────────┤")
    lines.append(f"  │  Stanzas where EVERY analysis has gold==candidate: │")
    if stanzas_with_analyses > 0:
        s_pct = stanzas_100_match / stanzas_with_analyses * 100
        lines.append(f"  │    {stanzas_100_match:>4} / {stanzas_with_analyses:<4}  ({s_pct:.1f}%)"
                     + " " * max(0, 30 - len(f"    {stanzas_100_match:>4} / {stanzas_with_analyses:<4}  ({s_pct:.1f}%)")) + "│")
    else:
        lines.append(f"  │    0 / 0  (N/A)                                   │")
    lines.append(f"  │  Stanzas with at least one disagreement:           │")
    lines.append(f"  │    {stanzas_any_disagree:>4}                                            │")
    lines.append(f"  │  Stanzas incomplete (missing gold or candidate):   │")
    lines.append(f"  │    {stanzas_incomplete:>4}                                            │")
    lines.append("  └─────────────────────────────────────────────────────┘")
    lines.append("")

    # ── Null / NA / Empty breakdown ──
    lines.append("─" * 72)
    lines.append("  NULL / EMPTY BREAKDOWN")
    lines.append("─" * 72)
    n_no_gloss = sum(1 for i in range(start, min(end, len(corpus_data)))
                     if not corpus_data[i].gloss)
    n_no_stanza = sum(1 for i in range(start, min(end, len(corpus_data)))
                      if corpus_data[i].stanza is None)
    n_no_analyses = sum(1 for i in range(start, min(end, len(corpus_data)))
                        if corpus_data[i].stanza and not (corpus_data[i].stanza.analyses or []))
    n_no_interps = 0
    for i in range(start, min(end, len(corpus_data))):
        stz = corpus_data[i].stanza
        if stz:
            for a in (stz.analyses or []):
                if not (a.interpretations or frozenset()):
                    n_no_interps += 1
    lines.append(f"  Utterances with no gloss:           {n_no_gloss}")
    lines.append(f"  Utterances with stanza=None:        {n_no_stanza}")
    lines.append(f"  Utterances with empty analyses[]:   {n_no_analyses}")
    lines.append(f"  Analyses with no interpretations:   {n_no_interps}")
    lines.append("")

    # ── Per-utterance detail ──
    lines.append("─" * 72)
    lines.append("  PER-UTTERANCE DETAIL")
    lines.append("─" * 72)
    for row in detail_rows:
        if len(row) == 5:
            # (i, "—", "—", "—", reason)
            i, _, _, _, reason = row
            lines.append(f"  Utt {i:>4}: {reason}")
        else:
            i, n_a, utt_details = row
            lines.append(f"  Utt {i:>4}: {n_a} analysis/analyses")
            for d in utt_details:
                lines.append(f"    {d}")
    lines.append("")

    # ── Corpus annotation snapshot (mirrors Discovery sidebar) ──
    stats = compute_corpus_stats(corpus_data, start=start, end=end)
    lines.extend(format_corpus_stats(stats))

    lines.append("=" * 72)
    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Batch LLM candidate labelling for corpus stanzas.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--n", type=int, required=True,
                        help="Number of stanzas to process")
    parser.add_argument("--start", type=int, default=0,
                        help="Starting utterance index (default: 0)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"OpenAI model to use (default: {DEFAULT_MODEL})")
    parser.add_argument("--temperature", type=float, default=0.1,
                        help="Sampling temperature (default: 0.1)")
    parser.add_argument("--username", type=str, default="batch_cli",
                        help="Username to record in candidate_by (default: batch_cli)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run without prompting to save")
    parser.add_argument("--reasoning", type=str, default=None,
                        choices=["low", "medium", "high"],
                        help="Enable reasoning via Responses API (low/medium/high)")
    parser.add_argument("--report-only", action="store_true",
                        help="Skip LLM calls; just print the agreement report for the range")
    parser.add_argument("--load-gdrive", action="store_true",
                        help="Download the .db from Google Drive before starting")
    args = parser.parse_args()

    # ── Load corpus ──
    print(f"Loading corpus from {BACKEND.upper()} backend…")
    store = get_corpus_store()
    print(f"  DB path: {store.db_path}" if hasattr(store, "db_path") else "")

    if args.load_gdrive:
        print("  Downloading .db from Google Drive…", end="", flush=True)
        ok, msg = store.load_from_gdrive()
        if ok:
            print(" done ✓")
        else:
            print(f" FAILED: {msg}")
            sys.exit(1)

    corpus_data = store.load()
    if not corpus_data:
        print("ERROR: Corpus is empty or failed to load.")
        sys.exit(1)
    print(f"  Loaded {len(corpus_data)} utterances.")

    end = min(args.start + args.n, len(corpus_data))
    if args.start >= len(corpus_data):
        print(f"ERROR: --start {args.start} is beyond corpus length ({len(corpus_data)}).")
        sys.exit(1)
    print(f"  Processing utterances {args.start}–{end - 1} ({end - args.start} stanzas).")
    print()

    # ── Report-only mode ──
    if args.report_only:
        report = generate_report(corpus_data, args.start, end)
        print(report)
        return

    # ── Check OpenAI ──
    if not is_openai_available():
        print("ERROR: OpenAI is not available. Set OPENAI_API_KEY or configure")
        print("       .streamlit/secrets.toml with [openai] api_key.")
        sys.exit(1)

    # ── Process stanzas ──
    results = []
    total_applied = 0
    total_declined = 0
    total_errors = 0
    total_skipped = 0

    for i in range(args.start, end):
        utt = corpus_data[i]
        label = f"[{i:>4}/{end - 1}]"
        surface_preview = (utt.surface or "")[:50]
        print(f"  {label}  {surface_preview!r}…", end="", flush=True)
        t0 = time.time()
        res = process_stanza(utt, i, args.model, args.temperature, args.username,
                            reasoning_effort=args.reasoning)
        elapsed = time.time() - t0
        results.append(res)

        status = res["status"]
        if status == "ok":
            total_applied += res.get("applied", 0)
            total_declined += res.get("declined", 0)
            n_a = res.get("n_analyses", 0)
            print(f"  ✓ {res['applied']}/{n_a} applied, {res['declined']} declined  ({elapsed:.1f}s)")
            if res.get("skipped"):
                for s in res["skipped"]:
                    print(f"           ⚠ {s}")
        elif status == "skip":
            total_skipped += 1
            print(f"  ⏭ {res.get('reason', '?')}")
        else:
            total_errors += 1
            print(f"  ✗ {res.get('reason', '?')}  ({elapsed:.1f}s)")

    # ── Processing summary ──
    print()
    print("─" * 60)
    print(f"  Processing complete.")
    print(f"    Candidates applied: {total_applied}")
    print(f"    LLM declined:       {total_declined}")
    print(f"    Skipped:            {total_skipped}")
    print(f"    Errors:             {total_errors}")
    print("─" * 60)
    print()

    # ── Agreement report ──
    report = generate_report(corpus_data, args.start, end)
    print(report)

    # ── Save prompt ──
    if args.dry_run:
        print("(Dry-run mode — not saving.)")
        return

    if total_applied == 0 and total_declined == 0:
        print("Nothing to save (no candidates were applied).")
        return

    answer = input("\nSave candidates to the database? [y/N]: ").strip().lower()
    if answer in ("y", "yes"):
        print("Saving…", end="", flush=True)
        ok = store.save(corpus_data)
        if ok:
            print(" done ✓")
        else:
            print(" FAILED ✗")
            sys.exit(1)
    else:
        print("Not saved. Candidates exist only in memory and will be lost.")


if __name__ == "__main__":
    main()
