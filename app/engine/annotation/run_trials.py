#!/usr/bin/env python3
"""
Run candidate-labelling trials across multiple model × reasoning configurations.

Produces:
  - One report file per trial in  results/<timestamp>/
  - A summary table (printed + saved as summary.txt and summary.csv)

Usage (from app/):
    python -m engine.annotation.run_trials
    python -m engine.annotation.run_trials --resume results/20260315_144546
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import io
import os
import re
import signal
import sys
import time
from pathlib import Path

# ── Ensure app/ on sys.path ──
_APP_DIR = Path(__file__).resolve().parent.parent.parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

# Force SQLite
if "CORPUS_BACKEND" not in os.environ:
    os.environ["CORPUS_BACKEND"] = "sqlite"

from storage import get_corpus_store, BACKEND
from engine.annotation.batch_candidates import (
    process_stanza,
    generate_report,
    _gold_indices,
    _candidate_index,
)
from engine.llm.helpers import is_openai_available

# ──────────────────────────────────────────────────────────────────
# Trial definitions
# ──────────────────────────────────────────────────────────────────

TRIALS = [
    # (label,            model,           reasoning_effort)
    ("gpt-5.4_none",     "gpt-5.4",      None),
    ("gpt-5.4_low",      "gpt-5.4",      "low"),
    ("gpt-5.4_medium",   "gpt-5.4",      "medium"),
    ("gpt-5.4_high",     "gpt-5.4",      "high"),
    ("o4-mini_low",      "o4-mini",       "low"),
    ("o4-mini_medium",   "o4-mini",       "medium"),
    ("o4-mini_high",     "o4-mini",       "high"),
    ("gpt-5-nano_none",   "gpt-5-nano", None),
    ("gpt-5-nano_low",    "gpt-5-nano", "low"),
    ("gpt-5-nano_medium", "gpt-5-nano", "medium"),
    ("gpt-5-nano_high",   "gpt-5-nano", "high"),
]

N_UTTERANCES = 25
START = 0
TEMPERATURE = 0.1
USERNAME = "trial_runner"
PER_CALL_TIMEOUT = 300  # seconds – hard kill per utterance

# ──────────────────────────────────────────────────────────────────
# Metrics extraction
# ──────────────────────────────────────────────────────────────────

def compute_metrics(corpus_data: list, start: int, end: int) -> dict:
    """Compute agreement metrics for corpus_data[start:end]."""
    total_analyses = 0
    analyses_both = 0
    analyses_agree = 0
    analyses_disagree = 0
    analyses_gold_only = 0
    analyses_candidate_only = 0
    analyses_declined = 0
    analyses_neither = 0

    stanzas_examined = 0
    stanzas_with_analyses = 0
    stanzas_100_match = 0
    stanzas_any_disagree = 0
    stanzas_incomplete = 0

    for i in range(start, min(end, len(corpus_data))):
        utt = corpus_data[i]
        stz = utt.stanza
        stanzas_examined += 1

        analyses = getattr(stz, "analyses", []) or [] if stz else []
        if not analyses:
            continue
        stanzas_with_analyses += 1

        all_match = True
        any_incomplete = False

        for a in analyses:
            total_analyses += 1
            g_idxs = _gold_indices(a)
            c_idx = _candidate_index(a)
            md = getattr(a, "metadata", None) or {}
            is_declined = bool(md.get("candidate_declined"))

            has_gold = bool(g_idxs)
            has_cand = c_idx is not None

            if has_gold and has_cand:
                analyses_both += 1
                if c_idx in g_idxs:
                    analyses_agree += 1
                else:
                    analyses_disagree += 1
                    all_match = False
            elif has_gold and not has_cand:
                analyses_gold_only += 1
                all_match = False
                any_incomplete = True
            elif not has_gold and has_cand:
                analyses_candidate_only += 1
                all_match = False
                any_incomplete = True
            elif is_declined:
                analyses_declined += 1
                all_match = False
                any_incomplete = True
            else:
                analyses_neither += 1
                all_match = False
                any_incomplete = True

        if all_match and not any_incomplete and len(analyses) > 0:
            if all(_gold_indices(a) and _candidate_index(a) is not None for a in analyses):
                stanzas_100_match += 1
            else:
                stanzas_incomplete += 1
        elif any_incomplete:
            stanzas_incomplete += 1
        elif not all_match:
            stanzas_any_disagree += 1

    agree_rate = (analyses_agree / analyses_both * 100) if analyses_both else 0.0
    stanza_match_rate = (stanzas_100_match / stanzas_with_analyses * 100) if stanzas_with_analyses else 0.0

    return {
        "total_analyses": total_analyses,
        "both": analyses_both,
        "agree": analyses_agree,
        "disagree": analyses_disagree,
        "gold_only": analyses_gold_only,
        "cand_only": analyses_candidate_only,
        "declined": analyses_declined,
        "neither": analyses_neither,
        "agree_rate": agree_rate,
        "stanzas_examined": stanzas_examined,
        "stanzas_with_analyses": stanzas_with_analyses,
        "stanzas_100_match": stanzas_100_match,
        "stanza_match_rate": stanza_match_rate,
    }


# ──────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run candidate-labelling trials")
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to existing results directory to resume (skips completed trials)",
    )
    args = parser.parse_args()

    if not is_openai_available():
        print("ERROR: OpenAI not available. Set OPENAI_API_KEY.")
        sys.exit(1)

    # ── Load corpus once ──
    print(f"Loading corpus from {BACKEND.upper()} backend…")
    store = get_corpus_store()
    corpus_data = store.load()
    if not corpus_data:
        print("ERROR: corpus empty.")
        sys.exit(1)
    print(f"  {len(corpus_data)} utterances loaded.\n")

    end = min(START + N_UTTERANCES, len(corpus_data))

    # ── Output directory (resume or new) ──
    if args.resume:
        out_dir = Path(args.resume)
        if not out_dir.exists():
            print(f"ERROR: resume directory {out_dir} not found.")
            sys.exit(1)
        print(f"Resuming in: {out_dir}")
    else:
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path("results") / ts
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results directory: {out_dir}\n")

    # ── Run trials ──
    summary_rows = []

    # Load any existing CSV rows for resume
    existing_csv: dict[str, dict] = {}
    csv_path_check = out_dir / "summary.csv"
    if args.resume and csv_path_check.exists():
        with open(csv_path_check, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                existing_csv[row["label"]] = row

    for trial_idx, (label, model, reasoning) in enumerate(TRIALS, 1):
        reasoning_str = reasoning or "none"

        # ── Skip completed trials when resuming ──
        report_path = out_dir / f"{label}.txt"
        if args.resume and report_path.exists():
            print(f"  TRIAL {trial_idx}/{len(TRIALS)}: {model}  reasoning={reasoning_str}  ⏩ SKIPPED (report exists)")
            if label in existing_csv:
                row = existing_csv[label]
                # Convert numeric fields back from strings
                for k in row:
                    if k not in ("label", "model", "reasoning"):
                        try:
                            row[k] = float(row[k]) if "." in str(row[k]) else int(row[k])
                        except (ValueError, TypeError):
                            pass
                summary_rows.append(row)
            continue

        print("=" * 70)
        print(f"  TRIAL {trial_idx}/{len(TRIALS)}: {model}  reasoning={reasoning_str}")
        print("=" * 70)

        # Deep copy so candidate labels don't bleed between trials
        trial_data = copy.deepcopy(corpus_data)

        t0 = time.time()
        applied_total = 0
        declined_total = 0
        errors_total = 0
        skipped_total = 0

        for i in range(START, end):
            utt = trial_data[i]
            surface = (utt.surface or "")[:40]
            print(f"  [{i:>3}] {surface!r}…", end="", flush=True)

            # Hard timeout per utterance to prevent infinite hangs
            def _timeout_handler(signum, frame):
                raise TimeoutError(f"process_stanza timed out after {PER_CALL_TIMEOUT}s")
            old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(PER_CALL_TIMEOUT)
            try:
                res = process_stanza(
                    utt, i,
                    model=model,
                    temperature=TEMPERATURE,
                    username=USERNAME,
                    reasoning_effort=reasoning,
                )
            except TimeoutError as te:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)
                errors_total += 1
                print(f"  ⏱ TIMEOUT ({te})")
                continue
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)
            status = res["status"]
            if status == "ok":
                applied_total += res.get("applied", 0)
                declined_total += res.get("declined", 0)
                a_count = res.get("n_analyses", 0)
                print(f"  ✓ {res['applied']}/{a_count}")
            elif status == "skip":
                skipped_total += 1
                print(f"  ⏭ {res.get('reason')}")
            else:
                errors_total += 1
                print(f"  ✗ {res.get('reason')}")

        elapsed = time.time() - t0

        # ── Generate report ──
        report = generate_report(trial_data, START, end)
        report_path = out_dir / f"{label}.txt"
        report_path.write_text(report, encoding="utf-8")
        print(f"\n  Report saved: {report_path}")

        # ── Compute metrics ──
        m = compute_metrics(trial_data, START, end)
        m["label"] = label
        m["model"] = model
        m["reasoning"] = reasoning_str
        m["elapsed_s"] = round(elapsed, 1)
        m["applied"] = applied_total
        m["declined_llm"] = declined_total
        m["errors"] = errors_total
        summary_rows.append(m)

        print(f"  Agree: {m['agree']}/{m['both']}  ({m['agree_rate']:.1f}%)  "
              f"Stanza 100%: {m['stanzas_100_match']}/{m['stanzas_with_analyses']}  "
              f"Time: {elapsed:.1f}s\n")

    # ── Summary table ──
    print("\n" + "=" * 100)
    print("  SUMMARY")
    print("=" * 100)

    hdr = f"{'Trial':<24} {'Model':<16} {'Reas.':<7} {'Analyses':>8} {'Both':>5} " \
          f"{'Agree':>6} {'Disagr':>6} {'Rate':>7} {'Stanza%':>8} {'Time(s)':>8}"
    sep = "─" * len(hdr)
    print(hdr)
    print(sep)
    for r in summary_rows:
        print(
            f"{r['label']:<24} {r['model']:<16} {r['reasoning']:<7} "
            f"{r['total_analyses']:>8} {r['both']:>5} "
            f"{r['agree']:>6} {r['disagree']:>6} "
            f"{r['agree_rate']:>6.1f}% "
            f"{r['stanza_match_rate']:>6.1f}% "
            f"{r['elapsed_s']:>8}"
        )
    print(sep)
    print()

    # ── Save summary as text ──
    summary_txt = out_dir / "summary.txt"
    buf = io.StringIO()
    buf.write(hdr + "\n" + sep + "\n")
    for r in summary_rows:
        buf.write(
            f"{r['label']:<24} {r['model']:<16} {r['reasoning']:<7} "
            f"{r['total_analyses']:>8} {r['both']:>5} "
            f"{r['agree']:>6} {r['disagree']:>6} "
            f"{r['agree_rate']:>6.1f}% "
            f"{r['stanza_match_rate']:>6.1f}% "
            f"{r['elapsed_s']:>8}\n"
        )
    summary_txt.write_text(buf.getvalue(), encoding="utf-8")

    # ── Save summary as CSV ──
    csv_path = out_dir / "summary.csv"
    fieldnames = [
        "label", "model", "reasoning", "total_analyses", "both",
        "agree", "disagree", "agree_rate", "gold_only", "cand_only",
        "declined", "neither", "stanzas_examined", "stanzas_with_analyses",
        "stanzas_100_match", "stanza_match_rate", "applied", "declined_llm",
        "errors", "elapsed_s",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(summary_rows)

    print(f"  Summary saved: {summary_txt}")
    print(f"  CSV saved:     {csv_path}")
    print(f"  Reports dir:   {out_dir}")
    print()


if __name__ == "__main__":
    main()
