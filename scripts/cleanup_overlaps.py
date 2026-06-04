#!/usr/bin/env python3
"""
One-time cleanup: remove overlapping analyses from every stanza in the corpus.

For each stanza, applies the greedy longest-span-first algorithm from
``remove_overlapping_analyses()`` so that no two analyses share a token index.

Usage (from project root):
    # Dry-run — report what would change, don't save
    python scripts/cleanup_overlaps.py

    # Actually save changes
    python scripts/cleanup_overlaps.py --save

    # Show detail for a specific utterance
    python scripts/cleanup_overlaps.py --utt 417
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# ── Ensure app/ on sys.path ──
_ROOT = Path(__file__).resolve().parent.parent
_APP_DIR = _ROOT / "app"
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))
os.chdir(_APP_DIR)

if "CORPUS_BACKEND" not in os.environ:
    os.environ["CORPUS_BACKEND"] = "sqlite"

from models.linguistic import Analysis, Stanza
from storage import get_corpus_store
from engine.fst import remove_overlapping_analyses


def _fmt_analysis(a: Analysis) -> str:
    interps = ", ".join(str(i) for i in (a.interpretations or []))
    return f"  [{a.start}:{a.end}] {interps}"


def cleanup_corpus(*, save: bool = False, show_utt: int | None = None):
    store = get_corpus_store()
    utterances = store.load()   # returns list[Utterance]

    total_removed = 0
    utts_changed = 0

    for idx, utt in enumerate(utterances):
        stz = utt.stanza
        if not stz or not stz.analyses:
            continue

        old = list(stz.analyses)
        new = remove_overlapping_analyses(old)

        removed = len(old) - len(new)
        if removed == 0 and show_utt != idx:
            continue

        if removed > 0:
            total_removed += removed
            utts_changed += 1

        # Determine which analyses were dropped
        new_set = set(id(a) for a in new)
        dropped = [a for a in old if id(a) not in new_set]

        if show_utt is not None and show_utt != idx:
            continue

        print(f"\n{'='*60}")
        print(f"UTT #{idx}: {utt.surface[:80]}...")
        print(f"  Tokens: {stz.surface}")
        print(f"  Before: {len(old)} analyses  →  After: {len(new)} analyses  (−{removed})")
        if dropped:
            print("  Dropped:")
            for a in dropped:
                print(f"    {_fmt_analysis(a)}")
        if show_utt == idx:
            print("  Kept:")
            for a in new:
                print(f"    {_fmt_analysis(a)}")

        if save:
            stz.analyses = new

    print(f"\n{'='*60}")
    print(f"Summary: {total_removed} overlapping analyses removed across {utts_changed} utterances")
    if save:
        store.save(utterances)
        print("✓ Corpus saved.")
    else:
        print("(dry-run — pass --save to persist changes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Remove overlapping analyses from the corpus.")
    parser.add_argument("--save", action="store_true", help="Persist changes to the database")
    parser.add_argument("--utt", type=int, default=None, help="Show detail for a specific utterance index")
    args = parser.parse_args()
    cleanup_corpus(save=args.save, show_utt=args.utt)
