# scripts/ — Utility Scripts
All scripts should be run from the **workspace root** (`langlit/`).

## Scripts

| Script | Purpose |
|--------|---------|
| `pipe_to_clean_lexc.py` | Convert pipe-format `.lexc` (with `gloss\|surface` upper side) to clean/down two-level `.lexc` (tags-only upper side). |
| `merge_lexc.py` | Merge pipe-format and clean/down `.lexc` files, enriching comments and appending entries unique to either side. |
| `mask_corpus.py` | Produce a masked copy of a corpus DB, replacing surface forms with opaque tokens while preserving morphological structure. |
| `cleanup_overlaps.py` | Remove overlapping analyses from every stanza using greedy longest-span-first. |

## Running

```bash
# Convert pipe-format lexc to clean/down lexc
python scripts/pipe_to_clean_lexc.py < languages/LANG/fst/grammar.lexc \
                                     > languages/LANG/fst/grammar_down.lexc

# Merge pipe and clean lexc files (dry-run by default)
python scripts/merge_lexc.py \
    languages/LANG/fst/grammar.lexc \
    languages/LANG/fst/grammar_down.lexc \
    -o languages/LANG/fst/grammar_unified.lexc \
    --report merge_report.txt [--dry-run]

# Mask a corpus DB (replaces surface forms with opaque tokens)
python scripts/mask_corpus.py [--db path/to/corpus.db] [--output masked_corpus.db]

# Corpus overlap cleanup (dry-run by default; --save to persist)
python scripts/cleanup_overlaps.py
python scripts/cleanup_overlaps.py --utt 5 --save
```
