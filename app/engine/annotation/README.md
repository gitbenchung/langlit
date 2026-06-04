# engine/annotation — Batch Annotation Tools

Command-line tools for corpus-wide FST analysis and LLM candidate labelling.

All scripts are run as Python modules from the `app/` directory:

```bash
cd app/
python -m engine.annotation.batch_analyze --mode gap-fill --n 25
python -m engine.annotation.batch_candidates --n 20
python -m engine.annotation.run_trials
```

## Scripts

| Script | Lines | Purpose |
|--------|-------|---------|
| `batch_analyze.py` | ~745 | Batch FST morphological analysis. Two modes: **gap-fill** (only uncovered spans) and **full** (re-analyze everything with diff report). Produces analyses via sliding-window FST lookup. |
| `batch_candidates.py` | ~643 | Batch LLM candidate labelling. Sends morphological analyses to an LLM for interpretation labelling (morph boundaries, glosses). Supports model/temperature configuration. |
| `run_trials.py` | ~373 | Run candidate-labelling trials across multiple model × reasoning configurations. Produces per-trial reports in `app/results/<timestamp>/` and a summary table. |

## Moved to `scripts/`

- `cleanup_overlaps.py` — Corpus cleanup: removes overlapping
  analyses from every stanza using greedy longest-span-first. Now at
  `scripts/cleanup_overlaps.py`.