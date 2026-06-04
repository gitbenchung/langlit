"""
Masking Tokenizer — produce a masked copy of a language corpus DB.

Creates ``masked_{language}.db`` in which all surface phonological content
is replaced by category-prefixed opaque tokens (PFX_001, ROOT_042, SFX_007,
UNK_003, …) while **preserving** all morphological structure: interpretations,
analyses, gold/candidate annotations, utterance glosses, and tags/meanings.

The masking process:

1. **Inventory phase** — scan all interpretations (preferring gold annotations)
   to build a morph-form inventory, classify each form as PFX/ROOT/SFX/INF,
   and assign a stable mask token.

2. **Alignment phase** — for each analyzed token span, replace the
   ``morphologics`` field by substituting each morph form with its mask.

3. **Unknown-token phase** — for surface tokens not covered by any analysis,
   run a greedy longest-match scan using the known morph inventory.  Residual
   characters get unique UNK tokens.

4. **Write phase** — copy the full DB schema, replacing surface fields with
   masked equivalents.  Produce ``mask_key.json`` for reversibility.

Usage::

    python scripts/mask_corpus.py [--db path/to/corpus.db] [--output masked_corpus.db]
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Add app/ to path so we can import models & storage
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_APP_DIR = _SCRIPT_DIR.parent / "app"
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from models.linguistic import Interpretation, Annotation, Analysis, Stanza, Utterance
from storage.sqlite_backend import SqliteCorpusStore, _CORPUS_SCHEMA


# ===================================================================
# Data structures
# ===================================================================

@dataclass
class MorphInfo:
    """Metadata about a known morph form."""
    form: str
    category: str           # PFX, ROOT, SFX, INF
    mask_token: str         # e.g. "PFX_001"
    meanings: set[str] = field(default_factory=set)
    total_count: int = 0


@dataclass
class MaskKey:
    """Full reversibility key."""
    morphs: dict[str, dict]          # mask_token -> {form, category, meanings}
    unknowns: dict[str, str]         # UNK_nnn -> surface chunk
    whole_words: dict[str, str]      # WORD_nnn -> full word
    version: str = "1.0"

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "morphs": self.morphs,
            "unknowns": self.unknowns,
            "whole_words": self.whole_words,
        }


# ===================================================================
# Phase 1: Build morph inventory from corpus
# ===================================================================

def _classify_morph(
    form: str,
    pos_counts: Counter,
    meanings: set[str],
) -> str:
    """Classify a morph form as PFX/ROOT/SFX/INF based on positional evidence."""
    total = sum(pos_counts.values())
    if total == 0:
        return "ROOT"

    has_tag = any(m.startswith("[") for m in meanings)
    has_lexical = any(m and not m.startswith("[") for m in meanings)

    first_pct = pos_counts.get("first", 0) / total
    last_pct = pos_counts.get("last", 0) / total
    only_pct = pos_counts.get("only", 0) / total

    if "<pl>" in form:
        return "INF"
    if only_pct > 0.5 and has_lexical:
        return "ROOT"
    if first_pct > 0.5 and has_tag:
        return "PFX"
    if last_pct > 0.5 and has_tag:
        return "SFX"
    if has_lexical and not has_tag:
        return "ROOT"
    if has_tag and not has_lexical:
        return "PFX" if first_pct >= last_pct else "SFX"
    if first_pct > 0.4:
        return "PFX"
    if last_pct > 0.4:
        return "SFX"
    return "ROOT"


def build_morph_inventory(corpus: list[Utterance]) -> dict[str, MorphInfo]:
    """Scan the corpus and build a classified morph inventory.

    Returns a dict mapping morph-form string → MorphInfo.
    """
    # Gather positional and meaning evidence
    pos_counts: dict[str, Counter] = defaultdict(Counter)
    meanings_map: dict[str, set[str]] = defaultdict(set)

    for utt in corpus:
        if not utt.stanza or not utt.stanza.analyses:
            continue
        for a in utt.stanza.analyses:
            if not a.interpretations:
                continue
            for interp in a.interpretations:
                morphs = interp.morphologics.replace("_", "+").split("+")
                glosses = interp.meaning.replace("_", "+").split("+")
                pairs = [
                    (m.strip(), g.strip())
                    for m, g in zip_longest(morphs, glosses, fillvalue="")
                    if m.strip()
                ]
                n = len(pairs)
                for i, (form, gloss) in enumerate(pairs):
                    meanings_map[form].add(gloss)
                    if n == 1:
                        pos_counts[form]["only"] += 1
                    elif i == 0:
                        pos_counts[form]["first"] += 1
                    elif i == n - 1:
                        pos_counts[form]["last"] += 1
                    else:
                        pos_counts[form]["middle"] += 1

    # Classify and assign tokens
    category_counters: dict[str, int] = defaultdict(int)
    inventory: dict[str, MorphInfo] = {}

    for form in sorted(pos_counts.keys()):
        cat = _classify_morph(form, pos_counts[form], meanings_map[form])
        category_counters[cat] += 1
        token = "%s_%03d" % (cat, category_counters[cat])
        inventory[form] = MorphInfo(
            form=form,
            category=cat,
            mask_token=token,
            meanings=meanings_map[form],
            total_count=sum(pos_counts[form].values()),
        )

    return inventory


# ===================================================================
# Phase 2: Masking functions
# ===================================================================

def mask_morphologics(morphologics: str, inventory: dict[str, MorphInfo]) -> str:
    """Replace each morph in a morphologics string with its mask token.

    Preserves ``+`` and ``_`` delimiters exactly.
    """
    # Split on + and _ while keeping delimiters
    # morphologics like "ja+k'makoj+sauj" or "mamey+a+malkuita+_yam+_e"
    parts = re.split(r"([+_])", morphologics)
    masked_parts = []
    for part in parts:
        if part in ("+", "_", ""):
            masked_parts.append(part)
        elif part in inventory:
            masked_parts.append(inventory[part].mask_token)
        else:
            # Unknown morph within an interpretation — shouldn't happen often
            masked_parts.append(part)  # will be caught by whole-word masker
    return "".join(masked_parts)


class GreedyMorphScanner:
    """Scan a normalized surface string and replace known morph substrings with mask tokens.

    Uses a greedy longest-match algorithm left-to-right on the **normalized**
    (stanza) surface.  Original orthographic surface forms are masked at the
    whole-word level using the word-position mapping derived from the stanza.

    Unknown residue chunks get unique UNK_nnn tokens.
    """

    def __init__(self, inventory: dict[str, MorphInfo]):
        self.inventory = inventory
        # Sort forms by length descending for longest-match-first
        self._sorted_forms = sorted(
            inventory.keys(),
            key=lambda f: (-len(f), f),
        )
        # Filter out forms with special chars that aren't useful for scanning
        self._scannable_forms = [
            f for f in self._sorted_forms
            if "<" not in f and len(f) > 0
        ]
        self._unk_map: dict[str, str] = {}   # surface_chunk -> UNK_nnn
        self._unk_counter = 0
        self._word_map: dict[str, str] = {}  # full_word -> WORD_nnn
        self._word_counter = 0

        # Whole-normalized-token → mask cache (built during stanza masking)
        self._token_mask_cache: dict[str, str] = {}

    def _get_unk_token(self, chunk: str) -> str:
        """Return a consistent UNK token for a surface chunk."""
        if chunk in self._unk_map:
            return self._unk_map[chunk]
        self._unk_counter += 1
        token = "UNK_%03d" % self._unk_counter
        self._unk_map[chunk] = token
        return token

    def _get_word_token(self, word: str) -> str:
        """Return a consistent WORD token for an entirely unknown word."""
        if word in self._word_map:
            return self._word_map[word]
        self._word_counter += 1
        token = "WORD_%03d" % self._word_counter
        self._word_map[word] = token
        return token

    def scan_token(self, surface: str) -> list[str]:
        """Scan a single normalized surface token and return list of mask tokens.

        Uses greedy longest-match with known morph forms.
        """
        if not surface:
            return []

        result = []
        i = 0
        residue_start = None

        while i < len(surface):
            matched = False
            for form in self._scannable_forms:
                flen = len(form)
                if surface[i:i + flen] == form:
                    # Flush any accumulated residue
                    if residue_start is not None:
                        residue = surface[residue_start:i]
                        result.append(self._get_unk_token(residue))
                        residue_start = None
                    result.append(self.inventory[form].mask_token)
                    i += flen
                    matched = True
                    break
            if not matched:
                if residue_start is None:
                    residue_start = i
                i += 1

        # Flush trailing residue
        if residue_start is not None:
            residue = surface[residue_start:]
            result.append(self._get_unk_token(residue))

        return result

    def mask_surface_token(self, surface: str) -> str:
        """Mask a single normalized surface token, returning the masked form."""
        if surface in self._token_mask_cache:
            return self._token_mask_cache[surface]
        tokens = self.scan_token(surface)
        if not tokens:
            masked = self._get_word_token(surface) if surface else ""
        else:
            masked = ".".join(tokens)
        self._token_mask_cache[surface] = masked
        return masked

    def mask_stanza_surface(self, stanza_surface: str) -> str:
        """Mask a stanza surface (normalized, no punctuation).

        Also populates the token_mask_cache for use by mask_utterance_surface.
        """
        if not stanza_surface:
            return ""
        tokens = stanza_surface.split()
        return " ".join(self.mask_surface_token(t) for t in tokens)

    def mask_utterance_surface(
        self,
        utterance_surface: str,
        stanza_surface: Optional[str] = None,
    ) -> str:
        """Mask an utterance surface using the normalized stanza as guide.

        The stanza surface is word-aligned to the utterance by position.
        Each utterance word is replaced by the mask of its corresponding
        normalized stanza token.  Punctuation attached to words is preserved.

        If no stanza_surface is provided, falls back to a direct (less
        accurate) scan on the raw surface.
        """
        if not utterance_surface:
            return ""

        # Split utterance into word tokens, tracking punctuation
        utt_words = utterance_surface.split()

        # If we have the normalized stanza, use positional alignment
        if stanza_surface:
            # Make sure stanza was already scanned (populates cache)
            self.mask_stanza_surface(stanza_surface)

            norm_tokens = stanza_surface.split()
            masked_words = []

            for idx, word in enumerate(utt_words):
                # Separate leading/trailing punctuation
                core = word
                trailing = ""
                while core and core[-1] in ".,;:!?()\"'¿¡":
                    trailing = core[-1] + trailing
                    core = core[:-1]
                leading = ""
                while core and core[0] in ".,;:!?()\"'¿¡":
                    leading += core[0]
                    core = core[1:]

                if idx < len(norm_tokens):
                    # Use the mask of the corresponding normalized token
                    norm_tok = norm_tokens[idx]
                    masked_core = self._token_mask_cache.get(
                        norm_tok,
                        self.mask_surface_token(norm_tok),
                    )
                elif core:
                    # Extra utterance words beyond stanza (shouldn't happen much)
                    masked_core = self.mask_surface_token(core.lower())
                else:
                    masked_core = ""

                masked_words.append(leading + masked_core + trailing)
            return " ".join(masked_words)

        # Fallback: no stanza — do a direct scan (less accurate)
        masked_words = []
        for word in utt_words:
            core = word
            trailing = ""
            while core and core[-1] in ".,;:!?()\"'¿¡":
                trailing = core[-1] + trailing
                core = core[:-1]
            leading = ""
            while core and core[0] in ".,;:!?()\"'¿¡":
                leading += core[0]
                core = core[1:]
            if core:
                masked_core = self.mask_surface_token(core.lower())
            else:
                masked_core = ""
            masked_words.append(leading + masked_core + trailing)
        return " ".join(masked_words)


# ===================================================================
# Phase 3: Produce masked corpus
# ===================================================================

def mask_corpus(
    corpus: list[Utterance],
    inventory: dict[str, MorphInfo],
    scanner: GreedyMorphScanner,
) -> list[Utterance]:
    """Produce a masked copy of the corpus.

    Returns a new list of Utterance objects with masked surfaces.
    """
    masked_utts = []

    for utt in corpus:
        # Determine the normalized stanza surface for alignment
        stanza_surf = utt.stanza.surface if utt.stanza else None

        # Mask utterance-level surface (uses stanza for alignment)
        masked_surface = scanner.mask_utterance_surface(
            utt.surface, stanza_surface=stanza_surf,
        )

        # Mask stanza if present
        masked_stanza = None
        if utt.stanza:
            masked_stanza_surface = scanner.mask_stanza_surface(
                utt.stanza.surface or ""
            )
            masked_analyses = []
            if utt.stanza.analyses:
                for a in utt.stanza.analyses:
                    masked_a_surface = scanner.mask_stanza_surface(
                        a.surface or ""
                    )
                    # Mask interpretations
                    masked_interps = []
                    masked_annotations = []
                    for ann in a.annotations:
                        interp = ann.interpretation
                        m_morphologics = mask_morphologics(
                            interp.morphologics, inventory
                        )
                        m_interp = Interpretation(
                            morphologics=m_morphologics,
                            meaning=interp.meaning,  # PRESERVED
                        )
                        masked_interps.append(m_interp)
                        masked_annotations.append(
                            Annotation(
                                interpretation=m_interp,
                                index=ann.index,
                                labels=dict(ann.labels),  # PRESERVED
                            )
                        )

                    masked_analysis = Analysis(
                        surface=masked_a_surface,
                        start=a.start,     # PRESERVED
                        end=a.end,         # PRESERVED
                        interpretations=frozenset(masked_interps),
                        metadata=dict(a.metadata) if a.metadata else {},
                    )
                    # Inject annotations to match labels
                    masked_analysis.__dict__["annotations"] = masked_annotations
                    masked_analyses.append(masked_analysis)

            masked_stanza = Stanza(
                surface=masked_stanza_surface,
                analyses=masked_analyses,
            )

        masked_utt = Utterance(
            surface=masked_surface,
            gloss=utt.gloss,         # PRESERVED
            stanza=masked_stanza,
            metadata=dict(utt.metadata) if utt.metadata else {},
        )
        masked_utts.append(masked_utt)

    return masked_utts


# ===================================================================
# Phase 4: Write masked DB + key
# ===================================================================

def write_masked_db(
    masked_corpus: list[Utterance],
    output_path: Path,
) -> bool:
    """Write the masked corpus to a new SQLite database."""
    # Remove existing file
    if output_path.exists():
        output_path.unlink()

    store = SqliteCorpusStore(db_path=output_path)
    return store.save(masked_corpus)


def write_mask_key(
    inventory: dict[str, MorphInfo],
    scanner: GreedyMorphScanner,
    output_path: Path,
) -> None:
    """Write the mask key JSON for reversibility."""
    key = MaskKey(
        morphs={
            info.mask_token: {
                "form": info.form,
                "category": info.category,
                "meanings": sorted(info.meanings),
                "count": info.total_count,
            }
            for info in inventory.values()
        },
        unknowns={
            token: chunk
            for chunk, token in scanner._unk_map.items()
        },
        whole_words={
            token: word
            for word, token in scanner._word_map.items()
        },
    )
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(key.to_dict(), f, indent=2, ensure_ascii=False)


# ===================================================================
# Phase 5 (bonus): Unmask — reconstruct original from masked DB + key
# ===================================================================

def load_mask_key(key_path: Path) -> dict:
    """Load a mask key JSON file."""
    with open(key_path, "r", encoding="utf-8") as f:
        return json.load(f)


def unmask_token(masked: str, key: dict) -> str:
    """Unmask a single masked token (e.g. 'PFX_001.ROOT_042.SFX_007')."""
    morph_map = {v["form"]: k for k, v in key["morphs"].items()}
    # Reverse: mask_token -> form
    reverse_morphs = {k: v["form"] for k, v in key["morphs"].items()}
    reverse_unk = key.get("unknowns", {})
    reverse_words = key.get("whole_words", {})

    parts = masked.split(".")
    result = []
    for p in parts:
        if p in reverse_morphs:
            result.append(reverse_morphs[p])
        elif p in reverse_unk:
            result.append(reverse_unk[p])
        elif p in reverse_words:
            result.append(reverse_words[p])
        else:
            result.append(p)
    return "".join(result)


# ===================================================================
# CLI
# ===================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Produce a masked copy of a language corpus database."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Path to the source corpus .db file (default: auto-detect from config)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path for the masked DB (default: masked_{dbname}.db)",
    )
    parser.add_argument(
        "--key",
        type=Path,
        default=None,
        help="Output path for the mask key JSON (default: mask_key.json next to output)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Print detailed progress",
    )
    args = parser.parse_args()

    # Resolve input DB
    db_path = args.db
    if db_path is None:
        try:
            from config import SQLITE_DB_PATH
            db_path = SQLITE_DB_PATH
        except ImportError:
            db_path = Path("app/corpus.db")
    db_path = Path(db_path)

    if not db_path.exists():
        print("Error: database not found at %s" % db_path)
        sys.exit(1)

    # Resolve output paths
    output_path = args.output
    if output_path is None:
        stem = db_path.stem
        output_path = db_path.parent / ("masked_%s.db" % stem)
    output_path = Path(output_path)

    key_path = args.key
    if key_path is None:
        key_path = output_path.parent / "mask_key.json"
    key_path = Path(key_path)

    # Load corpus
    print("Loading corpus from %s ..." % db_path)
    store = SqliteCorpusStore(db_path)
    corpus = store.load()
    print("  %d utterances loaded" % len(corpus))

    # Phase 1: Build inventory
    print("Building morph inventory ...")
    inventory = build_morph_inventory(corpus)
    cats = Counter(m.category for m in inventory.values())
    print("  %d unique morph forms: %s" % (
        len(inventory),
        ", ".join("%s=%d" % (c, n) for c, n in sorted(cats.items())),
    ))

    if args.verbose:
        for form, info in sorted(inventory.items(), key=lambda x: x[1].mask_token):
            print("    %s -> %s  (%s)" % (info.mask_token, repr(form), info.category))

    # Phase 2-3: Mask corpus
    print("Masking corpus ...")
    scanner = GreedyMorphScanner(inventory)
    masked_corpus = mask_corpus(corpus, inventory, scanner)

    # Show some examples
    if args.verbose:
        print("\n  === Sample masked utterances ===")
        for i, (orig, masked) in enumerate(zip(corpus[:5], masked_corpus[:5])):
            print("  [%d] ORIG:   %s" % (i, orig.surface))
            print("       MASKED: %s" % masked.surface)
            print("       GLOSS:  %s" % masked.gloss)
            if masked.stanza and masked.stanza.analyses:
                for a in masked.stanza.analyses[:2]:
                    for ann in a.annotations[:2]:
                        print("         morph: %s" % ann.interpretation.morphologics)
                        print("         mean:  %s" % ann.interpretation.meaning)
                        print("         labels: %s" % ann.labels)
            print()

    # Stats
    n_unk = len(scanner._unk_map)
    n_word = len(scanner._word_map)
    print("  %d UNK residue chunks, %d whole-word unknowns" % (n_unk, n_word))

    # Phase 4: Write outputs
    print("Writing masked DB to %s ..." % output_path)
    ok = write_masked_db(masked_corpus, output_path)
    if ok:
        print("  OK (%s)" % output_path)
    else:
        print("  FAILED")
        sys.exit(1)

    print("Writing mask key to %s ..." % key_path)
    write_mask_key(inventory, scanner, key_path)
    print("  OK (%s)" % key_path)

    # Summary
    print("\nDone!")
    print("  Morphs:   %d tokens (PFX=%d ROOT=%d SFX=%d INF=%d)" % (
        len(inventory),
        cats.get("PFX", 0),
        cats.get("ROOT", 0),
        cats.get("SFX", 0),
        cats.get("INF", 0),
    ))
    print("  Unknowns: %d residue + %d whole-word" % (n_unk, n_word))
    print("  Key file:  %s" % key_path)
    print("  Masked DB: %s" % output_path)


if __name__ == "__main__":
    main()
