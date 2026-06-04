# Data Models

Pure data structures with no I/O, no Streamlit dependencies, and no FST
engine coupling. These classes can be imported anywhere without side effects.

```
models/
  __init__.py       # Re-exports all model classes and constants
  linguistic.py     # Corpus data: Morph, Constituent, Interpretation, etc.
  claims.py         # Claims data: Claim, Evidence, ClaimRevision, constants
```

## Linguistic models (`models/linguistic.py`)

These represent the morphological analysis hierarchy for a corpus.

### Constants

- **`CORPUS_SOURCE_TYPES`** — valid values for `Corpus.source_type`:
  `narrative`, `elicitation`, `conversation`, `ritual`, `song`, `wordlist`,
  `grammar_text`, `other`.
- **`CORPUS_MEDIA`** — valid values for `Corpus.medium`:
  `written`, `oral`, `signed`.

### Class hierarchy

```
Corpus
  name: str                 # Stable identity (matches YAML and DB)
  description: str
  source_type: str          # One of CORPUS_SOURCE_TYPES
  date: str                 # Date or date range (free-form)
  speaker: str              # Primary speaker / consultant
  citation: str             # Bibliographic citation
  variety: str              # Dialect or variety label
  medium: str               # One of CORPUS_MEDIA
  transcriber: str          # Person who transcribed the data
  license: str              # License or access restrictions
  notes: str                # Additional notes
  metadata: dict            # Extensible key-value metadata
  data: list[Utterance]     # The utterances in this corpus

Utterance
  surface: str              # Original language text
  gloss: str                # Translation/gloss
  stanza: Stanza            # Parsed analysis (optional)
  metadata: dict

Stanza
  surface: str              # May differ from utterance surface
  analyses: list[Analysis]  # One per word/span

Analysis
  surface: str              # The analyzed word or phrase
  start: int                # Span start index
  end: int                  # Span end index
  interpretations: frozenset[Interpretation]
  metadata: dict
  annotations: list[Annotation]   # cached_property, derived from interpretations

Interpretation (frozen)
  morphologics: str         # e.g. "ta+x+am" (morpheme boundaries with +)
  meaning: str              # e.g. "go+PAST+1SG"
  constituents: list[Constituent]  # cached_property, splits on "_"

Constituent (frozen)
  morphologics: str
  meaning: str
  morphemes: list[Morph]    # cached_property, splits on "+"

Morph (frozen)
  morphologics: str         # Single morpheme form
  meaning: str              # Single morpheme gloss
```

### Key patterns

- **Frozen dataclasses**: `Morph`, `Constituent`, and `Interpretation` are
  frozen (immutable, hashable). This allows `Analysis.interpretations` to be a
  `frozenset`.

- **`cached_property` derivation**: Several fields are computed lazily from
  string representations rather than stored:
  - `Interpretation.constituents` -- splits `morphologics`/`meaning` on `_`
  - `Constituent.morphemes` -- splits on `+`
  - `Analysis.annotations` -- wraps each interpretation in an `Annotation`
  - `Utterance.normalized` -- lowercased, diacritics removed

- **Annotations and labels**: `Annotation` wraps an `Interpretation` with
  mutable `labels` (a dict). Labels are used for gold-standard markup
  (e.g., `{"gold": 1}`). In the SQLite backend, labels are stored as JSON on
  the `interpretations` table and injected directly into
  `analysis.__dict__["annotations"]` to bypass the cached_property.

- **No FST coupling**: `Analysis` and `Stanza` are pure data containers.
  Population from the FST engine is done externally via `fst_engine.py`.

### Annotation workflow

```python
analysis = corpus[0].stanza.analyses[0]

# Read annotations
for ann in analysis.annotations:
    print(ann.interpretation.morphologics)
    print(ann.labels)

# Set a label
ann = analysis.get_annotation(0)
ann.set_label("gold", 1)

# Labels persist through storage backends
corpus_store.update_utterance(0, utterance)
```

## Claims models (`models/claims.py`)

These represent linguistic hypotheses and their supporting evidence.

### Class hierarchy

```
Claim
  id: str                           # UUID prefix (8 chars)
  title: str
  description: str
  category: str                     # Key into CLAIM_CATEGORIES
  subcategory: str
  status: str                       # Key into CLAIM_STATUSES
  evidence: list[Evidence]
  revisions: list[ClaimRevision]    # Historical snapshots
  related_claims: list[tuple[str, str]]  # (claim_id, relationship_type)
  tags: list[str]
  notes: str
  confidence: float (optional)
  priority: str (optional)
  metadata: dict

Evidence
  id: str
  utterance_id: int                 # References corpus utterance index
  evidence_type: str                # 'supports', 'contradicts', 'neutral'
  note: str
  added_by: str
  added_at: str (ISO timestamp)
  surface_preview: str
  gloss_preview: str

ClaimRevision
  revision_id: str
  timestamp: str
  modified_by: str
  change_summary: str
  title, description, status, category, subcategory: str
```

### Constants

**`CLAIM_CATEGORIES`**: phonology, morphology, syntax, semantics, lexicon,
pragmatics, other. Each has a name, description, icon, and color.

**`CLAIM_STATUSES`**: hypothesis, investigating, supported, refuted, revised,
archived.

**`CLAIM_RELATIONSHIPS`**: supersedes, depends_on, contradicts, supports,
related.

### Serialization

All model classes provide `to_dict()` and `from_dict()` methods for
round-tripping through JSON or pickle. `Claim.create()` and
`Evidence.create()` are factory classmethods that auto-generate IDs and
timestamps.

### Mutation tracking

Calling `claim.update(modified_by, change_summary, ...)` automatically
creates a `ClaimRevision` snapshot before applying changes. The store's
`ChangeLogger` separately records before/after diffs in `changelog.db`.
