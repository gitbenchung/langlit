# Adding a New Language

This guide walks you through creating a **language pack** so the
Structured Digitization app can work with your language of choice.

> **Quick-start:** Copy the `languages/dummy/` directory, rename it, and
> edit the YAML files.  The dummy pack ("Testlang") is a fully working
> minimal example with a toy FST grammar and sample corpus.

---

## 1. Directory Layout

Every language is a self-contained directory under `languages/`:

```
languages/
  <your_language>/
    language.yaml              # main config (required)
    grammar_reference.yaml     # grammar spec for LLM prompts (required)
    fst/
      <lang>.lexc              # lexc grammar
      <lang>.xfscript          # xfst compile script
    transliterators/
      translit_<name>.yaml     # transliteration rules
    <lang>.db                  # SQLite corpus (created at runtime or by a build script)
```

The directory name is for your own organisation — the app reads only the
YAML files inside it.

---

## 2. `language.yaml` — Main Configuration

This is the heart of a language pack.  Every constant that the app
uses — from the language's display name to the phonological inventory — is
defined here.  Comments in the file explain each key; see
`languages/dummy/language.yaml` for a minimal template.

### Required keys

| Key | Type | Description |
|-----|------|-------------|
| `language_name` | string | Human-readable name (e.g. "Nahuatl") |
| `iso_code` | string | ISO 639-3 code |
| `fst_script` | path | Path to the `.xfscript` file (relative to pack dir) |
| `lexc_grammar` | path | Path to the `.lexc` file (relative to pack dir) |
| `transliterator_yaml` | path | Path to the transliterator YAML (relative to pack dir) |
| `sqlite_db` | string | SQLite DB filename (relative to pack dir) |

### Commonly used keys

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `language_description` | string | `""` | One-line description shown in the UI |
| `gloss_language` | string | `"English"` | Language used for glosses |
| `corpus_pickle` | string | `"corpus.pkl"` | Pickle backend filename |
| `start_lexicon` | string | `"Root"` | Root lexicon name in the FST |
| `verb_core` | string | `""` | Lexlex path segment for verb roots |
| `noun_core` | string | `""` | Lexlex path segment for noun roots |
| `example_words` | list | `[]` | Example words shown in the Analyzer UI |
| `linguistic_font_family` | string | `"'Charis SIL', ..."` | CSS font stack for the UI |
| `export_filename_prefix` | string | `"export"` | Prefix for CSV/JSON exports |
| `vowels` | string | `"aeiou"` | Vowel characters (for phonological checks) |
| `consonant_chars` | string | `""` | Consonant characters |
| `consonant_clusters` | list | `[]` | Multi-char consonant clusters |
| `nasals` | list | `[]` | Nasal consonants |
| `glides` | list | `[]` | Glides |
| `semi_vowels` | list | `[]` | Semi-vowels |

### Wordbuilder keys

These are only needed if you use the Wordbuilder page:

| Key | Type | Description |
|-----|------|-------------|
| `vinflection_lexicon_families` | dict[str, list] | Maps family name → list of lexicon names |
| `verb_inflection_gate_lexicon` | string | Lexicon that gates verb inflection |
| `word_type_templates` | dict | Maps word type → `{label, start}` |
| `question_presets` | dict | Wordbuilder question definitions (set `tag_based: true` for tag-based questions) |
| `requirement_to_question` | list of triples | `[[feature, value, question_key], ...]` |
| `tag_question_map` | dict | Maps tag → question key |
| `verb_inflection_tag_map` | dict | Tag → `{feature_key, required_tags, forbidden_tags}` |
| `verb_tag_requirements` | dict | Requirement groups: `{req_key: {prompt, choices: {label: {required_tags, forbidden_tags, description}}}}` |
| `question_tag_links` | list of dicts | Links question answers to tag requirements: `[{question, answer, req_key, choice, exclusive}]` |
| `infixes` | list of dicts | Configurable infix slots (see §8 below) |
| `dictionary` | dict | Dictionary page tab configuration (see §9 below) |

### Pluggable modules

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `phonology_module` | string | `"phonology"` | Python module that exports `apply_phonology()` |

Infix modules are specified **per-infix** inside each entry of the
`infixes` list (see §8).  The app automatically adds your pack directory
to `sys.path`, so a bare module name like `"plural"` resolves to
`languages/<name>/plural.py`.

Every language pack should ship its own `phonology.py` and `plural.py`.
Copy the documented templates from `languages/dummy/` as a starting
point — they are identity/no-op implementations you can fill in.

---

## 3. `grammar_reference.yaml` — Grammar Spec for LLM Prompts

This file describes the language's grammatical categories in a structured
format.  The app converts it into a text block that is injected into LLM
system prompts so the model knows which morphological tags exist.

```yaml
# Example structure
categories:
  - name: "Subject Agreement"
    note: "required for verbs"
    tags:
      - tag: "[S.1Sg]"
        gloss: "I (1st person singular subject)"
      - tag: "[S.2Sg]"
        gloss: "you (2nd person singular subject)"

semantic_triggers:
  - trigger: "I | me | my"
    tag: "[S.1Sg]"
    label: "first person singular"
```

### `categories` (list)

Each category has:
- `name` — category heading (e.g. "Tense", "Subject Agreement")
- `note` *(optional)* — parenthetical note in the heading
- `tags` — list of `{tag, gloss}` pairs

### `semantic_triggers` (list)

Each trigger maps key words in gloss text to grammatical tags:
- `trigger` — pipe-separated list of trigger words/phrases
- `tag` — the grammatical tag to apply
- `label` — human-readable label

---

## 4. FST Grammar

Create a [lexc](https://fomafst.github.io/morphtut.html) grammar and an
xfscript file in `<pack>/fst/`.

- The **lexc** file defines morpheme inventories and morphotactics.
- The **xfscript** file loads the lexc and applies phonological rules.

> **Tip:** Start by copying `languages/dummy/fst/testlang.lexc` — it has
> verb prefixes, roots, and tense suffixes that show the required
> structure.

In the xfscript, use a path relative to itself for the `read lexc`
command:

```
read lexc testlang.lexc
```

### Dual-format lexc workflow

Some languages use a **pipe-format** lexc as the single canonical source
and derive a **clean-format** lexc for generation consumers
(Wordbuilder, paradigm evaluation).

#### Why two formats?

The **pipe format** embeds the selected surface allomorph in the upper
tape alongside the morphological tag:

```lexc
[S.1Sg]|taka+:taka   Vroot ;   ! pipe: TAG|SURFACE:LOWER
kneel|molu:molu V     ;
```

This is essential for the Analyzer's `up` direction — the `_zigzag()`
function reads the allomorph directly from the output to populate the
`Interpretation.morphologics` field (morpheme-by-morpheme segmentation).

The **clean format** uses standard two-level notation:

```lexc
[S.1Sg]+:taka   Vroot ;   ! clean: TAG:LOWER
kneel:molu   V     ;
```

This is needed for HFST `down` generation (given tags, produce surface
forms) because the pipe embedding breaks the `down` direction.

#### File layout

```
fst/
  <lang>.lexc              ← CANONICAL (pipe format) — edit this
  <lang>.xfscript          ← reads pipe lexc (for Analyzer)
  <lang>_down.lexc         ← DERIVED (clean format) — do not edit
  <lang>_down.xfscript     ← reads clean lexc (for Wordbuilder)
```

`language.yaml` references both:
```yaml
fst_script: "fst/<lang>.xfscript"           # pipe → Analyzer (up)
lexc_grammar: "fst/<lang>_down.lexc"         # clean → Wordbuilder
```

#### Regenerating the clean lexc

After editing the canonical pipe lexc, regenerate the clean version:

```bash
python scripts/pipe_to_clean_lexc.py \
  < languages/<your_language>/fst/<lang>.lexc \
  > languages/<your_language>/fst/<lang>_down.lexc
```

The converter strips `|surface` from every entry while preserving tags,
lower-side forms, continuation classes, flag diacritics, and `!` comments.
The output carries a header: `! Auto-generated from pipe format. DO NOT EDIT.`

> **Automatic regeneration:** The evaluation harness
> `scripts/pipelines/fst_induction.py` auto-regenerates the clean lexc
> when it detects the pipe file is newer than the clean file, so in
> a typical grammar-induction loop you only need to edit the pipe lexc.

#### For other languages

If your language does not need allomorph-level segmentation in the
Analyzer, a single standard lexc file is sufficient — no pipe format
needed.  The dual-format workflow is only required when the app needs to
recover *which* allomorph the FST selected during analysis.

---

## 5. Transliterator

Create a YAML file in
[graphtransliterator](https://graphtransliterator.readthedocs.io/) format.
All three sections are required. `tokens` lists every token that may appear
in input (with its classes), `rules` maps each token to its output, and
`whitespace` tells the engine how to treat whitespace tokens:

```yaml
tokens:
  a: [vowel]
  b: [consonant]
  # ... one entry per input token
  ' ': [wb]
rules:
  a: a        # change the right-hand side to convert orthography
  b: b
  # ...
  ' ': ' '
whitespace:
  default: " "
  consolidate: false
  token_class: wb
```

See `languages/dummy/transliterators/translit_testlang.yaml` for a complete
working identity transliterator you can copy and modify.  Input characters
that are not listed in `tokens` raise an error at transliteration time, so
cover the full alphabet (and punctuation) of your texts.

The path is configured via `transliterator_yaml` in `language.yaml`.

---

## 6. Corpora

A single `.db` file can hold **multiple corpora** (e.g. a primary grammar
source, elicitation sessions, narratives).  Each corpus has its own
identity, metadata, and set of utterances.

### Declaring corpora in `language.yaml`

Add a `corpora:` list to your language pack.  Each entry declares a corpus
that should exist in the database.  Matching is always by `name` — the
position in the list doesn't matter.

```yaml
corpora:
  - name: "Primary Grammar"
    description: "Manual digitization of the primary grammar"
    source_type: "grammar_text"
    citation: "Author. Year. Title."
  - name: "Elicitation 2024"
    description: "Field elicitation sessions"
    source_type: "elicitation"
    speaker: "J. Doe"
    date: "2024"
```

On every app startup the YAML definitions are synced to the database:
existing corpora are updated with any new metadata; missing corpora are
created.  The **first** corpus in the list is used as the default
(corpus id 1) for fresh databases and migrations from older single-corpus
schemas.

### Metadata fields

All fields except `name` are optional.

| Field | Type | Description |
|-------|------|-------------|
| `name` | string | **Required.** Stable identity — used to match YAML ↔ DB rows |
| `description` | string | Free-text description |
| `source_type` | string | One of: `narrative`, `elicitation`, `conversation`, `ritual`, `song`, `wordlist`, `grammar_text`, `other` |
| `date` | string | Date or date range (free-form) |
| `speaker` | string | Primary speaker / consultant |
| `citation` | string | Bibliographic citation |
| `variety` | string | Dialect or variety label |
| `medium` | string | One of: `written`, `oral`, `signed` |
| `transcriber` | string | Person who transcribed the data |
| `license` | string | License or access restrictions |
| `notes` | string | Additional notes |

### Three ways to add a corpus

| Path | Who | How |
|------|-----|-----|
| **YAML declaration** | Language pack author | Add an entry to `corpora:` in `language.yaml` — synced on startup |
| **Build script** | Developer / pipeline | Call `store.ensure_corpus(name, ...)` or `store.create_corpus(name, ...)` from Python |
| **UI form** | End user | Click the **＋** button next to the corpus selector on the Discovery page |

### Identity model

- `name` is the **stable identity**.  The DB integer `id` is internal-only
  and should not appear in YAML, scripts, or user-facing UI.
- Reordering entries in the YAML `corpora:` list has no effect — matching
  is always by name.
- Renaming a corpus in YAML renames it in the DB on next startup.

### Corpus Database

The app stores utterances, analyses, and interpretations in a SQLite
database.  You can build one manually or use the storage API.

#### Quick method — build script

See `languages/dummy/build_corpus.py` for a complete example.  It creates
the required tables and inserts sample data:

```bash
python languages/<your_language>/build_corpus.py
```

#### Tables

| Table | Purpose |
|-------|---------|
| `corpora` | Corpus identity and metadata |
| `utterances` | Source sentences + glosses (scoped by `corpus_id`) |
| `analyses` | Word-level tokenisations of utterances |
| `interpretations` | Morphological analyses of each word |
| `claims` | Linguistic claims/hypotheses |
| `evidence` | Evidence linking claims to utterances |
| `claim_revisions` | Revision history for claims |
| `claim_relationships` | Relationships between claims |
| `subcategories` | Category/subcategory taxonomy |

The full schema is auto-created by the app when using the SQLite backend.
You only need to pre-populate `utterances`, `analyses`, and
`interpretations` to have data to browse.

---

## 7. Custom Phonology Module

Each language pack contains its own `phonology.py` that implements
post-lexc phonological rules in Python.  The Wordbuilder calls
`apply_phonology()` after concatenating morphemes to produce a
pronounceable surface form.

### Getting started

1. Copy the template from the dummy pack:

   ```bash
   cp languages/dummy/phonology.py languages/<your_language>/phonology.py
   ```

2. Open the file — it contains detailed docstrings and TODO markers
   showing where to add your rules.

3. Implement your rules as a pipeline of small functions.  For example:

   ```python
   def apply_phonology(s: str, *, to_surface: bool = True) -> str:
       s = _vowel_harmony(s)
       s = _nasal_assimilation(s)
       s = _delete_duplicate_vowels(s)
       if to_surface:
           s = _strip_internal_markers(s)
       return s
   ```

4. Set the module name in `language.yaml`:

   ```yaml
   phonology_module: "phonology"
   ```

### Why Python instead of `.xfscript`?

The `.xfscript` file (loaded via HFST) handles the **morphotactic**
FST — it defines which morpheme sequences are valid.  But the rewrite
rules in xfscript can be hard to debug and maintain.  By moving
phonological alternations into a Python module you get:

- Full access to Python debugging tools (`print`, `pdb`, unit tests)
- Readable, step-by-step rule application
- Easy integration with the Wordbuilder's surface-form display

If you prefer to keep everything in the FST, you can make
`apply_phonology()` an identity function and encode your phonology
in the `.xfscript` / `.lexc` transducer itself.

### Real-world example

See the dummy language pack for a template implementation.

---

## 8. Configurable Infixes (Root-Internal Morphology)

The Wordbuilder supports **multiple, language-configurable infix slots**.
An infix is a morphological process that modifies the root from the
inside (e.g., plural marking).  Each slot is defined as
an entry in the `infixes` list in `language.yaml`.

### YAML schema

```yaml
infixes:
  - concept: "Plural"                    # UI label for the infix type
    tag_pattern: "[pl]"                   # lexc tag that triggers this infix
    surface_tokens: ["PL", "ST"]          # surface tokens in the grammar
    allomorphs:                           # [label, value] pairs shown in UI
      - ["Ak ~ ak", "ak"]
      - ["Ka ~ ka", "ka"]
    module: "plural"                      # Python module inside the language pack
```

If your language has **no infixes**, set `infixes: []`.

You can define **multiple infixes** (e.g., plural + diminutive) by adding
more entries to the list.  Each gets its own UI expander, session state,
and module.

### Infix module API

Each infix's `module` must export these functions (generic names preferred,
legacy plural-specific names accepted as fallback):

```python
# Generic API (preferred)
def get_valid_positions(stem: str, infix: str) -> list[tuple[int, str, str, str]]: ...
def apply_infix(stem: str, infix: str, position: int) -> str: ...
def get_constraint_label(infix: str) -> str: ...
def strip_brace_token(s: str) -> str: ...
def contains_special_token(s: str, token: str) -> bool: ...

# Legacy aliases (still accepted)
get_valid_plural_positions = get_valid_positions
apply_plural_infix = apply_infix
get_plural_constraint_label = get_constraint_label
```

### Getting started

1. Copy the template:

   ```bash
   cp languages/dummy/plural.py languages/<your_language>/plural.py
   ```

2. Implement the generic API functions (see docstrings in the template).

3. Add the `infixes` block to your `language.yaml`.

### Real-world example

See the dummy language pack (`languages/dummy/plural.py`) for a template
implementation, and `languages/dummy/language.yaml` for the corresponding
YAML configuration.

---

## 9. Dictionary Page (Configurable Tabs)

The **Dictionary** page displays vocabulary and morphology extracted from
the language's `.lexc` grammar.  Tabs, groupings, and which lexicons
appear where are all **configurable** via the `dictionary.tabs` list in
`language.yaml`.

### YAML schema

```yaml
dictionary:
  tabs:
    - label: "Verbs"                      # Tab heading in the UI
      icon: "📗"                          # Emoji prefix (optional, default "📄")
      type: "lexeme"                      # "lexeme" → vocab cards, "morphology" → morph tables
      lexicons: ["V_stem", "V_a_stem"]    # LEXICON names from the .lexc file
    - label: "Nouns"
      icon: "📘"
      type: "lexeme"
      lexicons: ["OtherNouns"]
    - label: "Modifiers"
      icon: "🎨"
      type: "lexeme"
      lexicons: ["OtherModifiers"]
    - label: "Morphology"
      icon: "🔬"
      type: "morphology"
      lexicons: []                        # empty → ALL morphology lexicons
```

### Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `label` | string | yes | Tab heading displayed in the UI |
| `icon` | string | no | Emoji prefix (default `"📄"`) |
| `type` | string | yes | `"lexeme"` renders vocabulary cards with gloss/definition; `"morphology"` renders tag/form tables grouped by lexicon |
| `lexicons` | list | no | LEXICON names from the `.lexc` file to include in this tab. If empty or omitted, **all** lexicons of the matching type are included |

### Fallback behaviour

If the `dictionary` key is **absent** from `language.yaml`, the page
auto-generates two tabs:

1. **Lexemes** — all lexicons classified as vocabulary by the parser's
   heuristic (entries whose upper side is a plain gloss or `gloss|form`).
2. **Morphology** — all remaining lexicons (entries with bracketed tags
   like `[V]`, `[S.1Sg]`, etc.).

### Lexeme vs. morphology classification

The parser (`engine/lexc_parser.py`) classifies each LEXICON automatically:

- **Lexeme** if ≥ 50 % of entries have a bare-word or `gloss|form` upper
  side (no bracketed tags, no `+` boundaries).
- **Morphology** otherwise.

The `type` field in the YAML tells the page *how to render* a tab, not
how the parser classifies the lexicon.  You can override the parser by
explicitly listing a morphology lexicon under a `"lexeme"` tab (or vice
versa) — the page will pull entries from the correct inventory regardless.

Residual lexicons such as `OtherWords` can remain in the `.lexc` grammar
without appearing in the Dictionary UI; only lexicons listed under
`dictionary.tabs` are exposed as configured tabs.

### Example: splitting vocabulary by part of speech

```yaml
dictionary:
  tabs:
    - label: "Verbs"
      icon: "📗"
      type: "lexeme"
      lexicons: ["VerbRoot"]
    - label: "Nouns"
      icon: "📘"
      type: "lexeme"
      lexicons: ["NounRoot"]
    - label: "Particles & Conjunctions"
      icon: "📙"
      type: "lexeme"
      lexicons: ["Particles", "Conjunctions"]
    - label: "Verb Morphology"
      icon: "🔬"
      type: "morphology"
      lexicons: ["VerbInflection", "TensePrefix", "AgreementSuffix"]
    - label: "Noun Morphology"
      icon: "🔬"
      type: "morphology"
      lexicons: ["NounCase", "NounNumber"]
```

---

## 9a. Corpus Viewer — Texts

The **Corpus Viewer** page (sidebar: 📖 Corpus) renders a whole text on
one page as interlinear glossed text (words over glosses, with a
translation line).  A single language pack can host **multiple texts**
(e.g. different source works) in the same corpus database — each
utterance is tagged with a `text_id` in its metadata, and the viewer's
sidebar selector filters by that id.

### YAML schema

```yaml
texts:
  - id: "source_text_1"
    title: "Primary source text"
  - id: "source_text_2"
    title: "Secondary source text"
```

### Fallback behaviour

If `texts:` is absent, empty, or no utterance has a `metadata["text_id"]`,
the viewer shows all utterances as one implicit text named
`"<Language> Corpus"`.  Nothing needs to change in YAML or data until a
second text is added.

### Tagging utterances

Each utterance's `metadata` dict should contain a `text_id` whose value
matches one of the `id`s in the YAML list.  Backfilling existing
utterances is a data migration step — out of scope for the viewer
itself.

---

## 10. Activating Your Language Pack

Set **one** of the following (checked in priority order):

| Method | Example |
|--------|---------|
| **Environment variable** | `LANGUAGE_PACK=languages/nahuatl streamlit run app/Discovery.py` |
| **Streamlit secrets** | In `.streamlit/secrets.toml`: `[app]` → `language_pack = "languages/nahuatl"` |
| **Default** | Falls back to `languages/dummy` |

### Storage backend

The storage backend is set via the `CORPUS_BACKEND` environment variable
:

```bash
CORPUS_BACKEND=sqlite   # recommended
CORPUS_BACKEND=pickle   # legacy
```

---

## 11. Checklist

- [ ] Create `languages/<name>/language.yaml` with at least the required keys
- [ ] Create `languages/<name>/grammar_reference.yaml` with categories and tags
- [ ] Create (or copy) FST grammar files in `languages/<name>/fst/`
- [ ] Create a transliterator YAML in `languages/<name>/transliterators/`
- [ ] Add `corpora:` entries to `language.yaml` with at least a name and description
- [ ] Build or import a corpus DB into `languages/<name>/<name>.db`
- [ ] Create `phonology.py` and `plural.py` (copy from `languages/dummy/` and customize)
- [ ] Add `dictionary.tabs` to `language.yaml` (optional — auto-generates if absent)
- [ ] Test: `LANGUAGE_PACK=languages/<name> streamlit run app/Discovery.py`

---

## Quick Reference: Dummy Language

The `languages/dummy/` directory is a complete, working language pack for
a fictional agglutinative language called **Testlang** (ISO: `tst`).
Use it as a template:

```bash
# Copy the template (includes phonology.py, plural.py, FST, etc.)
cp -r languages/dummy languages/my_language

# Edit the YAML files
$EDITOR languages/my_language/language.yaml
$EDITOR languages/my_language/grammar_reference.yaml

# Build a corpus
python languages/my_language/build_corpus.py

# Test it
LANGUAGE_PACK=languages/my_language streamlit run app/Discovery.py
```
