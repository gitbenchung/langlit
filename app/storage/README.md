# Storage Layer

Persistence abstraction for the Corpus Analysis application. Pages and services
call `get_claim_store()` and `get_corpus_store()` and receive concrete
implementations without knowing which backend is active.

> **Important:** As of the latest release, **all save/load paths use SQLite
> exclusively**. Pickle has been fully removed from the main save, load,
> backup, and Google Drive sync code paths. A legacy pickle fallback exists
> only for initial import of old `.pkl` files on first load.

## Architecture

```
storage/
  __init__.py          # Entry point: factory functions + backend toggle
  base.py              # Abstract interfaces (CorpusRepository, ClaimRepository, ChangeLogger)
  pickle_backend.py    # PickleCorpusStore, PickleClaimStore (legacy, import-only)
  sqlite_backend.py    # SqliteCorpusStore, SqliteClaimStore, SqliteDictionaryStore
  gdrive.py            # Google Drive sync helpers (.db upload/download)
  changelog.py         # SqliteChangeLogger (append-only audit log)
  migrate.py           # Pickle-to-SQLite migration script
  test_sqlite_roundtrip.py  # Round-trip tests for SQLite save/load
```

### Repository pattern

All storage access goes through abstract interfaces defined in `base.py`:

- **`CorpusRepository`** -- `load()`, `save()`, `get_utterance()`, `update_utterance()`
- **`ClaimRepository`** -- `get_all()`, `get()`, `add()`, `update()`, `delete()`, `search()`
- **`ChangeLogger`** -- `log_change()`, `get_history()`

Two concrete implementations exist:

| Backend | Corpus class | Claims class | Data location |
|---------|-------------|-------------|---------------|
| `pickle` | `PickleCorpusStore` | `PickleClaimStore` | `corpus.pkl`, `claims.pkl` |
| `sqlite` (default) | `SqliteCorpusStore` | `SqliteClaimStore` | `<language>.db` (e.g. `testlang.db`) |

Both implementations expose the same public API, including legacy aliases
(`add_claim`, `update_claim`, `get_all_claims`, etc.) so existing page code
works without changes.

Additionally, `SqliteDictionaryStore` manages the fingerprinted dictionary
overlay in the same `.db` file.

### Change logging

Every mutation (create, update, delete) on either backend is automatically
logged to `changelog.db` via `SqliteChangeLogger`. The changelog is injected
into store constructors by the factory functions in `__init__.py`.

The changelog schema:

```sql
changelog (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT,
    entity_type TEXT,   -- 'utterance' or 'claim'
    entity_id TEXT,
    action TEXT,        -- 'create', 'update', 'delete'
    user TEXT,
    field_changed TEXT,
    before_json TEXT,
    after_json TEXT
)
```

## Switching backends

The backend is resolved from a priority chain -- no source code edits needed:

1. **Environment variable**: `CORPUS_BACKEND=sqlite`
2. **Streamlit secrets** (`.streamlit/secrets.toml`):
   ```toml
   [app]
   backend = "sqlite"
   ```
3. **Fallback**: `"pickle"` (default)

Any of these methods swaps every store in the application. No other files
need modification.

### Which backend should I use?

- **sqlite** (default, recommended) -- Used by all active save/load code
  paths including the UI "Save" button, Google Drive sync, and local
  backups. Supports concurrent access (WAL mode), relational integrity,
  and faster queries. Required for Streamlit Community Cloud deployment.
- **pickle** (legacy) -- Retained for backward-compatible *import only*.
  If a `.pkl` file exists on a fresh clone, the app can load it once and
  migrate the data. **No data is ever written back to pickle format.**

### Migrating to SQLite

```bash
cd app/
python -m storage.migrate
```

This reads `corpus.pkl` and `claims.pkl` and writes everything into
`<language>.db`. The migration is idempotent -- it drops and recreates
tables, so it is safe to re-run.

After migration completes you will see verification output:

```
Loading corpus from /path/to/app/corpus.pkl ...
  Loaded N utterances.
  Saved to SQLite. Verified: N utterances.

Loading claims from /path/to/app/claims.pkl ...
  Loaded M claims.
  Saved M claims to SQLite.
  Verified: M claims, K evidence items.

Migration complete.
```

Then set the backend to `sqlite` (via env var or secrets) and restart the app.

### Switching back to pickle

```bash
cd app/
python -m storage.migrate --direction sqlite-to-pickle
```

This exports SQLite data back to `corpus.pkl` and `claims.pkl`, backing
up any existing pickle files first. Then set the backend to `pickle`.

### Data detection

If the active backend has no data but the other backend does, the app shows
a warning with the exact migration command to run. On a fresh clone with no
data in either format, both backends start silently with empty stores.

## SQLite schema

Both corpus and claims share one database file (`<language>.db`).

### Corpus tables

```
corpora
  id INTEGER PRIMARY KEY AUTOINCREMENT
  name TEXT NOT NULL UNIQUE       -- stable identity (matches YAML name)
  description TEXT
  source_type TEXT                -- narrative, elicitation, grammar_text, ...
  date TEXT
  speaker TEXT
  citation TEXT
  variety TEXT
  medium TEXT                     -- written, oral, signed
  transcriber TEXT
  license TEXT
  notes TEXT
  created_at TEXT
  metadata_json TEXT

utterances
  id INTEGER PRIMARY KEY AUTOINCREMENT
  corpus_id INTEGER DEFAULT 1    -- FK → corpora(id)
  seq INTEGER                    -- 0-based position within the corpus
  surface TEXT
  gloss TEXT
  stanza_surface TEXT
  metadata_json TEXT

analyses
  id INTEGER PRIMARY KEY AUTOINCREMENT
  utterance_id INTEGER -> utterances(id)
  surface TEXT
  start INTEGER
  end_idx INTEGER
  seq INTEGER                     -- order within stanza.analyses
  metadata_json TEXT

interpretations
  id INTEGER PRIMARY KEY AUTOINCREMENT
  analysis_id INTEGER -> analyses(id)
  morphologics TEXT
  meaning TEXT
  ann_index INTEGER
  labels_json TEXT                -- annotation labels (gold, etc.)
```

### Claims tables

```
claims
  id TEXT PRIMARY KEY
  title, description, category, subcategory, status TEXT
  created_by, created_at, modified_by, modified_at TEXT
  tags_json TEXT
  notes TEXT
  confidence REAL
  priority TEXT
  metadata_json TEXT

evidence
  id TEXT PRIMARY KEY
  claim_id TEXT -> claims(id) ON DELETE CASCADE
  utterance_id INTEGER
  evidence_type TEXT
  note, added_by, added_at TEXT
  surface_preview, gloss_preview TEXT

claim_revisions
  revision_id TEXT PRIMARY KEY
  claim_id TEXT -> claims(id) ON DELETE CASCADE
  timestamp, modified_by, change_summary TEXT
  title, description, status, category, subcategory TEXT

claim_relationships
  source_claim_id TEXT -> claims(id) ON DELETE CASCADE
  target_claim_id TEXT -> claims(id) ON DELETE CASCADE
  relationship TEXT
  UNIQUE(source_claim_id, target_claim_id, relationship)

subcategories
  category TEXT
  subcategory TEXT
  PRIMARY KEY (category, subcategory)
```

### Design decisions

- **Multi-corpus via `corpus_id` FK** -- Each utterance belongs to exactly one
  corpus.  The `corpora` table holds identity and metadata; utterance position
  within a corpus is tracked by the `seq` column.  Saves and loads are scoped
  to a single corpus (delete+reinsert only the target corpus's rows).
- **Corpus name = stable identity** -- The `name` column on `corpora` is
  `UNIQUE` and is what the YAML sync matches on.  The integer `id` is
  internal only.  The first YAML-declared corpus name is used as the default
  during schema init, so existing single-corpus databases are renamed
  transparently on first startup.
- **Forward-only migrations** -- `_migrate_corpora()` adds the `corpora`
  table, `corpus_id`, and `seq` columns to pre-existing databases.  It never
  drops data.  Metadata columns are added one at a time with `ALTER TABLE`.
- **No stanzas table** -- Stanza is 1:1 with Utterance; its surface is stored
  as a column on `utterances`.
- **No constituents/morphs tables** -- These are derived at runtime via
  `cached_property` from the `morphologics`/`meaning` strings.
- **Annotations merged into interpretations** -- The 1:1 relationship between
  Interpretation and Annotation means labels are stored as `labels_json`
  directly on the `interpretations` row.
- **Utterance IDs are AUTOINCREMENT** -- Globally unique across corpora.
  Per-corpus position is given by `seq` (0-based).
- **WAL journal mode** -- Enables concurrent reads during writes.
- **Thread-local connections** -- Each thread gets its own `sqlite3.Connection`
  via `threading.local()`, matching the pattern used in `hub/store.py`.

## Save & Load Lifecycle

All saving and loading flows through SQLite — no pickle is involved at any
stage of the pipeline.

### Local Save ("Save" button in sidebar)

```
User clicks Save
  └─ save_corpus_now(corpus)
       ├─ store.save(corpus.data)          # SQLite INSERT/REPLACE
       └─ shutil.copy2(corpus.db, backups/)  # timestamped .bak copy
```

1. `SqliteCorpusStore.save()` deletes all rows and re-inserts the full
   Utterance→Stanza→Analysis→Interpretation hierarchy.
2. A timestamped copy of the `.db` file is placed in `backups/` via
   `shutil.copy2` (not pickle). Backups are plain SQLite files and can
   be opened independently.

### Local Load (app startup)

```
App starts
  └─ load_corpus()
       ├─ store.load()                     # SQLite SELECT → Python objects
       └─ (fallback) legacy .pkl import    # first-load only
```

1. `SqliteCorpusStore.load()` reconstructs the full object hierarchy from
   relational rows, including frozen dataclasses (`Interpretation`,
   `Constituent`, `Morph`) and annotation labels.
2. If the SQLite DB is empty, a fallback checks for a legacy
   `.pkl` file and imports it.

### Google Drive Save ("Save to GDrive" button)

```
User clicks Save to GDrive
  └─ save_corpus_to_gdrive(corpus)
       ├─ store.save(corpus.data)          # write to local .db
       └─ store.save_to_gdrive()
            ├─ PRAGMA wal_checkpoint(TRUNCATE)  # flush WAL
            └─ upload .db to Google Drive
```

1. The corpus is saved to the local SQLite database first.
2. The WAL journal is checkpointed so all writes are in the main `.db` file.
3. The entire `.db` file is uploaded to Google Drive as a single binary blob.
   This includes corpus, claims, and dictionary overlay — everything stays
   in sync.

### Google Drive Load ("Load from GDrive" button)

```
User clicks Load from GDrive
  └─ load_corpus_from_gdrive()
       ├─ store.load_from_gdrive()
       │    ├─ _reset_connection()       # close existing SQLite connection
       │    ├─ download .db from Drive   # overwrites local file
       │    └─ _init_schema()            # reopen & ensure tables exist
       └─ store.load()                   # reconstruct Python objects
```

1. The current connection is closed and the local `.db` is backed up.
2. The `.db` file is downloaded from Google Drive, replacing the local copy.
3. The schema is re-initialized (idempotent) and data is loaded.

### Why not pickle?

Pickle was removed from all active save/load paths because of a class
of `PicklingError` bugs caused by Streamlit's auto-reloader. Streamlit
reloads module source files on every interaction, creating new class
objects. Cached corpus instances still reference old class objects, and
`pickle.dumps()` requires `type(obj) is sys.modules[mod].Class` — an
identity check that fails after a reload. Additionally, frozen dataclasses
(`Morph`, `Constituent`, `Interpretation`) raised `FrozenInstanceError`
when attempting to fix class references via `__class__` reassignment.

SQLite avoids both problems: data is decomposed into primitive values
(strings, ints, JSON) on save, and fresh Python objects are constructed
from those values on load. No class identity checks are involved.

## Google Drive sync

Google Drive sync uploads/downloads the SQLite `.db` file. It requires a
GCP service account with Drive API access. Configure in
`.streamlit/secrets.toml`:

```toml
[gdrive]
parent_folder_id = "your-drive-folder-id"
service_account_json = '{"type": "service_account", ...}'
```

Before uploading, the WAL is checkpointed to ensure all pending writes are
flushed into the main database file. Before downloading, the existing local
`.db` is backed up.

**Important**: `SqliteCorpusStore`, `SqliteClaimStore`, and
`SqliteDictionaryStore` all share one `.db` file. A GDrive save/load from
any store uploads/replaces the entire database (corpus + claims + dictionary
overlay). This keeps everything in sync.

## Usage from application code

```python
from storage import get_corpus_store, get_claim_store

# Get singleton store instances
store = get_corpus_store()
claims = get_claim_store()

# --- Multi-corpus management ---
corpora = store.list_corpora()                    # list of dicts
cid = store.ensure_corpus("Example Corpus",        # get-or-create by name
                          source_type="grammar_text")
store.update_corpus_meta(cid, speaker="Author")
meta = store.get_corpus_meta(cid)                 # dict with all fields

# --- Utterance operations (scoped to corpus) ---
utterances = store.load(corpus_id=cid)
utt = store.get_utterance(42, corpus_id=cid)
store.update_utterance(42, modified_utt, corpus_id=cid)
store.save(utterances, corpus_id=cid)             # replaces only this corpus's rows

# --- Claim operations ---
all_claims = claims.get_all()
claim = claims.get("claim-uuid")
claims.add(new_claim)
claims.update(modified_claim)
claims.delete("claim-uuid")
results = claims.search("phonology")
```

To force a fresh store instance (e.g., after switching files):

```python
from storage import reload_corpus_store, reload_claim_store

store = reload_corpus_store("/path/to/other.db")
claims = reload_claim_store("/path/to/other.db")
```
