# Corpus Analysis App

A Streamlit application for morphological analysis, corpus annotation, and
linguistic claim tracking.  Language-specific settings are loaded from a
YAML **language pack** — see [`languages/README.md`](../languages/README.md)
for how to add a new language.

> **First time here?** See the [root README](../README.md) for clone → run
> instructions.  No secrets or external services are needed to get started.

## Running the app

```bash
# from the repository root:
pip install -r app/requirements.txt
streamlit run app/Discovery.py
```

The app runs fully in local-only mode by default. Google Drive sync,
LLM features, and OIDC authentication activate automatically when the
corresponding secrets are present.

## Project structure

```
app/
  Discovery.py              # Main page: corpus browsing and annotation UI
  config.py                 # YAML-driven language config loader (incl. corpus definitions)
  util.py                   # Shared text utilities
  structures.py             # Pickle-compat shim (legacy .pkl loading only)

  engine/                   # Analysis & NLP engines
    fst.py                  # FST (finite-state transducer) engine wrapper
    analyzer.py             # Morphological analysis logic
    phonology.py            # Phonological rules (xfst script)
    transliteration.py      # Orthographic transliteration
    llm_helpers.py          # LLM / OpenAI integration
    batch_analyze.py        # Batch FST analysis (gap-fill / full re-analysis)
    batch_candidates.py     # Batch LLM candidate labelling
    run_trials.py           # Model × reasoning grid evaluation runner

  wordbuilder/              # Word generation
    core.py                 # .lexc parser, morpheme navigation, word building
    plural.py               # Plural infix logic
    ui.py                   # Wordbuilder Streamlit UI helpers

  ui/                       # Shared UI utilities
    auth.py                 # Authentication (OIDC + manual fallback)
    shared.py               # Role-based tips, sidebar patterns
    export_utils.py         # Bookmark queue, LaTeX/PDF/CSV export

  models/                   # Pure data models (no I/O, no side effects)
    linguistic.py           # Utterance, Stanza, Analysis, Interpretation, etc.
    claims.py               # Claim, Evidence, ClaimRevision, category constants

  storage/                  # Persistence layer (repository pattern)
    __init__.py             # Factory: get_corpus_store(), get_claim_store()
    base.py                 # Abstract interfaces
    pickle_backend.py       # Pickle-file implementations (legacy import only)
    sqlite_backend.py       # SQLite implementations (default, all active paths)
    gdrive.py               # Google Drive sync (.db upload/download)
    changelog.py            # Append-only audit log
    migrate.py              # Pickle-to-SQLite migration
    test_sqlite_roundtrip.py # Round-trip save/load tests

  pages/
    02_Search.py            # Corpus search
    03_Analyzer.py          # Interactive morphological analyzer
    04_Phrase_Builder.py    # Phrase/word generation UI
    05_Claims.py            # Linguistic claims management
    06_Dictionary.py        # Dictionary management
```

## Configuration

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and
fill in your settings:

```toml
[app]
backend = "pickle"         # or "sqlite"
llm_password = "change-me"

[gdrive]   # optional -- remove this section to disable GDrive sync
parent_folder_id = "your-folder-id"
service_account_json = '{"type": "service_account", ...}'
```

The storage backend can also be set via the `CORPUS_BACKEND` environment
variable (overrides secrets.toml).

## Authentication

The app supports two authentication modes:

- **OIDC (Google sign-in)** -- Users click "Sign in with Google" and
  authenticate via their Google account. Recommended for Streamlit Community
  Cloud deployments. Requires an initial Google Cloud setup (see below).
- **Manual login** -- Users type their name into a text field. Used
  automatically when OIDC is not configured. Good for local development.

The mode is auto-detected: if an `[auth]` section with valid credentials
exists in `secrets.toml`, OIDC is active. Otherwise, manual login is shown.

### Setting up Google sign-in (OIDC)

#### 1. Create a Google OAuth client

1. Go to the [Google Cloud Console Credentials page](https://console.cloud.google.com/apis/credentials).
   If you don't have a GCP project yet, create one first.
2. Click **Create Credentials** > **OAuth client ID**.
3. For **Application type**, select **Web application**.
4. Give it a name (e.g., "Corpus Analysis Streamlit App").
5. Under **Authorized redirect URIs**, add every URL where the app will
   run, each with `/oauth2callback` appended:
   - `http://localhost:8501/oauth2callback` -- for local development
   - `https://<your-app-name>.streamlit.app/oauth2callback` -- for
     Streamlit Community Cloud

   **These must match exactly.** A mismatch causes a `redirect_uri_mismatch`
   error (HTTP 400) when users try to sign in.

6. Click **Create**. Copy the **Client ID** and **Client secret** shown
   in the confirmation dialog.

#### 2. Configure the OAuth consent screen

1. In the Google Cloud Console, go to **OAuth consent screen** (or
   **APIs & Services > OAuth consent screen**).
2. Set **User type** to **External** (unless your org uses Google Workspace
   and you want to restrict to internal users).
3. Fill in the required fields (app name, support email, developer email).
4. Under **Test users**, add the email addresses of anyone who needs to
   sign in while the app is in "Testing" mode. Google restricts sign-in
   to these users until you publish the app.
5. Save.

#### 3. Generate a cookie secret

Run this in your terminal to generate a random secret string:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Copy the output -- you'll use it in the next step.

#### 4. Add the `[auth]` section to your secrets

**For local development**, add to `.streamlit/secrets.toml`:

```toml
[auth]
redirect_uri = "http://localhost:8501/oauth2callback"
cookie_secret = "<paste your generated secret>"
client_id = "<your client ID>.apps.googleusercontent.com"
client_secret = "<your client secret>"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
```

**For Streamlit Community Cloud**, add the same block via the Cloud
dashboard (**Settings > Secrets**), but change `redirect_uri` to your
Cloud URL:

```toml
[auth]
redirect_uri = "https://<your-app-name>.streamlit.app/oauth2callback"
cookie_secret = "<paste your generated secret>"
client_id = "<your client ID>.apps.googleusercontent.com"
client_secret = "<your client secret>"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
```

#### 5. Verify

Restart the app (or reboot on Community Cloud). You should see a
"Sign in with Google" button instead of the manual name field. Clicking
it redirects to Google, then back to the app with you logged in.

### Troubleshooting

| Error | Cause | Fix |
|-------|-------|-----|
| `redirect_uri_mismatch` (400) | The `redirect_uri` in secrets doesn't match any URI registered in Google Cloud Console | Add the exact URI to **Authorized redirect URIs** in your OAuth client settings |
| "Access blocked: app not verified" | OAuth consent screen is in Testing mode and your email isn't listed as a test user | Add your email under **Test users** in the consent screen settings |
| Sign-in button not appearing | `[auth]` section missing or `client_id`/`client_secret` are empty/placeholder values | Verify secrets are saved correctly; check for typos |
| Redirects to Google but comes back not logged in | `cookie_secret` may be empty or `server_metadata_url` has a typo | Double-check all five fields in the `[auth]` section |

## Storage backends

The app uses **SQLite** as its sole active storage backend. All save, load,
backup, and Google Drive sync operations go through `SqliteCorpusStore`
and `SqliteClaimStore` — no pickle is involved at any stage.

A legacy pickle import path exists only for first-time migration of old
`.pkl` files. Once imported, data is never written back to pickle format.

### SQLite (default, recommended)

Data is stored in a single file:
- `<language>.db` — corpus, claims, and dictionary overlay tables
  (e.g. `testlang.db`)

Key features:
- **Local save**: `store.save()` writes all data to SQLite, then
  `shutil.copy2` creates a timestamped `.bak` file (a plain SQLite copy)
- **Google Drive save**: Writes to local `.db`, checkpoints the WAL, then
  uploads the `.db` file as a single binary blob to Drive
- **Google Drive load**: Downloads the `.db` from Drive, replaces the local
  copy, and reconstructs Python objects from SQL rows
- **WAL mode** for concurrent read access
- **Foreign keys** for relational integrity
- **Thread-local connections** for multi-threaded safety

### Pickle (legacy import only)

If a `.pkl` file is found on first load and the SQLite DB is empty, the app
imports the pickle data once. The pickle backend (`PickleCorpusStore`,
`PickleClaimStore`) is retained solely for this migration path.

### Google Drive sync

Google Drive sync uploads/downloads the entire `.db` file (corpus + claims
+ dictionary overlay) as a single unit. Configure in `.streamlit/secrets.toml`:

```toml
[gdrive]
parent_folder_id = "your-drive-folder-id"
service_account_json = '{"type": "service_account", ...}'
```

The WAL journal is checkpointed before upload to ensure a self-contained
file. On download, the local `.db` is backed up before replacement.

See `storage/README.md` for the full save/load lifecycle diagrams and
technical details.

### Migrating from pickle

```bash
cd app/
python -m storage.migrate
```

If you have old `.pkl` files and switch to SQLite, the app will show a
warning with the exact migration command to run.

See `storage/README.md` for full details on the storage architecture,
schema, and save/load lifecycle.

## Batch CLI tools

Three command-line scripts live in `engine/` for corpus-wide operations.
All are run from the `app/` directory.

### batch_analyze — FST morphological analysis

Runs the finite-state transducer across the corpus to generate or refresh
morphological analyses.

```bash
python -m engine.batch_analyze [OPTIONS]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--mode` | `gap-fill` | `gap-fill` (only uncovered token spans) or `full` (re-analyze everything with merge) |
| `--start` | `0` | First utterance index |
| `--n` | all | Number of utterances to process |
| `--max-window` | `6` | Max consecutive tokens in the FST sliding window |
| `--dry-run` | off | Generate the diff report but don't save |
| `--merge` | off | (full mode) Auto-merge new analyses and save |
| `--report-dir` | auto | Directory for the report (default: `results/<timestamp>_analyze/`) |

**Save behaviour:**
- **gap-fill** saves automatically (unless `--dry-run`).
- **full** requires `--merge` to save. Without it, a report is printed and
  the script exits with a reminder to re-run with `--merge` after review.

Examples:

```bash
# Fill gaps in the first 50 utterances
python -m engine.batch_analyze --mode gap-fill --n 50

# Full re-analysis dry-run (report only, no save)
python -m engine.batch_analyze --mode full --n 25 --dry-run

# Full re-analysis with merge + save
python -m engine.batch_analyze --mode full --n 25 --merge
```

### batch_candidates — LLM candidate labelling

Sends stanzas to an OpenAI model to suggest candidate interpretations.
Applies two deterministic post-processing rules before LLM calls:
1. **Auto-select** — analyses with only one interpretation are labelled
   automatically (no LLM round-trip needed).
2. **[a]-morpheme resolution** — when the LLM's pick has an
   `[a]`-equivalent sibling (`+[a]+` vs `++`), the `[a]` variant is
   preferred.

```bash
python -m engine.batch_candidates [OPTIONS]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--n` | *(required)* | Number of stanzas to process |
| `--start` | `0` | Starting utterance index |
| `--model` | config default | OpenAI model name |
| `--temperature` | `0.1` | Sampling temperature |
| `--reasoning` | none | Enable reasoning via Responses API (`low`/`medium`/`high`) |
| `--username` | `batch_cli` | Recorded in `candidate_by` metadata |
| `--dry-run` | off | Run without prompting to save |
| `--report-only` | off | Skip LLM calls; print the agreement report for the range |
| `--load-gdrive` | off | Download the `.db` from Google Drive before starting |

Examples:

```bash
# Label the first 20 stanzas with default model
python -m engine.batch_candidates --n 20

# Use reasoning and a specific model
python -m engine.batch_candidates --n 50 --model gpt-5.4 --reasoning low

# Dry-run to preview without saving
python -m engine.batch_candidates --n 10 --dry-run
```

### run_trials — model evaluation grid

Runs `batch_candidates` across a predefined grid of
model × reasoning-effort configurations, producing per-trial reports and
a summary table with precision / recall / F1.

```bash
python -m engine.run_trials [OPTIONS]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--resume` | none | Path to an existing results directory to resume (skips completed trials) |

Outputs are saved to `results/<timestamp>/`:
- One `.txt` report per trial
- `summary.csv` and `summary.txt` with the comparison table

Requires `OPENAI_API_KEY` in the environment (extract from
`.streamlit/secrets.toml` or set directly).

## Data model overview

The core data hierarchy:

```
Corpus (name, metadata, source_type, citation, ...)
  └─ Utterance → Stanza → Analysis → Interpretation
                                    → Annotation (labels)

Claim → Evidence (links to utterances)
     → ClaimRevision (history)
     → related_claims (graph edges)
```

A single `.db` file can hold **multiple corpora**.  Each corpus has its own
name, metadata, and set of utterances.  Corpora are declared in the language
pack's `language.yaml` and synced to the database on startup; they can also
be created via the UI or Python API.  See [`languages/README.md`](../languages/README.md)
§6 for the full schema and `storage/README.md` for the SQL layout.

See `models/README.md` for detailed documentation of each class.

## Backwards compatibility

Legacy import paths still work via shim files:

```python
# These all work:
from structures import Analysis, Stanza, Utterance
from models.linguistic import Analysis, Stanza, Utterance

from claims import Claim, Evidence, get_claim_store
from models.claims import Claim, Evidence
from storage import get_claim_store
```

The shim files (`structures.py`, `claims.py` at the app root) re-export
from the new locations. Existing code does not need to change its imports.
