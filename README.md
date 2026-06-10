# Structured Digitization — Corpus Analysis Tool

A [Streamlit](https://streamlit.io/) application for morphological analysis,
corpus annotation, and linguistic claim tracking.  The app is
**language-agnostic** — switch languages by pointing it at a different
*language pack* (see [`languages/README.md`](languages/README.md)).

---

## Quick start (local)

### Prerequisites

| Requirement | Notes |
|---|---|
| **Python 3.10–3.12** | The `hfst` dependency ships prebuilt wheels for these versions only (see note below) |
| **pip** | Comes with Python |
| **Git** | To clone the repo |

### 1. Clone the repository

```bash
git clone https://github.com/haberchr/langlit.git
cd langlit
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
# .venv\Scripts\activate    # Windows
```

### 3. Install dependencies

```bash
pip install -r app/requirements.txt
```

> **Note:** The `hfst` package (finite-state transducer engine) is a binary
> dependency. Prebuilt wheels exist for **Python 3.10–3.12 on macOS and
> Linux only** — there are currently no Windows or Python 3.13 wheels, so
> `pip install hfst` will try (and likely fail) to build from source there.
> On Windows, use [WSL](https://learn.microsoft.com/windows/wsl/) or the
> Dev Container below. For other failures, see the
> [HFST installation docs](https://github.com/hfst/hfst#installation).

### 4. Run the app

```bash
streamlit run app/Discovery.py
```

The app opens at **http://localhost:8501**. No secrets or external
services are required — it runs fully in local-only mode out of the box.

By default the app loads the **dummy** language pack.  To use a
different language:

```bash
LANGUAGE_PACK=languages/my_language streamlit run app/Discovery.py
```

See [`languages/README.md`](languages/README.md) for how to create your
own language pack.

---

## Optional configuration

### Environment variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `LANGUAGE_PACK` | Path to the active language pack directory | `languages/dummy` |
| `CORPUS_BACKEND` | Storage backend (`sqlite` or `pickle`) | `sqlite` |

### Secrets file

The app reads its configuration from a Streamlit secrets file. **This is
entirely optional** — every feature that depends on secrets degrades
gracefully when they are absent.

To configure optional features (Google Drive sync, LLM helpers, OIDC
authentication), copy the example file and fill in only the sections you
need:

```bash
cp app/.streamlit/secrets.toml.example app/.streamlit/secrets.toml
# then edit app/.streamlit/secrets.toml
```

| Section | Purpose | Required? |
|---------|---------|-----------|
| `[app]` | Storage backend choice, editing password | No — defaults to SQLite backend, editing locked |
| `[gdrive]` | Google Drive save/load | No — local file storage always works |
| `[openai]` | LLM-assisted features | No — those features are simply hidden |
| `[auth]` | Google OIDC sign-in | No — falls back to manual name entry |

See [`app/README.md`](app/README.md) for detailed configuration docs
(authentication setup, storage backends, data migration).

---

## Project layout

```
langlit/
├── app/                        # Streamlit application
│   ├── Discovery.py            # Main corpus annotation UI
│   ├── config.py               # YAML-driven language config loader
│   ├── engine/                 # FST, phonology, analysis, LLM engines
│   │   └── annotation/        # Batch annotation tools
│   │       ├── batch_analyze.py    # FST morphological analysis (gap-fill/full)
│   │       ├── batch_candidates.py # LLM candidate labelling
│   │       ├── run_trials.py       # Multi-model trial runner
│   │       └── README.md
│   ├── wordbuilder/            # Phrase/word generation (core, plural, UI)
│   │   └── generator.py        # FST-driven morphological surface generation
│   ├── pages/                  # Additional Streamlit pages
│   ├── models/                 # Data models (Utterance, Claim, …)
│   ├── storage/                # Persistence (SQLite default / pickle / GDrive)
│   ├── ui/                     # Shared UI components (IGT rendering, exports, auth)
│   ├── style/                  # CSS for the Streamlit pages
│   ├── mcp_server/             # MCP server exposing the corpus to AI agents
│   ├── notebooks/              # Demo notebooks (analyzer, wordbuilder)
│   ├── .streamlit/
│   │   └── secrets.toml.example  # Template for optional secrets
│   └── requirements.txt        # Python dependencies
├── languages/                  # Language packs (one per language)
│   ├── README.md               # ★ How-to guide for adding a language
│   └── dummy/                  # Testlang — minimal working example (default)
├── scripts/                    # Diagnostic & utility scripts
│   ├── cleanup_overlaps.py     # Corpus overlap cleanup utility
│   └── README.md
├── docs/
│   └── manuscript.pdf          # Paper describing the tool's design
└── README.md                   # ← you are here
```

## Dev Container / Codespaces

The repo includes a `.devcontainer/` configuration. Opening it in
GitHub Codespaces or VS Code Dev Containers will automatically install
dependencies and start the Streamlit server.

## Contributing

1. Fork the repo and create a feature branch.
2. Make your changes.
3. Test locally with `streamlit run app/Discovery.py`.
4. Open a pull request.

## License

This project is released under the [MIT License](LICENSE) — you are free
to use, modify, and adapt it for your own language.
