"""
Storage abstraction layer.

Entry point for all persistence.  Pages and services call
``get_claim_store()``, ``get_corpus_store()``, etc. and get back
concrete implementations without knowing which backend is in use.

Backend selection priority:
  1. Environment variable ``CORPUS_BACKEND``
  2. Streamlit secrets  ``st.secrets["app"]["backend"]``
  3. Fallback: ``"sqlite"``

Valid values: ``"pickle"`` or ``"sqlite"``.
Run ``python -m storage.migrate`` to convert data between backends.
"""

import logging
import os
from pathlib import Path
from typing import Optional

try:
    from config import (
        CORPUS_PICKLE_FILENAME, CLAIMS_PICKLE_FILENAME,
        SQLITE_DB_FILENAME, SQLITE_DB_PATH,
    )
except ImportError:
    CORPUS_PICKLE_FILENAME = "corpus.pkl"
    CLAIMS_PICKLE_FILENAME = "claims.pkl"
    SQLITE_DB_FILENAME = "corpus.db"
    SQLITE_DB_PATH = Path(__file__).resolve().parent.parent / SQLITE_DB_FILENAME

from storage.changelog import SqliteChangeLogger

_logger = logging.getLogger(__name__)

# ---- Backend selection ------------------------------------------------

def _resolve_backend() -> str:
    """Resolve storage backend from config chain."""
    # 1. Environment variable (CORPUS_BACKEND; legacy LANGLIT_BACKEND still works)
    env = os.environ.get("CORPUS_BACKEND", "").strip().lower()
    if not env:
        env = os.environ.get("LANGLIT_BACKEND", "").strip().lower()
    if env in ("pickle", "sqlite"):
        return env
    # 2. Streamlit secrets
    try:
        import streamlit as st
        val = st.secrets["app"]["backend"]
        if isinstance(val, str) and val.strip().lower() in ("pickle", "sqlite"):
            return val.strip().lower()
    except Exception:
        pass
    # 3. Fallback
    return "sqlite"


BACKEND = _resolve_backend()


def get_backend() -> str:
    """Return the active backend name. Useful for UI display."""
    return BACKEND


if BACKEND == "sqlite":
    from storage.sqlite_backend import SqliteClaimStore as _ClaimCls
    from storage.sqlite_backend import SqliteCorpusStore as _CorpusCls
else:
    from storage.pickle_backend import PickleClaimStore as _ClaimCls
    from storage.pickle_backend import PickleCorpusStore as _CorpusCls

# ---- Data detection ---------------------------------------------------

_THIS_DIR = Path(__file__).resolve().parent.parent  # app/
_PICKLE_FILES = [_THIS_DIR / CORPUS_PICKLE_FILENAME, _THIS_DIR / CLAIMS_PICKLE_FILENAME]
_SQLITE_FILE = SQLITE_DB_PATH


def _data_exists_for(backend: str) -> bool:
    """Check whether data files exist for the given backend."""
    if backend == "sqlite":
        if not _SQLITE_FILE.exists():
            return False
        try:
            import sqlite3
            conn = sqlite3.connect(str(_SQLITE_FILE))
            count = conn.execute("SELECT COUNT(*) FROM utterances").fetchone()[0]
            conn.close()
            return count > 0
        except Exception:
            return False
    else:  # pickle
        return any(p.exists() for p in _PICKLE_FILES)


_migration_checked = False


def _check_and_warn():
    """Warn if the active backend has no data but the other does.

    Called once on first factory invocation.  Shows a Streamlit warning
    with the exact migration command.  Does nothing on a fresh clone
    (no data in either backend).
    """
    global _migration_checked
    if _migration_checked:
        return
    _migration_checked = True

    if _data_exists_for(BACKEND):
        return  # All good

    other = "pickle" if BACKEND == "sqlite" else "sqlite"
    if not _data_exists_for(other):
        _logger.info("No existing data found. Starting fresh with %s backend.", BACKEND)
        return

    # Data exists in the other backend but not this one
    if BACKEND == "sqlite":
        cmd = "python -m storage.migrate"
        msg = (
            f"Backend is set to **sqlite** but no data was found in "
            f"`{SQLITE_DB_FILENAME}`.  Data exists in pickle format.  "
            f"Run `{cmd}` to import it, or set backend to `pickle`."
        )
    else:
        cmd = "python -m storage.migrate --direction sqlite-to-pickle"
        msg = (
            f"Backend is set to **pickle** but no pickle files were found.  "
            f"Data exists in `{SQLITE_DB_FILENAME}`.  "
            f"Run `{cmd}` to export it, or set backend to `sqlite`."
        )

    try:
        import streamlit as st
        st.warning(msg, icon="\u26a0\ufe0f")
    except Exception:
        _logger.warning("%s", msg)


# ---- Singletons -------------------------------------------------------
_claim_store = None
_corpus_store = None
_dictionary_store = None
_question_store = None
_changelog = None


def get_changelog() -> SqliteChangeLogger:
    global _changelog
    if _changelog is None:
        _changelog = SqliteChangeLogger(str(_THIS_DIR / "changelog.db"))
    return _changelog


def get_claim_store(filepath=None):
    global _claim_store
    _check_and_warn()
    if _claim_store is None:
        if BACKEND == "sqlite":
            _claim_store = _ClaimCls(db_path=filepath, changelog=get_changelog())
        else:
            _claim_store = _ClaimCls(filepath, changelog=get_changelog())
    return _claim_store


def reload_claim_store(filepath=None):
    global _claim_store
    if BACKEND == "sqlite":
        _claim_store = _ClaimCls(db_path=filepath, changelog=get_changelog())
    else:
        _claim_store = _ClaimCls(filepath, changelog=get_changelog())
    return _claim_store


def _default_corpus_name() -> str | None:
    """Return the first YAML-declared corpus name, or None."""
    try:
        from config import CORPUS_DEFINITIONS
        if CORPUS_DEFINITIONS:
            return CORPUS_DEFINITIONS[0].name
    except Exception:
        pass
    return None


def get_corpus_store(filepath=None):
    global _corpus_store
    _check_and_warn()
    if _corpus_store is None:
        if BACKEND == "sqlite":
            _corpus_store = _CorpusCls(
                db_path=filepath, changelog=get_changelog(),
                default_corpus_name=_default_corpus_name(),
            )
        else:
            _corpus_store = _CorpusCls(filepath, changelog=get_changelog())
    return _corpus_store


def reload_corpus_store(filepath=None):
    global _corpus_store
    if BACKEND == "sqlite":
        _corpus_store = _CorpusCls(
            db_path=filepath, changelog=get_changelog(),
            default_corpus_name=_default_corpus_name(),
        )
    else:
        _corpus_store = _CorpusCls(filepath, changelog=get_changelog())
    return _corpus_store


def get_question_store(filepath=None):
    """Return the singleton question store.

    Always uses SQLite (lives in the same ``.db`` as corpus + claims).
    """
    global _question_store
    if _question_store is None:
        from storage.sqlite_backend import SqliteQuestionStore
        _question_store = SqliteQuestionStore(
            db_path=filepath, changelog=get_changelog(),
        )
    return _question_store


def reload_question_store(filepath=None):
    global _question_store
    from storage.sqlite_backend import SqliteQuestionStore
    _question_store = SqliteQuestionStore(
        db_path=filepath, changelog=get_changelog(),
    )
    return _question_store


_review_store = None


def get_review_store(filepath=None):
    """Return the singleton review (proposed-change) store.

    Always uses SQLite (lives in the same ``.db`` as corpus + claims).
    """
    global _review_store
    if _review_store is None:
        from storage.sqlite_backend import SqliteReviewStore
        _review_store = SqliteReviewStore(
            db_path=filepath, changelog=get_changelog(),
        )
    return _review_store


def reload_review_store(filepath=None):
    global _review_store
    from storage.sqlite_backend import SqliteReviewStore
    _review_store = SqliteReviewStore(
        db_path=filepath, changelog=get_changelog(),
    )
    return _review_store


_corpus_review_store = None


def get_corpus_review_store(filepath=None):
    """Return the singleton corpus-annotation review store.

    Always uses SQLite (lives in the same ``.db`` as corpus + claims).
    """
    global _corpus_review_store
    if _corpus_review_store is None:
        from storage.sqlite_backend import SqliteCorpusReviewStore
        _corpus_review_store = SqliteCorpusReviewStore(
            db_path=filepath, changelog=get_changelog(),
        )
    return _corpus_review_store


def reload_corpus_review_store(filepath=None):
    global _corpus_review_store
    from storage.sqlite_backend import SqliteCorpusReviewStore
    _corpus_review_store = SqliteCorpusReviewStore(
        db_path=filepath, changelog=get_changelog(),
    )
    return _corpus_review_store


def get_dictionary_store(filepath=None):
    """Return the singleton dictionary metadata overlay store.

    Currently only SQLite is supported (the overlay lives in the same
    ``.db`` file as corpus + claims, so GDrive sync covers it).
    Falls back to SQLite regardless of the ``BACKEND`` setting since
    the overlay is always relational.
    """
    global _dictionary_store
    if _dictionary_store is None:
        from storage.sqlite_backend import SqliteDictionaryStore
        _dictionary_store = SqliteDictionaryStore(
            db_path=filepath, changelog=get_changelog(),
        )
    return _dictionary_store


def reload_dictionary_store(filepath=None):
    global _dictionary_store
    from storage.sqlite_backend import SqliteDictionaryStore
    _dictionary_store = SqliteDictionaryStore(
        db_path=filepath, changelog=get_changelog(),
    )
    return _dictionary_store
