"""
Corpus load, save, and Google Drive sync operations.

Pure data operations that return status tuples — no Streamlit UI calls.
The caller (Discovery.py) handles displaying errors/success messages.
"""
from __future__ import annotations

import datetime as dt
import logging
import shutil
from pathlib import Path
from typing import Any, Optional

from models.linguistic import Corpus, Stanza
from storage import get_corpus_store
from engine.annotation.metrics import sort_analyses

_logger = logging.getLogger(__name__)


def load_corpus(
    corpus_id: int = 1,
    corpus_pickle_path: Optional[Path] = None,
    gdrive_available: bool = False,
) -> tuple[Corpus, Optional[str]]:
    """Load a corpus from the SQLite store with legacy fallbacks.

    Returns:
        (corpus, warning_message) where warning_message is None on success.
    """
    store = get_corpus_store()
    meta = store.get_corpus_meta(corpus_id) or {}
    corpus = Corpus(
        name=meta.get("name", "main"),
        description=meta.get("description", ""),
        source_type=meta.get("source_type", ""),
        date=meta.get("date", ""),
        speaker=meta.get("speaker", ""),
        citation=meta.get("citation", ""),
        variety=meta.get("variety", ""),
        medium=meta.get("medium", ""),
        transcriber=meta.get("transcriber", ""),
        license=meta.get("license", ""),
        notes=meta.get("notes", ""),
        metadata=meta.get("metadata", {}),
    )
    try:
        data = store.load(corpus_id=corpus_id)
        if data:
            corpus.data = data
            return corpus, None
    except Exception as e:
        _logger.debug("Storage layer load failed, falling back to legacy: %s", e)

    warning = None
    if corpus_id == 1 and corpus_pickle_path:
        if corpus_pickle_path.exists():
            corpus.load_corpus(str(corpus_pickle_path))
        elif gdrive_available:
            data = load_from_gdrive()
            if data is not None:
                corpus.data = data
            else:
                warning = "Starting with empty corpus; neither local nor Drive file found."
                corpus.data = []
        else:
            warning = ("No local corpus file found. Starting with an empty corpus. "
                       "(Google Drive sync is not configured.)")
            corpus.data = []
    else:
        corpus.data = []

    return corpus, warning


def ensure_stanzas(corpus: Corpus) -> None:
    """Ensure every utterance has a Stanza and analyses are sorted."""
    for utt in (corpus.data or []):
        if utt.stanza is None:
            utt.stanza = Stanza(surface=utt.surface, analyses=[])
        else:
            sort_analyses(utt.stanza)


def save_corpus(
    corpus_data: list,
    corpus_id: int,
    sqlite_db_path: Path,
    backup_dir: Path,
) -> tuple[bool, Optional[str]]:
    """Save corpus data via SQLite and create a timestamped backup.

    Returns:
        (success, error_message)
    """
    try:
        store = get_corpus_store()
        ok = store.save(corpus_data, corpus_id=corpus_id)
        if not ok:
            return False, "Storage-layer save returned failure."

        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        bak_path = backup_dir / f"{sqlite_db_path.name}.{stamp}.bak"
        shutil.copy2(str(sqlite_db_path), str(bak_path))
        return True, None
    except Exception as e:
        return False, f"Save failed: {e}"


def save_to_gdrive(corpus_data: list, corpus_id: int) -> tuple[bool, Optional[str]]:
    """Save corpus to SQLite, then upload to Google Drive.

    Returns:
        (success, error_message)
    """
    try:
        store = get_corpus_store()
        ok = store.save(corpus_data, corpus_id=corpus_id)
        if not ok:
            return False, "Local SQLite save failed; aborting Drive upload."
        ok_gd, msg = store.save_to_gdrive()
        if not ok_gd:
            return False, f"Drive upload failed: {msg}"
        return True, None
    except Exception as e:
        return False, f"Save to Google Drive failed: {e}"


def load_from_gdrive() -> Optional[list]:
    """Download the .db from Google Drive and reload corpus data.

    Returns:
        List of utterance data on success, None on failure.
    """
    try:
        store = get_corpus_store()
        ok, msg = store.load_from_gdrive()
        if not ok:
            _logger.warning("Drive download failed: %s", msg)
            return None
        data = store.load()
        return data if data else None
    except Exception as e:
        _logger.error("Load from Google Drive failed: %s", e)
        return None
