"""Side-effect-free corpus loader shared by Streamlit pages.

Pages such as Search, Claims, and the read-only Corpus Viewer should not import
``Discovery.py`` just to get corpus data, because importing Discovery executes
its module-level annotation UI. This module wraps the pure corpus-manager load
path and keeps the shared ``st.cache_resource`` behavior in one place.
"""

from __future__ import annotations

import logging
from pathlib import Path

import streamlit as st

from engine.corpus_manager import ensure_stanzas, load_corpus as _load_corpus
from models.linguistic import Corpus
from storage.gdrive import is_gdrive_configured

try:
    from config import CORPUS_PICKLE_FILENAME
except Exception:
    CORPUS_PICKLE_FILENAME = "corpus.pkl"

_logger = logging.getLogger(__name__)

_GDRIVE_AVAILABLE = is_gdrive_configured()
_CORPUS_PATH = Path(__file__).resolve().parent / CORPUS_PICKLE_FILENAME


@st.cache_resource
def load_corpus(corpus_id: int = 1) -> Corpus:
    """Load one corpus without rendering any page UI.

    The underlying manager returns optional warning text for interactive pages;
    shared readers log that warning instead of displaying Streamlit elements.
    """
    corpus, warning = _load_corpus(
        corpus_id=corpus_id,
        corpus_pickle_path=_CORPUS_PATH,
        gdrive_available=_GDRIVE_AVAILABLE,
    )
    if warning:
        _logger.warning(warning)
    ensure_stanzas(corpus)
    return corpus


__all__ = ["Corpus", "load_corpus"]