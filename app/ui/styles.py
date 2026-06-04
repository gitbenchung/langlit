"""Shared CSS loading helpers for Streamlit pages."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import streamlit as st


_APP_DIR = Path(__file__).resolve().parent.parent
_STYLE_DIR = _APP_DIR / "style"


def read_style(name: str, *, replacements: Mapping[str, str] | None = None) -> str:
    """Read a stylesheet from ``app/style`` regardless of current working directory."""
    css = (_STYLE_DIR / name).read_text(encoding="utf-8")
    for old, new in (replacements or {}).items():
        css = css.replace(old, new)
    return css


def inject_style(name: str, *, replacements: Mapping[str, str] | None = None) -> bool:
    """Inject one stylesheet from ``app/style``. Returns False if it is missing."""
    try:
        css = read_style(name, replacements=replacements)
    except FileNotFoundError:
        return False
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    return True


def inject_styles(*names: str, replacements: Mapping[str, Mapping[str, str]] | None = None) -> None:
    """Inject several stylesheets from ``app/style`` in order."""
    replacements = replacements or {}
    for name in names:
        inject_style(name, replacements=replacements.get(name))
