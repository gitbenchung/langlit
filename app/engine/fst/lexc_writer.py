"""
Lexc Writer — push definition / comment changes back into a ``.lexc`` file.

Two write-back modes:

* **local** — direct filesystem write (for local development).  The user
  is expected to ``git add`` / ``git commit`` afterward.

* **github** — API commit via PyGithub or the REST API, for Streamlit
  Community Cloud where the filesystem is read-only.  Requires a PAT in
  ``st.secrets["github"]["token"]`` and the repo name in
  ``st.secrets["github"]["repo"]``.

Both modes work the same way:

1. Read the ``.lexc`` file.
2. For each patch, find the matching entry line by reconstructing its
   structural prefix (``upper:lower  continuation ;``) and replace the
   ``! …`` comment portion (or add one if missing).
3. Write / commit the patched content.

The fingerprint is **not** written into the file; it is recomputed on
next parse and will match the same DB overlay row.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional


# ------------------------------------------------------------------
# Environment detection
# ------------------------------------------------------------------

def _is_streamlit_cloud() -> bool:
    """Best-effort detection of Streamlit Community Cloud."""
    import os
    # SCC sets HOME=/home/appuser and has no writable /app outside /tmp
    return os.environ.get("HOME", "") == "/home/appuser"


def _detect_mode() -> str:
    """Return ``"github"`` on SCC, ``"local"`` otherwise."""
    return "github" if _is_streamlit_cloud() else "local"


# ------------------------------------------------------------------
# Patch application (pure — works on text, no I/O)
# ------------------------------------------------------------------

def _build_line_key(upper: str, lower: str, continuation: str) -> str:
    """Build the non-comment portion of a lexc entry for matching.

    The returned string is a regex-safe prefix that should appear at the
    start of the entry line (after optional whitespace).
    """
    if upper == lower:
        mapping = re.escape(upper)
    else:
        mapping = re.escape(f"{upper}:{lower}")
    cont = re.escape(continuation)
    # Match:  mapping <whitespace> continuation <whitespace> ;
    return rf"{mapping}\s+{cont}\s*;"


def apply_patches(
    source: str,
    patches: list[dict],
) -> str:
    """Apply definition patches to lexc source text.

    Parameters
    ----------
    source : str
        Full contents of the ``.lexc`` file.
    patches : list[dict]
        Each dict has ``upper``, ``lower``, ``continuation``, and
        ``new_definition`` keys.

    Returns
    -------
    str
        The patched source text.
    """
    lines = source.splitlines(keepends=True)

    for patch in patches:
        key_re = re.compile(
            r"^(\s*)"                   # leading whitespace
            + _build_line_key(
                patch["upper"], patch["lower"], patch["continuation"]
            )
            + r"(\s*!.*)?$"             # optional existing comment
        )
        new_comment = f' ! {patch["new_definition"]}'

        for i, line in enumerate(lines):
            m = key_re.match(line.rstrip("\n\r"))
            if m:
                # Reconstruct line: everything before the `;`, then `; ! def`
                before_comment = re.split(r"\s*!\s*", line.rstrip("\n\r"), maxsplit=1)[0].rstrip()
                eol = "\n" if line.endswith("\n") else ""
                lines[i] = f"{before_comment}{new_comment}{eol}"
                break  # one patch per entry

    return "".join(lines)


# ------------------------------------------------------------------
# Local write-back
# ------------------------------------------------------------------

def write_local(lexc_path: str | Path, patches: list[dict]) -> bool:
    """Apply patches and write the file back to disk.

    Returns True on success.
    """
    p = Path(lexc_path)
    source = p.read_text(encoding="utf-8")
    patched = apply_patches(source, patches)
    if patched == source:
        return True  # nothing changed
    p.write_text(patched, encoding="utf-8")
    return True


# ------------------------------------------------------------------
# GitHub API write-back
# ------------------------------------------------------------------

def write_github(
    lexc_repo_path: str,
    patches: list[dict],
    commit_message: str = "Update dictionary definitions",
    branch: str = "main",
) -> tuple[bool, str]:
    """Apply patches and commit via GitHub API.

    Parameters
    ----------
    lexc_repo_path : str
        Path of the ``.lexc`` file **relative to the repo root**
        (e.g. ``"languages/LANG/fst/lang_dediacritized_down.lexc"``).
    patches : list[dict]
        Same format as :func:`apply_patches`.
    commit_message : str
        Git commit message.
    branch : str
        Target branch.

    Returns
    -------
    (ok, message) : tuple[bool, str]
    """
    try:
        import streamlit as st
        token = st.secrets["github"]["token"]
        repo_name = st.secrets["github"]["repo"]
    except Exception as e:
        return False, f"GitHub secrets not configured: {e}"

    try:
        from github import Github
    except ImportError:
        return False, "PyGithub not installed (pip install PyGithub)"

    try:
        g = Github(token)
        repo = g.get_repo(repo_name)
        contents = repo.get_contents(lexc_repo_path, ref=branch)
        source = contents.decoded_content.decode("utf-8")
        patched = apply_patches(source, patches)
        if patched == source:
            return True, "No changes needed"
        repo.update_file(
            path=lexc_repo_path,
            message=commit_message,
            content=patched,
            sha=contents.sha,
            branch=branch,
        )
        return True, f"Committed to {repo_name}@{branch}"
    except Exception as e:
        return False, f"GitHub API error: {e}"


# ------------------------------------------------------------------
# Unified entry point
# ------------------------------------------------------------------

def write_back(
    lexc_path: str | Path,
    patches: list[dict],
    *,
    mode: str = "auto",
    lexc_repo_path: Optional[str] = None,
    commit_message: str = "Update dictionary definitions",
    branch: str = "main",
) -> tuple[bool, str]:
    """Write definition patches back to the ``.lexc`` file.

    Parameters
    ----------
    lexc_path : str or Path
        Absolute path to the local ``.lexc`` file (used in local mode
        and as fallback for reading in GitHub mode).
    patches : list[dict]
        Each dict: ``{upper, lower, continuation, new_definition}``.
    mode : str
        ``"local"``, ``"github"``, or ``"auto"`` (detect from environment).
    lexc_repo_path : str, optional
        Repo-relative path for the GitHub mode.  Required if
        ``mode="github"``.
    commit_message : str
        Commit message for GitHub mode.
    branch : str
        Branch for GitHub mode.

    Returns
    -------
    (ok, message) : tuple[bool, str]
    """
    if not patches:
        return True, "No patches to apply"

    if mode == "auto":
        mode = _detect_mode()

    if mode == "local":
        try:
            write_local(lexc_path, patches)
            return True, f"Wrote {len(patches)} patch(es) to {lexc_path}"
        except Exception as e:
            return False, f"Local write error: {e}"
    elif mode == "github":
        if not lexc_repo_path:
            return False, "lexc_repo_path required for GitHub mode"
        return write_github(
            lexc_repo_path, patches,
            commit_message=commit_message,
            branch=branch,
        )
    else:
        return False, f"Unknown mode: {mode}"
