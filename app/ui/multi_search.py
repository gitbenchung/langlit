"""Pure helpers for the multi-search UI on `pages/02_Search.py`.

No Streamlit imports here so these can be unit-tested in isolation. The
Search page imports these and combines them with `st.session_state`.

Concepts:

  searches : dict[search_id -> dict]
      The session-state registry of active searches. Each entry's shape is
      defined by the page (see SEARCH_STATE_KEYS below). Empty / never-run
      searches have `result_ids = []` and are still allowed.

  set_op : str
      How to combine multiple searches' result_ids into a final list of
      utterance ids. See `apply_set_op` for the supported modes.
"""

from __future__ import annotations

from typing import Any, Iterable

# Mirror the analysis palette used in the IGT renderer so a search's badge
# color matches the IGT analysis-band color where they overlap.  Keep these
# in sync with `app/ui/igt.py:ANALYSIS_PALETTE` and with the CSS variables
# `--hl-color-A..H` in `app/style/style_search.css`.
PALETTE: tuple[str, ...] = (
    "#c23b22",  # A
    "#3a86a8",  # B
    "#6b8e23",  # C
    "#d4761c",  # D
    "#7b2d8e",  # E
    "#2e8b74",  # F
    "#c7553b",  # G
    "#456990",  # H
)

# Which fields a search-state dict is expected to carry. Missing keys are
# tolerated by the merge logic — only `result_ids` is treated as load-bearing.
SEARCH_STATE_KEYS: tuple[str, ...] = (
    "label", "color", "type", "form_state",
    "query", "result_ids", "highlight_terms", "highlight_morphs",
    "scores", "ts",
)

# Hard cap on simultaneous search cards. The palette has 8 colors, so beyond
# 8 we'd start cycling and the visual distinction breaks. 8 is plenty for the
# "compare a handful of searches side by side" use case.
MAX_SEARCHES: int = 8


def next_search_id(existing: dict[str, Any]) -> str | None:
    """Return the next available label ("A", "B", … "H") not in `existing`.

    Returns None when the cap is hit so the caller can render a soft warning
    rather than crash. The labels also double as palette indices, so we never
    reuse a label.
    """
    used = set(existing.keys())
    for i in range(MAX_SEARCHES):
        sid = chr(ord("A") + i)
        if sid not in used:
            return sid
    return None


def palette_color(sid: str) -> str:
    """Map a search id ("A"-"H") to its palette color. Falls back to gray."""
    if not sid:
        return "#888"
    idx = ord(sid[0]) - ord("A")
    if 0 <= idx < len(PALETTE):
        return PALETTE[idx]
    return "#888"


def palette_index(sid: str) -> int:
    """Numeric index of a search id, used when emitting CSS class suffixes."""
    if not sid:
        return -1
    idx = ord(sid[0]) - ord("A")
    return idx if 0 <= idx < len(PALETTE) else -1


# ---------------------------------------------------------------------------
# Result merging + set ops
# ---------------------------------------------------------------------------


def _result_ids(search: dict[str, Any]) -> list[int]:
    return list(search.get("result_ids") or [])


def merge_results(
    searches: dict[str, dict[str, Any]],
    *,
    visible_uids: Iterable[int] | None = None,
) -> list[dict[str, Any]]:
    """Return one row per uid that any active search matched.

    Each row is::

        {
            "uid": int,
            "hits": list[search_id],          # which searches returned this uid
            "highlight_terms": dict[search_id, list[str]],  # for surface/gloss highlighting
            "highlight_morphs": dict[search_id, set[str]],  # phase-2 IGT highlights
            "max_score": float | None,        # max score across hits, for sorting
        }

    `visible_uids`, when provided, restricts the output to those uids (used to
    apply set-op filtering or "filter to selected" without rebuilding the
    merged-rows structure).

    Sort order:
      1. Rows with at least one numeric score: descending by `max_score`.
      2. Then rows without a score, in first-hit search order then uid order.
    """
    # uid -> aggregated row
    rows: dict[int, dict[str, Any]] = {}
    # First-seen position of each uid (used as a stable secondary sort key).
    seen_at: dict[int, int] = {}
    pos = 0

    for sid, search in searches.items():
        ids = _result_ids(search)
        if not ids:
            continue
        sterms = list(search.get("highlight_terms") or [])
        smorphs = set(search.get("highlight_morphs") or set())
        scores = search.get("scores") or None

        for uid in ids:
            row = rows.get(uid)
            if row is None:
                row = {
                    "uid": uid,
                    "hits": [],
                    "highlight_terms": {},
                    "highlight_morphs": {},
                    "max_score": None,
                }
                rows[uid] = row
                seen_at[uid] = pos
                pos += 1
            row["hits"].append(sid)
            if sterms:
                row["highlight_terms"][sid] = sterms
            if smorphs:
                row["highlight_morphs"][sid] = smorphs
            if scores is not None and uid in scores:
                s = float(scores[uid])
                if row["max_score"] is None or s > row["max_score"]:
                    row["max_score"] = s

    visible_set = set(visible_uids) if visible_uids is not None else None
    out = [
        row for row in rows.values()
        if visible_set is None or row["uid"] in visible_set
    ]

    # Score-sorted rows first; un-scored rows in their first-seen order.
    out.sort(
        key=lambda r: (
            0 if r["max_score"] is not None else 1,
            -(r["max_score"] or 0.0),
            seen_at.get(r["uid"], 0),
        )
    )
    return out


def apply_set_op(
    searches: dict[str, dict[str, Any]],
    mode: str,
    *,
    selected_uids: Iterable[int] | None = None,
) -> set[int]:
    """Compute the set of uids visible under the chosen set-op mode.

    Modes::

        "union"            — all uids in any active search (default)
        "intersection"     — uids that all *non-empty* searches share
        "only:<sid>"       — only the named search's results
        "exclusive:<sid>"  — uids in <sid> that NO other search returned
        "selected"         — uids in `selected_uids` (page's "filter to selected")

    Empty searches are ignored for `intersection` so a freshly-added empty
    card doesn't zero out everything.
    """
    if mode == "selected":
        return set(selected_uids or [])

    non_empty = {sid: set(_result_ids(s)) for sid, s in searches.items()
                 if _result_ids(s)}

    if mode.startswith("only:"):
        sid = mode.split(":", 1)[1]
        return non_empty.get(sid, set()).copy()

    if mode.startswith("exclusive:"):
        sid = mode.split(":", 1)[1]
        target = non_empty.get(sid, set()).copy()
        for other_sid, ids in non_empty.items():
            if other_sid != sid:
                target -= ids
        return target

    if mode == "intersection":
        if not non_empty:
            return set()
        sets = list(non_empty.values())
        out = sets[0].copy()
        for s in sets[1:]:
            out &= s
        return out

    # default: union
    out: set[int] = set()
    for ids in non_empty.values():
        out |= ids
    return out


# ---------------------------------------------------------------------------
# Highlight rendering
# ---------------------------------------------------------------------------


def _ci_indices(text: str, needle: str) -> list[tuple[int, int]]:
    """Return (start, end) spans where `needle` occurs in `text` (case-insensitive)."""
    if not needle:
        return []
    low = text.lower()
    nl = needle.lower()
    out: list[tuple[int, int]] = []
    i = 0
    while i < len(low):
        j = low.find(nl, i)
        if j < 0:
            break
        out.append((j, j + len(nl)))
        i = j + len(nl)
    return out


def highlight_multi(text: str, hits: dict[str, list[str]]) -> str:
    """Wrap matches in `<span class="hl-search hl-search-X">…</span>`.

    `hits = {search_id: [terms, ...]}`. Overlapping matches nest: the
    innermost span gets the underline most tightly bound to the text, and
    the CSS handles stacking the remaining searches' underlines beneath via
    the `.hl-search .hl-search` selector.

    Ordering rule: longer matches win the outermost span (so we don't break
    multi-character morphemes apart). Equal-length matches are stable in
    search-id order.
    """
    if not text or not hits:
        return text

    # Build the flat list of (start, end, sid, term) spans across all hits.
    spans: list[tuple[int, int, str, str]] = []
    for sid, terms in hits.items():
        for term in terms or []:
            for s, e in _ci_indices(text, term):
                spans.append((s, e, sid, term))

    if not spans:
        return text

    # Sort: longer spans first (so they wrap shorter ones), then by start,
    # then by sid for determinism.
    spans.sort(key=lambda x: (-(x[1] - x[0]), x[0], x[2]))

    # Apply outermost-first, building a list of (offset, insertion_string)
    # operations on the text. Use a balanced-tag approach: for each span,
    # insert opener at start and closer at end. Sort insertions by position
    # with closers-before-openers at the same position (so adjacent spans
    # don't cross-nest).
    inserts: list[tuple[int, int, str]] = []
    # second key: 0 = closer, 1 = opener — closers sort before openers at
    # the same position so two non-overlapping spans don't get tangled.
    for s, e, sid, _term in spans:
        inserts.append((s, 1, f'<span class="hl-search hl-search-{sid}">'))
        inserts.append((e, 0, "</span>"))
    inserts.sort(key=lambda x: (x[0], x[1]))

    out_parts: list[str] = []
    last = 0
    for pos, _kind, frag in inserts:
        if pos > last:
            out_parts.append(text[last:pos])
            last = pos
        out_parts.append(frag)
    if last < len(text):
        out_parts.append(text[last:])
    return "".join(out_parts)


__all__ = [
    "MAX_SEARCHES",
    "PALETTE",
    "SEARCH_STATE_KEYS",
    "apply_set_op",
    "highlight_multi",
    "merge_results",
    "next_search_id",
    "palette_color",
    "palette_index",
]
