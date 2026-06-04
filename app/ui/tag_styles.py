"""
Stable tag glossary and color mapping for morphological feature tags.

Parses tag definitions from lexc Multichar_Symbols comments and assigns
deterministic colors so the same tag always gets the same visual treatment
across pages and sessions.
"""
from __future__ import annotations

import re

TAG_PALETTE: list[tuple[int, int, int]] = [
    (210, 105, 52),   # warm orange
    (58, 134, 186),   # steel blue
    (140, 100, 170),  # muted purple
    (72, 150, 100),   # forest green
    (190, 80, 90),    # dusty red
    (160, 140, 50),   # olive gold
    (90, 140, 160),   # teal
    (175, 95, 135),   # mauve
    (110, 130, 70),   # sage
    (180, 120, 80),   # sienna
    (80, 120, 180),   # cornflower
    (150, 90, 120),   # plum
    (100, 160, 130),  # jade
    (170, 110, 60),   # rust
    (120, 100, 160),  # lavender
    (85, 155, 85),    # fern
]

SEMANTIC_COLOR: tuple[int, int, int] = (120, 115, 105)


def build_tag_glossary(tags_list_text: str) -> dict[str, str]:
    """Parse tag definitions from lexc Multichar_Symbols comment block.

    Each line like ``[Imp]  ! Imperative Mood`` maps the tag inner text
    to its human-readable description.
    """
    glossary: dict[str, str] = {}
    for line in tags_list_text.splitlines():
        m = re.match(r'^\[([^\]]+)\]\s+!\s*(.+)$', line.strip())
        if m:
            glossary[m.group(1)] = m.group(2).strip()
    return glossary


def tag_color(tag_inner: str) -> tuple[int, int, int]:
    """Return a stable RGB color for a bracketed tag (without brackets)."""
    return TAG_PALETTE[hash(tag_inner) % len(TAG_PALETTE)]


def tag_css(rgb: tuple[int, int, int], vibrant: bool = False) -> tuple[str, str, str]:
    """Return (bg, border, text) CSS color strings for a tag pill."""
    r, g, b = rgb
    if vibrant:
        return (
            f"rgba({r},{g},{b},0.25)",
            f"rgba({r},{g},{b},0.50)",
            f"rgb({max(0, r - 40)},{max(0, g - 40)},{max(0, b - 40)})",
        )
    return (
        f"rgba({r},{g},{b},0.10)",
        f"rgba({r},{g},{b},0.22)",
        f"rgb({r},{g},{b})",
    )
