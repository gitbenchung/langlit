"""
No-op infix module.

Provides stub implementations of the generic infix API for languages
that don't use a root-internal infix system.  This serves as the
fallback when a language's infix module cannot be loaded.

Generic API names are the primary interface; legacy plural-specific
names are kept as backward-compatible aliases.
"""


# ── Generic API (primary) ────────────────────────────────────────

def get_valid_positions(stem: str, infix: str) -> list:
    """No infix positions available."""
    return []


def apply_infix(stem: str, infix: str, position: int) -> str:
    """No-op — returns stem unchanged."""
    return stem


def get_constraint_label(infix: str) -> str:
    """Return empty description."""
    return ""


def strip_brace_token(s: str) -> str:
    """No-op token stripping."""
    return ""


def contains_special_token(s: str, token: str) -> bool:
    """No special tokens in this language."""
    return False


# ── Legacy aliases (backward compat) ─────────────────────────────

get_valid_plural_positions = get_valid_positions
apply_plural_infix = apply_infix
get_plural_constraint_label = get_constraint_label
