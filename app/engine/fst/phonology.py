"""
No-op phonology module.

Returns input unchanged.  Use this as a starting point for a new language
or as the phonology_module for a language with no phonological alternations.
"""


def apply_phonology(s: str, *, to_surface: bool = True) -> str:
    """Identity transform — no phonological rules applied."""
    return s
