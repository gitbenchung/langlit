"""
Phonology module for Testlang (dummy language).

This is a **template** — copy it into your own language pack and
edit it to implement your language's phonological rules.

The module MUST export a single function:

    apply_phonology(s: str, *, to_surface: bool = True) -> str

This function is called by the Wordbuilder after morpheme
concatenation to convert an intermediate/underlying form into a
surface form.  The input string ``s`` is the raw concatenation of
morphemes (possibly containing special markers from your FST
grammar).  The returned string should be the pronounceable surface
form.

Quick-start
-----------
1. Copy this file into ``languages/<your_language>/phonology.py``.
2. Implement your rules inside ``apply_phonology()``.
3. In ``language.yaml``, set::

       phonology_module: "phonology"

   The app will import it automatically from your language pack
   directory.

If your language has **no** phonological alternations (surface form
== underlying form), you can leave this file as-is — it returns its
input unchanged.

Example rules you might implement
----------------------------------
- Vowel harmony
- Consonant voicing assimilation
- Nasal assimilation before stops
- Deletion of identical adjacent vowels
- Epenthesis to break illegal clusters

Each rule can be a small function called in sequence inside
``apply_phonology()``.  See an existing language pack's ``phonology.py``
for a full real-world example with BV/BC/AV/AC markers.
"""

from __future__ import annotations


def apply_phonology(s: str, *, to_surface: bool = True) -> str:
    """Apply phonological rules to convert underlying → surface form.

    Parameters
    ----------
    s : str
        The intermediate form produced by morpheme concatenation.
        May contain special markers, flags, etc. from your FST.
    to_surface : bool
        If True (default), strip any remaining internal markers
        and return a clean surface string.  If False, keep markers
        for debugging.

    Returns
    -------
    str
        The (optionally cleaned) surface form.

    Examples
    --------
    For Testlang this is an identity transform:

    >>> apply_phonology("awalken")
    'awalken'
    """
    # ----------------------------------------------------------------
    # TODO: Add your phonological rules here.
    #
    # A typical pattern is a pipeline of small rule functions:
    #
    #   s = rule_vowel_harmony(s)
    #   s = rule_nasal_assimilation(s)
    #   s = rule_cleanup_markers(s)
    #
    # Each function takes and returns a string.
    # ----------------------------------------------------------------
    return s
