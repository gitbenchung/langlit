"""
Pickle backward-compatibility shim.

Old corpus pickle files reference
``structures.Utterance``.  As long as this module exists and
re-exports the class, ``pickle.load()`` can resolve it.

This file is ONLY needed for loading legacy pickle data — typically
via ``storage/migrate.py``.  No application code should import from
here; use ``models.linguistic`` directly.
"""

from models.linguistic import (       # noqa: F401
    Morph,
    Constituent,
    Interpretation,
    Annotation,
    Analysis,
    Stanza,
    Utterance,
    Corpus,
)
