"""
FST subpackage — HFST engine, lexc parsing/writing, phonology.
"""
from engine.fst.engine import (          # noqa: F401
    get_engine,
    get_fst_engine,
    is_fst_available,
    analyze_surface,
    analyze_spans,
    analyze_spans_with_splits,
    remove_overlapping_analyses,
    analyze_stanza,
    analyze_word,
    analyze_words,
    get_engine_fst,
    ENABLE_SPLIT_ANALYSIS,
)
from engine.fst.lexc_parser import (     # noqa: F401
    parse_lexc,
    deduplicate_lexemes,
    group_lexemes_by_category,
    group_lexemes_by_gloss,
    group_morphology_by_lexicon,
    LexemeEntry,
    MorphEntry,
    LexcInventory,
)
from engine.fst.lexc_writer import (     # noqa: F401
    apply_patches,
    write_local,
    write_github,
    write_back,
)
from engine.fst.phonology import apply_phonology  # noqa: F401
