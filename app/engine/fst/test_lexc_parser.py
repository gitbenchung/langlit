"""Tests for engine.lexc_parser."""

import sys, os, textwrap, pytest
from pathlib import Path

# Ensure the app directory is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from models.dictionary import LexemeEntry, MorphEntry, compute_fingerprint
from engine.fst.lexc_parser import (
    parse_lexc,
    deduplicate_lexemes,
    group_lexemes_by_category,
    group_lexemes_by_gloss,
    group_morphology_by_lexicon,
)


# ---------------------------------------------------------------------------
# Fixtures: tiny lexc grammars
# ---------------------------------------------------------------------------

LEXC_PIPE_FORMAT = textwrap.dedent("""\
    Multichar_Symbols
    [V]     ! Verb
    [N]     ! Noun
    [S.1Sg] ! 1st person singular

    LEXICON Root
    VerbPrefix ;
    NounRoot ;

    LEXICON VerbPrefix
    [S.1Sg]|a+:a  VerbRoot ;

    LEXICON VerbRoot
    eat|ham:ham  V ; ! to eat
    go|kal:kal   V ; ! to go

    LEXICON V
    +: # ;

    LEXICON NounRoot
    water|shu:shu  NEnd ; ! water
    fire|talom:talom  NEnd ; ! fire

    LEXICON NEnd
    # ;
""")

LEXC_COLON_FORMAT = textwrap.dedent("""\
    Multichar_Symbols
    [V]     ! Verb
    [S.1Sg] ! 1st person singular

    LEXICON Root
    VerbPrefix ;

    LEXICON VerbPrefix
    [S.1Sg]+:a  VerbRoot ;

    LEXICON VerbRoot
    eat:ham  V ; ! to eat
    go:kal   V ; ! to go

    LEXICON V
    +: # ;
""")


@pytest.fixture
def pipe_lexc(tmp_path):
    p = tmp_path / "test_pipe.lexc"
    p.write_text(LEXC_PIPE_FORMAT)
    return p


@pytest.fixture
def colon_lexc(tmp_path):
    p = tmp_path / "test_colon.lexc"
    p.write_text(LEXC_COLON_FORMAT)
    return p


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestParseBasic:
    def test_pipe_format_lexicons(self, pipe_lexc):
        inv = parse_lexc(pipe_lexc)
        assert "VerbRoot" in inv.lexeme_lexicons
        assert "NounRoot" in inv.lexeme_lexicons
        assert "VerbPrefix" in inv.morphology_lexicons

    def test_pipe_format_lexemes(self, pipe_lexc):
        inv = parse_lexc(pipe_lexc)
        glosses = {e.gloss for e in inv.lexemes}
        assert "eat" in glosses
        assert "go" in glosses
        assert "water" in glosses
        assert "fire" in glosses

    def test_pipe_format_categories(self, pipe_lexc):
        """Category is now the lexicon name (not hardcoded Verb/Noun)."""
        inv = parse_lexc(pipe_lexc)
        by_cat = group_lexemes_by_category(inv.lexemes)
        assert "VerbRoot" in by_cat
        assert "NounRoot" in by_cat
        forms = {e.form for e in inv.lexemes}
        assert "ham" in forms
        assert "shu" in forms

    def test_pipe_format_definitions(self, pipe_lexc):
        inv = parse_lexc(pipe_lexc)
        eat = [e for e in inv.lexemes if e.gloss == "eat"][0]
        assert "to eat" in eat.definition

    def test_colon_format_lexemes(self, colon_lexc):
        inv = parse_lexc(colon_lexc)
        glosses = {e.gloss for e in inv.lexemes}
        assert "eat" in glosses
        assert "go" in glosses

    def test_colon_format_morphology(self, colon_lexc):
        inv = parse_lexc(colon_lexc)
        assert len(inv.morphology) > 0
        tags_found = {t for m in inv.morphology for t in m.tags}
        assert "S.1Sg" in tags_found

    def test_continuation_only_lines_skipped(self, pipe_lexc):
        """Lines like ``VerbPrefix ;`` in Root should not become lexemes."""
        inv = parse_lexc(pipe_lexc)
        forms = {e.form for e in inv.lexemes}
        assert "VerbPrefix" not in forms
        assert "NounRoot" not in forms


class TestDeduplication:
    def test_dedup_removes_exact_duplicates(self):
        entries = [
            LexemeEntry("ham", "eat", "to eat", "V_stem", "Verb"),
            LexemeEntry("ham", "eat", "to eat", "V_a_stem", "Verb"),
        ]
        result = deduplicate_lexemes(entries)
        assert len(result) == 1

    def test_dedup_keeps_longer_definition(self):
        entries = [
            LexemeEntry("ham", "eat", "eat", "V_stem", "Verb"),
            LexemeEntry("ham", "eat", "to eat food", "V_a_stem", "Verb"),
        ]
        result = deduplicate_lexemes(entries)
        assert len(result) == 1
        assert result[0].definition == "to eat food"


class TestGrouping:
    def test_group_by_gloss(self, pipe_lexc):
        inv = parse_lexc(pipe_lexc)
        by_gloss = group_lexemes_by_gloss(inv.lexemes)
        assert "eat" in by_gloss
        assert len(by_gloss["eat"]) >= 1

    def test_group_morphology_by_lexicon(self, pipe_lexc):
        inv = parse_lexc(pipe_lexc)
        by_lex = group_morphology_by_lexicon(inv.morphology)
        assert "VerbPrefix" in by_lex


class TestRealFile:
    """Tests against a real language-pack lexc if available."""

    @pytest.fixture
    def real_lexc(self):
        # Try several possible locations relative to test file
        lang_dir = Path(__file__).resolve().parent.parent.parent / "languages"
        candidates = []
        if lang_dir.exists():
            for lang in lang_dir.iterdir():
                fst_dir = lang / "fst"
                if fst_dir.exists():
                    for f in fst_dir.glob("*.lexc"):
                        candidates.append(f)
        if not candidates:
            # Also try one level up
            lang_dir2 = Path(__file__).resolve().parent.parent / "languages"
            if lang_dir2.exists():
                for lang in lang_dir2.iterdir():
                    fst_dir = lang / "fst"
                    if fst_dir.exists():
                        for f in fst_dir.glob("*.lexc"):
                            candidates.append(f)
        for path in candidates:
            if path.exists():
                return path
        pytest.skip("No language-pack lexc found")

    def test_real_parse(self, real_lexc):
        inv = parse_lexc(real_lexc)
        assert len(inv.lexemes) > 100
        assert len(inv.morphology) > 50

    def test_real_categories(self, real_lexc):
        """Category is the lexicon name; V_stem should have 50+ verbs."""
        inv = parse_lexc(real_lexc)
        inv.lexemes = deduplicate_lexemes(inv.lexemes)
        by_cat = group_lexemes_by_category(inv.lexemes)
        # The actual lexicon name is used as the category
        verb_cats = [k for k in by_cat if "v" in k.lower() or k.startswith("V_")]
        total_verbs = sum(len(by_cat[k]) for k in verb_cats)
        assert total_verbs > 50, f"Expected >50 verbs, got {total_verbs} across {verb_cats}"

    def test_real_gloss_grouping(self, real_lexc):
        inv = parse_lexc(real_lexc)
        by_gloss = group_lexemes_by_gloss(inv.lexemes)
        # "eat" should appear as a concept
        assert "eat" in by_gloss


# ---------------------------------------------------------------------------
# Fingerprint tests
# ---------------------------------------------------------------------------

class TestFingerprint:
    def test_deterministic(self):
        fp1 = compute_fingerprint("V_stem", "eat|ham", "ham", "Vsuff")
        fp2 = compute_fingerprint("V_stem", "eat|ham", "ham", "Vsuff")
        assert fp1 == fp2

    def test_length(self):
        fp = compute_fingerprint("V_stem", "eat|ham", "ham", "Vsuff")
        assert len(fp) == 16
        assert all(c in "0123456789abcdef" for c in fp)

    def test_different_inputs(self):
        fp1 = compute_fingerprint("V_stem", "eat|ham", "ham", "Vsuff")
        fp2 = compute_fingerprint("V_stem", "go|kal", "kal", "Vsuff")
        assert fp1 != fp2

    def test_field_order_matters(self):
        """Swapping upper and lower should change the fingerprint."""
        fp1 = compute_fingerprint("Lex", "a", "b", "C")
        fp2 = compute_fingerprint("Lex", "b", "a", "C")
        assert fp1 != fp2

    def test_entries_get_fingerprints(self, pipe_lexc):
        inv = parse_lexc(pipe_lexc)
        for e in inv.lexemes:
            assert e.fingerprint, f"Lexeme {e.form} has no fingerprint"
            assert len(e.fingerprint) == 16
        for m in inv.morphology:
            assert m.fingerprint, f"Morph {m.form} has no fingerprint"
            assert len(m.fingerprint) == 16

    def test_dedup_preserves_fingerprint(self):
        fp = compute_fingerprint("V_stem", "eat|ham", "ham", "Vsuff")
        entries = [
            LexemeEntry("ham", "eat", "to eat", "V_stem", "Verb", fingerprint=fp),
            LexemeEntry("ham", "eat", "to eat food", "V_a_stem", "Verb",
                        fingerprint=compute_fingerprint("V_a_stem", "eat|ham", "ham", "Vsuff")),
        ]
        result = deduplicate_lexemes(entries)
        assert len(result) == 1
        assert result[0].fingerprint == fp  # first one's fingerprint kept

    @pytest.fixture
    def pipe_lexc(self, tmp_path):
        p = tmp_path / "test_pipe.lexc"
        p.write_text(LEXC_PIPE_FORMAT)
        return p


# ---------------------------------------------------------------------------
# SqliteDictionaryStore tests
# ---------------------------------------------------------------------------

class TestSqliteDictionaryStore:
    @pytest.fixture
    def store(self, tmp_path):
        db = tmp_path / "test_dict.db"
        from storage.sqlite_backend import SqliteDictionaryStore
        return SqliteDictionaryStore(db_path=db)

    def test_upsert_and_get(self, store):
        fp = "abcd1234abcd1234"
        assert store.get_overlay(fp) is None
        assert store.upsert_overlay(fp, entry_type="lexeme", definition="to eat")
        ov = store.get_overlay(fp)
        assert ov is not None
        assert ov["definition"] == "to eat"
        assert ov["entry_type"] == "lexeme"

    def test_upsert_updates_partial(self, store):
        fp = "abcd1234abcd1234"
        store.upsert_overlay(fp, definition="original")
        store.upsert_overlay(fp, notes="a note")
        ov = store.get_overlay(fp)
        assert ov["definition"] == "original"  # not overwritten
        assert ov["notes"] == "a note"

    def test_metadata(self, store):
        fp = "1111222233334444"
        store.upsert_overlay(fp, metadata={"origin": ["Nahuatl"]})
        meta = store.get_metadata(fp)
        assert meta == {"origin": ["Nahuatl"]}
        # set_metadata appends a category
        store.set_metadata(fp, "register", ["archaic"])
        meta = store.get_metadata(fp)
        assert "origin" in meta
        assert "register" in meta

    def test_reconcile(self, store):
        store.upsert_overlay("aaa", definition="x")
        store.upsert_overlay("bbb", definition="y")
        store.upsert_overlay("ccc", definition="z")

        active = {"bbb", "ddd"}
        new, orphaned = store.reconcile(active)
        assert "ddd" in new
        assert "aaa" in orphaned
        assert "ccc" in orphaned
        assert "bbb" not in new
        assert "bbb" not in orphaned

    def test_delete_overlay(self, store):
        fp = "delme123delme123"
        store.upsert_overlay(fp, definition="temp")
        assert store.get_overlay(fp) is not None
        store.delete_overlay(fp)
        assert store.get_overlay(fp) is None

    def test_get_all_overlays(self, store):
        store.upsert_overlay("aa", definition="x")
        store.upsert_overlay("bb", definition="y")
        all_ov = store.get_all_overlays()
        assert len(all_ov) == 2
        assert "aa" in all_ov
        assert "bb" in all_ov

    def test_user_tracking(self, store):
        """upsert stores created_by/updated_by and passes user to changelog."""
        fp = "user_track_test1"
        store.upsert_overlay(fp, definition="v1", user="alice")
        ov = store.get_overlay(fp)
        assert ov["created_by"] == "alice"
        assert ov["updated_by"] == "alice"

        # Second edit by different user
        store.upsert_overlay(fp, notes="note", user="bob")
        ov = store.get_overlay(fp)
        assert ov["created_by"] == "alice"  # unchanged
        assert ov["updated_by"] == "bob"


# ---------------------------------------------------------------------------
# Lexc writer tests
# ---------------------------------------------------------------------------

class TestLexcWriter:
    def test_apply_patches_updates_comment(self):
        from engine.fst.lexc_writer import apply_patches
        source = textwrap.dedent("""\
            LEXICON VerbRoot
            eat:ham  V ; ! to eat
            go:kal   V ; ! to go
        """)
        patches = [
            {"upper": "eat", "lower": "ham", "continuation": "V",
             "new_definition": "to eat food"},
        ]
        result = apply_patches(source, patches)
        assert "! to eat food" in result
        assert "! to go" in result  # unchanged

    def test_apply_patches_adds_comment(self):
        from engine.fst.lexc_writer import apply_patches
        source = "eat:ham  V ;\n"
        patches = [
            {"upper": "eat", "lower": "ham", "continuation": "V",
             "new_definition": "to eat"},
        ]
        result = apply_patches(source, patches)
        assert "! to eat" in result

    def test_write_local(self, tmp_path):
        from engine.fst.lexc_writer import write_local
        f = tmp_path / "test.lexc"
        f.write_text("eat:ham  Vsuff ; ! to eat\n")
        patches = [
            {"upper": "eat", "lower": "ham", "continuation": "Vsuff",
             "new_definition": "to eat (updated)"},
        ]
        write_local(f, patches)
        result = f.read_text()
        assert "to eat (updated)" in result
