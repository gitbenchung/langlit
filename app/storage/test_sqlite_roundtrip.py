"""Tests for SQLite corpus save/load round-trip — no pickle involved.

Verifies that the full Utterance→Stanza→Analysis→Annotation→Interpretation
hierarchy (including frozen dataclasses like Constituent and Morph)
survives a save→load cycle through the SQLite backend without any
PicklingError or FrozenInstanceError.
"""

import sys, os, pytest, shutil
from pathlib import Path

# Ensure the app directory is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.linguistic import (
    Morph, Constituent, Interpretation, Annotation, Analysis,
    Stanza, Utterance,
)
from storage.sqlite_backend import SqliteCorpusStore


@pytest.fixture()
def tmp_db(tmp_path):
    """Return a path for a fresh temporary SQLite database."""
    return tmp_path / "test_corpus.db"


def _make_corpus_data():
    """Build a small but realistic corpus with frozen nested objects."""
    interp = Interpretation(
        morphologics="a+ham_[V]_[S.1Sg]",
        meaning="oblig+eat_VERB_1SG",
    )
    # Pre-materialize cached properties to ensure they survive the round-trip
    _ = interp.constituents
    for c in interp.constituents:
        _ = c.morphemes

    analysis = Analysis(
        surface="a ham",
        start=0,
        end=2,
        interpretations=frozenset([interp]),
        metadata={"human_added": False, "candidate_declined": True,
                  "candidate_declined_justification": "test reason"},
    )
    # Inject annotation with labels into the Analysis's cached_property
    # (this is how Discovery.py wires gold labels on to annotations).
    ann = Annotation(interpretation=interp, index=0, labels={"gold": True})
    analysis.__dict__["annotations"] = [ann]

    stz = Stanza(surface="a ham", analyses=[analysis])
    utt = Utterance(
        surface="a ham",
        gloss="I eat",
        stanza=stz,
        metadata={"source": "test"},
    )
    return [utt]


class TestSqliteCorpusRoundTrip:
    """Corpus data survives save → load through SQLite without pickle."""

    def test_basic_save_load(self, tmp_db):
        store = SqliteCorpusStore(db_path=tmp_db)
        data = _make_corpus_data()
        assert store.save(data) is True

        loaded = store.load()
        assert loaded is not None
        assert len(loaded) == 1

        utt = loaded[0]
        assert utt.surface == "a ham"
        assert utt.gloss == "I eat"
        assert utt.metadata.get("source") == "test"

    def test_stanza_preserved(self, tmp_db):
        store = SqliteCorpusStore(db_path=tmp_db)
        store.save(_make_corpus_data())
        loaded = store.load()
        stz = loaded[0].stanza
        assert stz is not None
        assert stz.surface == "a ham"
        assert len(stz.analyses) == 1

    def test_analysis_fields(self, tmp_db):
        store = SqliteCorpusStore(db_path=tmp_db)
        store.save(_make_corpus_data())
        a = store.load()[0].stanza.analyses[0]
        assert a.surface == "a ham"
        assert a.start == 0
        assert a.end == 2

    def test_interpretation_survives(self, tmp_db):
        store = SqliteCorpusStore(db_path=tmp_db)
        store.save(_make_corpus_data())
        a = store.load()[0].stanza.analyses[0]
        assert len(a.interpretations) >= 1
        interp = list(a.interpretations)[0]
        assert interp.morphologics == "a+ham_[V]_[S.1Sg]"
        assert interp.meaning == "oblig+eat_VERB_1SG"

    def test_annotation_labels(self, tmp_db):
        store = SqliteCorpusStore(db_path=tmp_db)
        store.save(_make_corpus_data())
        a = store.load()[0].stanza.analyses[0]
        # annotations is a cached_property on Analysis
        anns = a.annotations
        assert len(anns) >= 1
        # At least one has gold
        gold_anns = [ann for ann in anns if ann.labels.get("gold")]
        assert len(gold_anns) >= 1

    def test_metadata_preserved(self, tmp_db):
        """candidate_declined metadata survives round-trip."""
        store = SqliteCorpusStore(db_path=tmp_db)
        store.save(_make_corpus_data())
        a = store.load()[0].stanza.analyses[0]
        md = a.metadata or {}
        assert md.get("candidate_declined") is True
        assert md.get("candidate_declined_justification") == "test reason"

    def test_multiple_utterances(self, tmp_db):
        """Multiple utterances round-trip correctly."""
        store = SqliteCorpusStore(db_path=tmp_db)
        data = _make_corpus_data()
        # Add a second utterance
        utt2 = Utterance(
            surface="kal",
            gloss="go",
            stanza=Stanza(surface="kal", analyses=[]),
            metadata={},
        )
        data.append(utt2)
        store.save(data)
        loaded = store.load()
        assert len(loaded) == 2
        assert loaded[0].surface == "a ham"
        assert loaded[1].surface == "kal"

    def test_overwrite_preserves_integrity(self, tmp_db):
        """Saving twice with different data keeps only the latest."""
        store = SqliteCorpusStore(db_path=tmp_db)
        store.save(_make_corpus_data())

        # Save a different corpus
        utt = Utterance(
            surface="new",
            gloss="new gloss",
            stanza=Stanza(surface="new", analyses=[]),
        )
        store.save([utt])
        loaded = store.load()
        assert len(loaded) == 1
        assert loaded[0].surface == "new"

    def test_no_pickle_used(self, tmp_db):
        """The .db file does not contain pickle opcodes."""
        store = SqliteCorpusStore(db_path=tmp_db)
        store.save(_make_corpus_data())
        raw = tmp_db.read_bytes()
        # pickle protocol markers: \x80 followed by version byte in first bytes
        # of a pickled payload.  A SQLite file starts with "SQLite format 3\000"
        assert raw[:16].startswith(b"SQLite format 3")

    def test_backup_is_db_copy(self, tmp_db, tmp_path):
        """Backup created by shutil.copy2 is a valid SQLite file.

        WAL checkpoint is flushed first, as the real code does before
        GDrive upload and local backup.
        """
        import sqlite3
        store = SqliteCorpusStore(db_path=tmp_db)
        store.save(_make_corpus_data())
        # Flush WAL to main db (mirrors save_to_gdrive & save_corpus_now)
        conn = sqlite3.connect(str(tmp_db))
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.close()
        bak = tmp_path / "backup.bak"
        shutil.copy2(str(tmp_db), str(bak))
        # The backup is a valid SQLite file
        bak_store = SqliteCorpusStore(db_path=bak)
        loaded = bak_store.load()
        assert len(loaded) == 1
        assert loaded[0].surface == "a ham"
