#!/usr/bin/env python3
"""
Build a tiny sample corpus (testlang.db) for the dummy language pack.

Run from the repo root:
    python languages/dummy/build_corpus.py

Generates  languages/dummy/testlang.db
"""
import json
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "testlang.db"

UTTERANCES = [
    # (surface, gloss, stanza_surface, metadata_json)
    ("waasm",   "our name",        "waasm",   {"grammatical_tags": ["noun", "singular", "SeriesII", "possessive"]}),
    ("niya'ayu", "my grandfather",         "niya'ayu",      {"grammatical_tags": ["noun", "singular", "SeriesII", "possessive"]}),
    ("waa",   "name",        "waa",   {"grammatical_tags": ["noun", "singular", "Noun Root"]}),
]

ANALYSES = [
    # (utterance_offset, surface, start, end_idx, seq)
    # utterance_offset is 0-based; actual utterance_id is computed at insert time
    (0, "waasm",    0, 1, 0),
    (1, "niya'ayu",       0, 1, 0),
    (2, "waa", 0, 1, 0),
]

INTERPRETATIONS = [
    # (analysis_id, morphologics, meaning, ann_index)
    (1,  "waa+sm",      "waa+[-2SG.II]",       0),
    (2,  "niya'a+yu",      "grandfather+[-1SG.II.IRR]",       0),
    (3,  "waa", "name", 0),
]


def build():
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()

    c.executescript("""
    CREATE TABLE IF NOT EXISTS corpora (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL UNIQUE,
        description TEXT NOT NULL DEFAULT '',
        source_type TEXT NOT NULL DEFAULT '',
        date TEXT NOT NULL DEFAULT '',
        speaker TEXT NOT NULL DEFAULT '',
        citation TEXT NOT NULL DEFAULT '',
        variety TEXT NOT NULL DEFAULT '',
        medium TEXT NOT NULL DEFAULT '',
        transcriber TEXT NOT NULL DEFAULT '',
        license TEXT NOT NULL DEFAULT '',
        notes TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL DEFAULT (datetime('now')),
        metadata_json TEXT DEFAULT '{}'
    );

    CREATE TABLE IF NOT EXISTS utterances (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        corpus_id INTEGER NOT NULL DEFAULT 1 REFERENCES corpora(id),
        seq INTEGER NOT NULL DEFAULT 0,
        surface TEXT NOT NULL,
        gloss TEXT NOT NULL DEFAULT '',
        stanza_surface TEXT,
        metadata_json TEXT DEFAULT '{}'
    );
    CREATE INDEX IF NOT EXISTS idx_utterances_corpus ON utterances(corpus_id);
    CREATE UNIQUE INDEX IF NOT EXISTS idx_utterances_corpus_seq ON utterances(corpus_id, seq);

    CREATE TABLE IF NOT EXISTS analyses (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        utterance_id INTEGER NOT NULL REFERENCES utterances(id),
        surface TEXT,
        start INTEGER,
        end_idx INTEGER,
        seq INTEGER NOT NULL DEFAULT 0,
        metadata_json TEXT DEFAULT '{}'
    );
    CREATE INDEX IF NOT EXISTS idx_analyses_utt ON analyses(utterance_id);

    CREATE TABLE IF NOT EXISTS interpretations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        analysis_id INTEGER NOT NULL REFERENCES analyses(id),
        morphologics TEXT NOT NULL,
        meaning TEXT NOT NULL,
        ann_index INTEGER NOT NULL DEFAULT 0,
        labels_json TEXT DEFAULT '{}'
    );
    CREATE INDEX IF NOT EXISTS idx_interp_analysis ON interpretations(analysis_id);

    CREATE TABLE IF NOT EXISTS claims (
        id            TEXT PRIMARY KEY,
        title         TEXT NOT NULL,
        description   TEXT NOT NULL DEFAULT '',
        category      TEXT NOT NULL,
        subcategory   TEXT NOT NULL DEFAULT '',
        status        TEXT NOT NULL DEFAULT 'hypothesis',
        created_by    TEXT DEFAULT 'anonymous',
        created_at    TEXT NOT NULL,
        modified_by   TEXT DEFAULT 'anonymous',
        modified_at   TEXT NOT NULL,
        tags_json     TEXT DEFAULT '[]',
        notes         TEXT DEFAULT '',
        confidence    REAL,
        priority      TEXT,
        metadata_json TEXT DEFAULT '{}'
    );

    CREATE TABLE IF NOT EXISTS evidence (
        id              TEXT PRIMARY KEY,
        claim_id        TEXT NOT NULL,
        utterance_id    INTEGER NOT NULL,
        evidence_type   TEXT NOT NULL,
        note            TEXT DEFAULT '',
        added_by        TEXT DEFAULT '',
        added_at        TEXT NOT NULL,
        surface_preview TEXT DEFAULT '',
        gloss_preview   TEXT DEFAULT ''
    );

    CREATE TABLE IF NOT EXISTS claim_revisions (
        revision_id    TEXT PRIMARY KEY,
        claim_id       TEXT NOT NULL,
        timestamp      TEXT NOT NULL,
        modified_by    TEXT DEFAULT '',
        change_summary TEXT DEFAULT '',
        title          TEXT DEFAULT '',
        description    TEXT DEFAULT '',
        status         TEXT DEFAULT '',
        category       TEXT DEFAULT '',
        subcategory    TEXT DEFAULT ''
    );

    CREATE TABLE IF NOT EXISTS claim_relationships (
        id               INTEGER PRIMARY KEY,
        source_claim_id  TEXT NOT NULL,
        target_claim_id  TEXT NOT NULL,
        relationship     TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS subcategories (
        category    TEXT NOT NULL,
        subcategory TEXT NOT NULL,
        PRIMARY KEY (category, subcategory)
    );
    """)

    c.execute(
        "INSERT INTO corpora (name, description, source_type) VALUES (?, ?, ?)",
        ("main", "Sample corpus for Testlang", "grammar_text"),
    )
    corpus_id = c.lastrowid

    for i, (surface, gloss, stanza, meta) in enumerate(UTTERANCES):
        c.execute(
            "INSERT INTO utterances (corpus_id, seq, surface, gloss, stanza_surface, metadata_json) VALUES (?, ?, ?, ?, ?, ?)",
            (corpus_id, i, surface, gloss, stanza, json.dumps(meta)),
        )

    # Get the first utterance ID (AUTOINCREMENT, so 1-based)
    first_utt_id = c.execute("SELECT MIN(id) FROM utterances").fetchone()[0]

    for offset, surface, start, end, seq in ANALYSES:
        c.execute(
            "INSERT INTO analyses (utterance_id, surface, start, end_idx, seq) VALUES (?, ?, ?, ?, ?)",
            (first_utt_id + offset, surface, start, end, seq),
        )

    for aid, morph, meaning, ann in INTERPRETATIONS:
        c.execute(
            "INSERT INTO interpretations (analysis_id, morphologics, meaning, ann_index) VALUES (?, ?, ?, ?)",
            (aid, morph, meaning, ann),
        )

    conn.commit()
    print(f"Built {DB_PATH}  ({DB_PATH.stat().st_size} bytes)")
    print(f"  utterances:      {c.execute('SELECT COUNT(*) FROM utterances').fetchone()[0]}")
    print(f"  analyses:        {c.execute('SELECT COUNT(*) FROM analyses').fetchone()[0]}")
    print(f"  interpretations: {c.execute('SELECT COUNT(*) FROM interpretations').fetchone()[0]}")
    conn.close()


if __name__ == "__main__":
    build()
