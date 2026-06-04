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
    ("nawalka",   "I walk",        "nawalka",   {"grammatical_tags": ["intransitive verb", "present tense", "first person singular"]}),
    ("nawalkapas","I walked",      "nawalkapas",{"grammatical_tags": ["intransitive verb", "past tense", "first person singular"]}),
    ("kawalka",   "you walk",      "kawalka",   {"grammatical_tags": ["intransitive verb", "present tense", "second person singular"]}),
    ("tawalka",   "he/she walks",  "tawalka",   {"grammatical_tags": ["intransitive verb", "present tense", "third person singular"]}),
    ("nasiya",    "I see",         "nasiya",    {"grammatical_tags": ["transitive verb", "present tense", "first person singular"]}),
    ("nasiyapas", "I saw",         "nasiyapas", {"grammatical_tags": ["transitive verb", "past tense", "first person singular"]}),
    ("taita",     "he/she eats",   "taita",     {"grammatical_tags": ["transitive verb", "present tense", "third person singular"]}),
    ("naslipa",   "I sleep",       "naslipa",   {"grammatical_tags": ["intransitive verb", "present tense", "first person singular"]}),
    ("tagiva",    "he/she gives",  "tagiva",    {"grammatical_tags": ["transitive verb", "present tense", "third person singular"]}),
    ("wagiva",    "we give",       "wagiva",    {"grammatical_tags": ["transitive verb", "present tense", "first person plural"]}),
    ("hawseki",   "houses",        "hawseki",   {"grammatical_tags": ["noun", "plural"]}),
    ("hawse",     "house",         "hawse",     {"grammatical_tags": ["noun", "singular"]}),
    ("wata",      "water",         "wata",      {"grammatical_tags": ["noun", "singular"]}),
    ("handa",     "hand",          "handa",     {"grammatical_tags": ["noun", "singular"]}),
    ("stona",     "stone",         "stona",     {"grammatical_tags": ["noun", "singular"]}),
]

ANALYSES = [
    # (utterance_offset, surface, start, end_idx, seq)
    # utterance_offset is 0-based; actual utterance_id is computed at insert time
    (0,  "nawalka",    0, 1, 0),
    (1,  "nawalkapas", 0, 1, 0),
    (2,  "kawalka",    0, 1, 0),
    (3,  "tawalka",    0, 1, 0),
    (4,  "nasiya",     0, 1, 0),
    (5,  "nasiyapas",  0, 1, 0),
    (6,  "taita",      0, 1, 0),
    (7,  "naslipa",    0, 1, 0),
    (8,  "tagiva",     0, 1, 0),
    (9,  "wagiva",     0, 1, 0),
    (10, "hawseki",    0, 1, 0),
    (11, "hawse",      0, 1, 0),
    (12, "wata",       0, 1, 0),
    (13, "handa",      0, 1, 0),
    (14, "stona",      0, 1, 0),
]

INTERPRETATIONS = [
    # (analysis_id, morphologics, meaning, ann_index)
    (1,  "na+walka",      "[S.1Sg]+walk[Pres]",       0),
    (2,  "na+walka+pas",  "[S.1Sg]+walk[Past]",        0),
    (3,  "ka+walka",      "[S.2Sg]+walk[Pres]",       0),
    (4,  "ta+walka",      "[S.3Sg]+walk[Pres]",       0),
    (5,  "na+siya",       "[S.1Sg]+see[Pres]",        0),
    (6,  "na+siya+pas",   "[S.1Sg]+see[Past]",         0),
    (7,  "ta+ita",        "[S.3Sg]+eat[Pres]",        0),
    (8,  "na+slipa",      "[S.1Sg]+sleep[Pres]",      0),
    (9,  "ta+giva",       "[S.3Sg]+give[Pres]",       0),
    (10, "wa+giva",       "[S.1Pl]+give[Pres]",        0),
    (11, "hawse+ki",      "house+[Pl]",                0),
    (12, "hawse",         "house",                      0),
    (13, "wata",          "water",                      0),
    (14, "handa",         "hand",                       0),
    (15, "stona",         "stone",                      0),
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
