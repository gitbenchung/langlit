"""
SQLite-based storage backends.

Implements CorpusRepository and ClaimRepository using a single SQLite
database, providing the same API as the pickle backends so the rest of
the application is unaware of the change.
"""

import json
import logging
import sqlite3
import threading
import datetime as dt
from pathlib import Path
from typing import Optional
from contextlib import contextmanager

from storage.base import ClaimRepository, CorpusRepository, CorpusReviewRepository, DictionaryRepository, QuestionRepository, ReviewRepository, ChangeLogger
from models.linguistic import (
    Interpretation, Annotation, Analysis, Stanza, Utterance,
)
from models.claims import Claim, Evidence, ClaimRevision
from models.questions import Question, SearchCollection, Comment
from models.review import ProposedChange
from models.corpus_review import ChangeSession, CorpusChange

_logger = logging.getLogger(__name__)

try:
    from config import SQLITE_DB_FILENAME, SQLITE_DB_PATH
    DEFAULT_DB = SQLITE_DB_PATH
except ImportError:
    SQLITE_DB_FILENAME = "corpus.db"
    _APP_DIR = Path(__file__).resolve().parent.parent
    DEFAULT_DB = _APP_DIR / SQLITE_DB_FILENAME


# ------------------------------------------------------------------
# Shared DB helpers (same pattern as hub/store.py)
# ------------------------------------------------------------------

class _SqliteBase:
    """Mixin providing thread-safe SQLite connection management."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self._local = threading.local()

    def _get_conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(
                str(self.db_path), check_same_thread=False
            )
            self._local.conn.row_factory = sqlite3.Row
            self._local.conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn.execute("PRAGMA foreign_keys=ON")
        return self._local.conn

    @contextmanager
    def _cursor(self):
        conn = self._get_conn()
        cur = conn.cursor()
        try:
            yield cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()

    def _reset_connection(self):
        """Close the current thread's connection.

        The next call to ``_get_conn()`` will lazily reopen it.
        Used before replacing the ``.db`` file on disk (e.g. GDrive load).
        """
        if hasattr(self._local, "conn") and self._local.conn is not None:
            try:
                self._local.conn.close()
            except Exception:
                pass
            self._local.conn = None


# ==================================================================
# CORPUS
# ==================================================================

_CORPUS_SCHEMA = """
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
"""

_FALLBACK_CORPUS_NAME = "main"


class SqliteCorpusStore(_SqliteBase, CorpusRepository):
    """Corpus persistence backed by SQLite."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        changelog: Optional[ChangeLogger] = None,
        default_corpus_name: str | None = None,
        **_kwargs,
    ):
        super().__init__(db_path or DEFAULT_DB)
        self.changelog = changelog
        self._default_corpus_name = default_corpus_name or _FALLBACK_CORPUS_NAME
        self._init_schema()

    # Columns added to corpora after the initial schema
    _CORPORA_MIGRATIONS = [
        "source_type", "date", "speaker", "citation",
        "variety", "medium", "transcriber", "license", "notes",
    ]

    def _init_schema(self):
        conn = self._get_conn()
        # Migrate existing DBs that lack the corpora table / corpus_id column
        self._migrate_corpora(conn)
        conn.executescript(_CORPUS_SCHEMA)
        # Forward-only column migrations for corpora metadata fields
        for col in self._CORPORA_MIGRATIONS:
            try:
                conn.execute(
                    f"ALTER TABLE corpora ADD COLUMN {col} TEXT NOT NULL DEFAULT ''"
                )
            except sqlite3.OperationalError:
                pass  # column already exists
        # Ensure the default corpus row exists, and its name matches the
        # language pack declaration (so the DB is born with the right name
        # rather than a placeholder that gets silently renamed later).
        conn.execute(
            "INSERT OR IGNORE INTO corpora (id, name, description) "
            "VALUES (1, ?, '')",
            (self._default_corpus_name,),
        )
        conn.execute(
            "UPDATE corpora SET name = ? WHERE id = 1 "
            "AND NOT EXISTS (SELECT 1 FROM corpora WHERE name = ? AND id != 1)",
            (self._default_corpus_name, self._default_corpus_name),
        )
        conn.commit()

    def _migrate_corpora(self, conn: sqlite3.Connection):
        """Forward-only migration: add corpora table and corpus_id column."""
        # Check if utterances table exists but lacks corpus_id
        cur = conn.execute("PRAGMA table_info(utterances)")
        cols = {row[1] for row in cur.fetchall()}
        if not cols:
            return  # utterances table doesn't exist yet — CREATE will handle it
        if "corpus_id" not in cols:
            # Create corpora table first (needed for FK)
            conn.execute(
                "CREATE TABLE IF NOT EXISTS corpora ("
                "  id INTEGER PRIMARY KEY AUTOINCREMENT,"
                "  name TEXT NOT NULL UNIQUE,"
                "  description TEXT NOT NULL DEFAULT '',"
                "  created_at TEXT NOT NULL DEFAULT (datetime('now')),"
                "  metadata_json TEXT DEFAULT '{}'"
                ")"
            )
            conn.execute(
                "INSERT OR IGNORE INTO corpora (id, name, description) "
                "VALUES (1, ?, '')",
                (self._default_corpus_name,),
            )
            # SQLite ALTER TABLE cannot add REFERENCES with NOT NULL DEFAULT,
            # so we add a plain column. The FK is enforced in the CREATE TABLE
            # for fresh databases; migrated DBs rely on application logic.
            conn.execute(
                "ALTER TABLE utterances ADD COLUMN corpus_id INTEGER "
                "NOT NULL DEFAULT 1"
            )
            conn.commit()
        if "seq" not in cols:
            try:
                conn.execute(
                    "ALTER TABLE utterances ADD COLUMN seq INTEGER "
                    "NOT NULL DEFAULT 0"
                )
                # Populate seq from the existing id (which was the position)
                conn.execute("UPDATE utterances SET seq = id")
                conn.commit()
            except sqlite3.OperationalError:
                pass

    # ------------------------------------------------------------------
    # Corpus (collection) management
    # ------------------------------------------------------------------

    # Fields stored as direct columns on the corpora table
    _CORPUS_META_FIELDS = (
        "name", "description", "source_type", "date", "speaker",
        "citation", "variety", "medium", "transcriber", "license", "notes",
    )

    @classmethod
    def _row_to_corpus_dict(cls, r) -> dict:
        """Convert a corpora row to a plain dict."""
        d = {"id": r["id"], "created_at": r["created_at"]}
        for f in cls._CORPUS_META_FIELDS:
            try:
                d[f] = r[f] or ""
            except (IndexError, KeyError):
                d[f] = ""
        d["metadata"] = json.loads(r["metadata_json"]) if r["metadata_json"] else {}
        return d

    def list_corpora(self) -> list[dict]:
        """Return all corpus records as dicts."""
        with self._cursor() as cur:
            cur.execute("SELECT * FROM corpora ORDER BY id")
            return [self._row_to_corpus_dict(r) for r in cur.fetchall()]

    def get_corpus_meta(self, corpus_id: int) -> Optional[dict]:
        """Return full metadata dict for a single corpus, or None."""
        with self._cursor() as cur:
            cur.execute("SELECT * FROM corpora WHERE id = ?", (corpus_id,))
            row = cur.fetchone()
            return self._row_to_corpus_dict(row) if row else None

    def create_corpus(self, name: str, description: str = "",
                      **kwargs) -> int:
        """Create a new corpus and return its id.

        Accepts any field from _CORPUS_META_FIELDS as a keyword argument.
        """
        cols = ["name", "description"]
        vals = [name, description]
        for f in self._CORPUS_META_FIELDS:
            if f in ("name", "description"):
                continue
            if f in kwargs:
                cols.append(f)
                vals.append(kwargs[f])
        placeholders = ", ".join("?" for _ in cols)
        col_str = ", ".join(cols)
        with self._cursor() as cur:
            cur.execute(
                f"INSERT INTO corpora ({col_str}) VALUES ({placeholders})",
                vals,
            )
            return cur.lastrowid

    def update_corpus_meta(self, corpus_id: int, **kwargs) -> bool:
        """Update metadata fields on a corpus row."""
        parts, vals = [], []
        for f in self._CORPUS_META_FIELDS:
            if f in kwargs:
                parts.append(f"{f} = ?")
                vals.append(kwargs[f])
        if "metadata" in kwargs:
            parts.append("metadata_json = ?")
            vals.append(json.dumps(kwargs["metadata"]))
        if not parts:
            return True
        vals.append(corpus_id)
        try:
            with self._cursor() as cur:
                cur.execute(
                    f"UPDATE corpora SET {', '.join(parts)} WHERE id = ?",
                    vals,
                )
            return True
        except Exception:
            return False

    def rename_corpus(self, corpus_id: int, name: str) -> bool:
        return self.update_corpus_meta(corpus_id, name=name)

    def get_corpus_id_by_name(self, name: str) -> Optional[int]:
        with self._cursor() as cur:
            cur.execute("SELECT id FROM corpora WHERE name = ?", (name,))
            row = cur.fetchone()
            return row["id"] if row else None

    def ensure_corpus(self, name: str, **kwargs) -> int:
        """Get or create a corpus by name. Returns its id.

        If the corpus exists, updates any provided metadata fields.
        If it doesn't exist, creates it with the provided fields.
        """
        existing_id = self.get_corpus_id_by_name(name)
        if existing_id is not None:
            if kwargs:
                self.update_corpus_meta(existing_id, **kwargs)
            return existing_id
        return self.create_corpus(name, **kwargs)

    # ------------------------------------------------------------------
    # Reconstruction: SQL rows → Python objects
    # ------------------------------------------------------------------

    def _build_utterance(self, row, cur) -> Utterance:
        """Reconstruct a full Utterance from its DB row."""
        utt_id = row["id"]
        metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else {}

        # Analyses for this utterance
        cur.execute(
            "SELECT * FROM analyses WHERE utterance_id = ? ORDER BY seq",
            (utt_id,),
        )
        analysis_rows = cur.fetchall()

        analyses = []
        for a_row in analysis_rows:
            cur.execute(
                "SELECT * FROM interpretations WHERE analysis_id = ? ORDER BY ann_index",
                (a_row["id"],),
            )
            interp_rows = cur.fetchall()

            interps = []
            annotations = []
            for i_row in interp_rows:
                interp = Interpretation(
                    morphologics=i_row["morphologics"],
                    meaning=i_row["meaning"],
                )
                interps.append(interp)
                labels = json.loads(i_row["labels_json"]) if i_row["labels_json"] else {}
                annotations.append(
                    Annotation(
                        interpretation=interp,
                        index=i_row["ann_index"],
                        labels=labels,
                    )
                )

            a_metadata = json.loads(a_row["metadata_json"]) if a_row["metadata_json"] else {}
            analysis = Analysis(
                surface=a_row["surface"],
                start=a_row["start"],
                end=a_row["end_idx"],
                interpretations=frozenset(interps),
                metadata=a_metadata,
            )
            # Inject pre-built annotations so cached_property returns them
            # with the correct labels attached.
            analysis.__dict__["annotations"] = annotations
            analyses.append(analysis)

        stanza = Stanza(
            surface=row["stanza_surface"] or row["surface"],
            analyses=analyses if analyses else [],
        )

        return Utterance(
            surface=row["surface"],
            gloss=row["gloss"] or "",
            stanza=stanza,
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # Serialization: Python objects → SQL rows
    # ------------------------------------------------------------------

    def _insert_utterance(self, cur, seq: int, utt: Utterance,
                          corpus_id: int = 1):
        """Insert a single utterance and its children."""
        utt_meta = getattr(utt, "metadata", None) or {}
        cur.execute(
            "INSERT INTO utterances (corpus_id, seq, surface, gloss, stanza_surface, metadata_json) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                corpus_id,
                seq,
                utt.surface,
                utt.gloss,
                utt.stanza.surface if utt.stanza else None,
                json.dumps(utt_meta),
            ),
        )
        utt_id = cur.lastrowid

        stanza = utt.stanza
        if not stanza or not stanza.analyses:
            return

        for a_seq, analysis in enumerate(stanza.analyses):
            a_meta = getattr(analysis, "metadata", None) or {}
            cur.execute(
                "INSERT INTO analyses (utterance_id, surface, start, end_idx, seq, metadata_json) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    utt_id,
                    analysis.surface,
                    analysis.start,
                    analysis.end,
                    a_seq,
                    json.dumps(a_meta),
                ),
            )
            analysis_id = cur.lastrowid

            # Build annotation lookup: interpretation → labels
            # Use getattr for backwards compat with old pickled objects
            ann_map = {}
            for ann in getattr(analysis, "annotations", []) or []:
                key = (ann.interpretation.morphologics, ann.interpretation.meaning)
                ann_map[key] = (ann.index, getattr(ann, "labels", None) or {})

            interps = getattr(analysis, "interpretations", None) or []
            for idx, interp in enumerate(interps):
                key = (interp.morphologics, interp.meaning)
                ann_index, labels = ann_map.get(key, (idx, {}))
                cur.execute(
                    "INSERT INTO interpretations "
                    "(analysis_id, morphologics, meaning, ann_index, labels_json) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        analysis_id,
                        interp.morphologics,
                        interp.meaning,
                        ann_index,
                        json.dumps(labels),
                    ),
                )

    # ------------------------------------------------------------------
    # CorpusRepository interface
    # ------------------------------------------------------------------

    def load(self, corpus_id: int = 1) -> list:
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM utterances WHERE corpus_id = ? ORDER BY seq",
                (corpus_id,),
            )
            rows = cur.fetchall()
            return [self._build_utterance(row, cur) for row in rows]

    def save(self, data: list, corpus_id: int = 1) -> bool:
        try:
            with self._cursor() as cur:
                # Delete only utterances (and their children) for this corpus
                cur.execute(
                    "DELETE FROM interpretations WHERE analysis_id IN "
                    "(SELECT a.id FROM analyses a "
                    " JOIN utterances u ON a.utterance_id = u.id "
                    " WHERE u.corpus_id = ?)",
                    (corpus_id,),
                )
                cur.execute(
                    "DELETE FROM analyses WHERE utterance_id IN "
                    "(SELECT id FROM utterances WHERE corpus_id = ?)",
                    (corpus_id,),
                )
                cur.execute(
                    "DELETE FROM utterances WHERE corpus_id = ?",
                    (corpus_id,),
                )
                for idx, utt in enumerate(data):
                    self._insert_utterance(cur, idx, utt, corpus_id=corpus_id)
            return True
        except Exception as e:
            _logger.error("SQLite corpus save error: %s", e)
            return False

    def get_utterance(self, utterance_id: int, corpus_id: int = 1):
        """Load a single utterance by its position (seq) within a corpus."""
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM utterances WHERE corpus_id = ? AND seq = ?",
                (corpus_id, utterance_id),
            )
            row = cur.fetchone()
            if row is None:
                return None
            return self._build_utterance(row, cur)

    def update_utterance(self, utterance_id: int, utterance,
                         corpus_id: int = 1) -> bool:
        """Update a single utterance by its position (seq) within a corpus."""
        try:
            with self._cursor() as cur:
                # Find the real row id for this (corpus_id, seq) pair
                cur.execute(
                    "SELECT id FROM utterances WHERE corpus_id = ? AND seq = ?",
                    (corpus_id, utterance_id),
                )
                row = cur.fetchone()
                if row is None:
                    return False
                row_id = row["id"]
                # Delete old data for this utterance
                cur.execute(
                    "DELETE FROM interpretations WHERE analysis_id IN "
                    "(SELECT id FROM analyses WHERE utterance_id = ?)",
                    (row_id,),
                )
                cur.execute("DELETE FROM analyses WHERE utterance_id = ?", (row_id,))
                cur.execute("DELETE FROM utterances WHERE id = ?", (row_id,))
                # Re-insert with same seq
                self._insert_utterance(cur, utterance_id, utterance,
                                       corpus_id=corpus_id)
            if self.changelog:
                self.changelog.log_change(
                    entity_type="utterance",
                    entity_id=str(utterance_id),
                    action="update",
                )
            return True
        except Exception as e:
            _logger.error("SQLite utterance update error: %s", e)
            return False

    # -- GDrive sync --

    def save_to_gdrive(self) -> tuple[bool, str]:
        from storage.gdrive import is_gdrive_configured, save_db_to_gdrive
        if not is_gdrive_configured():
            return False, "Google Drive not configured"
        self._get_conn().execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return save_db_to_gdrive(self.db_path)

    def load_from_gdrive(self) -> tuple[bool, str]:
        from storage.gdrive import is_gdrive_configured, load_db_from_gdrive
        if not is_gdrive_configured():
            return False, "Google Drive not configured"
        self._reset_connection()
        ok, msg = load_db_from_gdrive(self.db_path)
        if ok:
            self._init_schema()
        return ok, msg

    def is_gdrive_available(self) -> bool:
        from storage.gdrive import is_gdrive_configured
        return is_gdrive_configured()

    def get_storage_status(self) -> dict:
        return {
            "local_file": str(self.db_path),
            "local_exists": self.db_path.exists(),
            "gdrive_available": self.is_gdrive_available(),
            "last_saved_at": None,
            "last_saved_to": "sqlite",
        }


# ==================================================================
# CLAIMS
# ==================================================================

_CLAIMS_SCHEMA = """
CREATE TABLE IF NOT EXISTS claims (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL,
    subcategory TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'hypothesis',
    created_by TEXT DEFAULT 'anonymous',
    created_at TEXT NOT NULL,
    modified_by TEXT DEFAULT 'anonymous',
    modified_at TEXT NOT NULL,
    tags_json TEXT DEFAULT '[]',
    notes TEXT DEFAULT '',
    confidence REAL,
    priority TEXT,
    metadata_json TEXT DEFAULT '{}',
    statistics_json TEXT DEFAULT '{}',
    research_trail_json TEXT DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS evidence (
    id TEXT PRIMARY KEY,
    claim_id TEXT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    utterance_id INTEGER NOT NULL,
    evidence_type TEXT NOT NULL,
    note TEXT DEFAULT '',
    added_by TEXT DEFAULT '',
    added_at TEXT NOT NULL,
    surface_preview TEXT DEFAULT '',
    gloss_preview TEXT DEFAULT '',
    stats_context_json TEXT DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_evidence_claim ON evidence(claim_id);
CREATE INDEX IF NOT EXISTS idx_evidence_utt ON evidence(utterance_id);

CREATE TABLE IF NOT EXISTS claim_revisions (
    revision_id TEXT PRIMARY KEY,
    claim_id TEXT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    timestamp TEXT NOT NULL,
    modified_by TEXT DEFAULT '',
    change_summary TEXT DEFAULT '',
    title TEXT DEFAULT '',
    description TEXT DEFAULT '',
    status TEXT DEFAULT '',
    category TEXT DEFAULT '',
    subcategory TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_revisions_claim ON claim_revisions(claim_id);

CREATE TABLE IF NOT EXISTS claim_relationships (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_claim_id TEXT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    target_claim_id TEXT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    relationship TEXT NOT NULL,
    UNIQUE(source_claim_id, target_claim_id, relationship)
);

CREATE TABLE IF NOT EXISTS subcategories (
    category TEXT NOT NULL,
    subcategory TEXT NOT NULL,
    PRIMARY KEY (category, subcategory)
);
"""


class SqliteClaimStore(_SqliteBase, ClaimRepository):
    """Claims persistence backed by SQLite."""

    DEFAULT_FILENAME = SQLITE_DB_FILENAME

    def __init__(
        self,
        db_path: str | Path | None = None,
        changelog: Optional[ChangeLogger] = None,
        **_kwargs,
    ):
        super().__init__(db_path or DEFAULT_DB)
        self.changelog = changelog
        self.last_saved_at: Optional[str] = None
        self.last_saved_to: str = "sqlite"
        self._init_schema()

    def _init_schema(self):
        conn = self._get_conn()
        conn.executescript(_CLAIMS_SCHEMA)
        # Migrate existing DBs that lack the new columns
        for col, default in [
            ("statistics_json", "'{}'"),
            ("research_trail_json", "'[]'"),
            ("source_question_ids_json", "'[]'"),
            ("source_collection_ids_json", "'[]'"),
        ]:
            try:
                conn.execute(
                    f"ALTER TABLE claims ADD COLUMN {col} TEXT DEFAULT {default}"
                )
            except sqlite3.OperationalError:
                pass  # column already exists
        try:
            conn.execute(
                "ALTER TABLE evidence ADD COLUMN stats_context_json TEXT DEFAULT '{}'"
            )
        except sqlite3.OperationalError:
            pass  # column already exists
        conn.commit()

    # ------------------------------------------------------------------
    # Reconstruction
    # ------------------------------------------------------------------

    def _build_claim(self, row, cur) -> Claim:
        claim_id = row["id"]

        # Evidence
        cur.execute("SELECT * FROM evidence WHERE claim_id = ?", (claim_id,))
        evidence = [
            Evidence(
                id=e["id"],
                utterance_id=e["utterance_id"],
                evidence_type=e["evidence_type"],
                note=e["note"] or "",
                added_by=e["added_by"] or "",
                added_at=e["added_at"],
                surface_preview=e["surface_preview"] or "",
                gloss_preview=e["gloss_preview"] or "",
                stats_context=json.loads(e["stats_context_json"]) if e["stats_context_json"] else {},
            )
            for e in cur.fetchall()
        ]

        # Revisions
        cur.execute(
            "SELECT * FROM claim_revisions WHERE claim_id = ? ORDER BY timestamp",
            (claim_id,),
        )
        revisions = [
            ClaimRevision(
                revision_id=r["revision_id"],
                timestamp=r["timestamp"],
                modified_by=r["modified_by"] or "",
                change_summary=r["change_summary"] or "",
                title=r["title"] or "",
                description=r["description"] or "",
                status=r["status"] or "",
                category=r["category"] or "",
                subcategory=r["subcategory"] or "",
            )
            for r in cur.fetchall()
        ]

        # Relationships
        cur.execute(
            "SELECT target_claim_id, relationship FROM claim_relationships "
            "WHERE source_claim_id = ?",
            (claim_id,),
        )
        related = [(r["target_claim_id"], r["relationship"]) for r in cur.fetchall()]

        tags = json.loads(row["tags_json"]) if row["tags_json"] else []
        metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
        statistics = json.loads(row["statistics_json"]) if row["statistics_json"] else {}
        research_trail = json.loads(row["research_trail_json"]) if row["research_trail_json"] else []

        sq_col = row["source_question_ids_json"] if "source_question_ids_json" in row.keys() else "[]"
        sc_col = row["source_collection_ids_json"] if "source_collection_ids_json" in row.keys() else "[]"
        source_question_ids = json.loads(sq_col) if sq_col else []
        source_collection_ids = json.loads(sc_col) if sc_col else []

        return Claim(
            id=claim_id,
            title=row["title"],
            description=row["description"] or "",
            category=row["category"],
            subcategory=row["subcategory"] or "",
            status=row["status"],
            evidence=evidence,
            created_by=row["created_by"] or "anonymous",
            created_at=row["created_at"],
            modified_by=row["modified_by"] or "anonymous",
            modified_at=row["modified_at"],
            revisions=revisions,
            tags=tags,
            notes=row["notes"] or "",
            related_claims=related,
            confidence=row["confidence"],
            priority=row["priority"],
            metadata=metadata,
            statistics=statistics,
            research_trail=research_trail,
            source_question_ids=source_question_ids,
            source_collection_ids=source_collection_ids,
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def _insert_claim(self, cur, claim: Claim):
        cur.execute(
            "INSERT OR REPLACE INTO claims "
            "(id, title, description, category, subcategory, status, "
            " created_by, created_at, modified_by, modified_at, "
            " tags_json, notes, confidence, priority, metadata_json, "
            " statistics_json, research_trail_json, "
            " source_question_ids_json, source_collection_ids_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                claim.id,
                claim.title,
                claim.description,
                claim.category,
                claim.subcategory,
                claim.status,
                claim.created_by,
                claim.created_at,
                claim.modified_by,
                claim.modified_at,
                json.dumps(claim.tags),
                claim.notes,
                claim.confidence,
                claim.priority,
                json.dumps(claim.metadata if claim.metadata else {}),
                json.dumps(claim.statistics if claim.statistics else {}),
                json.dumps(claim.research_trail if claim.research_trail else []),
                json.dumps(claim.source_question_ids if claim.source_question_ids else []),
                json.dumps(claim.source_collection_ids if claim.source_collection_ids else []),
            ),
        )

        # Evidence
        cur.execute("DELETE FROM evidence WHERE claim_id = ?", (claim.id,))
        for ev in claim.evidence:
            cur.execute(
                "INSERT INTO evidence "
                "(id, claim_id, utterance_id, evidence_type, note, "
                " added_by, added_at, surface_preview, gloss_preview, "
                " stats_context_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    ev.id,
                    claim.id,
                    ev.utterance_id,
                    ev.evidence_type,
                    ev.note,
                    ev.added_by,
                    ev.added_at,
                    ev.surface_preview,
                    ev.gloss_preview,
                    json.dumps(ev.stats_context if ev.stats_context else {}),
                ),
            )

        # Revisions
        cur.execute("DELETE FROM claim_revisions WHERE claim_id = ?", (claim.id,))
        for rev in claim.revisions:
            cur.execute(
                "INSERT INTO claim_revisions "
                "(revision_id, claim_id, timestamp, modified_by, change_summary, "
                " title, description, status, category, subcategory) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    rev.revision_id,
                    claim.id,
                    rev.timestamp,
                    rev.modified_by,
                    rev.change_summary,
                    rev.title,
                    rev.description,
                    rev.status,
                    rev.category,
                    rev.subcategory,
                ),
            )

        # Relationships
        cur.execute("DELETE FROM claim_relationships WHERE source_claim_id = ?", (claim.id,))
        for target_id, rel_type in claim.related_claims:
            cur.execute(
                "INSERT OR IGNORE INTO claim_relationships "
                "(source_claim_id, target_claim_id, relationship) VALUES (?, ?, ?)",
                (claim.id, target_id, rel_type),
            )

        # Subcategory tracking
        if claim.subcategory:
            cur.execute(
                "INSERT OR IGNORE INTO subcategories (category, subcategory) VALUES (?, ?)",
                (claim.category, claim.subcategory),
            )

    # ------------------------------------------------------------------
    # ClaimRepository interface
    # ------------------------------------------------------------------

    def get_all(self) -> list[Claim]:
        with self._cursor() as cur:
            cur.execute("SELECT * FROM claims ORDER BY modified_at DESC")
            return [self._build_claim(row, cur) for row in cur.fetchall()]

    def get(self, claim_id: str) -> Optional[Claim]:
        with self._cursor() as cur:
            cur.execute("SELECT * FROM claims WHERE id = ?", (claim_id,))
            row = cur.fetchone()
            if row is None:
                return None
            return self._build_claim(row, cur)

    def add(self, claim: Claim) -> bool:
        try:
            with self._cursor() as cur:
                self._insert_claim(cur, claim)
            self.last_saved_at = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if self.changelog:
                self.changelog.log_change(
                    entity_type="claim",
                    entity_id=claim.id,
                    action="create",
                    after=claim.to_dict(),
                )
            return True
        except Exception as e:
            _logger.error("SQLite claim add error: %s", e)
            return False

    def update(self, claim: Claim) -> bool:
        existing = self.get(claim.id)
        if existing is None:
            return False
        before = existing.to_dict()
        try:
            with self._cursor() as cur:
                self._insert_claim(cur, claim)
            self.last_saved_at = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if self.changelog:
                self.changelog.log_change(
                    entity_type="claim",
                    entity_id=claim.id,
                    action="update",
                    before=before,
                    after=claim.to_dict(),
                )
            return True
        except Exception as e:
            _logger.error("SQLite claim update error: %s", e)
            return False

    def delete(self, claim_id: str) -> bool:
        existing = self.get(claim_id)
        if existing is None:
            return False
        before = existing.to_dict()
        try:
            with self._cursor() as cur:
                cur.execute("DELETE FROM claims WHERE id = ?", (claim_id,))
            self.last_saved_at = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if self.changelog:
                self.changelog.log_change(
                    entity_type="claim",
                    entity_id=claim_id,
                    action="delete",
                    before=before,
                )
            return True
        except Exception as e:
            _logger.error("SQLite claim delete error: %s", e)
            return False

    def search(self, query: str) -> list[Claim]:
        pattern = f"%{query}%"
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM claims "
                "WHERE title LIKE ? OR description LIKE ? OR tags_json LIKE ? "
                "ORDER BY modified_at DESC",
                (pattern, pattern, pattern),
            )
            return [self._build_claim(row, cur) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Legacy aliases (same API as PickleClaimStore)
    # ------------------------------------------------------------------

    def add_claim(self, claim: Claim) -> bool:
        return self.add(claim)

    def update_claim(self, claim: Claim) -> bool:
        return self.update(claim)

    def delete_claim(self, claim_id: str) -> bool:
        return self.delete(claim_id)

    def get_claim(self, claim_id: str) -> Optional[Claim]:
        return self.get(claim_id)

    def get_all_claims(self) -> list[Claim]:
        return self.get_all()

    def get_claims_by_category(self, category: str) -> list[Claim]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM claims WHERE category = ? ORDER BY modified_at DESC",
                (category,),
            )
            return [self._build_claim(row, cur) for row in cur.fetchall()]

    def get_claims_by_status(self, status: str) -> list[Claim]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM claims WHERE status = ? ORDER BY modified_at DESC",
                (status,),
            )
            return [self._build_claim(row, cur) for row in cur.fetchall()]

    def get_claims_by_utterance(self, utterance_id: int) -> list[Claim]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT DISTINCT c.* FROM claims c "
                "JOIN evidence e ON e.claim_id = c.id "
                "WHERE e.utterance_id = ? "
                "ORDER BY c.modified_at DESC",
                (utterance_id,),
            )
            return [self._build_claim(row, cur) for row in cur.fetchall()]

    def get_utterance_ids_with_claims(self, uids: list[int]) -> set[int]:
        if not uids:
            return set()
        with self._cursor() as cur:
            placeholders = ",".join("?" * len(uids))
            cur.execute(
                f"SELECT DISTINCT utterance_id FROM evidence "
                f"WHERE utterance_id IN ({placeholders})",
                uids,
            )
            return {row["utterance_id"] for row in cur.fetchall()}

    def get_subcategories(self, category: str) -> list[str]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT subcategory FROM subcategories WHERE category = ? ORDER BY subcategory",
                (category,),
            )
            return [row["subcategory"] for row in cur.fetchall()]

    def add_subcategory(self, category: str, subcategory: str) -> bool:
        try:
            with self._cursor() as cur:
                cur.execute(
                    "INSERT OR IGNORE INTO subcategories (category, subcategory) VALUES (?, ?)",
                    (category, subcategory),
                )
            return True
        except Exception:
            return False

    def search_claims(self, query: str) -> list[Claim]:
        return self.search(query)

    def get_statistics(self) -> dict:
        with self._cursor() as cur:
            cur.execute("SELECT COUNT(*) as n FROM claims")
            total = cur.fetchone()["n"]

            cur.execute("SELECT category, COUNT(*) as n FROM claims GROUP BY category")
            by_cat = {row["category"]: row["n"] for row in cur.fetchall()}

            cur.execute("SELECT status, COUNT(*) as n FROM claims GROUP BY status")
            by_status = {row["status"]: row["n"] for row in cur.fetchall()}

            cur.execute("SELECT COUNT(*) as n FROM evidence")
            total_ev = cur.fetchone()["n"]

            cur.execute(
                "SELECT COUNT(*) as n FROM evidence WHERE evidence_type = 'supports'"
            )
            supporting = cur.fetchone()["n"]

            cur.execute(
                "SELECT COUNT(*) as n FROM evidence WHERE evidence_type = 'contradicts'"
            )
            contradicting = cur.fetchone()["n"]

        return {
            "total_claims": total,
            "by_category": by_cat,
            "by_status": by_status,
            "total_evidence": total_ev,
            "supporting_evidence": supporting,
            "contradicting_evidence": contradicting,
        }

    def get_storage_status(self) -> dict:
        return {
            "local_file": str(self.db_path),
            "local_exists": self.db_path.exists(),
            "gdrive_available": self.is_gdrive_available(),
            "last_saved_at": self.last_saved_at,
            "last_saved_to": self.last_saved_to,
        }

    # -- GDrive sync --

    def save_to_gdrive(self) -> tuple[bool, str]:
        from storage.gdrive import is_gdrive_configured, save_db_to_gdrive
        if not is_gdrive_configured():
            return False, "Google Drive not configured"
        self._get_conn().execute("PRAGMA wal_checkpoint(TRUNCATE)")
        ok, msg = save_db_to_gdrive(self.db_path)
        if ok:
            self.last_saved_at = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.last_saved_to = "gdrive"
        return ok, msg

    def load_from_gdrive(self) -> tuple[bool, str]:
        from storage.gdrive import is_gdrive_configured, load_db_from_gdrive
        if not is_gdrive_configured():
            return False, "Google Drive not configured"
        self._reset_connection()
        ok, msg = load_db_from_gdrive(self.db_path)
        if ok:
            self._init_schema()
        return ok, msg

    def is_gdrive_available(self) -> bool:
        from storage.gdrive import is_gdrive_configured
        return is_gdrive_configured()


# ==================================================================
# DICTIONARY METADATA OVERLAY
# ==================================================================

_DICT_META_SCHEMA = """
CREATE TABLE IF NOT EXISTS dict_meta (
    fingerprint TEXT PRIMARY KEY,
    entry_type  TEXT NOT NULL DEFAULT 'lexeme',
    definition  TEXT,
    metadata_json TEXT DEFAULT '{}',
    notes       TEXT DEFAULT '',
    created_by  TEXT DEFAULT '',
    updated_by  TEXT DEFAULT '',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_dict_meta_type ON dict_meta(entry_type);
"""

_DICT_META_MIGRATIONS = [
    ("updated_by", "ALTER TABLE dict_meta ADD COLUMN updated_by TEXT DEFAULT ''"),
    ("created_by", "ALTER TABLE dict_meta ADD COLUMN created_by TEXT DEFAULT ''"),
]


class SqliteDictionaryStore(_SqliteBase, DictionaryRepository):
    """Dictionary metadata overlay backed by SQLite.

    Shares the same ``.db`` file as :class:`SqliteCorpusStore` and
    :class:`SqliteClaimStore`, so GDrive sync covers it automatically.
    """

    DEFAULT_FILENAME = SQLITE_DB_FILENAME

    def __init__(
        self,
        db_path: str | Path | None = None,
        changelog: Optional[ChangeLogger] = None,
        **_kwargs,
    ):
        super().__init__(db_path or DEFAULT_DB)
        self.changelog = changelog
        self._init_schema()

    def _init_schema(self):
        conn = self._get_conn()
        conn.executescript(_DICT_META_SCHEMA)
        # Run forward-only column migrations for existing databases
        for col_name, ddl in _DICT_META_MIGRATIONS:
            try:
                conn.execute(ddl)
                conn.commit()
            except sqlite3.OperationalError:
                pass  # column already exists
        conn.commit()

    # ------------------------------------------------------------------
    # Overlay CRUD
    # ------------------------------------------------------------------

    def get_overlay(self, fingerprint: str) -> Optional[dict]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM dict_meta WHERE fingerprint = ?",
                (fingerprint,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            return self._row_to_dict(row)

    def get_all_overlays(self) -> dict[str, dict]:
        with self._cursor() as cur:
            cur.execute("SELECT * FROM dict_meta")
            return {
                row["fingerprint"]: self._row_to_dict(row)
                for row in cur.fetchall()
            }

    def upsert_overlay(
        self,
        fingerprint: str,
        *,
        entry_type: str = "lexeme",
        definition: Optional[str] = None,
        metadata: Optional[dict[str, list[str]]] = None,
        notes: Optional[str] = None,
        user: str = "",
    ) -> bool:
        now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            existing = self.get_overlay(fingerprint)
            if existing is None:
                # INSERT
                meta_json = json.dumps(metadata or {})
                with self._cursor() as cur:
                    cur.execute(
                        "INSERT INTO dict_meta "
                        "(fingerprint, entry_type, definition, metadata_json, "
                        " notes, created_by, updated_by, created_at, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            fingerprint, entry_type,
                            definition or "",
                            meta_json,
                            notes or "",
                            user, user,
                            now, now,
                        ),
                    )
            else:
                # UPDATE — only non-None fields
                parts, vals = [], []
                if definition is not None:
                    parts.append("definition = ?")
                    vals.append(definition)
                if metadata is not None:
                    parts.append("metadata_json = ?")
                    vals.append(json.dumps(metadata))
                if notes is not None:
                    parts.append("notes = ?")
                    vals.append(notes)
                if entry_type:
                    parts.append("entry_type = ?")
                    vals.append(entry_type)
                if user:
                    parts.append("updated_by = ?")
                    vals.append(user)
                parts.append("updated_at = ?")
                vals.append(now)
                vals.append(fingerprint)
                with self._cursor() as cur:
                    cur.execute(
                        f"UPDATE dict_meta SET {', '.join(parts)} "
                        f"WHERE fingerprint = ?",
                        vals,
                    )
            if self.changelog:
                self.changelog.log_change(
                    entity_type="dict_meta",
                    entity_id=fingerprint,
                    action="insert" if existing is None else "update",
                    user=user,
                    before=existing,
                    after={"definition": definition, "metadata": metadata, "notes": notes},
                )
            return True
        except Exception as e:
            _logger.error("SQLite dict_meta upsert error: %s", e)
            return False

    def delete_overlay(self, fingerprint: str, *, user: str = "") -> bool:
        try:
            existing = self.get_overlay(fingerprint)
            with self._cursor() as cur:
                cur.execute(
                    "DELETE FROM dict_meta WHERE fingerprint = ?",
                    (fingerprint,),
                )
            if self.changelog:
                self.changelog.log_change(
                    entity_type="dict_meta",
                    entity_id=fingerprint,
                    action="delete",
                    user=user,
                    before=existing,
                )
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Reconciliation
    # ------------------------------------------------------------------

    def reconcile(
        self, active_fingerprints: set[str],
    ) -> tuple[list[str], list[str]]:
        with self._cursor() as cur:
            cur.execute("SELECT fingerprint FROM dict_meta")
            stored = {row["fingerprint"] for row in cur.fetchall()}

        new = sorted(active_fingerprints - stored)
        orphaned = sorted(stored - active_fingerprints)
        return new, orphaned

    # ------------------------------------------------------------------
    # Metadata helpers
    # ------------------------------------------------------------------

    def get_metadata(self, fingerprint: str) -> dict[str, list[str]]:
        overlay = self.get_overlay(fingerprint)
        if overlay is None:
            return {}
        return overlay.get("metadata", {})

    def set_metadata(
        self, fingerprint: str, tag_category: str, values: list[str],
    ) -> bool:
        existing = self.get_metadata(fingerprint)
        existing[tag_category] = values
        return self.upsert_overlay(fingerprint, metadata=existing)

    # ------------------------------------------------------------------
    # GDrive sync (delegates to shared .db logic)
    # ------------------------------------------------------------------

    def save_to_gdrive(self) -> tuple[bool, str]:
        from storage.gdrive import is_gdrive_configured, save_db_to_gdrive
        if not is_gdrive_configured():
            return False, "Google Drive not configured"
        self._get_conn().execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return save_db_to_gdrive(self.db_path)

    def load_from_gdrive(self) -> tuple[bool, str]:
        from storage.gdrive import is_gdrive_configured, load_db_from_gdrive
        if not is_gdrive_configured():
            return False, "Google Drive not configured"
        self._reset_connection()
        ok, msg = load_db_from_gdrive(self.db_path)
        if ok:
            self._init_schema()
        return ok, msg

    def is_gdrive_available(self) -> bool:
        from storage.gdrive import is_gdrive_configured
        return is_gdrive_configured()

    def get_storage_status(self) -> dict:
        with self._cursor() as cur:
            cur.execute("SELECT COUNT(*) as n FROM dict_meta")
            count = cur.fetchone()["n"]
        return {
            "local_file": str(self.db_path),
            "local_exists": self.db_path.exists(),
            "overlay_entries": count,
            "gdrive_available": self.is_gdrive_available(),
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_dict(row) -> dict:
        d = {
            "fingerprint": row["fingerprint"],
            "entry_type": row["entry_type"],
            "definition": row["definition"] or "",
            "metadata": json.loads(row["metadata_json"]) if row["metadata_json"] else {},
            "notes": row["notes"] or "",
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        # Columns added via migration — may not exist in older schemas
        try:
            d["created_by"] = row["created_by"] or ""
            d["updated_by"] = row["updated_by"] or ""
        except (IndexError, KeyError):
            d["created_by"] = ""
            d["updated_by"] = ""
        return d


# ===================================================================
# Questions store
# ===================================================================

_QUESTIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    created_by TEXT DEFAULT 'anonymous',
    created_at TEXT NOT NULL,
    modified_by TEXT DEFAULT 'anonymous',
    modified_at TEXT NOT NULL,
    tags_json TEXT DEFAULT '[]',
    agent_run_ids_json TEXT DEFAULT '[]',
    resolved_claim_id TEXT,
    metadata_json TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS search_collections (
    id TEXT PRIMARY KEY,
    question_id TEXT NOT NULL REFERENCES questions(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    query_json TEXT NOT NULL DEFAULT '{}',
    result_ids_json TEXT NOT NULL DEFAULT '[]',
    created_by TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    refreshed_at TEXT NOT NULL,
    notes TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_collections_question ON search_collections(question_id);

CREATE TABLE IF NOT EXISTS question_comments (
    id TEXT PRIMARY KEY,
    question_id TEXT NOT NULL REFERENCES questions(id) ON DELETE CASCADE,
    author TEXT NOT NULL,
    author_type TEXT NOT NULL DEFAULT 'human',
    content TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    metadata_json TEXT DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_comments_question ON question_comments(question_id);
CREATE INDEX IF NOT EXISTS idx_comments_created ON question_comments(created_at);
"""


class SqliteQuestionStore(_SqliteBase, QuestionRepository):
    """Questions persistence backed by SQLite."""

    DEFAULT_FILENAME = SQLITE_DB_FILENAME

    def __init__(
        self,
        db_path: str | Path | None = None,
        changelog: Optional[ChangeLogger] = None,
        **_kwargs,
    ):
        super().__init__(db_path or DEFAULT_DB)
        self.changelog = changelog
        self.last_saved_at: Optional[str] = None
        self.last_saved_to: str = "sqlite"
        self._init_schema()

    def _init_schema(self):
        conn = self._get_conn()
        conn.executescript(_QUESTIONS_SCHEMA)
        for col, default in [
            ("question_type", "'question'"),
            ("investigation_scope_json", "'{}'"),
            ("proposed_change_ids_json", "'[]'"),
            ("context_brief", "''"),
            ("context_pdf_paths_json", "'[]'"),
            ("source_utterance_ids_json", "'[]'"),
        ]:
            try:
                conn.execute(
                    f"ALTER TABLE questions ADD COLUMN {col} TEXT DEFAULT {default}"
                )
            except sqlite3.OperationalError:
                pass
        conn.commit()

    # ------------------------------------------------------------------
    # Reconstruction
    # ------------------------------------------------------------------

    def _build_question(self, row, cur) -> Question:
        question_id = row["id"]

        cur.execute(
            "SELECT * FROM search_collections WHERE question_id = ? ORDER BY created_at",
            (question_id,),
        )
        collections = [
            SearchCollection(
                id=c["id"],
                question_id=c["question_id"],
                name=c["name"],
                description=c["description"] or "",
                query_json=c["query_json"] or "{}",
                result_ids=json.loads(c["result_ids_json"]) if c["result_ids_json"] else [],
                created_by=c["created_by"] or "",
                created_at=c["created_at"],
                refreshed_at=c["refreshed_at"] or c["created_at"],
                notes=c["notes"] or "",
            )
            for c in cur.fetchall()
        ]

        cur.execute(
            "SELECT * FROM question_comments WHERE question_id = ? ORDER BY created_at",
            (question_id,),
        )
        comments = [
            Comment(
                id=c["id"],
                question_id=c["question_id"],
                author=c["author"],
                author_type=c["author_type"] or "human",
                content=c["content"] or "",
                created_at=c["created_at"],
                metadata=json.loads(c["metadata_json"]) if c["metadata_json"] else {},
            )
            for c in cur.fetchall()
        ]

        def _col(name, fallback=""):
            try:
                return row[name]
            except (IndexError, KeyError):
                return fallback

        return Question(
            id=row["id"],
            title=row["title"],
            description=row["description"] or "",
            category=row["category"],
            status=row["status"] or "open",
            tags=json.loads(row["tags_json"]) if row["tags_json"] else [],
            created_by=row["created_by"] or "anonymous",
            created_at=row["created_at"],
            modified_by=row["modified_by"] or "anonymous",
            modified_at=row["modified_at"],
            collections=collections,
            comments=comments,
            agent_run_ids=json.loads(row["agent_run_ids_json"]) if row["agent_run_ids_json"] else [],
            resolved_claim_id=row["resolved_claim_id"],
            metadata=json.loads(row["metadata_json"]) if row["metadata_json"] else {},
            question_type=_col("question_type", "question") or "question",
            investigation_scope=json.loads(_col("investigation_scope_json", "{}") or "{}"),
            proposed_change_ids=json.loads(_col("proposed_change_ids_json", "[]") or "[]"),
            context_brief=_col("context_brief", "") or "",
            context_pdf_paths=json.loads(_col("context_pdf_paths_json", "[]") or "[]"),
            source_utterance_ids=json.loads(_col("source_utterance_ids_json", "[]") or "[]"),
        )

    def _insert_question(self, cur, q: Question) -> None:
        cur.execute(
            """INSERT OR REPLACE INTO questions
               (id, title, description, category, status,
                created_by, created_at, modified_by, modified_at,
                tags_json, agent_run_ids_json, resolved_claim_id, metadata_json,
                question_type, investigation_scope_json,
                proposed_change_ids_json, context_brief, context_pdf_paths_json,
                source_utterance_ids_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                q.id, q.title, q.description, q.category, q.status,
                q.created_by, q.created_at, q.modified_by, q.modified_at,
                json.dumps(q.tags), json.dumps(q.agent_run_ids),
                q.resolved_claim_id, json.dumps(q.metadata),
                q.question_type, json.dumps(q.investigation_scope),
                json.dumps(q.proposed_change_ids), q.context_brief,
                json.dumps(q.context_pdf_paths),
                json.dumps(q.source_utterance_ids),
            ),
        )

        cur.execute("DELETE FROM search_collections WHERE question_id = ?", (q.id,))
        for c in q.collections:
            cur.execute(
                """INSERT INTO search_collections
                   (id, question_id, name, description, query_json,
                    result_ids_json, created_by, created_at, refreshed_at, notes)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    c.id, q.id, c.name, c.description, c.query_json,
                    json.dumps(c.result_ids), c.created_by, c.created_at,
                    c.refreshed_at, c.notes,
                ),
            )

        cur.execute("DELETE FROM question_comments WHERE question_id = ?", (q.id,))
        for cm in q.comments:
            cur.execute(
                """INSERT INTO question_comments
                   (id, question_id, author, author_type, content,
                    created_at, metadata_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    cm.id, q.id, cm.author, cm.author_type, cm.content,
                    cm.created_at, json.dumps(cm.metadata),
                ),
            )

    # ------------------------------------------------------------------
    # CRUD (QuestionRepository interface)
    # ------------------------------------------------------------------

    def get_all(self) -> list[Question]:
        return self.get_all_questions()

    def get(self, question_id: str) -> Optional[Question]:
        return self.get_question(question_id)

    def add(self, question: Question) -> bool:
        return self.add_question(question)

    def update(self, question: Question) -> bool:
        return self.update_question(question)

    def delete(self, question_id: str) -> bool:
        return self.delete_question(question_id)

    def search(self, query: str) -> list[Question]:
        return self.search_questions(query)

    # ------------------------------------------------------------------
    # Concrete methods
    # ------------------------------------------------------------------

    def get_all_questions(self) -> list[Question]:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute("SELECT * FROM questions ORDER BY modified_at DESC")
        return [self._build_question(row, cur) for row in cur.fetchall()]

    def get_question(self, question_id: str) -> Optional[Question]:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute("SELECT * FROM questions WHERE id = ?", (question_id,))
        row = cur.fetchone()
        if not row:
            return None
        return self._build_question(row, cur)

    def add_question(self, question: Question) -> bool:
        conn = self._get_conn()
        cur = conn.cursor()
        try:
            self._insert_question(cur, question)
            conn.commit()
            if self.changelog:
                self.changelog.log_change(
                    "question", question.id, "create",
                    user=question.created_by,
                    after=question.to_dict(),
                )
            return True
        except Exception:
            conn.rollback()
            return False

    def update_question(self, question: Question) -> bool:
        conn = self._get_conn()
        cur = conn.cursor()
        try:
            self._insert_question(cur, question)
            conn.commit()
            if self.changelog:
                self.changelog.log_change(
                    "question", question.id, "update",
                    user=question.modified_by,
                    after=question.to_dict(),
                )
            return True
        except Exception:
            conn.rollback()
            return False

    def delete_question(self, question_id: str) -> bool:
        conn = self._get_conn()
        try:
            conn.execute("DELETE FROM questions WHERE id = ?", (question_id,))
            conn.commit()
            if self.changelog:
                self.changelog.log_change(
                    "question", question_id, "delete",
                )
            return True
        except Exception:
            conn.rollback()
            return False

    def search_questions(self, query: str) -> list[Question]:
        conn = self._get_conn()
        cur = conn.cursor()
        pattern = f"%{query}%"
        cur.execute(
            """SELECT * FROM questions
               WHERE title LIKE ? OR description LIKE ?
               ORDER BY modified_at DESC""",
            (pattern, pattern),
        )
        return [self._build_question(row, cur) for row in cur.fetchall()]

    def get_questions_by_status(self, status: str) -> list[Question]:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM questions WHERE status = ? ORDER BY modified_at DESC",
            (status,),
        )
        return [self._build_question(row, cur) for row in cur.fetchall()]

    def get_questions_by_category(self, category: str) -> list[Question]:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM questions WHERE category = ? ORDER BY modified_at DESC",
            (category,),
        )
        return [self._build_question(row, cur) for row in cur.fetchall()]

    def get_questions_for_claim(self, claim_id: str) -> list[Question]:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM questions WHERE resolved_claim_id = ?",
            (claim_id,),
        )
        return [self._build_question(row, cur) for row in cur.fetchall()]

    def get_by_utterance(self, utterance_id: int) -> list[Question]:
        all_questions = self.get_all_questions()
        return [q for q in all_questions if utterance_id in q.source_utterance_ids]

    def get_statistics(self) -> dict:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM questions")
        total = cur.fetchone()[0]
        cur.execute("SELECT status, COUNT(*) FROM questions GROUP BY status")
        by_status = {row[0]: row[1] for row in cur.fetchall()}
        cur.execute("SELECT COUNT(*) FROM search_collections")
        total_collections = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM question_comments")
        total_comments = cur.fetchone()[0]
        return {
            "total_questions": total,
            "by_status": by_status,
            "total_collections": total_collections,
            "total_comments": total_comments,
        }

    def get_storage_status(self) -> dict:
        return {
            "last_saved_at": self.last_saved_at,
            "last_saved_to": self.last_saved_to,
            "local_file": str(self.db_path),
            "local_exists": self.db_path.exists(),
            "gdrive_available": False,
        }


# ======================================================================
# PROPOSED CHANGES (Review Queue)
# ======================================================================

_REVIEW_SCHEMA = """
CREATE TABLE IF NOT EXISTS proposed_changes (
    id TEXT PRIMARY KEY,
    source_question_id TEXT NOT NULL,
    change_type TEXT NOT NULL,
    target_file TEXT NOT NULL DEFAULT '',
    target_location TEXT NOT NULL DEFAULT '',
    current_content TEXT NOT NULL DEFAULT '',
    proposed_content TEXT NOT NULL DEFAULT '',
    justification TEXT NOT NULL DEFAULT '',
    evidence_ids_json TEXT DEFAULT '[]',
    collection_ids_json TEXT DEFAULT '[]',
    source_utterance_ids_json TEXT DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'pending',
    created_by TEXT DEFAULT 'agent',
    reviewed_by TEXT DEFAULT '',
    reviewer_notes TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    reviewed_at TEXT DEFAULT '',
    metadata_json TEXT DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_proposed_changes_question
    ON proposed_changes(source_question_id);
CREATE INDEX IF NOT EXISTS idx_proposed_changes_status
    ON proposed_changes(status);
CREATE INDEX IF NOT EXISTS idx_proposed_changes_type
    ON proposed_changes(change_type);
"""


class SqliteReviewStore(_SqliteBase, ReviewRepository):
    """Proposed-change review queue backed by SQLite."""

    DEFAULT_FILENAME = SQLITE_DB_FILENAME

    def __init__(
        self,
        db_path: str | Path | None = None,
        changelog: Optional[ChangeLogger] = None,
        **_kwargs,
    ):
        super().__init__(db_path or DEFAULT_DB)
        self.changelog = changelog
        self._init_schema()

    def _init_schema(self):
        conn = self._get_conn()
        conn.executescript(_REVIEW_SCHEMA)
        cur = conn.execute("PRAGMA table_info(proposed_changes)")
        cols = {r[1] for r in cur.fetchall()}
        if "collection_ids_json" not in cols:
            conn.execute(
                "ALTER TABLE proposed_changes ADD COLUMN collection_ids_json TEXT DEFAULT '[]'"
            )
        if "source_utterance_ids_json" not in cols:
            conn.execute(
                "ALTER TABLE proposed_changes ADD COLUMN source_utterance_ids_json TEXT DEFAULT '[]'"
            )
        conn.commit()

    # ------------------------------------------------------------------
    # Reconstruction
    # ------------------------------------------------------------------

    @staticmethod
    def _build_change(row) -> ProposedChange:
        return ProposedChange(
            id=row["id"],
            source_question_id=row["source_question_id"],
            change_type=row["change_type"],
            target_file=row["target_file"] or "",
            target_location=row["target_location"] or "",
            current_content=row["current_content"] or "",
            proposed_content=row["proposed_content"] or "",
            justification=row["justification"] or "",
            evidence_ids=json.loads(row["evidence_ids_json"]) if row["evidence_ids_json"] else [],
            collection_ids=json.loads(row["collection_ids_json"]) if "collection_ids_json" in row.keys() and row["collection_ids_json"] else [],
            source_utterance_ids=json.loads(row["source_utterance_ids_json"]) if "source_utterance_ids_json" in row.keys() and row["source_utterance_ids_json"] else [],
            status=row["status"] or "pending",
            created_by=row["created_by"] or "agent",
            reviewed_by=row["reviewed_by"] or "",
            reviewer_notes=row["reviewer_notes"] or "",
            created_at=row["created_at"],
            reviewed_at=row["reviewed_at"] or "",
            metadata=json.loads(row["metadata_json"]) if row["metadata_json"] else {},
        )

    @staticmethod
    def _insert_change(cur, c: ProposedChange) -> None:
        cur.execute(
            """INSERT OR REPLACE INTO proposed_changes
               (id, source_question_id, change_type,
                target_file, target_location,
                current_content, proposed_content, justification,
                evidence_ids_json, collection_ids_json,
                source_utterance_ids_json, status,
                created_by, reviewed_by, reviewer_notes,
                created_at, reviewed_at, metadata_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                c.id, c.source_question_id, c.change_type,
                c.target_file, c.target_location,
                c.current_content, c.proposed_content, c.justification,
                json.dumps(c.evidence_ids), json.dumps(c.collection_ids),
                json.dumps(c.source_utterance_ids), c.status,
                c.created_by, c.reviewed_by, c.reviewer_notes,
                c.created_at, c.reviewed_at, json.dumps(c.metadata),
            ),
        )

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def get_all(self) -> list[ProposedChange]:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute("SELECT * FROM proposed_changes ORDER BY created_at DESC")
        return [self._build_change(r) for r in cur.fetchall()]

    def get(self, change_id: str) -> ProposedChange | None:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute("SELECT * FROM proposed_changes WHERE id = ?", (change_id,))
        row = cur.fetchone()
        return self._build_change(row) if row else None

    def add(self, change: ProposedChange) -> bool:
        conn = self._get_conn()
        cur = conn.cursor()
        self._insert_change(cur, change)
        conn.commit()
        return True

    def update(self, change: ProposedChange) -> bool:
        conn = self._get_conn()
        cur = conn.cursor()
        self._insert_change(cur, change)
        conn.commit()
        return True

    def delete(self, change_id: str) -> bool:
        conn = self._get_conn()
        conn.execute("DELETE FROM proposed_changes WHERE id = ?", (change_id,))
        conn.commit()
        return True

    def get_by_question(self, question_id: str) -> list[ProposedChange]:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM proposed_changes WHERE source_question_id = ? ORDER BY created_at DESC",
            (question_id,),
        )
        return [self._build_change(r) for r in cur.fetchall()]

    def get_by_status(self, status: str) -> list[ProposedChange]:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM proposed_changes WHERE status = ? ORDER BY created_at DESC",
            (status,),
        )
        return [self._build_change(r) for r in cur.fetchall()]

    def get_pending(self) -> list[ProposedChange]:
        return self.get_by_status("pending")

    def get_by_utterance(self, utterance_id: int) -> list[ProposedChange]:
        all_changes = self.get_all()
        return [c for c in all_changes if utterance_id in c.source_utterance_ids]

    def get_statistics(self) -> dict:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM proposed_changes")
        total = cur.fetchone()[0]
        by_status = {}
        for status in ("pending", "approved", "rejected", "applied"):
            cur.execute(
                "SELECT COUNT(*) FROM proposed_changes WHERE status = ?",
                (status,),
            )
            by_status[status] = cur.fetchone()[0]
        return {"total": total, "by_status": by_status}


# ======================================================================
# CORPUS ANNOTATION CHANGES (Review Queue — corpus data)
# ======================================================================

_CORPUS_REVIEW_SCHEMA = """
CREATE TABLE IF NOT EXISTS change_sessions (
    id TEXT PRIMARY KEY,
    source_question_id TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_by TEXT DEFAULT 'agent',
    created_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    reviewed_by TEXT DEFAULT '',
    reviewed_at TEXT DEFAULT '',
    metadata_json TEXT DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_change_sessions_question
    ON change_sessions(source_question_id);
CREATE INDEX IF NOT EXISTS idx_change_sessions_status
    ON change_sessions(status);

CREATE TABLE IF NOT EXISTS corpus_changes (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES change_sessions(id),
    utterance_id INTEGER NOT NULL,
    change_kind TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    justification TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    reviewed_by TEXT DEFAULT '',
    reviewer_notes TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    reviewed_at TEXT DEFAULT '',
    metadata_json TEXT DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_corpus_changes_session
    ON corpus_changes(session_id);
CREATE INDEX IF NOT EXISTS idx_corpus_changes_utterance
    ON corpus_changes(utterance_id);
CREATE INDEX IF NOT EXISTS idx_corpus_changes_status
    ON corpus_changes(status);
"""


class SqliteCorpusReviewStore(_SqliteBase, CorpusReviewRepository):
    """Corpus annotation change review queue backed by SQLite."""

    DEFAULT_FILENAME = SQLITE_DB_FILENAME

    def __init__(
        self,
        db_path: str | Path | None = None,
        changelog: Optional[ChangeLogger] = None,
        **_kwargs,
    ):
        super().__init__(db_path or DEFAULT_DB)
        self.changelog = changelog
        self._init_schema()

    def _init_schema(self):
        conn = self._get_conn()
        conn.executescript(_CORPUS_REVIEW_SCHEMA)
        conn.commit()

    # ------------------------------------------------------------------
    # Session reconstruction
    # ------------------------------------------------------------------

    @staticmethod
    def _build_session(row) -> ChangeSession:
        return ChangeSession(
            id=row["id"],
            source_question_id=row["source_question_id"],
            description=row["description"] or "",
            created_by=row["created_by"] or "agent",
            created_at=row["created_at"],
            status=row["status"] or "pending",
            reviewed_by=row["reviewed_by"] or "",
            reviewed_at=row["reviewed_at"] or "",
            metadata=json.loads(row["metadata_json"]) if row["metadata_json"] else {},
        )

    @staticmethod
    def _insert_session(cur, s: ChangeSession) -> None:
        cur.execute(
            """INSERT OR REPLACE INTO change_sessions
               (id, source_question_id, description, created_by,
                created_at, status, reviewed_by, reviewed_at, metadata_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                s.id, s.source_question_id, s.description, s.created_by,
                s.created_at, s.status, s.reviewed_by, s.reviewed_at,
                json.dumps(s.metadata),
            ),
        )

    # ------------------------------------------------------------------
    # Change reconstruction
    # ------------------------------------------------------------------

    @staticmethod
    def _build_change(row) -> CorpusChange:
        return CorpusChange(
            id=row["id"],
            session_id=row["session_id"],
            utterance_id=row["utterance_id"],
            change_kind=row["change_kind"],
            payload_json=row["payload_json"] or "{}",
            justification=row["justification"] or "",
            status=row["status"] or "pending",
            reviewed_by=row["reviewed_by"] or "",
            reviewer_notes=row["reviewer_notes"] or "",
            created_at=row["created_at"],
            reviewed_at=row["reviewed_at"] or "",
            metadata=json.loads(row["metadata_json"]) if row["metadata_json"] else {},
        )

    @staticmethod
    def _insert_change(cur, c: CorpusChange) -> None:
        cur.execute(
            """INSERT OR REPLACE INTO corpus_changes
               (id, session_id, utterance_id, change_kind,
                payload_json, justification, status,
                reviewed_by, reviewer_notes,
                created_at, reviewed_at, metadata_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                c.id, c.session_id, c.utterance_id, c.change_kind,
                c.payload_json, c.justification, c.status,
                c.reviewed_by, c.reviewer_notes,
                c.created_at, c.reviewed_at, json.dumps(c.metadata),
            ),
        )

    # ------------------------------------------------------------------
    # Session CRUD
    # ------------------------------------------------------------------

    def create_session(self, session: ChangeSession) -> bool:
        conn = self._get_conn()
        cur = conn.cursor()
        self._insert_session(cur, session)
        conn.commit()
        return True

    def get_session(self, session_id: str) -> ChangeSession | None:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute("SELECT * FROM change_sessions WHERE id = ?", (session_id,))
        row = cur.fetchone()
        return self._build_session(row) if row else None

    def get_all_sessions(self) -> list[ChangeSession]:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute("SELECT * FROM change_sessions ORDER BY created_at DESC")
        return [self._build_session(r) for r in cur.fetchall()]

    def get_sessions_by_status(self, status: str) -> list[ChangeSession]:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM change_sessions WHERE status = ? ORDER BY created_at DESC",
            (status,),
        )
        return [self._build_session(r) for r in cur.fetchall()]

    def update_session(self, session: ChangeSession) -> bool:
        conn = self._get_conn()
        cur = conn.cursor()
        self._insert_session(cur, session)
        conn.commit()
        return True

    # ------------------------------------------------------------------
    # Change CRUD
    # ------------------------------------------------------------------

    def add_change(self, change: CorpusChange) -> bool:
        conn = self._get_conn()
        cur = conn.cursor()
        self._insert_change(cur, change)
        conn.commit()
        return True

    def get_change(self, change_id: str) -> CorpusChange | None:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute("SELECT * FROM corpus_changes WHERE id = ?", (change_id,))
        row = cur.fetchone()
        return self._build_change(row) if row else None

    def get_changes_by_session(self, session_id: str) -> list[CorpusChange]:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM corpus_changes WHERE session_id = ? ORDER BY utterance_id, created_at",
            (session_id,),
        )
        return [self._build_change(r) for r in cur.fetchall()]

    def update_change(self, change: CorpusChange) -> bool:
        conn = self._get_conn()
        cur = conn.cursor()
        self._insert_change(cur, change)
        conn.commit()
        return True

    def get_pending_changes(self) -> list[CorpusChange]:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM corpus_changes WHERE status = 'pending' ORDER BY created_at",
        )
        return [self._build_change(r) for r in cur.fetchall()]

    def get_changes_by_utterance(self, utterance_id: int) -> list[CorpusChange]:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM corpus_changes WHERE utterance_id = ? ORDER BY created_at",
            (utterance_id,),
        )
        return [self._build_change(r) for r in cur.fetchall()]

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_statistics(self) -> dict:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM change_sessions")
        total_sessions = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM corpus_changes")
        total_changes = cur.fetchone()[0]
        sessions_by_status = {}
        for status in ("pending", "partially_applied", "applied", "rejected"):
            cur.execute(
                "SELECT COUNT(*) FROM change_sessions WHERE status = ?",
                (status,),
            )
            sessions_by_status[status] = cur.fetchone()[0]
        changes_by_status = {}
        for status in ("pending", "accepted", "rejected", "applied"):
            cur.execute(
                "SELECT COUNT(*) FROM corpus_changes WHERE status = ?",
                (status,),
            )
            changes_by_status[status] = cur.fetchone()[0]
        return {
            "total_sessions": total_sessions,
            "total_changes": total_changes,
            "sessions_by_status": sessions_by_status,
            "changes_by_status": changes_by_status,
        }
