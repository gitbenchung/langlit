"""
SQLite-backed change logger.

Append-only audit log for mutations to corpus and claims.
Implements the ChangeLogger ABC from storage.base.
"""

import json
import sqlite3
import threading
import datetime as dt
from pathlib import Path
from typing import Optional
from contextlib import contextmanager

from storage.base import ChangeLogger


class SqliteChangeLogger(ChangeLogger):
    """Thread-safe, append-only change log backed by SQLite."""

    def __init__(self, db_path: str = "changelog.db"):
        self.db_path = Path(db_path)
        self._local = threading.local()
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(
                str(self.db_path), check_same_thread=False
            )
            self._local.conn.row_factory = sqlite3.Row
        return self._local.conn

    @contextmanager
    def _cursor(self):
        conn = self._get_conn()
        cursor = conn.cursor()
        try:
            yield cursor
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cursor.close()

    def _init_db(self):
        with self._cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS changelog (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    user TEXT DEFAULT '',
                    field_changed TEXT DEFAULT '',
                    before_json TEXT,
                    after_json TEXT
                )
            """)
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_changelog_entity "
                "ON changelog(entity_type, entity_id)"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_changelog_ts "
                "ON changelog(timestamp)"
            )

    # ------------------------------------------------------------------
    # ChangeLogger interface
    # ------------------------------------------------------------------

    def log_change(
        self,
        entity_type: str,
        entity_id: str,
        action: str,
        user: str = "",
        field_changed: str = "",
        before: Optional[dict] = None,
        after: Optional[dict] = None,
    ) -> None:
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO changelog
                    (timestamp, entity_type, entity_id, action, user,
                     field_changed, before_json, after_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dt.datetime.now().isoformat(),
                    entity_type,
                    str(entity_id),
                    action,
                    user,
                    field_changed,
                    json.dumps(before) if before else None,
                    json.dumps(after) if after else None,
                ),
            )

    def get_history(
        self,
        entity_type: str,
        entity_id: str = "",
        limit: int = 200,
    ) -> list[dict]:
        with self._cursor() as cur:
            if entity_id:
                cur.execute(
                    """
                    SELECT * FROM changelog
                    WHERE entity_type = ? AND entity_id = ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (entity_type, entity_id, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT * FROM changelog
                    WHERE entity_type = ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (entity_type, limit),
                )
            rows = cur.fetchall()
            return [
                {
                    "id": row["id"],
                    "timestamp": row["timestamp"],
                    "entity_type": row["entity_type"],
                    "entity_id": row["entity_id"],
                    "action": row["action"],
                    "user": row["user"],
                    "field_changed": row["field_changed"],
                    "before": json.loads(row["before_json"]) if row["before_json"] else None,
                    "after": json.loads(row["after_json"]) if row["after_json"] else None,
                }
                for row in rows
            ]
