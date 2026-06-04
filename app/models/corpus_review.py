"""
Corpus annotation change data models for the review queue.

Handles proposed changes to corpus data (analyses, interpretations,
candidate labels) as opposed to FST file changes in review.py.

Pure data structures -- no persistence, no Streamlit, no Google Drive.
"""

from __future__ import annotations
import dataclasses
from dataclasses import dataclass, field
from typing import Any
import datetime as dt
import json
import uuid


# ------------------------------------------------------------------
# CONSTANTS
# ------------------------------------------------------------------

CORPUS_CHANGE_KINDS = {
    "add_analysis": {
        "name": "Add Analysis",
        "description": "Add a new morphological analysis for a token span",
        "icon": "+A",
        "color": "#3498db",
    },
    "add_interpretation": {
        "name": "Add Interpretation",
        "description": "Add a new interpretation to an existing analysis",
        "icon": "+I",
        "color": "#9b59b6",
    },
    "set_candidate": {
        "name": "Set Candidate",
        "description": "Mark an existing interpretation as a candidate",
        "icon": "C",
        "color": "#2ecc71",
    },
}

CORPUS_CHANGE_STATUSES = {
    "pending": {
        "name": "Pending",
        "description": "Awaiting human review",
        "icon": "⏳",
        "color": "#f39c12",
    },
    "accepted": {
        "name": "Accepted",
        "description": "Approved, ready to apply to corpus",
        "icon": "✅",
        "color": "#2ecc71",
    },
    "rejected": {
        "name": "Rejected",
        "description": "Rejected by reviewer",
        "icon": "❌",
        "color": "#e74c3c",
    },
    "applied": {
        "name": "Applied",
        "description": "Written to the corpus database",
        "icon": "\U0001f4be",
        "color": "#3498db",
    },
}

SESSION_STATUSES = {
    "pending": {
        "name": "Pending",
        "icon": "⏳",
        "color": "#f39c12",
    },
    "partially_applied": {
        "name": "Partially Applied",
        "icon": "⚠️",
        "color": "#e67e22",
    },
    "applied": {
        "name": "Applied",
        "icon": "\U0001f4be",
        "color": "#3498db",
    },
    "rejected": {
        "name": "Rejected",
        "icon": "❌",
        "color": "#e74c3c",
    },
}


# ------------------------------------------------------------------
# DATA MODELS
# ------------------------------------------------------------------

@dataclass
class ChangeSession:
    """A group of corpus changes proposed during one agent run."""
    id: str
    source_question_id: str
    description: str
    created_by: str
    created_at: str
    status: str = "pending"
    reviewed_by: str = ""
    reviewed_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ChangeSession":
        known = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in d.items() if k in known}
        if "metadata" not in filtered:
            filtered["metadata"] = {}
        return cls(**filtered)

    @classmethod
    def create(
        cls,
        source_question_id: str,
        description: str,
        created_by: str = "agent",
        metadata: dict[str, Any] | None = None,
    ) -> "ChangeSession":
        return cls(
            id=str(uuid.uuid4())[:8],
            source_question_id=source_question_id,
            description=description,
            created_by=created_by,
            created_at=dt.datetime.now().isoformat(),
            metadata=metadata or {},
        )


@dataclass
class CorpusChange:
    """A single proposed change to corpus annotation data."""
    id: str
    session_id: str
    utterance_id: int
    change_kind: str
    payload_json: str
    justification: str
    status: str = "pending"
    reviewed_by: str = ""
    reviewer_notes: str = ""
    created_at: str = ""
    reviewed_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def payload(self) -> dict:
        return json.loads(self.payload_json) if self.payload_json else {}

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CorpusChange":
        known = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in d.items() if k in known}
        if "metadata" not in filtered:
            filtered["metadata"] = {}
        return cls(**filtered)

    @classmethod
    def create(
        cls,
        session_id: str,
        utterance_id: int,
        change_kind: str,
        payload: dict,
        justification: str,
        created_by: str = "agent",
        metadata: dict[str, Any] | None = None,
    ) -> "CorpusChange":
        return cls(
            id=str(uuid.uuid4())[:8],
            session_id=session_id,
            utterance_id=utterance_id,
            change_kind=change_kind,
            payload_json=json.dumps(payload),
            justification=justification,
            created_at=dt.datetime.now().isoformat(),
            metadata=metadata or {},
        )

    def accept(self, reviewer: str, notes: str = "") -> None:
        self.status = "accepted"
        self.reviewed_by = reviewer
        self.reviewed_at = dt.datetime.now().isoformat()
        self._append_notes(reviewer, notes, action="accepted")

    def reject(self, reviewer: str, notes: str = "") -> None:
        self.status = "rejected"
        self.reviewed_by = reviewer
        self.reviewed_at = dt.datetime.now().isoformat()
        self._append_notes(reviewer, notes, action="rejected")

    def _append_notes(self, reviewer: str, notes: str, action: str = "") -> None:
        stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        parts = [f"[{reviewer} @ {stamp}]"]
        if action:
            parts.append(f"**{action.upper()}**")
        if notes.strip():
            parts.append(notes.strip())
        entry = " ".join(parts)
        if self.reviewer_notes:
            self.reviewer_notes += f"\n---\n{entry}"
        else:
            self.reviewer_notes = entry

    def mark_applied(self) -> None:
        self.status = "applied"
        if not self.reviewed_at:
            self.reviewed_at = dt.datetime.now().isoformat()
