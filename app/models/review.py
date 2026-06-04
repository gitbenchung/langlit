"""
Proposed change data models for the review queue.

Pure data structures -- no persistence, no Streamlit, no Google Drive.
"""

from __future__ import annotations
import dataclasses
from dataclasses import dataclass, field
from typing import Any
import datetime as dt
import uuid


# ------------------------------------------------------------------
# CONSTANTS
# ------------------------------------------------------------------

CHANGE_TYPES = {
    "lexc_entry": {
        "name": "Lexc Entry",
        "description": "Add/modify/remove morpheme entries in LEXICON blocks",
        "icon": "\U0001f4dd",
        "color": "#3498db",
    },
    "xfscript_rule": {
        "name": "Phonological Rule",
        "description": "Add/modify phonological rules in xfscript files",
        "icon": "\U0001f523",
        "color": "#9b59b6",
    },
    "gloss_tag": {
        "name": "Gloss/Tag Change",
        "description": "Rename tags, modify morpheme meanings, or update grammar reference",
        "icon": "\U0001f3f7",
        "color": "#e67e22",
    },
    "segmentation": {
        "name": "Segmentation Fix",
        "description": "Fix morpheme boundary segmentation in corpus annotations",
        "icon": "✂",
        "color": "#2ecc71",
    },
}

CHANGE_STATUSES = {
    "pending": {
        "name": "Pending",
        "description": "Awaiting human review",
        "icon": "⏳",
        "color": "#f39c12",
    },
    "approved": {
        "name": "Approved",
        "description": "Approved by reviewer, ready to apply",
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
        "description": "Change has been applied to target file",
        "icon": "\U0001f4be",
        "color": "#3498db",
    },
}


# ------------------------------------------------------------------
# DATA MODEL
# ------------------------------------------------------------------

@dataclass
class ProposedChange:
    """A proposed change to the morphological analyzer or glossing system."""
    id: str
    source_question_id: str
    change_type: str
    target_file: str
    target_location: str
    current_content: str
    proposed_content: str
    justification: str
    evidence_ids: list[str] = field(default_factory=list)
    collection_ids: list[str] = field(default_factory=list)
    source_utterance_ids: list[int] = field(default_factory=list)
    status: str = "pending"
    created_by: str = "agent"
    reviewed_by: str = ""
    reviewer_notes: str = ""
    created_at: str = ""
    reviewed_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ProposedChange":
        known = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in d.items() if k in known}
        if "evidence_ids" not in filtered:
            filtered["evidence_ids"] = []
        if "collection_ids" not in filtered:
            filtered["collection_ids"] = []
        if "source_utterance_ids" not in filtered:
            filtered["source_utterance_ids"] = []
        if "metadata" not in filtered:
            filtered["metadata"] = {}
        return cls(**filtered)

    @classmethod
    def create(
        cls,
        source_question_id: str,
        change_type: str,
        target_file: str,
        proposed_content: str,
        justification: str,
        target_location: str = "",
        current_content: str = "",
        evidence_ids: list[str] | None = None,
        collection_ids: list[str] | None = None,
        source_utterance_ids: list[int] | None = None,
        created_by: str = "agent",
        metadata: dict[str, Any] | None = None,
    ) -> "ProposedChange":
        return cls(
            id=str(uuid.uuid4())[:8],
            source_question_id=source_question_id,
            change_type=change_type,
            target_file=target_file,
            target_location=target_location,
            current_content=current_content,
            proposed_content=proposed_content,
            justification=justification,
            evidence_ids=evidence_ids or [],
            collection_ids=collection_ids or [],
            source_utterance_ids=source_utterance_ids or [],
            status="pending",
            created_by=created_by,
            created_at=dt.datetime.now().isoformat(),
            metadata=metadata or {},
        )

    def approve(self, reviewer: str, notes: str = "") -> None:
        self.status = "approved"
        self.reviewed_by = reviewer
        self.reviewed_at = dt.datetime.now().isoformat()
        self._append_notes(reviewer, notes, action="approved")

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

    def add_comment(self, reviewer: str, notes: str) -> None:
        """Add reviewer notes without changing status."""
        stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        entry = f"[{reviewer} @ {stamp}] {notes}"
        if self.reviewer_notes:
            self.reviewer_notes += f"\n---\n{entry}"
        else:
            self.reviewer_notes = entry
        self.reviewed_by = reviewer

    def mark_applied(self) -> None:
        self.status = "applied"
        if not self.reviewed_at:
            self.reviewed_at = dt.datetime.now().isoformat()
