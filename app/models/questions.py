"""
Questions and search collection data models.

Pure data structures -- no persistence, no Streamlit, no Google Drive.
"""

from __future__ import annotations
import dataclasses
from dataclasses import dataclass, field
from typing import Optional, Any
import datetime as dt
import uuid


# ------------------------------------------------------------------
# PREDEFINED STATUSES
# ------------------------------------------------------------------

QUESTION_STATUSES = {
    "open": {
        "name": "Open",
        "description": "New question, not yet investigated",
        "icon": "❓",
        "color": "#3498db",
    },
    "investigating": {
        "name": "Investigating",
        "description": "Actively searching for evidence",
        "icon": "\U0001f50d",
        "color": "#f39c12",
    },
    "answered": {
        "name": "Answered",
        "description": "Evidence gathered, conclusion reached",
        "icon": "\U0001f4a1",
        "color": "#2ecc71",
    },
    "resolved_to_claim": {
        "name": "Resolved to Claim",
        "description": "Folded into a formal claim",
        "icon": "✅",
        "color": "#9b59b6",
    },
    "archived": {
        "name": "Archived",
        "description": "No longer actively considered",
        "icon": "\U0001f4e6",
        "color": "#95a5a6",
    },
    "changes_proposed": {
        "name": "Changes Proposed",
        "description": "Agent has proposed analyzer changes",
        "icon": "\U0001f4dd",
        "color": "#e67e22",
    },
    "reviewed": {
        "name": "Reviewed",
        "description": "Proposed changes have been reviewed",
        "icon": "\U0001f4cb",
        "color": "#16a085",
    },
    "complete": {
        "name": "Complete",
        "description": "Investigation complete, changes applied",
        "icon": "\U0001f3c1",
        "color": "#27ae60",
    },
}


# ------------------------------------------------------------------
# DATA MODELS
# ------------------------------------------------------------------

@dataclass
class SearchCollection:
    """A named snapshot of search results pinned to a question."""
    id: str
    question_id: str
    name: str
    description: str
    query_json: str
    result_ids: list[int] = field(default_factory=list)
    created_by: str = ""
    created_at: str = ""
    refreshed_at: str = ""
    notes: str = ""

    @property
    def result_count(self) -> int:
        return len(self.result_ids)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["result_count"] = self.result_count
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SearchCollection":
        known = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in d.items() if k in known}
        return cls(**filtered)

    @classmethod
    def create(
        cls,
        question_id: str,
        name: str,
        description: str,
        query_json: str,
        result_ids: list[int],
        created_by: str,
        notes: str = "",
    ) -> "SearchCollection":
        now = dt.datetime.now().isoformat()
        return cls(
            id=str(uuid.uuid4())[:8],
            question_id=question_id,
            name=name,
            description=description,
            query_json=query_json,
            result_ids=result_ids,
            created_by=created_by,
            created_at=now,
            refreshed_at=now,
            notes=notes,
        )


@dataclass
class Comment:
    """A comment in a question's discussion thread."""
    id: str
    question_id: str
    author: str
    author_type: str  # "human" | "agent"
    content: str
    created_at: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Comment":
        known = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in d.items() if k in known}
        if "metadata" not in filtered:
            filtered["metadata"] = {}
        return cls(**filtered)

    @classmethod
    def create(
        cls,
        question_id: str,
        author: str,
        content: str,
        author_type: str = "human",
        metadata: dict[str, Any] | None = None,
    ) -> "Comment":
        return cls(
            id=str(uuid.uuid4())[:8],
            question_id=question_id,
            author=author,
            author_type=author_type,
            content=content,
            created_at=dt.datetime.now().isoformat(),
            metadata=metadata or {},
        )


@dataclass
class Question:
    """A linguistic research question."""
    id: str
    title: str
    description: str
    category: str
    status: str
    tags: list[str] = field(default_factory=list)
    created_by: str = "anonymous"
    created_at: str = ""
    modified_by: str = "anonymous"
    modified_at: str = ""
    collections: list[SearchCollection] = field(default_factory=list)
    comments: list[Comment] = field(default_factory=list)
    agent_run_ids: list[str] = field(default_factory=list)
    resolved_claim_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    question_type: str = "question"
    investigation_scope: dict[str, Any] = field(default_factory=dict)
    proposed_change_ids: list[str] = field(default_factory=list)
    context_brief: str = ""
    context_pdf_paths: list[str] = field(default_factory=list)
    source_utterance_ids: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["collections"] = [
            c.to_dict() if isinstance(c, SearchCollection) else c
            for c in self.collections
        ]
        d["comments"] = [
            c.to_dict() if isinstance(c, Comment) else c
            for c in self.comments
        ]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Question":
        collections = [
            SearchCollection.from_dict(c) if isinstance(c, dict) else c
            for c in d.get("collections", [])
        ]
        comments = [
            Comment.from_dict(c) if isinstance(c, dict) else c
            for c in d.get("comments", [])
        ]
        return cls(
            id=d["id"],
            title=d["title"],
            description=d["description"],
            category=d["category"],
            status=d.get("status", "open"),
            tags=d.get("tags", []),
            created_by=d.get("created_by", "anonymous"),
            created_at=d.get("created_at", ""),
            modified_by=d.get("modified_by", "anonymous"),
            modified_at=d.get("modified_at", ""),
            collections=collections,
            comments=comments,
            agent_run_ids=d.get("agent_run_ids", []),
            resolved_claim_id=d.get("resolved_claim_id"),
            metadata=d.get("metadata", {}),
            question_type=d.get("question_type", "question"),
            investigation_scope=d.get("investigation_scope", {}),
            proposed_change_ids=d.get("proposed_change_ids", []),
            context_brief=d.get("context_brief", ""),
            context_pdf_paths=d.get("context_pdf_paths", []),
            source_utterance_ids=d.get("source_utterance_ids", []),
        )

    @classmethod
    def create(
        cls,
        title: str,
        description: str,
        category: str,
        created_by: str,
        status: str = "open",
        tags: list[str] | None = None,
        question_type: str = "question",
        investigation_scope: dict[str, Any] | None = None,
        context_brief: str = "",
        source_utterance_ids: list[int] | None = None,
    ) -> "Question":
        now = dt.datetime.now().isoformat()
        return cls(
            id=str(uuid.uuid4())[:8],
            title=title,
            description=description,
            category=category,
            status=status,
            tags=tags or [],
            created_by=created_by,
            created_at=now,
            modified_by=created_by,
            modified_at=now,
            question_type=question_type,
            investigation_scope=investigation_scope or {},
            context_brief=context_brief,
            source_utterance_ids=source_utterance_ids or [],
        )

    # -- Mutations ---------------------------------------------------------

    def add_collection(self, collection: SearchCollection) -> None:
        self.collections.append(collection)

    def remove_collection(self, collection_id: str) -> bool:
        for i, c in enumerate(self.collections):
            if c.id == collection_id:
                self.collections.pop(i)
                return True
        return False

    def get_collection(self, collection_id: str) -> Optional[SearchCollection]:
        for c in self.collections:
            if c.id == collection_id:
                return c
        return None

    def add_comment(self, comment: Comment) -> None:
        self.comments.append(comment)

    def add_agent_run(self, run_id: str) -> None:
        if run_id not in self.agent_run_ids:
            self.agent_run_ids.append(run_id)

    def add_proposed_change_id(self, change_id: str) -> None:
        if change_id not in self.proposed_change_ids:
            self.proposed_change_ids.append(change_id)

    def set_context_brief(self, brief: str, modified_by: str) -> None:
        self.context_brief = brief
        self.modified_by = modified_by
        self.modified_at = dt.datetime.now().isoformat()

    def resolve_to_claim(self, claim_id: str, modified_by: str) -> None:
        self.resolved_claim_id = claim_id
        self.status = "resolved_to_claim"
        self.modified_by = modified_by
        self.modified_at = dt.datetime.now().isoformat()

    def update(
        self,
        modified_by: str,
        title: Optional[str] = None,
        description: Optional[str] = None,
        category: Optional[str] = None,
        status: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> None:
        if title is not None:
            self.title = title
        if description is not None:
            self.description = description
        if category is not None:
            self.category = category
        if status is not None:
            self.status = status
        if tags is not None:
            self.tags = tags
        self.modified_by = modified_by
        self.modified_at = dt.datetime.now().isoformat()

    # -- Convenience -------------------------------------------------------

    @property
    def collection_count(self) -> int:
        return len(self.collections)

    @property
    def comment_count(self) -> int:
        return len(self.comments)

    @property
    def total_evidence_count(self) -> int:
        return sum(c.result_count for c in self.collections)
