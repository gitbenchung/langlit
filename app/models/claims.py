"""
Claims and evidence data models.

Pure data structures -- no persistence, no Streamlit, no Google Drive.
"""

from __future__ import annotations
import dataclasses
from dataclasses import dataclass, field
from typing import Optional, Any
import datetime as dt
import uuid


# ------------------------------------------------------------------
# PREDEFINED CATEGORIES
# ------------------------------------------------------------------

CLAIM_CATEGORIES = {
    "phonology": {
        "name": "Phonology",
        "description": "Sound patterns, phonological rules, alternations",
        "icon": "\U0001f50a",
        "color": "#e74c3c",
    },
    "morphology": {
        "name": "Morphology",
        "description": "Word structure, affixes, morpheme combinations",
        "icon": "\U0001f524",
        "color": "#3498db",
    },
    "syntax": {
        "name": "Syntax",
        "description": "Sentence structure, word order, agreement",
        "icon": "\U0001f4d0",
        "color": "#2ecc71",
    },
    "semantics": {
        "name": "Semantics",
        "description": "Meaning, lexical relations, semantic roles",
        "icon": "\U0001f4a1",
        "color": "#9b59b6",
    },
    "lexicon": {
        "name": "Lexicon",
        "description": "Vocabulary, etymology, loanwords",
        "icon": "\U0001f4d6",
        "color": "#f39c12",
    },
    "pragmatics": {
        "name": "Pragmatics",
        "description": "Context, discourse, speech acts",
        "icon": "\U0001f4ac",
        "color": "#1abc9c",
    },
    "other": {
        "name": "Other",
        "description": "Miscellaneous linguistic observations",
        "icon": "\U0001f4dd",
        "color": "#95a5a6",
    },
}

CLAIM_STATUSES = {
    "hypothesis": {
        "name": "Hypothesis",
        "description": "Initial idea, needs investigation",
        "icon": "\U0001f4ad",
        "color": "#3498db",
    },
    "investigating": {
        "name": "Investigating",
        "description": "Actively gathering evidence",
        "icon": "\U0001f50d",
        "color": "#f39c12",
    },
    "supported": {
        "name": "Supported",
        "description": "Evidence supports the claim",
        "icon": "\u2705",
        "color": "#2ecc71",
    },
    "refuted": {
        "name": "Refuted",
        "description": "Evidence contradicts the claim",
        "icon": "\u274c",
        "color": "#e74c3c",
    },
    "revised": {
        "name": "Revised",
        "description": "Claim has been modified based on evidence",
        "icon": "\u270f\ufe0f",
        "color": "#9b59b6",
    },
    "archived": {
        "name": "Archived",
        "description": "No longer actively considered",
        "icon": "\U0001f4e6",
        "color": "#95a5a6",
    },
}

CLAIM_RELATIONSHIPS = {
    "supersedes": {
        "name": "Supersedes",
        "description": "This claim replaces or improves upon another",
        "icon": "\u2b06\ufe0f",
    },
    "depends_on": {
        "name": "Depends On",
        "description": "This claim assumes another claim is true",
        "icon": "\U0001f517",
    },
    "contradicts": {
        "name": "Contradicts",
        "description": "This claim conflicts with another",
        "icon": "\u2694\ufe0f",
    },
    "supports": {
        "name": "Supports",
        "description": "This claim provides additional support for another",
        "icon": "\U0001f91d",
    },
    "related": {
        "name": "Related",
        "description": "These claims are thematically related",
        "icon": "\U0001f500",
    },
}


# ------------------------------------------------------------------
# DATA MODELS
# ------------------------------------------------------------------

@dataclass
class Evidence:
    """A piece of evidence linked to a claim."""
    id: str
    utterance_id: int
    evidence_type: str  # 'supports', 'contradicts', 'neutral'
    note: str
    added_by: str
    added_at: str
    surface_preview: str = ""
    gloss_preview: str = ""
    stats_context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Evidence":
        # Handle dicts that may not have the new stats_context field
        known = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in d.items() if k in known}
        if "stats_context" not in filtered:
            filtered["stats_context"] = {}
        return cls(**filtered)

    @classmethod
    def create(
        cls,
        utterance_id: int,
        evidence_type: str,
        note: str,
        added_by: str,
        surface_preview: str = "",
        gloss_preview: str = "",
        stats_context: dict[str, Any] | None = None,
    ) -> "Evidence":
        return cls(
            id=str(uuid.uuid4())[:8],
            utterance_id=utterance_id,
            evidence_type=evidence_type,
            note=note,
            added_by=added_by,
            added_at=dt.datetime.now().isoformat(),
            surface_preview=surface_preview,
            gloss_preview=gloss_preview,
            stats_context=stats_context or {},
        )


@dataclass
class ClaimRevision:
    """A historical snapshot of a claim's state."""
    revision_id: str
    timestamp: str
    modified_by: str
    change_summary: str
    title: str
    description: str
    status: str
    category: str
    subcategory: str

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ClaimRevision":
        return cls(**d)


@dataclass
class Claim:
    """A linguistic claim or hypothesis."""
    id: str
    title: str
    description: str
    category: str
    subcategory: str
    status: str
    evidence: list[Evidence] = field(default_factory=list)
    created_by: str = "anonymous"
    created_at: str = ""
    modified_by: str = "anonymous"
    modified_at: str = ""
    revisions: list[ClaimRevision] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    notes: str = ""
    related_claims: list[tuple[str, str]] = field(default_factory=list)
    confidence: Optional[float] = None
    priority: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    statistics: dict[str, Any] = field(default_factory=dict)
    research_trail: list[dict[str, Any]] = field(default_factory=list)
    source_question_ids: list[str] = field(default_factory=list)
    source_collection_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["evidence"] = [e.to_dict() if isinstance(e, Evidence) else e for e in self.evidence]
        d["revisions"] = [r.to_dict() if isinstance(r, ClaimRevision) else r for r in self.revisions]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Claim":
        evidence = [Evidence.from_dict(e) if isinstance(e, dict) else e for e in d.get("evidence", [])]
        revisions = [ClaimRevision.from_dict(r) if isinstance(r, dict) else r for r in d.get("revisions", [])]
        related_claims = []
        for rc in d.get("related_claims", []):
            if isinstance(rc, (list, tuple)) and len(rc) == 2:
                related_claims.append((rc[0], rc[1]))
        return cls(
            id=d["id"],
            title=d["title"],
            description=d["description"],
            category=d["category"],
            subcategory=d.get("subcategory", ""),
            status=d["status"],
            evidence=evidence,
            created_by=d.get("created_by", "anonymous"),
            created_at=d.get("created_at", ""),
            modified_by=d.get("modified_by", "anonymous"),
            modified_at=d.get("modified_at", ""),
            revisions=revisions,
            tags=d.get("tags", []),
            notes=d.get("notes", ""),
            related_claims=related_claims,
            confidence=d.get("confidence"),
            priority=d.get("priority"),
            metadata=d.get("metadata", {}),
            statistics=d.get("statistics", {}),
            research_trail=d.get("research_trail", []),
            source_question_ids=d.get("source_question_ids", []),
            source_collection_ids=d.get("source_collection_ids", []),
        )

    @classmethod
    def create(
        cls,
        title: str,
        description: str,
        category: str,
        subcategory: str,
        created_by: str,
        status: str = "hypothesis",
        tags: list[str] = None,
        notes: str = "",
        confidence: Optional[float] = None,
        priority: Optional[str] = None,
        statistics: dict[str, Any] | None = None,
        research_trail: list[dict[str, Any]] | None = None,
    ) -> "Claim":
        now = dt.datetime.now().isoformat()
        return cls(
            id=str(uuid.uuid4())[:8],
            title=title,
            description=description,
            category=category,
            subcategory=subcategory,
            status=status,
            evidence=[],
            created_by=created_by,
            created_at=now,
            modified_by=created_by,
            modified_at=now,
            revisions=[],
            tags=tags or [],
            notes=notes,
            related_claims=[],
            confidence=confidence,
            priority=priority,
            metadata={},
            statistics=statistics or {},
            research_trail=research_trail or [],
        )

    def add_evidence(self, evidence: Evidence) -> None:
        self.evidence.append(evidence)

    def remove_evidence(self, evidence_id: str) -> bool:
        for i, e in enumerate(self.evidence):
            if e.id == evidence_id:
                self.evidence.pop(i)
                return True
        return False

    def create_revision(self, modified_by: str, change_summary: str) -> ClaimRevision:
        revision = ClaimRevision(
            revision_id=str(uuid.uuid4())[:8],
            timestamp=dt.datetime.now().isoformat(),
            modified_by=modified_by,
            change_summary=change_summary,
            title=self.title,
            description=self.description,
            status=self.status,
            category=self.category,
            subcategory=self.subcategory,
        )
        self.revisions.append(revision)
        return revision

    def update(
        self,
        modified_by: str,
        change_summary: str,
        title: Optional[str] = None,
        description: Optional[str] = None,
        category: Optional[str] = None,
        subcategory: Optional[str] = None,
        status: Optional[str] = None,
        tags: Optional[list[str]] = None,
        notes: Optional[str] = None,
    ) -> None:
        self.create_revision(modified_by, change_summary)
        if title is not None:
            self.title = title
        if description is not None:
            self.description = description
        if category is not None:
            self.category = category
        if subcategory is not None:
            self.subcategory = subcategory
        if status is not None:
            self.status = status
        if tags is not None:
            self.tags = tags
        if notes is not None:
            self.notes = notes
        self.modified_by = modified_by
        self.modified_at = dt.datetime.now().isoformat()

    @property
    def supporting_evidence_count(self) -> int:
        return sum(1 for e in self.evidence if e.evidence_type == "supports")

    @property
    def contradicting_evidence_count(self) -> int:
        return sum(1 for e in self.evidence if e.evidence_type == "contradicts")

    @property
    def neutral_evidence_count(self) -> int:
        return sum(1 for e in self.evidence if e.evidence_type == "neutral")

    def add_related_claim(self, claim_id: str, relationship: str) -> None:
        for existing_id, existing_rel in self.related_claims:
            if existing_id == claim_id and existing_rel == relationship:
                return
        self.related_claims.append((claim_id, relationship))

    def remove_related_claim(self, claim_id: str, relationship: str = None) -> bool:
        original_len = len(self.related_claims)
        if relationship:
            self.related_claims = [
                (cid, rel) for cid, rel in self.related_claims
                if not (cid == claim_id and rel == relationship)
            ]
        else:
            self.related_claims = [
                (cid, rel) for cid, rel in self.related_claims
                if cid != claim_id
            ]
        return len(self.related_claims) < original_len

    def get_related_claims_by_type(self, relationship: str) -> list[str]:
        return [cid for cid, rel in self.related_claims if rel == relationship]

    def add_source_question(self, question_id: str) -> None:
        if question_id not in self.source_question_ids:
            self.source_question_ids.append(question_id)

    def add_source_collection(self, collection_id: str) -> None:
        if collection_id not in self.source_collection_ids:
            self.source_collection_ids.append(collection_id)

    def set_metadata(self, key: str, value: Any) -> None:
        self.metadata[key] = value

    def get_metadata(self, key: str, default: Any = None) -> Any:
        return self.metadata.get(key, default)
