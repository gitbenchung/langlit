"""
Abstract base classes for storage repositories.
"""

from abc import ABC, abstractmethod
from typing import Optional


class CorpusRepository(ABC):
    """Abstract interface for corpus storage."""

    @abstractmethod
    def load(self) -> list:
        ...

    @abstractmethod
    def save(self, data: list) -> bool:
        ...

    @abstractmethod
    def get_utterance(self, utterance_id: int):
        ...

    @abstractmethod
    def update_utterance(self, utterance_id: int, utterance) -> bool:
        ...


class ClaimRepository(ABC):
    """Abstract interface for claims storage."""

    @abstractmethod
    def get_all(self) -> list:
        ...

    @abstractmethod
    def get(self, claim_id: str):
        ...

    @abstractmethod
    def add(self, claim) -> bool:
        ...

    @abstractmethod
    def update(self, claim) -> bool:
        ...

    @abstractmethod
    def delete(self, claim_id: str) -> bool:
        ...

    @abstractmethod
    def search(self, query: str) -> list:
        ...

    def get_utterance_ids_with_claims(self, uids: list[int]) -> set[int]:
        return set()


class QuestionRepository(ABC):
    """Abstract interface for questions storage."""

    @abstractmethod
    def get_all(self) -> list:
        ...

    @abstractmethod
    def get(self, question_id: str):
        ...

    @abstractmethod
    def add(self, question) -> bool:
        ...

    @abstractmethod
    def update(self, question) -> bool:
        ...

    @abstractmethod
    def delete(self, question_id: str) -> bool:
        ...

    @abstractmethod
    def search(self, query: str) -> list:
        ...


class ReviewRepository(ABC):
    """Abstract interface for proposed-change review storage."""

    @abstractmethod
    def get_all(self) -> list:
        ...

    @abstractmethod
    def get(self, change_id: str):
        ...

    @abstractmethod
    def add(self, change) -> bool:
        ...

    @abstractmethod
    def update(self, change) -> bool:
        ...

    @abstractmethod
    def delete(self, change_id: str) -> bool:
        ...

    @abstractmethod
    def get_by_question(self, question_id: str) -> list:
        ...

    @abstractmethod
    def get_by_status(self, status: str) -> list:
        ...

    @abstractmethod
    def get_pending(self) -> list:
        ...


class CorpusReviewRepository(ABC):
    """Abstract interface for corpus annotation change review storage."""

    @abstractmethod
    def create_session(self, session) -> bool:
        ...

    @abstractmethod
    def get_session(self, session_id: str):
        ...

    @abstractmethod
    def get_all_sessions(self) -> list:
        ...

    @abstractmethod
    def update_session(self, session) -> bool:
        ...

    @abstractmethod
    def add_change(self, change) -> bool:
        ...

    @abstractmethod
    def get_change(self, change_id: str):
        ...

    @abstractmethod
    def get_changes_by_session(self, session_id: str) -> list:
        ...

    @abstractmethod
    def update_change(self, change) -> bool:
        ...

    @abstractmethod
    def get_pending_changes(self) -> list:
        ...


class DictionaryRepository(ABC):
    """Abstract interface for dictionary metadata overlay storage.

    The .lexc file is the **source of truth** for structural FST data
    (form, gloss, continuation class).  This repository stores only the
    *overlay* — user-editable metadata, definition overrides, and notes
    — keyed by a content-addressable **fingerprint** computed from the
    entry's structural fields.

    On each page load the Dictionary page:
      1. Parses the .lexc  → list of entries with fingerprints
      2. Queries this repo → overlay rows keyed by fingerprint
      3. LEFT-JOINs them  → merged entries shown in the UI

    Writes go to this overlay.  A separate ``lexc_writer`` can optionally
    push definition changes back into the .lexc file.
    """

    # -- Overlay CRUD (keyed by fingerprint) ----------------------------

    @abstractmethod
    def get_overlay(self, fingerprint: str) -> Optional[dict]:
        """Return the overlay row for a fingerprint, or None."""
        ...

    @abstractmethod
    def get_all_overlays(self) -> dict[str, dict]:
        """Return ``{fingerprint: overlay_dict}`` for every stored row."""
        ...

    @abstractmethod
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
        """Insert or update an overlay row.

        Only non-None fields are written; existing values for omitted
        fields are preserved.  ``user`` is stored as ``updated_by``
        and written to the changelog.
        """
        ...

    @abstractmethod
    def delete_overlay(self, fingerprint: str, *, user: str = "") -> bool:
        """Remove an overlay row (e.g. after reconciliation orphan cleanup)."""
        ...

    # -- Reconciliation -------------------------------------------------

    @abstractmethod
    def reconcile(
        self, active_fingerprints: set[str],
    ) -> tuple[list[str], list[str]]:
        """Compare stored fingerprints against the current parse.

        Parameters
        ----------
        active_fingerprints : set[str]
            Fingerprints from the latest ``parse_lexc()`` run.

        Returns
        -------
        (new, orphaned) : tuple[list[str], list[str]]
            *new* — fingerprints in the parse that have no DB row yet.
            *orphaned* — fingerprints in the DB that no longer appear in
            the parse (the .lexc entry was deleted or changed).
        """
        ...

    # -- Bulk read (for merge) ------------------------------------------

    @abstractmethod
    def get_metadata(self, fingerprint: str) -> dict[str, list[str]]:
        """Return the metadata dict for a single fingerprint."""
        ...

    @abstractmethod
    def set_metadata(
        self, fingerprint: str, tag_category: str, values: list[str],
    ) -> bool:
        """Set one metadata tag category on an entry."""
        ...

    # -- GDrive ---------------------------------------------------------

    def save_to_gdrive(self) -> tuple[bool, str]:
        return False, "Not implemented"

    def load_from_gdrive(self) -> tuple[bool, str]:
        return False, "Not implemented"

    def is_gdrive_available(self) -> bool:
        return False


class ChangeLogger(ABC):
    """Abstract interface for change auditing."""

    @abstractmethod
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
        ...

    @abstractmethod
    def get_history(self, entity_type: str, entity_id: str = "") -> list[dict]:
        ...
