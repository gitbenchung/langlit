"""
Pickle-based storage backends.

Implements CorpusRepository and ClaimRepository using pickle files,
preserving the exact behavior of the original claims.py ClaimStore
and Discovery.py corpus persistence.
"""

import datetime as dt
import logging
import pickle
import shutil
from pathlib import Path
from typing import Optional

from storage.base import ClaimRepository, CorpusRepository, ChangeLogger
from models.claims import Claim, Evidence

_logger = logging.getLogger(__name__)

try:
    from config import CLAIMS_PICKLE_FILENAME, CORPUS_PICKLE_FILENAME
except ImportError:
    CLAIMS_PICKLE_FILENAME = "claims.pkl"
    CORPUS_PICKLE_FILENAME = "corpus.pkl"

# Anchor paths to the app/ directory
_APP_DIR = Path(__file__).resolve().parent.parent


class PickleClaimStore(ClaimRepository):
    """Claims persistence via pickle file.

    Drop-in replacement for the old ``ClaimStore`` in claims.py.
    Adds optional ``ChangeLogger`` injection for auditing.
    """

    DEFAULT_FILENAME = CLAIMS_PICKLE_FILENAME

    def __init__(
        self,
        filepath: str | Path | None = None,
        backup_dir: str | Path | None = None,
        changelog: Optional[ChangeLogger] = None,
    ):
        if filepath is None:
            filepath = _APP_DIR / self.DEFAULT_FILENAME
        if backup_dir is None:
            backup_dir = _APP_DIR / "backups"
        self.filepath = Path(filepath)
        self.backup_dir = Path(backup_dir)
        self.changelog = changelog
        self.claims: dict[str, Claim] = {}
        self.subcategories: dict[str, set[str]] = {}
        self.last_saved_at: Optional[str] = None
        self.last_saved_to: str = "none"
        self._load()

    # ------------------------------------------------------------------
    # Internal persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if self.filepath.exists():
            try:
                with open(self.filepath, "rb") as f:
                    data = pickle.load(f)
                if isinstance(data, dict):
                    if "claims" in data:
                        claims_data = data.get("claims", {})
                        raw_subcats = data.get("subcategories", {})
                        self.subcategories = {
                            k: set(v) if isinstance(v, list) else v
                            for k, v in raw_subcats.items()
                        }
                    else:
                        claims_data = data
                        self.subcategories = {}
                    self.claims = {
                        k: Claim.from_dict(v) if isinstance(v, dict) else v
                        for k, v in claims_data.items()
                    }
                else:
                    self.claims = {}
                    self.subcategories = {}
            except Exception as e:
                _logger.error("Error loading claims: %s", e)
                self.claims = {}
                self.subcategories = {}
        else:
            self.claims = {}
            self.subcategories = {}

    def _save(self) -> bool:
        try:
            self.backup_dir.mkdir(parents=True, exist_ok=True)
            if self.filepath.exists():
                stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
                bak_path = self.backup_dir / f"{self.filepath.name}.{stamp}.bak"
                shutil.copy2(self.filepath, bak_path)

            data = {
                "claims": {k: v.to_dict() for k, v in self.claims.items()},
                "subcategories": {k: list(v) for k, v in self.subcategories.items()},
                "version": "1.0",
                "saved_at": dt.datetime.now().isoformat(),
            }
            with open(self.filepath, "wb") as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

            self.last_saved_at = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.last_saved_to = "local"
            return True
        except Exception as e:
            _logger.error("Error saving claims: %s", e)
            return False

    def _get_serialized_data(self) -> bytes:
        data = {
            "claims": {k: v.to_dict() for k, v in self.claims.items()},
            "subcategories": {k: list(v) for k, v in self.subcategories.items()},
            "version": "1.0",
            "saved_at": dt.datetime.now().isoformat(),
        }
        return pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)

    def _load_from_data(self, data: dict) -> None:
        if "claims" in data:
            claims_data = data.get("claims", {})
            self.subcategories = {
                k: set(v) for k, v in data.get("subcategories", {}).items()
            }
        else:
            claims_data = data
            self.subcategories = {}
        self.claims = {
            k: Claim.from_dict(v) if isinstance(v, dict) else v
            for k, v in claims_data.items()
        }

    # ------------------------------------------------------------------
    # ClaimRepository interface
    # ------------------------------------------------------------------

    def get_all(self) -> list[Claim]:
        return sorted(
            self.claims.values(),
            key=lambda c: c.modified_at,
            reverse=True,
        )

    def get(self, claim_id: str) -> Optional[Claim]:
        return self.claims.get(claim_id)

    def add(self, claim: Claim) -> bool:
        self.claims[claim.id] = claim
        if claim.subcategory:
            self.subcategories.setdefault(claim.category, set()).add(claim.subcategory)
        ok = self._save()
        if ok and self.changelog:
            self.changelog.log_change(
                entity_type="claim",
                entity_id=claim.id,
                action="create",
                after=claim.to_dict(),
            )
        return ok

    def update(self, claim: Claim) -> bool:
        if claim.id not in self.claims:
            return False
        before = self.claims[claim.id].to_dict()
        self.claims[claim.id] = claim
        if claim.subcategory:
            self.subcategories.setdefault(claim.category, set()).add(claim.subcategory)
        ok = self._save()
        if ok and self.changelog:
            self.changelog.log_change(
                entity_type="claim",
                entity_id=claim.id,
                action="update",
                before=before,
                after=claim.to_dict(),
            )
        return ok

    def delete(self, claim_id: str) -> bool:
        if claim_id not in self.claims:
            return False
        before = self.claims[claim_id].to_dict()
        del self.claims[claim_id]
        ok = self._save()
        if ok and self.changelog:
            self.changelog.log_change(
                entity_type="claim",
                entity_id=claim_id,
                action="delete",
                before=before,
            )
        return ok

    def search(self, query: str) -> list[Claim]:
        query_lower = query.lower()
        results = []
        for claim in self.claims.values():
            if (
                query_lower in claim.title.lower()
                or query_lower in claim.description.lower()
                or any(query_lower in tag.lower() for tag in claim.tags)
            ):
                results.append(claim)
        return sorted(results, key=lambda c: c.modified_at, reverse=True)

    # ------------------------------------------------------------------
    # Extra methods (preserved from original ClaimStore API)
    # ------------------------------------------------------------------

    def add_claim(self, claim: Claim) -> bool:
        """Legacy alias for add()."""
        return self.add(claim)

    def update_claim(self, claim: Claim) -> bool:
        """Legacy alias for update()."""
        return self.update(claim)

    def delete_claim(self, claim_id: str) -> bool:
        """Legacy alias for delete()."""
        return self.delete(claim_id)

    def get_claim(self, claim_id: str) -> Optional[Claim]:
        """Legacy alias for get()."""
        return self.get(claim_id)

    def get_all_claims(self) -> list[Claim]:
        """Legacy alias for get_all()."""
        return self.get_all()

    def get_claims_by_category(self, category: str) -> list[Claim]:
        return [c for c in self.get_all() if c.category == category]

    def get_claims_by_status(self, status: str) -> list[Claim]:
        return [c for c in self.get_all() if c.status == status]

    def get_claims_by_utterance(self, utterance_id: int) -> list[Claim]:
        result = []
        for claim in self.claims.values():
            for evidence in claim.evidence:
                if evidence.utterance_id == utterance_id:
                    result.append(claim)
                    break
        return result

    def get_subcategories(self, category: str) -> list[str]:
        return sorted(self.subcategories.get(category, set()))

    def add_subcategory(self, category: str, subcategory: str) -> bool:
        self.subcategories.setdefault(category, set()).add(subcategory)
        return self._save()

    def search_claims(self, query: str) -> list[Claim]:
        """Legacy alias for search()."""
        return self.search(query)

    def get_statistics(self) -> dict:
        stats = {
            "total_claims": len(self.claims),
            "by_category": {},
            "by_status": {},
            "total_evidence": 0,
            "supporting_evidence": 0,
            "contradicting_evidence": 0,
        }
        for claim in self.claims.values():
            cat = claim.category
            stats["by_category"][cat] = stats["by_category"].get(cat, 0) + 1
            status = claim.status
            stats["by_status"][status] = stats["by_status"].get(status, 0) + 1
            stats["total_evidence"] += len(claim.evidence)
            stats["supporting_evidence"] += claim.supporting_evidence_count
            stats["contradicting_evidence"] += claim.contradicting_evidence_count
        return stats

    def get_storage_status(self) -> dict:
        return {
            "local_file": str(self.filepath),
            "local_exists": self.filepath.exists(),
            "gdrive_available": self.is_gdrive_available(),
            "last_saved_at": self.last_saved_at,
            "last_saved_to": self.last_saved_to,
        }

    # ------------------------------------------------------------------
    # GDrive delegation (injected via set_gdrive_client)
    # ------------------------------------------------------------------

    _gdrive = None

    def set_gdrive_client(self, gdrive_client):
        """Inject a GDriveClient for cloud sync."""
        self._gdrive = gdrive_client

    def save_to_gdrive(self) -> tuple[bool, str]:
        if self._gdrive is None:
            # Fall back to legacy inline approach
            from storage.gdrive import save_claims_to_gdrive
            return save_claims_to_gdrive(self)
        return self._gdrive.save_file(
            self._get_serialized_data(),
            self.DEFAULT_FILENAME,
        )

    def load_from_gdrive(self) -> tuple[bool, str]:
        if self._gdrive is None:
            from storage.gdrive import load_claims_from_gdrive
            return load_claims_from_gdrive(self)
        ok, result = self._gdrive.load_file(self.DEFAULT_FILENAME)
        if ok and isinstance(result, bytes):
            data = pickle.loads(result)
            self._load_from_data(data)
            return True, f"Loaded {len(self.claims)} claims from Google Drive"
        return ok, result

    def is_gdrive_available(self) -> bool:
        from storage.gdrive import is_gdrive_configured
        return is_gdrive_configured()


class PickleCorpusStore(CorpusRepository):
    """Corpus persistence via pickle file.

    Extracts the persistence logic from Discovery.py so it can be
    reused and tested independently of Streamlit.
    """

    DEFAULT_FILENAME = CORPUS_PICKLE_FILENAME

    def __init__(
        self,
        filepath: str | Path | None = None,
        backup_dir: str | Path | None = None,
        changelog: Optional[ChangeLogger] = None,
    ):
        if filepath is None:
            filepath = _APP_DIR / self.DEFAULT_FILENAME
        if backup_dir is None:
            backup_dir = _APP_DIR / "backups"
        self.filepath = Path(filepath)
        self.backup_dir = Path(backup_dir)
        self.changelog = changelog
        self._data: Optional[list] = None

    def load(self) -> list:
        if self._data is not None:
            return self._data
        if self.filepath.exists():
            try:
                with open(self.filepath, "rb") as f:
                    self._data = pickle.load(f)
            except Exception as e:
                _logger.error("Error loading corpus: %s", e)
                self._data = []
        else:
            self._data = []
        return self._data

    def save(self, data: list) -> bool:
        try:
            self.backup_dir.mkdir(parents=True, exist_ok=True)
            stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            bak_path = self.backup_dir / f"{self.filepath.name}.{stamp}.bak"
            with open(bak_path, "wb") as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            with open(self.filepath, "wb") as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            self._data = data
            return True
        except Exception as e:
            _logger.error("Error saving corpus: %s", e)
            return False

    def get_utterance(self, utterance_id: int):
        data = self.load()
        if 0 <= utterance_id < len(data):
            return data[utterance_id]
        return None

    def update_utterance(self, utterance_id: int, utterance) -> bool:
        data = self.load()
        if 0 <= utterance_id < len(data):
            before = data[utterance_id]
            data[utterance_id] = utterance
            ok = self.save(data)
            if ok and self.changelog:
                self.changelog.log_change(
                    entity_type="utterance",
                    entity_id=str(utterance_id),
                    action="update",
                )
            return ok
        return False
