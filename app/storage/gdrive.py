"""
Google Drive storage client.

Consolidates Drive helpers from Discovery.py and claims.py into a
single module.  Both PickleClaimStore and Discovery.py delegate here.
"""

import datetime as dt
import logging
import pickle
from io import BytesIO
from typing import Optional

_logger = logging.getLogger(__name__)

# GDrive SDK imports are optional -- they may not be installed locally.
try:
    from google.oauth2.service_account import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseUpload, MediaIoBaseDownload
    _GDRIVE_SDK = True
except ImportError:
    _GDRIVE_SDK = False


# ------------------------------------------------------------------
# Config helpers
# ------------------------------------------------------------------

def _get_gdrive_config() -> tuple:
    """Return (parent_folder_id, service_account_info) from Streamlit secrets.

    Returns (None, None) if anything is missing or unavailable.
    """
    if not _GDRIVE_SDK:
        return None, None
    try:
        import streamlit as st
        import json
        parent_id = st.secrets["gdrive"]["parent_folder_id"]
        sa_info_raw = st.secrets["gdrive"]["service_account_json"]
        if isinstance(sa_info_raw, str) and sa_info_raw.strip().startswith("{"):
            sa_info = json.loads(sa_info_raw)
        else:
            sa_info = sa_info_raw
        return parent_id, sa_info
    except Exception:
        return None, None


def is_gdrive_configured() -> bool:
    """Check whether GDrive credentials are present."""
    parent_id, sa_info = _get_gdrive_config()
    return parent_id is not None and sa_info is not None


def _make_client():
    """Create an authenticated Google Drive API client."""
    parent_id, sa_info = _get_gdrive_config()
    if not sa_info:
        raise RuntimeError("Google Drive not configured")
    creds = Credentials.from_service_account_info(
        sa_info,
        scopes=["https://www.googleapis.com/auth/drive"],
    )
    return build("drive", "v3", credentials=creds, cache_discovery=False), parent_id


# ------------------------------------------------------------------
# Low-level Drive operations
# ------------------------------------------------------------------

def _find(service, name: str, parent_id: str, mime_type: Optional[str] = None):
    """Find a file by name under *parent_id*."""
    q = [f"trashed = false", f"'{parent_id}' in parents", f"name = '{name}'"]
    if mime_type:
        q.append(f"mimeType = '{mime_type}'")
    params = {
        "q": " and ".join(q),
        "spaces": "drive",
        "fields": "files(id,name,mimeType,parents)",
        "pageSize": 10,
        "supportsAllDrives": True,
        "includeItemsFromAllDrives": True,
        "corpora": "allDrives",
    }
    res = service.files().list(**params).execute()
    files = res.get("files", [])
    return files[0] if files else None


def _list_children(service, parent_id: str) -> list:
    """List all files in a Drive folder (with pagination)."""
    items = []
    page_token = None
    while True:
        params = {
            "q": f"trashed = false and '{parent_id}' in parents",
            "spaces": "drive",
            "fields": "nextPageToken, files(id,name,mimeType,parents)",
            "orderBy": "name",
            "pageSize": 100,
            "supportsAllDrives": True,
            "includeItemsFromAllDrives": True,
            "corpora": "allDrives",
        }
        if page_token:
            params["pageToken"] = page_token
        res = service.files().list(**params).execute()
        items.extend(res.get("files", []))
        page_token = res.get("nextPageToken")
        if not page_token:
            break
    return items


def _ensure_folder(service, name: str, parent_id: str) -> str:
    """Ensure a folder exists and return its ID."""
    folder = _find(service, name, parent_id, "application/vnd.google-apps.folder")
    if folder:
        return folder["id"]
    body = {
        "name": name,
        "mimeType": "application/vnd.google-apps.folder",
        "parents": [parent_id],
    }
    folder = (
        service.files()
        .create(body=body, fields="id", supportsAllDrives=True)
        .execute()
    )
    return folder["id"]


def _create_file(
    service, name: str, parent_id: str, data: bytes, mime: str = "application/octet-stream"
) -> str:
    media = MediaIoBaseUpload(BytesIO(data), mimetype=mime, resumable=False)
    body = {"name": name, "parents": [parent_id]}
    f = (
        service.files()
        .create(body=body, media_body=media, fields="id", supportsAllDrives=True)
        .execute()
    )
    return f["id"]


def _update_file(service, file_id: str, data: bytes, mime: str = "application/octet-stream"):
    media = MediaIoBaseUpload(BytesIO(data), mimetype=mime, resumable=False)
    service.files().update(
        fileId=file_id, media_body=media, supportsAllDrives=True
    ).execute()


def _download_file(service, file_id: str) -> bytes:
    req = service.files().get_media(fileId=file_id, supportsAllDrives=True)
    fh = BytesIO()
    downloader = MediaIoBaseDownload(fh, req)
    done = False
    while not done:
        _status, done = downloader.next_chunk()
    return fh.getvalue()


# ------------------------------------------------------------------
# High-level helpers (used by pickle backends and Discovery.py)
# ------------------------------------------------------------------

def save_file_to_gdrive(data: bytes, filename: str) -> tuple[bool, str]:
    """Upload *data* to Drive as *filename* with a timestamped backup.

    Returns ``(success, message)``.
    """
    try:
        service, parent_id = _make_client()
    except Exception as e:
        return False, f"Google Drive client error: {e}"

    # Ensure backups/ folder
    try:
        backups_id = _ensure_folder(service, "backups", parent_id)
    except Exception as e:
        return False, f"Could not ensure backups folder: {e}"

    # Timestamped backup
    try:
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        bak_name = f"{filename}.{stamp}.bak"
        _create_file(service, bak_name, backups_id, data)
    except Exception as e:
        return False, f"Backup upload failed: {e}"

    # Update or create main file
    try:
        existing = _find(service, filename, parent_id)
        if existing:
            _update_file(service, existing["id"], data)
        else:
            _create_file(service, filename, parent_id, data)
    except Exception as e:
        return False, f"Main file upload failed: {e}"

    return True, "Saved to Google Drive"


def load_file_from_gdrive(filename: str) -> tuple[bool, bytes | str]:
    """Download *filename* from Drive.

    Returns ``(True, raw_bytes)`` on success or ``(False, error_message)``
    on failure.
    """
    try:
        service, parent_id = _make_client()
    except Exception as e:
        return False, f"Google Drive client error: {e}"

    existing = _find(service, filename, parent_id)
    if not existing:
        return False, f"File '{filename}' not found on Google Drive"

    try:
        blob = _download_file(service, existing["id"])
        return True, blob
    except Exception as e:
        return False, f"Download failed: {e}"


# ------------------------------------------------------------------
# Convenience wrappers used by PickleClaimStore
# ------------------------------------------------------------------

def save_claims_to_gdrive(store) -> tuple[bool, str]:
    """Save a PickleClaimStore's data to Drive."""
    data = store._get_serialized_data()
    ok, msg = save_file_to_gdrive(data, store.DEFAULT_FILENAME)
    if ok:
        store.last_saved_at = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        store.last_saved_to = "gdrive"
    return ok, msg


def load_claims_from_gdrive(store) -> tuple[bool, str]:
    """Load claims from Drive into a PickleClaimStore."""
    ok, result = load_file_from_gdrive(store.DEFAULT_FILENAME)
    if not ok:
        return False, result
    try:
        data = pickle.loads(result)
        store._load_from_data(data)
        return True, f"Loaded {len(store.claims)} claims from Google Drive"
    except Exception as e:
        return False, f"Failed to deserialize: {e}"


# ------------------------------------------------------------------
# Convenience wrappers used by Discovery.py corpus persistence
# ------------------------------------------------------------------

def save_corpus_to_gdrive(corpus_data, main_name: str = "corpus.pkl") -> bool:
    """Save corpus.data to Google Drive with timestamped backups.

    This replaces the inline ``save_corpus_to_gdrive()`` in Discovery.py.
    """
    data = pickle.dumps(corpus_data, protocol=pickle.HIGHEST_PROTOCOL)
    ok, msg = save_file_to_gdrive(data, main_name)
    if not ok:
        _logger.error("GDrive save error: %s", msg)
    return ok


def load_corpus_from_gdrive(main_name: str = "corpus.pkl"):
    """Load corpus data from Google Drive.

    Returns the deserialized list (corpus.data) or ``None``.
    """
    ok, result = load_file_from_gdrive(main_name)
    if not ok:
        return None
    try:
        return pickle.loads(result)
    except Exception as e:
        _logger.error("GDrive load error: %s", e)
        return None


# ------------------------------------------------------------------
# SQLite DB file sync
# ------------------------------------------------------------------

def save_db_to_gdrive(db_path) -> tuple[bool, str]:
    """Upload an SQLite database file to Google Drive."""
    from pathlib import Path
    db_path = Path(db_path)
    if not db_path.exists():
        return False, f"Database file not found: {db_path}"
    data = db_path.read_bytes()
    return save_file_to_gdrive(data, db_path.name)


def load_db_from_gdrive(db_path) -> tuple[bool, str]:
    """Download an SQLite database file from Google Drive.

    Backs up the existing file before overwriting.  The caller must
    close any active connections before calling this function.

    Returns ``(success, message)``.
    """
    from pathlib import Path
    import shutil
    db_path = Path(db_path)

    ok, result = load_file_from_gdrive(db_path.name)
    if not ok:
        return False, result

    try:
        if db_path.exists():
            stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            bak = db_path.parent / "backups" / f"{db_path.name}.{stamp}.bak"
            bak.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(db_path, bak)

        db_path.write_bytes(result)
        return True, f"Downloaded {db_path.name} from Google Drive ({len(result):,} bytes)"
    except Exception as e:
        return False, f"Failed to write database: {e}"


# For backwards compatibility, expose low-level funcs under the old names
# used by callers doing manual Drive work.
gdrive_find = _find
gdrive_ensure_folder = _ensure_folder
gdrive_create_file = _create_file
gdrive_update_file = _update_file
gdrive_download_file = _download_file
gdrive_list_children = _list_children
gdrive_client = _make_client
