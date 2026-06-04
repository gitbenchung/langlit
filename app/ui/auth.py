"""
User Authentication Module

Simple user login/tracking for the annotation app.
Stores current user in session state for tracking who creates annotations and claims.

Supports:
1. OIDC authentication via st.login() (Google sign-in on Community Cloud)
2. Manual username entry for local development or when OIDC is not configured
"""

import logging
import json
import streamlit as st
from dataclasses import dataclass
from hashlib import sha256
from typing import Optional
from pathlib import Path
import datetime as dt
import secrets as _secrets

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


@dataclass
class User:
    """Represents a logged-in user."""
    username: str
    display_name: str
    login_time: str
    email: str = ""  # Optional email from OIDC or Cloud auth
    auth_source: str = "manual"  # "oidc", "cloud" (legacy), or "manual"

    def to_dict(self) -> dict:
        return {
            "username": self.username,
            "display_name": self.display_name,
            "login_time": self.login_time,
            "email": self.email,
            "auth_source": self.auth_source,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "User":
        return cls(
            username=d["username"],
            display_name=d["display_name"],
            login_time=d.get("login_time", ""),
            email=d.get("email", ""),
            auth_source=d.get("auth_source", "manual"),
        )


def _oidc_configured() -> bool:
    """Return True if [auth] section in secrets.toml has real OIDC credentials."""
    try:
        auth_cfg = st.secrets.get("auth", {})
        return bool(auth_cfg.get("client_id")) and bool(auth_cfg.get("client_secret"))
    except Exception:
        return False


def _get_oidc_user() -> Optional[User]:
    """If OIDC is configured and user is logged in, return a User from st.user claims."""
    if not _oidc_configured():
        return None
    try:
        if not st.user.is_logged_in:
            logger.info("auth: OIDC configured but st.user.is_logged_in is False")
            return None
        email = st.user.get("email", "")
        name = st.user.get("name", "")
        logger.info("auth: OIDC user detected — email=%r, name=%r", email, name)
        if not email:
            logger.info("auth: OIDC token has no email claim")
            return None
        username, fallback_display = derive_username_from_email(email)
        display_name = name if name else fallback_display
        return User(
            username=username,
            display_name=display_name,
            login_time=dt.datetime.now().isoformat(),
            email=email,
            auth_source="oidc",
        )
    except Exception as exc:
        logger.warning("auth: Exception in _get_oidc_user: %s", exc, exc_info=True)
        return None


def derive_username_from_email(email: str) -> tuple[str, str]:
    """Derive a username and display name from an email address.

    Returns:
        (username, display_name)
    """
    # Extract the part before @
    local_part = email.split("@")[0] if "@" in email else email

    # Clean up for username (lowercase, no special chars)
    username = local_part.lower().replace(".", "_").replace("-", "_")

    # Create a nicer display name (capitalize, replace dots/underscores with spaces)
    display_name = local_part.replace(".", " ").replace("_", " ").title()

    return username, display_name


_SESSION_FILE = Path(__file__).resolve().parent.parent / ".sessions.json"


def _load_sessions() -> dict:
    try:
        return json.loads(_SESSION_FILE.read_text()) if _SESSION_FILE.exists() else {}
    except Exception:
        return {}


def _save_sessions(sessions: dict) -> None:
    try:
        _SESSION_FILE.write_text(json.dumps(sessions))
    except Exception:
        pass


def _create_session_token(user: User) -> str:
    token = _secrets.token_urlsafe(32)
    sessions = _load_sessions()
    sessions[token] = user.to_dict()
    _save_sessions(sessions)
    return token


def _lookup_session_token(token: str) -> Optional[User]:
    sessions = _load_sessions()
    data = sessions.get(token)
    if data:
        return User.from_dict(data)
    return None


def _revoke_session_token(token: str) -> None:
    sessions = _load_sessions()
    sessions.pop(token, None)
    _save_sessions(sessions)


def get_current_user() -> Optional[User]:
    """Get the currently logged-in user from session state.

    On first access, attempts auto-detect via OIDC if configured,
    then falls back to session token in query params.
    """
    user_data = st.session_state.get("current_user")
    if user_data:
        return User.from_dict(user_data)

    oidc_user = _get_oidc_user()
    if oidc_user:
        set_current_user(oidc_user)
        return oidc_user

    token = st.query_params.get("_session")
    if token:
        user = _lookup_session_token(token)
        if user:
            st.session_state["current_user"] = user.to_dict()
            return user
        else:
            del st.query_params["_session"]

    return None


def set_current_user(user: User) -> None:
    """Set the current user in session state and persist a session token."""
    st.session_state["current_user"] = user.to_dict()
    token = _create_session_token(user)
    st.query_params["_session"] = token


def logout_user() -> None:
    """Log out the current user and revoke the session token."""
    token = st.query_params.get("_session")
    if token:
        _revoke_session_token(token)
        del st.query_params["_session"]
    if "current_user" in st.session_state:
        del st.session_state["current_user"]
    if _oidc_configured():
        try:
            st.logout()
        except Exception as exc:
            logger.warning("auth: st.logout() failed: %s", exc)


def is_logged_in() -> bool:
    """Check if a user is currently logged in."""
    return get_current_user() is not None


def get_username() -> str:
    """Get the current username, or 'anonymous' if not logged in."""
    user = get_current_user()
    return user.username if user else "anonymous"


def get_display_name() -> str:
    """Get the current user's display name, or 'Anonymous' if not logged in."""
    user = get_current_user()
    return user.display_name if user else "Anonymous"


def render_login_widget(location: str = "sidebar") -> None:
    """Render a login/logout widget.

    Args:
        location: Where to render - "sidebar" or "main"
    """
    container = st.sidebar if location == "sidebar" else st

    user = get_current_user()

    # Use location in widget keys to avoid duplicates when rendered in multiple places
    key_suffix = f"_{location}"

    if user:
        # User is logged in - show status and logout button
        container.markdown(f"### {user.display_name}")

        # Show auth source indicator
        if user.auth_source in ("oidc", "cloud"):
            container.caption(f"`{user.email}`")
        else:
            container.caption(f"Logged in as `{user.username}`")

        if container.button("Logout", key=f"btn_logout{key_suffix}"):
            logout_user()
            if not _oidc_configured():
                st.rerun()
    else:
        if _oidc_configured():
            # OIDC mode — show Google sign-in button
            container.markdown("### Sign In")
            if container.button("Sign in with Google", key=f"btn_oidc_login{key_suffix}"):
                st.login()
        else:
            # Manual mode — text input form for local development
            container.markdown("### Login")
            container.markdown("**Enter your name:**")

            col1, col2 = container.columns([2, 1])
            with col1:
                manual_name = st.text_input(
                    "Display name",
                    placeholder="Your name...",
                    key=f"login_manual_name{key_suffix}",
                    label_visibility="collapsed"
                )
            with col2:
                if st.button("Login", key=f"btn_login{key_suffix}", use_container_width=True):
                    if manual_name and manual_name.strip():
                        clean_name = manual_name.strip()
                        username = clean_name.lower().replace(" ", "_").replace(".", "_")

                        new_user = User(
                            username=username,
                            display_name=clean_name,
                            login_time=dt.datetime.now().isoformat(),
                            email="",
                            auth_source="manual"
                        )
                        set_current_user(new_user)
                        st.toast(f"Welcome, {clean_name}!")
                        st.rerun()
                    else:
                        st.error("Please enter your name")


def render_login_status_badge() -> None:
    """Render a compact login status badge for page headers."""
    user = get_current_user()
    if user:
        # Different colors for different auth sources
        if user.auth_source in ("oidc", "cloud"):
            bg_color = "#4285f4"  # Google blue
            icon = "🔗"
        else:
            bg_color = "#28a745"  # Green
            icon = "👤"

        st.markdown(
            f'<span style="background: {bg_color}; color: white; padding: 4px 10px; '
            f'border-radius: 12px; font-size: 0.85em;">{icon} {user.display_name}</span>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<span style="background: #6c757d; color: white; padding: 4px 10px; '
            'border-radius: 12px; font-size: 0.85em;">👤 Not logged in</span>',
            unsafe_allow_html=True
        )


def require_login(message: str = "Please log in to use this feature.") -> bool:
    """Check if user is logged in and show warning if not.

    Returns:
        True if logged in, False otherwise.
    """
    if not is_logged_in():
        st.warning(f"{message}")
        render_login_widget(location="main")
        return False
    return True


# ── Editing permissions (password-gated) ──────────────────────


def password_configured() -> bool:
    """Return True if an editing password is set in secrets."""
    try:
        cfg = st.secrets.get("app", {})
        plain = cfg.get("llm_password") or st.secrets.get("llm_password")
        sha = cfg.get("llm_password_sha256") or st.secrets.get("llm_password_sha256")
        return bool(plain or sha)
    except Exception:
        return False


def check_password(pw: str) -> bool:
    """Return True if *pw* matches the plain or SHA-256 password in secrets.

    If no password is configured at all, return True so editing is unlocked.
    """
    try:
        cfg = st.secrets.get("app", {})
        plain = cfg.get("llm_password") or st.secrets.get("llm_password")
        sha_hex = cfg.get("llm_password_sha256") or st.secrets.get("llm_password_sha256")
    except Exception:
        return True
    if plain:
        return pw == str(plain)
    if sha_hex:
        try:
            return sha256(pw.encode("utf-8")).hexdigest() == str(sha_hex)
        except Exception:
            return False
    return True


def editing_enabled() -> bool:
    """Return True if editing is currently allowed.

    Editing is allowed when no password is configured or the user has
    successfully unlocked via session state or a persisted session.
    """
    if not password_configured():
        return True
    if st.session_state.get("edit_unlocked", False):
        return True
    token = st.query_params.get("_session")
    if token:
        sessions = _load_sessions()
        data = sessions.get(token, {})
        if data.get("edit_unlocked"):
            st.session_state["edit_unlocked"] = True
            return True
    return False


def persist_edit_unlocked(unlocked: bool) -> None:
    """Persist edit_unlocked state in the session token."""
    st.session_state["edit_unlocked"] = unlocked
    token = st.query_params.get("_session")
    if token:
        sessions = _load_sessions()
        if token in sessions:
            sessions[token]["edit_unlocked"] = unlocked
            _save_sessions(sessions)
