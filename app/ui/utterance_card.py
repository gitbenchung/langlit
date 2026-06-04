"""Shared utterance card rendering for Questions, Review, and Search pages."""

import streamlit as st


def render_utterance_card(uid: int, surface: str, gloss: str,
                          compact: bool = False) -> None:
    """Render a rich utterance card with UID badge, full surface, and full gloss.

    Uses the same CSS classes as the Search page example-card.
    Set compact=True for a narrower card (e.g. inside expanders).
    """
    id_badge = f"<span class='example-id-badge'>#{uid}</span>"
    card_cls = "example-card example-card-compact" if compact else "example-card"
    st.markdown(
        f"<div class='{card_cls}'>"
        f"<div class='example-badges'>{id_badge}</div>"
        f"<div class='example-surface'>{surface}</div>"
        f"<div class='example-gloss'>'{gloss}'</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
