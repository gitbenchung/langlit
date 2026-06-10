# pages/05_Claims.py
"""
Claims & Evidence Tracking Page

Allows researchers to:
- Create and manage linguistic claims/hypotheses
- Track claim status and revision history
- View linked evidence from the corpus
"""

import streamlit as st
from datetime import datetime

from ui.auth import (
    get_current_user, get_username, get_display_name,
    is_logged_in, render_login_widget, require_login
)
from models.claims import (
    Claim, Evidence, ClaimRevision,
    CLAIM_CATEGORIES, CLAIM_STATUSES
)
from storage import get_claim_store, reload_claim_store, get_question_store
from ui.export_utils import (
    build_claim_latex_document,
    build_multi_claim_latex_document,
    build_pdf_from_latex,
)
from ui.styles import inject_styles

try:
    from config import LINGUISTIC_FONT_FAMILY
except ImportError:
    LINGUISTIC_FONT_FAMILY = "'Charis SIL', 'Doulos SIL', Georgia, serif"

st.set_page_config(page_title="Claims & Evidence", page_icon="📋", layout="wide")


@st.cache_resource
def _load_corpus_for_export():
    """Load corpus data for resolving utterance IGT during export."""
    try:
        from corpus_loader import load_corpus
        corpus = load_corpus()
        return corpus.data if corpus and corpus.data else None
    except Exception:
        return None

# ------------------------------------------------------------------
# CSS STYLES
# ------------------------------------------------------------------

# Optional shared styles
inject_styles("style.css", "style_claims.css")


# ------------------------------------------------------------------
# HELPER FUNCTIONS
# ------------------------------------------------------------------

def format_datetime(iso_str: str) -> str:
    """Format an ISO datetime string for display."""
    if not iso_str:
        return "—"
    try:
        dt_obj = datetime.fromisoformat(iso_str)
        return dt_obj.strftime("%b %d, %Y at %H:%M")
    except (ValueError, TypeError):
        return iso_str


def render_status_badge(status: str) -> str:
    """Render a status badge HTML."""
    status_info = CLAIM_STATUSES.get(status, CLAIM_STATUSES["hypothesis"])
    return f'<span class="status-badge status-{status}">{status_info["icon"]} {status_info["name"]}</span>'


def render_category_badge(category: str) -> str:
    """Render a category badge HTML."""
    cat_info = CLAIM_CATEGORIES.get(category, CLAIM_CATEGORIES["other"])
    return f'<span class="category-badge" style="background: {cat_info["color"]}20; color: {cat_info["color"]};">{cat_info["icon"]} {cat_info["name"]}</span>'


def render_claim_card(claim: Claim, show_details_button: bool = True) -> None:
    """Render a claim as a card."""
    # Determine border color based on status
    status_colors = {
        "hypothesis": "#3498db",
        "investigating": "#f39c12",
        "supported": "#2ecc71",
        "refuted": "#e74c3c",
        "revised": "#9b59b6",
        "archived": "#95a5a6",
    }
    border_color = status_colors.get(claim.status, "#3498db")
    
    st.markdown(f"""
    <div class="claim-card" style="border-left-color: {border_color};">
        <div style="display: flex; justify-content: space-between; align-items: flex-start;">
            <div>
                <div class="claim-title">{claim.title}</div>
                <div style="margin-bottom: 8px;">
                    {render_category_badge(claim.category)}
                    {render_status_badge(claim.status)}
                </div>
            </div>
            <div style="text-align: right;">
                <span style="font-size: 0.8em; color: #999;">ID: {claim.id}</span>
            </div>
        </div>
        <div class="claim-description">{claim.description[:200]}{'...' if len(claim.description) > 200 else ''}</div>
        <div class="claim-meta">
            <span>📎 {len(claim.evidence)} evidence</span> · 
            <span>✅ {claim.supporting_evidence_count} supporting</span> · 
            <span>❌ {claim.contradicting_evidence_count} contradicting</span> · 
            <span>Updated {format_datetime(claim.modified_at)}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    if show_details_button:
        def _go_detail(_cid=claim.id):
            st.session_state["selected_claim_id"] = _cid
            st.session_state["claims_view"] = "detail"
        st.button("View Details", key=f"view_{claim.id}",
                  on_click=_go_detail, use_container_width=True)


def render_evidence_card(evidence: Evidence, show_remove: bool = False, claim_id: str = None) -> None:
    """Render an evidence item as a card."""
    type_class = f"evidence-{evidence.evidence_type}"
    type_icons = {"supports": "✅", "contradicts": "❌", "neutral": "➖"}
    type_icon = type_icons.get(evidence.evidence_type, "➖")
    
    col1, col2 = st.columns([6, 1])
    
    with col1:
        st.markdown(f"""
        <div class="evidence-card {type_class}">
            <div style="font-weight: 600; margin-bottom: 4px;">
                {type_icon} {evidence.evidence_type.capitalize()} Evidence
                <span style="color: #999; font-weight: normal; font-size: 0.85em;">
                    (Utterance #{evidence.utterance_id})
                </span>
            </div>
            <div style="font-family: {LINGUISTIC_FONT_FAMILY}; font-size: 1.1em; margin: 8px 0;">
                {evidence.surface_preview}
            </div>
            <div style="font-style: italic; color: #555; margin-bottom: 8px;">
                "{evidence.gloss_preview}"
            </div>
            <div style="color: #666; font-size: 0.9em;">
                💬 {evidence.note}
            </div>
            <div style="color: #999; font-size: 0.8em; margin-top: 6px;">
                Added by {evidence.added_by} on {format_datetime(evidence.added_at)}
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        if show_remove and claim_id:
            if st.button("🗑️", key=f"remove_evidence_{evidence.id}", help="Remove this evidence"):
                store = get_claim_store()
                claim = store.get_claim(claim_id)
                if claim:
                    claim.remove_evidence(evidence.id)
                    store.update_claim(claim)
                    st.toast("Evidence removed")
                    st.rerun()


# ------------------------------------------------------------------
# VIEW: CLAIMS LIST
# ------------------------------------------------------------------

def render_claims_list_view():
    """Render the main claims list view."""
    store = get_claim_store()
    
    st.title("📋 Claims & Evidence")
    st.caption("Track linguistic hypotheses and link corpus examples as evidence")
    
    # Statistics row
    stats = store.get_statistics()
    cols = st.columns(4)
    with cols[0]:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-number">{stats['total_claims']}</div>
            <div class="stat-label">Total Claims</div>
        </div>
        """, unsafe_allow_html=True)
    with cols[1]:
        st.markdown(f"""
        <div class="stat-box" style="background: linear-gradient(135deg, #2ecc71 0%, #27ae60 100%);">
            <div class="stat-number">{stats['supporting_evidence']}</div>
            <div class="stat-label">Supporting Evidence</div>
        </div>
        """, unsafe_allow_html=True)
    with cols[2]:
        st.markdown(f"""
        <div class="stat-box" style="background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%);">
            <div class="stat-number">{stats['contradicting_evidence']}</div>
            <div class="stat-label">Contradicting Evidence</div>
        </div>
        """, unsafe_allow_html=True)
    with cols[3]:
        st.markdown(f"""
        <div class="stat-box" style="background: linear-gradient(135deg, #f39c12 0%, #d68910 100%);">
            <div class="stat-number">{stats.get('by_status', {}).get('investigating', 0)}</div>
            <div class="stat-label">Under Investigation</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Action buttons
    col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
    with col1:
        if st.button("➕ New Claim", type="primary", use_container_width=True):
            if not is_logged_in():
                st.warning("Please log in to create claims")
            else:
                st.session_state["claims_view"] = "create"
                st.rerun()
    with col2:
        if st.button("🔄 Refresh", use_container_width=True):
            from storage import reload_claim_store
            reload_claim_store()
            st.rerun()
    with col4:
        export_mode = st.toggle("📤 Export Mode", key="claims_export_mode")

    if not export_mode:
        st.session_state.pop("selected_claims_for_export", None)
    else:
        if "selected_claims_for_export" not in st.session_state:
            st.session_state["selected_claims_for_export"] = set()
    
    # Filters
    st.markdown("### Filter Claims")
    filter_cols = st.columns(3)
    
    with filter_cols[0]:
        category_options = ["All Categories"] + list(CLAIM_CATEGORIES.keys())
        selected_category = st.selectbox(
            "Category",
            options=category_options,
            format_func=lambda x: CLAIM_CATEGORIES[x]["name"] if x in CLAIM_CATEGORIES else x,
            key="claims_filter_category",
        )
    
    with filter_cols[1]:
        status_options = ["All Statuses"] + list(CLAIM_STATUSES.keys())
        selected_status = st.selectbox(
            "Status",
            options=status_options,
            format_func=lambda x: CLAIM_STATUSES[x]["name"] if x in CLAIM_STATUSES else x,
            key="claims_filter_status",
        )
    
    with filter_cols[2]:
        search_query = st.text_input("🔍 Search", placeholder="Search claims...",
                                     key="claims_filter_search")
    
    # Get claims based on filters
    if search_query:
        claims = store.search_claims(search_query)
    else:
        claims = store.get_all_claims()
    
    if selected_category != "All Categories":
        claims = [c for c in claims if c.category == selected_category]
    
    if selected_status != "All Statuses":
        claims = [c for c in claims if c.status == selected_status]
    
    # Display claims
    st.markdown(f"### Claims ({len(claims)})")

    if not claims:
        st.info("No claims found. Create your first claim to get started!")
    else:
        # Export controls when in export mode
        if export_mode:
            selected_ids = st.session_state.get("selected_claims_for_export", set())

            bar_cols = st.columns([1, 1, 1, 2])
            with bar_cols[0]:
                st.markdown(f"**{len(selected_ids)} selected**")
            with bar_cols[1]:
                if st.button("Select All", key="select_all_claims", use_container_width=True):
                    st.session_state["selected_claims_for_export"] = {c.id for c in claims}
                    st.rerun()
            with bar_cols[2]:
                if st.button("Clear Selection", key="clear_selection", use_container_width=True):
                    st.session_state["selected_claims_for_export"] = set()
                    st.rerun()

            if selected_ids:
                selected_claims = [c for c in claims if c.id in selected_ids]
                if selected_claims:
                    corpus_data = _load_corpus_for_export()
                    latex_src = build_multi_claim_latex_document(selected_claims, corpus_data=corpus_data)

                    dl_cols = st.columns(2)
                    with dl_cols[0]:
                        st.download_button(
                            f"⬇️ Download {len(selected_claims)} Claim(s) (LaTeX)",
                            data=latex_src.encode("utf-8"),
                            file_name="claims_export.tex",
                            mime="text/x-tex",
                            use_container_width=True,
                        )
                    with dl_cols[1]:
                        pdf_bytes = build_pdf_from_latex(latex_src)
                        if pdf_bytes:
                            st.download_button(
                                f"⬇️ Download {len(selected_claims)} Claim(s) (PDF)",
                                data=pdf_bytes,
                                file_name="claims_export.pdf",
                                mime="application/pdf",
                                use_container_width=True,
                            )
                        else:
                            st.button("📄 PDF (unavailable)", disabled=True,
                                      use_container_width=True,
                                      help="pdflatex not found on this system")

            st.markdown("---")

        for claim in claims:
            if export_mode:
                col_check, col_card = st.columns([0.05, 0.95])
                with col_check:
                    checked = st.checkbox(
                        "",
                        key=f"select_claim_{claim.id}",
                        value=claim.id in st.session_state.get("selected_claims_for_export", set()),
                    )
                    if checked:
                        st.session_state.setdefault("selected_claims_for_export", set()).add(claim.id)
                    else:
                        st.session_state.setdefault("selected_claims_for_export", set()).discard(claim.id)
                with col_card:
                    render_claim_card(claim)
            else:
                render_claim_card(claim)


# ------------------------------------------------------------------
# VIEW: CREATE CLAIM
# ------------------------------------------------------------------

def render_create_claim_view():
    """Render the create new claim form."""
    st.title("➕ Create New Claim")
    
    if not require_login("You must be logged in to create claims."):
        return
    
    # Back button
    if st.button("← Back to Claims"):
        st.session_state["claims_view"] = "list"
        st.rerun()
    
    st.markdown("---")
    
    with st.form("create_claim_form"):
        title = st.text_input("Title *", placeholder="e.g., Vowel harmony applies across morpheme boundaries")
        
        description = st.text_area(
            "Description *",
            placeholder="Describe your hypothesis in detail. What patterns have you observed? What do you expect to find?",
            height=150
        )
        
        col1, col2 = st.columns(2)
        
        with col1:
            category = st.selectbox(
                "Category *",
                options=list(CLAIM_CATEGORIES.keys()),
                format_func=lambda x: f"{CLAIM_CATEGORIES[x]['icon']} {CLAIM_CATEGORIES[x]['name']}"
            )
        
        with col2:
            status = st.selectbox(
                "Initial Status",
                options=list(CLAIM_STATUSES.keys()),
                format_func=lambda x: f"{CLAIM_STATUSES[x]['icon']} {CLAIM_STATUSES[x]['name']}",
                index=0  # Default to "hypothesis"
            )
        
        # Subcategory - show existing ones or allow new
        store = get_claim_store()
        existing_subcats = store.get_subcategories(category)
        
        subcategory_option = st.radio(
            "Subcategory",
            options=["Choose existing", "Create new"],
            horizontal=True
        )
        
        # Always render both widgets so the form works correctly
        # (form widgets don't trigger a rerun on change)
        existing_subcat = st.selectbox(
            "Select subcategory",
            options=existing_subcats if existing_subcats else ["(none)"],
            disabled=(not existing_subcats),
        )
        new_subcat = st.text_input("New subcategory", placeholder="e.g., Vowel alternations")
        
        tags_input = st.text_input("Tags (comma-separated)", placeholder="e.g., vowel, harmony, morphophonology")
        
        notes = st.text_area("Additional Notes", placeholder="Any additional observations or context...", height=100)
        
        submitted = st.form_submit_button("Create Claim", type="primary", use_container_width=True)
        
        if submitted:
            if not title or not description:
                st.error("Please fill in the required fields (Title and Description)")
            else:
                # Pick subcategory based on radio selection
                if subcategory_option == "Create new" or not existing_subcats:
                    subcategory = new_subcat.strip()
                else:
                    subcategory = existing_subcat if existing_subcat != "(none)" else ""
                
                # Parse tags
                tags = [t.strip() for t in tags_input.split(",") if t.strip()] if tags_input else []
                
                # Create claim
                claim = Claim.create(
                    title=title,
                    description=description,
                    category=category,
                    subcategory=subcategory or "",
                    status=status,
                    created_by=get_username(),
                    tags=tags,
                    notes=notes
                )
                
                store.add_claim(claim)
                st.success(f"Claim created successfully! (ID: {claim.id})")
                st.session_state["selected_claim_id"] = claim.id
                st.session_state["claims_view"] = "detail"
                st.rerun()


# ------------------------------------------------------------------
# VIEW: CLAIM DETAIL
# ------------------------------------------------------------------

def render_claim_detail_view():
    """Render the detailed view of a single claim."""
    claim_id = st.session_state.get("selected_claim_id")
    
    if not claim_id:
        st.session_state["claims_view"] = "list"
        st.rerun()
        return
    
    store = get_claim_store()
    claim = store.get_claim(claim_id)
    
    if not claim:
        st.error(f"Claim not found: {claim_id}")
        if st.button("Back to Claims"):
            st.session_state["claims_view"] = "list"
            st.rerun()
        return
    
    # Header with back button
    col1, col2 = st.columns([1, 3])
    with col1:
        if st.button("← Back"):
            st.session_state["claims_view"] = "list"
            st.rerun()
    
    # Title and badges — escape tildes so they aren't rendered as strikethrough
    _safe_title = claim.title.replace("~", r"\~")
    st.markdown(f"# {_safe_title}")
    st.markdown(f"{render_category_badge(claim.category)} {render_status_badge(claim.status)}", unsafe_allow_html=True)
    
    if claim.subcategory:
        st.caption(f"Subcategory: {claim.subcategory}")
    
    if claim.tags:
        tags_html = " ".join([f'<span style="background: #e0e0e0; padding: 2px 8px; border-radius: 12px; font-size: 0.8em; margin-right: 4px;">#{tag}</span>' for tag in claim.tags])
        st.markdown(tags_html, unsafe_allow_html=True)

    try:
        qstore = get_question_store()
        origin_qs = qstore.get_questions_for_claim(claim.id)
        if origin_qs:
            q = origin_qs[0]
            st.info(f"Originated from Question: **{q.title}** (ID: {q.id})")
    except Exception:
        pass

    st.markdown("---")

    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📝 Details", "📎 Evidence", "📜 History", "✏️ Edit", "📤 Export"])
    
    with tab1:
        st.markdown("### Description")
        st.markdown(claim.description)
        
        if claim.notes:
            st.markdown("### Notes")
            st.markdown(claim.notes)
        
        st.markdown("### Metadata")
        meta_cols = st.columns(2)
        with meta_cols[0]:
            st.markdown(f"**Created by:** {claim.created_by}")
            st.markdown(f"**Created at:** {format_datetime(claim.created_at)}")
        with meta_cols[1]:
            st.markdown(f"**Last modified by:** {claim.modified_by}")
            st.markdown(f"**Last modified at:** {format_datetime(claim.modified_at)}")
    
    with tab2:
        st.markdown(f"### Evidence ({len(claim.evidence)})")
        
        # Evidence summary
        ev_cols = st.columns(3)
        with ev_cols[0]:
            st.metric("Supporting", claim.supporting_evidence_count, delta=None)
        with ev_cols[1]:
            st.metric("Contradicting", claim.contradicting_evidence_count, delta=None)
        with ev_cols[2]:
            st.metric("Neutral", claim.neutral_evidence_count, delta=None)
        
        st.markdown("---")
        
        if not claim.evidence:
            st.info("No evidence linked yet. Use the Search or Discovery page to find examples and link them to this claim.")
        else:
            st.info("Use the Search or Discovery page to find examples and link them to this claim.")
            for evidence in claim.evidence:
                render_evidence_card(evidence, show_remove=is_logged_in(), claim_id=claim.id)
    
    with tab3:
        st.markdown("### Revision History")
        
        if not claim.revisions:
            st.info("No revisions yet. The claim will be saved when edited.")
        else:
            for rev in reversed(claim.revisions):
                st.markdown(f"""
                <div class="revision-item">
                    <strong>{format_datetime(rev.timestamp)}</strong> by {rev.modified_by}<br/>
                    <em>{rev.change_summary}</em><br/>
                    <span style="color: #666;">Status: {rev.status} | Category: {rev.category}</span>
                </div>
                """, unsafe_allow_html=True)
    
    with tab4:
        if not require_login("You must be logged in to edit claims."):
            return
        
        st.markdown("### Edit Claim")
        
        with st.form("edit_claim_form"):
            new_title = st.text_input("Title", value=claim.title)
            new_description = st.text_area("Description", value=claim.description, height=150)
            
            col1, col2 = st.columns(2)
            with col1:
                new_category = st.selectbox(
                    "Category",
                    options=list(CLAIM_CATEGORIES.keys()),
                    format_func=lambda x: f"{CLAIM_CATEGORIES[x]['icon']} {CLAIM_CATEGORIES[x]['name']}",
                    index=list(CLAIM_CATEGORIES.keys()).index(claim.category)
                )
            with col2:
                new_status = st.selectbox(
                    "Status",
                    options=list(CLAIM_STATUSES.keys()),
                    format_func=lambda x: f"{CLAIM_STATUSES[x]['icon']} {CLAIM_STATUSES[x]['name']}",
                    index=list(CLAIM_STATUSES.keys()).index(claim.status)
                )
            
            new_subcategory = st.text_input("Subcategory", value=claim.subcategory)
            new_tags = st.text_input("Tags (comma-separated)", value=", ".join(claim.tags))
            new_notes = st.text_area("Notes", value=claim.notes, height=100)
            
            change_summary = st.text_input("Change summary *", placeholder="Briefly describe what you changed")
            
            submitted = st.form_submit_button("Save Changes", type="primary", use_container_width=True)
            
            if submitted:
                if not change_summary:
                    st.error("Please provide a change summary")
                else:
                    new_tags_list = [t.strip() for t in new_tags.split(",") if t.strip()]
                    
                    claim.update(
                        modified_by=get_username(),
                        change_summary=change_summary,
                        title=new_title,
                        description=new_description,
                        category=new_category,
                        subcategory=new_subcategory,
                        status=new_status,
                        tags=new_tags_list,
                        notes=new_notes
                    )
                    
                    store.update_claim(claim)
                    st.success("Claim updated successfully!")
                    st.rerun()
        
        st.markdown("---")
        
        # Delete claim
        st.markdown("### Danger Zone")
        with st.expander("🗑️ Delete Claim", expanded=False):
            st.warning("This action cannot be undone!")
            if st.button("Delete this claim permanently", type="secondary"):
                store.delete_claim(claim.id)
                st.session_state["claims_view"] = "list"
                st.toast("Claim deleted")
                st.rerun()

    with tab5:
        st.markdown("### Export Claim")
        st.caption("Download this claim with all evidence as LaTeX or PDF")

        corpus_data = _load_corpus_for_export()

        if corpus_data is None:
            st.warning("Corpus data not available. Evidence will export with cached previews only (no full IGT).")

        latex_src = build_claim_latex_document(claim, corpus_data=corpus_data)

        safe_title = "".join(
            c if c.isalnum() or c in " _-" else "_" for c in claim.title[:30]
        ).strip().replace(" ", "_")

        col_tex, col_pdf = st.columns(2)

        with col_tex:
            st.download_button(
                "⬇️ Download LaTeX (.tex)",
                data=latex_src.encode("utf-8"),
                file_name=f"claim_{claim.id}_{safe_title}.tex",
                mime="text/x-tex",
                use_container_width=True,
            )

        with col_pdf:
            pdf_bytes = build_pdf_from_latex(latex_src)
            if pdf_bytes:
                st.download_button(
                    "⬇️ Download PDF",
                    data=pdf_bytes,
                    file_name=f"claim_{claim.id}_{safe_title}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            else:
                st.button("📄 PDF (unavailable)", disabled=True, use_container_width=True,
                          help="pdflatex not found on this system")

        with st.expander("Preview LaTeX source", expanded=False):
            st.code(latex_src, language="latex")


# ------------------------------------------------------------------
# MAIN APP
# ------------------------------------------------------------------

def render_storage_controls():
    """Render storage status and save/load controls in sidebar."""
    store = get_claim_store()
    storage_status = store.get_storage_status()
    
    st.markdown("### 💾 Storage")
    
    # Show current storage location indicator
    if storage_status["last_saved_to"] == "gdrive":
        st.success(f"☁️ Last saved to Google Drive")
    elif storage_status["last_saved_to"] == "local":
        st.info(f"💻 Last saved locally")
    else:
        st.caption("Not yet saved this session")
    
    if storage_status["last_saved_at"]:
        st.caption(f"🕐 {storage_status['last_saved_at']}")
    
    # Local save
    if st.button("💻 Save Locally", use_container_width=True, key="claims_save_local"):
        if store._save():
            st.toast("✅ Saved locally")
            st.rerun()
        else:
            st.error("Failed to save locally")
    
    # Google Drive controls
    if storage_status["gdrive_available"]:
        col1, col2 = st.columns(2)
        with col1:
            if st.button("☁️ Save to Drive", use_container_width=True, key="claims_save_gdrive"):
                success, msg = store.save_to_gdrive()
                if success:
                    st.toast(f"✅ {msg}")
                    st.rerun()
                else:
                    st.error(msg)
        with col2:
            if st.button("⬇️ Load from Drive", use_container_width=True, key="claims_load_gdrive"):
                success, msg = store.load_from_gdrive()
                if success:
                    st.toast(f"✅ {msg}")
                    st.rerun()
                else:
                    st.error(msg)
    else:
        st.caption("☁️ Google Drive not configured")
    
    # Show file location
    with st.expander("📁 Storage Details", expanded=False):
        st.caption(f"**Local file:** `{storage_status['local_file']}`")
        st.caption(f"**Exists:** {'Yes' if storage_status['local_exists'] else 'No'}")
        st.caption(f"**GDrive:** {'Available' if storage_status['gdrive_available'] else 'Not configured'}")


def main():
    # Sidebar
    with st.sidebar:
        render_login_widget("sidebar_claims")
        
        st.markdown("---")
        
        # Storage controls
        render_storage_controls()
        
        st.markdown("---")
        st.markdown("### 📊 Quick Stats")
        store = get_claim_store()
        stats = store.get_statistics()
        st.metric("Total Claims", stats["total_claims"])
        st.metric("Total Evidence", stats["total_evidence"])
    
    # Initialize view state
    if "claims_view" not in st.session_state:
        st.session_state["claims_view"] = "list"
    
    # Route to appropriate view
    view = st.session_state["claims_view"]
    
    if view == "list":
        render_claims_list_view()
    elif view == "create":
        render_create_claim_view()
    elif view == "detail":
        render_claim_detail_view()
    else:
        st.session_state["claims_view"] = "list"
        st.rerun()


if __name__ == "__main__":
    main()
else:
    main()
