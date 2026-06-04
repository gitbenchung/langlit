"""Shared UI helpers for sidebar patterns across pages."""

import streamlit as st

try:
    from config import LANGUAGE_NAME
except ImportError:
    LANGUAGE_NAME = "Unknown Language"


# ------------------------------------------------------------------
# Role-based tips
# ------------------------------------------------------------------

_ROLE_TIPS = {
    "search": {
        "linguist": """\
### 📝 Annotator Tips

**Finding examples to annotate:**
- Use **Morphology** tab to find utterances with specific morphemes
- Use **Tags** tab to filter by grammatical categories
- Use **"Match All"** mode to find co-occurrences

**Workflow tips:**
- ⭐ Bookmark interesting examples for later review
- Use **Quick Search** for fast text lookups
- Click **📖 Open** to jump directly to Discovery

**Quality control:**
- Search for specific morphemes to verify consistent annotation
- Check the "matched morphs" expander to verify what was found""",
        "learner": """\
### 📚 Learner Tips

**Finding examples:**
- Use **Gloss Search** to find words by meaning (Spanish)
- Use **Semantic Search** to find similar concepts
- **Quick Search** is great for finding specific words

**Study techniques:**
- ⭐ Bookmark examples you want to study
- Download CSV files to create flashcards
- Look at the analysis line to understand word structure

**Understanding patterns:**
- Use **Token** search to find grammatical patterns like `[NM]`, `[PL]`
- Use **"Match All"** to find words with multiple features""",
        "teacher": """\
### 👩\u200d🏫 Teacher Tips

**Preparing lessons:**
- Use **Tags** to find examples of specific grammar points
- Use **Gloss Search** to find thematic vocabulary
- ⭐ Bookmark good examples for your lesson

**Export options:**
- **Download CSV** for spreadsheet/handout creation
- Copy examples using the code blocks
- Use **Bookmark All** to save result sets

**Example selection:**
- Filter by complexity using morpheme count
- Use **Semantic Search** to find related vocabulary
- Check gold annotations for accuracy""",
    },
    "analyzer": {
        "linguist": f"""\
### 📝 Annotator Tips

**Workflow:**
1. Enter text → Click **Analyze**
2. Review analyses for each span
3. Click **Set gold** for correct analysis
4. Export IGT with **Download LaTeX/PDF**

**Pro tips:**
- Use preprocessing toggles to control normalization
- Mark gold interpretations to build IGT lines
- Enable AI translation for quick drafts""",
        "learner": f"""\
### 📚 Learner Tips

**Getting started:**
- Type any {LANGUAGE_NAME} phrase to see its structure
- Look at the morpheme breakdown to understand word parts
- Use the meaning line to understand each morpheme

**Study tips:**
- Try different forms of the same word
- Compare analyses across similar phrases
- Use AI translation to check your understanding""",
        "teacher": """\
### 👩\u200d🏫 Teacher Tips

**Creating materials:**
- Enter example sentences for lessons
- Export IGT as PDF for handouts
- Add translations for student exercises

**Features:**
- Download LaTeX for custom formatting
- Use AI translation for quick glosses
- Build vocabulary examples on-the-fly""",
    },
    "wordbuilder": {
        "linguist": """\
**For Linguists:**
- Use the **Before/After root** toggle to build complex morphological forms
- Check **Verb Inflection filters** when building verbs to narrow options
- The tag line shows the morphological structure
- Export forms for documentation""",
        "learner": """\
**For Learners:**
- Start with **Matrix verb** or **Noun** templates
- Search for a root by its English meaning
- Follow the step-by-step prompts
- The gloss shows what your word means
- Try building common words first!""",
        "teacher": """\
**For Teachers:**
- Build example words for lessons
- Use templates to quickly create paradigms
- Copy the word + gloss for worksheets
- Build minimal pairs by changing one morpheme
- Export multiple forms for conjugation tables""",
    },
}


def render_role_tips(page: str, *, key_prefix: str | None = None) -> str:
    """Render the 'I am a...' radio and role-specific tips.

    Call this inside a ``with st.sidebar:`` or ``with st.expander(...):``.

    Parameters
    ----------
    page : str
        One of ``"search"``, ``"analyzer"``, ``"wordbuilder"``.
    key_prefix : str, optional
        Override for the Streamlit widget key.  Defaults to ``{page}_user_role``.

    Returns
    -------
    str
        The selected role label (e.g. ``"Linguist/Annotator"``).
    """
    radio_key = key_prefix or f"{page}_user_role"

    role = st.radio(
        "I am a...",
        ["Linguist/Annotator", "Language Learner", "Teacher"],
        key=radio_key,
        horizontal=False,
        label_visibility="collapsed",
    )

    tips = _ROLE_TIPS.get(page, _ROLE_TIPS["analyzer"])

    if role == "Linguist/Annotator":
        st.info(tips["linguist"])
    elif role == "Language Learner":
        st.success(tips["learner"])
    else:
        st.warning(tips["teacher"])

    return role
