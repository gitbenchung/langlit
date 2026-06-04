"""
Shared OpenAI/LLM helper functions for the corpus analysis app.

This module provides:
- OpenAI client initialization
- Prompt template loading
- Common LLM calling patterns for interpretation selection, translation, etc.
"""

from __future__ import annotations  # Enable postponed annotation evaluation

import os
import json
import logging
from pathlib import Path
from typing import Optional, Any, TYPE_CHECKING

# Set up logging for LLM prompts
logging.basicConfig(level=logging.INFO)
llm_logger = logging.getLogger("llm_helpers")
llm_logger.setLevel(logging.DEBUG)

# Create a file handler to log to a file as well
_log_file = Path("llm_prompts.log")
_file_handler = logging.FileHandler(_log_file, mode='a', encoding='utf-8')
_file_handler.setLevel(logging.DEBUG)
_file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
llm_logger.addHandler(_file_handler)

# Optional imports - gracefully handle missing dependencies
try:
    import yaml
except ImportError:
    yaml = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

# Try to import streamlit for secrets access, but don't require it
try:
    import streamlit as st
    _HAS_STREAMLIT = True
except ImportError:
    st = None
    _HAS_STREAMLIT = False

try:
    from config import LANGUAGE_NAME, LANGUAGE_DESCRIPTION, GLOSS_LANGUAGE, get_grammar_inventory_text, get_tags_list
except ImportError:
    LANGUAGE_NAME = "Unknown Language"
    LANGUAGE_DESCRIPTION = ""
    GLOSS_LANGUAGE = "English"
    def get_grammar_inventory_text() -> str:
        return ""
    def get_tags_list() -> str:
        return ""


# ---------- Configuration ----------

DEFAULT_MODEL = "gpt-5.4"
DEFAULT_TRANSLATION_MODEL = "gpt-5.2"
PROMPT_PATH = Path("app/prompt_template.yaml")

# Default prompts for interpretation selection
DEFAULT_INTERPRETATION_SYSTEM = (
    "You are a careful linguistics assistant. Do not output chain-of-thought; "
    "only a brief justification and the chosen index."
)

DEFAULT_INTERPRETATION_USER_TMPL = """\
You are helping choose the best morphological Interpretation for a span in a {language_name} utterance.

Return ONLY JSON with these keys:
- "justification": a brief (<=2 sentences) reason for the choice.
- "chosen_index": integer index of the best interpretation from the provided list.

Context:
Utterance gloss (Spanish): {gloss}

Possible tags:
Here are the possible tags that you may see in the interpretations:
{tags_list}

Interpretations (JSON array — glosses only, no surface forms):
{interpretations_json}
"""


# ---------- Client Management ----------

def get_openai_api_key() -> Optional[str]:
    """
    Get OpenAI API key from Streamlit secrets or environment.
    
    Priority:
    1. st.secrets["openai"]["api_key"]
    2. OPENAI_API_KEY environment variable
    
    Returns:
        API key string or None if not found
    """
    key = None
    
    # Try Streamlit secrets first
    if _HAS_STREAMLIT and st is not None:
        try:
            key = st.secrets["openai"]["api_key"]
        except Exception:
            pass
    
    # Fall back to environment variable
    if not key:
        key = os.getenv("OPENAI_API_KEY")
    
    return key


def get_openai_client():
    """
    Get an initialized OpenAI client.
    
    Returns:
        OpenAI client instance or None if unavailable
    """
    if OpenAI is None:
        return None
    
    key = get_openai_api_key()
    if not key:
        return None
    
    return OpenAI(api_key=key)


def is_openai_available() -> bool:
    """Check if OpenAI is available and configured."""
    return get_openai_client() is not None


# ---------- Prompt Loading ----------

def load_prompt_parts(
    prompt_path: Path = PROMPT_PATH,
    default_system: str = DEFAULT_INTERPRETATION_SYSTEM,
    default_user: str = DEFAULT_INTERPRETATION_USER_TMPL,
) -> tuple[str, str]:
    """
    Load system and user prompt templates from a YAML file.
    
    Expected YAML format:
        system: <string>
        user: <string with {placeholders}>
    
    Args:
        prompt_path: Path to YAML file
        default_system: Default system prompt if file not found
        default_user: Default user prompt if file not found
    
    Returns:
        Tuple of (system_prompt, user_template)
    """
    system = default_system
    user_tmpl = default_user
    
    if yaml and prompt_path.exists():
        try:
            data = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                system = data.get("system", system) or system
                user_tmpl = data.get("user", user_tmpl) or user_tmpl
        except Exception:
            pass
    
    return system, user_tmpl


def load_tags_list() -> str:
    """Return the tag definitions extracted from the language pack's lexc.

    Delegates to ``config.get_tags_list()`` which parses the
    ``Multichar_Symbols`` section of the *_down* ``.lexc`` file.
    """
    return get_tags_list()


def get_recent_llm_logs(n_lines: int = 100) -> str:
    """Get the most recent lines from the LLM log file."""
    try:
        if _log_file.exists():
            lines = _log_file.read_text(encoding="utf-8").splitlines()
            return "\n".join(lines[-n_lines:])
    except Exception:
        pass
    return "(No logs available)"


def clear_llm_logs() -> None:
    """Clear the LLM log file."""
    try:
        if _log_file.exists():
            _log_file.write_text("", encoding="utf-8")
            llm_logger.info("Log file cleared")
    except Exception:
        pass


# ---------- LLM Calling Utilities ----------

def call_openai_chat(
    messages: list[dict],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.1,
    response_format: Optional[dict] = None,
    client=None,
    reasoning_effort: str | None = None,
) -> Optional[str]:
    """
    Make a chat completion call to OpenAI.
    
    When *reasoning_effort* is set (e.g. "low", "medium", "high") the
    Responses API is used instead of Chat Completions, which enables
    built-in chain-of-thought reasoning on supported models.
    
    Args:
        messages: List of message dicts with 'role' and 'content'
        model: Model name to use
        temperature: Sampling temperature
        response_format: Optional response format (e.g., {"type": "json_object"})
        client: Optional pre-initialized client
        reasoning_effort: Optional reasoning effort level for Responses API
    
    Returns:
        Response content string or None on failure
    """
    if client is None:
        client = get_openai_client()
    
    if client is None:
        return None
    
    # Log the prompt being sent
    llm_logger.info("=" * 60)
    llm_logger.info(f"LLM CALL - Model: {model}, Temp: {temperature}")
    llm_logger.info("=" * 60)
    for msg in messages:
        role = msg.get('role', 'unknown')
        content = msg.get('content', '')
        llm_logger.info(f"[{role.upper()}]")
        llm_logger.info(content)
        llm_logger.info("-" * 40)
    
    try:
        # ── Responses API path (reasoning models) ──
        if reasoning_effort:
            # Convert messages: "system" → "developer" for Responses API
            api_input = []
            for msg in messages:
                role = msg["role"]
                if role == "system":
                    role = "developer"
                api_input.append({"role": role, "content": msg["content"]})

            resp_kwargs: dict = {
                "model": model,
                "input": api_input,
            }
            # Reasoning summary only for gpt-* models
            if model.startswith("gpt"):
                resp_kwargs["reasoning"] = {"effort": reasoning_effort, "summary": "auto"}
            else:
                resp_kwargs["reasoning"] = {"effort": reasoning_effort}

            if response_format:
                resp_kwargs["text"] = {"format": response_format}
            # Note: temperature is not supported by Responses API

            resp = client.responses.create(**resp_kwargs)
            response_content = resp.output_text

        # ── Chat Completions API path (default) ──
        else:
            kwargs = {
                "model": model,
                "temperature": temperature,
                "messages": messages,
            }
            if response_format:
                kwargs["response_format"] = response_format

            resp = client.chat.completions.create(**kwargs)
            response_content = resp.choices[0].message.content
        
        # Log the response
        llm_logger.info("[RESPONSE]")
        llm_logger.info(response_content)
        llm_logger.info("=" * 60 + "\n")
        
        return response_content
    except Exception as e:
        llm_logger.error(f"OpenAI call failed: {e}")
        if _HAS_STREAMLIT and st is not None:
            st.error(f"OpenAI call failed: {e}")
        else:
            print(f"OpenAI call failed: {e}")
        return None


def call_openai_json(
    messages: list[dict],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.1,
    client=None,
    reasoning_effort: str | None = None,
) -> Optional[dict]:
    """
    Make a chat completion call expecting JSON response.
    
    Returns:
        Parsed JSON dict or None on failure
    """
    content = call_openai_chat(
        messages=messages,
        model=model,
        temperature=temperature,
        response_format={"type": "json_object"},
        client=client,
        reasoning_effort=reasoning_effort,
    )
    
    if content is None:
        return None
    
    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        if _HAS_STREAMLIT and st is not None:
            st.error(f"Failed to parse JSON response: {e}")
        return None


# ---------- Application-Specific Functions ----------

def format_interps_for_llm(analysis) -> list[dict]:
    """
    Format analysis annotations for LLM input.
    
    Args:
        analysis: Analysis object with annotations
    
    Returns:
        List of dicts with index, morphologics, and meaning
    """
    rows = []
    for i, ann in enumerate(getattr(analysis, "annotations", []) or []):
        interp = getattr(ann, "interpretation", None)
        if not interp:
            continue
        rows.append({
            "index": i,
            "meaning": getattr(interp, "meaning", ""),
        })
    return rows


def call_openai_choose_interpretation(
    gloss: str,
    interps: list[dict],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.1,
) -> Optional[dict]:
    """
    Ask the LLM to pick the best morphological interpretation.
    
    Args:
        gloss: Spanish gloss of the utterance
        interps: List of interpretation dicts from format_interps_for_llm
        model: Model to use
        temperature: Sampling temperature
    
    Returns:
        Dict with 'justification' and 'chosen_index', or None on failure
    """
    client = get_openai_client()
    if not client:
        if _HAS_STREAMLIT and st is not None:
            st.error(
                "OpenAI client unavailable. Install `openai` and set API key in "
                ".streamlit/secrets.toml (openai.api_key) or OPENAI_API_KEY env."
            )
        return None
    
    system, user_tmpl = load_prompt_parts()
    tags_list = load_tags_list()
    
    user_msg = user_tmpl.format(
        gloss=gloss,
        interpretations_json=json.dumps(interps, ensure_ascii=False, indent=2),
        tags_list=tags_list,
        language_name=LANGUAGE_NAME,
    )
    
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_msg},
    ]
    
    return call_openai_json(messages, model=model, temperature=temperature, client=client)


def generate_ai_translation(
    meaning_line: str,
    target_lang: str = "Spanish",
    model: str = DEFAULT_TRANSLATION_MODEL,
) -> Optional[str]:
    """
    Generate a natural language translation from IGT meaning line.
    
    Args:
        meaning_line: The morphological gloss/meaning line
        target_lang: Target language for translation
        model: Model to use
    
    Returns:
        Translation string or None on failure
    """
    client = get_openai_client()
    if not client:
        return None
    
    system_prompt = f"""You are an expert linguist translating from {LANGUAGE_NAME} ({LANGUAGE_DESCRIPTION}) to {target_lang}.
Given the morphological breakdown of a phrase, provide a natural, idiomatic translation.
Return ONLY the translation, no explanations."""

    user_prompt = f"""Translate this {LANGUAGE_NAME} phrase to {target_lang}:
Gloss/Meaning: {meaning_line}

Provide a natural {target_lang} translation:"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    
    return call_openai_chat(messages, model=model, temperature=0.7, client=client)


def generate_wordbuilder_gloss(
    igt: str,
    model: str = DEFAULT_TRANSLATION_MODEL,
    tag_glosses: Optional[dict[str, str]] = None,
) -> Optional[dict]:
    """
    Generate English and Spanish glosses for a word built in the Wordbuilder.
    
    Args:
        igt: The IGT (interlinear glossed text) representation
        model: Model to use
        tag_glosses: Optional dict mapping bracketed tags to their glosses/descriptions
    
    Returns:
        Dict with 'en_gloss' and 'es_gloss', or None on failure
    """
    # Build tag context if glosses are provided
    tag_context = ""
    if tag_glosses:
        # Extract all bracketed tokens from the IGT
        import re
        tags_in_igt = re.findall(r'\[[^\]]+\]', igt)
        tag_definitions = []
        seen = set()
        for tag in tags_in_igt:
            if tag not in seen and tag in tag_glosses:
                tag_definitions.append(f"  {tag}: {tag_glosses[tag]}")
                seen.add(tag)
        if tag_definitions:
            tag_context = "\n\nTag definitions (from grammar):\n" + "\n".join(tag_definitions)
    
    user_tmpl = """\
You are helping choose the best translation (gloss) for an IGT.

Return ONLY JSON with these keys:
- "en_gloss": an English gloss / translation given the IGT
- "es_gloss": a Spanish gloss / translation given the IGT

Context:
IGT: {igt}{tag_context}
"""
    
    system = "You are an expert morphologist and English-Spanish translator."
    user_msg = user_tmpl.format(igt=igt, tag_context=tag_context)
    
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_msg},
    ]
    
    return call_openai_json(messages, model=model, temperature=1.0)


# ---------- Auto Word Builder Functions ----------

def select_word_type_for_phrase(
    target_phrase: str,
    available_types: list[str],
    model: str = DEFAULT_TRANSLATION_MODEL,
) -> Optional[dict]:
    """
    Select the best word type (Matrix verb, Non-matrix verb, Noun, Determiner)
    for translating a target phrase.
    
    Args:
        target_phrase: The phrase the user wants to translate (English or Spanish)
        available_types: List of available word type options
        model: Model to use
    
    Returns:
        Dict with 'chosen_type' and 'justification', or None on failure
    """
    client = get_openai_client()
    if not client:
        return None
    
    system = f"""You are an expert morphologist helping to build words in {LANGUAGE_NAME}.
Given a phrase to translate, select the most appropriate word type to start building.
Return ONLY valid JSON."""

    user_msg = f"""The user wants to translate this phrase into {LANGUAGE_NAME}:
"{target_phrase}"

Available word types to choose from:
{json.dumps(available_types, indent=2)}

Select the most appropriate word type for this phrase.

Return JSON with:
- "chosen_type": the exact string from the available types list
- "justification": a brief explanation (1-2 sentences)
"""

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_msg},
    ]
    
    return call_openai_json(messages, model=model, temperature=0.3)


def select_root_for_phrase(
    target_phrase: str,
    available_roots: list[dict],
    current_tags: str,
    model: str = DEFAULT_TRANSLATION_MODEL,
) -> Optional[dict]:
    """
    Select the best root from available options for translating a target phrase.
    
    Args:
        target_phrase: The phrase the user wants to translate
        available_roots: List of dicts with 'index', 'gloss', and optionally 'form'
        current_tags: Current morphological tags already selected
        model: Model to use
    
    Returns:
        Dict with 'chosen_index' and 'justification', or None on failure
    """
    client = get_openai_client()
    if not client:
        return None
    
    system = f"""You are an expert morphologist helping to build words in {LANGUAGE_NAME}.
Given a phrase to translate and available root options (with their glosses/meanings),
select the most semantically appropriate root.
Return ONLY valid JSON."""

    user_msg = f"""The user wants to translate this phrase into {LANGUAGE_NAME}:
"{target_phrase}"

Current morphological structure so far: {current_tags if current_tags else "(none yet)"}

Available roots to choose from (by gloss/meaning - DO NOT consider surface forms):
{json.dumps(available_roots, indent=2, ensure_ascii=False)}

Select the root whose meaning best matches the target phrase.

Return JSON with:
- "chosen_index": the integer index of the best root
- "justification": a brief explanation (1-2 sentences)
"""

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_msg},
    ]
    
    return call_openai_json(messages, model=model, temperature=0.3)


def select_morpheme_for_phrase(
    target_phrase: str,
    available_morphemes: list[dict],
    current_tags: str,
    current_gloss: str,
    position: str,
    tag_glosses: Optional[dict[str, str]] = None,
    model: str = DEFAULT_TRANSLATION_MODEL,
) -> Optional[dict]:
    """
    Select the best morpheme from available options to continue building toward target phrase.
    
    Args:
        target_phrase: The phrase the user wants to translate
        available_morphemes: List of dicts with 'index', 'tags', 'gloss', 'is_end'
        current_tags: Current morphological tags in the word so far
        current_gloss: Current English gloss of the word so far
        position: "before" or "after" the root
        tag_glosses: Optional dict mapping tags to their meanings
        model: Model to use
    
    Returns:
        Dict with 'chosen_index', 'justification', and 'is_complete', or None on failure
    """
    client = get_openai_client()
    if not client:
        return None
    
    # Build tag context
    tag_context = ""
    if tag_glosses:
        tag_definitions = []
        for morph in available_morphemes:
            for tag in (morph.get("tags") or []):
                if tag in tag_glosses and tag not in [t.split(":")[0] for t in tag_definitions]:
                    tag_definitions.append(f"  {tag}: {tag_glosses[tag]}")
        if tag_definitions:
            tag_context = "\n\nTag definitions (from grammar):\n" + "\n".join(tag_definitions)
    
    # Add list position as "id" if not already present, for clarity
    morphemes_with_id = []
    for i, m in enumerate(available_morphemes):
        m_copy = dict(m)
        m_copy["id"] = i  # Use list position as the ID to return
        morphemes_with_id.append(m_copy)
    
    # Load grammatical inventory from language pack
    grammar_inventory = get_grammar_inventory_text()

    system = f"""You are an expert morphologist helping to build words in {LANGUAGE_NAME}.
Given a phrase to translate and available morpheme options (with their grammatical meanings),
select the most appropriate morpheme to add to the word being built.
Return ONLY valid JSON.

{grammar_inventory}

IMPORTANT: 
- Focus on grammatical meaning, not surface forms
- Consider what grammatical features are still needed to express the target phrase
- Morphemes marked with is_end=true will complete the word
- Return the "id" field of the chosen morpheme as "chosen_index"
- ONLY return -1 if there are truly no morphemes needed - this is rare!
- For prefixes: verbs typically REQUIRE subject markers (1st, 2nd, 3rd person)
- Look for person/number agreement morphemes that match the subject in the phrase
- CHECK THE SEMANTIC TRIGGERS above against the target phrase!"""

    # Different guidance for before vs after root
    if position == "before":
        position_guidance = f"""
CRITICAL for PREFIX selection:
- {LANGUAGE_NAME} verbs require subject (and often object) agreement prefixes
- Look for morphemes indicating person (1st 'I/we', 2nd 'you', 3rd 'he/she/they')
- If the phrase has a subject like 'I', 'we', 'you', 'they', etc., find the matching marker
- Person markers are essential - a verb without them is incomplete
- ALWAYS select a morpheme if the subject person is not yet marked in the word
- Even if no morpheme seems perfect, you MUST choose one - the word building process
  requires navigating through the available options to eventually reach the correct form
- Returning -1 for prefixes is almost NEVER correct - verbs need agreement markers!
- If you see morphemes with lexicon names like "TransitiveMainIndicative" or similar,
  these are likely the grammatical agreement markers you need"""
    else:
        position_guidance = """
For SUFFIX selection:
- FIRST: Check the target phrase against the SEMANTIC TRIGGERS above
- Add morphemes that express tense, aspect, mood, or other grammatical features
- "many times/often/repeatedly" → MUST find [Iter] Iterative morpheme if available!
- "not/don't" → MUST find [Neg] Negative morpheme if available!
- Only select an ending morpheme (is_end=true) if ALL needed features are expressed
- If the phrase has aspect/mood/tense markers not yet in the word, keep building!"""

    user_msg = f"""The user wants to translate this phrase into {LANGUAGE_NAME}:
"{target_phrase}"

STEP 1 - ANALYZE the target phrase for grammatical features needed:
Think about: What is the subject? (I/we/you/they/he/she) What tense? What aspect (repeated action? ongoing?)
What mood (statement? question? command?)? Is it negative? Causative?

Current word structure:
- Tags already present: {current_tags if current_tags else "(root only - no affixes yet)"}
- Current meaning: {current_gloss if current_gloss else "(base verb meaning only)"}

STEP 2 - Identify what features are STILL MISSING from the current word.

You are adding a morpheme {position} the root.
{position_guidance}

Available morphemes to choose from (use the "id" field to identify your choice):
{json.dumps(morphemes_with_id, indent=2, ensure_ascii=False)}
{tag_context}

STEP 3 - Select the morpheme that adds a needed grammatical feature.
You MUST select a morpheme unless there are truly zero options.
Look for tags like [Iter] for "many times", [Neg] for "not", [Dub] for "maybe", etc.

Return JSON with:
- "features_needed": list of grammatical features the phrase requires (e.g., ["S.1Sg", "Iter", "Ind"])
- "features_present": which of those are already in the word
- "features_missing": which still need to be added
- "chosen_index": the "id" value of the morpheme that adds a missing feature (ONLY -1 if truly zero morphemes available)
- "justification": a brief explanation (1-2 sentences)
- "is_complete": true ONLY if ALL needed features are expressed, false otherwise
"""

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_msg},
    ]
    
    return call_openai_json(messages, model=model, temperature=0.3)


def select_verb_inflection_for_phrase(
    target_phrase: str,
    available_inflections: list[str],
    model: str = DEFAULT_TRANSLATION_MODEL,
    descriptions: dict[str, str] | None = None,
) -> Optional[dict]:
    """
    Select the appropriate verb inflection type for a target phrase.
    
    Args:
        target_phrase: The phrase the user wants to translate
        available_inflections: List of available inflection types
        model: Model to use
        descriptions: Optional mapping of inflection labels to human-readable
            descriptions.  If not provided the inflection name is used as-is.
    
    Returns:
        Dict with 'chosen_inflection' and 'justification', or None on failure
    """
    client = get_openai_client()
    if not client:
        return None
    
    system = f"""You are an expert morphologist helping to build verbs in {LANGUAGE_NAME}.
Given a phrase to translate, determine the appropriate verb inflection type.
Consider: Is the verb transitive or intransitive? Is it a question about the past? 
Is it irrealis/hypothetical? Is it reflexive? Is it a command (imperative)?
Return ONLY valid JSON."""

    inflection_descriptions = descriptions or {}
    
    inflection_info = [{"type": inf, "meaning": inflection_descriptions.get(inf, inf)} 
                       for inf in available_inflections]

    user_msg = f"""The user wants to translate this phrase into {LANGUAGE_NAME}:
"{target_phrase}"

Available verb inflection types:
{json.dumps(inflection_info, indent=2, ensure_ascii=False)}

Which inflection type best matches the grammatical structure of the target phrase?

Return JSON with:
- "chosen_inflection": the exact inflection type string
- "justification": a brief explanation (1-2 sentences)
"""

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_msg},
    ]
    
    return call_openai_json(messages, model=model, temperature=0.3)


def select_flag_answer_for_phrase(
    target_phrase: str,
    question_prompt: str,
    available_answers: list[dict],
    model: str = DEFAULT_TRANSLATION_MODEL,
) -> Optional[dict]:
    """
    Select the best answer to a flag/constraint question for a target phrase.
    
    Args:
        target_phrase: The phrase the user wants to translate
        question_prompt: The question being asked (e.g., "Add some information that will affect...")
        available_answers: List of dicts with 'answer' (label) and 'meaning' (explanation)
        model: Model to use
    
    Returns:
        Dict with 'chosen_answer' and 'justification', or None on failure
    """
    client = get_openai_client()
    if not client:
        return None
    
    system = f"""You are an expert morphologist helping to build words in {LANGUAGE_NAME}.
You need to answer a grammatical constraint question to continue building a word.
Return ONLY valid JSON."""

    user_msg = f"""The user wants to translate this phrase into {LANGUAGE_NAME}:
"{target_phrase}"

The word builder is asking this question:
"{question_prompt}"

Available answers:
{json.dumps(available_answers, indent=2, ensure_ascii=False)}

Choose the answer that best matches the grammatical structure of the target phrase.

Return JSON with:
- "chosen_answer": the exact answer label string
- "justification": a brief explanation (1-2 sentences)
"""

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_msg},
    ]
    
    return call_openai_json(messages, model=model, temperature=0.3)


def select_plural_infix_for_phrase(
    target_phrase: str,
    stem: str,
    available_infixes: list[dict],
    model: str = DEFAULT_TRANSLATION_MODEL,
) -> Optional[dict]:
    """
    Select the appropriate plural infix for a target phrase.
    
    Args:
        target_phrase: The phrase the user wants to translate
        stem: The current stem where the infix will be inserted
        available_infixes: List of dicts with 'infix' (the form) and 'label' (display name)
        model: Model to use
    
    Returns:
        Dict with 'chosen_infix', 'justification', and 'needs_plural' (bool), or None on failure
    """
    client = get_openai_client()
    if not client:
        return None
    
    system = f"""You are an expert morphologist helping to build words in {LANGUAGE_NAME}.
The word being built contains a plural marker. You need to determine if the phrase requires plural marking
and which plural infix form to use based on phonological environment.
Return ONLY valid JSON."""

    user_msg = f"""The user wants to translate this phrase into {LANGUAGE_NAME}:
"{target_phrase}"

The word being built has a plural morpheme slot.

Available plural infix options:
{json.dumps(available_infixes, indent=2, ensure_ascii=False)}

First, determine if the target phrase requires plural marking (multiple entities/subjects).
Then, if plural is needed, choose the most appropriate infix.

Note on phonological rules:
- Vowel-starting infixes (ak, ok, atz) typically go after consonants
- Consonant-starting infixes (ka, ke, wa, wak) typically go after vowels

Return JSON with:
- "needs_plural": true if the phrase requires plural marking, false otherwise
- "chosen_infix": the infix value (e.g., "ak", "ka") or "" if no plural needed
- "justification": a brief explanation (1-2 sentences)
"""

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_msg},
    ]
    
    return call_openai_json(messages, model=model, temperature=0.3)


def select_plural_position_for_phrase(
    target_phrase: str,
    stem: str,
    infix: str,
    available_positions: list[dict],
    model: str = DEFAULT_TRANSLATION_MODEL,
) -> Optional[dict]:
    """
    Select the best position for plural infix insertion.
    
    Args:
        target_phrase: The phrase the user wants to translate
        stem: The current stem where the infix will be inserted
        infix: The chosen plural infix
        available_positions: List of dicts with 'position', 'before', 'after', 'result_word'
        model: Model to use
    
    Returns:
        Dict with 'chosen_position' (int) and 'justification', or None on failure
    """
    client = get_openai_client()
    if not client:
        return None
    
    system = f"""You are an expert morphologist helping to build words in {LANGUAGE_NAME}.
You need to select where to insert a plural infix within the word stem.
Return ONLY valid JSON."""

    # Strip surface forms from available_positions before sending to LLM
    sanitized_positions = [
        {"position": p["position"], "description": f"after character {p['position']}"}
        for p in available_positions
    ]

    user_msg = f"""The user wants to translate this phrase into {LANGUAGE_NAME}:
"{target_phrase}"

A plural infix needs to be inserted into the stem.

Available insertion positions:
{json.dumps(sanitized_positions, indent=2)}

Choose the best position for the plural infix.
(Generally, the first valid position is preferred unless there's a specific reason for another.)

Return JSON with:
- "chosen_position": the integer position value
- "justification": a brief explanation (1-2 sentences)
"""

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_msg},
    ]
    
    return call_openai_json(messages, model=model, temperature=0.3)


# ---------- Response Parsing Utilities ----------

def coerce_index(x: Any) -> Optional[int]:
    """
    Coerce a value to an integer index.
    
    Handles int, string digits, etc.
    """
    if isinstance(x, int):
        return x
    if isinstance(x, str) and x.strip().isdigit():
        return int(x.strip())
    return None


def guess_index_from_payload(result: dict, interps: list[dict]) -> Optional[int]:
    """
    Extract a usable index from an LLM response.
    
    Tries multiple strategies:
    1. Direct 'chosen_index' key
    2. Other common key names
    3. Matching by meaning/morphologics content
    
    Args:
        result: LLM response dict
        interps: Original interpretations list
    
    Returns:
        Integer index or None
    """
    # 1) Direct chosen_index
    idx = coerce_index(result.get("chosen_index"))
    if idx is not None:
        return idx
    
    # 2) Other common keys
    for k in ("index", "chosen", "choice", "selected_index"):
        idx = coerce_index(result.get(k))
        if idx is not None:
            return idx
    
    # 3) Match by content
    r_mean = (result.get("meaning") or "").strip().lower()
    if r_mean:
        for item in interps:
            if item.get("meaning", "").strip().lower() == r_mean:
                return int(item["index"])
    
    return None


# ---------- Stanza-Level Candidate Selection ----------

STANZA_CANDIDATE_SYSTEM = (
    "You are an expert linguist specializing in {language_name}. "
    "You will be given a translation and a set of morphological analyses for a sentence. "
    "For each analysis, choose the single best interpretation that is most consistent "
    "with the translation. Return ONLY valid JSON — no commentary outside the JSON object."
)

STANZA_CANDIDATE_USER_TMPL = """\
Below is a sentence in {language_name} with its translation and all morphological analyses.
Each analysis covers a span of the sentence and has numbered candidate interpretations.

Your task: for EACH analysis, pick the interpretation index that best fits the translation.
Each interpretation is shown as its gloss (meaning) only — no surface forms are provided.

Return JSON with exactly this structure:
{{
  "choices": [
    {{"analysis_id": <int>, "chosen_index": <int>, "justification": "<1-2 sentences>"}},
    ...
  ]
}}

Translation ({gloss_language}): {gloss}

{tags_section}

Analyses:
{analyses_block}
"""


def _build_analyses_block(analyses_data: list[dict]) -> str:
    """Build a human-readable text block describing all analyses and interpretations."""
    parts = []
    for ad in analyses_data:
        header = f"Analysis {ad['analysis_id']}:"
        interps_lines = []
        for interp in ad["interpretations"]:
            interps_lines.append(
                f"  [{interp['index']}] {interp['meaning']}"
            )
        parts.append(header + "\n" + "\n".join(interps_lines))
    return "\n\n".join(parts)


def format_stanza_for_llm(stanza) -> list[dict]:
    """
    Build the analyses_data list for a whole stanza.

    Returns a list of dicts, one per analysis:
        [{"analysis_id": int, "interpretations": [{"index": int, "meaning": str}, ...]}]
    """
    analyses_data = []
    for idx, analysis in enumerate(getattr(stanza, "analyses", []) or []):
        interps = format_interps_for_llm(analysis)
        if not interps:
            continue
        analyses_data.append({
            "analysis_id": idx,
            "interpretations": interps,
        })
    return analyses_data


def call_openai_choose_stanza_candidates(
    gloss: str,
    analyses_data: list[dict],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.1,
    gloss_language: str | None = None,
    reasoning_effort: str | None = None,
) -> Optional[dict]:
    """
    Ask the LLM to choose the best interpretation for every analysis in a stanza.

    The model never sees the surface text — only the translation (gloss) and
    the morphological interpretations.

    Args:
        gloss: Human translation of the sentence (e.g. Spanish gloss).
        analyses_data: Output of ``format_stanza_for_llm``.
        model: OpenAI model name.
        temperature: Sampling temperature.
        gloss_language: Display name for the gloss language (default from config).

    Returns:
        Dict with ``"choices"`` list, each containing ``analysis_id``,
        ``chosen_index``, and ``justification``; or *None* on failure.
    """
    if not analyses_data:
        return None

    client = get_openai_client()
    if not client:
        if _HAS_STREAMLIT and st is not None:
            st.error(
                "OpenAI client unavailable. Install `openai` and set API key in "
                ".streamlit/secrets.toml (openai.api_key) or OPENAI_API_KEY env."
            )
        return None

    gl = gloss_language or GLOSS_LANGUAGE
    tags_list = load_tags_list()
    tags_section = (
        f"Possible morphological tags:\n{tags_list}" if tags_list else ""
    )

    system = STANZA_CANDIDATE_SYSTEM.format(language_name=LANGUAGE_NAME)
    user = STANZA_CANDIDATE_USER_TMPL.format(
        language_name=LANGUAGE_NAME,
        gloss_language=gl,
        gloss=gloss,
        tags_section=tags_section,
        analyses_block=_build_analyses_block(analyses_data),
    )

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    return call_openai_json(messages, model=model, temperature=temperature,
                            client=client, reasoning_effort=reasoning_effort)
