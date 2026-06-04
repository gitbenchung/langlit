"""
MCP Server for Corpus Investigation.

Provides tools for an AI agent to search the corpus, create collections,
post findings, and resolve questions into claims.

Usage:
    python -m mcp_server.corpus_server

Environment variables:
    QUESTION_ID     - The question being investigated
    CORPUS_DB_PATH  - Path to the SQLite database
"""

import asyncio
import json
import os
import re
import sys
import random
import dataclasses
import logging
from pathlib import Path

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

# Ensure app directory is on sys.path
_APP_DIR = str(Path(__file__).resolve().parent.parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from storage.sqlite_backend import (
    SqliteCorpusStore, SqliteClaimStore, SqliteQuestionStore, SqliteReviewStore,
    SqliteCorpusReviewStore,
)
from engine.search import (
    SearchQuery, MorphSlot, SearchResult,
    execute_query, build_morph_index, build_tag_index, build_token_index,
)
from models.questions import Question, SearchCollection, Comment
from models.claims import Claim, Evidence
from models.review import ProposedChange
from models.corpus_review import ChangeSession, CorpusChange

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Server setup
# ------------------------------------------------------------------

server = Server("corpus-investigator")

# Resolved at startup
_corpus_store = None
_question_store = None
_claim_store = None
_review_store = None
_corpus_review_store = None
_corpus_data = None
_morph_index = None
_morph_display = None
_tag_index_all = None
_tag_index_by_cat = None
_question_id = None
_grammar_reference: dict = {}
_language_identity: dict = {}
_question_context: dict = {}
_fst_available: bool = False
_wb_instance = None
_lexc_path: Path | None = None
_xfscript_path: Path | None = None


def _init_stores():
    global _corpus_store, _question_store, _claim_store, _review_store, _corpus_review_store
    global _corpus_data, _morph_index, _morph_display
    global _tag_index_all, _tag_index_by_cat, _question_id
    global _grammar_reference, _language_identity, _question_context

    db_path = os.environ.get("CORPUS_DB_PATH")
    if not db_path:
        raise RuntimeError("CORPUS_DB_PATH environment variable is required")

    _question_id = os.environ.get("QUESTION_ID")

    _corpus_store = SqliteCorpusStore(db_path=db_path)
    _question_store = SqliteQuestionStore(db_path=db_path)
    _claim_store = SqliteClaimStore(db_path=db_path)
    _review_store = SqliteReviewStore(db_path=db_path)
    _corpus_review_store = SqliteCorpusReviewStore(db_path=db_path)

    _corpus_data = _corpus_store.load()
    logger.info("Loaded %d utterances", len(_corpus_data))

    _morph_index, _morph_display, _ = build_morph_index(_corpus_data)
    _tag_index_all, _tag_index_by_cat, _, _ = build_tag_index(_corpus_data)
    logger.info("Built search indexes")

    # Load language context from LANGUAGE_PACK env var
    lang_pack = os.environ.get("LANGUAGE_PACK", "")
    if lang_pack:
        try:
            import yaml
        except ImportError:
            logger.warning("PyYAML not installed; cannot load language context")
            yaml = None
        if yaml:
            lp = Path(lang_pack)
            gr_path = lp / "grammar_reference.yaml"
            if gr_path.exists():
                with open(gr_path, "r", encoding="utf-8") as f:
                    _grammar_reference = yaml.safe_load(f) or {}
                logger.info("Loaded grammar reference from %s", gr_path)
            lang_path = lp / "language.yaml"
            if lang_path.exists():
                with open(lang_path, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f) or {}
                _language_identity = {
                    "name": cfg.get("language_name", ""),
                    "iso": cfg.get("language_iso", ""),
                    "description": cfg.get("language_description", ""),
                    "gloss_language": cfg.get("gloss_language", ""),
                }
                logger.info("Loaded language identity: %s", _language_identity.get("name"))

    # Load per-question context
    if _question_id:
        q = _question_store.get_question(_question_id)
        if q:
            _question_context = {
                "brief": q.context_brief,
                "investigation_scope": q.investigation_scope,
                "question_type": q.question_type,
            }

    # Initialize FST engine and WordBuilder from language pack paths
    global _fst_available, _wb_instance, _lexc_path, _xfscript_path
    if lang_pack and yaml:
        lp = Path(lang_pack)
        cfg_data = {}
        lang_yaml = lp / "language.yaml"
        if lang_yaml.exists():
            with open(lang_yaml, "r", encoding="utf-8") as f:
                cfg_data = yaml.safe_load(f) or {}

        fst_rel = cfg_data.get("fst_script", "")
        lexc_rel = cfg_data.get("lexc_grammar", "")

        if fst_rel:
            _xfscript_path = lp / fst_rel
        if lexc_rel:
            _lexc_path = lp / lexc_rel

        # Add language pack to sys.path for phonology imports
        lp_str = str(lp)
        if lp_str not in sys.path:
            sys.path.insert(0, lp_str)

        if _xfscript_path and _xfscript_path.exists():
            try:
                from engine.fst.engine import get_fst_engine
                eng = get_fst_engine(_xfscript_path)
                if eng is not None:
                    _fst_available = True
                    logger.info("FST engine initialized from %s", _xfscript_path.name)
            except Exception as e:
                logger.warning("FST engine init failed: %s", e)

        if _lexc_path and _lexc_path.exists():
            try:
                from wordbuilder.core import WordBuilder
                _wb_instance = WordBuilder(_lexc_path)
                logger.info("WordBuilder initialized from %s", _lexc_path.name)
            except Exception as e:
                logger.warning("WordBuilder init failed: %s", e)


def _get_question_id(args: dict) -> str:
    qid = args.get("question_id") or _question_id
    if not qid:
        raise ValueError(
            "No question_id provided and QUESTION_ID env var not set"
        )
    return qid


# ------------------------------------------------------------------
# Tool definitions
# ------------------------------------------------------------------

TOOLS = [
    Tool(
        name="search_corpus",
        description=(
            "Search the corpus for utterances matching text, morpheme, "
            "or tag constraints. Returns matching utterances with surface "
            "form and gloss. Use include_igt=true to also return the full "
            "interlinear glossed text (IGT) morphological analysis for each "
            "utterance — this shows morpheme boundaries, glosses, grammatical "
            "tags, and annotation status (gold/candidate/unannotated) for "
            "each analysis and interpretation."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "text_pattern": {
                    "type": "string",
                    "description": "Text to search for in surface/gloss fields",
                },
                "text_fields": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["surface", "gloss", "note"]},
                    "description": "Which fields to search (default: surface, gloss)",
                },
                "text_mode": {
                    "type": "string",
                    "enum": ["contains", "regex"],
                    "description": "Search mode (default: contains)",
                },
                "morph_patterns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Morpheme patterns to search for (each is a constraint)",
                },
                "morph_ordering": {
                    "type": "string",
                    "enum": ["unordered", "relative", "adjacent"],
                    "description": "How morpheme constraints relate positionally",
                },
                "include_tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Tags that must be present",
                },
                "exclude_tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Tags that must not be present",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum results to return (default: 50)",
                },
                "include_igt": {
                    "type": "boolean",
                    "description": (
                        "If true, include the full IGT (interlinear glossed "
                        "text) morphological analysis for each result. Shows "
                        "morpheme segmentation, glosses, and grammatical tags "
                        "(e.g. [O.S.3] for 3rd-person subject agreement). "
                        "Default: false."
                    ),
                },
            },
        },
    ),
    Tool(
        name="get_utterance",
        description=(
            "Get a specific utterance with its full analysis breakdown. "
            "Each analysis shows its annotation status (gold/candidate/"
            "declined/unannotated) and each interpretation shows whether "
            "it is gold, candidate, or unmarked. Also returns coverage "
            "info: which tokens are uncovered (no analysis) and which "
            "analyses lack a gold or candidate interpretation."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "utterance_id": {
                    "type": "integer",
                    "description": "The utterance index in the corpus",
                },
            },
            "required": ["utterance_id"],
        },
    ),
    Tool(
        name="get_question",
        description="Get the current question with all collections and comments.",
        inputSchema={
            "type": "object",
            "properties": {
                "question_id": {
                    "type": "string",
                    "description": "Question ID (defaults to QUESTION_ID env var)",
                },
            },
        },
    ),
    Tool(
        name="list_collections",
        description="List all search collections attached to a question.",
        inputSchema={
            "type": "object",
            "properties": {
                "question_id": {
                    "type": "string",
                    "description": "Question ID (defaults to QUESTION_ID env var)",
                },
            },
        },
    ),
    Tool(
        name="create_collection",
        description=(
            "Execute a search and save the results as a named collection "
            "on the question."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Name for this collection",
                },
                "description": {
                    "type": "string",
                    "description": "What this collection captures",
                },
                "text_pattern": {
                    "type": "string",
                    "description": "Text search pattern",
                },
                "morph_patterns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Morpheme patterns to search",
                },
                "include_tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Tags that must be present",
                },
                "question_id": {
                    "type": "string",
                    "description": "Question ID (defaults to QUESTION_ID env var)",
                },
            },
            "required": ["name", "description"],
        },
    ),
    Tool(
        name="add_comment",
        description="Post a comment to the question's discussion thread.",
        inputSchema={
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "The comment text (markdown supported)",
                },
                "question_id": {
                    "type": "string",
                    "description": "Question ID (defaults to QUESTION_ID env var)",
                },
            },
            "required": ["content"],
        },
    ),
    Tool(
        name="create_claim",
        description="Create a formal linguistic claim from investigation findings.",
        inputSchema={
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "Claim title",
                },
                "description": {
                    "type": "string",
                    "description": "Detailed claim description",
                },
                "category": {
                    "type": "string",
                    "enum": [
                        "phonology", "morphology", "syntax",
                        "semantics", "lexicon", "pragmatics", "other",
                    ],
                    "description": "Linguistic category",
                },
                "status": {
                    "type": "string",
                    "enum": [
                        "hypothesis", "investigating", "supported",
                        "refuted", "revised",
                    ],
                    "description": "Claim status (default: hypothesis)",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Tags for the claim",
                },
                "question_id": {
                    "type": "string",
                    "description": "Link this question as a source (defaults to QUESTION_ID env var)",
                },
                "collection_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Collection IDs to link as sources of evidence",
                },
            },
            "required": ["title", "description", "category"],
        },
    ),
    Tool(
        name="link_evidence",
        description="Link utterances as evidence to a claim.",
        inputSchema={
            "type": "object",
            "properties": {
                "claim_id": {
                    "type": "string",
                    "description": "The claim to link evidence to",
                },
                "utterance_ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Utterance IDs to link",
                },
                "evidence_type": {
                    "type": "string",
                    "enum": ["supports", "contradicts", "neutral"],
                    "description": "How this evidence relates to the claim",
                },
                "note": {
                    "type": "string",
                    "description": "Note explaining the evidence",
                },
            },
            "required": ["claim_id", "utterance_ids", "evidence_type", "note"],
        },
    ),
    Tool(
        name="resolve_question",
        description="Mark a question as resolved, linking it to a claim.",
        inputSchema={
            "type": "object",
            "properties": {
                "claim_id": {
                    "type": "string",
                    "description": "The claim that resolves this question",
                },
                "question_id": {
                    "type": "string",
                    "description": "Question ID (defaults to QUESTION_ID env var)",
                },
            },
            "required": ["claim_id"],
        },
    ),
    Tool(
        name="list_questions",
        description=(
            "List all questions and investigations in the system. Returns "
            "summaries with id, title, status, category, question_type, "
            "and counts. Use this to check whether a related question or "
            "investigation already exists before starting new work."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "description": "Filter by status (e.g. 'open', 'investigating', 'answered', 'resolved_to_claim')",
                },
                "question_type": {
                    "type": "string",
                    "enum": ["question", "investigation"],
                    "description": "Filter by type",
                },
            },
        },
    ),
    Tool(
        name="search_questions",
        description=(
            "Search questions and investigations by keyword. Matches against "
            "title, description, and tags. Use this to find prior work on a "
            "topic before duplicating effort."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search text to match against question titles, descriptions, and tags",
                },
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="list_claims",
        description=(
            "List all formal linguistic claims in the system. Returns "
            "summaries with id, title, category, status, and evidence count. "
            "Use this to check what has already been established before "
            "proposing redundant claims or investigating settled questions."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "enum": [
                        "phonology", "morphology", "syntax",
                        "semantics", "lexicon", "pragmatics", "other",
                    ],
                    "description": "Filter by linguistic category",
                },
                "query": {
                    "type": "string",
                    "description": "Search text to match against claim titles and descriptions",
                },
            },
        },
    ),
    Tool(
        name="get_claim",
        description=(
            "Get a specific claim with its full description, evidence list, "
            "and research trail. Use this to read the details of an existing "
            "claim found via list_claims."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "claim_id": {
                    "type": "string",
                    "description": "The claim ID to retrieve",
                },
            },
            "required": ["claim_id"],
        },
    ),
    Tool(
        name="get_language_context",
        description=(
            "Get the linguistic context for the language under investigation. "
            "Returns the grammar reference (tag categories, glosses, semantic "
            "triggers), language identity, and any per-question context brief. "
            "IMPORTANT: Call this FIRST before analyzing data so you understand "
            "the morphological system, tag inventory, and agreement paradigm."
        ),
        inputSchema={
            "type": "object",
            "properties": {},
        },
    ),
    Tool(
        name="propose_change",
        description=(
            "Propose a change to the morphological analyzer or glossing "
            "system. The change enters a review queue for human approval. "
            "Use this when you identify issues with the FST lexicon, "
            "phonological rules, tag definitions, or corpus segmentation."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "change_type": {
                    "type": "string",
                    "enum": ["lexc_entry", "xfscript_rule", "gloss_tag", "segmentation"],
                    "description": (
                        "Type of change: lexc_entry (morpheme entries in LEXICON blocks), "
                        "xfscript_rule (phonological rules), gloss_tag (tag names/meanings), "
                        "segmentation (morpheme boundary fixes)"
                    ),
                },
                "target_file": {
                    "type": "string",
                    "description": "Relative path within the language pack (e.g. 'fst/grammar.lexc')",
                },
                "target_location": {
                    "type": "string",
                    "description": "LEXICON name, line range, tag name, or rule identifier",
                },
                "current_content": {
                    "type": "string",
                    "description": "What is currently there (empty for additions)",
                },
                "proposed_content": {
                    "type": "string",
                    "description": "What it should be changed to",
                },
                "justification": {
                    "type": "string",
                    "description": "Why this change is needed, with distributional evidence",
                },
                "evidence_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Utterance IDs (as strings) that support this change. Every proposal must link to specific corpus attestations.",
                },
                "collection_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "IDs of SearchCollections (created via create_collection) that contain the evidence for this change. Link the collections you built during your corpus search.",
                },
                "source_utterance_ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Utterance indices that prompted this change. These track provenance — which utterances you were analyzing when you identified the need for this change. Always include the utterance(s) you were examining.",
                },
            },
            "required": ["change_type", "target_file", "proposed_content", "justification", "evidence_ids", "source_utterance_ids"],
        },
    ),
    Tool(
        name="comment_on_change",
        description=(
            "Post an analytical comment on a proposed change in the review "
            "queue. Use this to document your reasoning — morphological "
            "decomposition steps, attestation analysis, why alternatives "
            "were ruled out, or cross-referencing notes. These comments "
            "are visible to the human reviewer alongside the proposal."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "change_id": {
                    "type": "string",
                    "description": "ID of the proposed change to comment on",
                },
                "content": {
                    "type": "string",
                    "description": "The comment text — your analytical reasoning, evidence summary, or notes for the reviewer",
                },
            },
            "required": ["change_id", "content"],
        },
    ),
    Tool(
        name="get_review_queue",
        description=(
            "Get all proposed changes from the review queue, optionally filtered "
            "by status or utterance. Returns full details including reviewer_notes "
            "(human feedback), justification, source_utterance_ids (provenance), "
            "and metadata. Use this at the start of every session to: "
            "(1) learn from rejected changes (read reviewer_notes), "
            "(2) act on approved changes that need execution, "
            "(3) incorporate feedback from commented pending changes. "
            "Filter by utterance_id to check what has already been proposed "
            "for a specific utterance before re-analyzing it."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["pending", "approved", "rejected", "applied", "all"],
                    "description": "Filter by status. Default: 'all'",
                },
                "change_type": {
                    "type": "string",
                    "enum": ["lexc_entry", "xfscript_rule", "gloss_tag", "segmentation"],
                    "description": "Optionally filter by change type",
                },
                "question_id": {
                    "type": "string",
                    "description": "Optionally filter by source question ID",
                },
                "utterance_id": {
                    "type": "integer",
                    "description": "Filter to only show changes linked to this utterance. Use this to check prior work before re-analyzing an utterance.",
                },
            },
        },
    ),
    Tool(
        name="link_question_to_claim",
        description=(
            "Link a question or investigation to a claim as a source. "
            "This creates a bidirectional relationship: the claim records "
            "the question as a source, and the question records the claim "
            "as its resolved claim."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "claim_id": {
                    "type": "string",
                    "description": "The claim to link the question to",
                },
                "question_id": {
                    "type": "string",
                    "description": "The question to link (defaults to QUESTION_ID env var)",
                },
                "resolve": {
                    "type": "boolean",
                    "description": (
                        "If true, also set the question's status to "
                        "'resolved_to_claim'. Default: false."
                    ),
                },
            },
            "required": ["claim_id"],
        },
    ),
    Tool(
        name="link_collection_to_claim",
        description=(
            "Link a search collection to a claim as supporting evidence. "
            "The collection's utterance IDs become associated with the "
            "claim, providing a named body of evidence."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "claim_id": {
                    "type": "string",
                    "description": "The claim to link the collection to",
                },
                "collection_id": {
                    "type": "string",
                    "description": "The collection to link",
                },
                "question_id": {
                    "type": "string",
                    "description": "The question the collection belongs to (defaults to QUESTION_ID env var)",
                },
            },
            "required": ["claim_id", "collection_id"],
        },
    ),
    Tool(
        name="analyze_word",
        description=(
            "Run the FST morphological analyzer on a surface form. Returns "
            "all possible morphological analyses with morpheme segmentation "
            "and glosses. Use this to check how the current FST handles a "
            "given word, diagnose segmentation issues, or verify proposed "
            "lexc changes."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "surface_form": {
                    "type": "string",
                    "description": "The surface form to analyze (e.g. \"japamalkuita\")",
                },
            },
            "required": ["surface_form"],
        },
    ),
    Tool(
        name="generate_word",
        description=(
            "Generate a surface form from a root gloss and FST tags using "
            "the WordBuilder/FST generation engine. Accepts unordered tags "
            "and produces the surface form with morpheme breakdown. Use "
            "this to test whether the FST can produce a specific form, or "
            "to see what a particular tag combination yields."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "root": {
                    "type": "string",
                    "description": (
                        "English gloss of the root (e.g. \"eat\", \"meat\"). "
                        "Must match a lexc entry. Leave empty for "
                        "demonstratives (tags-only forms)."
                    ),
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "FST tags in any order, e.g. [\"[Imp]\", \"[S.2Sg]\", "
                        "\"[Comp]\"]. See get_language_context for the tag "
                        "inventory."
                    ),
                },
            },
            "required": ["tags"],
        },
    ),
    Tool(
        name="generate_paradigm",
        description=(
            "Generate a paradigm table by varying feature combinations "
            "through the FST. Works with verbs, nouns, and demonstratives. "
            "Returns multiple surface forms showing how a root inflects "
            "across different features. Use this to understand inflection "
            "patterns, find gaps, or provide context about the morphological "
            "system."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "root": {
                    "type": "string",
                    "description": (
                        "English gloss of the root (e.g. \"eat\", \"meat\"). "
                        "For demonstrative paradigms, leave empty. "
                        "If omitted for verbs/nouns, a random root is chosen."
                    ),
                },
                "pos": {
                    "type": "string",
                    "enum": ["verb", "noun", "demonstrative"],
                    "description": (
                        "Part of speech. Determines which paradigm dimensions "
                        "are available. Default: verb."
                    ),
                },
                "vary": {
                    "type": "string",
                    "enum": [
                        "subject", "mood", "tense", "aspect",
                        "derivation", "full",
                        "possessor", "number",
                        "deictic", "classifier", "concord",
                    ],
                    "description": (
                        "Which feature dimension to vary. "
                        "Verb: subject, mood, tense, aspect, derivation, full. "
                        "Noun: possessor (genitive prefixes), number (sg/pl). "
                        "Demonstrative: deictic (Prox/Neutr/Dist), "
                        "classifier (AnimSg/AnimPl/InanimPl/Loc), "
                        "concord (object-subject cross-reference suffixes). "
                        "Default: subject for verbs, possessor for nouns, "
                        "deictic for demonstratives."
                    ),
                },
                "base_tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Fixed tags to include in every generated form (e.g. "
                        "[\"[Intr]\", \"[Ind]\", \"[M]\", \"[PRES]\"]). "
                        "Defaults vary by paradigm type."
                    ),
                },
                "max_forms": {
                    "type": "integer",
                    "description": "Maximum forms to generate (default: 12)",
                },
            },
        },
    ),
    Tool(
        name="propose_corpus_changes",
        description=(
            "Propose a batch of corpus annotation changes for human review. "
            "Changes can add new Analyses for token spans, add new "
            "Interpretations to existing Analyses, or mark an interpretation "
            "as a candidate. Gold-labeled interpretations are NEVER modified. "
            "All proposed changes are grouped into a session and sent to the "
            "Review Queue for accept/reject."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "Summary of the session (what the agent investigated and why these changes are proposed)",
                },
                "changes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "utterance_id": {
                                "type": "integer",
                                "description": "Seq-based utterance ID",
                            },
                            "change_kind": {
                                "type": "string",
                                "enum": ["add_analysis", "add_interpretation", "set_candidate"],
                                "description": (
                                    "add_analysis: new span with interpretations. "
                                    "add_interpretation: add interpretation to existing analysis. "
                                    "set_candidate: mark existing interpretation as candidate."
                                ),
                            },
                            "payload": {
                                "type": "object",
                                "description": (
                                    "For add_analysis: {surface, start, end, interpretations: [{morphologics, meaning}]}. "
                                    "For add_interpretation: {analysis_start, analysis_end, morphologics, meaning}. "
                                    "For set_candidate: {analysis_start, analysis_end, morphologics, meaning}."
                                ),
                            },
                            "justification": {
                                "type": "string",
                                "description": "Why this change is proposed (evidence, reasoning)",
                            },
                        },
                        "required": ["utterance_id", "change_kind", "payload", "justification"],
                    },
                    "description": "Array of proposed changes",
                },
            },
            "required": ["description", "changes"],
        },
    ),
    Tool(
        name="get_annotation_gaps",
        description=(
            "Find utterances that need annotation work. Returns utterances "
            "with uncovered token spans (no Analysis), analyses without a "
            "gold or candidate interpretation, or both. Use this to focus "
            "investigation on parts of the corpus that are not yet annotated."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "gap_type": {
                    "type": "string",
                    "enum": ["uncovered", "unannotated", "both"],
                    "description": (
                        "uncovered: tokens with no Analysis at all. "
                        "unannotated: analyses exist but have no gold/candidate. "
                        "both: either condition (default)."
                    ),
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum utterances to return (default: 30)",
                },
                "min_tokens": {
                    "type": "integer",
                    "description": "Only include utterances with at least this many tokens (default: 1)",
                },
                "utterance_ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "If given, only check these utterance IDs. Otherwise scans the full corpus.",
                },
            },
        },
    ),
    Tool(
        name="get_prior_work_for_utterance",
        description=(
            "Check what review items, questions, and investigations already "
            "exist for a given utterance. ALWAYS call this before analyzing "
            "an utterance to avoid re-doing work that has already been done. "
            "Returns proposed changes (with status and reviewer feedback) and "
            "questions/investigations linked to the utterance."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "utterance_id": {
                    "type": "integer",
                    "description": "The utterance index to check for prior work",
                },
            },
            "required": ["utterance_id"],
        },
    ),
    Tool(
        name="analyze_utterance",
        description=(
            "Get a specific utterance with its full analysis breakdown AND "
            "all prior work (review items, questions, investigations) linked "
            "to it. This is the preferred entry point when starting analysis "
            "of an utterance — it combines get_utterance + get_prior_work so "
            "you see both the linguistic data and what has already been done. "
            "Check the prior_work section before proposing new changes."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "utterance_id": {
                    "type": "integer",
                    "description": "The utterance index in the corpus",
                },
            },
            "required": ["utterance_id"],
        },
    ),
    Tool(
        name="analyze_utterance_span",
        description=(
            "Run the FST morphological analyzer on a token span within an "
            "utterance and return the possible interpretations. Use this to "
            "see what the FST produces for a span before proposing it as a "
            "corpus change via propose_corpus_changes. Can optionally "
            "auto-propose the results as pending corpus changes."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "utterance_id": {
                    "type": "integer",
                    "description": "The utterance index in the corpus",
                },
                "start": {
                    "type": "integer",
                    "description": "Start token index (inclusive)",
                },
                "end": {
                    "type": "integer",
                    "description": "End token index (exclusive)",
                },
                "auto_propose": {
                    "type": "boolean",
                    "description": (
                        "If true, automatically create a propose_corpus_changes "
                        "session with the FST results as an add_analysis change. "
                        "Default: false (just return the interpretations)."
                    ),
                },
                "justification": {
                    "type": "string",
                    "description": "Justification if auto_propose is true",
                },
            },
            "required": ["utterance_id", "start", "end"],
        },
    ),
]


# ------------------------------------------------------------------
# Tool handlers
# ------------------------------------------------------------------

@server.list_tools()
async def list_tools():
    return TOOLS


@server.call_tool()
async def call_tool(name: str, arguments: dict):
    try:
        if name == "search_corpus":
            return await _handle_search_corpus(arguments)
        elif name == "get_utterance":
            return await _handle_get_utterance(arguments)
        elif name == "get_question":
            return await _handle_get_question(arguments)
        elif name == "list_collections":
            return await _handle_list_collections(arguments)
        elif name == "create_collection":
            return await _handle_create_collection(arguments)
        elif name == "add_comment":
            return await _handle_add_comment(arguments)
        elif name == "create_claim":
            return await _handle_create_claim(arguments)
        elif name == "link_evidence":
            return await _handle_link_evidence(arguments)
        elif name == "resolve_question":
            return await _handle_resolve_question(arguments)
        elif name == "list_questions":
            return await _handle_list_questions(arguments)
        elif name == "search_questions":
            return await _handle_search_questions(arguments)
        elif name == "list_claims":
            return await _handle_list_claims(arguments)
        elif name == "get_claim":
            return await _handle_get_claim(arguments)
        elif name == "get_language_context":
            return await _handle_get_language_context(arguments)
        elif name == "propose_change":
            return await _handle_propose_change(arguments)
        elif name == "comment_on_change":
            return await _handle_comment_on_change(arguments)
        elif name == "get_review_queue":
            return await _handle_get_review_queue(arguments)
        elif name == "link_question_to_claim":
            return await _handle_link_question_to_claim(arguments)
        elif name == "link_collection_to_claim":
            return await _handle_link_collection_to_claim(arguments)
        elif name == "analyze_word":
            return await _handle_analyze_word(arguments)
        elif name == "generate_word":
            return await _handle_generate_word(arguments)
        elif name == "generate_paradigm":
            return await _handle_generate_paradigm(arguments)
        elif name == "propose_corpus_changes":
            return await _handle_propose_corpus_changes(arguments)
        elif name == "get_annotation_gaps":
            return await _handle_get_annotation_gaps(arguments)
        elif name == "analyze_utterance_span":
            return await _handle_analyze_utterance_span(arguments)
        elif name == "get_prior_work_for_utterance":
            return await _handle_get_prior_work_for_utterance(arguments)
        elif name == "analyze_utterance":
            return await _handle_analyze_utterance(arguments)
        else:
            return [TextContent(type="text", text=f"Unknown tool: {name}")]
    except Exception as e:
        return [TextContent(type="text", text=f"Error: {e}")]


# ------------------------------------------------------------------
# Handler implementations
# ------------------------------------------------------------------

def _build_search_query(args: dict) -> SearchQuery:
    slots = []
    for pattern in args.get("morph_patterns") or []:
        slots.append(MorphSlot(primary=pattern))
    return SearchQuery(
        text_pattern=args.get("text_pattern", ""),
        text_fields=args.get("text_fields", ["surface", "gloss"]),
        text_mode=args.get("text_mode", "contains"),
        morph_slots=slots,
        morph_ordering=args.get("morph_ordering", "unordered"),
        include_tags=args.get("include_tags", []),
        exclude_tags=args.get("exclude_tags", []),
    )


def _ann_status_str(ann) -> str:
    labels = ann.labels or {}
    if labels.get("gold"):
        return "gold"
    if labels.get("candidate"):
        return "candidate"
    return ""


def _analysis_status_str(a) -> str:
    best = ""
    for ann in (a.annotations or []):
        s = _ann_status_str(ann)
        if s == "gold":
            return "gold"
        if s == "candidate":
            best = "candidate"
    if best:
        return best
    md = getattr(a, "metadata", None) or {}
    if md.get("candidate_declined"):
        return "declined"
    return ""


def _coverage_info(utt) -> dict:
    """Compute token coverage and annotation gaps for an utterance."""
    if not hasattr(utt, "stanza") or not utt.stanza:
        return {"token_count": 0, "covered": 0, "coverage": 0.0,
                "uncovered_tokens": [], "unannotated_spans": []}
    surface = utt.stanza.surface or utt.surface or ""
    tokens = surface.split()
    n = len(tokens)
    covered = set()
    unannotated = []
    for a in (utt.stanza.analyses or []):
        for t in range(a.start, a.end):
            covered.add(t)
        status = _analysis_status_str(a)
        if status not in ("gold", "candidate"):
            unannotated.append({
                "start": a.start, "end": a.end,
                "tokens": " ".join(tokens[a.start:a.end]),
                "status": status or "unannotated",
                "interpretation_count": len(list(a.interpretations)),
            })
    uncovered = sorted(set(range(n)) - covered)
    return {
        "token_count": n,
        "covered": len(covered),
        "coverage": round(len(covered) / n, 3) if n else 0.0,
        "uncovered_tokens": [
            {"index": i, "token": tokens[i]} for i in uncovered
        ],
        "unannotated_spans": unannotated,
    }


def _utterance_summary(uid: int, include_igt: bool = False) -> dict:
    if uid >= len(_corpus_data):
        return {"utterance_id": uid, "error": "ID out of range"}
    utt = _corpus_data[uid]
    summary: dict = {
        "utterance_id": uid,
        "surface": getattr(utt, "surface", "") or "",
        "gloss": getattr(utt, "gloss", "") or "",
    }
    if include_igt and hasattr(utt, "stanza") and utt.stanza:
        words = []
        for a in utt.stanza.analyses:
            interps = []
            for ann in (a.annotations or []):
                interps.append({
                    "morphologics": ann.interpretation.morphologics,
                    "meaning": ann.interpretation.meaning,
                    "status": _ann_status_str(ann),
                })
            words.append({
                "surface": a.surface,
                "start": a.start,
                "end": a.end,
                "status": _analysis_status_str(a),
                "interpretations": interps,
            })
        summary["igt"] = words
    return summary


def _utterance_detail(uid: int) -> dict:
    if uid >= len(_corpus_data):
        return {"utterance_id": uid, "error": "ID out of range"}
    utt = _corpus_data[uid]
    analyses = []
    if hasattr(utt, "stanza") and utt.stanza:
        for a in utt.stanza.analyses:
            interps = []
            for ann in (a.annotations or []):
                interps.append({
                    "morphologics": ann.interpretation.morphologics,
                    "meaning": ann.interpretation.meaning,
                    "status": _ann_status_str(ann),
                })
            analyses.append({
                "surface": a.surface,
                "start": a.start,
                "end": a.end,
                "status": _analysis_status_str(a),
                "interpretations": interps,
            })
    cov = _coverage_info(utt)
    return {
        "utterance_id": uid,
        "surface": getattr(utt, "surface", "") or "",
        "gloss": getattr(utt, "gloss", "") or "",
        "stanza_surface": getattr(utt.stanza, "surface", "") if hasattr(utt, "stanza") and utt.stanza else "",
        "analyses": analyses,
        "coverage": cov,
    }


async def _handle_search_corpus(args: dict):
    query = _build_search_query(args)
    max_results = args.get("max_results", 50)
    include_igt = args.get("include_igt", False)

    result = execute_query(
        query, _corpus_data, _morph_index, _tag_index_all, _tag_index_by_cat,
    )

    summaries = [
        _utterance_summary(uid, include_igt=include_igt)
        for uid in result.ids[:max_results]
    ]
    output = {
        "total_matches": len(result.ids),
        "returned": len(summaries),
        "stage_counts": result.stage_counts or {},
        "results": summaries,
    }
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


async def _handle_get_utterance(args: dict):
    uid = args["utterance_id"]
    detail = _utterance_detail(uid)
    return [TextContent(type="text", text=json.dumps(detail, indent=2))]


async def _handle_get_question(args: dict):
    qid = _get_question_id(args)
    question = _question_store.get_question(qid)
    if not question:
        return [TextContent(type="text", text=f"Question not found: {qid}")]
    return [TextContent(type="text", text=json.dumps(question.to_dict(), indent=2))]


async def _handle_list_collections(args: dict):
    qid = _get_question_id(args)
    question = _question_store.get_question(qid)
    if not question:
        return [TextContent(type="text", text=f"Question not found: {qid}")]
    summaries = [
        {
            "id": c.id,
            "name": c.name,
            "description": c.description,
            "result_count": c.result_count,
            "refreshed_at": c.refreshed_at,
        }
        for c in question.collections
    ]
    return [TextContent(type="text", text=json.dumps(summaries, indent=2))]


async def _handle_create_collection(args: dict):
    qid = _get_question_id(args)
    question = _question_store.get_question(qid)
    if not question:
        return [TextContent(type="text", text=f"Question not found: {qid}")]

    query = _build_search_query(args)
    result = execute_query(
        query, _corpus_data, _morph_index, _tag_index_all, _tag_index_by_cat,
    )

    query_json = json.dumps(dataclasses.asdict(query), default=str)
    coll = SearchCollection.create(
        question_id=qid,
        name=args["name"],
        description=args.get("description", ""),
        query_json=query_json,
        result_ids=result.ids,
        created_by="agent",
    )

    question.add_collection(coll)
    _question_store.update_question(question)

    sample = [_utterance_summary(uid) for uid in result.ids[:10]]
    output = {
        "collection_id": coll.id,
        "result_count": len(result.ids),
        "sample_results": sample,
    }
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


async def _handle_add_comment(args: dict):
    qid = _get_question_id(args)
    question = _question_store.get_question(qid)
    if not question:
        return [TextContent(type="text", text=f"Question not found: {qid}")]

    cm = Comment.create(
        question_id=qid,
        author="agent",
        content=args["content"],
        author_type="agent",
    )
    question.add_comment(cm)
    _question_store.update_question(question)

    output = {"comment_id": cm.id, "created_at": cm.created_at}
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


async def _handle_create_claim(args: dict):
    claim = Claim.create(
        title=args["title"],
        description=args["description"],
        category=args["category"],
        subcategory="",
        status=args.get("status", "hypothesis"),
        created_by="agent",
        tags=args.get("tags", []),
    )

    qid = args.get("question_id") or _question_id
    if qid:
        claim.add_source_question(qid)

    for cid in args.get("collection_ids") or []:
        claim.add_source_collection(cid)

    _claim_store.add_claim(claim)

    output = {"claim_id": claim.id, "title": claim.title}
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


async def _handle_link_evidence(args: dict):
    claim = _claim_store.get_claim(args["claim_id"])
    if not claim:
        return [TextContent(type="text", text=f"Claim not found: {args['claim_id']}")]

    linked = 0
    for uid in args["utterance_ids"]:
        surface = ""
        gloss = ""
        if uid < len(_corpus_data):
            utt = _corpus_data[uid]
            surface = (getattr(utt, "surface", "") or "")[:100]
            gloss = (getattr(utt, "gloss", "") or "")[:100]
        evidence = Evidence.create(
            utterance_id=uid,
            evidence_type=args["evidence_type"],
            note=args["note"],
            added_by="agent",
            surface_preview=surface,
            gloss_preview=gloss,
        )
        claim.add_evidence(evidence)
        linked += 1

    _claim_store.update_claim(claim)
    output = {"linked_count": linked, "claim_id": claim.id}
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


async def _handle_resolve_question(args: dict):
    qid = _get_question_id(args)
    question = _question_store.get_question(qid)
    if not question:
        return [TextContent(type="text", text=f"Question not found: {qid}")]

    claim_id = args["claim_id"]
    claim = _claim_store.get_claim(claim_id)
    if not claim:
        return [TextContent(type="text", text=f"Claim not found: {claim_id}")]

    question.resolve_to_claim(claim_id, "agent")
    _question_store.update_question(question)

    claim.add_source_question(qid)
    for coll in question.collections:
        claim.add_source_collection(coll.id)
    _claim_store.update_claim(claim)

    output = {
        "question_id": qid,
        "resolved_claim_id": claim_id,
        "new_status": question.status,
        "linked_collections": len(question.collections),
    }
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


def _question_summary(q: Question) -> dict:
    return {
        "id": q.id,
        "title": q.title,
        "status": q.status,
        "category": q.category,
        "question_type": q.question_type,
        "collection_count": q.collection_count,
        "comment_count": q.comment_count,
        "evidence_count": q.total_evidence_count,
        "proposed_change_count": len(q.proposed_change_ids),
        "resolved_claim_id": q.resolved_claim_id,
        "modified_at": q.modified_at,
    }


def _claim_summary(c: Claim) -> dict:
    return {
        "id": c.id,
        "title": c.title,
        "category": c.category,
        "status": c.status,
        "evidence_count": len(c.evidence) if c.evidence else 0,
        "tags": c.tags,
        "source_question_count": len(c.source_question_ids),
        "source_collection_count": len(c.source_collection_ids),
        "modified_at": c.modified_at,
    }


async def _handle_list_questions(args: dict):
    questions = _question_store.get_all_questions()
    status_filter = args.get("status")
    type_filter = args.get("question_type")
    if status_filter:
        questions = [q for q in questions if q.status == status_filter]
    if type_filter:
        questions = [q for q in questions if q.question_type == type_filter]
    summaries = [_question_summary(q) for q in questions]
    output = {"total": len(summaries), "questions": summaries}
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


async def _handle_search_questions(args: dict):
    query = args["query"]
    questions = _question_store.search_questions(query)
    summaries = [_question_summary(q) for q in questions]
    output = {"query": query, "total": len(summaries), "questions": summaries}
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


async def _handle_list_claims(args: dict):
    query = args.get("query")
    category = args.get("category")
    if query:
        claims = _claim_store.search_claims(query)
    elif category:
        claims = _claim_store.get_claims_by_category(category)
    else:
        claims = _claim_store.get_all_claims()
    summaries = [_claim_summary(c) for c in claims]
    output = {"total": len(summaries), "claims": summaries}
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


async def _handle_get_claim(args: dict):
    claim_id = args["claim_id"]
    claim = _claim_store.get_claim(claim_id)
    if not claim:
        return [TextContent(type="text", text=f"Claim not found: {claim_id}")]
    return [TextContent(type="text", text=json.dumps(claim.to_dict(), indent=2))]


async def _handle_get_language_context(args: dict):
    tag_inventory = {}
    if _tag_index_all:
        tag_inventory = {
            tag: len(uids) for tag, uids in _tag_index_all.items()
        }
    output = {
        "language": _language_identity,
        "grammar_reference": _grammar_reference,
        "tag_inventory": tag_inventory,
        "corpus_size": len(_corpus_data) if _corpus_data else 0,
        "question_context": _question_context,
    }
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


async def _handle_propose_change(args: dict):
    qid = _get_question_id(args)
    change = ProposedChange.create(
        source_question_id=qid,
        change_type=args["change_type"],
        target_file=args["target_file"],
        target_location=args.get("target_location", ""),
        current_content=args.get("current_content", ""),
        proposed_content=args["proposed_content"],
        justification=args["justification"],
        evidence_ids=[str(e) for e in args.get("evidence_ids", [])],
        collection_ids=[str(c) for c in args.get("collection_ids", [])],
        source_utterance_ids=[int(u) for u in args.get("source_utterance_ids", [])],
        created_by="agent",
    )
    _review_store.add(change)
    question = _question_store.get_question(qid)
    if question:
        question.add_proposed_change_id(change.id)
        _question_store.update_question(question)
    output = {
        "change_id": change.id,
        "status": "pending",
        "message": "Change proposed and queued for human review",
    }
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


async def _handle_comment_on_change(args: dict):
    change_id = args["change_id"]
    content = args["content"]
    change = _review_store.get(change_id)
    if not change:
        return [TextContent(type="text", text=json.dumps({
            "error": f"Change {change_id} not found",
        }))]
    change.add_comment("agent", content)
    _review_store.update(change)
    return [TextContent(type="text", text=json.dumps({
        "change_id": change_id,
        "message": "Comment added to proposed change",
    }))]


async def _handle_get_review_queue(args: dict):
    status_filter = args.get("status", "all")
    change_type_filter = args.get("change_type")
    question_id = args.get("question_id")

    if status_filter == "all":
        changes = _review_store.get_all()
    else:
        changes = _review_store.get_by_status(status_filter)

    if change_type_filter:
        changes = [c for c in changes if c.change_type == change_type_filter]
    if question_id:
        changes = [c for c in changes if c.source_question_id == question_id]
    utterance_id_filter = args.get("utterance_id")
    if utterance_id_filter is not None:
        uid = int(utterance_id_filter)
        changes = [c for c in changes if uid in c.source_utterance_ids]

    results = []
    for c in changes:
        results.append({
            "id": c.id,
            "source_question_id": c.source_question_id,
            "change_type": c.change_type,
            "target_file": c.target_file,
            "target_location": c.target_location,
            "current_content": c.current_content,
            "proposed_content": c.proposed_content,
            "justification": c.justification,
            "evidence_ids": c.evidence_ids,
            "collection_ids": c.collection_ids,
            "source_utterance_ids": c.source_utterance_ids,
            "status": c.status,
            "created_by": c.created_by,
            "reviewed_by": c.reviewed_by,
            "reviewer_notes": c.reviewer_notes,
            "created_at": c.created_at,
            "reviewed_at": c.reviewed_at,
            "metadata": c.metadata,
        })

    output = {
        "total": len(results),
        "filter": {
            "status": status_filter,
            "change_type": change_type_filter,
            "question_id": question_id,
        },
        "changes": results,
    }
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


def _get_prior_work(utterance_id: int) -> dict:
    """Gather all review items and questions linked to a specific utterance."""
    review_items = _review_store.get_by_utterance(utterance_id)
    questions = _question_store.get_by_utterance(utterance_id)

    prior_changes = []
    for c in review_items:
        prior_changes.append({
            "id": c.id,
            "change_type": c.change_type,
            "proposed_content": c.proposed_content,
            "status": c.status,
            "reviewer_notes_summary": (c.reviewer_notes or "")[:300],
            "source_question_id": c.source_question_id,
        })

    prior_questions = []
    for q in questions:
        prior_questions.append({
            "id": q.id,
            "title": q.title,
            "question_type": q.question_type,
            "status": q.status,
            "category": q.category,
            "comment_count": q.comment_count,
            "collection_count": q.collection_count,
        })

    return {
        "utterance_id": utterance_id,
        "has_prior_work": bool(prior_changes or prior_questions),
        "proposed_changes": prior_changes,
        "questions": prior_questions,
    }


async def _handle_get_prior_work_for_utterance(args: dict):
    uid = args["utterance_id"]
    output = _get_prior_work(uid)
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


async def _handle_analyze_utterance(args: dict):
    uid = args["utterance_id"]
    detail = _utterance_detail(uid)
    prior_work = _get_prior_work(uid)
    output = {
        **detail,
        "prior_work": prior_work,
    }
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


async def _handle_link_question_to_claim(args: dict):
    claim_id = args["claim_id"]
    claim = _claim_store.get_claim(claim_id)
    if not claim:
        return [TextContent(type="text", text=f"Claim not found: {claim_id}")]

    qid = _get_question_id(args)
    question = _question_store.get_question(qid)
    if not question:
        return [TextContent(type="text", text=f"Question not found: {qid}")]

    claim.add_source_question(qid)
    _claim_store.update_claim(claim)

    if args.get("resolve"):
        question.resolve_to_claim(claim_id, "agent")
        _question_store.update_question(question)

    output = {
        "claim_id": claim_id,
        "question_id": qid,
        "resolved": bool(args.get("resolve")),
        "source_question_count": len(claim.source_question_ids),
    }
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


async def _handle_link_collection_to_claim(args: dict):
    claim_id = args["claim_id"]
    claim = _claim_store.get_claim(claim_id)
    if not claim:
        return [TextContent(type="text", text=f"Claim not found: {claim_id}")]

    qid = _get_question_id(args)
    question = _question_store.get_question(qid)
    if not question:
        return [TextContent(type="text", text=f"Question not found: {qid}")]

    collection_id = args["collection_id"]
    collection = question.get_collection(collection_id)
    if not collection:
        return [TextContent(
            type="text",
            text=f"Collection not found: {collection_id} on question {qid}",
        )]

    claim.add_source_collection(collection_id)
    claim.add_source_question(qid)
    _claim_store.update_claim(claim)

    output = {
        "claim_id": claim_id,
        "collection_id": collection_id,
        "collection_name": collection.name,
        "utterance_count": collection.result_count,
        "source_collection_count": len(claim.source_collection_ids),
    }
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


# ------------------------------------------------------------------
# FST analysis / generation handlers
# ------------------------------------------------------------------

_FLAG_RE_MCP = re.compile(r'@[A-Z_][^@]*@')


def _zigzag_mcp(seq):
    """Align and split interleaved morphologics|meaning tokens."""
    aligned = list(seq)
    for i in range(0, len(aligned) - 1, 2):
        left = aligned[i]
        right = aligned[i + 1] if i + 1 < len(aligned) else ""
        if left.startswith("_") and not right.startswith("_") and right:
            aligned[i + 1] = "_" + right
        elif right.startswith("_") and not left.startswith("_") and left:
            aligned[i] = "_" + left
    results = [], []
    for i, e in enumerate(aligned):
        results[i % 2].append(e)
    return "".join(results[0]), "".join(results[1])


async def _handle_analyze_word(args: dict):
    surface = args["surface_form"].strip()
    if not surface:
        return [TextContent(type="text", text="Error: empty surface form")]
    if not _fst_available:
        return [TextContent(type="text", text="Error: FST engine not available")]

    from engine.fst.engine import get_inverted_fst, get_fst_engine

    inv = get_inverted_fst()
    if inv is not None:
        raw_results = inv.lookup(surface)
        interps_raw = [_FLAG_RE_MCP.sub('', output) for output, _w in raw_results]
    else:
        try:
            from wurlitzer import pipes
            eng = get_fst_engine()
            with pipes() as (out, err):
                eng.parse_line('up ' + surface)
            interps_raw = [l for l in out.read().split('\n') if l.strip()]
        except Exception:
            interps_raw = []

    analyses = []
    for interp in interps_raw:
        pairs = list(
            map(lambda x: _zigzag_mcp(x.split("|")), interp.split('+'))
        )[:-1]
        morphologics = "+".join(re.sub("[A-Z]", "", x[1]) for x in pairs)
        meaning = "+".join(x[0] for x in pairs)
        if morphologics or meaning:
            analyses.append({"morphologics": morphologics, "meaning": meaning})

    output = {
        "surface_form": surface,
        "analysis_count": len(analyses),
        "analyses": analyses,
    }
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


def _generate_via_direct_fst(root: str, tags: list[str]) -> dict | None:
    """Try direct FST generation for non-verb forms (nouns, dets, etc.)."""
    from engine.fst.engine import generate_via_fst

    # Normalize: ensure each tag ends with exactly one +
    norm_tags = [t.rstrip("+") + "+" for t in tags if t.strip()]
    tag_str = "".join(norm_tags)

    candidates = []
    if norm_tags:
        # possessed nouns: [Gen][1Sg]+meat+
        candidates.append(f"{tag_str}{root}+")
        # determiners (no root): [Prox]+[AnimSg]+
        candidates.append(tag_str)
        # nouns with suffix tags: meat+[pl]  (no trailing + on last tag)
        suffix_str = "".join(t.rstrip("+") for t in norm_tags)
        candidates.append(f"{root}+{suffix_str}")
        candidates.append(f"{root}{suffix_str}")
    # bare noun: root+
    candidates.append(f"{root}+")

    for deep in candidates:
        surfaces = generate_via_fst(deep)
        if surfaces:
            unique = list(dict.fromkeys(surfaces))
            return {
                "surface_form": unique[0],
                "all_surface_forms": unique,
                "deep_form": deep,
                "via": "fst",
                "error": None,
            }
    return None


async def _handle_generate_word(args: dict):
    root = (args.get("root") or "").strip()
    tags = args.get("tags") or []
    if not root and not tags:
        return [TextContent(type="text", text="Error: provide a root, tags, or both")]

    if _wb_instance is None and not _fst_available:
        return [TextContent(
            type="text",
            text="Error: neither WordBuilder nor FST generation engine available",
        )]

    result = None

    # Try verb generation path first (if tags suggest a verb form)
    if tags:
        try:
            from wordbuilder.generator import generate_surface_fst
            r = generate_surface_fst(root, tags)
            if r.get("surface_form") and not r.get("error"):
                result = r
        except Exception:
            pass

    # Fall back to direct FST generation (nouns, dets, bare forms)
    if result is None and _fst_available:
        result = _generate_via_direct_fst(root, tags)

    if result is None:
        result = {"surface_form": "", "error": f"No FST path found for root={root!r} tags={tags}"}

    output = {
        "root": root,
        "tags": tags,
        "surface_form": result.get("surface_form", ""),
        "all_surface_forms": result.get("all_surface_forms", []),
        "deep_form": result.get("deep_form", ""),
        "via": result.get("via", ""),
        "error": result.get("error"),
    }
    if result.get("morphemes"):
        output["morphemes"] = [
            {k: v for k, v in m.items() if k in ("tags", "surface", "gloss")}
            for m in result["morphemes"]
        ]
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


# -- Paradigm generation helpers ---

_PARADIGM_SUBJECT_TAGS = [
    "[S.1Sg]", "[S.1Pl]", "[S.2Sg]", "[S.2Pl]",
    "[S.3Sg]", "[S.3Pl]",
]

_PARADIGM_MOOD_SPECS = [
    {"label": "Indicative intransitive", "tags": ["[Intr]", "[Ind]", "[M]", "[PRES]"]},
    {"label": "Indicative transitive", "tags": ["[Trns]", "[Ind]", "[M]"]},
    {"label": "Imperative", "tags": ["[Imp]"]},
    {"label": "Irrealis", "tags": ["[Irr]"]},
    {"label": "Non-matrix", "tags": ["[NM]"]},
    {"label": "Reflexive", "tags": ["[Rflx]"]},
]

_PARADIGM_TENSE_TAGS = ["[PRES]", "[PAST]", "[FUT]"]

_PARADIGM_ASPECT_TAGS = ["[Comp]", "[Dur]", "[Iter]", "[Perf]"]

_PARADIGM_DERIV_TAGS = ["[Neg]", "[Caus]", "[Des]", "[Dub]", "[Intns]"]

_PARADIGM_POSSESSOR_TAGS = [
    ("[Gen][1Sg]+", "1Sg possessor"),
    ("[Gen][2Sg]+", "2Sg possessor"),
    ("[Gen][3Sg]+", "3Sg possessor"),
    ("[Gen][1Pl]+", "1Pl possessor"),
    ("[Gen][2Pl]+", "2Pl possessor"),
    ("[Gen][3Pl]+", "3Pl possessor"),
]

_PARADIGM_DEICTIC_TAGS = [
    ("[Prox]+", "Proximate"),
    ("[Neutr]+", "Neutral"),
    ("[Dist]+", "Distant"),
    ("[EmphDist]+", "Emphatically distant"),
    ("[Inter]+", "Interrogative"),
]

_PARADIGM_CLASSIFIER_TAGS = [
    ("[AnimSg]+", "Animate singular"),
    ("[AnimPl]+", "Animate plural"),
    ("[InanimPl]+", "Inanimate plural"),
    ("[Loc]+", "Locative"),
]

_PARADIGM_CONCORD_TAGS = [
    ("[O.S.1]+", "1st person subject"),
    ("[O.S.2]+", "2nd person subject"),
    ("[O.S.3]+", "3rd person subject"),
    ("[Subj]", "Subject (unmarked)"),
]


def _try_generate(root: str, tags: list[str]) -> dict | None:
    """Attempt verb generation via WordBuilder/FST and return a result dict or None."""
    try:
        from wordbuilder.generator import generate_surface_fst
        result = generate_surface_fst(root, tags)
        surface = result.get("surface_form", "")
        if surface and not result.get("error"):
            return {
                "tags": tags,
                "surface_form": surface,
                "via": result.get("via", ""),
            }
    except Exception:
        pass
    return None


def _try_generate_direct(deep_form: str) -> dict | None:
    """Attempt direct FST generation for non-verb forms."""
    try:
        from engine.fst.engine import generate_via_fst
        surfaces = generate_via_fst(deep_form)
        if surfaces:
            unique = list(dict.fromkeys(surfaces))
            return {
                "deep_form": deep_form,
                "surface_form": unique[0],
                "all_surface_forms": unique[:5],
                "via": "fst",
            }
    except Exception:
        pass
    return None


def _pick_random_noun_root() -> str | None:
    """Pick a random noun lex_form from OtherNouns in the lexc grammar."""
    if _wb_instance is None:
        return None
    try:
        from wordbuilder.core import clean_flags
        roots = set()
        for lex_name in (_wb_instance.lexicons or {}):
            if lex_name not in ("OtherNouns",):
                continue
            for entry in _wb_instance.lexicons[lex_name]:
                lf = clean_flags(entry.lex_form or "").strip()
                if lf and lf != "0" and "_" not in lf:
                    roots.add(lf)
        if roots:
            return random.choice(list(roots))
    except Exception:
        pass
    return None


async def _handle_generate_paradigm(args: dict):
    if _wb_instance is None and not _fst_available:
        return [TextContent(
            type="text",
            text="Error: neither WordBuilder nor FST generation engine available",
        )]

    pos = args.get("pos", "verb")
    root = (args.get("root") or "").strip()
    base_tags = args.get("base_tags")
    max_forms = args.get("max_forms", 12)

    # Default vary dimension per POS
    vary = args.get("vary")
    if not vary:
        vary = {"verb": "subject", "noun": "possessor", "demonstrative": "deictic"}.get(pos, "subject")

    # Pick a random root if none specified
    if not root and pos in ("verb", "noun"):
        if pos == "noun":
            root = _pick_random_noun_root() or ""
        else:
            try:
                from wordbuilder.core import clean_flags
                wb = _wb_instance
                lex_forms = []
                for lex_name in (wb.lexicons or {}):
                    if "stem" not in lex_name.lower():
                        continue
                    for entry in wb.lexicons[lex_name]:
                        lf = clean_flags(entry.lex_form or "").strip()
                        if lf and lf != "0" and "_" not in lf:
                            lex_forms.append(lf)
                if lex_forms:
                    root = random.choice(list(set(lex_forms)))
            except Exception:
                pass
        if not root:
            return [TextContent(type="text", text="Error: no root specified and could not pick one")]

    forms = []

    # ----- VERB paradigms -----
    if pos == "verb":
        if vary == "subject":
            base = base_tags or ["[Intr]", "[Ind]", "[M]", "[PRES]"]
            for subj in _PARADIGM_SUBJECT_TAGS:
                if len(forms) >= max_forms:
                    break
                r = _try_generate(root, base + [subj])
                if r:
                    r["label"] = subj
                    forms.append(r)

        elif vary == "mood":
            subj_tag = "[S.3Sg]"
            for spec in _PARADIGM_MOOD_SPECS:
                if len(forms) >= max_forms:
                    break
                tags = (base_tags or []) + spec["tags"] + [subj_tag]
                r = _try_generate(root, tags)
                if r:
                    r["label"] = spec["label"]
                    forms.append(r)

        elif vary == "tense":
            base = base_tags or ["[Intr]", "[Ind]", "[M]", "[S.3Sg]"]
            for tense in _PARADIGM_TENSE_TAGS:
                if len(forms) >= max_forms:
                    break
                r = _try_generate(root, base + [tense])
                if r:
                    r["label"] = tense
                    forms.append(r)

        elif vary == "aspect":
            base = base_tags or ["[Intr]", "[Ind]", "[M]", "[PRES]", "[S.3Sg]"]
            for asp in _PARADIGM_ASPECT_TAGS:
                if len(forms) >= max_forms:
                    break
                r = _try_generate(root, base + [asp])
                if r:
                    r["label"] = asp
                    forms.append(r)

        elif vary == "derivation":
            base = base_tags or ["[Intr]", "[Ind]", "[M]", "[PRES]", "[S.3Sg]"]
            for deriv in _PARADIGM_DERIV_TAGS:
                if len(forms) >= max_forms:
                    break
                r = _try_generate(root, base + [deriv])
                if r:
                    r["label"] = deriv
                    forms.append(r)

        elif vary == "full":
            for spec in _PARADIGM_MOOD_SPECS[:3]:
                for subj in _PARADIGM_SUBJECT_TAGS:
                    if len(forms) >= max_forms:
                        break
                    tags = spec["tags"] + [subj]
                    r = _try_generate(root, tags)
                    if r:
                        r["label"] = f"{spec['label']} {subj}"
                        forms.append(r)

    # ----- NOUN paradigms -----
    elif pos == "noun":
        if vary == "possessor":
            # Bare form first, then each possessor prefix
            r = _try_generate_direct(f"{root}+")
            if r:
                r["label"] = "Bare"
                forms.append(r)
            for poss_tag, poss_label in _PARADIGM_POSSESSOR_TAGS:
                if len(forms) >= max_forms:
                    break
                r = _try_generate_direct(f"{poss_tag}{root}+")
                if r:
                    r["label"] = poss_label
                    forms.append(r)

        elif vary == "number":
            # Singular (bare) vs plural, optionally with each possessor
            r = _try_generate_direct(f"{root}+")
            if r:
                r["label"] = "Singular (bare)"
                forms.append(r)
            r = _try_generate_direct(f"{root}[pl]")
            if r:
                r["label"] = "Plural (bare)"
                forms.append(r)
            for poss_tag, poss_label in _PARADIGM_POSSESSOR_TAGS:
                if len(forms) >= max_forms:
                    break
                r = _try_generate_direct(f"{poss_tag}{root}+")
                if r:
                    r["label"] = f"Sg {poss_label}"
                    forms.append(r)
                r = _try_generate_direct(f"{poss_tag}{root}[pl]")
                if r:
                    r["label"] = f"Pl {poss_label}"
                    forms.append(r)

        elif vary == "concord":
            for conc_tag, conc_label in _PARADIGM_CONCORD_TAGS:
                if len(forms) >= max_forms:
                    break
                r = _try_generate_direct(f"{root}+{conc_tag}")
                if r:
                    r["label"] = conc_label
                    forms.append(r)

        elif vary == "full":
            # Cross possessor x number for a broad overview
            for suffix, suf_label in [("+"  , "Sg"), ("[pl]", "Pl")]:
                r = _try_generate_direct(f"{root}{suffix}")
                if r:
                    r["label"] = f"Bare {suf_label}"
                    forms.append(r)
                for poss_tag, poss_label in _PARADIGM_POSSESSOR_TAGS:
                    if len(forms) >= max_forms:
                        break
                    r = _try_generate_direct(f"{poss_tag}{root}{suffix}")
                    if r:
                        r["label"] = f"{poss_label} {suf_label}"
                        forms.append(r)

    # ----- DEMONSTRATIVE paradigms -----
    elif pos == "demonstrative":
        if vary == "deictic":
            fixed_clf = "[AnimSg]+"
            for deic_tag, deic_label in _PARADIGM_DEICTIC_TAGS:
                if len(forms) >= max_forms:
                    break
                r = _try_generate_direct(f"{deic_tag}{fixed_clf}")
                if r:
                    r["label"] = deic_label
                    forms.append(r)

        elif vary == "classifier":
            fixed_deic = "[Prox]+"
            for clf_tag, clf_label in _PARADIGM_CLASSIFIER_TAGS:
                if len(forms) >= max_forms:
                    break
                r = _try_generate_direct(f"{fixed_deic}{clf_tag}")
                if r:
                    r["label"] = clf_label
                    forms.append(r)

        elif vary == "concord":
            fixed_deic = "[Prox]+"
            fixed_clf = "[AnimSg]+"
            for conc_tag, conc_label in _PARADIGM_CONCORD_TAGS:
                if len(forms) >= max_forms:
                    break
                r = _try_generate_direct(f"{fixed_deic}{fixed_clf}{conc_tag}")
                if r:
                    r["label"] = conc_label
                    forms.append(r)

        elif vary == "full":
            # Cross deictic x classifier
            for deic_tag, deic_label in _PARADIGM_DEICTIC_TAGS:
                for clf_tag, clf_label in _PARADIGM_CLASSIFIER_TAGS:
                    if len(forms) >= max_forms:
                        break
                    r = _try_generate_direct(f"{deic_tag}{clf_tag}")
                    if r:
                        r["label"] = f"{deic_label} {clf_label}"
                        forms.append(r)

    output = {
        "root": root,
        "pos": pos,
        "vary": vary,
        "form_count": len(forms),
        "forms": forms,
    }
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


# ------------------------------------------------------------------
# Corpus change proposal handler
# ------------------------------------------------------------------

async def _handle_propose_corpus_changes(args: dict):
    from engine.annotation.gold_guard import validate_corpus_change

    description = args.get("description", "")
    changes_input = args.get("changes", [])
    if not changes_input:
        return [TextContent(type="text", text=json.dumps({"error": "No changes provided"}))]

    qid = _question_id or ""

    session = ChangeSession.create(
        source_question_id=qid,
        description=description,
        created_by="agent",
    )
    _corpus_review_store.create_session(session)

    results = []
    stored_count = 0
    for item in changes_input:
        uid = item["utterance_id"]
        kind = item["change_kind"]
        payload = item["payload"]
        justification = item.get("justification", "")

        utterance = _corpus_store.get_utterance(uid)
        if utterance is None:
            results.append({
                "utterance_id": uid,
                "status": "rejected",
                "message": f"Utterance {uid} not found",
            })
            continue

        change = CorpusChange.create(
            session_id=session.id,
            utterance_id=uid,
            change_kind=kind,
            payload=payload,
            justification=justification,
            metadata={"surface_preview": utterance.surface},
        )

        ok, msg = validate_corpus_change(change, utterance)
        if not ok:
            change.reject("system", msg)
            results.append({
                "change_id": change.id,
                "utterance_id": uid,
                "status": "rejected",
                "message": msg,
            })
        else:
            results.append({
                "change_id": change.id,
                "utterance_id": uid,
                "status": "pending",
                "message": msg,
            })
            stored_count += 1

        _corpus_review_store.add_change(change)

    if qid:
        q = _question_store.get_question(qid)
        if q and hasattr(q, "add_proposed_change_id"):
            q.add_proposed_change_id(session.id)
            _question_store.update_question(q)

    output = {
        "session_id": session.id,
        "description": description,
        "total": len(changes_input),
        "pending": stored_count,
        "rejected": len(changes_input) - stored_count,
        "changes": results,
    }
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


# ------------------------------------------------------------------
# Annotation gap discovery + FST span analysis
# ------------------------------------------------------------------

async def _handle_get_annotation_gaps(args: dict):
    gap_type = args.get("gap_type", "both")
    max_results = args.get("max_results", 30)
    min_tokens = args.get("min_tokens", 1)
    restrict_ids = args.get("utterance_ids")

    if restrict_ids is not None:
        uid_range = restrict_ids
    else:
        uid_range = range(len(_corpus_data))

    gaps = []
    for uid in uid_range:
        if uid >= len(_corpus_data):
            continue
        utt = _corpus_data[uid]
        if not hasattr(utt, "stanza") or not utt.stanza:
            continue
        surface = utt.stanza.surface or utt.surface or ""
        tokens = surface.split()
        n = len(tokens)
        if n < min_tokens:
            continue

        covered = set()
        unannotated_spans = []
        for a in (utt.stanza.analyses or []):
            for t in range(a.start, a.end):
                covered.add(t)
            status = _analysis_status_str(a)
            if status not in ("gold", "candidate"):
                unannotated_spans.append({
                    "start": a.start,
                    "end": a.end,
                    "tokens": " ".join(tokens[a.start:a.end]),
                    "status": status or "unannotated",
                    "interpretation_count": len(list(a.interpretations)),
                })

        uncovered = sorted(set(range(n)) - covered)

        has_uncovered = len(uncovered) > 0
        has_unannotated = len(unannotated_spans) > 0

        if gap_type == "uncovered" and not has_uncovered:
            continue
        elif gap_type == "unannotated" and not has_unannotated:
            continue
        elif gap_type == "both" and not has_uncovered and not has_unannotated:
            continue

        entry = {
            "utterance_id": uid,
            "surface": utt.surface[:120],
            "gloss": (getattr(utt, "gloss", "") or "")[:120],
            "token_count": n,
            "coverage": round(len(covered) / n, 3) if n else 0.0,
        }
        if has_uncovered:
            entry["uncovered_tokens"] = [
                {"index": i, "token": tokens[i]} for i in uncovered
            ]
        if has_unannotated:
            entry["unannotated_spans"] = unannotated_spans

        gaps.append(entry)
        if len(gaps) >= max_results:
            break

    output = {
        "gap_type": gap_type,
        "total_found": len(gaps),
        "corpus_size": len(_corpus_data),
        "utterances": gaps,
    }
    return [TextContent(type="text", text=json.dumps(output, indent=2))]


async def _handle_analyze_utterance_span(args: dict):
    uid = args["utterance_id"]
    start = args["start"]
    end = args["end"]
    auto_propose = args.get("auto_propose", False)
    justification = args.get("justification", "FST analysis of span")

    if uid >= len(_corpus_data):
        return [TextContent(type="text", text=json.dumps({"error": f"Utterance {uid} out of range"}))]

    utt = _corpus_data[uid]
    if not hasattr(utt, "stanza") or not utt.stanza:
        return [TextContent(type="text", text=json.dumps({"error": "Utterance has no stanza"}))]

    if not _fst_available:
        return [TextContent(type="text", text=json.dumps({"error": "FST engine not available"}))]

    surface = utt.stanza.surface or utt.surface or ""
    tokens = surface.split()
    if start < 0 or end > len(tokens) or start >= end:
        return [TextContent(type="text", text=json.dumps({
            "error": f"Invalid span [{start}:{end}] for {len(tokens)} tokens"
        }))]

    from engine.fst.engine import analyze_surface
    analysis = analyze_surface(surface, start, end)

    interps = []
    for interp in analysis.interpretations:
        interps.append({
            "morphologics": interp.morphologics,
            "meaning": interp.meaning,
        })

    span_text = " ".join(tokens[start:end])
    output = {
        "utterance_id": uid,
        "span": span_text,
        "start": start,
        "end": end,
        "interpretation_count": len(interps),
        "interpretations": interps,
    }

    if auto_propose and interps:
        change_args = {
            "description": f"FST analysis of '{span_text}' in utterance {uid}",
            "changes": [{
                "utterance_id": uid,
                "change_kind": "add_analysis",
                "payload": {
                    "surface": surface,
                    "start": start,
                    "end": end,
                    "interpretations": interps,
                },
                "justification": justification,
            }],
        }
        propose_result = await _handle_propose_corpus_changes(change_args)
        propose_text = propose_result[0].text if propose_result else "{}"
        output["proposed"] = json.loads(propose_text)

    return [TextContent(type="text", text=json.dumps(output, indent=2))]


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

async def main():
    _init_stores()
    logger.info(
        "Corpus investigator ready (question=%s, utterances=%d)",
        _question_id or "(none)", len(_corpus_data),
    )
    async with stdio_server() as streams:
        await server.run(
            streams[0], streams[1],
            server.create_initialization_options(),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    asyncio.run(main())
