"""
Morphological Analyzer Engine - Programmatic interface for analyzing text.

This module provides a non-UI interface for morphological analysis,
suitable for use by scripts, APIs, or LLM agents.

Key Features:
- Tokenize and normalize input text
- Run FST-based morphological analysis
- Generate multiple interpretations per span
- Build Interlinear Glossed Text (IGT) lines
- Export to LaTeX/plain text

Example usage:
    from analyzer import MorphologicalAnalyzer
    
    # Create an analyzer
    analyzer = MorphologicalAnalyzer()
    
    # Analyze text
    result = analyzer.analyze("ánua")
    
    # Get analyses for each span
    for span in result.spans:
        print(f"Span: {span.surface}")
        for interp in span.interpretations:
            print(f"  {interp.morphologics} = {interp.meaning}")
    
    # Set gold interpretation
    analyzer.set_gold(span_index=0, interp_index=1)
    
    # Get IGT lines
    igt = analyzer.get_igt_lines()
    print(igt.surface_line)
    print(igt.morph_line)
    print(igt.gloss_line)
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Any, TYPE_CHECKING

# Import core utilities
try:
    from util import remove_diacritics, replace_vowels_with_macrons, remove_punctuation
except ImportError:
    # Fallback implementations
    import unicodedata
    
    def remove_diacritics(text):
        normalized = unicodedata.normalize('NFD', text)
        no_diacritics = re.sub(r'[\u0300-\u036f]', '', normalized)
        return unicodedata.normalize('NFC', no_diacritics)
    
    def replace_vowels_with_macrons(text):
        return text  # Simplified
    
    def remove_punctuation(text):
        return re.sub(r"[\?\.\:\;\,]", "", text)

# Import linguistic data models and FST engine
try:
    from models.linguistic import Stanza, Analysis, Interpretation, Annotation
    from engine.fst import get_engine, analyze_stanza as _fst_analyze_stanza
    engine = get_engine()
    _HAS_STRUCTURES = True
except ImportError:
    _HAS_STRUCTURES = False
    engine = None

# Import transliteration
try:
    from engine.transliteration import get_transliterator
    _HAS_TRANSLITERATOR = True
except ImportError:
    _HAS_TRANSLITERATOR = False
    def get_transliterator():
        return None

# Import LLM helpers for translation
try:
    from engine.llm.helpers import generate_ai_translation
    _HAS_LLM = True
except ImportError:
    _HAS_LLM = False
    def generate_ai_translation(*args, **kwargs):
        return None


# ---------- Configuration ----------

try:
    from config import FST_SCRIPT_PATH as DEFAULT_FST_PATH
except ImportError:
    DEFAULT_FST_PATH = Path("./fst/grammar.xfscript")


# ---------- Data Classes ----------

@dataclass
class InterpretationResult:
    """A single morphological interpretation."""
    morphologics: str
    meaning: str
    constituents: list[dict] = field(default_factory=list)
    is_gold: bool = False
    index: int = 0


@dataclass
class SpanResult:
    """Analysis result for a single span of tokens."""
    start: int
    end: int
    surface: str  # The surface tokens as a string
    tokens: list[str]  # Individual tokens
    interpretations: list[InterpretationResult] = field(default_factory=list)
    gold_index: Optional[int] = None


@dataclass
class AnalysisResult:
    """Complete analysis result for an input text."""
    raw_input: str
    normalized: str
    tokens: list[str]
    spans: list[SpanResult] = field(default_factory=list)
    
    def get_coverage(self) -> float:
        """Calculate token coverage percentage."""
        if not self.tokens:
            return 0.0
        
        covered = set()
        for span in self.spans:
            for i in range(span.start, span.end):
                covered.add(i)
        
        return len(covered) / len(self.tokens) * 100


@dataclass
class IGTLines:
    """Interlinear Glossed Text output."""
    surface_line: str
    morph_line: str
    gloss_line: str
    tokens: list[str]
    morph_tokens: list[str]
    gloss_tokens: list[str]


# ---------- Analyzer Class ----------

class MorphologicalAnalyzer:
    """
    Programmatic interface for morphological analysis.
    
    This class provides methods for analyzing text, managing interpretations,
    and generating IGT output without requiring a UI.
    """
    
    def __init__(self, fst_path: Path = DEFAULT_FST_PATH):
        """
        Initialize the analyzer.
        
        Args:
            fst_path: Path to the FST xfscript file
        """
        self.fst_path = fst_path
        self._fst_loaded = False
        self._current_result: Optional[AnalysisResult] = None
        self._stanza: Optional[Any] = None  # Stanza object if using structures
        
        # Load FST
        self._load_fst()
    
    def _load_fst(self) -> bool:
        """Load the FST grammar."""
        if not _HAS_STRUCTURES or engine is None:
            return False

        # The xfscript loads its lexc grammar via a path relative to the
        # script's own directory (e.g. "read lexc testlang.lexc"), so run
        # it from there — same workaround Discovery.py uses. Without this,
        # headless callers (batch tools, MCP server) silently get an empty
        # FST when invoked from any other working directory.
        prev_cwd = os.getcwd()
        try:
            script = self.fst_path.read_text(encoding="utf-8")
            os.chdir(str(self.fst_path.resolve().parent))
            engine.parse_line(script)
            self._fst_loaded = True
            return True
        except Exception as e:
            print(f"Warning: Could not load FST: {e}")
            return False
        finally:
            os.chdir(prev_cwd)
    
    def is_ready(self) -> bool:
        """Check if the analyzer is ready to process text."""
        return self._fst_loaded and _HAS_STRUCTURES
    
    # ---------- Text Preprocessing ----------
    
    def preprocess(
        self,
        text: str,
        lowercase: bool = True,
        remove_punct: bool = True,
        apply_macrons: bool = True,
        strip_diacritics: bool = True,
        transliterate: bool = True,
    ) -> str:
        """
        Preprocess text before analysis.
        
        Args:
            text: Input text
            lowercase: Convert to lowercase
            remove_punct: Remove punctuation
            apply_macrons: Replace vowels with macrons
            strip_diacritics: Remove diacritics
            transliterate: Apply transliteration rules
        
        Returns:
            Preprocessed text
        """
        s = text or ""
        
        if lowercase:
            s = s.lower()
        
        if remove_punct:
            s = remove_punctuation(s)
        
        if apply_macrons:
            s = replace_vowels_with_macrons(s)
        
        if strip_diacritics:
            s = remove_diacritics(s)
        
        if transliterate and _HAS_TRANSLITERATOR:
            translit = get_transliterator()
            if translit:
                try:
                    s = translit.transliterate(s)
                except Exception:
                    pass
        
        return s.strip()
    
    # ---------- Analysis ----------
    
    def analyze(
        self,
        text: str,
        preprocess_options: Optional[dict] = None,
    ) -> AnalysisResult:
        """
        Analyze input text and return structured results.
        
        Args:
            text: Input text to analyze
            preprocess_options: Dict of preprocessing options (see preprocess())
        
        Returns:
            AnalysisResult with spans and interpretations
        """
        # Apply preprocessing
        options = preprocess_options or {}
        normalized = self.preprocess(text, **options)
        tokens = normalized.split()
        
        # Create result
        result = AnalysisResult(
            raw_input=text,
            normalized=normalized,
            tokens=tokens,
        )
        
        if not self.is_ready():
            return result
        
        # Run FST analysis. Stanza() alone no longer auto-analyzes (see the
        # note in models.linguistic.Stanza) — analyses must be populated via
        # engine.fst.analyze_stanza, the same call the UI pages use.
        try:
            self._stanza = _fst_analyze_stanza(normalized)
            
            # Convert Stanza analyses to our format
            for analysis in getattr(self._stanza, "analyses", []) or []:
                span = SpanResult(
                    start=analysis.start,
                    end=analysis.end,
                    surface=" ".join(analysis.observed_span or []),
                    tokens=analysis.observed_span or [],
                )
                
                # Convert annotations to interpretations
                for i, annotation in enumerate(analysis.annotations or []):
                    interp = annotation.interpretation
                    if interp:
                        constituents = []
                        for c in getattr(interp, "constituents", []) or []:
                            constituents.append({
                                "morphologics": getattr(c, "morphologics", ""),
                                "meaning": getattr(c, "meaning", ""),
                            })
                        
                        span.interpretations.append(InterpretationResult(
                            morphologics=interp.morphologics or "",
                            meaning=interp.meaning or "",
                            constituents=constituents,
                            is_gold=bool((annotation.labels or {}).get("gold")),
                            index=i,
                        ))
                        
                        # Track gold
                        if span.interpretations[-1].is_gold:
                            span.gold_index = i
                
                result.spans.append(span)
            
        except Exception as e:
            print(f"Analysis error: {e}")
        
        self._current_result = result
        return result
    
    def analyze_word(self, word: str) -> list[dict]:
        """
        Analyze a single word and return interpretations.
        
        Convenience method for simple word lookup.
        
        Args:
            word: Word to analyze
        
        Returns:
            List of interpretation dicts with morphologics and meaning
        """
        result = self.analyze(word)
        
        if not result.spans:
            return []
        
        return [
            {"morphologics": i.morphologics, "meaning": i.meaning}
            for i in result.spans[0].interpretations
        ]
    
    # ---------- Gold Management ----------
    
    def set_gold(self, span_index: int, interp_index: int) -> bool:
        """
        Set the gold (correct) interpretation for a span.
        
        Args:
            span_index: Index of the span
            interp_index: Index of the interpretation within the span
        
        Returns:
            True if successful
        """
        if self._current_result is None:
            return False
        
        if span_index < 0 or span_index >= len(self._current_result.spans):
            return False
        
        span = self._current_result.spans[span_index]
        
        if interp_index < 0 or interp_index >= len(span.interpretations):
            return False
        
        # Clear previous gold
        for interp in span.interpretations:
            interp.is_gold = False
        
        # Set new gold
        span.interpretations[interp_index].is_gold = True
        span.gold_index = interp_index
        
        # Update underlying Stanza if available
        if self._stanza and _HAS_STRUCTURES:
            try:
                analysis = self._stanza.analyses[span_index]
                for ann in analysis.annotations or []:
                    try:
                        ann.labels.pop("gold", None)
                    except Exception:
                        pass
                analysis.annotations[interp_index].set_label("gold", 1)
            except Exception:
                pass
        
        return True
    
    def clear_gold(self, span_index: int) -> bool:
        """
        Clear the gold interpretation for a span.
        
        Args:
            span_index: Index of the span
        
        Returns:
            True if successful
        """
        if self._current_result is None:
            return False
        
        if span_index < 0 or span_index >= len(self._current_result.spans):
            return False
        
        span = self._current_result.spans[span_index]
        
        for interp in span.interpretations:
            interp.is_gold = False
        span.gold_index = None
        
        # Update underlying Stanza if available
        if self._stanza and _HAS_STRUCTURES:
            try:
                analysis = self._stanza.analyses[span_index]
                for ann in analysis.annotations or []:
                    try:
                        ann.labels.pop("gold", None)
                    except Exception:
                        pass
            except Exception:
                pass
        
        return True
    
    # ---------- IGT Generation ----------
    
    def get_igt_lines(self) -> IGTLines:
        """
        Generate Interlinear Glossed Text lines from current analysis.
        
        Uses gold interpretations where available, "???" otherwise.
        
        Returns:
            IGTLines with surface, morph, and gloss lines
        """
        if self._current_result is None:
            return IGTLines(
                surface_line="",
                morph_line="",
                gloss_line="",
                tokens=[],
                morph_tokens=[],
                gloss_tokens=[],
            )
        
        tokens = self._current_result.tokens
        morph_tokens = ["???" for _ in tokens]
        gloss_tokens = ["???" for _ in tokens]
        
        for span in self._current_result.spans:
            if span.gold_index is None:
                continue
            
            gold_interp = span.interpretations[span.gold_index]
            constituents = gold_interp.constituents
            
            span_len = span.end - span.start
            for j in range(min(span_len, len(constituents))):
                idx = span.start + j
                if 0 <= idx < len(tokens) and morph_tokens[idx] == "???":
                    c = constituents[j]
                    morph_tokens[idx] = c.get("morphologics", "???")
                    gloss_tokens[idx] = c.get("meaning", "???")
        
        return IGTLines(
            surface_line=" ".join(tokens),
            morph_line=" ".join(morph_tokens),
            gloss_line=" ".join(gloss_tokens),
            tokens=tokens,
            morph_tokens=morph_tokens,
            gloss_tokens=gloss_tokens,
        )
    
    def has_complete_igt(self) -> bool:
        """Check if all tokens have gold interpretations."""
        igt = self.get_igt_lines()
        return "???" not in igt.morph_tokens
    
    # ---------- Translation ----------
    
    def generate_translation(
        self,
        target_lang: str = "Spanish",
    ) -> Optional[str]:
        """
        Generate AI translation from IGT lines.
        
        Requires LLM helpers to be available.
        
        Args:
            target_lang: Target language ("Spanish" or "English")
        
        Returns:
            Translation string or None
        """
        if not _HAS_LLM:
            return None
        
        igt = self.get_igt_lines()
        if "???" in igt.gloss_tokens:
            return None
        
        return generate_ai_translation(
            meaning_line=igt.gloss_line,
            target_lang=target_lang,
        )
    
    # ---------- Export ----------
    
    def to_plain_text(self, include_translation: bool = False, translation: str = "") -> str:
        """
        Export IGT as plain text.
        
        Args:
            include_translation: Whether to include translation line
            translation: Translation text to include
        
        Returns:
            Plain text IGT
        """
        igt = self.get_igt_lines()
        
        lines = [
            igt.surface_line,
            igt.morph_line,
            igt.gloss_line,
        ]
        
        if include_translation and translation:
            lines.append(f"'{translation}'")
        
        return "\n".join(lines)
    
    def to_latex(
        self,
        title: Optional[str] = None,
        translation: Optional[str] = None,
    ) -> str:
        """
        Export IGT as LaTeX document.
        
        Args:
            title: Optional title for the document
            translation: Optional free translation
        
        Returns:
            Complete LaTeX document source
        """
        igt = self.get_igt_lines()
        
        # Escape special LaTeX characters
        def escape(s: str) -> str:
            if not s:
                return ""
            replacements = {
                "\\": r"\textbackslash{}",
                "&": r"\&",
                "%": r"\%",
                "$": r"\$",
                "#": r"\#",
                "_": r"\_",
                "{": r"\{",
                "}": r"\}",
                "~": r"\textasciitilde{}",
                "^": r"\textasciicircum{}",
            }
            out = s.replace("\n", " ")
            for ch, repl in replacements.items():
                out = out.replace(ch, repl)
            return out
        
        n = len(igt.tokens)
        if n == 0:
            n = 1
        
        col_spec = " ".join(["l"] * n)
        
        def make_row(items: list[str]) -> str:
            escaped = [escape(x) for x in items]
            # Pad if needed
            while len(escaped) < n:
                escaped.append("")
            return " & ".join(escaped[:n]) + r" \\\relax"
        
        rows = "\n".join([
            make_row(igt.tokens),
            make_row(igt.morph_tokens),
            make_row(igt.gloss_tokens),
        ])
        
        title_line = escape(title) + "\n\n" if title else ""
        
        translation_block = ""
        if translation:
            translation_block = f"\n`{escape(translation)}'\n"
        
        template = r"""
\documentclass[12pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{tipa}
\usepackage{array}

\begin{document}
\thispagestyle{empty}

__TITLE__

\bigskip

\begin{center}
\begin{tabular}{__COLSPEC__}
__ROWS__
\end{tabular}
__TRANSLATION__
\end{center}

\end{document}
"""
        
        doc = template.strip()
        doc = doc.replace("__TITLE__", title_line)
        doc = doc.replace("__COLSPEC__", col_spec)
        doc = doc.replace("__ROWS__", rows)
        doc = doc.replace("__TRANSLATION__", translation_block)
        
        return doc
    
    # ---------- State Access ----------
    
    def get_current_result(self) -> Optional[AnalysisResult]:
        """Get the current analysis result."""
        return self._current_result
    
    def get_stanza(self) -> Optional[Any]:
        """Get the underlying Stanza object (if using structures module)."""
        return self._stanza
    
    # ---------- Convenience Methods for Agents ----------
    
    def describe_analysis(self) -> str:
        """
        Get a human-readable description of the current analysis.
        
        Useful for LLM agents to understand the analysis state.
        """
        if self._current_result is None:
            return "No analysis performed yet. Call analyze() first."
        
        result = self._current_result
        lines = [
            f"Analysis of: '{result.raw_input}'",
            f"Normalized: '{result.normalized}'",
            f"Tokens: {result.tokens}",
            f"Coverage: {result.get_coverage():.1f}%",
            f"Spans: {len(result.spans)}",
        ]
        
        for i, span in enumerate(result.spans):
            gold_marker = " (gold set)" if span.gold_index is not None else ""
            lines.append(f"\n  Span {i}: '{span.surface}'{gold_marker}")
            lines.append(f"    {len(span.interpretations)} interpretation(s)")
            
            for j, interp in enumerate(span.interpretations):
                gold = " ⭐" if interp.is_gold else ""
                lines.append(f"      {j}: {interp.morphologics} = {interp.meaning}{gold}")
        
        return "\n".join(lines)
    
    def describe_span(self, span_index: int, max_interps: int = 10) -> str:
        """
        Get a description of a specific span's interpretations.
        
        Args:
            span_index: Index of the span
            max_interps: Maximum interpretations to show
        
        Returns:
            Formatted description
        """
        if self._current_result is None:
            return "No analysis available."
        
        if span_index < 0 or span_index >= len(self._current_result.spans):
            return f"Invalid span index {span_index}"
        
        span = self._current_result.spans[span_index]
        
        lines = [
            f"Span: '{span.surface}'",
            f"Position: tokens {span.start}-{span.end}",
            f"Interpretations ({len(span.interpretations)}):",
        ]
        
        for i, interp in enumerate(span.interpretations[:max_interps]):
            gold = " ⭐ GOLD" if interp.is_gold else ""
            lines.append(f"  {i}: {interp.morphologics}")
            lines.append(f"     = {interp.meaning}{gold}")
        
        if len(span.interpretations) > max_interps:
            lines.append(f"  ... and {len(span.interpretations) - max_interps} more")
        
        return "\n".join(lines)


# ---------- Convenience Functions ----------

def analyze_text(
    text: str,
    fst_path: Path = DEFAULT_FST_PATH,
    preprocess_options: Optional[dict] = None,
) -> AnalysisResult:
    """
    Convenience function to analyze text in one call.
    
    Args:
        text: Text to analyze
        fst_path: Path to FST grammar
        preprocess_options: Preprocessing options
    
    Returns:
        AnalysisResult
    """
    analyzer = MorphologicalAnalyzer(fst_path)
    return analyzer.analyze(text, preprocess_options)


def get_word_interpretations(
    word: str,
    fst_path: Path = DEFAULT_FST_PATH,
) -> list[dict]:
    """
    Convenience function to get interpretations for a single word.
    
    Args:
        word: Word to analyze
        fst_path: Path to FST grammar
    
    Returns:
        List of interpretation dicts
    """
    analyzer = MorphologicalAnalyzer(fst_path)
    return analyzer.analyze_word(word)


def generate_igt(
    text: str,
    gold_selections: Optional[dict[int, int]] = None,
    fst_path: Path = DEFAULT_FST_PATH,
) -> IGTLines:
    """
    Convenience function to generate IGT for text.
    
    Args:
        text: Text to analyze
        gold_selections: Dict mapping span_index -> interp_index for gold selections
        fst_path: Path to FST grammar
    
    Returns:
        IGTLines
    """
    analyzer = MorphologicalAnalyzer(fst_path)
    analyzer.analyze(text)
    
    if gold_selections:
        for span_idx, interp_idx in gold_selections.items():
            analyzer.set_gold(span_idx, interp_idx)
    
    return analyzer.get_igt_lines()
