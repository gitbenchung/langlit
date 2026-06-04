import unicodedata
import re
from typing import Optional, Tuple

# Define a mapping from basic vowels to their macron equivalents
try:
    from config import VOWEL_TO_MACRON as vowel_to_macron
except ImportError:
    vowel_to_macron = {
        'a': '\u0101', 'e': '\u0113', 'i': '\u012b', 'o': '\u014d', 'u': '\u016b',
        'A': '\u0100', 'E': '\u0112', 'I': '\u012a', 'O': '\u014c', 'U': '\u016a',
    }

def remove_diacritics(text):
    # Normalize the text to split characters and diacritics (NFD form)
    normalized_text = unicodedata.normalize('NFD', text)
    # Use regex to remove diacritic marks from vowels
    no_diacritics = re.sub(r'[\u0300-\u036f]', '', normalized_text)
    # Return the text normalized back to NFC form
    return unicodedata.normalize('NFC', no_diacritics)


def remove_punctuation(text):
    return re.sub("[\?\.\:\;\,]", "", text)

# Function to replace any vowel with any diacritic to its macron equivalent
def replace_vowels_with_macrons(text):
    def replace(match):
        base_vowel = match.group(1).lower()
        macron_vowel = vowel_to_macron.get(base_vowel, match.group(0))
        if match.group(1).isupper():
            macron_vowel = macron_vowel.upper()
        return macron_vowel

    # Normalize the text to decompose combined diacritic characters
    normalized_text = unicodedata.normalize('NFD', text)

    # Use regex to match vowels followed by any diacritic marks
    result = re.sub(r'([aeiouAEIOU])[̀-ͯ]', replace, normalized_text)

    # Normalize back to NFC to recompose any remaining characters
    return unicodedata.normalize('NFC', result)

def token_span_to_char_span(text: str, start_token: int, end_token: int) -> Tuple[int, int]:
    """
    Convert token-level span indices to character-level span indices.
    
    Args:
        text: Input string with tokens separated by spaces.
        start_token: Index of the starting token (inclusive).
        end_token: Index of the ending token (exclusive).

    Returns:
        Tuple of (char_start, char_end) character indices
    """
    tokens = text.split(" ")
    if start_token < 0 or end_token > len(tokens) or start_token >= end_token:
        raise ValueError("Invalid token span")

    # Get character offsets
    pos = 0
    token_positions = []
    for tok in tokens:
        start = pos
        end = pos + len(tok)
        token_positions.append((start, end))
        pos = end + 1  # account for the space

    char_start = token_positions[start_token][0]
    char_end = token_positions[end_token - 1][1]

    return (char_start, char_end)


def char_span_to_token_span(text: str, char_start: int, char_end: int) -> Tuple[int, int]:
    """
    Map a character span back to a token span (start, end exclusive).
    
    Args:
        text: Input string with tokens separated by spaces.
        char_start: Starting character index.
        char_end: Ending character index.
    
    Returns:
        Tuple of (start_token, end_token) where end_token is exclusive.
    """
    if not isinstance(text, str) or not text:
        raise ValueError("Empty text")
    if char_start < 0 or char_end < 0 or char_start >= char_end or char_end > len(text):
        raise ValueError("Invalid char span")
    
    tokens = text.split(" ")
    
    # Build token character offsets
    pos = 0
    token_positions = []
    for tok in tokens:
        start = pos
        end = pos + len(tok)
        token_positions.append((start, end))
        pos = end + 1  # account for the space

    # Find first token that intersects char_start
    start_idx = None
    for i, (s, e) in enumerate(token_positions):
        if s <= char_start < e:
            start_idx = i
            break
    if start_idx is None:
        # If highlight aligns exactly on a space, pick the next token
        for i, (s, e) in enumerate(token_positions):
            if s >= char_start:
                start_idx = i
                break
    
    # Find last token index whose end reaches/exceeds char_end, then +1 (exclusive)
    end_idx = None
    for i, (s, e) in enumerate(token_positions):
        if e >= char_end:
            end_idx = i + 1
            break

    if start_idx is None or end_idx is None or start_idx >= end_idx:
        raise ValueError("Could not map char span to token span")
    
    return start_idx, end_idx


def get_token_positions(text: str) -> list[Tuple[int, int]]:
    """
    Get character positions for each token in a space-separated text.
    
    Args:
        text: Input string with tokens separated by spaces.
    
    Returns:
        List of (start, end) character positions for each token.
    """
    tokens = text.split(" ")
    pos = 0
    token_positions = []
    for tok in tokens:
        start = pos
        end = pos + len(tok)
        token_positions.append((start, end))
        pos = end + 1  # account for the space
    return token_positions


def find_best_analysis_overlap(
    sorted_analyses: list,
    tok_start: int,
    tok_end: int,
) -> Optional[int]:
    """Return the sorted-index of the analysis with the most token overlap, or None."""
    best_overlap = 0
    best_idx = None
    for si, (_oi, a) in enumerate(sorted_analyses):
        a_start = a.start or 0
        a_end = a.end or 0
        overlap = max(0, min(tok_end, a_end) - max(tok_start, a_start))
        if overlap > best_overlap:
            best_overlap = overlap
            best_idx = si
    return best_idx


def expand_gap_range(
    token_analysis_idx: list[int],
    tok_idx: int,
) -> Tuple[int, int]:
    """Expand a single gap token to its full contiguous unanalyzed range."""
    gs = tok_idx
    while gs > 0 and token_analysis_idx[gs - 1] < 0:
        gs -= 1
    ge = tok_idx + 1
    while ge < len(token_analysis_idx) and token_analysis_idx[ge] < 0:
        ge += 1
    return gs, ge


def find_overlapping_analyses(
    analyses: list,
    tok_start: int,
    tok_end: int,
) -> list[tuple]:
    """Return (index, analysis, human_added) tuples for analyses overlapping the token range."""
    result = []
    for i, a in enumerate(analyses or []):
        if not (a.end <= tok_start or a.start >= tok_end):
            human_added = (getattr(a, "metadata", {}) or {}).get("human_added", False)
            result.append((i, a, human_added))
    return result
