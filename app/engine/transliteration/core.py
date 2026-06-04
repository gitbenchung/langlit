"""
Shared transliterator loading and transliteration functions.

This module provides:
- Lazy loading of the GraphTransliterator
- Transliteration helper functions
"""

from pathlib import Path
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from graphtransliterator import GraphTransliterator

# ---------- Configuration ----------

try:
    from config import TRANSLITERATOR_YAML_PATH as DEFAULT_TRANSLIT_FILE
except ImportError:
    DEFAULT_TRANSLIT_FILE = Path("./transliterators/translit.yaml")

# Module-level cache for the transliterator
_transliterator: Optional["GraphTransliterator"] = None
_translit_path: Optional[Path] = None


# ---------- Transliterator Loading ----------

def get_transliterator(
    yaml_path: Optional[Path] = None,
    force_reload: bool = False,
) -> Optional["GraphTransliterator"]:
    """
    Get the GraphTransliterator instance (cached).
    
    Args:
        yaml_path: Path to transliterator YAML file. Uses default if not provided.
        force_reload: Force reload even if already cached.
    
    Returns:
        GraphTransliterator instance or None if unavailable
    """
    global _transliterator, _translit_path
    
    if yaml_path is None:
        yaml_path = DEFAULT_TRANSLIT_FILE
    
    # Return cached if available and path matches
    if not force_reload and _transliterator is not None and _translit_path == yaml_path:
        return _transliterator
    
    try:
        from graphtransliterator import GraphTransliterator
        _transliterator = GraphTransliterator.from_yaml_file(str(yaml_path))
        _translit_path = yaml_path
        return _transliterator
    except ImportError:
        print("Warning: graphtransliterator not installed")
        return None
    except Exception as e:
        print(f"Warning: Failed to load transliterator from {yaml_path}: {e}")
        return None


def is_transliterator_available() -> bool:
    """Check if the transliterator is available."""
    return get_transliterator() is not None


# ---------- Transliteration Functions ----------

def transliterate(text: str, yaml_path: Optional[Path] = None) -> Optional[str]:
    """
    Transliterate text using the GraphTransliterator.
    
    Args:
        text: Text to transliterate
        yaml_path: Optional path to transliterator YAML
    
    Returns:
        Transliterated text or None if transliterator unavailable
    """
    translit = get_transliterator(yaml_path)
    if translit is None:
        return None
    
    try:
        return translit.transliterate(text)
    except Exception as e:
        print(f"Transliteration error: {e}")
        return None


def normalize_utterance(utterance: str, yaml_path: Optional[Path] = None) -> str:
    """
    Normalize an utterance by transliterating it.
    
    If transliteration fails, returns the original utterance.
    
    Args:
        utterance: Utterance text to normalize
        yaml_path: Optional path to transliterator YAML
    
    Returns:
        Normalized utterance text
    """
    result = transliterate(utterance, yaml_path)
    return result if result is not None else utterance


def transliterate_tokens(tokens: list[str], yaml_path: Optional[Path] = None) -> list[str]:
    """
    Transliterate a list of tokens.
    
    Args:
        tokens: List of tokens to transliterate
        yaml_path: Optional path to transliterator YAML
    
    Returns:
        List of transliterated tokens (original tokens where transliteration fails)
    """
    translit = get_transliterator(yaml_path)
    if translit is None:
        return tokens
    
    result = []
    for token in tokens:
        try:
            result.append(translit.transliterate(token))
        except Exception:
            result.append(token)
    return result


def safe_transliterate(text: str, yaml_path: Optional[Path] = None) -> str:
    """
    Safely transliterate text, returning original if any error occurs.
    
    This is a convenience function that never raises exceptions.
    
    Args:
        text: Text to transliterate
        yaml_path: Optional path to transliterator YAML
    
    Returns:
        Transliterated text or original on any failure
    """
    try:
        result = transliterate(text, yaml_path)
        return result if result is not None else text
    except Exception:
        return text
