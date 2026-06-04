"""
FST (Finite State Transducer) engine for morphological analysis.

This module owns all interaction with HFST:
- Engine initialization and caching
- Surface-form analysis (Analysis population)
- Stanza-level sentence analysis

Data models live in models/linguistic.py; this module populates them.
"""

import re
import os
import tempfile
import contextvars
from pathlib import Path
from typing import Optional, TYPE_CHECKING
from functools import cached_property

try:
    from wurlitzer import pipes
except ImportError:
    pipes = None

if TYPE_CHECKING:
    from hfst import XfstCompiler, HfstTransducer

from models.linguistic import Analysis, Interpretation, Stanza

ENABLE_SPLIT_ANALYSIS: bool = True

# Regex for stripping HFST flag diacritics (e.g. @P.NMTYPE.NONE@) and
# special symbols (e.g. @_EPSILON_SYMBOL_@, @_IDENTITY_SYMBOL_@).
_FLAG_RE = re.compile(r'@[A-Z_][^@]*@')


# ------------------------------------------------------------------
# Engine singleton
# ------------------------------------------------------------------

_engine_cv = contextvars.ContextVar("engine", default=None)
_engine_instance: Optional["XfstCompiler"] = None
_inverted_fst: Optional["HfstTransducer"] = None
_generation_fst: Optional["HfstTransducer"] = None
_active_xfscript_path: Optional[Path] = None

try:
    from config import FST_SCRIPT_PATH as DEFAULT_FST_PATH
except ImportError:
    DEFAULT_FST_PATH = Path("./fst/grammar.xfscript")


def get_engine() -> Optional["XfstCompiler"]:
    """Return the cached HFST XfstCompiler, creating it on first call.

    Returns ``None`` if the ``hfst`` package is not installed.
    """
    global _engine_instance
    if _engine_instance is not None:
        return _engine_instance
    try:
        from hfst import XfstCompiler
    except ImportError:
        return None
    _engine_instance = XfstCompiler()
    _engine_cv.set(_engine_instance)
    return _engine_instance


def _build_inverted_fst(compiler: "XfstCompiler") -> Optional["HfstTransducer"]:
    """Extract the compiled FST from an XfstCompiler and return an inverted copy.

    The inverted transducer maps surface forms (lower tape) to analysis
    strings (upper tape), enabling direct ``lookup()`` without wurlitzer.

    Returns ``None`` if extraction fails (e.g. empty stack).
    """
    import hfst
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(suffix=".hfst")
        os.close(fd)
        compiler.parse_line(f"save stack {tmp_path}")
        if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) < 100:
            return None
        istr = hfst.HfstInputStream(tmp_path)
        # Read the last transducer on the stack (the final composed network).
        fst = None
        while not istr.is_eof():
            fst = istr.read()
        if fst is None:
            return None
        inv = hfst.HfstTransducer(fst)
        inv.invert()
        inv.remove_epsilons()
        inv.determinize()
        inv.minimize()
        return inv
    except Exception as e:
        print(f"Warning: Could not build inverted FST: {e}")
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def get_inverted_fst() -> Optional["HfstTransducer"]:
    """Return the cached inverted HfstTransducer for direct lookup.

    Falls back to ``None`` if the transducer hasn't been built yet.
    """
    return _inverted_fst


# ------------------------------------------------------------------
# Generation FST  (tags → surface, "down" direction)
# ------------------------------------------------------------------

def _resolve_down_xfscript(analysis_xfscript: Path) -> Optional[Path]:
    """Derive the generation (down) xfscript path from the analysis one.

    Convention: ``lang_dediacritized.xfscript`` → ``lang_dediacritized_down.xfscript``
    """
    name = analysis_xfscript.stem          # e.g. "lang_dediacritized"
    suffix = analysis_xfscript.suffix      # ".xfscript"
    down_path = analysis_xfscript.with_name(f"{name}_down{suffix}")
    return down_path if down_path.exists() else None


def _build_generation_fst(xfscript_path: Path) -> Optional["HfstTransducer"]:
    """Compile a generation-direction xfscript and return the transducer.

    The returned FST maps upper tape (tag strings) to lower tape (surface
    forms).  No inversion is needed — the down lexc already has
    ``tags:surface`` on upper:lower.

    Returns ``None`` if compilation fails.
    """
    import hfst
    tmp_path = None
    try:
        compiler = hfst.XfstCompiler()
        with open(xfscript_path, 'r', encoding='utf-8') as f:
            script = f.read()
        script_dir = str(Path(xfscript_path).resolve().parent)
        prev_cwd = os.getcwd()
        try:
            os.chdir(script_dir)
            compiler.parse_line(script)
        finally:
            os.chdir(prev_cwd)

        fd, tmp_path = tempfile.mkstemp(suffix=".hfst")
        os.close(fd)
        compiler.parse_line(f"save stack {tmp_path}")
        if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) < 100:
            return None
        istr = hfst.HfstInputStream(tmp_path)
        fst = None
        while not istr.is_eof():
            fst = istr.read()
        if fst is None:
            return None
        # No inversion — the transducer is already tags→surface.
        fst.remove_epsilons()
        return fst
    except Exception as e:
        print(f"Warning: Could not build generation FST: {e}")
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def get_generation_fst(force_reload: bool = False) -> Optional["HfstTransducer"]:
    """Return the cached generation HfstTransducer, building it lazily.

    The generation FST is compiled from the ``_down`` xfscript on first
    call.  This keeps the analysis engine init fast — the generation FST
    is only loaded when someone actually needs to generate.
    """
    global _generation_fst
    if not force_reload and _generation_fst is not None:
        return _generation_fst

    xfscript_path = _active_xfscript_path or DEFAULT_FST_PATH
    down_path = _resolve_down_xfscript(xfscript_path)
    if down_path is None:
        print(f"Warning: no generation xfscript found alongside {xfscript_path}")
        return None

    print(f"Building generation FST from {down_path.name} ...")
    _generation_fst = _build_generation_fst(down_path)
    if _generation_fst is not None:
        print("Generation FST ready (direct lookup for tags→surface)")
    else:
        print("Warning: generation FST build failed")
    return _generation_fst


def generate_via_fst(deep_form: str) -> list[str]:
    """Generate surface form(s) from an upper-tape (deep) tag string.

    Args:
        deep_form: The full upper-tape string, e.g.
            ``"[Intr][Ind][M][PRES][S.3Sg]+eat+[Comp]+"``

    Returns:
        List of surface strings (may have multiple due to optional
        phonological alternations). Empty list if FST is unavailable
        or no path matches.
    """
    fst = get_generation_fst()
    if fst is None:
        return []
    raw_results = fst.lookup(deep_form)
    # Strip flag diacritics / epsilon symbols and collect non-empty results.
    surfaces = []
    for output, _weight in raw_results:
        cleaned = _FLAG_RE.sub('', output)
        if cleaned:
            surfaces.append(cleaned)
    return surfaces


def get_fst_engine(
    xfscript_path: Optional[Path] = None,
    force_reload: bool = False,
) -> Optional["XfstCompiler"]:
    """Get the HFST XfstCompiler engine with an explicit script loaded.

    Provides the same API as the old fst_loader.get_fst_engine().
    Also builds a cached inverted HfstTransducer for fast, wurlitzer-free
    surface→analysis lookup.
    """
    global _engine_instance, _inverted_fst, _active_xfscript_path
    if xfscript_path is None:
        xfscript_path = DEFAULT_FST_PATH

    if not force_reload and _engine_instance is not None:
        return _engine_instance

    _active_xfscript_path = Path(xfscript_path)

    try:
        import hfst
        _engine_instance = hfst.XfstCompiler()
        with open(xfscript_path, 'r', encoding='utf-8') as f:
            script = f.read()
        # HFST resolves 'read lexc' paths relative to CWD, so
        # temporarily switch to the script's directory.
        script_dir = str(Path(xfscript_path).resolve().parent)
        prev_cwd = os.getcwd()
        try:
            os.chdir(script_dir)
            _engine_instance.parse_line(script)
        finally:
            os.chdir(prev_cwd)
        _engine_cv.set(_engine_instance)

        # Build the inverted transducer for fast wurlitzer-free lookup.
        _inverted_fst = _build_inverted_fst(_engine_instance)
        if _inverted_fst is not None:
            print("FST engine: inverted transducer ready (wurlitzer-free lookup)")
        else:
            print("FST engine: inverted transducer unavailable, using wurlitzer fallback")

        return _engine_instance
    except ImportError:
        print("Warning: hfst not installed")
        return None
    except Exception as e:
        print(f"Warning: Failed to load FST engine from {xfscript_path}: {e}")
        return None


def is_fst_available() -> bool:
    """Check if the FST engine is available."""
    return get_fst_engine() is not None


# ------------------------------------------------------------------
# Analysis helpers (extracted from structures.Analysis.get_analysis)
# ------------------------------------------------------------------

def _zigzag(seq):
    """Align and split interleaved morphologics|meaning tokens."""
    aligned = list(seq)
    for i in range(0, len(aligned) - 1, 2):
        left = aligned[i]
        right = aligned[i + 1] if i + 1 < len(aligned) else ""
        left_has_underscore = left.startswith("_")
        right_has_underscore = right.startswith("_")
        if left_has_underscore and not right_has_underscore and right:
            aligned[i + 1] = "_" + right
        elif right_has_underscore and not left_has_underscore and left:
            aligned[i] = "_" + left
    results = [], []
    for i, e in enumerate(aligned):
        results[i % 2].append(e)
    return "".join(results[0]), "".join(results[1])


def analyze_surface(
    input_string: Optional[str] = None,
    start: Optional[int] = None,
    end: Optional[int] = None,
    print_output: bool = False,
) -> Analysis:
    """Run FST analysis on a surface string and return a populated Analysis.

    Uses the inverted HfstTransducer for direct lookup when available
    (13x faster, no wurlitzer dependency). Falls back to wurlitzer-based
    XfstCompiler.parse_line('apply up') if the inverted FST is not ready.
    """
    eng = get_fst_engine()

    raw_tokens = (input_string or "").split()
    if start is not None or end is not None:
        span_tokens = raw_tokens[start:end]
    else:
        span_tokens = raw_tokens
    lookup_tokens = [t.replace("(", "").replace(")", "") for t in span_tokens]
    lookup_tokens = [t for t in lookup_tokens if t]
    surface = " ".join(lookup_tokens)

    # ── Get raw analysis strings ──
    inv = _inverted_fst
    if inv is not None:
        # Fast path: direct lookup on inverted transducer (no wurlitzer).
        raw_results = inv.lookup(surface)
        # Strip flag diacritics and collect non-empty outputs.
        interpretations_raw = [
            _FLAG_RE.sub('', output)
            for output, _weight in raw_results
        ]
    elif pipes is not None:
        # Fallback: wurlitzer-based capture of XfstCompiler C-level stdout.
        with pipes() as (out, err):
            eng.parse_line('up ' + surface)
        output = out.read()
        interpretations_raw = [
            line for line in output.split('\n') if line.strip()
        ]
    else:
        interpretations_raw = []

    if print_output:
        print(input_string)
        print("")
        print("INTERPRETATIONS:\n")

    unique_pairs = []
    non_plural_flag = False
    for interpretation in interpretations_raw:
        pairs = list(map(lambda x: _zigzag(x.split("|")), interpretation.split('+')))[:-1]
        subsurface = "+".join([re.sub("[A-Z]", "", x[1]) for x in pairs])
        gloss = "+".join([x[0] for x in pairs])
        if subsurface != '' or gloss != '':
            pair = Interpretation(morphologics=subsurface, meaning=gloss)
            unique_pairs.append(pair)
            if "<pl>" not in subsurface:
                non_plural_flag = True
        if print_output:
            print(subsurface, "\t", gloss)

    if non_plural_flag:
        unique_pairs = [x for x in unique_pairs if "<pl>" not in x.morphologics]

    return Analysis(
        surface=" ".join(raw_tokens),
        start=start,
        end=end,
        interpretations=frozenset(unique_pairs),
    )


# ------------------------------------------------------------------
# DP-based span analysis (single source of truth)
# ------------------------------------------------------------------

def analyze_spans(
    surface: str,
    max_window: int = 6,
    only_tokens: set[int] | None = None,
) -> list[Analysis]:
    """Run FST sliding-window analysis on *surface*.

    Uses dynamic programming to find the segmentation that maximises the
    number of tokens covered by *successful* FST analyses (i.e. spans with
    at least one interpretation).  Among segmentations with equal coverage,
    fewer / longer spans are preferred.

    Args:
        surface: The (transliterated, normalized) sentence string.
        max_window: Maximum number of consecutive tokens to try as one span.
        only_tokens: If given, only attempt analysis on windows that start at
                     a token index in this set. Used for gap-fill mode.

    Returns:
        List of Analysis objects with interpretations populated from the FST.
    """
    normalized = re.sub(r"[\?\.\:\;\,]", "", surface or "")
    tokens = normalized.split()
    n = len(tokens)
    paren_only = {i for i, t in enumerate(tokens) if not t.replace("(", "").replace(")", "")}

    # Phase 1: collect all FST results for every valid (start, end) pair.
    fst_results: dict[int, list[Analysis]] = {}
    for s in range(n):
        if s in paren_only:
            continue
        if only_tokens is not None and s not in only_tokens:
            continue
        end_limit = min(s + max_window, n) + 1
        for e in range(s + 1, end_limit):
            result = analyze_surface(normalized, s, e)
            if len(result.interpretations) > 0:
                fst_results.setdefault(s, []).append(result)

    # Phase 2: DP — find the segmentation maximising interpreted coverage.
    # Sentinel: -1 coverage is always worse than any real option, ensuring
    # every token gets at least an empty placeholder analysis.
    SENTINEL = (-1, 0, [])
    dp: list[tuple[int, int, list[Analysis]]] = [SENTINEL] * (n + 1)
    dp[n] = (0, 0, [])

    for s in reversed(range(n)):
        best = dp[s]

        # Option A: skip this token (emit empty single-token analysis)
        future = dp[s + 1]
        empty_a = Analysis(
            surface=normalized, start=s, end=s + 1,
            interpretations=frozenset(),
        )
        candidate = (future[0], future[1] - 1, [empty_a] + future[2])
        if _dp_better(candidate, best):
            best = candidate

        # Option B: use each successful FST span starting at s
        for a in fst_results.get(s, []):
            e = a.end
            future = dp[e]
            span_len = e - s
            candidate = (future[0] + span_len, future[1] - 1, [a] + future[2])
            if _dp_better(candidate, best):
                best = candidate

        dp[s] = best

    return dp[0][2]


# ------------------------------------------------------------------
# Sub-token split analysis
# ------------------------------------------------------------------

def _quick_fst_check(token: str) -> bool:
    inv = _inverted_fst
    if inv is not None:
        return bool(inv.lookup(token))
    return False


def _find_split_candidates(tokens, covered, min_part_len=2):
    candidates = {}
    for k, token in enumerate(tokens):
        if k in covered or len(token) < 2 * min_part_len:
            continue
        clean = token.replace("(", "").replace(")", "")
        if not clean or _quick_fst_check(clean):
            continue
        for i in range(min_part_len, len(clean) - min_part_len + 1):
            right = clean[i:]
            if _quick_fst_check(right):
                candidates.setdefault(k, []).append((i, clean[:i], right))
    return candidates


def _remap_split_analyses(analyses, k, split_at, left, right, orig_tok, original_surface):
    remapped = []
    for a in analyses:
        s = a.start or 0
        e = a.end or 0
        meta = dict(a.metadata) if a.metadata else {}

        if e <= k:
            remapped.append(Analysis(
                surface=original_surface, start=s, end=e,
                interpretations=a.interpretations, metadata=meta or None,
            ))
        elif s > k + 1:
            remapped.append(Analysis(
                surface=original_surface, start=s - 1, end=e - 1,
                interpretations=a.interpretations, metadata=meta or None,
            ))
        elif s <= k and e == k + 1:
            meta["sub_token_split"] = {
                "original_token": orig_tok, "token_index": k,
                "split_at": split_at, "part": "left", "text": left,
            }
            remapped.append(Analysis(
                surface=original_surface, start=s, end=k + 1,
                interpretations=a.interpretations, metadata=meta,
            ))
        elif s == k + 1:
            meta["sub_token_split"] = {
                "original_token": orig_tok, "token_index": k,
                "split_at": split_at, "part": "right", "text": right,
            }
            remapped.append(Analysis(
                surface=original_surface, start=k, end=e - 1,
                interpretations=a.interpretations, metadata=meta,
            ))
        elif s <= k and e > k + 1:
            meta["sub_token_split"] = {
                "original_token": orig_tok, "token_index": k,
                "split_at": split_at, "part": "left", "text": left,
            }
            remapped.append(Analysis(
                surface=original_surface, start=s, end=e - 1,
                interpretations=a.interpretations, metadata=meta,
            ))
        else:
            remapped.append(Analysis(
                surface=original_surface, start=s, end=e,
                interpretations=a.interpretations, metadata=meta or None,
            ))
    return remapped


def analyze_spans_with_splits(
    surface: str,
    max_window: int = 6,
    only_tokens: set[int] | None = None,
    enable_splits: bool | None = None,
) -> list[Analysis]:
    if enable_splits is None:
        enable_splits = ENABLE_SPLIT_ANALYSIS
    if not enable_splits:
        return analyze_spans(surface, max_window, only_tokens)

    normalized = re.sub(r"[\?\.\:\;\,]", "", surface or "")
    tokens = normalized.split()
    n = len(tokens)

    base_analyses = analyze_spans(surface, max_window, only_tokens)

    covered = set()
    for a in base_analyses:
        if a.interpretations:
            covered.update(range(a.start or 0, a.end or 0))

    if len(covered) >= n:
        return base_analyses

    candidates = _find_split_candidates(tokens, covered)
    if not candidates:
        return base_analyses

    best_analyses = base_analyses
    best_coverage = len(covered)

    for k, splits in candidates.items():
        for split_at, left_text, right_text in splits:
            retok = tokens[:k] + [left_text, right_text] + tokens[k + 1:]
            retok_surface = " ".join(retok)

            adj_only = None
            if only_tokens is not None:
                adj_only = set()
                for t in only_tokens:
                    if t < k:
                        adj_only.add(t)
                    elif t == k:
                        adj_only.add(k)
                        adj_only.add(k + 1)
                    else:
                        adj_only.add(t + 1)
            else:
                adj_only = {k, k + 1}
                for t in covered:
                    pass

            trial = analyze_spans(retok_surface, max_window, adj_only if only_tokens is not None else None)

            trial_covered = set()
            for a in trial:
                if a.interpretations:
                    trial_covered.update(range(a.start or 0, a.end or 0))

            if len(trial_covered) > best_coverage:
                remapped = _remap_split_analyses(
                    trial, k, split_at, left_text, right_text,
                    tokens[k], surface,
                )
                best_analyses = remapped
                best_coverage = len(trial_covered)

    return best_analyses


def _dp_better(a: tuple, b: tuple) -> bool:
    """Return True if segmentation *a* is strictly better than *b*.

    Comparison order:
      1. More interpreted-token coverage  (higher a[0])
      2. Fewer total spans                (higher a[1], since stored as negative)
    """
    if a[0] != b[0]:
        return a[0] > b[0]
    return a[1] > b[1]


# ------------------------------------------------------------------
# Overlap removal — keep only longest non-overlapping spans
# ------------------------------------------------------------------

def remove_overlapping_analyses(
    analyses: list[Analysis],
    label_scorer=None,
) -> list[Analysis]:
    """Keep only the longest non-overlapping analyses (greedy).

    When two analyses overlap (their token ranges intersect), keep the
    longer one.  Ties are broken by *label_scorer* (if provided), then by
    presence of interpretations, then by earlier start position.

    Args:
        analyses: List of Analysis objects (may contain overlaps).
        label_scorer: Optional callable ``(Analysis) -> bool`` returning True
            if the analysis has human labels that should be preferred.
            When called from the batch annotation pipeline this is
            ``_has_human_labels``; for plain FST analysis it can be omitted.
    """
    if not analyses:
        return []

    def _sort_key(a: Analysis):
        length = (a.end or 0) - (a.start or 0)
        has_labels = 1 if (label_scorer and label_scorer(a)) else 0
        has_interps = 1 if a.interpretations else 0
        return (-length, -has_labels, -has_interps, a.start or 0)

    sorted_analyses = sorted(analyses, key=_sort_key)
    claimed: set[int] = set()
    kept: list[Analysis] = []

    for a in sorted_analyses:
        span_tokens = set(range(a.start or 0, a.end or 0))
        overlap = span_tokens & claimed
        if overlap:
            split = (a.metadata or {}).get("sub_token_split")
            if split and overlap == {split["token_index"]}:
                comp_part = "left" if split["part"] == "right" else "right"
                if any(
                    (x.metadata or {}).get("sub_token_split", {}).get("part") == comp_part
                    and (x.metadata or {}).get("sub_token_split", {}).get("token_index") == split["token_index"]
                    for x in kept
                ):
                    claimed |= span_tokens
                    kept.append(a)
                    continue
            continue
        claimed |= span_tokens
        kept.append(a)

    kept.sort(key=lambda a: (a.start or 0, a.end or 0))
    return kept


# ------------------------------------------------------------------
# Stanza-level analysis (convenience wrapper)
# ------------------------------------------------------------------

def analyze_stanza(surface_string: str, max_window: int = 6, enable_splits: bool | None = None) -> Stanza:
    """Run FST analysis on every token window and return a populated Stanza.

    Uses dynamic programming (via analyze_spans) to find the segmentation
    that maximises the number of tokens covered by successful FST analyses.
    """
    analyses = analyze_spans_with_splits(surface_string, max_window=max_window, enable_splits=enable_splits)
    analyses = remove_overlapping_analyses(analyses)
    return Stanza(surface=surface_string, analyses=analyses)


# ------------------------------------------------------------------
# Convenience helpers (from old fst_loader.py)
# ------------------------------------------------------------------

def analyze_word(word: str, xfscript_path: Optional[Path] = None) -> list[str]:
    """Analyze a word using the FST engine (lookup_apply)."""
    eng = get_fst_engine(xfscript_path)
    if eng is None:
        return []
    try:
        result = eng.lookup_apply(word)
        return list(result) if result else []
    except Exception as e:
        print(f"Analysis error for '{word}': {e}")
        return []


def analyze_words(words: list[str], xfscript_path: Optional[Path] = None) -> dict[str, list[str]]:
    """Analyze multiple words using the FST engine."""
    eng = get_fst_engine(xfscript_path)
    if eng is None:
        return {w: [] for w in words}
    results = {}
    for word in words:
        try:
            result = eng.lookup_apply(word)
            results[word] = list(result) if result else []
        except Exception as e:
            print(f"Analysis error for '{word}': {e}")
            results[word] = []
    return results


def get_engine_fst(xfscript_path: Optional[Path] = None):
    """Get the compiled FST from the engine's stack."""
    eng = get_fst_engine(xfscript_path)
    if eng is None:
        return None
    try:
        return eng.peek()
    except Exception:
        return None
