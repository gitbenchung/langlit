"""
Linguistic data models for morphological analysis.

Pure data structures -- no FST engine, no I/O.
FST-powered analysis lives in fst_engine.py.
"""

import dataclasses
from dataclasses import field
from typing import Iterable, Mapping, Any, Optional
from functools import cached_property
import re
import pickle

from util import remove_diacritics, replace_vowels_with_macrons, remove_punctuation


@dataclasses.dataclass(frozen=True)
class Morph:
    morphologics: str
    meaning: str


@dataclasses.dataclass(frozen=True)
class Constituent:
    morphologics: str
    meaning: str

    @cached_property
    def morphemes(self):
        m_parts = [x for x in self.morphologics.split("+") if x]
        g_parts = [x for x in self.meaning.split("+") if x]
        n = max(len(m_parts), len(g_parts))
        m_parts += [""] * (n - len(m_parts))
        g_parts += [""] * (n - len(g_parts))
        return [Morph(x, y) for x, y in zip(m_parts, g_parts)]


def _align_constituents(morphologics: str, meaning: str):
    """Split morphologics/meaning into aligned (morph_str, meaning_str) pairs.

    ``morphologics`` is authoritative for the number of constituents.
    ``_`` in ``meaning`` that doesn't correspond to a boundary in
    ``morphologics`` is treated as a literal character (e.g. ``be_able``,
    ``[S_3Sg]``).

    In FST output, ``+_`` marks a token boundary while ``_`` inside a
    morpheme name (e.g. ``tzaj_in``) is a multi-word joiner.  When
    ``+_`` is present we split on token boundaries first, then expand
    any multi-word morphemes by replicating the meaning across tokens.
    """
    import re

    # --- FST token-boundary aware split ---
    # +_ marks token boundaries; internal _ (e.g. tzaj_in) is a
    # multi-word morpheme joiner and should NOT be split as a boundary.
    if "+_" in morphologics:
        m_parts = re.split(r'(?<=\+)_', morphologics)
        g_parts = re.split(r'(?<=\+)_', meaning)
        if len(m_parts) == len(g_parts):
            result = []
            for mt, gt in zip(m_parts, g_parts):
                inner = mt.split('_')
                if len(inner) > 1:
                    for ip in inner:
                        result.append((ip, gt))
                else:
                    result.append((mt, gt))
            return result

    # --- plain _ split (non-FST or simple cases) ---
    m_parts = morphologics.split("_")
    n = len(m_parts)

    if n <= 1:
        return [(morphologics, meaning)]

    g_parts = meaning.split("_")
    if len(g_parts) == n:
        return list(zip(m_parts, g_parts))

    # --- morpheme-count alignment ---
    def _mcount(s):
        return len([x for x in s.split("+") if x]) or 1

    counts = [_mcount(mp) for mp in m_parts]
    total = sum(counts)

    all_g = meaning.split("+")
    # Strip leading _ from morpheme glosses (boundary marker artefact)
    all_g_clean = [g.lstrip("_") for g in all_g]
    all_g_clean = [g for g in all_g_clean if g]

    if len(all_g_clean) == total:
        result = []
        idx = 0
        for mp, cnt in zip(m_parts, counts):
            chunk = "+".join(all_g_clean[idx:idx + cnt])
            result.append((mp, chunk))
            idx += cnt
        return result

    # Multi-token morpheme with a single meaning (e.g. tzaj_in → [Iter]):
    # replicate the meaning across all token parts.
    if "_" not in meaning:
        return [(mp, meaning) for mp in m_parts]

    # --- fallback: maxsplit ---
    g_parts = meaning.split("_", n - 1)
    g_parts += [""] * (n - len(g_parts))
    return list(zip(m_parts, g_parts))


@dataclasses.dataclass(frozen=True)
class Interpretation:
    morphologics: str
    meaning: str

    @cached_property
    def constituents(self):
        return [Constituent(m, g) for m, g in _align_constituents(self.morphologics, self.meaning)]


@dataclasses.dataclass
class Annotation:
    interpretation: Interpretation
    index: int
    labels: Mapping[str, Any] = field(default_factory=dict)

    def set_label(self, label, value):
        self.labels[label] = value

    def delete_label(self, label):
        del self.labels[label]

    def reset_labels(self):
        self.labels = {}


@dataclasses.dataclass
class Analysis:
    surface: Optional[str] = None
    start: Optional[int] = None
    end: Optional[int] = None
    interpretations: Iterable[Interpretation] = frozenset()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    # NOTE: __post_init__ deliberately removed.  The old structures.py
    # auto-called self.get_analysis() here which triggered the FST engine.
    # Analysis is now a pure data container.  To populate interpretations
    # from the FST, use fst_engine.analyze_surface().

    @cached_property
    def observed_span(self):
        if self.surface is None:
            return []
        tokens = self.surface.split()[self.start:self.end]
        split = (self.metadata or {}).get("sub_token_split")
        if split and tokens:
            if split["part"] == "left":
                tokens[-1] = split["text"]
            elif split["part"] == "right":
                tokens[0] = split["text"]
        return tokens

    @cached_property
    def annotations(self) -> list[Annotation]:
        return list(Annotation(x, index=i) for i, x in enumerate(self.interpretations))

    def print_annotations(self):
        print("Surface: ", self.surface)
        print("Observed span: ", self.observed_span)
        print()
        for annotation in self.annotations:
            print(annotation.interpretation.morphologics)
            print(annotation.interpretation.meaning)
            print(annotation.labels)
            print()

    def get_annotation(self, index):
        return self.annotations[index]

    def prompt_annotations(self):
        self.print_annotations()
        index = str(input("Annotation index: "))
        label = input("Label: ")
        value = input("Value: ")
        self.get_annotation(index).annotate(label, value)

    def filter_annotations(gold_label="gold", gold_value=1):
        pass


@dataclasses.dataclass
class Stanza:
    surface: Optional[str] = None
    analyses: Optional[Iterable[Analysis]] = None

    # NOTE: __post_init__ deliberately removed.  The old structures.py
    # auto-called self.analyze_sentence() here which triggered the FST
    # engine.  To populate analyses from the FST, use
    # fst_engine.analyze_stanza().

    @cached_property
    def normalized_surface(self):
        return re.sub(r"[\?\.\:\;\,]", "", self.surface or "")


@dataclasses.dataclass
class Utterance:
    surface: str
    gloss: str
    stanza: Optional[Stanza] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @cached_property
    def normalized(self):
        return remove_diacritics(replace_vowels_with_macrons(remove_punctuation(self.surface.lower())))

    def assign_stanza(self, stanza):
        return stanza


CORPUS_SOURCE_TYPES = [
    "narrative", "elicitation", "conversation", "ritual",
    "song", "wordlist", "grammar_text", "other",
]

CORPUS_MEDIA = ["written", "oral", "signed"]


@dataclasses.dataclass
class Corpus:
    name: str = "main"
    description: str = ""
    source_type: str = ""
    date: str = ""
    speaker: str = ""
    citation: str = ""
    variety: str = ""
    medium: str = ""
    transcriber: str = ""
    license: str = ""
    notes: str = ""
    metadata: dict = field(default_factory=dict)
    data: Optional[list[Utterance]] = None

    def load_corpus(self, filename, as_pickle=True):
        if as_pickle:
            with open(filename, 'rb') as f:
                self.data = pickle.load(f)

    def save_corpus(self, filename, as_pickle=True):
        if as_pickle:
            with open(filename, 'wb') as f:
                pickle.dump(self.data, f)
