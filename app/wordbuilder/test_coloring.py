"""Tests for the morpheme coloring engine.

Test data derived from the project lexc grammar to ensure correctness
with real linguistic data.  Each test case represents a plausible word-build
sequence through the finite-state lexicon.

Run with:  python -m pytest app/wordbuilder/test_coloring.py -v
"""

import sys, os

# Ensure the app directory is importable (mirrors the Streamlit path setup)
_app_dir = os.path.join(os.path.dirname(__file__), "..")
if _app_dir not in sys.path:
    sys.path.insert(0, _app_dir)

import pytest
from wordbuilder.coloring import (
    MorphemeInput,
    ColoredSpan,
    InfixSpec,
    clean_surface,
    colorize,
    build_word_html,
    build_tags_html,
)


# ===================================================================
# Surface cleaning tests
# ===================================================================

class TestCleanSurface:
    def test_empty(self):
        assert clean_surface("") == ""
        assert clean_surface("0") == ""
        assert clean_surface("#") == ""

    def test_simple_surface(self):
        assert clean_surface("hām") == "hām"

    def test_removes_flags(self):
        assert clean_surface("@R.NMTYPE.NONE@_ST") == "_"
        assert clean_surface("@R.POSTROOT.SIMPLE@PL") == ""
        assert clean_surface("@P.POSTROOT.S_2Pl@ja") == "ja"
        assert clean_surface("@P.DEMSTEM.1@pō") == "pō"

    def test_removes_specials_in_surface(self):
        assert clean_surface("naBV") == "na"
        assert clean_surface("wBC") == "w"
        assert clean_surface("_ACyajām") == "_yajām"
        assert clean_surface("_AVatāpamō") == "_atāpamō"
        assert clean_surface("_AChin") == "_hin"

    def test_removes_plus_and_pipe(self):
        assert clean_surface("naBV+") == "na"
        # The raw rhs field shouldn't normally have | but test robustness
        assert clean_surface("x|y") == "xy"

    def test_word_boundary_preserved(self):
        assert clean_surface("_wakō") == "_wakō"
        assert clean_surface("_ST") == "_"
        assert clean_surface("_pam") == "_pam"

    def test_internal_underscore(self):
        assert clean_surface("sajpām_pinapsā") == "sajpām_pinapsā"

    def test_braced_token(self):
        assert clean_surface("{PL}") == ""
        assert clean_surface("{BV}x") == "x"


# ===================================================================
# Colorize — simple verbs (no plural, no suffix)
# ===================================================================

class TestColorizeSimple:
    """Basic verb builds without plural infix or suffixes."""

    def test_intransitive_no_boundary(self):
        """'He eats' — [Intr][Ind][M][PRES][S_3Sg] eat

        VerbInflection    [Intr][Ind][M]:0                 (empty surface)
        PresentIntr…      [PRES][S_3Sg]|o+:o               (surface "o")
        Vroot             @R.NMTYPE.NONE@:@R.NMTYPE.NONE@ST (ST removed → "")
        V_stem            eat|hām:hām                       (root)
        V bridge          @R.POSTROOT.SIMPLE@:@R.POSTROOT…  (flags only → "")
        """
        morphemes = [
            MorphemeInput("0", "[Intr][Ind][M]"),
            MorphemeInput("o", "[PRES][S_3Sg]"),
            MorphemeInput("@R.NMTYPE.NONE@ST", ""),
            MorphemeInput("hām", "eat", is_root=True),
            MorphemeInput("@R.POSTROOT.SIMPLE@", ""),
        ]
        word, spans, tag_groups = colorize(morphemes)

        assert word == "ohām"
        assert spans == [ColoredSpan("o", 0), ColoredSpan("hām", 1)]
        assert len(tag_groups) == 1
        assert tag_groups[0] == [
            ("[Intr][Ind][M]", 0),
            ("[PRES][S_3Sg]", 0),
            ("eat", 1),
        ]

    def test_intransitive_with_word_boundary(self):
        """'I eat' — prefix with underscore variant of Vroot.

        Vroot  @R.NMTYPE.NONE@:@R.NMTYPE.NONE@_ST  (_ST → "_" → word boundary)
        """
        morphemes = [
            MorphemeInput("0", "[Intr][Ind][M]"),
            MorphemeInput("naBV", "[PRES][S_1Sg]"),
            MorphemeInput("@R.NMTYPE.NONE@_ST", ""),
            MorphemeInput("hām", "eat", is_root=True),
            MorphemeInput("@R.POSTROOT.SIMPLE@", ""),
        ]
        word, spans, tag_groups = colorize(morphemes)

        assert word == "na hām"
        assert spans == [
            ColoredSpan("na", 0),
            ColoredSpan(" ", -1),
            ColoredSpan("hām", 1),
        ]
        assert len(tag_groups) == 2
        assert tag_groups[0] == [("[Intr][Ind][M]", 0), ("[PRES][S_1Sg]", 0)]
        assert tag_groups[1] == [("eat", 1)]

    def test_transitive_verb(self):
        """'I know it' — [Trns][Ind][M] [S_1Sg][O_3Sg] know"""
        morphemes = [
            MorphemeInput("0", "[Trns][Ind][M]"),
            MorphemeInput("na", "[S_1Sg][O_3Sg]"),
            MorphemeInput("@R.NMTYPE.NONE@ST", ""),
            MorphemeInput("jō", "know", is_root=True),
            MorphemeInput("@R.POSTROOT.SIMPLE@", ""),
        ]
        word, spans, tag_groups = colorize(morphemes)

        assert word == "najō"
        assert spans == [ColoredSpan("na", 0), ColoredSpan("jō", 1)]
        assert len(tag_groups) == 1


# ===================================================================
# Colorize — with suffixes (word boundaries)
# ===================================================================

class TestColorizeWithSuffixes:

    def test_one_suffix(self):
        """Verb + causative suffix.
        VPostRoot_1  [Caus]|_wakō+:_wakō  (starts with _)
        """
        morphemes = [
            MorphemeInput("0", "[Intr][Ind][M]"),
            MorphemeInput("o", "[PRES][S_3Sg]"),
            MorphemeInput("@R.NMTYPE.NONE@ST", ""),
            MorphemeInput("hām", "eat", is_root=True),
            MorphemeInput("@R.POSTROOT.SIMPLE@", ""),
            MorphemeInput("_wakō", "[Caus]"),
        ]
        word, spans, tag_groups = colorize(morphemes)

        assert word == "ohām wakō"
        assert spans == [
            ColoredSpan("o", 0),
            ColoredSpan("hām", 1),
            ColoredSpan(" ", -1),
            ColoredSpan("wakō", 2),
        ]
        assert len(tag_groups) == 2
        assert tag_groups[1] == [("[Caus]", 2)]

    def test_two_suffixes(self):
        """Verb + causative + negative suffixes — two word boundaries."""
        morphemes = [
            MorphemeInput("o", "[PRES][S_3Sg]"),
            MorphemeInput("@R.NMTYPE.NONE@ST", ""),
            MorphemeInput("hām", "eat", is_root=True),
            MorphemeInput("@R.POSTROOT.SIMPLE@", ""),
            MorphemeInput("_wakō", "[Caus]"),
            MorphemeInput("_ACyajām", "[Neg]"),
        ]
        word, spans, tag_groups = colorize(morphemes)

        assert word == "ohām wakō yajām"
        assert spans == [
            ColoredSpan("o", 0),
            ColoredSpan("hām", 1),
            ColoredSpan(" ", -1),
            ColoredSpan("wakō", 2),
            ColoredSpan(" ", -1),
            ColoredSpan("yajām", 3),
        ]
        assert len(tag_groups) == 3

    def test_three_suffixes_chain(self):
        """ohām wakō pam yajām — Causative + Intensive + Negative."""
        morphemes = [
            MorphemeInput("o", "[PRES][S_3Sg]"),
            MorphemeInput("@R.NMTYPE.NONE@ST", ""),
            MorphemeInput("hām", "eat", is_root=True),
            MorphemeInput("@R.POSTROOT.SIMPLE@", ""),
            MorphemeInput("_wakō", "[Caus]"),
            MorphemeInput("_pam", "[Intns]"),
            MorphemeInput("_ACyajām", "[Neg]"),
        ]
        word, spans, tag_groups = colorize(morphemes)

        assert word == "ohām wakō pam yajām"
        # o(0) hām(1) ' '(-1) wakō(2) ' '(-1) pam(3) ' '(-1) yajām(4)
        assert len(spans) == 8
        assert len(tag_groups) == 4


# ===================================================================
# Colorize — plural infix
# ===================================================================

class TestColorizePlural:

    def test_plural_infix_mid_root(self):
        """Plural infix 'ak' at pos 1 in root 'hām' → 'hakām'."""
        morphemes = [
            MorphemeInput("0", "[Intr][Ind][M]"),
            MorphemeInput("oj", "[PRES][S_3Pl]"),
            MorphemeInput("@R.NMTYPE.NONE@ST", ""),
            MorphemeInput("hām", "eat", is_root=True),
            MorphemeInput("@R.POSTROOT.SIMPLE@PL", "[pl]"),
        ]
        word, spans, tag_groups = colorize(
            morphemes, plural_infix="ak", plural_position=1,
        )

        assert word == "ojhakām"
        assert spans == [
            ColoredSpan("oj", 0),
            ColoredSpan("h", 1),
            ColoredSpan("ak", 2),  # plural infix colour
            ColoredSpan("ām", 1),
        ]
        # [pl] tag must share the infix colour
        flat = [(t, c) for g in tag_groups for t, c in g]
        pl = [c for t, c in flat if "[pl]" in t.lower()]
        assert pl == [2]

    def test_plural_suffix_position(self):
        """Infix at end of root → effectively a suffix."""
        morphemes = [
            MorphemeInput("o", "[PRES][S_3Sg]"),
            MorphemeInput("hām", "eat", is_root=True),
            MorphemeInput("@R.POSTROOT.SIMPLE@PL", "[pl]"),
        ]
        word, spans, _ = colorize(
            morphemes, plural_infix="ak", plural_position=3,  # end of "hām"
        )

        assert word == "ohāmak"
        assert spans == [
            ColoredSpan("o", 0),
            ColoredSpan("hām", 1),
            ColoredSpan("ak", 2),
        ]

    def test_plural_with_suffix_and_boundary(self):
        """Plural infix + causative suffix with word boundary."""
        morphemes = [
            MorphemeInput("o", "[PRES][S_3Sg]"),
            MorphemeInput("@R.NMTYPE.NONE@ST", ""),
            MorphemeInput("hām", "eat", is_root=True),
            MorphemeInput("@R.POSTROOT.SIMPLE@PL", "[pl]"),
            MorphemeInput("_wakō", "[Caus]"),
        ]
        word, spans, tag_groups = colorize(
            morphemes, plural_infix="ak", plural_position=1,
        )

        assert word == "ohakām wakō"
        assert spans == [
            ColoredSpan("o", 0),
            ColoredSpan("h", 1),
            ColoredSpan("ak", 2),
            ColoredSpan("ām", 1),
            ColoredSpan(" ", -1),
            ColoredSpan("wakō", 3),
        ]
        # Three tag groups: pre-boundary, root+pl, suffix
        assert len(tag_groups) == 2

    def test_no_infix_selected_yet(self):
        """[pl] morpheme exists but no infix selected (plural_infix='')."""
        morphemes = [
            MorphemeInput("o", "[PRES][S_3Sg]"),
            MorphemeInput("hām", "eat", is_root=True),
            MorphemeInput("@R.POSTROOT.SIMPLE@PL", "[pl]"),
        ]
        word, spans, _ = colorize(morphemes)

        assert word == "ohām"
        # [pl] has empty surface but tags exist; no infix colour assigned
        flat_tags = [(t, c) for g in _ for t, c in g]
        assert ("[pl]", 1) in flat_tags  # inherits root colour

    def test_plural_tag_case_insensitive(self):
        """Regression: [Pl] (capital P) must also trigger infix insertion.

        The lexc multichar symbols declare ``[Pl]`` but entries use ``[pl]``.
        The colorize check must be case-insensitive.
        """
        for tag_variant in ["[pl]", "[Pl]", "[PL]"]:
            morphemes = [
                MorphemeInput("o", "[PRES][S_3Sg]"),
                MorphemeInput("hām", "eat", is_root=True),
                MorphemeInput("@R.POSTROOT.SIMPLE@PL", tag_variant),
            ]
            word, spans, _ = colorize(
                morphemes, plural_infix="ak", plural_position=1,
            )
            assert word == "ohakām", (
                f"tag '{tag_variant}' should trigger infix; got '{word}'"
            )
            assert any(sp.text == "ak" for sp in spans), (
                f"tag '{tag_variant}' should produce infix span; got {spans}"
            )


# ===================================================================
# Colorize — verb inflection gate (word boundary before root)
# ===================================================================

class TestColorizeVrootWordBoundary:
    """Regression: adding a Vroot entry with ``_ST`` (word boundary) must NOT
    change the colour of the root's first letter.

    Real scenario:
        - VerbInflection ``[Intr][Ind][M]:0`` (empty surface)
        - Subject prefix ``[PRES][S_3Sg]|o+:o``
        - Vroot gate ``@R.NMTYPE.NONE@:@R.NMTYPE.NONE@_ST`` (surface ``_``)
        - Root ``eat|hām:hām``

    Before the Vroot entry is added the root gets colour 1 (prefix is 0).
    After adding it, the root must stay at the *same* colour.
    """

    def test_root_color_stable_after_vroot_entry(self):
        """Root colour must not change when Vroot '_ST' word-boundary morpheme
        is inserted between prefix and root."""
        # --- BEFORE Vroot entry ---
        before = [
            MorphemeInput("0", "[Intr][Ind][M]"),
            MorphemeInput("o+", "[PRES][S_3Sg]"),
            MorphemeInput("hām", "eat", is_root=True),
        ]
        word_b, spans_b, tags_b = colorize(before)

        # The root must be a single contiguous span
        root_spans_b = [s for s in spans_b if "h" in s.text or "ā" in s.text or "m" in s.text]
        assert len(root_spans_b) == 1, (
            f"Before Vroot: root should be ONE span, got {root_spans_b}"
        )
        root_color_before = root_spans_b[0].color

        # --- AFTER Vroot entry (with word boundary '_') ---
        after = [
            MorphemeInput("0", "[Intr][Ind][M]"),
            MorphemeInput("o+", "[PRES][S_3Sg]"),
            MorphemeInput("@R.NMTYPE.NONE@_ST", ""),       # Vroot gate
            MorphemeInput("hām", "eat", is_root=True),
        ]
        word_a, spans_a, tags_a = colorize(after)

        # The root must still be a single contiguous span
        root_spans_a = [s for s in spans_a if "h" in s.text or "ā" in s.text or "m" in s.text]
        assert len(root_spans_a) == 1, (
            f"After Vroot: root should be ONE span, got {root_spans_a}"
        )
        root_color_after = root_spans_a[0].color

        # CRITICAL: root colour must be identical
        assert root_color_before == root_color_after, (
            f"Root colour changed from {root_color_before} to {root_color_after} "
            f"after adding Vroot word-boundary morpheme!"
        )

    def test_root_first_letter_same_color_as_rest(self):
        """After Vroot '_ST', the first letter 'h' must share colour with
        'ā' and 'm' — the whole root is one span."""
        morphemes = [
            MorphemeInput("0", "[Intr][Ind][M]"),
            MorphemeInput("o+", "[PRES][S_3Sg]"),
            MorphemeInput("@R.NMTYPE.NONE@_ST", ""),       # Vroot gate
            MorphemeInput("hām", "eat", is_root=True),
        ]
        word, spans, _ = colorize(morphemes)
        assert word == "o hām"

        # Find the span(s) that contain root characters
        root_chars = set("hām")
        root_spans = [s for s in spans if any(c in root_chars for c in s.text)]
        assert len(root_spans) == 1, (
            f"Root should be a single span, got {root_spans}"
        )
        assert root_spans[0].text == "hām"

    def test_vroot_no_space_variant(self):
        """Vroot without word boundary (``ST`` only, no ``_``) should also
        keep root in one colour."""
        morphemes = [
            MorphemeInput("0", "[Intr][Ind][M]"),
            MorphemeInput("o+", "[PRES][S_3Sg]"),
            MorphemeInput("@R.NMTYPE.NONE@ST", ""),  # no boundary
            MorphemeInput("hām", "eat", is_root=True),
        ]
        word, spans, _ = colorize(morphemes)
        assert word == "ohām"

        root_spans = [s for s in spans if "hām" in s.text]
        assert len(root_spans) == 1

    def test_vroot_a_stem_variant(self):
        """Vroot a-stem entry ``a_+`` with ``_ST`` → root keeps one colour."""
        morphemes = [
            MorphemeInput("0", "[Intr][Ind][M]"),
            MorphemeInput("o+", "[PRES][S_3Sg]"),
            MorphemeInput("@R.NMTYPE.NONE@a_ST", "[a]"),  # a-stem with boundary
            MorphemeInput("hām", "eat", is_root=True),
        ]
        word, spans, _ = colorize(morphemes)
        # After cleaning: "o" + "a_" + "hām" → chars: o(0) a(1) space(-1) h(2) ā(2) m(2)
        root_spans = [s for s in spans if "hām" in s.text]
        assert len(root_spans) == 1
        # 'a' should NOT share colour with 'hām'
        a_spans = [s for s in spans if s.text == "a"]
        if a_spans:
            assert a_spans[0].color != root_spans[0].color


# ===================================================================
# Colorize — determiners
# ===================================================================

class TestColorizeDeterminer:

    def test_simple_determiner(self):
        """Demonstrative 'apō' — [Prox][Anim_Sg]."""
        morphemes = [
            MorphemeInput("a", "[Prox]"),
            MorphemeInput("@P.DEMSTEM.1@pō", "[Anim_Sg]"),
        ]
        word, spans, tag_groups = colorize(morphemes)

        assert word == "apō"
        assert spans == [ColoredSpan("a", 0), ColoredSpan("pō", 1)]

    def test_determiner_with_suffix(self):
        """'atupōn' — [Prox][Neutr][Anim_Sg][O_S_1]."""
        morphemes = [
            MorphemeInput("a", "[Prox]"),
            MorphemeInput("tu", "[Neutr]"),
            MorphemeInput("@P.DEMSTEM.1@pō", "[Anim_Sg]"),
            MorphemeInput("@R.DEMSTEM.1@n", "[O_S_1]"),
        ]
        word, spans, tag_groups = colorize(morphemes)

        assert word == "atupōn"
        assert len(spans) == 4
        assert spans[0] == ColoredSpan("a", 0)
        assert spans[1] == ColoredSpan("tu", 1)
        assert spans[2] == ColoredSpan("pō", 2)
        assert spans[3] == ColoredSpan("n", 3)


# ===================================================================
# Colorize — edge cases
# ===================================================================

class TestColorizeEdge:

    def test_empty_input(self):
        word, spans, tag_groups = colorize([])
        assert word == ""
        assert spans == []
        assert tag_groups == []

    def test_all_empty_surfaces(self):
        """Only tags, no surface text at all."""
        morphemes = [
            MorphemeInput("0", "[Intr][Ind][M]"),
            MorphemeInput("0", "[PRES]"),
        ]
        word, spans, tag_groups = colorize(morphemes)
        assert word == ""
        assert spans == []
        # Tags still present, all inheriting colour 0
        assert tag_groups == [[("[Intr][Ind][M]", 0), ("[PRES]", 0)]]

    def test_phonology_callback(self):
        """Verify apply_phonology_fn is called and result is used."""
        morphemes = [
            MorphemeInput("abc", "T1", is_root=True),
        ]
        # Phonology that doubles the word
        word, spans, _ = colorize(
            morphemes,
            apply_phonology_fn=lambda s: s + s,
        )
        assert word == "abcabc"
        # Proportional fallback since lengths differ
        assert len(spans) >= 1
        assert "".join(sp.text for sp in spans) == "abcabc"

    def test_phonology_strips_leading_space_from_boundary(self):
        """Phonology that .strip()s must not orphan the first root char.

        Regression: Vroot ``_ST`` → ``" "`` + root ``hām`` = ``" hām"``.
        Phonology strips to ``"hām"`` — old code used proportional fallback
        which wrongly assigned ``"h"`` to the separator colour (-1), making
        it render outside any ``<span>``.
        """
        morphemes = [
            MorphemeInput("@R.NMTYPE.NONE@_ST", ""),    # Vroot word-boundary
            MorphemeInput("hām", "eat|hām", is_root=True),
        ]
        word, spans, _ = colorize(
            morphemes,
            apply_phonology_fn=lambda s: s.strip(),
        )
        assert word == "hām"
        # Root must be one contiguous span, all colour 0
        assert len(spans) == 1
        assert spans[0].text == "hām"
        assert spans[0].color == 0

        # And the HTML must wrap ALL letters
        html = build_word_html(spans)
        assert html == '<span class="morph-color-0">hām</span>'

    def test_phonology_strips_trailing_space(self):
        """Trailing boundary + phonology strip must not lose tail colour."""
        morphemes = [
            MorphemeInput("hām", "eat", is_root=True),
            MorphemeInput("_", ""),  # trailing boundary
        ]
        word, spans, _ = colorize(
            morphemes,
            apply_phonology_fn=lambda s: s.strip(),
        )
        assert word == "hām"
        assert len(spans) == 1
        assert spans[0].text == "hām"
        assert spans[0].color == 0


# ===================================================================
# HTML rendering tests
# ===================================================================

class TestBuildWordHtml:

    def test_simple_two_morphemes(self):
        spans = [
            ColoredSpan("na", 0),
            ColoredSpan(" ", -1),
            ColoredSpan("hām", 1),
        ]
        html = build_word_html(spans)
        assert 'morph-color-0' in html
        assert 'morph-color-1' in html
        assert ">na<" in html
        assert ">hām<" in html
        assert " " in html  # space between words

    def test_empty(self):
        assert build_word_html([]) == "\u2014"

    def test_dash_for_no_spans(self):
        """Empty span list should return em-dash."""
        assert build_word_html([]) == "\u2014"


class TestBuildTagsHtml:

    def test_with_glosses(self):
        groups = [
            [("[Intr]", 0), ("[Ind]", 0)],
            [("eat", 1)],
        ]
        glosses = {"[Intr]": "Intransitive Verb", "[Ind]": "Indicative Mood"}
        html = build_tags_html(groups, tag_glosses=glosses)
        assert "Intransitive Verb" in html
        assert "morph-color-0" in html
        assert "morph-color-1" in html

    def test_empty_groups(self):
        assert build_tags_html([]) == "Building\u2026"

    def test_non_tag_pattern(self):
        """Root lex form 'eat' should be coloured without tooltip."""
        groups = [[("eat", 1)]]
        html = build_tags_html(groups)
        assert "morph-color-1" in html
        assert ">eat<" in html
        assert "tag-with-tooltip" not in html


# ===================================================================
# InfixSpec-based tests (generic infix API)
# ===================================================================

class TestColorizeInfixSpec:
    """Test colorize() with the newer ``infixes=[InfixSpec(...)]`` API."""

    def test_infix_spec_equivalent_to_legacy_plural_params(self):
        """InfixSpec with [pl] should produce the same output as the
        legacy plural_infix/plural_position params."""
        morphemes = [
            MorphemeInput("0", "[Intr][Ind][M]"),
            MorphemeInput("oj", "[PRES][S_3Pl]"),
            MorphemeInput("@R.NMTYPE.NONE@ST", ""),
            MorphemeInput("hām", "eat", is_root=True),
            MorphemeInput("@R.POSTROOT.SIMPLE@PL", "[pl]"),
        ]
        # Legacy API
        word_legacy, spans_legacy, tags_legacy = colorize(
            morphemes, plural_infix="ak", plural_position=1
        )
        # New API
        word_new, spans_new, tags_new = colorize(
            morphemes,
            infixes=[InfixSpec(text="ak", position=1, tag_pattern="[pl]")],
        )
        assert word_legacy == word_new
        assert len(spans_legacy) == len(spans_new)
        for sl, sn in zip(spans_legacy, spans_new):
            assert sl.text == sn.text
            assert sl.color == sn.color

    def test_infix_spec_no_matching_tag(self):
        """InfixSpec with a tag that doesn't appear should be a no-op."""
        morphemes = [
            MorphemeInput("o", "[PRES][S_3Sg]"),
            MorphemeInput("hām", "eat", is_root=True),
        ]
        word_no_infix, _, _ = colorize(morphemes)
        word_with_bogus, _, _ = colorize(
            morphemes,
            infixes=[InfixSpec(text="XX", position=0, tag_pattern="[nonexistent]")],
        )
        assert word_no_infix == word_with_bogus

    def test_multiple_infix_specs(self):
        """Two InfixSpecs targeting different tags in the same word."""
        morphemes = [
            MorphemeInput("0", "[Intr][Ind][M]"),
            MorphemeInput("oj", "[PRES][S_3Pl]"),
            MorphemeInput("@R.NMTYPE.NONE@ST", ""),
            MorphemeInput("hām", "eat", is_root=True),
            MorphemeInput("@R.POSTROOT.SIMPLE@PL", "[pl]"),
            MorphemeInput("am", "[suf1]"),
        ]
        infixes = [
            InfixSpec(text="ak", position=1, tag_pattern="[pl]"),
            InfixSpec(text="X", position=0, tag_pattern="[suf1]"),
        ]
        word, spans, tags = colorize(morphemes, infixes=infixes)
        # Both infixes should get their own colours in the tag groups
        flat_tags = [(t, c) for g in tags for t, c in g]
        pl_colors  = [c for t, c in flat_tags if "[pl]" in t.lower()]
        suf1_colors = [c for t, c in flat_tags if "[suf1]" in t.lower()]
        assert len(pl_colors) == 1
        assert len(suf1_colors) == 1
        # The two infixes should have different colours
        assert pl_colors[0] != suf1_colors[0]

    def test_infix_spec_empty_text_ignored(self):
        """InfixSpec with empty text shouldn't change the word."""
        morphemes = [
            MorphemeInput("o", "[PRES][S_3Sg]"),
            MorphemeInput("hām", "eat", is_root=True),
            MorphemeInput("@R.POSTROOT.SIMPLE@PL", "[pl]"),
        ]
        word_base, _, _ = colorize(morphemes)
        word_empty_infix, _, _ = colorize(
            morphemes,
            infixes=[InfixSpec(text="", position=0, tag_pattern="[pl]")],
        )
        assert word_base == word_empty_infix
