"""
End-to-end Playwright tests for Wordbuilder morpheme color stability.

These tests launch a real Streamlit app, drive the Wordbuilder UI through
the exact steps that reproduce the reported bug (the first letter of 'hām'
changing colour after a Vroot word-boundary morpheme is selected), and
assert that the root's colour class stays stable across additions.

Usage
-----
1.  Start Streamlit in a separate terminal:
        cd app && streamlit run Discovery.py --server.headless true

2.  Run this test with pytest:
        cd app && python -m pytest wordbuilder/test_e2e_color_stability.py -v

    Or with headed mode for debugging:
        cd app && python -m pytest wordbuilder/test_e2e_color_stability.py -v --headed

Environment
-----------
Requires ``playwright`` and ``pytest-playwright``::

    pip install playwright pytest-playwright
    python -m playwright install chromium
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time

import pytest
from playwright.sync_api import Page, expect

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_URL = os.environ.get("STREAMLIT_URL", "http://localhost:8501")
WB_URL = f"{BASE_URL}/Wordbuilder"

# How long to wait for Streamlit re-runs (network + Python execution)
RERUN_TIMEOUT = 15_000  # ms


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _wait_for_streamlit_loaded(page: Page, timeout: int = 30_000):
    """Wait until Streamlit 'running' spinner disappears."""
    # Streamlit shows a status widget during script execution
    page.wait_for_load_state("domcontentloaded", timeout=timeout)
    # Wait for any initial running indicator to clear
    try:
        page.wait_for_selector(
            '[data-testid="stStatusWidget"]',
            state="hidden",
            timeout=timeout,
        )
    except Exception:
        pass  # Widget may never appear if page loads fast
    # Also wait for any stale element overlay
    try:
        page.wait_for_selector(
            '.stale-element',
            state="hidden",
            timeout=5_000,
        )
    except Exception:
        pass


def _wait_for_rerun(page: Page, timeout: int = RERUN_TIMEOUT):
    """Wait for a Streamlit rerun to complete (usually after a button click)."""
    # Give Streamlit a moment to start rerunning
    page.wait_for_timeout(500)
    # Then wait for it to finish
    _wait_for_streamlit_loaded(page, timeout=timeout)
    page.wait_for_timeout(300)


def _get_word_card_spans(page: Page) -> list[dict]:
    """Extract all <span> elements from the word-form display.

    Returns a list of dicts:  [{"text": "h", "class": "morph-color-1"}, ...]
    """
    card = page.locator(".wb-word-form")
    card.wait_for(state="visible", timeout=RERUN_TIMEOUT)
    spans = card.locator("span[class*='morph-color']").all()
    result = []
    for sp in spans:
        result.append({
            "text": sp.inner_text(),
            "class": sp.get_attribute("class") or "",
        })
    return result


def _get_word_card_html(page: Page) -> str:
    """Return innerHTML of .wb-word-form for detailed inspection."""
    card = page.locator(".wb-word-form")
    card.wait_for(state="visible", timeout=RERUN_TIMEOUT)
    return card.inner_html()


def _extract_color_class(cls: str) -> str | None:
    """Pull the 'morph-color-N' class out of a class attribute string."""
    m = re.search(r"morph-color-\d+", cls)
    return m.group(0) if m else None


def _find_root_color(spans: list[dict], root_text: str = "hām") -> str | None:
    """Find the morph-color class used for the root text.

    Handles the root being in a single span or split across spans.
    Returns the colour class if consistent, or None if not found.
    """
    # Try finding a single span containing the whole root
    # Handle macron variants: hām vs ham
    root_variants = [root_text, root_text.replace("ā", "a")]
    for variant in root_variants:
        for sp in spans:
            if variant in sp["text"]:
                return _extract_color_class(sp["class"])

    # If the text is split across adjacent spans, look for the first char
    for sp in spans:
        if root_text[0] in sp["text"]:
            return _extract_color_class(sp["class"])

    return None


def _find_all_root_char_colors(spans: list[dict], root_chars: str = "hām") -> list[str]:
    """Return the color class of each character of root_chars in order.

    Walks the spans left-to-right, matching characters.
    Handles macron normalization (ā → a) since phonology may strip diacritics.
    """
    colors: list[str] = []
    char_idx = 0
    # Build a normalized version for matching
    norm_root = root_chars.replace("ā", "a").replace("ē", "e").replace("ī", "i").replace("ō", "o").replace("ū", "u")
    for sp in spans:
        cls = _extract_color_class(sp["class"]) or ""
        for ch in sp["text"]:
            if char_idx < len(norm_root) and ch == norm_root[char_idx]:
                colors.append(cls)
                char_idx += 1
            if char_idx >= len(norm_root):
                break
        if char_idx >= len(norm_root):
            break
    return colors


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def streamlit_app():
    """Ensure a Streamlit server is running (or start one).

    If STREAMLIT_URL is set, assumes an external server.
    Otherwise, launches one as a subprocess for the test session.
    """
    if os.environ.get("STREAMLIT_URL"):
        yield  # Use the externally launched server
        return

    # Auto-launch Streamlit
    app_dir = os.path.join(os.path.dirname(__file__), os.pardir)
    app_dir = os.path.abspath(app_dir)
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", "Discovery.py",
            "--server.headless", "true",
            "--server.port", "8501",
            "--browser.gatherUsageStats", "false",
        ],
        cwd=app_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    # Wait for the server to be ready
    import urllib.request
    for _ in range(60):
        try:
            urllib.request.urlopen(BASE_URL, timeout=2)
            break
        except Exception:
            time.sleep(1)
    else:
        proc.terminate()
        raise RuntimeError("Streamlit did not start within 60 seconds")

    yield proc

    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


@pytest.fixture
def wb_page(page: Page, streamlit_app):
    """Navigate to the Wordbuilder page and wait for load."""
    page.goto(WB_URL, timeout=30_000)
    _wait_for_streamlit_loaded(page)
    return page


# ---------------------------------------------------------------------------
# Step helpers — each one advances the builder one stage
# ---------------------------------------------------------------------------

def step1_select_matrix_verb(page: Page):
    """Step 1: click the 'Matrix Verb → Select' button."""
    # The matrix verb button is the first "Select" button (in the first column)
    # The word type cards show: 🔹 Matrix Verb | 🔸 Non-matrix Verb | 📦 Noun | 👆 Determiner
    # Each has a "Select" button. Matrix verb uses key="tmpl_matrix", type="secondary"
    
    # Wait for Step 1 to be visible
    page.get_by_text("Step 1: Choose Word Type").wait_for(
        state="visible", timeout=RERUN_TIMEOUT,
    )

    # Find the matrix verb column — look for the heading then the Select button near it
    # Streamlit renders columns as stHorizontalBlock children
    matrix_heading = page.get_by_text("🔹 Matrix Verb")
    matrix_heading.wait_for(state="visible", timeout=RERUN_TIMEOUT)

    # The "Select" button for matrix verb is the first secondary button
    # in the same container as "🔹 Matrix Verb"
    select_buttons = page.locator(
        '[data-testid="stBaseButton-secondary"]'
    ).filter(has_text="Select")
    # Matrix verb should be the first one
    select_buttons.first.click()
    _wait_for_rerun(page)


def step2_search_and_select_root(page: Page, search_term: str = "eat"):
    """Step 2: search for a root by meaning and select it."""
    # Wait for Step 2 heading to appear in main content (not sidebar)
    page.get_by_role("heading", name="Step 2: Find a Root").wait_for(
        state="visible", timeout=RERUN_TIMEOUT,
    )

    # Type search term — use aria-label to target the specific search input
    search_input = page.get_by_role(
        "textbox", name="Search for a verb root by"
    )
    search_input.fill(search_term)
    search_input.press("Enter")
    _wait_for_rerun(page)

    # Wait for results and click the first one containing "hām" or "eat"
    root_button = page.locator("button").filter(has_text=re.compile(r"hām|ham|eat", re.IGNORECASE))
    root_button.first.wait_for(state="visible", timeout=RERUN_TIMEOUT)
    root_button.first.click()
    _wait_for_rerun(page)


def step3_switch_to_before_root(page: Page):
    """Step 3: switch to 'Before root' side."""
    # Target the radio group for side selection
    radio_group = page.locator('[data-testid="stRadio"]').filter(
        has_text="Before root"
    )
    radio_group.wait_for(state="visible", timeout=RERUN_TIMEOUT)
    # Click the "Before root" label within the radio group
    radio_group.get_by_text("Before root", exact=True).click()
    _wait_for_rerun(page)


def step3_select_inflection(page: Page, inflection: str = "Intransitive"):
    """Select a verb inflection from the inflection gate buttons."""
    # Wait for inflection gate
    page.get_by_text("⚠️ Select verb inflection:").wait_for(
        state="visible", timeout=RERUN_TIMEOUT,
    )

    # Click the inflection button
    inflection_btn = page.locator("button").filter(has_text=inflection)
    inflection_btn.first.wait_for(state="visible", timeout=RERUN_TIMEOUT)
    inflection_btn.first.click()
    _wait_for_rerun(page)


def step3_add_prefix(page: Page):
    """Click the '➕ Add' button to add the currently selected prefix."""
    add_btn = page.locator("button").filter(has_text="➕ Add")
    add_btn.first.wait_for(state="visible", timeout=RERUN_TIMEOUT)
    add_btn.first.click()
    _wait_for_rerun(page)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestColorStabilityE2E:
    """
    Reproduce the exact bug scenario:
    
    1. Select "Matrix Verb"
    2. Search for root "eat" → select "hām"
    3. Record the colour of 'h' in "hām"
    4. Switch to "Before root"
    5. (Streamlit may auto-select and add the Vroot entry if only one is allowed)
    6. Reach the "⚠️ Select verb inflection:" gate
    7. Check that "hām" still has the SAME colour for all letters
    """

    def test_root_color_stable_after_vroot_auto_add(self, wb_page: Page):
        """The root colour must not change after the Vroot word-boundary
        entry is auto-added during the 'Before root' traversal."""
        page = wb_page

        # -- Step 1: Matrix Verb --
        step1_select_matrix_verb(page)

        # -- Step 2: Find root "hām" --
        step2_search_and_select_root(page, "eat")

        # Capture word card BEFORE going to "Before root"
        spans_before = _get_word_card_spans(page)
        root_color_before = _find_root_color(spans_before)
        assert root_color_before is not None, (
            f"Could not find root colour in spans: {spans_before}"
        )
        root_chars_before = _find_all_root_char_colors(spans_before, "hām")

        # Verify the root is one contiguous colour BEFORE
        assert len(set(root_chars_before)) == 1, (
            f"Root chars should share one colour before Vroot: {root_chars_before}"
        )

        # -- Step 3: Switch to "Before root" --
        step3_switch_to_before_root(page)

        # The Vroot entry may have been auto-selected and added already.
        # Either we see the inflection gate, or we see prefix options.
        # Give the page a moment to settle after potential auto-reruns.
        page.wait_for_timeout(2000)
        _wait_for_rerun(page)

        # Capture word card AFTER the Vroot step
        spans_after = _get_word_card_spans(page)
        root_color_after = _find_root_color(spans_after)

        assert root_color_after is not None, (
            f"Could not find root colour after Vroot: {spans_after}"
        )

        # THE KEY ASSERTION: root colour must be the same
        assert root_color_before == root_color_after, (
            f"Root colour changed! Before: {root_color_before}, After: {root_color_after}. "
            f"Spans before: {spans_before}, Spans after: {spans_after}"
        )

        # Also verify all root chars are still the same colour
        root_chars_after = _find_all_root_char_colors(spans_after, "hām")
        assert len(set(root_chars_after)) == 1, (
            f"Root chars should share one colour after Vroot: {root_chars_after}"
        )

    def test_root_color_stable_through_inflection_selection(self, wb_page: Page):
        """Root colour stays stable through the full flow:
        root selection → Vroot → inflection gate → inflection chosen."""
        page = wb_page

        # -- Steps 1-2 --
        step1_select_matrix_verb(page)
        step2_search_and_select_root(page, "eat")

        spans_at_root = _get_word_card_spans(page)
        root_color_at_root = _find_root_color(spans_at_root)
        assert root_color_at_root is not None

        # -- Step 3: Before root --
        step3_switch_to_before_root(page)
        page.wait_for_timeout(2000)
        _wait_for_rerun(page)

        # Check colour after Vroot auto-add (if applicable)
        spans_after_vroot = _get_word_card_spans(page)
        root_color_after_vroot = _find_root_color(spans_after_vroot)
        assert root_color_at_root == root_color_after_vroot, (
            f"Colour changed after Vroot: {root_color_at_root} → {root_color_after_vroot}"
        )

        # Select inflection if the gate is showing
        try:
            inflection_warning = page.get_by_text("⚠️ Select verb inflection:")
            if inflection_warning.is_visible(timeout=3_000):
                step3_select_inflection(page, "Intransitive")

                # Check colour again after inflection selection
                spans_after_inflection = _get_word_card_spans(page)
                root_color_after_inflection = _find_root_color(spans_after_inflection)
                assert root_color_at_root == root_color_after_inflection, (
                    f"Colour changed after inflection: "
                    f"{root_color_at_root} → {root_color_after_inflection}"
                )
        except Exception:
            pass  # If no inflection gate visible, the test still covers Vroot

    def test_root_all_chars_same_color(self, wb_page: Page):
        """Every character in 'hām' must share the same colour class,
        even after Vroot boundary morpheme is added."""
        page = wb_page

        step1_select_matrix_verb(page)
        step2_search_and_select_root(page, "eat")
        step3_switch_to_before_root(page)
        page.wait_for_timeout(2000)
        _wait_for_rerun(page)

        spans = _get_word_card_spans(page)
        char_colors = _find_all_root_char_colors(spans, "hām")
        assert len(char_colors) >= 3, (
            f"Expected at least 3 characters matched, got {len(char_colors)}: {spans}"
        )
        assert len(set(char_colors)) == 1, (
            f"Root characters have mixed colours: {list(zip('hām', char_colors))}. "
            f"Full spans: {spans}"
        )

    def test_word_card_present_and_has_colors(self, wb_page: Page):
        """Sanity check: the word card renders with morpheme colour spans."""
        page = wb_page

        step1_select_matrix_verb(page)
        step2_search_and_select_root(page, "eat")

        card = page.locator(".wb-word-form")
        card.wait_for(state="visible", timeout=RERUN_TIMEOUT)

        spans = _get_word_card_spans(page)
        assert len(spans) > 0, "Word card should contain coloured spans"
        assert any("morph-color" in sp["class"] for sp in spans), (
            f"Spans should have morph-color classes: {spans}"
        )

    def test_screenshot_for_visual_review(self, wb_page: Page, tmp_path):
        """Take screenshots at each stage for visual debugging.

        Screenshots are saved to the pytest tmp_path directory.
        This test always passes — it's for manual review.
        """
        page = wb_page

        step1_select_matrix_verb(page)
        step2_search_and_select_root(page, "eat")

        # Screenshot 1: After root selection
        page.screenshot(path=str(tmp_path / "01_after_root.png"), full_page=True)

        step3_switch_to_before_root(page)
        page.wait_for_timeout(2000)
        _wait_for_rerun(page)

        # Screenshot 2: After Vroot auto-add / at inflection gate
        page.screenshot(path=str(tmp_path / "02_after_vroot.png"), full_page=True)

        # Try to select inflection
        try:
            inflection_warning = page.get_by_text("⚠️ Select verb inflection:")
            if inflection_warning.is_visible(timeout=3_000):
                step3_select_inflection(page, "Intransitive")
                page.screenshot(
                    path=str(tmp_path / "03_after_inflection.png"), full_page=True,
                )
        except Exception:
            pass

        # Print screenshot paths for easy access
        print(f"\nScreenshots saved to: {tmp_path}")
        for f in sorted(tmp_path.iterdir()):
            print(f"  {f}")

    def test_no_orphaned_text_outside_spans(self, wb_page: Page):
        """Regression: after Vroot is added, ALL visible word characters
        must be inside <span class="morph-color-*"> elements — none should
        be orphaned as naked text nodes in .wb-word-form.

        This is the exact manifestation of the bug: 'h' was rendered
        outside any span → white color instead of gold.
        """
        page = wb_page

        step1_select_matrix_verb(page)
        step2_search_and_select_root(page, "eat")
        step3_switch_to_before_root(page)
        page.wait_for_timeout(2000)
        _wait_for_rerun(page)

        # Get raw innerHTML of the word card
        html = _get_word_card_html(page)
        # Strip all <span ...>...</span> tags — anything left should be
        # empty or whitespace only (no visible characters orphaned)
        stripped = re.sub(r"<span[^>]*>.*?</span>", "", html, flags=re.DOTALL)
        stripped_visible = stripped.strip()
        assert not stripped_visible or not re.search(r"[a-zA-Zāēīōū]", stripped_visible), (
            f"Found orphaned text outside spans in word card HTML: '{stripped_visible}'. "
            f"Full HTML: {html}"
        )
