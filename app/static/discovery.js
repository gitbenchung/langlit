/*
 * Discovery page client-side handlers.
 *
 * Loaded once per page render via stc.html().  All handlers guard against
 * double-binding so re-execution on Streamlit reruns is harmless.
 *
 * Sections:
 *   1. IGT cell click delegation  (analysis + gap cells → hidden Streamlit buttons)
 *   2. Tag-pill click filter      (client-side card highlight/dim)
 *   3. Hidden-button sweep        (collapse marker-button columns)
 *   4. Keyboard shortcuts         (←/→ nav, N next-incomplete, E edit, G gold)
 *   5. Sticky nav bar             (pin the nav row to viewport top)
 */
(function () {
  var doc = window.parent.document;

  /* ── 1. IGT cell click delegation ────────────────────────── */
  if (doc._igtDelegateHandler) {
    doc.removeEventListener('click', doc._igtDelegateHandler);
  }
  doc._igtDelegateHandler = function (e) {
    var cell = e.target.closest && e.target.closest('.igt-clickable[data-aidx]');
    if (cell) {
      var aidx = cell.getAttribute('data-aidx');
      var btns = doc.querySelectorAll('button');
      for (var i = 0; i < btns.length; i++) {
        if (btns[i].textContent.indexOf('⌀s' + aidx + '⌀') >= 0) {
          btns[i].click();
          return;
        }
      }
      return;
    }
    var gcell = e.target.closest && e.target.closest('.igt-clickable[data-tidx]');
    if (gcell) {
      var tidx = gcell.getAttribute('data-tidx');
      var btns = doc.querySelectorAll('button');
      for (var i = 0; i < btns.length; i++) {
        if (btns[i].textContent.indexOf('⌁g' + tidx + '⌁') >= 0) {
          btns[i].click();
          return;
        }
      }
    }
  };
  doc.addEventListener('click', doc._igtDelegateHandler);

  /* ── 2. Tag-pill click filter ────────────────────────────── */
  if (doc._tagPillHandler) {
    doc.removeEventListener('click', doc._tagPillHandler, true);
  }
  doc._tagPillHandler = function (e) {
    var el = e.target.closest && e.target.closest('.interp-feat-tag');
    if (!el) return;
    e.preventDefault();
    e.stopPropagation();
    var tag = el.getAttribute('data-tag');
    if (!tag) return;
    var allPills = doc.querySelectorAll('.interp-feat-tag[data-tag="' + tag + '"]');
    var isActive = el.classList.contains('tag-active');
    for (var p = 0; p < allPills.length; p++) {
      if (isActive) allPills[p].classList.remove('tag-active');
      else allPills[p].classList.add('tag-active');
    }
    var barPills = doc.querySelectorAll('.tag-bar-pill.tag-active');
    var activeTags = [];
    for (var b = 0; b < barPills.length; b++) {
      activeTags.push(barPills[b].getAttribute('data-tag'));
    }
    var cards = doc.querySelectorAll('.interp-card[data-tags]');
    for (var c = 0; c < cards.length; c++) {
      var cardTags = cards[c].getAttribute('data-tags');
      var match = activeTags.length === 0;
      if (!match) {
        match = true;
        for (var t = 0; t < activeTags.length; t++) {
          if (cardTags.indexOf(activeTags[t]) < 0) { match = false; break; }
        }
      }
      if (activeTags.length === 0) {
        cards[c].classList.remove('tag-match', 'tag-dim');
      } else if (match) {
        cards[c].classList.add('tag-match');
        cards[c].classList.remove('tag-dim');
      } else {
        cards[c].classList.add('tag-dim');
        cards[c].classList.remove('tag-match');
      }
    }
  };
  doc.addEventListener('click', doc._tagPillHandler, true);

  /* ── 3. Hidden-button sweep ──────────────────────────────── */
  function sweep() {
    doc.querySelectorAll('.igt-clickable').forEach(function (c) {
      c.style.cursor = 'pointer';
    });
    var allBtns = doc.querySelectorAll('button');
    for (var b = 0; b < allBtns.length; b++) {
      var txt = allBtns[b].textContent || '';
      var isMarker =
        (txt.indexOf('⌀s') >= 0 && txt.lastIndexOf('⌀') > txt.indexOf('⌀s')) ||
        (txt.indexOf('⌁g') >= 0 && txt.lastIndexOf('⌁') > txt.indexOf('⌁g'));
      if (isMarker) {
        var el = allBtns[b];
        for (var up = 0; up < 8; up++) {
          if (!el.parentElement) break;
          el = el.parentElement;
          if (el.getAttribute && el.getAttribute('data-testid') === 'stHorizontalBlock') {
            el.style.cssText =
              'height:0!important;overflow:hidden!important;margin:0!important;' +
              'padding:0!important;position:absolute!important;width:0!important;';
            break;
          }
        }
      }
    }
  }
  sweep();
  setTimeout(sweep, 200);
  setTimeout(sweep, 600);
  setTimeout(sweep, 1500);

  if (typeof MutationObserver !== 'undefined') {
    var _sweepObs = new MutationObserver(function () { sweep(); });
    _sweepObs.observe(doc.body, { childList: true, subtree: true });
    setTimeout(function () { _sweepObs.disconnect(); }, 5000);
  }

  /* ── 4. Keyboard shortcuts ───────────────────────────────── */
  if (doc._kbdHandler) {
    doc.removeEventListener('keydown', doc._kbdHandler);
  }
  doc._kbdHandler = function (e) {
    var tag = (e.target || {}).tagName || '';
    if (['INPUT', 'TEXTAREA', 'SELECT'].indexOf(tag) >= 0) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    var key = e.key;
    var btns = doc.querySelectorAll('button');
    if (key === 'ArrowLeft' || key === 'h') {
      for (var i = 0; i < btns.length; i++) {
        if (btns[i].textContent.indexOf('◀️') >= 0 && !btns[i].disabled) { btns[i].click(); return; }
      }
    }
    if (key === 'ArrowRight' || key === 'l') {
      for (var i = 0; i < btns.length; i++) {
        if (btns[i].textContent.indexOf('▶️') >= 0 && !btns[i].disabled) { btns[i].click(); return; }
      }
    }
    if (key === 'n' || key === 'N') {
      for (var i = 0; i < btns.length; i++) {
        if (btns[i].textContent.indexOf('Next incomplete') >= 0 && !btns[i].disabled) { btns[i].click(); return; }
      }
    }
    if (key === 'e' || key === 'E') {
      for (var i = 0; i < btns.length; i++) {
        if (btns[i].textContent.indexOf('✏️') >= 0 && !btns[i].disabled) { btns[i].click(); return; }
      }
    }
    if (key === 'g' || key === 'G') {
      for (var i = 0; i < btns.length; i++) {
        var t = btns[i].textContent || '';
        if ((t.indexOf('⭐ Gold') >= 0 || t.indexOf('⭐ ✕') >= 0) && !btns[i].disabled) {
          btns[i].click(); return;
        }
      }
    }
  };
  doc.addEventListener('keydown', doc._kbdHandler);

  /* ── 5. Sticky nav bar ───────────────────────────────────── */
  (function () {
    var allBtns = doc.querySelectorAll('button');
    for (var i = 0; i < allBtns.length; i++) {
      if (allBtns[i].textContent.indexOf('◀️') >= 0) {
        var el = allBtns[i];
        for (var up = 0; up < 12; up++) {
          if (!el.parentElement) break;
          el = el.parentElement;
          if (el.getAttribute && el.getAttribute('data-testid') === 'stHorizontalBlock') {
            el.style.position = 'sticky';
            el.style.top = '0';
            el.style.zIndex = '999';
            el.style.background = 'var(--background-color, white)';
            el.style.paddingTop = '6px';
            el.style.paddingBottom = '4px';
            el.style.borderBottom = '1px solid rgba(240,136,62,0.12)';
            el.style.backdropFilter = 'blur(8px)';
            break;
          }
        }
        break;
      }
    }
  })();

  /* Self-collapse: hide this iframe */
  try { var fr = window.frameElement; if (fr) { fr.style.display = 'none'; } } catch (x) {}
})();
