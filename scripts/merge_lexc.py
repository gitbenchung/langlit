#!/usr/bin/env python3
"""
merge_lexc.py — Merge pipe-format and clean/down-format lexc files.

Takes the pipe file as the authoritative base format.  For entries that exist
in both files, enriches the pipe entry's ! comment with the (typically richer)
comment from the down file.  Entries unique to the down file are converted to
pipe format and appended.  A diff report is generated for human review.

Usage
-----
    python scripts/merge_lexc.py \\
        languages/LANG/fst/grammar_dediacritized.lexc \\
        languages/LANG/fst/grammar_dediacritized_down.lexc \\
        -o languages/LANG/fst/grammar_dediacritized_unified.lexc \\
        --report merge_report.txt \\
        [--dry-run]
"""

import re
import sys
import argparse
from collections import OrderedDict
from typing import NamedTuple, Optional, List, Tuple, Dict, Set

# ━━ Regex patterns ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LEXICON_HDR  = re.compile(r'^\s*LEXICON\s+(\S+)')
MULTICHAR_HDR = re.compile(r'^\s*Multichar_Symbols\s*$', re.I)
PIPE_SURF    = re.compile(r'\|[^+\[\]@\s;]+')   # |surface in pipe format
FLAG_DIA     = re.compile(r'@[^@]+@')            # @OP.FEAT.VAL@ flags


# ━━ Data structures ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class Entry(NamedTuple):
    upper:   str   # upper-side string
    lower:   str   # lower-side string ('' or '0' = epsilon)
    cont:    str   # continuation class
    comment: str   # raw text after ';' (may include ' ! ...')
    raw:     str   # original full line


class LexcFile(NamedTuple):
    preamble:  List[str]       # lines before Multichar_Symbols
    multichar: List[str]       # lines in Multichar_Symbols section
    sections:  OrderedDict     # name → (header_line, items: list[Entry|str])


# ━━ Normalisation helpers ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def norm_key(e: Entry) -> Tuple[str, str, str]:
    """Key for cross-format matching.

    Strips pipe surfaces from upper (``TAG|surf`` → ``TAG``), but
    **keeps** flag diacritics so that entries that differ only in their
    flag context (e.g. ``@P.NM.TRUE@[NM]`` vs ``@P.NM.TRUE@@P.NMTYPE.PA@[NM]``)
    remain distinct.  Lower-side flags are stripped only for epsilon
    detection (both ``@FLAG@0`` and ``@FLAG@`` map to epsilon).
    """
    u      = PIPE_SURF.sub('', e.upper).strip()          # pipes gone, flags kept
    bare_lo = FLAG_DIA.sub('', e.lower).strip()
    lo     = '' if bare_lo in ('0', '') else bare_lo
    return (u, lo, e.cont)


def fuzzy_key(e: Entry) -> Tuple[str, str]:
    """Less-strict key: strips **both** pipes and flags from upper,
    ignores lower form.  Used to surface cross-strategy conflicts
    (e.g. pipe-embedded ``be|so`` vs flag-gated ``@P.PLURAL.FALSE@be``)."""
    u = FLAG_DIA.sub('', PIPE_SURF.sub('', e.upper)).strip()
    return (u, e.cont)


def _comment_body(c: str) -> str:
    """Extract descriptive text from a comment string."""
    m = re.search(r'!\s*(.*)', c)
    return m.group(1).strip() if m else ''


def richer_comment(pc: str, dc: str) -> str:
    """Return whichever comment has more descriptive text."""
    pt, dt = _comment_body(pc), _comment_body(dc)
    if not dt:
        return pc
    if not pt:
        return dc
    return dc if len(dt) >= len(pt) else pc


def _set_comment(raw: str, new_comment: str) -> str:
    """Replace the comment (everything after ';') in a raw entry line."""
    idx = raw.find(';')
    if idx < 0:
        return raw
    return raw[:idx + 1] + new_comment


# ━━ Pipe-format conversion ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

_ENTRY_COL = 40   # target column for continuation class


def _fmt(upper: str, lower: str, cont: str, comment: str) -> str:
    """Build a formatted lexc entry line."""
    form = f"{upper}:{lower}"
    pad  = max(2, _ENTRY_COL - 4 - len(form))
    return f"    {form}{' ' * pad}{cont} ;{comment}"


def to_pipe_line(e: Entry) -> str:
    """Convert a clean-format Entry to a pipe-format line."""
    # Already pipe
    if '|' in e.upper:
        return e.raw

    # ε:ε continuation-only
    if not e.upper and not e.lower:
        return e.raw

    bare_lo = FLAG_DIA.sub('', e.lower).strip()

    # Epsilon lower → no pipe embedding; normalise to :0
    if bare_lo in ('0', ''):
        flags_lo = ''.join(FLAG_DIA.findall(e.lower))
        new_lower = (flags_lo + '0') if flags_lo else '0'
        return _fmt(e.upper, new_lower, e.cont, e.comment)

    # Non-epsilon: embed surface in upper via |
    flags_u = ''.join(FLAG_DIA.findall(e.upper))
    bare_u  = FLAG_DIA.sub('', e.upper).strip()
    surface = bare_lo

    if bare_u.endswith('+'):
        new_bare = bare_u[:-1] + '|' + surface + '+'
    else:
        new_bare = bare_u + '|' + surface

    new_upper = flags_u + new_bare
    return _fmt(new_upper, e.lower, e.cont, e.comment)


# ━━ Parser ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _parse_entry(line: str) -> Optional[Entry]:
    """Try to parse *line* as a lexc entry.  Returns None on failure."""
    s    = line.rstrip('\n')
    bare = s.strip()
    if not bare or bare.startswith('!') or ';' not in s:
        return None

    semi   = s.index(';')
    before = s[:semi].strip()
    after  = s[semi + 1:]

    tokens = before.split()
    if not tokens:
        return None
    if len(tokens) == 1:
        # continuation-only (ε:ε → CONT)
        return Entry('', '', tokens[0], after, s)

    cont = tokens[-1]
    form = ' '.join(tokens[:-1])
    if ':' in form:
        ci = form.index(':')
        return Entry(form[:ci], form[ci + 1:], cont, after, s)
    return Entry(form, form, cont, after, s)


def parse_file(path: str) -> LexcFile:
    """Parse a .lexc file into structured sections."""
    with open(path) as f:
        lines = f.readlines()

    preamble:  List[str] = []
    multichar: List[str] = []
    sections:  OrderedDict = OrderedDict()
    state    = 'pre'
    cur_name: Optional[str] = None
    cur_hdr  = ''
    cur_items: list = []

    def _flush():
        nonlocal cur_name, cur_hdr, cur_items
        if cur_name is not None:
            sections[cur_name] = (cur_hdr, cur_items)
        cur_name = None; cur_hdr = ''; cur_items = []

    for line in lines:
        s    = line.rstrip('\n')
        bare = s.strip()

        if MULTICHAR_HDR.match(bare):
            _flush(); state = 'multi'
            multichar.append(s); continue

        m = LEXICON_HDR.match(bare)
        if m:
            _flush(); state = 'lex'
            cur_name = m.group(1); cur_hdr = s; cur_items = []
            continue

        if   state == 'pre':   preamble.append(s)
        elif state == 'multi': multichar.append(s)
        elif state == 'lex':
            e = _parse_entry(line)
            cur_items.append(e if e else s)

    _flush()
    return LexcFile(preamble, multichar, sections)


# ━━ Multichar merge ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _sym_name(line: str) -> Optional[str]:
    bare = line.strip()
    if not bare or bare.startswith('!') or MULTICHAR_HDR.match(bare):
        return None
    return bare.split()[0]


def merge_multichar(pipe_mc: List[str], down_mc: List[str],
                    report: List[str]) -> List[str]:
    """Union multichar symbols; enrich comments from down."""
    # Index pipe symbols
    pipe_syms: Dict[str, int] = {}
    for i, ln in enumerate(pipe_mc):
        sym = _sym_name(ln)
        if sym:
            pipe_syms[sym] = i

    # Index down symbols
    down_sym_lines: Dict[str, str] = {}
    for ln in down_mc:
        sym = _sym_name(ln)
        if sym:
            down_sym_lines[sym] = ln

    out = list(pipe_mc)

    # Enrich matching symbol comments
    for sym, idx in pipe_syms.items():
        if sym in down_sym_lines:
            p_parts = out[idx].split('!', 1)
            d_parts = down_sym_lines[sym].split('!', 1)
            if len(d_parts) > 1 and (
                    len(p_parts) <= 1 or
                    len(d_parts[1].strip()) > len(p_parts[1].strip())):
                before = p_parts[0].rstrip()
                out[idx] = f"{before}  ! {d_parts[1].strip()}"

    # Add symbols unique to down
    extras = [(sym, ln) for sym, ln in down_sym_lines.items()
              if sym not in pipe_syms]
    if extras:
        out.append('')
        out.append('! --- Additional symbols from down lexc ---')
        for sym, ln in extras:
            out.append(ln)
            report.append(f"MULTICHAR ADDED: {sym}")

    return out


# ━━ Section merge ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _build_maps(items):
    emap: Dict[Tuple, Entry]       = {}
    fmap: Dict[Tuple, List[Entry]] = {}
    for it in items:
        if isinstance(it, Entry):
            k  = norm_key(it)
            emap[k] = it               # last-wins if dup keys
            fk = fuzzy_key(it)
            fmap.setdefault(fk, []).append(it)
    return emap, fmap


def merge_section(sec_name: str, pipe_items: list, down_items: list,
                  report: List[str]) -> List[str]:
    """Merge a single LEXICON section.  Returns output lines."""
    down_emap, down_fmap = _build_maps(down_items)
    matched: Set[Tuple] = set()          # norm_keys consumed from down
    out: List[str] = []

    for it in pipe_items:
        if isinstance(it, str):
            out.append(it)
            continue

        k = norm_key(it)
        if k in down_emap:
            matched.add(k)
            de = down_emap[k]
            new_c = richer_comment(it.comment, de.comment)
            if new_c != it.comment:
                out.append(_set_comment(it.raw, new_c))
                report.append(
                    f'ENRICHED [{sec_name}] {it.upper}:{it.lower} → '
                    f'"{_comment_body(new_c)}"')
            else:
                out.append(it.raw)
        else:
            out.append(it.raw)
            # fuzzy check for conflict reporting
            fk = fuzzy_key(it)
            if fk in down_fmap:
                for de in down_fmap[fk]:
                    dk = norm_key(de)
                    if dk not in matched:
                        report.append(
                            f'CONFLICT [{sec_name}] '
                            f'pipe={it.upper}:{it.lower} vs '
                            f'down={de.upper}:{de.lower} ({it.cont})')
                        matched.add(dk)

    # Add unmatched down entries
    additions = [de for k, de in down_emap.items() if k not in matched]
    if additions:
        out.append('')
        out.append('! --- Entries added from down lexc ---')
        for de in additions:
            out.append(to_pipe_line(de))
            body = _comment_body(de.comment)
            report.append(
                f'ADDED [{sec_name}] {de.upper}:{de.lower} {de.cont}'
                f'  {body or "(no comment)"}')

    return out


# ━━ Main merge ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def merge(pipe_path: str, down_path: str, out_path: str,
          report_path: Optional[str] = None, dry_run: bool = False):

    pipe = parse_file(pipe_path)
    down = parse_file(down_path)
    report: List[str] = []
    out:    List[str] = []

    # ── Preamble ──
    out.extend(pipe.preamble)

    # ── Multichar symbols ──
    out.extend(merge_multichar(pipe.multichar, down.multichar, report))

    # ── Lexicon sections ──
    down_used: Set[str] = set()

    for sec_name, (hdr, items) in pipe.sections.items():
        out.append('')
        out.append(hdr)
        down_items = []
        if sec_name in down.sections:
            down_used.add(sec_name)
            _, down_items = down.sections[sec_name]
        out.extend(merge_section(sec_name, items, down_items, report))

    # Sections only in down
    for sec_name, (hdr, items) in down.sections.items():
        if sec_name not in down_used:
            n = sum(1 for it in items if isinstance(it, Entry))
            out.append('')
            out.append('! --- Section from down lexc (not in pipe) ---')
            out.append(hdr)
            for it in items:
                out.append(it.raw if isinstance(it, Entry) else it)
            report.append(f'SECTION ADDED: {sec_name} ({n} entries)')

    # ── Write ──
    merged_text = '\n'.join(out) + '\n'
    report_text = '\n'.join(report) + '\n' if report else ''
    tags = ('ENRICHED', 'ADDED', 'CONFLICT', 'SECTION ADDED', 'MULTICHAR ADDED')
    counts = {t: sum(1 for r in report if r.startswith(t)) for t in tags}

    if dry_run:
        print('=== MERGE REPORT ===')
        print(report_text)
        print(f'Would write {len(out)} lines to {out_path}')
    else:
        with open(out_path, 'w') as f:
            f.write(merged_text)
        print(f'Wrote {len(out)} lines → {out_path}')
        if report_path:
            with open(report_path, 'w') as f:
                f.write(report_text)
            print(f'Report → {report_path}')

    print(f'\nSummary: {counts}')
    return report


# ━━ CLI ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    ap = argparse.ArgumentParser(
        description='Merge pipe-format and clean/down-format lexc files')
    ap.add_argument('pipe', help='Pipe-format lexc (canonical base)')
    ap.add_argument('down', help='Clean/down-format lexc')
    ap.add_argument('-o', '--output', required=True,
                    help='Output file path')
    ap.add_argument('-r', '--report', default=None,
                    help='Diff-report file path')
    ap.add_argument('--dry-run', action='store_true',
                    help='Print report only; do not write files')
    args = ap.parse_args()
    merge(args.pipe, args.down, args.output, args.report, args.dry_run)


if __name__ == '__main__':
    main()
