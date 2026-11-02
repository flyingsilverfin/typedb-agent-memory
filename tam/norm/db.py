"""N2 in TypeDB: load memories with their normalised typed facets (tam/norm/norm.tql), and classify candidate pairs
with a fixed list of pre-registered TypeQL queries that mirror tam/norm/relate.py rule for rule.

The Python normaliser (values.py) writes the facets: atoms with typed attributes, polarity, token sets, cues, and
a few per-memory string sets that make cross-memory string tests joins (``old_prefix``: every prefix of a sentence
right after "from / instead of"; ``vtok_pfx``: prefixes of value words; ``v_prefix``: a version's prefix closure).
Everything the classifier *compares* is compared in TypeQL:

1. ``pairable``: per comparison stage (V: A's value vs B's value; TA: A's sentence vs B's value; TB: A's value vs
   B's sentence) the atom pairs that may be aligned (same kind; compatible dimension or version name), strict or not.
2. ``aligned``: the greedy one-to-one alignment of relate.align, as iterated inserts (strict pass, then loose; the
   i-th atom of A takes the lowest-ordinal free atom of B).
3. ``outcome`` of each aligned pair: EQ / EQV / FINER / COARSER / DIFF / BOUND, by ordered queries (first match wins).
4. ``feat``: per-candidate features (first DIFF pair is stale / from another value / a different date role; a side
   has unaligned atoms; residual token set relations; the negation's predicate matches ...).
5. per stage, the stage's result; the string comparison's result; then the final label by precedence.

Every step is an ordered list of ``match ...; not { already decided }; insert ...`` queries; the first query whose
pattern holds decides (TypeQL has no if/else, and query-local ``let`` markers inside disjunction branches crash
this server build, server/README.md).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable, Optional

from tam.norm.relate import _base_name
from tam.norm.values import Facets, OLD_MARKER, _clean, facets, squash, tokens
from tam.typedb import TypeDB, string_literal

SCHEMA_PATH = Path(__file__).with_name("norm.tql")
KINDS = ("bool", "clock", "date", "quantity", "status", "version")      # sorted: relate's N-<kind> picks the first
STAGES = {"V": "", "TA": "-text", "TB": "-text"}
STR_RULES = ("1", "1-items", "2", "3", "-old", "-cue-overlap", "4", "-cue", "5", "0", "6")
LABEL_ATTR = {"V": ("v_label", "v_rule"), "TA": ("ta_label", "ta_rule"), "TB": ("tb_label", "tb_rule")}


def _s(x: str) -> str:
    return string_literal(x)


def _f(x: float) -> str:
    r = repr(float(x))
    if "inf" in r or "nan" in r:
        raise ValueError(x)
    return r if ("." in r or "e" in r) else r + ".0"


# ------------------------------------------------------------------------------------------------ loading
def memory_insert(uid: str, f: Facets) -> str:
    """One insert query for a memory, its atoms and their holds links."""
    p = [f"$m isa memory, has mem_id {_s(uid)}, has polarity {_s(f.polarity)}, has canon {_s(f.canon)}",
         f"has mem_kind {_s(f.kind)}", f"has card {_s(f.card)}",
         f"has change_cue {str(f.change_cue).lower()}", f"has addition_cue {str(f.addition_cue).lower()}",
         f"has date_cue {str(f.date_cue).lower()}", f"has strong_cue {str(f.strong_cue).lower()}",
         f"has has_boolstat {str(any(a.kind in ('bool', 'status') for a in f.atoms)).lower()}",
         f"has n_items {len(set(f.items))}"]
    val = _clean(f.value).lower().strip()
    if val and len(val) >= 2:
        p.append(f"has value_low {_s(val)}")
    if f.said_date is not None:
        p.append(f"has said_min {_f(f.said_date.toordinal() * 1440)}")
    if f.event_date is not None:
        p.append(f"has event_hi {_f(f.event_date[1])}")
    for t in sorted(f.residual):
        p.append(f"has res {_s(t)}")
    for t in sorted(set(f.items)):
        p.append(f"has item {_s(t)}")
    for t in sorted(set(" ".join(f.items).split())):
        p.append(f"has itok {_s(t)}")
    for t in sorted(f.predicate):
        p.append(f"has pred {_s(t)}")
    words = {squash(t) for t in tokens(f.value)} - {""}
    for w in sorted(words):
        p.append(f"has vtok {_s(w)}")
    pf = {w[:k] for w in words if len(w) > 2 for k in range(1, len(w) + 1)}
    for w in sorted(pf):
        p.append(f"has vtok_pfx {_s(w)}")
    for x in sorted(old_prefixes(f.text)):
        p.append(f"has old_prefix {_s(x)}")
    for noun, nums in sorted(f.seq.items()):
        p.append(f"has seq_noun {_s(noun + '#')}")
        for n in sorted(nums):
            p.append(f"has seq {_s(f'{noun}#{n}')}")
    q = [", ".join(p) + ";"]
    for k, (a, src, ordv) in enumerate(_atoms(f)):
        aid = f"{uid}/a{k}"
        ap = [f"$a{k} isa atom, has atom_id {_s(aid)}, has a_kind {_s(a.kind)}, has a_role {_s(a.role)}",
              f"has a_src {_s(src)}"]
        if ordv is not None:
            ap.append(f"has a_ord {ordv}")
        if a.kind in ("quantity", "date", "clock"):
            ap += [f"has a_lo {_f(a.lo)}", f"has a_hi {_f(a.hi)}"]
        if a.kind == "quantity":
            dimclass = "bare" if a.dim == "bare" else ("count/" if "/" in a.dim else "count") \
                if a.dim.startswith("count:") else a.dim
            ap += [f"has a_num {_f(a.num if a.num is not None else a.lo)}", f"has a_step {_f(a.step)}",
                   f"has a_dim {_s(a.dim)}", f"has a_dimclass {_s(dimclass)}", f"has a_cmp {_s(a.cmp)}",
                   f"has a_mod {_s(a.mod or '-')}"]
        if a.kind == "version":
            key = ".".join(map(str, a.parts))
            ap += [f"has a_name {_s(a.name or '-')}", f"has a_base {_s(_base_name(a.name) if a.name else '-')}",
                   f"has v_key {_s(key)}"]
            for i in range(1, len(a.parts) + 1):
                ap.append(f"has v_prefix {_s('.'.join(map(str, a.parts[:i])))}")
            for i in range(3, len(a.name) + 1):
                ap.append(f"has a_name_pfx {_s(a.name[:i])}")
        if a.kind == "date":
            ap += [f"has a_prec {_s(a.prec)}", f"has a_qual {_s(a.qual or '-')}"]
            if a.prec == "minute":
                ap.append(f"has a_tod {_f(int(a.lo) % 1440)}")
        if a.kind in ("status", "bool"):
            ap.append(f"has a_label {_s(a.label)}")
        q.append(", ".join(ap) + ";")
        q.append(f"(owner: $m, atom: $a{k}) isa holds;")
    return "insert\n" + "\n".join(q)


def _atoms(f: Facets):
    """(atom, src, ordinal): the value's atoms (ordinal among the non-'from' ones) and the sentence's atoms that
    relate's text fallback uses (not 'from', not bare numbers; ordinal among them)."""
    out, i = [], 0
    for a in f.atoms:
        if a.role != "from":
            out.append((a, "value", i))
            i += 1
        else:
            out.append((a, "value", None))
    j = 0
    for t in f.text_atoms:
        if t.role != "from" and not (t.kind == "quantity" and t.dim == "bare"):
            out.append((t, "text", j))
            j += 1
    return out


def old_prefixes(text: str, cap: int = 300) -> set:
    """Every prefix of the sentence starting at a position right after an old-value marker (relate._mentions_old
    asks whether A's value occurs at such a position)."""
    low = _clean(text).lower()
    out = set()
    for p in range(len(low) + 1):
        if OLD_MARKER.search(low[max(0, p - 30):p]):
            for e in range(p + 1, min(len(low), p + cap) + 1):
                out.add(low[p:e])
    return out


# ------------------------------------------------------------------------------------------------ query library
CAND = "$c isa candidate, links (earlier: $A, later: $B);"


def _x(st: str, v: str = "$x") -> str:
    """The stage's A-side atom set."""
    if st == "TA":
        return f"(owner: $A, atom: {v}) isa holds; {v} has a_src \"text\";"
    return f"(owner: $A, atom: {v}) isa holds; {v} has a_src \"value\"; not {{ {v} has a_role \"from\"; }};"


def _y(st: str, v: str = "$y") -> str:
    if st == "TB":
        return f"(owner: $B, atom: {v}) isa holds; {v} has a_src \"text\";"
    return f"(owner: $B, atom: {v}) isa holds; {v} has a_src \"value\"; not {{ {v} has a_role \"from\"; }};"


def pairable_queries(st: str) -> list[str]:
    guard = f'not {{ $p0 isa pairable, links (cand: $c, left: $x, right: $y), has stage "{st}"; }};'
    ins = 'insert (cand: $c, left: $x, right: $y) isa pairable, has stage "%s", has strict %s;'
    head = f"match {CAND} {_x(st)} {_y(st)} {guard} "
    qs = []
    # quantities: strict = same dimension; loose = compatible dimension class (the text stages: no bare numbers)
    qs.append(head + '$x has a_kind "quantity", has a_dim $d; $y has a_kind "quantity", has a_dim $d; '
              'select $c, $x, $y; distinct; ' + ins % (st, "true"))
    if st == "V":
        loose = ('$x has a_dimclass $dx; $y has a_dimclass $dy; '
                 '{ $dx == $dy; } or { $dx == "bare"; } or { $dy == "bare"; }; ')
    else:
        loose = '$x has a_dimclass $dx; $y has a_dimclass $dy; $dx == $dy; '
    qs.append(head + '$x has a_kind "quantity", has a_dim $ex; $y has a_kind "quantity", has a_dim $ey; '
              '$ex != $ey; ' + loose + 'select $c, $x, $y; distinct; ' + ins % (st, "false"))
    # versions: strict = same name; loose = compatible names (one unknown, or the same base name)
    qs.append(head + '$x has a_kind "version", has a_name $n; $y has a_kind "version", has a_name $n; '
              'select $c, $x, $y; distinct; ' + ins % (st, "true"))
    qs.append(head + '$x has a_kind "version", has a_name $nx, has a_base $bx; '
              '$y has a_kind "version", has a_name $ny, has a_base $by; $nx != $ny; '
              '{ $bx == "-"; } or { $by == "-"; } or { $bx == $by; }; '
              'select $c, $x, $y; distinct; ' + ins % (st, "false"))
    for k in ("date", "clock", "status", "bool"):
        qs.append(head + f'$x has a_kind "{k}"; $y has a_kind "{k}"; select $c, $x, $y; distinct; '
                  + ins % (st, "true"))
    qs.append(head + '$x has a_kind "date", has a_prec "minute"; $y has a_kind "clock"; '
              'select $c, $x, $y; distinct; ' + ins % (st, "true"))
    qs.append(head + '$x has a_kind "clock"; $y has a_kind "date", has a_prec "minute"; '
              'select $c, $x, $y; distinct; ' + ins % (st, "true"))
    return qs


def align_query(st: str, i: int, strict: bool) -> str:
    s = ", has strict true" if strict else ""
    seq = i if strict else 1000 + i
    return (f"match {CAND} $x has a_ord {i}; "
            f'$p isa pairable, links (cand: $c, left: $x, right: $y), has stage "{st}"{s}; $y has a_ord $j; '
            f'not {{ $q isa aligned, links (cand: $c, left: $x), has stage "{st}"; }}; '
            f'not {{ $q2 isa aligned, links (cand: $c, right: $y), has stage "{st}"; }}; '
            f'not {{ $p2 isa pairable, links (cand: $c, left: $x, right: $y2), has stage "{st}"{s}; '
            f'$y2 has a_ord $j2; $j2 < $j; '
            f'not {{ $q3 isa aligned, links (cand: $c, right: $y2), has stage "{st}"; }}; }}; '
            f'select $c, $x, $y; distinct; '
            f'insert (cand: $c, left: $x, right: $y) isa aligned, has stage "{st}", has align_seq {seq};')


_Q = ('$x has a_kind "quantity", has a_lo $xl, has a_hi $xh, has a_cmp $xc, has a_num $xn, has a_step $xs; '
      '$y has a_kind "quantity", has a_lo $yl, has a_hi $yh, has a_cmp $yc, has a_num $yn, has a_step $ys; ')
_REQ = ('let $dl = abs($xl - $yl); let $ml = max(1.0, max(abs($xl), abs($yl))); let $tl = 0.000000001 * $ml; '
        'let $dh = abs($xh - $yh); let $mh = max(1.0, max(abs($xh), abs($yh))); let $th = 0.000000001 * $mh; '
        '$dl <= $tl; $dh <= $th; ')
_REQN = 'let $dn = abs($xn - $yn); let $mn = max(1.0, max(abs($xn), abs($yn))); let $tn = 0.000000001 * $mn; $dn <= $tn; '
_XB = '$xc != "="; $xc != "~"; '
_YB = '$yc != "="; $yc != "~"; '
_PTS = '$xl == $xh; $yl == $yh; let $d = abs($xl - $yl); '
_TOL = 'let $mm = max(abs($xl), abs($yl)); let $tol = 0.05 * $mm; $d <= $tol; '

# (outcome, condition) in the order relate.compare_atoms tests them
OUTCOME_RULES = [
    ("EQ", _Q + _XB + _YB + "$xc == $yc; " + _REQ),
    ("DIFF", _Q + _XB + _YB),
    ("BOUND", _Q + '{ ' + _XB + 'not { $y has a_cmp "<"; }; not { $y has a_cmp ">"; }; } or { ' + _YB +
     'not { $x has a_cmp "<"; }; not { $x has a_cmp ">"; }; };'),
    ("EQ", _Q + "$xc == $yc; " + _REQ + _REQN),
    ("EQV", _Q + "$xc == $yc; " + _REQ),
    ("FINER", _Q + '$xc == "~"; ' + _REQ),
    ("COARSER", _Q + _REQ),
    ("FINER", _Q + _PTS + '$xc == "~"; $yc != "~"; ' + _TOL),
    ("COARSER", _Q + _PTS + '$yc == "~"; $xc != "~"; ' + _TOL),
    ("EQV", _Q + _PTS + '{ $xc == "~"; } or { $yc == "~"; }; ' + _TOL),
    ("FINER", _Q + _PTS + '$ys < $xs; let $h = 0.5 * $xs + 0.000000000001; $d <= $h;'),
    ("COARSER", _Q + _PTS + '$xs < $ys; let $h = 0.5 * $ys + 0.000000000001; $d <= $h;'),
    ("DIFF", _Q + _PTS),
    ("FINER", _Q + '$xl <= $yl; $yh <= $xh;'),
    ("COARSER", _Q + '$yl <= $xl; $xh <= $yh;'),
    ("DIFF", _Q),
    ("EQ", '$x has a_kind "version", has v_key $k; $y has a_kind "version", has v_key $k;'),
    ("FINER", '$x has a_kind "version", has v_key $k; $y has a_kind "version", has v_prefix $k2; $k == $k2;'),
    ("COARSER", '$y has a_kind "version", has v_key $k; $x has a_kind "version", has v_prefix $k2; $k == $k2;'),
    ("DIFF", '$x has a_kind "version"; $y has a_kind "version";'),
    ("EQ", '$x has a_kind "date", has a_lo $xl, has a_hi $xh; $y has a_kind "date", has a_lo $yl, has a_hi $yh; '
           '$xl == $yl; $xh == $yh;'),
    ("FINER", '$x has a_kind "date", has a_lo $xl, has a_hi $xh; $y has a_kind "date", has a_lo $yl, has a_hi $yh; '
              '$xl <= $yl; $yh <= $xh;'),
    ("COARSER", '$x has a_kind "date", has a_lo $xl, has a_hi $xh; $y has a_kind "date", has a_lo $yl, '
                'has a_hi $yh; $yl <= $xl; $xh <= $yh;'),
    ("DIFF", '$x has a_kind "date"; $y has a_kind "date";'),
    ("EQ", '$x has a_kind "clock", has a_lo $xl; $y has a_kind "clock", has a_lo $yl; $xl == $yl;'),
    ("DIFF", '$x has a_kind "clock"; $y has a_kind "clock";'),
    ("EQ", '$x has a_kind "date", has a_tod $t; $y has a_kind "clock", has a_lo $u; $t == $u;'),
    ("EQ", '$y has a_kind "date", has a_tod $t; $x has a_kind "clock", has a_lo $u; $t == $u;'),
    ("DIFF", '{ $x has a_kind "date"; $y has a_kind "clock"; } or { $x has a_kind "clock"; $y has a_kind "date"; };'),
    ("EQ", '$x has a_label $l; $y has a_label $l;'),
    ("DIFF", '$x has a_label $l; $y has a_label $m;'),
]


def outcome_queries(st: str) -> list[str]:
    return [(f'match {CAND} $al isa aligned, links (cand: $c, left: $x, right: $y), has stage "{st}"; '
             f'not {{ $al has outcome $o0; }}; {cond} select $al; distinct; insert $al has outcome "{o}";')
            for o, cond in OUTCOME_RULES]


def _feat_q(cond: str, feat: str) -> str:
    return (f'match {CAND} not {{ $c has feat "{feat}"; }}; {cond} '
            f'select $c; distinct; insert $c has feat "{feat}";')


def samev_queries() -> list[str]:
    """relate._same_value for every (A 'from' atom, B atom) and (B 'from' atom, A atom) pair, one query per kind
    (computed values stay outside disjunctions and negations)."""
    qs = []
    for left, right in (("$A", "$B"), ("$B", "$A")):
        head = (f'match {CAND} (owner: {left}, atom: $f) isa holds; $f has a_role "from"; '
                f'(owner: {right}, atom: $y) isa holds; '
                f'not {{ $s0 isa samev, links (cand: $c, left: $f, right: $y); }}; ')
        ins = 'select $c, $f, $y; distinct; insert (cand: $c, left: $f, right: $y) isa samev;'
        qs.append(head + '$f has a_kind "quantity", has a_lo $l1, has a_hi $h1, has a_num $n1, has a_dimclass $d1; '
                  '$y has a_kind "quantity", has a_lo $l2, has a_hi $h2, has a_num $n2, has a_dimclass $d2; '
                  '{ $d1 == $d2; } or { $d1 == "bare"; } or { $d2 == "bare"; }; '
                  'let $s1 = abs($l1 - $l2); let $s2 = max(1.0, max(abs($l1), abs($l2))); let $s3 = 0.000000001 * $s2; '
                  'let $s4 = abs($h1 - $h2); let $s5 = max(1.0, max(abs($h1), abs($h2))); let $s6 = 0.000000001 * $s5; '
                  'let $s7 = abs($n1 - $n2); let $s8 = max(1.0, max(abs($n1), abs($n2))); let $s9 = 0.000000001 * $s8; '
                  '{ $s1 <= $s3; $s4 <= $s6; } or { $s7 <= $s9; $d1 == "bare"; } or { $s7 <= $s9; $d2 == "bare"; }; '
                  + ins)
        qs.append(head + '$f has a_kind "version", has v_key $k, has a_base $b1; '
                  '$y has a_kind "version", has v_key $k, has a_base $b2; '
                  '{ $b1 == "-"; } or { $b2 == "-"; } or { $b1 == $b2; }; ' + ins)
        qs.append(head + '$f has a_kind "date", has a_lo $l1, has a_hi $h1; $y has a_kind "date", has a_lo $l2, '
                  'has a_hi $h2; $l1 == $l2; $h1 == $h2; ' + ins)
        qs.append(head + '$f has a_kind "clock", has a_lo $l1; $y has a_kind "clock", has a_lo $l2; $l1 == $l2; ' + ins)
        qs.append(head + '$f has a_label $l; $y has a_label $l; ' + ins)
    return qs


def feature_queries(st: str) -> list[str]:
    al = f'$al isa aligned, links (cand: $c, left: $x, right: $y), has stage "{st}"'
    first_diff = (f'{al}, has outcome "DIFF", has align_seq $s; '
                  f'not {{ $al2 isa aligned, links (cand: $c), has stage "{st}", has outcome "DIFF", '
                  f'has align_seq $s2; $s2 < $s; }}; ')
    qs = [
        _feat_q(f'{al};', f"PAIR_{st}"),
        _feat_q(f'{al}, has outcome $o; $o != "BOUND";', f"AGREE_{st}"),
        _feat_q(f'{al}, has outcome "EQV";', f"EQV_{st}"),
        _feat_q(f'{{ {al}, has outcome "FINER"; }} or {{ {_y(st)} '
                f'not {{ $q isa aligned, links (cand: $c, right: $y), has stage "{st}"; }}; }};', f"FINER_{st}"),
        _feat_q(f'{{ {al}, has outcome "COARSER"; }} or {{ {_x(st)} '
                f'not {{ $q isa aligned, links (cand: $c, left: $x), has stage "{st}"; }}; }};', f"COARSER_{st}"),
        _feat_q(first_diff, f"DIFF_{st}"),
        # the first DIFF pair (x, y): B repeats the value A says it changed from
        _feat_q(first_diff + '(owner: $A, atom: $f) isa holds; $f has a_role "from"; '
                '$sv isa samev, links (cand: $c, left: $f, right: $y); '
                'not { (owner: $B, atom: $g) isa holds; $g has a_role "from"; '
                '$sv2 isa samev, links (cand: $c, left: $g, right: $x); };', f"STALE_{st}"),
        # B's own sentence says it changed from a value that is not A's
        _feat_q(first_diff + '$x has a_kind "quantity", has a_dimclass $xd; '
                '(owner: $B, atom: $g) isa holds; $g has a_role "from", has a_kind "quantity", has a_dimclass $gd; '
                '{ $gd == $xd; } or { $gd == "bare"; } or { $xd == "bare"; }; '
                'not { (owner: $B, atom: $g2) isa holds; $g2 has a_role "from", has a_kind "quantity", '
                'has a_dimclass $gd2; { $gd2 == $xd; } or { $gd2 == "bare"; } or { $xd == "bare"; }; '
                '$sv2 isa samev, links (cand: $c, left: $g2, right: $x); };', f"FROM_{st}"),
        _feat_q(first_diff + '$x has a_kind "date", has a_qual $qa; $y has a_kind "date", has a_qual $qb; '
                '$qa != "-"; $qb != "-"; $qa != $qb;', f"ROLE_{st}"),
        _feat_q(first_diff + '$x has a_kind "quantity", has a_mod $ma; $y has a_kind "quantity", has a_mod $mb; '
                '$ma != "-"; $mb != "-"; $ma != $mb;', f"MOD_{st}"),
        _feat_q(first_diff + '{ $x has a_kind "date"; } or { $x has a_kind "clock"; } or { $y has a_kind "date"; } or '
                '{ $y has a_kind "clock"; };', f"OCC_{st}"),
        _feat_q(_x(st), f"XA_{st}"),
        _feat_q(_y(st), f"XB_{st}"),
        # version name of one side among the other side's value words, the other side having no version
        _feat_q(_x(st, "$v") + ' $v has a_kind "version", has a_name $n; $n != "-"; '
                'not { ' + _y(st, "$y2") + ' $y2 has a_kind "version"; }; '
                '{ $B has vtok $w1; $w1 == $n; } or { $B has vtok_pfx $w2; $w2 == $n; } or '
                '{ $B has vtok $w3; $v has a_name_pfx $w4; $w3 == $w4; };', f"VDROP_{st}"),
        _feat_q(_y(st, "$v") + ' $v has a_kind "version", has a_name $n; $n != "-"; '
                'not { ' + _x(st, "$x2") + ' $x2 has a_kind "version"; }; '
                '{ $A has vtok $w1; $w1 == $n; } or { $A has vtok_pfx $w2; $w2 == $n; } or '
                '{ $A has vtok $w3; $v has a_name_pfx $w4; $w3 == $w4; };', f"VADD_{st}"),
    ]
    for k in KINDS:
        qs.append(_feat_q(first_diff + f'$x has a_kind "{k}";', f"DKIND_{st}_{k}"))
        qs.append(_feat_q(_x(st) + f' $x has a_kind "{k}"; ' + _y(st) + f' $y has a_kind "{k}";', f"SHARED_{st}_{k}"))
    return qs


GLOBAL_FEATURES = [
    ('$A has canon $k1; $B has canon $k2; $k1 == $k2;', "CANON_EQ"),
    ('{ $B has card "many"; } or { not { $B has pred $t0; }; } or { $A has has_boolstat true; } or '
     '{ $B has pred $t1; $A has res $u1; $t1 == $u1; } or { $B has pred $t2; $A has itok $u2; $t2 == $u2; };', "PRED_BA"),
    ('{ $A has card "many"; } or { not { $A has pred $t0; }; } or { $B has has_boolstat true; } or '
     '{ $A has pred $t1; $B has res $u1; $t1 == $u1; } or { $A has pred $t2; $B has itok $u2; $t2 == $u2; };', "PRED_AB"),
    ('$A has res $t;', "RA_NE"),
    ('$B has res $t;', "RB_NE"),
    ('$A has res $t; $B has res $t;', "R_OVERLAP"),
    ('$B has res $t; not { $A has res $t; };', "R_BEXTRA"),
    ('$A has res $t; not { $B has res $t; };', "R_AEXTRA"),
    ('not { $A has item $t; not { $B has item $t; }; }; not { $B has item $u; not { $A has item $u; }; };',
     "ITEMS_EQ"),
    ('{ $A has n_items $n; $n > 1; } or { $B has n_items $n; $n > 1; };', "ITEMS_MULTI"),
    ('$B has old_prefix $p; $A has value_low $v; $p == $v;', "OLD"),
]


def _dec(attr_l: str, attr_r: str, label: str, rule: str, cond: str) -> str:
    return (f'match {CAND} not {{ $c has {attr_l} $z0; }}; {cond} '
            f'select $c; distinct; insert $c has {attr_l} "{label}", has {attr_r} "{rule}";')


def _has(*fs: str) -> str:
    return " ".join(f'$c has feat "{f}";' for f in fs) + " "


def _not(*fs: str) -> str:
    return " ".join(f'not {{ $c has feat "{f}"; }};' for f in fs) + " "


def string_queries(version: str = "v1") -> list[str]:
    """relate._compare_strings on the value residuals (the same in every stage): str_label / str_rule."""
    d = lambda l, r, c: _dec("str_label", "str_rule", l, r, c)   # noqa: E731
    cue = "strong_cue" if version == "v2" else "change_cue"
    return [
        d("identical", "1", _has("RA_NE", "CANON_EQ") + _not("R_BEXTRA", "R_AEXTRA")),
        d("equivalent", "1", _has("RA_NE") + _not("R_BEXTRA", "R_AEXTRA")),
        d("identical", "1-items", _has("ITEMS_MULTI", "ITEMS_EQ", "CANON_EQ")),
        d("equivalent", "1-items", _has("ITEMS_MULTI", "ITEMS_EQ")),
        d("refinement", "2", _has("RA_NE", "RB_NE", "R_BEXTRA") + _not("R_AEXTRA")),
        d("generalisation", "3", _has("RA_NE", "RB_NE", "R_AEXTRA") + _not("R_BEXTRA")),
        d("update", "-old", _has("OLD")),
        d("update", "-cue-overlap", _has("R_OVERLAP") + f'$B has {cue} true; not {{ $B has card "many"; }};'),
        d("addition", "4", _has("R_OVERLAP")),
        d("update", "-cue", f'$B has {cue} true;'),
        d("addition", "5", '{ $B has card "many"; } or { $A has card "many"; };'),
        d("identical", "0", _not("RA_NE", "RB_NE") + _has("CANON_EQ")),
        d("equivalent", "0", _not("RA_NE", "RB_NE")),
        d("unknown", "6", ""),
    ]


def stage_queries(st: str, version: str = "v1") -> list[str]:
    la, ra = LABEL_ATTR[st]
    sfx = STAGES[st]
    d = lambda l, r, c: _dec(la, ra, l, r, c)   # noqa: E731
    P, D = f"PAIR_{st}", f"DIFF_{st}"
    fin = f'{{ $c has feat "FINER_{st}"; }} or {{ $c has feat "R_BEXTRA"; }}; '
    coa = f'{{ $c has feat "COARSER_{st}"; }} or {{ $c has feat "R_AEXTRA"; }}; '
    qs = [d("unknown", "D-stale" + sfx, _has(P, D, f"STALE_{st}")),
          d("unrelated", "D-from" + sfx, _has(P, D, f"FROM_{st}")),
          d("unrelated", "D-role" + sfx, _has(P, D, f"ROLE_{st}")),
          d("addition", "D-event" + sfx, _has(P, D) + '$A has mem_kind "event"; $B has mem_kind "event";'),
          d("addition", "D-another" + sfx, _has(P, D) + '$B has addition_cue true;')]
    if version == "v2":
        qs += [d("unrelated", "D-mod" + sfx, _has(P, D, f"MOD_{st}")),
               d("addition", "D-occurrence" + sfx, _has(P, D, f"OCC_{st}") + 'not { $B has date_cue true; };')]
    qs += [d("update", f"D-{k}{sfx}", _has(P, D, f"DKIND_{st}_{k}")) for k in KINDS]
    qs.append(d("unrelated", "B1" + sfx, _has(P) + _not(f"AGREE_{st}")))
    for r in STR_RULES:
        for lab in ("update", "unknown"):
            qs.append(d(lab, f"A-words{sfx}{r}", _has(P, "RA_NE", "RB_NE") + _not("R_OVERLAP")
                        + f'$c has str_label "{lab}", has str_rule "{r}";'))
    qs += [d("addition", "A-both" + sfx, _has(P) + fin + coa),
           d("refinement", "A-finer" + sfx, _has(P) + fin),
           d("generalisation", "A-coarser" + sfx, _has(P) + coa),
           d("equivalent", "A-eqv" + sfx, _has(P, f"EQV_{st}")),
           d("identical", "A-eq" + sfx, _has(P, "CANON_EQ")),
           d("equivalent", "A-eq" + sfx, _has(P))]
    # no aligned pair
    qs += [d("unrelated", f"N-{k}{sfx}", _not(P) + _has(f"XA_{st}", f"XB_{st}", f"SHARED_{st}_{k}")) for k in KINDS]
    qs += [d("generalisation", "V-drop" + sfx, _not(P) + _has(f"VDROP_{st}")),
           d("refinement", "V-add" + sfx, _not(P) + _has(f"VADD_{st}"))]
    if st == "V":
        for r in STR_RULES:
            for lab in ("identical", "equivalent", "refinement", "generalisation", "update", "addition", "unknown"):
                qs.append(d(lab, f"S{r}", _not(P, "XA_V", "XB_V") + f'$c has str_label "{lab}", has str_rule "{r}";'))
        qs.append(d("unknown", "T", _not(P)))
    else:
        qs.append(d("unknown", "T-none", _not(P)))
    return qs


def final_queries() -> list[str]:
    d = lambda l, r, c: _dec("rel_label", "rel_rule", l, r, c)   # noqa: E731
    neg = '{ $A has polarity "neg"; } or { $A has polarity "never"; }; { $B has polarity "neg"; } or { $B has polarity "never"; }; '
    qs = [
        d("unrelated", "E1", '$A has seq_noun $n; $B has seq_noun $n; '
                             'not { $A has seq $s; $B has seq $s; $s contains $n; };'),
        d("contradiction", "P1", '$A has polarity "pos"; $B has polarity "never";'),
        d("contradiction", "P2b", '$A has polarity "never", has said_min $sm; $B has polarity "pos", has event_hi $e; '
                                  '$e < $sm;'),
        d("update", "P2", '$A has polarity "never"; $B has polarity "pos";'),
        d("update", "P3", '$A has polarity "pos"; $B has polarity "neg"; ' + _has("PRED_BA")),
        d("update", "P4", '$A has polarity "neg"; $B has polarity "pos"; ' + _has("PRED_AB")),
        d("identical", "P5", neg + '$A has polarity $p1; $B has polarity $p2; $p1 == $p2; ' + _has("CANON_EQ")),
        d("equivalent", "P5", neg),
    ]
    # the value comparison, unless it fell through to the text fallback ("T")
    for st in ("V", "TA", "TB"):
        la, ra = LABEL_ATTR[st]
        cond = {"V": f'$c has v_label $l, has v_rule $r; $r != "T";',
                "TA": f'$c has v_rule "T"; ' + _has("XB_V", "XA_TA") + f'$c has ta_label $l, has ta_rule $r; $l != "unknown";',
                "TB": f'$c has v_rule "T"; ' + _has("XA_V", "XB_TB") + f'$c has tb_label $l, has tb_rule $r; $l != "unknown";'}[st]
        qs.append(f'match {CAND} not {{ $c has rel_label $z0; }}; {cond} '
                  f'let $lv = $l; let $rv = $r; select $c, $lv, $rv; distinct; '
                  f'insert $c has rel_label == $lv, has rel_rule == $rv;')
    qs.append(d("unknown", "T", ""))
    return qs


def all_queries(max_ord: dict, version: str = "v1") -> list[tuple[str, str]]:
    """(step name, query) in execution order. max_ord: stage -> the largest A-side ordinal loaded."""
    out = [("samev", q) for q in samev_queries()]
    for st in STAGES:
        out += [(f"pairable_{st}", q) for q in pairable_queries(st)]
        for strict in (True, False):
            out += [(f"align_{st}", align_query(st, i, strict)) for i in range(max_ord[st] + 1)]
        out += [(f"outcome_{st}", q) for q in outcome_queries(st)]
        out += [(f"feature_{st}", q) for q in feature_queries(st)]
    out += [("feature_global", _feat_q(c, f)) for c, f in GLOBAL_FEATURES]
    out += [("strings", q) for q in string_queries(version)]
    for st in STAGES:
        out += [(f"stage_{st}", q) for q in stage_queries(st, version)]
    out += [("final", q) for q in final_queries()]
    return out


def restrict(q: str, cand_id: str) -> str:
    """The same query for one candidate (the online, per-pair form)."""
    return q.replace(CAND, CAND + f" $c has cand_id {_s(cand_id)};", 1)


# ------------------------------------------------------------------------------------------------ runner
class NormDB:
    def __init__(self, client: Optional[TypeDB] = None, database: str = "norm"):
        self.db = client or TypeDB()
        self.name = database

    def create(self) -> None:
        self.db.recreate_database(self.name)
        self.db.query(self.name, SCHEMA_PATH.read_text(), tx="schema")

    def load(self, mems: dict, cands: list[tuple[str, str, str]], batch: int = 50) -> dict:
        """mems: uid -> Facets; cands: (cand_id, earlier uid, later uid)."""
        t0 = time.time()
        items = list(mems.items())
        for i in range(0, len(items), batch):
            with self.db.transaction(self.name, "write") as tx:
                for uid, f in items[i:i + batch]:
                    tx.query(memory_insert(uid, f), timeout=600)
                tx.commit()
        t1 = time.time()
        for i in range(0, len(cands), 200):
            with self.db.transaction(self.name, "write") as tx:
                for cid, a, b in cands[i:i + 200]:
                    tx.query(f"match $a isa memory, has mem_id {_s(a)}; $b isa memory, has mem_id {_s(b)}; "
                             f"insert (earlier: $a, later: $b) isa candidate, has cand_id {_s(cid)};", timeout=600)
                tx.commit()
        return {"memories": len(mems), "candidates": len(cands), "load_memories_s": round(t1 - t0, 2),
                "load_candidates_s": round(time.time() - t1, 2)}

    def max_ord(self) -> dict:
        out = {}
        for st, src in (("V", "value"), ("TA", "text"), ("TB", "value")):
            r = self.db.query(self.name, f'match $x isa atom, has a_src "{src}", has a_ord $o; '
                                         f'reduce $m = max($o);')
            m = r.rows[0].get("m") if r.rows else None
            out[st] = int(m) if m is not None else 0
        return out

    def classify(self, cand_id: Optional[str] = None, max_ord: Optional[dict] = None,
                 one_tx: bool = True, version: str = "v1") -> dict:
        """Run every query in order (all candidates, or one). Returns timings per step group."""
        mo = max_ord or self.max_ord()
        qs = all_queries(mo, version)
        times: dict = {}
        t0 = time.time()
        tx_cm = self.db.transaction(self.name, "write")
        tx = tx_cm.__enter__()
        try:
            for name, q in qs:
                if cand_id is not None:
                    q = restrict(q, cand_id)
                t = time.time()
                tx.query(q, timeout=1200)
                times[name] = times.get(name, 0.0) + time.time() - t
            tx.commit()
        finally:
            tx_cm.__exit__(None, None, None)
        times = {k: round(v, 3) for k, v in times.items()}
        return {"queries": len(qs), "seconds": round(time.time() - t0, 3), "by_step": times}

    def labels(self) -> dict:
        r = self.db.query(self.name, 'match $c isa candidate, has cand_id $i, has rel_label $l, has rel_rule $r; '
                                     'select $i, $l, $r;')
        return {row["i"]: (row["l"], row["r"]) for row in r.rows}

    def reset_classification(self) -> None:
        """Delete everything the classification wrote (to time it again)."""
        with self.db.transaction(self.name, "write") as tx:
            tx.query('match $p isa pairable; delete $p;')
            tx.query('match $p isa aligned; delete $p;')
            tx.query('match $p isa samev; delete $p;')
            for a in ("feat", "rel_label", "rel_rule", "str_label", "str_rule", "v_label", "v_rule", "ta_label",
                      "ta_rule", "tb_label", "tb_rule"):
                tx.query(f'match $c isa candidate, has {a} $x; delete has $x of $c;')
            tx.commit()
