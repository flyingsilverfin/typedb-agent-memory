"""Relation classifier for two memories about the same thing: A said earlier, B later. Deterministic rules over the
typed facets of tam/norm/values.py; no model, no embedding.

Labels:

* ``identical``      the same value written the same way (canonical strings equal, or the same atoms)
* ``equivalent``     the same value written differently (1.4 s = 1400 ms; "Flask, Python" = "Python, Flask")
* ``refinement``     B says the same with more detail (3.11 -> 3.11.2; "Marshmallow" -> "Marshmallow 3.19.0";
                     "~150 ms" -> "152 ms"; one more item in a one-valued list)
* ``generalisation`` B says the same with less detail (the reverse)
* ``update``         a single value changed: B is a different, incompatible value of the same kind
* ``addition``       B adds to what A said without replacing it (a new item of a many-valued slot, another
                     occurrence of an event, a partial overlap)
* ``contradiction``  opposite polarity that cannot be a change (a never-claim after a positive statement)
* ``unrelated``      typed evidence that the two are about different things (different software, a time against
                     a size, sprint 1 against sprint 2, a limit against a measurement, B's own "from" value is
                     not A's)
* ``unknown``        nothing typed decides it (two unrelated-looking strings without a change cue)

Only ``update`` supersedes in the resolver simulation; identical / equivalent / refinement / generalisation merge;
contradiction links a conflict; the rest coexist.

Rules, in precedence order (rule ids appear in every result):

* **E1** numbered sequence: both mention the same sequence noun with disjoint numbers (sprint 1 / sprint 2) ->
  unrelated.
* **P1** A positive, B a never-claim -> contradiction. **P2** A a never-claim, B positive -> update ("now he
  has"), unless B carries its own explicit date before A was said (**P2b** -> contradiction). **P3** A positive, B a
  current negative ("no longer", "not X") on the same predicate -> update; **P4** the reverse -> update; **P5** both
  negative -> identical / equivalent.
* Atoms are aligned by kind: versions by name, quantities by dimension (bare numbers and counted nouns pair with
  each other), dates with dates, statuses, booleans. Per pair: EQ, EQV (equal after conversion), FINER (B more
  precise: a longer version, a finer date, a rounder number refined, an exact value for an approximate one), COARSER,
  DIFF, BOUND (a limit against a measurement).
* **D** any DIFF pair -> update, except **D-stale** (B repeats the value A says it changed *from*: unknown),
  **D-from** (B's own sentence says it changed from a value that is not A's: unrelated), **D-event** (two events
  at different values are two occurrences: addition).
* **B1** only BOUND pairs -> unrelated.
* **A** all pairs agree: neither side adds anything -> identical / equivalent; B adds (FINER, an extra atom, extra
  words) -> refinement; B drops -> generalisation; both -> addition.
* **N** no pair: same-kind atoms that cannot pair (version names differ, dimensions differ) -> unrelated;
  **V-drop / V-add** a version's name is the other side's word ("Marshmallow 3.19.0" / "Marshmallow") ->
  generalisation / refinement; **T** a value against a sentence: B's value atoms aligned with A's sentence atoms
  (and the reverse), then the rules above (rule id + "-text"); else unknown.
* **S** strings (no atoms either side): equal token sets -> identical / equivalent; B's tokens a superset ->
  refinement; a subset -> generalisation; **S-old** B's sentence names A's value after "from / instead of / no
  longer / replacing" -> update; **S-cue** a change cue in B's sentence ("now", "switched", "moved", "instead",
  "increased" ...) and no shared token -> update; overlap -> addition; disjoint: many-valued -> addition, else
  unknown.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Optional

from tam.norm.values import Atom, Facets, OLD_MARKER, _clean, _dims_compatible, canon_value, content_tokens, squash, \
    tokens

LABELS = ("identical", "equivalent", "refinement", "generalisation", "update", "addition", "contradiction",
          "unrelated", "unknown")
MERGE = {"identical", "equivalent", "refinement", "generalisation"}

EQ, EQV, FINER, COARSER, DIFF, BOUND = "EQ", "EQV", "FINER", "COARSER", "DIFF", "BOUND"
_V = "v1"
APPROX_TOL = 0.05


@dataclass
class Relation:
    label: str
    rule: str
    why: str = ""
    swapped: bool = False

    def as_dict(self) -> dict:
        return {"label": self.label, "rule": self.rule, "why": self.why}


# ------------------------------------------------------------------------------------------------ atom comparison
def _rel_eq(x: float, y: float) -> bool:
    return abs(x - y) <= 1e-9 * max(1.0, abs(x), abs(y))


def compare_atoms(a: Atom, b: Atom) -> str:
    """How B's atom relates to A's (same kind, already paired)."""
    if a.kind == "quantity":
        bound_a, bound_b = a.cmp in "<>", b.cmp in "<>"
        if bound_a and bound_b:
            if a.cmp != b.cmp:
                return DIFF
            return EQ if _rel_eq(a.lo, b.lo) and _rel_eq(a.hi, b.hi) else DIFF
        if bound_a != bound_b:
            return BOUND
        if _rel_eq(a.lo, b.lo) and _rel_eq(a.hi, b.hi):
            if a.cmp == b.cmp:
                return EQ if (a.num is None or b.num is None or _rel_eq(a.num, b.num)) else EQV
            return FINER if a.cmp == "~" else COARSER
        if a.point and b.point:
            x, y = a.lo, b.lo
            if a.cmp == "~" or b.cmp == "~":
                if abs(x - y) <= APPROX_TOL * max(abs(x), abs(y)):
                    return FINER if a.cmp == "~" and b.cmp != "~" else COARSER if b.cmp == "~" and a.cmp != "~" else EQV
            if b.step < a.step and abs(x - y) <= a.step / 2 + 1e-12:
                return FINER
            if a.step < b.step and abs(x - y) <= b.step / 2 + 1e-12:
                return COARSER
            return DIFF
        if a.lo <= b.lo and b.hi <= a.hi:
            return FINER
        if b.lo <= a.lo and a.hi <= b.hi:
            return COARSER
        return DIFF
    if a.kind == "version":
        if a.parts == b.parts:
            return EQ
        n = min(len(a.parts), len(b.parts))
        if a.parts[:n] == b.parts[:n]:
            return FINER if len(b.parts) > len(a.parts) else COARSER
        return DIFF
    if a.kind == "date":
        if a.lo == b.lo and a.hi == b.hi:
            return EQ
        if a.lo <= b.lo and b.hi <= a.hi:
            return FINER
        if b.lo <= a.lo and a.hi <= b.hi:
            return COARSER
        return DIFF
    if a.kind == "clock":
        return EQ if a.lo == b.lo else DIFF
    return EQ if a.label == b.label else DIFF        # status, bool


_NAME_SUFFIX = ("api", "js", "sdk", "lib", "library", "framework", "cli", "app", "py", "css", "plugin", "software",
                "tool", "engine", "server", "client", "standard", "standards")


def _base_name(x: str) -> str:
    changed = True
    while changed and x:
        changed = False
        for suf in _NAME_SUFFIX:
            if x.endswith(suf) and len(x) > len(suf) + 2:
                x, changed = x[:-len(suf)], True
    return x


def _names_compatible(x: str, y: str) -> bool:
    """Unknown names pair with anything; otherwise the names must be equal once a generic suffix is dropped
    ("formspreeapi" = "formspree"; "flasklogin" != "flask")."""
    return not x or not y or _base_name(x) == _base_name(y)


def _pairable(a: Atom, b: Atom) -> bool:
    if a.kind == "version" and b.kind == "version":
        return _names_compatible(a.name, b.name)
    if a.kind == "quantity" and b.kind == "quantity":
        if a.source == "sentence" or b.source == "sentence":      # text fallback: units must agree exactly
            return a.dim == b.dim or (a.dim.startswith("count:") and b.dim.startswith("count:")
                                      and ("/" in a.dim) == ("/" in b.dim))
        return _dims_compatible(a, b)
    if {a.kind, b.kind} == {"date", "clock"}:
        d = a if a.kind == "date" else b
        return d.prec == "minute"
    return a.kind == b.kind


def align(xs: list, ys: list) -> tuple[list, list, list]:
    """Pair atoms of the two sides one-to-one, in order, preferring exact dimension/name matches."""
    pairs, used = [], set()
    for strict in (True, False):
        for i, a in enumerate(xs):
            if any(p[0] is a for p in pairs):
                continue
            for j, b in enumerate(ys):
                if j in used or not _pairable(a, b):
                    continue
                if strict and not ((a.kind == "quantity" and a.dim == b.dim) or
                                   (a.kind == "version" and a.name == b.name) or
                                   a.kind not in ("quantity", "version")):
                    continue
                pairs.append((a, b))
                used.add(j)
                break
    a_only = [a for a in xs if not any(p[0] is a for p in pairs)]
    b_only = [b for j, b in enumerate(ys) if j not in used]
    return pairs, a_only, b_only


def _cmp_pair(a: Atom, b: Atom) -> str:
    if {a.kind, b.kind} == {"date", "clock"}:
        d, c = (a, b) if a.kind == "date" else (b, a)
        same = int(d.lo) % 1440 == int(c.lo)
        return (EQ if same else DIFF) if d is a else (EQ if same else DIFF)
    return compare_atoms(a, b)


def _main(f: Facets) -> list:
    return [a for a in f.atoms if a.role != "from"]


def _froms(f: Facets) -> list:
    return [a for a in f.atoms if a.role == "from"]


def _same_value(x: Atom, y: Atom) -> bool:
    if x.kind != y.kind:
        return False
    if x.kind == "quantity":
        return _dims_compatible(x, y) and (_rel_eq(x.lo, y.lo) and _rel_eq(x.hi, y.hi) or
                                           (x.num is not None and y.num is not None and _rel_eq(x.num, y.num)
                                            and (x.dim == "bare" or y.dim == "bare")))
    if x.kind == "version":
        return x.parts == y.parts and _names_compatible(x.name, y.name)
    return compare_atoms(x, y) == EQ


# ------------------------------------------------------------------------------------------------ the classifier
VERSION = "v1"


def classify(A: Facets, B: Facets, version: str = "") -> Relation:
    """The relation of B to A, A said first (swapped here if not). version "v1" (frozen for the first blind round)
    or "v2" (v1 + three rules written after it: dates are occurrences unless the sentence says the date moved;
    a target and a measured number are different attributes; strings need a strong change word)."""
    global _V
    _V = version or VERSION
    swapped = False
    if B.said < A.said:
        A, B = B, A
        swapped = True
    r = _classify(A, B)
    r.swapped = swapped
    return r


def _same_or_equiv(A: Facets, B: Facets, rule: str, why: str = "") -> Relation:
    if A.canon == B.canon:
        return Relation("identical", rule, why or "the same value")
    return Relation("equivalent", rule, why or f"{A.value!r} = {B.value!r}")


def _classify(A: Facets, B: Facets) -> Relation:
    # E1: numbered members of a sequence
    for noun in set(A.seq) & set(B.seq):
        if not (A.seq[noun] & B.seq[noun]):
            return Relation("unrelated", "E1", f"{noun} {sorted(A.seq[noun])} vs {noun} {sorted(B.seq[noun])}")

    # P: polarity
    pa, pb = A.polarity, B.polarity
    if pa == "pos" and pb == "never":
        return Relation("contradiction", "P1", "a never-claim after a positive statement")
    if pa == "never" and pb == "pos":
        if B.event_date is not None and A.said_date is not None:
            said_min = A.said_date.toordinal() * 1440
            if B.event_date[1] < said_min:
                return Relation("contradiction", "P2b", "the positive statement is dated before the never-claim was said")
        return Relation("update", "P2", "a positive statement after a never-claim")
    if pa == "pos" and pb == "neg" and _predicate_matches(B, A):
        return Relation("update", "P3", "a negation of the earlier value")
    if pa == "neg" and pb == "pos" and _predicate_matches(A, B):
        return Relation("update", "P4", "a positive statement after a negation")
    if pa in ("neg", "never") and pb in ("neg", "never") and (pa == pb or True):
        if pa == pb:
            return _same_or_equiv(A, B, "P5", "both negative")
        return Relation("equivalent", "P5", "a never-claim and a negation")

    return _compare_values(A, B, _main(A), _main(B), "")


def _predicate_matches(neg: Facets, pos: Facets) -> bool:
    """The negation is about the positive memory's value: a many-valued item (same key), an empty predicate, a
    yes/no or status value, or shared tokens."""
    if neg.card == "many" or not neg.predicate:
        return True
    if any(a.kind in ("bool", "status") for a in pos.atoms):
        return True
    return bool(neg.predicate & (pos.residual | frozenset(" ".join(pos.items).split())))


def _compare_values(A: Facets, B: Facets, xa: list, xb: list, suffix: str) -> Relation:
    pairs, a_only, b_only = align(xa, xb)
    if pairs:
        outs = [(_cmp_pair(a, b), a, b) for a, b in pairs]
        diffs = [(o, a, b) for o, a, b in outs if o == DIFF]
        if diffs:
            _, a, b = diffs[0]
            for f in _froms(A):
                if _same_value(f, b) and not any(_same_value(f2, a) for f2 in _froms(B)):
                    return Relation("unknown", "D-stale" + suffix,
                                    f"B repeats {b.show()}, the value A says it changed from")
            bf = [f for f in _froms(B) if f.kind == b.kind and (f.kind != "quantity" or _dims_compatible(f, a))]
            if bf and not any(_same_value(f, a) for f in bf) and a.kind == "quantity":
                return Relation("unrelated", "D-from" + suffix,
                                f"B's own change starts from {bf[0].show()}, not A's {a.show()}")
            if a.kind == "date" and a.qual and b.qual and a.qual != b.qual:
                return Relation("unrelated", "D-role" + suffix, f"a {a.qual} date vs an {b.qual} date")
            if A.kind == "event" and B.kind == "event":
                return Relation("addition", "D-event" + suffix, "two occurrences")
            if B.addition_cue:
                return Relation("addition", "D-another" + suffix, "B says it is another one")
            if _V == "v2" and a.kind == "quantity" and a.mod and b.mod and a.mod != b.mod:
                return Relation("unrelated", "D-mod" + suffix, f"a {a.mod} vs a {b.mod} number")
            if _V == "v2" and (a.kind in ("date", "clock") or b.kind in ("date", "clock")) and not B.date_cue:
                return Relation("addition", "D-occurrence" + suffix, "another date, and nothing says it moved")
            return Relation("update", "D-" + a.kind + suffix, f"{a.show()} -> {b.show()}")
        agree = [o for o, _, _ in outs if o != BOUND]
        if not agree:
            return Relation("unrelated", "B1" + suffix, "a limit and a measurement")
        finer = any(o == FINER for o in agree) or bool(b_only)
        coarser = any(o == COARSER for o in agree) or bool(a_only)
        ra, rb = A.residual, B.residual
        if ra and rb and not (ra & rb):
            # the typed parts agree but the words differ entirely: judge the words as strings
            r = _compare_strings(A, B, ra, rb, "A-words" + suffix)
            if r.label in ("update", "unknown"):
                return r
        if rb - ra:
            finer = True
        if ra - rb:
            coarser = True
        if finer and coarser:
            return Relation("addition", "A-both" + suffix, "B adds and drops detail")
        if finer:
            return Relation("refinement", "A-finer" + suffix, "B is more specific")
        if coarser:
            return Relation("generalisation", "A-coarser" + suffix, "B is less specific")
        if any(o == EQV for o in agree):
            return Relation("equivalent", "A-eqv" + suffix, " = ".join(x.show() for x in (pairs[0][0], pairs[0][1])))
        return _same_or_equiv(A, B, "A-eq" + suffix)

    # no pair
    if xa and xb:
        kinds = {a.kind for a in xa} & {b.kind for b in xb}
        if kinds:
            k = sorted(kinds)[0]
            a = next(x for x in xa if x.kind == k)
            b = next(x for x in xb if x.kind == k)
            return Relation("unrelated", "N-" + k + suffix, f"{a.show()} vs {b.show()}")
    for (vs, other, lab, rid) in ((xa, B, "generalisation", "V-drop"), (xb, A, "refinement", "V-add")):
        for v in vs:
            if v.kind == "version" and v.name and not [x for x in (xb if vs is xa else xa) if x.kind == "version"]:
                words = {squash(t) for t in tokens(other.value)}
                if v.name in words or any(w and len(w) > 2 and (v.name.startswith(w) or w.startswith(v.name))
                                           for w in words):
                    return Relation(lab, rid + suffix, f"{v.show()} vs {other.value!r}")
    if not xa and not xb:
        return _compare_strings(A, B, A.residual, B.residual, "S" + suffix)
    if suffix:
        return Relation("unknown", "T-none", "types differ")
    # T: a value against the other memory's sentence
    tb = [t for t in B.text_atoms if t.role != "from" and not (t.kind == "quantity" and t.dim == "bare")]
    ta = [t for t in A.text_atoms if t.role != "from" and not (t.kind == "quantity" and t.dim == "bare")]
    ta = [replace(t, source="sentence") for t in ta]
    tb = [replace(t, source="sentence") for t in tb]
    if xb and ta:
        r = _compare_values(A, B, ta, xb, "-text")
        if r.label not in ("unknown",) and r.rule != "T-none":
            return r
    if xa and tb:
        r = _compare_values(A, B, xa, tb, "-text")
        if r.label not in ("unknown",) and r.rule != "T-none":
            return r
    return Relation("unknown", "T", "the values are of different types")


def _mentions_old(A: Facets, B: Facets) -> bool:
    """B's sentence names A's value right after an old-value marker ("instead of GitHub Pages")."""
    val = _clean(A.value).lower().strip()
    if not val or len(val) < 2:
        return False
    low = _clean(B.text).lower()
    for m in re.finditer(re.escape(val), low):
        if OLD_MARKER.search(low[max(0, m.start() - 30):m.start()]):
            return True
    return False


def _compare_strings(A: Facets, B: Facets, ra: frozenset, rb: frozenset, rule: str) -> Relation:
    ia, ib = set(A.items), set(B.items)
    if ra == rb and ra:
        return _same_or_equiv(A, B, rule + "1")
    if len(ia) > 1 or len(ib) > 1:
        if ia == ib:
            return _same_or_equiv(A, B, rule + "1-items")
    if ra and rb and ra < rb:
        return Relation("refinement", rule + "2", "B's words include A's")
    if ra and rb and rb < ra:
        return Relation("generalisation", rule + "3", "A's words include B's")
    if _mentions_old(A, B):
        return Relation("update", rule + "-old", "B names A's value as the old one")
    cue = B.strong_cue if _V == "v2" else B.change_cue
    if ra & rb:
        if cue and B.card != "many":
            return Relation("update", rule + "-cue-overlap", "a change cue; the values share words")
        return Relation("addition", rule + "4", "the values overlap")
    if cue:
        return Relation("update", rule + "-cue", "a change cue and a different value")
    if B.card == "many" or A.card == "many":
        return Relation("addition", rule + "5", "a new item of a many-valued slot")
    if not ra and not rb:
        return _same_or_equiv(A, B, rule + "0")
    return Relation("unknown", rule + "6", "different strings, no change cue")
