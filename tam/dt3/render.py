"""DT3: DATES + grammar fallback. DT1's resolver first (the service's kinds); DG1's grammar for relative phrases DT1 left
unresolved (a grammar mention with an 'anchor' expression whose span overlaps no DT1 resolution)."""
from __future__ import annotations

import re
from datetime import date

from tam.dg1 import grammar
from tam.dt1 import resolver as RS
from tam.service.dates import RELATIVE_KINDS

_PREFIX = re.compile(r"^\[(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2})\] ")


def _label(m) -> str:
    a, b = m.first_day, m.last_day
    return a.isoformat() if a == b else "%s..%s" % (a.isoformat(), b.isoformat())


def annotate_line(body: str, anchor: date | None) -> tuple[str, int, int]:
    """(text, n_dt1, n_grammar_added)."""
    if anchor is None:
        return body, 0, 0
    rs = [r for r in RS.resolve(body, anchor) if r.kind in RELATIVE_KINDS and not body.startswith(" [=", r.end)]
    spans = [(r.start, r.end) for r in RS.resolve(body, anchor)]   # every DT1 resolution blocks a grammar duplicate
    ins = [(r.end, r.annotation) for r in rs]
    n_g = 0
    for m in grammar.parse(body, anchor):
        if "anchor" not in m.expr:
            continue
        if any(m.start_char < e and s < m.end_char for s, e in spans):
            continue
        if body.startswith(" [=", m.end_char):
            continue
        ins.append((m.end_char, " [= %s]" % _label(m)))
        n_g += 1
    ins.sort(key=lambda x: x[0])
    out, pos = [], 0
    for at, txt in ins:
        out.append(body[pos:at]); out.append(txt); pos = at
    out.append(body[pos:])
    return "".join(out), len(rs), n_g


def annotate_item_fallback(content: str) -> tuple[str, int, int]:
    anchor, lines, n1, n2 = None, [], 0, 0
    for line in content.split("\n"):
        m = _PREFIX.match(line)
        head, body = "", line
        if m:
            anchor = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            head, body = line[:m.end()], line[m.end():]
        new, a, b = annotate_line(body, anchor)
        n1 += a; n2 += b
        lines.append(head + new)
    return "\n".join(lines), n1, n2
