"""DG1: executable date grammar. text -> mentions; each mention has an expression string over the anchor
(e.g. "anchor-P1D", "anchor-P14D", "month(anchor-P1M)", "date(2023-05-07)") and an evaluated interval
[start, end) of datetimes at 00:00:00 plus a grain (day|week|month|year|season).

Anchor = the calendar date of the message timestamp (midnight). Rules only; no model, no clock.
`evaluate(expr, anchor)` re-evaluates an expression string, so stored expressions are executable.
"""
from __future__ import annotations
import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Optional

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
MON = {m: i + 1 for i, m in enumerate(MONTHS)}; MON.update({m[:3]: i + 1 for i, m in enumerate(MONTHS)}); MON["sept"] = 9
WD = {d: i for i, d in enumerate(["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"])}
WD.update({k[:3]: v for k, v in list(WD.items())})
NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
       "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "twenty": 20, "thirty": 30}
SEASONS = {"spring": (3, 5), "summer": (6, 8), "fall": (9, 11), "autumn": (9, 11), "winter": (12, 2)}


def add_months(d: date, n: int) -> date:
    t = d.year * 12 + d.month - 1 + n
    y, m = divmod(t, 12); m += 1
    return date(y, m, min(d.day, calendar.monthrange(y, m)[1]))   # same clamp as TypeDB (probe: Jan 31 + P1M = Feb 29)


def _month_iv(y: int, m: int): return date(y, m, 1), add_months(date(y, m, 1), 1)
def _dt(d: date) -> datetime: return datetime(d.year, d.month, d.day)


@dataclass(frozen=True)
class Mention:
    start_char: int
    end_char: int
    phrase: str
    expr: str
    grain: str
    start: datetime      # inclusive, 00:00:00
    end: datetime        # exclusive, next midnight

    @property
    def first_day(self) -> date: return self.start.date()
    @property
    def last_day(self) -> date: return (self.end - timedelta(days=1)).date()


_N = r"(a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|twenty|thirty|\d{1,3})"
_U = r"(day|week|month|year)s?"
_MN = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_WDN = r"(mon(?:day)?|tue(?:s|sday)?|wed(?:nesday)?|thu(?:r|rs|rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)"
_ORD = r"(\d{1,2})(?:st|nd|rd|th)?"
YEAR = r"((?:19|20)\d\d)"

# (regex, builder(match, anchor) -> (expr, grain, start_date, end_date_exclusive) or None)
RULES: list = []


def rule(pattern):
    def deco(fn):
        RULES.append((re.compile(pattern, re.I), fn)); return fn
    return deco


def _n(tok: str) -> int: return int(tok) if tok.isdigit() else NUM[tok.lower()]
def _latest_weekday(anchor: date, wd: int, strict=True) -> date:
    back = (anchor.weekday() - wd) % 7
    if strict and back == 0: back = 7
    return anchor - timedelta(days=back)
def _week(d: date): s = d - timedelta(days=d.weekday()); return s, s + timedelta(days=7)
def _nearest_year(m: int, d: int, anchor: date) -> Optional[date]:
    best = None
    for y in (anchor.year - 1, anchor.year, anchor.year + 1):
        try: c = date(y, m, d)
        except ValueError: continue
        if best is None or abs((c - anchor).days) < abs((best - anchor).days): best = c
    return best


@rule(r"\b(?:the )?day before yesterday\b")
def _(m, a): return "anchor-P2D", "day", a - timedelta(days=2), a - timedelta(days=1)
@rule(r"\byesterday\b|\blast night\b")
def _(m, a): return "anchor-P1D", "day", a - timedelta(days=1), a
@rule(r"\b(?:the )?day after tomorrow\b")
def _(m, a): return "anchor+P2D", "day", a + timedelta(days=2), a + timedelta(days=3)
@rule(r"\btomorrow\b")
def _(m, a): return "anchor+P1D", "day", a + timedelta(days=1), a + timedelta(days=2)
@rule(r"\b(?:today|tonight|this (?:morning|afternoon|evening))\b")
def _(m, a): return "anchor", "day", a, a + timedelta(days=1)
@rule(r"\b" + _N + r" " + _U + r" (?:ago|earlier|back)\b")
def _(m, a):
    n, u = _n(m.group(1)), m.group(2).lower()
    if u == "day": d = a - timedelta(days=n); e = "anchor-P%dD" % n
    elif u == "week": d = a - timedelta(days=7 * n); e = "anchor-P%dD" % (7 * n)
    elif u == "month": d = add_months(a, -n); e = "anchor-P%dM" % n
    else: d = add_months(a, -12 * n); e = "anchor-P%dY" % n
    return e, u if u != "day" else "day", d, d + timedelta(days=1)
@rule(r"\bin " + _N + r" " + _U + r"(?: time)?\b(?! ago)")
def _(m, a):
    n, u = _n(m.group(1)), m.group(2).lower()
    if u == "day": d = a + timedelta(days=n); e = "anchor+P%dD" % n
    elif u == "week": d = a + timedelta(days=7 * n); e = "anchor+P%dD" % (7 * n)
    elif u == "month": d = add_months(a, n); e = "anchor+P%dM" % n
    else: d = add_months(a, 12 * n); e = "anchor+P%dY" % n
    return e, u, d, d + timedelta(days=1)
@rule(r"\b(?:last|this past|past) " + _WDN + r"\b")
def _(m, a):
    d = _latest_weekday(a, WD[m.group(1).lower()]); return "weekday_before(anchor,%d)" % WD[m.group(1).lower()], "day", d, d + timedelta(days=1)
@rule(r"\bnext " + _WDN + r"\b")
def _(m, a):
    wd = WD[m.group(1).lower()]; d = a + timedelta(days=(wd - a.weekday()) % 7 or 7); return "weekday_after(anchor,%d)" % wd, "day", d, d + timedelta(days=1)
@rule(r"\blast week\b")
def _(m, a): s, e = _week(a - timedelta(days=7)); return "week(anchor-P7D)", "week", s, e
@rule(r"\bthis week\b")
def _(m, a): s, e = _week(a); return "week(anchor)", "week", s, e
@rule(r"\bnext week\b")
def _(m, a): s, e = _week(a + timedelta(days=7)); return "week(anchor+P7D)", "week", s, e
@rule(r"\blast weekend\b")
def _(m, a):
    sat = _latest_weekday(a, 5); return "weekend_before(anchor)", "week", sat, sat + timedelta(days=2)
@rule(r"\bthis weekend\b")
def _(m, a):
    sat = a + timedelta(days=(5 - a.weekday()) % 7) if a.weekday() < 5 else a - timedelta(days=a.weekday() - 5); return "weekend_of(anchor)", "week", sat, sat + timedelta(days=2)
@rule(r"\blast month\b")
def _(m, a): s, e = _month_iv(*divmod(a.year * 12 + a.month - 2, 12)[0:1], 1) if False else _month_iv(add_months(a.replace(day=1), -1).year, add_months(a.replace(day=1), -1).month); return "month(anchor-P1M)", "month", s, e
@rule(r"\bthis month\b")
def _(m, a): s, e = _month_iv(a.year, a.month); return "month(anchor)", "month", s, e
@rule(r"\bnext month\b")
def _(m, a): x = add_months(a.replace(day=1), 1); s, e = _month_iv(x.year, x.month); return "month(anchor+P1M)", "month", s, e
@rule(r"\blast year\b")
def _(m, a): return "year(anchor-P1Y)", "year", date(a.year - 1, 1, 1), date(a.year, 1, 1)
@rule(r"\bthis year\b")
def _(m, a): return "year(anchor)", "year", date(a.year, 1, 1), date(a.year + 1, 1, 1)
@rule(r"\bnext year\b")
def _(m, a): return "year(anchor+P1Y)", "year", date(a.year + 1, 1, 1), date(a.year + 2, 1, 1)
@rule(r"\blast (spring|summer|fall|autumn|winter)\b")
def _(m, a):
    s_, e_ = SEASONS[m.group(1).lower()]
    for y in (a.year, a.year - 1, a.year - 2):
        st = date(y, s_, 1); en = add_months(date(y if e_ >= s_ else y + 1, e_, 1), 1)
        if en <= a + timedelta(days=0): return "season_before(anchor,%s)" % m.group(1).lower(), "season", st, en
    return None
@rule(r"\blast " + _MN + r"\b")
def _(m, a):
    mo = MON[m.group(1).lower()[:3] if m.group(1).lower() not in MON else m.group(1).lower()]
    y = a.year if mo < a.month else a.year - 1; s, e = _month_iv(y, mo); return "month_before(anchor,%d)" % mo, "month", s, e
# explicit dates: "7 May 2023", "May 7, 2023", "May 7th", "7 May", "May 2023", "in 2023", ISO ---------------------------
@rule(r"\b" + YEAR + r"-(\d\d)-(\d\d)\b")
def _(m, a):
    try: d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError: return None
    return "date(%s)" % d.isoformat(), "day", d, d + timedelta(days=1)
@rule(r"\b" + _ORD + r"(?: of)? " + _MN + r",? " + YEAR + r"\b")
def _(m, a):
    try: d = date(int(m.group(3)), MON[m.group(2).lower()], int(m.group(1)))
    except (ValueError, KeyError): return None
    return "date(%s)" % d.isoformat(), "day", d, d + timedelta(days=1)
@rule(r"\b" + _MN + r"\.? " + _ORD + r"(?:,? " + YEAR + r")?\b(?!:)")
def _(m, a):
    mo = MON[m.group(1).lower()]; day = int(m.group(2))
    if m.group(3): 
        try: d = date(int(m.group(3)), mo, day)
        except ValueError: return None
        return "date(%s)" % d.isoformat(), "day", d, d + timedelta(days=1)
    if m.group(1).lower() == "may" and day > 31: return None
    d = _nearest_year(mo, day, a)
    return ("date_nearest(%d,%d)" % (mo, day), "day", d, d + timedelta(days=1)) if d else None
@rule(r"\b" + _ORD + r"(?: of)? " + _MN + r"\b(?! " + YEAR + r")")
def _(m, a):
    if m.group(2).lower() == "may" and False: return None
    d = _nearest_year(MON[m.group(2).lower()], int(m.group(1)), a)
    return ("date_nearest(%d,%d)" % (MON[m.group(2).lower()], int(m.group(1))), "day", d, d + timedelta(days=1)) if d else None
@rule(r"\b" + _MN + r",? " + YEAR + r"\b")
def _(m, a): s, e = _month_iv(int(m.group(2)), MON[m.group(1).lower()]); return "month_of(%d-%02d)" % (s.year, s.month), "month", s, e
@rule(r"\b(?:in|during|since|of|by) (?:the (?:year )?)?" + YEAR + r"\b")
def _(m, a): y = int(m.group(1)); return "year_of(%d)" % y, "year", date(y, 1, 1), date(y + 1, 1, 1)
@rule(r"\b(?:in|during|from|this past|this) " + _MN + r"\b(?! \d)")
def _(m, a):
    mo = MON[m.group(1).lower()]
    if m.group(1).lower() == "may" and m.group(0).lower().startswith(("from", "this")): return None
    y = a.year if mo <= a.month else a.year - 1; s, e = _month_iv(y, mo); return "month_recent(anchor,%d)" % mo, "month", s, e


def parse(text: str, anchor: date) -> list[Mention]:
    """Non-overlapping mentions, earliest rule position wins, longer span wins ties."""
    cands = []
    for rx, fn in RULES:
        for m in rx.finditer(text):
            try: r = fn(m, anchor)
            except (KeyError, ValueError, OverflowError): r = None
            if r is None or r[2] is None: continue
            expr, grain, s, e = r
            cands.append(Mention(m.start(), m.end(), m.group(0), expr, grain, _dt(s), _dt(e)))
    cands.sort(key=lambda c: (-(c.end_char - c.start_char), c.start_char))
    out, used = [], []
    for c in cands:
        if any(c.start_char < u1 and u0 < c.end_char for u0, u1 in used): continue
        out.append(c); used.append((c.start_char, c.end_char))
    return sorted(out, key=lambda c: c.start_char)


def evaluate(expr: str, anchor: date):
    """Re-evaluate a stored expression string against an anchor: (start, end_exclusive) datetimes."""
    def pd(s):  # "P14D"/"P1M"/"P1Y"
        n = int(s[1:-1]); return s[-1], n
    mm = re.fullmatch(r"anchor(?:([+-])(P\d+[DMY]))?", expr)
    if mm:
        d = anchor
        if mm.group(2):
            u, n = pd(mm.group(2)); n = -n if mm.group(1) == "-" else n
            d = anchor + timedelta(days=n) if u == "D" else add_months(anchor, n if u == "M" else 12 * n)
        return _dt(d), _dt(d + timedelta(days=1))
    if expr.startswith("date("): d = date.fromisoformat(expr[5:-1]); return _dt(d), _dt(d + timedelta(days=1))
    # remaining families are covered by parse(); evaluation of composite forms is done by re-parsing the phrase
    raise ValueError("composite expression %s: evaluate via parse()" % expr)
