"""DG1 step 4 helpers: split a duration/ordering question into event phrases, match phrases to messages (lexical),
read the gold number, compute the answer from two event days."""
from __future__ import annotations
import math
import re
from collections import Counter
from datetime import date

STOP = set("""a an the of to in on at for from by with and or but is are was were be been being do does did done have has had having i me my we our you your he she it they them their his her its this that these those
what which who whom when where how many much long days day weeks week months month years year hours hour passed pass between since before after ago first last earlier later more most recently recent time take took
taken happen happened event events order can could would will shall should may might about into out up down over then than so as if not no yes also any some each other another one two three""".split())
NUMW = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
        "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
UNITS = ("day", "week", "month", "year", "hour", "minute")


def toks(s: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9']+", s.lower()):
        w = w.strip("'")
        if w in STOP or len(w) < 2: continue
        for suf in ("ing", "ed", "es", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 4: w = w[: -len(suf)]; break
        out.append(w)
    return out


def split_events(q: str):
    """-> (kind, [A, B] or [A]) kind in between|beforeafter|since|ago|or|none"""
    q = q.strip().rstrip("?.")
    m = re.search(r"\bbetween (?:the (?:time|day|date|moment) )?(?:when )?(.+?),? and (?:the (?:time|day|date|moment) )?(?:when )?(.+)$", q, re.I)
    if m: return "between", [m.group(1), m.group(2)]
    m = re.search(r"how (?:many|much|long)\b.*?\b(?:days?|weeks?|months?|years?)? (before|after) (?:the (?:time|day) )?(?:when )?(.+?) (?:did|had|was|were|do|does) (.+)$", q, re.I)
    if m: return "beforeafter", [m.group(2), m.group(3)]
    m = re.search(r"\bsince (?:the (?:time|day) )?(?:when )?(.+?)(?:,? (?:when|that|and|until|before|to the time)\b(.+))$", q, re.I)
    if m: return "between", [m.group(1), m.group(2)]
    m = re.search(r"\bhow (?:many|long)\b.*?\bfrom (?:the (?:time|day) )?(?:when )?(.+?) (?:to|until|till) (?:the (?:time|day) )?(?:when )?(.+)$", q, re.I)
    if m: return "between", [m.group(1), m.group(2)]
    m = re.search(r"\bsince (?:the (?:time|day) )?(?:when )?(.+)$", q, re.I)
    if m: return "since", [m.group(1)]
    m = re.search(r"\b(?:ago)\b", q, re.I)
    if re.search(r"how (?:long|many).*\bago\b", q, re.I): return "ago", [re.sub(r"(?i)how (?:long|many \w+) ago (?:did|was|were|had)\b", "", q)]
    m = re.search(r"\b(?:first|earlier|earliest|later|latest|last|more recently|most recently),? (?:the |a |an |my )?(.+?) or (?:the |a |an |my )?(.+)$", q, re.I)
    if m: return "or", [m.group(1), m.group(2)]
    m = re.search(r"\b(?:did|do|was|were|has|have|had) (?:I |we )?(?:the |a |an |my )?(.+?) (?:first|earlier|before|or) ?(.*?) (?:or|first|before) (.+)$", q, re.I)
    if re.search(r"^(?:which|what)\b.*\bor\b", q, re.I) and " or " in q:
        a, b = q.rsplit(" or ", 1); a = re.split(r",| first|, the| -", a)[-1] if "," in a else a
        return "or", [a, b]
    return "none", [q]


def unit_of(q: str, gold: str):
    for src in (q, gold):
        m = re.search(r"\b(day|week|month|year|hour|minute)s?\b", src, re.I)
        if m: return m.group(1).lower()
    return "day"


def gold_numbers(gold) -> list[int]:
    s = " ".join(gold) if isinstance(gold, list) else str(gold)
    nums = []
    for m in re.finditer(r"\b(\d+|" + "|".join(NUMW) + r")\b(?:[ -]+(?:and a half )?)(day|week|month|year|hour|minute)s?", s, re.I):
        t = m.group(1).lower(); nums.append(int(t) if t.isdigit() else NUMW[t])
    if not nums:
        for m in re.finditer(r"\b\d+\b", s): nums.append(int(m.group(0)))
    return nums


def compute(delta_days: int, unit: str) -> int:
    d = abs(delta_days)
    if unit == "day": return d
    if unit == "week": return round(d / 7)
    if unit == "month": return round(d / 30.4375)
    if unit == "year": return round(d / 365.25)
    return d * 24 if unit == "hour" else d * 1440


def sentences(text: str):
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


class Matcher:
    def __init__(self, texts: list[str]):
        self.toks = [toks(t) for t in texts]
        df = Counter(w for t in self.toks for w in set(t))
        n = len(texts) + 1
        self.idf = {w: math.log(n / (1 + c)) + 0.5 for w, c in df.items()}

    def score(self, phrase: str, i: int) -> float:
        p = set(toks(phrase)); t = self.toks[i]
        if not p or not t: return 0.0
        sh = p & set(t)
        return sum(self.idf.get(w, 1.0) for w in sh) / (len(t) ** 0.25)

    def best(self, phrase: str, exclude: int = -1):
        sc = [(self.score(phrase, i), -i) for i in range(len(self.toks)) if i != exclude]
        if not sc: return None, 0.0
        s, ni = max(sc)
        return -ni, s


def sent_score(phrase: str, sent: str) -> float:
    p = set(toks(phrase)); t = set(toks(sent))
    return len(p & t) / (len(p) or 1)
