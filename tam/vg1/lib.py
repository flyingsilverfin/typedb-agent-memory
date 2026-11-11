"""VG1: per-question version groups built at Search time from the top 30 items (docs/VG1.md). Nothing is removed from the folder."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from tam.dg1.events import sentences
from tam.night4 import common as C
from tam.tier1.items import Item
from tam.ub1 import common as UC

TOP = 30
MAX_BLOCKS, MAX_MEMBERS = 3, 6
STOP = set("""about above after again against also because been before being below between both cannot could does doing down during each from further have having here hers herself himself into itself just more most myself once only other ours ourselves over same should some such than that their theirs them themselves then there these they this those through under until very were what when where which while whom will with would your yours yourself yourselves been like want need make made really thing things going able still much many""".split())
NEG = re.compile(r"\b(never|no longer|not|n't|none|nothing|nobody|without|stopped|quit|cancel(?:l)?ed|can't|won't|don't|haven't|didn't|isn't|wasn't)\b|n't\b", re.I)
NUM = re.compile(r"\d+(?:[.,]\d+)?")
MONTH = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", re.I)
MARK = re.compile(r"\s*->->.*$")


@dataclass
class Sent:
    text: str
    ts: int
    seq: int
    mid: str
    item: int


def user_sentences(items: list, msgs: dict) -> list:
    out, seen = [], set()
    for ii, it in enumerate(items[:TOP]):
        for mid in it.message_ids:
            if mid in seen or mid not in msgs:
                continue
            seen.add(mid)
            m = msgs[mid]
            spk, body = UC.split_speaker(m["text"])
            if spk.strip(": ").lower() == "assistant":
                continue
            body = MARK.sub("", body)
            for s in sentences(body):
                s = s.strip()
                if 25 <= len(s) <= 400:
                    out.append(Sent(s, m["ts"], m["seq"], mid, ii))
    return out


def words(s: str) -> set:
    return {w for w in re.findall(r"[a-z]{4,}", s.lower()) if w not in STOP}


def h_matrix(ss: list, vec: np.ndarray) -> np.ndarray:
    """H = 0.5 * E (IDF-weighted Dice of content words, IDF over this pool) + 0.5 * cosine (STAGE3_TAGS)."""
    ws = [words(s.text) for s in ss]
    df: dict = {}
    for w in ws:
        for x in w:
            df[x] = df.get(x, 0) + 1
    n = len(ss) + 1
    idf = {x: np.log(n / (1 + c)) + 0.5 for x, c in df.items()}
    k = len(ss)
    E = np.zeros((k, k))
    tot = [sum(idf[x] for x in w) for w in ws]
    for i in range(k):
        for j in range(i + 1, k):
            sh = ws[i] & ws[j]
            if sh:
                E[i, j] = E[j, i] = 2 * sum(idf[x] for x in sh) / max(tot[i] + tot[j], 1e-9)
    return 0.5 * E + 0.5 * (vec @ vec.T)


def day(ts: int) -> str:
    return datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def groups(ss: list, vec: np.ndarray, qvec: np.ndarray, floor: float, tau: float) -> list:
    """List of groups (each a list of Sent, date order, at most MAX_MEMBERS, >= 2 distinct dates), best first."""
    if not ss:
        return []
    cq = vec @ qvec
    keep = [i for i in range(len(ss)) if cq[i] >= floor]
    if len(keep) < 2:
        return []
    H = h_matrix([ss[i] for i in keep], vec[keep])
    parent = list(range(len(keep)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a in range(len(keep)):
        for b in range(a + 1, len(keep)):
            if H[a, b] >= tau:
                parent[find(a)] = find(b)
    comp: dict = {}
    for a in range(len(keep)):
        comp.setdefault(find(a), []).append(keep[a])
    out = []
    for mem in comp.values():
        if len({day(ss[i].ts) for i in mem}) < 2:
            continue
        mem = sorted(mem, key=lambda i: -cq[i])[:MAX_MEMBERS]
        if len({day(ss[i].ts) for i in mem}) < 2:
            continue
        out.append((max(cq[i] for i in mem), sorted(mem, key=lambda i: (ss[i].ts, ss[i].seq))))
    out.sort(key=lambda x: -x[0])
    return [[ss[i] for i in m] for _, m in out[:MAX_BLOCKS]]


def differ(a: str, b: str) -> bool:
    if bool(NEG.search(a)) != bool(NEG.search(b)):
        return True
    na, nb = set(NUM.findall(a)) | {m.lower() for m in MONTH.findall(a)}, set(NUM.findall(b)) | {m.lower() for m in MONTH.findall(b)}
    return bool(na) and bool(nb) and na != nb


def block_differs(g: list) -> bool:
    return any(differ(g[i].text, g[j].text) for i in range(len(g)) for j in range(i + 1, len(g)) if day(g[i].ts) != day(g[j].ts))


def render(g: list, conflict: bool) -> Item:
    lines = ["Statements about this over time:"]
    for k, s in enumerate(g):
        lines.append("[%s] %s%s" % (day(s.ts), s.text, " (latest)" if k == len(g) - 1 else ""))
    if conflict and block_differs(g):
        lines.append("These statements differ.")
    return Item("\n".join(lines), sorted({s.mid for s in g}), None)


def with_blocks(items: list, gs: list, conflict: bool) -> list:
    return [render(g, conflict) for g in gs] + list(items)
