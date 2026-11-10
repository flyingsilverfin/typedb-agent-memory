"""UB1 shared helpers: the 136 DR1 questions, gold evidence messages, rung rendering (docs/UB1.md). No model calls here."""
from __future__ import annotations

import ast
import hashlib
import json
import re
from datetime import date, datetime, timezone
from pathlib import Path

from tam import config
from tam.dg1 import grammar
from tam.dg1.events import sentences

ROOT = config.REPO_ROOT
DS = ("locomo_refined", "longmemeval_s", "beam_100k", "beam_1m")
UB = ROOT / "var" / "ub1"
RUNS = ROOT / "runs" / "ub1"
FAIL_CSV = Path("/home/user/research/aml-typedb-memory/deck/failures.csv")
DR1_ANS = ROOT / "var" / "dr1" / "work" / "answers"
SEED = 20261107
SPEAKER = re.compile(r"^([A-Z][\w .'\-]{0,40}?):\s")
# duration questions: frozen in the pre-registration (matched on the question text only)
DURATION_RX = re.compile(r"\b(how (many|long)\b[^?]*\b(days?|weeks?|months?|years?|hours?)\b|how long\b|how much time\b|"
                         r"(days?|weeks?|months?|years?) (passed|elapsed|between|apart|before|after|since)\b|"
                         r"time (between|elapsed|passed))", re.I)


def as_list(v):
    if isinstance(v, list):
        return v
    if v in (None, "None", ""):
        return []
    try:
        x = ast.literal_eval(v)
        return x if isinstance(x, list) else [x]
    except Exception:  # noqa: BLE001
        return [v]


def load_questions() -> list[dict]:
    """The 136 analysed DR1 questions (those with an S0 row), in DR1's sample order, with groups."""
    s0 = {}
    for ds in DS:
        for line in open(DR1_ANS / f"{ds}_S0.jsonl"):
            r = json.loads(line)
            s0[r["qa_id"]] = r
    sample = json.loads((ROOT / "runs/dr1/sample.json").read_text())
    fg = {}
    import csv
    for r in csv.DictReader(open(FAIL_CSV)):
        fg[r["qid"]] = r["group"]
    out = []
    for sq in sample["questions"]:
        if sq["qa_id"] not in s0:
            continue
        q = None
        for line in open(ROOT / "data/prepared" / sq["dataset"] / "questions.jsonl"):
            if f'"{sq["qa_id"]}"' in line[:200]:
                q = json.loads(line)
                break
        q["_dataset"] = sq["dataset"]
        q["_evidence"] = as_list(q.get("evidence"))
        q["_abst"] = bool(q.get("_abstention")) or not q["_evidence"]
        q["_group"] = fg.get(q["qa_id"], "NONE_S0_OK")
        q["_duration"] = bool(DURATION_RX.search(q["query"]))
        q["_s0"] = s0[q["qa_id"]]
        out.append(q)
    return out


def load_messages(ds: str, users: set) -> dict:
    """base message id -> dict(ts, text, seq, user)."""
    m = {}
    seq = 0
    for line in open(ROOT / "data/prepared" / ds / "adds.jsonl"):
        a = json.loads(line)
        if a["user_id"] not in users:
            continue
        for i, msg in enumerate(a["messages"]):
            bid = re.sub(r"#p\d+$", "", a["_message_ids"][i])
            m[bid] = {"ts": int(msg["timestamp"]), "text": msg["content"], "seq": seq, "user": a["user_id"]}
            seq += 1
    return m


def dt(ts: int) -> datetime:
    return datetime.fromtimestamp(ts / 1000, tz=timezone.utc)


def prefix(ts: int) -> str:
    return "[%s] " % dt(ts).strftime("%Y-%m-%d %H:%M")


def evidence_messages(q: dict, msgs: dict) -> list[dict]:
    ev = [dict(msgs[e], id=e) for e in q["_evidence"] if e in msgs]
    return sorted(ev, key=lambda x: (x["ts"], x["seq"]))


def select_sentences(texts_sents: list[list[str]], qvec, vecs: list) -> list[list[str]]:
    raise NotImplementedError


def split_speaker(text: str) -> tuple[str, str]:
    m = SPEAKER.match(text)
    return (m.group(1) + ": ", text[m.end():]) if m else ("", text)


def pick(sents: list[str], sims) -> list[str]:
    """The 2 most similar sentences, kept in message order."""
    if len(sents) <= 2:
        return sents
    top = sorted(range(len(sents)), key=lambda i: -sims[i])[:2]
    return [sents[i] for i in sorted(top)]


def r2_line(ev: dict, chosen: list[str]) -> str:
    spk, _ = split_speaker(ev["text"])
    return "%s%s%s" % (prefix(ev["ts"]), spk, " ".join(c[:400] for c in chosen))


def resolve_inline(text: str, anchor: date) -> str:
    """Append ' [= YYYY-MM-DD]' (or a range) after relative phrases, resolved by the DG1 grammar."""
    out, last = [], 0
    for m in grammar.parse(text, anchor):
        if "anchor" not in m.expr:
            continue
        a, b = m.first_day, m.last_day
        out.append(text[last:m.end_char])
        out.append(" [= %s]" % (a.isoformat() if a == b else "%s..%s" % (a.isoformat(), b.isoformat())))
        last = m.end_char
    out.append(text[last:])
    return "".join(out)


def r3_line(n: int, d: date, speaker: str, body: str) -> str:
    return "day %d · %s: %s%s" % (n, d.strftime("%A %d %b %Y"), speaker, body)


def timeline(entries: list[tuple[date, str, str]], numbered: bool = False) -> list[str]:
    """entries: (date, speaker, body already resolved), sorted. Day 1 is the first line's date."""
    d0 = entries[0][0]
    lines = [r3_line((d - d0).days + 1, d, spk, body) for d, spk, body in entries]
    return ["Line %d · %s" % (i + 1, l) for i, l in enumerate(lines)] if numbered else lines


def pair_table(dates: list[date]) -> str:
    n = len(dates)
    if n < 2:
        return ""
    if n <= 6:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        head = "Day differences between the listed lines:"
    else:
        pairs = [(i, i + 1) for i in range(n - 1)]
        head = "Day differences between consecutive listed lines:"
    rows = []
    for i, j in pairs:
        k = (dates[j] - dates[i]).days
        rows.append("line %d → line %d: %d day%s" % (i + 1, j + 1, k, "" if abs(k) == 1 else "s"))
    return head + "\n" + "\n".join(rows)


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()
