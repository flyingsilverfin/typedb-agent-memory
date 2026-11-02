"""N1: local-LLM lexical knowledge for the tags WordNet does not cover — acronym expansions and short definitions —
from the local chat model on the Mac (Ollama, qwen3:30b-a3b-instruct-2507; no paid API), cached and resumable.

    .venv/bin/python scripts/lex_llm.py candidates                       # counts, runs/lex/llm_terms.json
    .venv/bin/python scripts/lex_llm.py acronyms [--workers 2]           # -> runs/lex/acronyms.json
    .venv/bin/python scripts/lex_llm.py define --scope oov|wn --sets b1,p2[,lme] [--workers 2]
                                                                          # -> runs/lex/definitions.json (merged)

Every request and reply is appended to runs/lex/llm_calls.jsonl (the cache: a batch already answered is not asked
again). Refuses to run before 03:45 UTC on 2026-11-02 (another experiment is judging on the Mac until then).

Context: each term is shown with one memory text that uses it (the first in store order b1, p2, lme), so the
definition is of the sense the user's chats use ("flask" the web framework, "dashboard" the web page).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.lex import data as LD  # noqa: E402
from tam.lex.normalize import Normaliser, acronyms_from_wordnet  # noqa: E402
from tam.lex.wordnet import Lexicon  # noqa: E402

LEX = ROOT / "runs/lex"
CALLS = LEX / "llm_calls.jsonl"
NOT_BEFORE = dt.datetime(2026, 11, 2, 3, 45, tzinfo=dt.timezone.utc)
_lock = threading.Lock()

ACR_PROMPT = """Each numbered item is a short term taken from notes an assistant keeps about a user (software projects \
or personal life), with one example sentence that uses it. If the term is an acronym or abbreviation, give its \
expansion as used in the example (e.g. "2fa" -> "two-factor authentication", "api" -> "application programming \
interface", "pm" in "3 PM" -> "post meridiem"). If it is not an acronym or abbreviation (an ordinary word, a name, \
a product or brand that is not short for something), give null. Answer with a JSON object mapping each item number \
to the expansion (lower case) or null.

{items}"""

DEF_PROMPT = """Each numbered item is a short term (a tag) taken from notes an assistant keeps about a user (software \
projects or personal life), with one example sentence that uses it. For each term write a short dictionary \
definition (one sentence, at most 20 words) of what the term means as used in the example — the general concept, \
not the user's situation; do not repeat the term itself as the first word. Answer with a JSON object mapping each \
item number to its definition.

{items}"""


def guard():
    now = dt.datetime.now(dt.timezone.utc)
    if now < NOT_BEFORE:
        raise SystemExit(f"refusing to call the chat model before {NOT_BEFORE.isoformat()} (now {now.isoformat()})")


def terms_with_context(sets: list[str]) -> dict[str, dict]:
    """tag (lemma-normalised) -> {"context": first memory text using it, "set": ..., "in_wn": bool, "count": n}."""
    lex = Lexicon.load()
    N = Normaliser(lex)
    out: dict[str, dict] = {}
    for st in sets:
        for uid, d in LD.load_dumps(st).items():
            bt = LD.base_tags(st, d)
            for m in LD.live(d):
                for t in bt[m["mid"]]:
                    lt = N(t, "lemma")
                    if lt not in out:
                        out[lt] = {"context": m["text"], "set": st, "in_wn": lex.has(lt), "count": 0}
                    out[lt]["count"] += 1
    return out


def acronym_candidates(terms: dict) -> dict[str, dict]:
    """Terms not in WordNet's own acronym table that look like acronyms: 2-6 characters and written in capitals in
    their example ("2FA", "API", "SEO", "UX")."""
    out = {}
    for t, x in terms.items():
        if not re.fullmatch(r"[a-z0-9]{2,6}", t) or t.isdigit():
            continue
        caps = {w.lower() for w in re.findall(r"[A-Za-z0-9/]+", x["context"]) if w.upper() == w
                and any(c.isalpha() for c in w)}
        if t in caps:
            out[t] = x
    return out


def call(model, prompt: str, keys: list[str]) -> dict:
    h = hashlib.sha256((model.model + "\x00" + prompt).encode()).hexdigest()
    cached = load_calls().get(h)
    if cached is not None:
        return cached
    schema = {"type": "object", "properties": {k: {"type": ["string", "null"]} for k in keys},
              "required": keys, "additionalProperties": False}
    for attempt in range(3):
        try:
            out, res = model.chat_json([{"role": "user", "content": prompt}], schema, max_tokens=2000)
            rec = {"hash": h, "prompt": prompt, "reply": out, "seconds": round(res.seconds, 2),
                   "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
                   "model": model.model, "at": dt.datetime.now(dt.timezone.utc).isoformat()}
            with _lock:
                with CALLS.open("a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                _CACHE[h] = out
            return out
        except Exception as e:                              # noqa: BLE001
            print(f"  call failed ({attempt + 1}/3): {str(e)[:200]}", flush=True)
            time.sleep(5 * (attempt + 1))
    return {}


_CACHE: dict = {}


def load_calls() -> dict:
    if not _CACHE and CALLS.exists():
        for line in CALLS.open():
            r = json.loads(line)
            _CACHE[r["hash"]] = r["reply"]
    return _CACHE


def batched(items: list[tuple[str, str]], size: int) -> list[list[tuple[str, str]]]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def run_batches(model, template: str, items: list[tuple[str, str]], size: int, workers: int,
                deadline: float | None = None) -> dict[str, str]:
    batches = batched(items, size)
    out: dict[str, str] = {}
    t0 = time.time()

    def one(b):
        if deadline is not None and time.time() > deadline:
            return {}
        lines = [f'{i + 1}. term: "{t}" — example: "{ctx[:300]}"' for i, (t, ctx) in enumerate(b)]
        keys = [str(i + 1) for i in range(len(b))]
        rep = call(model, template.format(items="\n".join(lines)), keys)
        return {t: rep.get(str(i + 1)) for i, (t, _) in enumerate(b)}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, b) for b in batches]
        for k, f in enumerate(as_completed(futs), 1):
            out.update(f.result())
            if k % 10 == 0 or k == len(batches):
                print(f"  {k}/{len(batches)} batches ({time.time() - t0:.0f} s)", flush=True)
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("candidates", "acronyms", "define"))
    ap.add_argument("--sets", default="b1,p2,lme")
    ap.add_argument("--scope", default="oov", choices=("oov", "wn", "all"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=15)
    ap.add_argument("--deadline", default=None, help="UTC time HH:MM after which no new batch is sent")
    a = ap.parse_args(argv)
    sets = a.sets.split(",")
    terms = terms_with_context(["b1", "p2", "lme"])
    lex = Lexicon.load()
    wn_acr = acronyms_from_wordnet(lex, lex.upper)
    cand = {t: x for t, x in acronym_candidates(terms).items() if t not in wn_acr}
    if a.cmd == "candidates":
        rep = {"terms": len(terms), "in_wn": sum(x["in_wn"] for x in terms.values()),
               "by_set": {s: {"terms": sum(1 for x in terms.values() if x["set"] == s),
                              "oov": sum(1 for x in terms.values() if x["set"] == s and not x["in_wn"])}
                          for s in ("b1", "p2", "lme")},
               "acronym_candidates": len(cand), "acronym_sample": sorted(cand)[:80]}
        (LEX / "llm_terms.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1))
        return 0
    guard()
    from tam.models import ChatModel
    model = ChatModel()
    if a.cmd == "acronyms":
        items = [(t, x["context"]) for t, x in sorted(cand.items())]
        res = run_batches(model, ACR_PROMPT, items, 20, a.workers)
        table = {t: [e.strip().lower()] for t, e in res.items() if e and e.strip() and e.strip().lower() != t}
        (LEX / "acronyms.json").write_text(json.dumps(table, indent=1, ensure_ascii=False))
        print(f"{len(items)} candidates -> {len(table)} expansions -> {LEX / 'acronyms.json'}")
        return 0
    # define
    want = [(t, x) for t, x in terms.items()
            if (a.scope == "all" or (a.scope == "oov") == (not x["in_wn"])) and _in_sets(t, x, sets)]
    path = LEX / "definitions.json"
    have = json.loads(path.read_text()) if path.exists() else {}
    items = [(t, x["context"]) for t, x in sorted(want, key=lambda kv: (-kv[1]["count"], kv[0])) if t not in have]
    print(f"{len(want)} terms in scope, {len(items)} to define", flush=True)
    deadline = None
    if a.deadline:
        hh, mm = map(int, a.deadline.split(":"))
        deadline = dt.datetime(2026, 11, 2, hh, mm, tzinfo=dt.timezone.utc).timestamp()
    res = run_batches(model, DEF_PROMPT, items, a.batch, a.workers, deadline)
    have.update({t: d.strip() for t, d in res.items() if d and d.strip()})
    path.write_text(json.dumps(have, indent=1, ensure_ascii=False))
    print(f"{len(have)} definitions -> {path}")
    return 0


def _in_sets(t: str, x: dict, sets: list[str]) -> bool:
    return x["set"] in sets


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
