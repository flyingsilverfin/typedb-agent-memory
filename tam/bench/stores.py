"""Extraction stores and dataset messages for the E0 benchmark (read-only).

**The store contract** (what any extractor must write to be scored): a directory with one sub-directory per user
(`beam_100k_conv-1`, `longmemeval_s_q004`, ...) holding `store.json`:

    {"user_id": "beam_100k:conv-1", "user_name": "Craig Baker",            # user_name optional
     "memories": [{"mid": "mem0001",                                       # unique within the user
                   "text": "...",                                         # one self-contained sentence
                   "evidence": ["beam_100k:conv-1:b1:m2", ...],           # dataset message ids it rests on
                   "slot": "budget_tracker|deadline",                     # identity: subject|attribute (or "key")
                   "subject": "budget_tracker",                           # optional (default: slot before "|")
                   "subjects": [...], "tags": [...],                      # optional
                   "kind": "fact|preference|event|intent|...",            # optional
                   "value": "...", "card": "one|many"}],                  # optional
     "retractions": [{"memories": [...]}]}                                # optional: retracted mids are ignored

and optionally `extractions.jsonl` (one row per model call: add_index, prompt_tokens, completion_tokens, seconds)
for the cost proxies. Stage 3's TypedStore dumps (runs/typed/*) already have this shape.

**Named store sets** are the extractions the labels were made on; the label files cite memories through them
(provenance and anchors), never through text.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

from tam import config

ROOT = config.REPO_ROOT

# name -> directory of <user>/store.json (or a single-file pattern for the O1 pilot keyings)
STORE_SETS = {
    "phaseA": "runs/typed/sample",
    "b0": "runs/typed/b0/sample",
    "b02-v3a": "runs/typed/b02/v3a",
    "b02-v3b": "runs/typed/b02/v3b",
    "b02-v3c": "runs/typed/b02/v3c",
    "b1": "runs/typed/b1/sample",
    "p2": "runs/typed/p2/stores",
    "onto-o1a": "runs/onto/pilot/{udir}/store_o1a.json",
    "onto-o1b": "runs/onto/pilot/{udir}/store_o1b.json",
    "onto-free": "runs/onto/pilot/{udir}/store_free.json",
}


def udir(user_id: str) -> str:
    return user_id.replace(":", "_")


def user_of_dir(name: str) -> str:
    for ds in ("beam_100k", "beam_1m", "longmemeval_s", "locomo_refined"):
        if name.startswith(ds + "_"):
            return ds + ":" + name[len(ds) + 1:]
    return name


def dataset_of(user_id: str) -> str:
    return user_id.split(":", 1)[0]


# ------------------------------------------------------------------------------------------------ stores
def live(dump: dict) -> list[dict]:
    dead = {x for r in dump.get("retractions", []) for x in r.get("memories", [])}
    return [m for m in dump.get("memories", []) if m["mid"] not in dead]


def slot_of(m: dict) -> str:
    s = m.get("slot") or m.get("key") or ""
    return s.split("#")[0] if "#" in s and "|" in s.split("#")[0] else s


def subject_of(m: dict) -> str:
    if m.get("subject"):
        return str(m["subject"])
    return slot_of(m).split("|", 1)[0]


def normalise(dump: dict) -> dict:
    """A store dump with every field the scorer reads filled (slot, subject, tags, subjects, kind, card)."""
    out = dict(dump)
    mems = []
    for m in dump.get("memories", []):
        x = dict(m)
        x["slot"] = slot_of(m)
        x["key"] = m.get("key") or x["slot"]
        x["subject"] = subject_of(m)
        x.setdefault("subjects", [])
        x["subjects"] = x["subjects"] or []
        x.setdefault("tags", None)
        x.setdefault("kind", "fact")
        x.setdefault("card", "one")
        x.setdefault("value", "")
        x["evidence"] = list(m.get("evidence") or [])
        mems.append(x)
    out["memories"] = mems
    out.setdefault("retractions", [])
    return out


def load_store_dir(d: Path | str, users: Optional[Iterable[str]] = None, prefix: Optional[str] = None) -> dict:
    """user_id -> normalised dump for every <user>/store.json under d (optionally only some users / a dataset)."""
    d = Path(d)
    if not d.is_absolute():
        d = ROOT / d
    want = set(users) if users is not None else None
    out = {}
    for p in sorted(d.glob("*/store.json")):
        uid = user_of_dir(p.parent.name)
        if prefix and not uid.startswith(prefix):
            continue
        if want is not None and uid not in want:
            continue
        dump = json.loads(p.read_text())
        dump.setdefault("user_id", uid)
        out[dump["user_id"]] = normalise(dump)
    return out


@lru_cache(maxsize=4096)
def _named_store(name: str, user_id: str) -> Optional[dict]:
    pat = STORE_SETS[name]
    if "{udir}" in pat:
        p = ROOT / pat.format(udir=udir(user_id))
    else:
        p = ROOT / pat / udir(user_id) / "store.json"
    if not p.exists():
        return None
    dump = json.loads(p.read_text())
    dump.setdefault("user_id", user_id)
    return normalise(dump)


def named_memory(store: str, user_id: str, mid: str) -> Optional[dict]:
    """A memory of a named store set (the labels' provenance), or None."""
    dump = _named_store(store, user_id)
    if dump is None:
        return None
    for m in dump["memories"]:
        if m["mid"] == mid:
            return m
    return None


def extraction_stats(d: Path | str, users: Optional[Iterable[str]] = None) -> dict:
    """Cost proxies from extractions.jsonl: calls, prompt / completion tokens and seconds per call."""
    d = Path(d)
    if not d.is_absolute():
        d = ROOT / d
    want = set(users) if users is not None else None
    calls = pt = ct = rows = 0
    secs = []
    for p in sorted(d.glob("*/extractions.jsonl")):
        if want is not None and user_of_dir(p.parent.name) not in want:
            continue
        for line in p.open():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows += 1
            if not r.get("prompt_tokens"):
                continue                  # an Add without a user message (no call) or a reused reply
            calls += 1
            pt += int(r.get("prompt_tokens") or 0)
            ct += int(r.get("completion_tokens") or 0)
            if r.get("seconds") is not None:
                secs.append(float(r["seconds"]))
    secs.sort()
    return {"extraction_rows": rows, "calls": calls, "prompt_tokens_per_call": round(pt / calls, 1) if calls else None,
            "completion_tokens_per_call": round(ct / calls, 1) if calls else None,
            "seconds_per_call_median": secs[len(secs) // 2] if secs else None}


# ------------------------------------------------------------------------------------------------ messages
def _adds_path(dataset: str) -> Path:
    return config.DATA_DIR / "prepared" / dataset / "adds.jsonl"


_MSG_CACHE: dict[str, dict] = {}
_ADDS_CACHE: dict[str, int] = {}


def load_messages(users: Iterable[str]) -> dict[str, dict[str, dict]]:
    """user_id -> {message id: {"role", "content", "ts", "add"}} for the requested users, one scan per dataset file.
    Also counts each user's Adds (adds_of)."""
    users = set(users)
    todo = {u for u in users if u not in _MSG_CACHE}
    by_ds: dict[str, set] = {}
    for u in todo:
        by_ds.setdefault(dataset_of(u), set()).add(u)
    for ds, us in by_ds.items():
        p = _adds_path(ds)
        for u in us:
            _MSG_CACHE[u] = {}
            _ADDS_CACHE[u] = 0
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                i = line.find('"user_id": "')
                if i < 0:
                    continue
                uid = line[i + 12: line.find('"', i + 12)]
                if uid not in us:
                    continue
                a = json.loads(line)
                _ADDS_CACHE[uid] += 1
                for m, mid in zip(a["messages"], a["_message_ids"]):
                    row = {"role": m.get("role"), "content": m.get("content") or "", "ts": m.get("timestamp"),
                           "add": a.get("request_id")}
                    _MSG_CACHE[uid][mid] = row
                    if "#" in mid:            # a split message: its base id resolves to its first part's row
                        _MSG_CACHE[uid].setdefault(base_id(mid), row)
    return {u: _MSG_CACHE[u] for u in users}


def adds_of(user_id: str) -> int:
    load_messages([user_id])
    return _ADDS_CACHE.get(user_id, 0)


def base_id(mid: str) -> str:
    return mid.split("#")[0]


def role_of(msgs: dict, mid: str) -> Optional[str]:
    m = msgs.get(mid) or msgs.get(base_id(mid))
    return m["role"] if m else None


def user_evidence(m: dict, msgs: dict) -> list[str]:
    """The memory's evidence ids whose message is the user's."""
    return [e for e in m["evidence"] if role_of(msgs, e) == "user"]
