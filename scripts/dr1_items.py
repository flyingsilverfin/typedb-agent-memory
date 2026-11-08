"""DR1: build the reader's input for every arm from the HTTP Search captures (docs/DR1.md). No model.

    . var/dr1/env.sh; .venv/bin/python scripts/dr1_items.py

Arms (var/dr1/items/<arm>.jsonl, one line per sample or pilot question, Tier 1's item format; the reader sees `content`):
  S0     service today (flags off), the capture <s0_B>   B = 8192 (LoCoMo, LongMemEval-S, BEAM 100K) or 30000 (BEAM 1M)
  BOTH   TAM_TAIL_PACK=1 TAM_DATES=1, the capture <both_B>
  PACK   TAM_TAIL_PACK=1 only (BEAM 1M, B = 30000)
  DATES  TAM_DATES=1 only (every sampled question)
  CTRL   token-matched control for the pack (BEAM 1M): S0's list with its last item extended by randomly chosen messages of the
         same user that no S0 item and no pack line holds, as `[date] content` lines, until the extension has the pack's
         token count (greedy, a message that does not fit is skipped), seeded by the question id
  A1     InvMem's code, var/dr1/items/A1.jsonl from scripts/dr1_a1.py (not rewritten here)
`message_ids` are the dataset's base ids of every message an item holds (a window: the session slice first..last; a packed
item: its base item and each appended message), so Tier 1 can report the share of evidence inside the reader's prefix.
runs/dr1/items_meta.json holds counts only.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam import config  # noqa: E402
from tam.service.assemble import item_message_ids, parse_pack  # noqa: E402
from tam.service.core import message_key  # noqa: E402
import tiktoken  # noqa: E402

OUT = ROOT / "runs" / "dr1"
ITEMS = config.VAR_DIR / "items"
CAPS = config.VAR_DIR / "captures"
ENC = tiktoken.get_encoding("o200k_base")
FRAMING = 4
_tok: dict = {}


def ntok(text: str) -> int:
    n = _tok.get(text)
    if n is None:
        n = _tok[text] = len(ENC.encode(text, disallowed_special=()))
    return n


def base(b: str) -> str:
    return re.sub(r"#p\d+$", "", b)


class Mapper:
    """service message id -> (user, session, position, base id, rendered line) for the users of one dataset."""

    def __init__(self, ds: str, users: set):
        self.info: dict = {}
        self.sess: dict = defaultdict(list)
        self.user_mids: dict = defaultdict(list)
        for line in open(config.DATA_DIR / "prepared" / ds / "adds.jsonl"):
            a = json.loads(line)
            if a["user_id"] not in users:
                continue
            for i, m in enumerate(a["messages"]):
                mid = message_key(a["user_id"], a["request_id"], i)
                ts = m.get("timestamp")
                pre = ""
                if ts is not None:
                    d = datetime.fromtimestamp(int(ts) / 1000, tz=timezone.utc)
                    pre = "[%s] " % d.strftime("%Y-%m-%d %H:%M")
                key = (a["user_id"], a["session_id"])
                self.info[mid] = (a["user_id"], key, len(self.sess[key]), base(a["_message_ids"][i]), pre + m["content"])
                self.sess[key].append(mid)
                self.user_mids[a["user_id"]].append(mid)

    def members(self, item_id: str) -> list:
        """Service message ids an item holds."""
        if item_id.startswith("pack_"):
            b, extras = parse_pack(item_id)
            return self.members(("msg_" + b[0]) if len(b) == 1 else "win_%s_%s" % tuple(b)) + extras
        ids = item_message_ids(item_id)
        if item_id.startswith("win_") and len(ids) == 2:
            a, b = self.info[ids[0]], self.info[ids[1]]
            assert a[1] == b[1] and b[2] >= a[2], item_id
            return self.sess[a[1]][a[2]:b[2] + 1]
        return ids

    def bases(self, item_id: str) -> list:
        return sorted({self.info[m][3] for m in self.members(item_id)})


def read_capture(name: str, ds: str) -> dict:
    """Replies of capture `name` for a dataset; the sample-scope re-captures `<name>_x` (made after the sample was enlarged and
    the budgets moved) take precedence over the first full-pool captures."""
    out = {}
    for d in (name, name + "_x"):
        p = CAPS / d / (ds + ".jsonl")
        if p.exists():
            for line in open(p):
                x = json.loads(line)
                out[x["qa_id"]] = x
    return out


def to_items(mp: Mapper, reply: dict) -> list:
    return [{"content": d["content"], "message_ids": mp.bases(d["id"]), "score": d.get("score", 0.0)}
            for d in reply["response"]["data"]]


def list_tokens(items: list) -> int:
    return sum(ntok(i["content"]) + FRAMING for i in items)


def make_ctrl(mp: Mapper, qid: str, uid: str, s0: dict, pack: dict) -> tuple[list, dict]:
    s0d, pkd = s0["response"]["data"], pack["response"]["data"]
    last_s0, last_pk = s0d[-1]["content"], pkd[-1]["content"]
    if not last_pk.startswith(last_s0) or last_pk == last_s0:
        return None, {"reason": "pack adds nothing" if last_pk == last_s0 else "pack item does not extend s0 item"}
    target = ntok(last_pk) - ntok(last_s0)
    held = set()
    for d in s0d:
        held.update(mp.members(d["id"]))
    held.update(mp.members(pkd[-1]["id"]))
    pool = [m for m in mp.user_mids[uid] if m not in held]
    rng = random.Random("dr1-ctrl:" + qid)
    rng.shuffle(pool)
    text, added, used = last_s0, [], 0
    for m in pool:
        if target - used <= 2:
            break
        line = mp.info[m][4]
        cand = text + "\n" + line
        n = ntok(cand) - ntok(last_s0)
        if n > target:
            continue
        text, used = cand, n
        added.append(m)
    items = to_items(mp, s0)
    items[-1] = {"content": text, "message_ids": sorted(set(items[-1]["message_ids"]) | {mp.info[m][3] for m in added}),
                 "score": items[-1]["score"]}
    return items, {"target_tokens": target, "added_tokens": used, "added_messages": len(added),
                   "pack_messages": len(mp.members(pkd[-1]["id"])) - len(mp.members(s0d[-1]["id"]))}


def main() -> int:
    sample = json.loads((OUT / "sample.json").read_text())
    qs = sample["questions"] + [dict(p, budget=sample["budget"][p["dataset"]]) for p in sample["pilot"]]
    by_ds = defaultdict(list)
    for q in qs:
        by_ds[q["dataset"]].append(q)
    ITEMS.mkdir(parents=True, exist_ok=True)
    files = {a: open(ITEMS / (a + ".jsonl"), "w") for a in ("S0", "BOTH", "PACK", "DATES", "CTRL")}
    meta = {"arms": {}, "ctrl": {}, "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    stats = defaultdict(lambda: defaultdict(int))
    ctrl_rows = []
    for ds, lst in by_ds.items():
        mp = Mapper(ds, {q["user_id"] for q in lst})
        B = sample["budget"][ds]
        caps = {c: read_capture("%s_%d" % (c, B), ds) for c in ("s0", "both", "pack", "dates")}
        for q in lst:
            qid = q["qa_id"]
            built = {}
            for arm, cfg in (("S0", "s0"), ("BOTH", "both"), ("PACK", "pack"), ("DATES", "dates")):
                if arm == "PACK" and ds != "beam_1m":
                    continue
                r = caps[cfg].get(qid)
                if r is None or not r["ok"]:
                    stats[arm]["missing"] += 1
                    continue
                items = to_items(mp, r)
                built[arm] = items
                files[arm].write(json.dumps({"qa_id": qid, "items": items}, ensure_ascii=True) + "\n")
                stats[arm]["n"] += 1
                stats[arm]["tokens"] += list_tokens(items)
                stats[arm]["items"] += len(items)
            if ds == "beam_1m" and "S0" in built and "PACK" in built:
                items, info = make_ctrl(mp, qid, q["user_id"], caps["s0"][qid], caps["pack"][qid])
                if items is None:
                    stats["CTRL"]["no_pack"] += 1
                    items = built["S0"]            # the pack adds nothing: the control is the S0 list
                built["CTRL"] = items
                files["CTRL"].write(json.dumps({"qa_id": qid, "items": items}, ensure_ascii=True) + "\n")
                stats["CTRL"]["n"] += 1
                stats["CTRL"]["tokens"] += list_tokens(items)
                if info.get("added_tokens") is not None:
                    ctrl_rows.append(info)
            if "S0" in built:
                s0c = [i["content"] for i in built["S0"]]
                for arm, its in built.items():
                    if arm == "S0":
                        continue
                    same = [i["content"] for i in its] == s0c
                    stats[arm]["identical_to_S0"] += int(same)
                    stats[arm]["tokens_vs_S0"] += list_tokens(its) - list_tokens(built["S0"])
    for f in files.values():
        f.close()
    meta["arms"] = {a: dict(v) for a, v in stats.items()}
    if ctrl_rows:
        meta["ctrl"] = {"n": len(ctrl_rows), "mean_target_tokens": round(sum(r["target_tokens"] for r in ctrl_rows) / len(ctrl_rows), 1),
                        "mean_added_tokens": round(sum(r["added_tokens"] for r in ctrl_rows) / len(ctrl_rows), 1),
                        "max_abs_token_gap": max(abs(r["target_tokens"] - r["added_tokens"]) for r in ctrl_rows),
                        "mean_pack_messages": round(sum(r["pack_messages"] for r in ctrl_rows) / len(ctrl_rows), 1),
                        "mean_ctrl_messages": round(sum(r["added_messages"] for r in ctrl_rows) / len(ctrl_rows), 1)}
    (OUT / "items_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
