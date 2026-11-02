"""Stage 3 Phase A: run the typed-layer extractor over every Add of a few users, resolve, dump the typed store.

    .venv/bin/python scripts/typed_sample.py --users beam_100k:conv-3,beam_100k:conv-1,longmemeval_s:q368 \
        [--out runs/typed/sample] [--max-calls 150] [--threads 3] [--max-adds N]

Per user, Adds go through extract -> resolve in platform order (the extractor sees the keys the resolver holds
after the previous Add). Every model reply is written to <out>/<user>/extractions.jsonl as soon as it returns, and a
rerun replays those replies instead of calling the model, so the run resumes and re-resolves for free. At the end
<out>/<user>/store.json holds the typed store (memories, supersessions, conflicts, retractions, resolver log) and
<out>/summary.json the call costs.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam import config  # noqa: E402
from tam.typed.extract import ChunkMessage, Extractor, postprocess  # noqa: E402
from tam.typed.resolve import MessageRef, TypedStore, looks_never, ms_to_datetime, positive_form  # noqa: E402


def dataset_of(user_id: str) -> str:
    return user_id.split(":", 1)[0]


def load_adds(user_id: str) -> list[dict]:
    path = config.DATA_DIR / "prepared" / dataset_of(user_id) / "adds.jsonl"
    tag = '"user_id": "%s"' % user_id
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if tag in line:
                a = json.loads(line)
                if a["user_id"] == user_id:
                    out.append(a)
    return out


def user_name(adds: list[dict]) -> str | None:
    for a in adds:
        for m in a["messages"]:
            if m.get("role") == "user":
                label = m["content"].split(": ", 1)[0]
                return None if label.lower() in ("user", "") or len(label) > 40 else label
    return None


class Budget:
    def __init__(self, n: int):
        self.left = n
        self.lock = threading.Lock()

    def take(self) -> bool:
        with self.lock:
            if self.left <= 0:
                return False
            self.left -= 1
            return True


# Resolver and prompt configurations. v1 = Phase A (commit bf8a44c); v2 = B0: described keys, user-only facts,
# the "same thing?" check (threshold calibrated by scripts/typed_calibrate.py on the Phase A links), extensions.
_BASE = {"ordered_never": False, "require_update_flag": False, "keep_changes": False}
CONFIGS = {
    "v1": {**_BASE, "same_thing": None, "describe_keys": False, "user_only": False, "extend": False, "max_keys": 80},
    "v2": {**_BASE, "same_thing": 0.80, "describe_keys": True, "user_only": True, "extend": True, "max_keys": 60},
    # B0.2: v2 + never-claims ordered + the echo-guard fix; v3b also needs the extractor's `updates` flag for a
    # forward supersession. Both read the same model replies (prompt v3); v3a ignores the flag.
    "v3a": {**_BASE, "same_thing": 0.80, "describe_keys": True, "user_only": True, "extend": True, "max_keys": 60,
            "ordered_never": True, "keep_changes": True},
    "v3b": {**_BASE, "same_thing": 0.80, "describe_keys": True, "user_only": True, "extend": True, "max_keys": 60,
            "ordered_never": True, "keep_changes": True, "require_update_flag": True},
    # v3c: v3a's store (the same "same thing?" grouping); Search renders per-slot timelines instead of
    # current-state lines and uses none of the resolver's supersession or conflict links
    # (scripts/typed_smoke.py --render timeline).
    "v3c": {**_BASE, "same_thing": 0.80, "describe_keys": True, "user_only": True, "extend": True, "max_keys": 60,
            "ordered_never": True, "keep_changes": True},
    # P2: v3c's store and resolver with prompt v4 (v3 + tags) on gpt-4o-mini; KNOWN KEYS lines show each key's tags
    # (scripts/typed_p2.py builds the OpenAI extractor; this CLI's Extractor stays the local v3 one).
    "v4": {**_BASE, "same_thing": 0.80, "describe_keys": True, "user_only": True, "extend": True, "max_keys": 60,
           "ordered_never": True, "keep_changes": True, "show_tags": True, "prompt": "v4"},
}


def run_user(user_id: str, out: Path, extractor: Extractor, budget: Budget, max_adds: int | None,
             cfg: dict = CONFIGS["v1"], embedder=None, skip_no_user: bool = False) -> dict:
    udir = out / user_id.replace(":", "_")
    udir.mkdir(parents=True, exist_ok=True)
    path = udir / "extractions.jsonl"
    cached = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("error"):          # a failed call is retried on the next run
                    cached.pop(r["add_index"], None)
                    continue
                cached[r["add_index"]] = r
    (udir / "issues_replay.jsonl").unlink(missing_ok=True)
    adds = load_adds(user_id)
    if max_adds:
        adds = adds[:max_adds]
    name = user_name(adds)
    store = TypedStore(user_id, [name] if name else [], same_thing=cfg["same_thing"],
                       extend_on_superset=cfg["extend"], ordered_never=cfg["ordered_never"],
                       require_update_flag=cfg["require_update_flag"])
    upos = 0
    stats = {"user_id": user_id, "adds": len(adds), "calls": 0, "replayed": 0, "stopped_at": None}
    with open(path, "a", encoding="utf-8") as fout:
        for ai, a in enumerate(adds):
            msgs, refs = [], []
            for m, mid in zip(a["messages"], a["_message_ids"]):
                t = ms_to_datetime(m.get("timestamp"))
                msgs.append(ChunkMessage(m["content"], m.get("role", "user"), t.date().isoformat()))
                refs.append(MessageRef(mid, t, upos, m.get("role", "user")))
                upos += 1
            chunk_text = "\n".join(m.content for m in msgs)
            keys = store.key_list(chunk_text, max_keys=cfg["max_keys"], describe=cfg["describe_keys"],
                                  **({"show_tags": True} if cfg.get("show_tags") else {}))
            if ai in cached:
                rec = cached[ai]
                stmts, issues = postprocess(rec.get("raw") or "{}", msgs, store.known_pairs(), store.user_names,
                                            cfg["user_only"], cfg["keep_changes"])
                stats["replayed"] += 1
            elif skip_no_user and not any(m.role != "assistant" for m in msgs):
                # an Add with no user message holds no user fact: no call (BEAM: a long assistant reply alone)
                stmts, issues = [], []
                rec = {"add_index": ai, "request_id": a["request_id"], "skipped": "no user message",
                       "raw": json.dumps({"statements": []}), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                stats["skipped"] = stats.get("skipped", 0) + 1
            else:
                if not budget.take():
                    stats["stopped_at"] = ai
                    break
                try:
                    ex = extractor.extract(msgs, keys, name, store.known_pairs())
                except Exception as e:  # a failed call is recorded and skipped, never retried silently
                    print(f"{user_id} add {ai}: model error {e!r}", flush=True)
                    rec = {"add_index": ai, "request_id": a["request_id"], "error": repr(e), "raw": ""}
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    continue
                stmts, issues = ex.statements, ex.issues
                rec = {"add_index": ai, "request_id": a["request_id"], "n_msgs": len(msgs),
                       "n_keys_shown": len(keys), "prompt_tokens": ex.prompt_tokens,
                       "completion_tokens": ex.completion_tokens, "seconds": round(ex.seconds, 2),
                       "raw": ex.raw, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                stats["calls"] += 1
                print(f"{time.strftime('%H:%M:%S')} {user_id} add {ai + 1}/{len(adds)}: {len(stmts)} statements, "
                      f"{ex.prompt_tokens}+"
                      f"{ex.completion_tokens} tokens, {ex.seconds:.0f} s, keys shown {len(keys)}", flush=True)
            vectors = pos_vectors = None
            if cfg["same_thing"] is not None and stmts:
                vectors = list(embedder.embed([st.text for st in stmts]))
                nev = [k for k, st in enumerate(stmts) if looks_never(st)]
                pos_vectors = [None] * len(stmts)
                if nev:
                    for k, v in zip(nev, embedder.embed([positive_form(stmts[k].text) for k in nev])):
                        pos_vectors[k] = v
            store.apply(stmts, refs, add_index=ai, vectors=vectors, pos_vectors=pos_vectors)
            if issues:
                # live calls append to issues.jsonl; a replay rewrites issues_replay.jsonl with the current code's view
                name_ = "issues_replay.jsonl" if ai in cached else "issues.jsonl"
                with (udir / name_).open("a", encoding="utf-8") as fi:
                    fi.write(json.dumps({"add_index": ai, "issues": issues}) + "\n")
    dump = store.dump()
    dump["user_name"] = name
    (udir / "store.json").write_text(json.dumps(dump, ensure_ascii=False, indent=1), encoding="utf-8")
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = [r for r in recs if "prompt_tokens" in r]
    if ok:
        stats["prompt_tokens_median"] = statistics.median(r["prompt_tokens"] for r in ok)
        stats["completion_tokens_median"] = statistics.median(r["completion_tokens"] for r in ok)
        stats["seconds_median"] = statistics.median(r["seconds"] for r in ok)
        stats["prompt_tokens_sum"] = sum(r["prompt_tokens"] for r in ok)
        stats["completion_tokens_sum"] = sum(r["completion_tokens"] for r in ok)
        stats["seconds_sum"] = round(sum(r["seconds"] for r in ok), 1)
    stats["errors"] = sum(1 for r in recs if r.get("error"))
    actions = {}
    for e in store.log:
        actions[e["action"]] = actions.get(e["action"], 0) + 1
    stats["memories"] = len(store.memories)
    stats["current"] = len(store.current())
    stats["actions"] = actions
    print(f"{user_id}: done {json.dumps(stats)}", flush=True)
    return stats


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--users", required=True)
    ap.add_argument("--out", default=str(ROOT / "runs" / "typed" / "sample"))
    ap.add_argument("--max-calls", type=int, default=150)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--max-adds", type=int)
    ap.add_argument("--skip-no-user", action="store_true", help="no call for an Add without a user message")
    ap.add_argument("--config", choices=sorted(CONFIGS), default="v1",
                    help="v1 = Phase A, v2 = B0, v3a/v3b = B0.2 (live calls use the module's prompt, v3; replays "
                         "of older replies need no calls)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    users = [u.strip() for u in a.users.split(",") if u.strip()]
    cfg = CONFIGS[a.config]
    extractor = Extractor(user_only=cfg["user_only"], keep_changes=cfg["keep_changes"],
                          prompt=cfg.get("prompt", "v3"))
    embedder = None
    if cfg["same_thing"] is not None:
        from tam.models import Embedder
        embedder = Embedder()
    budget = Budget(a.max_calls)
    results: dict[str, dict] = {}

    def work(u):
        results[u] = run_user(u, out, extractor, budget, a.max_adds, cfg, embedder, a.skip_no_user)

    threads = [threading.Thread(target=work, args=(u,)) for u in users]
    running: list[threading.Thread] = []
    for t in threads:
        while len([x for x in running if x.is_alive()]) >= a.threads:
            time.sleep(1)
        t.start()
        running.append(t)
    for t in threads:
        t.join()
    summary = {"users": [results.get(u) for u in users], "model": extractor.chat.model, "config": a.config,
               "settings": cfg,
               "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
