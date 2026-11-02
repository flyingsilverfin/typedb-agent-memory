"""N2 step 5: replay B0.2's model replies (v3a configuration) through the resolver with the typed-value classifier
deciding supersession (tam/norm/sim.py), and follow v3a's 18 judged supersessions (6 harmful, 7 harmless wrong ones,
5 right) into the new store. No model call; embeddings come from the cache (a miss is counted and reported).

    .venv/bin/python scripts/norm_sim.py                 # B0.2's three users -> runs/norm/sim/
    .venv/bin/python scripts/norm_sim.py --set b1        # also all B1 users (counts only, no labels)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.models import Embedder, EmbeddingCache  # noqa: E402
from tam.norm.sim import ClassifiedStore, ClassifiedStoreV2  # noqa: E402
from tam.typed.extract import ChunkMessage, postprocess  # noqa: E402
from tam.typed.resolve import MessageRef, TypedStore, looks_never, ms_to_datetime, positive_form  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from typed_sample import CONFIGS, load_adds, user_name  # noqa: E402

OUT = ROOT / "runs/norm/sim"
HARMFUL = {"L01", "L20", "L09", "L15", "L24", "L06"}      # docs/STAGE3.md "How much harm do v3a's wrong supersessions do?"


class CountingEmbedder:
    def __init__(self):
        self.e = Embedder()
        self.misses = 0

    def embed(self, texts):
        keys = [EmbeddingCache.key(self.e.model, self.e.dims, t) for t in texts]
        hit = self.e._cache.get_many(list(set(keys)))
        self.misses += sum(1 for k in set(keys) if k not in hit)
        return self.e.embed(texts)


def replay(user: str, src: Path, store_cls, cfg: dict, emb) -> dict:
    recs = {}
    for line in (src / user.replace(":", "_") / "extractions.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if not r.get("error"):
                recs[r["add_index"]] = r
    adds = load_adds(user)
    name = user_name(adds)
    store = store_cls(user, [name] if name else [], same_thing=cfg["same_thing"], extend_on_superset=cfg["extend"],
                      ordered_never=cfg["ordered_never"], require_update_flag=cfg["require_update_flag"])
    upos = 0
    for ai, a in enumerate(adds):
        msgs, refs = [], []
        for m, mid in zip(a["messages"], a["_message_ids"]):
            t = ms_to_datetime(m.get("timestamp"))
            msgs.append(ChunkMessage(m["content"], m.get("role", "user"), t.date().isoformat()))
            refs.append(MessageRef(mid, t, upos, m.get("role", "user")))
            upos += 1
        if ai not in recs:
            continue
        stmts, _ = postprocess(recs[ai].get("raw") or "{}", msgs, store.known_pairs(), store.user_names,
                               cfg["user_only"], cfg["keep_changes"])
        vectors = pos_vectors = None
        if cfg["same_thing"] is not None and stmts:
            vectors = list(emb.embed([st.text for st in stmts]))
            nev = [k for k, st in enumerate(stmts) if looks_never(st)]
            pos_vectors = [None] * len(stmts)
            if nev:
                for k, v in zip(nev, emb.embed([positive_form(stmts[k].text) for k in nev])):
                    pos_vectors[k] = v
        store.apply(stmts, refs, add_index=ai, vectors=vectors, pos_vectors=pos_vectors)
    dump = store.dump()
    dump["user_name"] = name
    if hasattr(store, "decisions"):
        dump["decisions"] = store.decisions
    return dump


def find(d: dict, text: str, ev0: str):
    """The memory of a store holding a statement: same sentence and evidence, else a memory that absorbed the
    evidence (a merge)."""
    for m in d["memories"]:
        if m["text"] == text and ev0 in m["evidence"]:
            return m, "own"
    for m in d["memories"]:
        if ev0 in m["evidence"] and m["text"] != text:
            pass
    hits = [m for m in d["memories"] if ev0 in m["evidence"]]
    return (hits, "absorbed") if hits else (None, "missing")


def fate(sim: dict, a: dict, b: dict) -> str:
    ma, ka = find(sim, a["text"], a["evidence"][0])
    mb, kb = find(sim, b["text"], b["evidence"][0])
    if ka != "own" or kb != "own":
        if ka == "own" and kb == "absorbed" and any(x["mid"] == ma["mid"] for x in mb):
            return "merged (B is evidence of A)"
        if kb == "own" and ka == "absorbed" and any(x["mid"] == mb["mid"] for x in ma):
            return "merged (A is evidence of B)"
        return f"not comparable (A {ka}, B {kb})"
    sup = {(s["superseded"], s["successor"]) for s in sim["supersessions"] if not s.get("void")}
    if (ma["mid"], mb["mid"]) in sup:
        return "superseded"
    if (mb["mid"], ma["mid"]) in sup:
        return "superseded (reversed)"
    con = {frozenset((c["a"], c["b"])) for c in sim["conflicts"]}
    if frozenset((ma["mid"], mb["mid"])) in con:
        return "conflict"
    # an indirect chain A -> X -> B
    succ = {}
    for x, y in sup:
        succ.setdefault(x, []).append(y)
    seen, todo = set(), [ma["mid"]]
    while todo:
        cur = todo.pop()
        for n in succ.get(cur, []):
            if n == mb["mid"]:
                return "superseded (via a chain)"
            if n not in seen:
                seen.add(n)
                todo.append(n)
    cur_ids = {m["mid"] for m in sim["memories"] if m.get("current")}
    return "coexist" + (" (both current)" if ma["mid"] in cur_ids and mb["mid"] in cur_ids else
                        f" (A current {ma['mid'] in cur_ids}, B current {mb['mid'] in cur_ids})")


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="b02", choices=["b02", "b1", "p2"])
    ap.add_argument("--version", default="v1", choices=["v1", "v2"])
    a = ap.parse_args(argv)
    emb = CountingEmbedder()
    store_cls = ClassifiedStoreV2 if a.version == "v2" else ClassifiedStore
    out = OUT / (a.set + ("" if a.version == "v1" else "_v2"))
    out.mkdir(parents=True, exist_ok=True)
    if a.set == "b02":
        src, cfg = ROOT / "runs/typed/b02/v3a", CONFIGS["v3a"]
        users = ["beam_100k:conv-1", "beam_100k:conv-3", "longmemeval_s:q368"]
    elif a.set == "b1":
        src, cfg = ROOT / "runs/typed/b1/sample", CONFIGS["v3c"]
        users = sorted(json.loads((p / "store.json").read_text())["user_id"] for p in src.iterdir()
                       if (p / "extractions.jsonl").exists() and (p / "store.json").exists())
    else:
        src, cfg = ROOT / "runs/typed/p2/stores", CONFIGS["v4"]
        users = sorted(json.loads((p / "store.json").read_text())["user_id"] for p in src.iterdir()
                       if (p / "extractions.jsonl").exists() and (p / "store.json").exists())
    summary = {"users": len(users), "base": Counter(), "classified": Counter()}
    sims, bases = {}, {}
    for u in users:
        base = replay(u, src, TypedStore, cfg, emb)
        sim = replay(u, src, store_cls, cfg, emb)
        bases[u], sims[u] = base, sim
        for k, d in (("base", base), ("classified", sim)):
            summary[k]["memories"] += len(d["memories"])
            summary[k]["current"] += sum(1 for m in d["memories"] if m.get("current"))
            summary[k]["supersessions"] += sum(1 for s in d["supersessions"] if not s.get("void"))
            summary[k]["conflicts"] += len(d["conflicts"])
        summary["classified"]["merges"] += sum(1 for e in sim["log"] if e["action"] == "merge")
        summary["classified"]["coexist"] += sum(1 for e in sim["log"] if e["action"] == "coexist")
        (out / f"{u.replace(':', '_')}.json").write_text(json.dumps(sim, ensure_ascii=False, indent=1, default=str),
                                                         encoding="utf-8")
    summary["decisions"] = Counter((d["where"], d["label"]) for u in sims for d in sims[u].get("decisions", []))
    summary["embedding_cache_misses"] = emb.misses
    if a.set == "b02":
        # the replayed base store must be B0.2's v3a store (same memories and links)
        orig = {u: json.loads((src / u.replace(":", "_") / "store.json").read_text()) for u in users}
        summary["base_matches_v3a"] = {u: (len(orig[u]["memories"]) == len(bases[u]["memories"]) and
                                           len(orig[u]["supersessions"]) == len(bases[u]["supersessions"]))
                                       for u in users}
        labels = json.loads((ROOT / "runs/typed/b02/labels_blind.json").read_text())["links"]
        key = json.loads((ROOT / "runs/typed/b02/blind/key.json").read_text())["links"]
        rows = []
        for lid, (verdict, tag) in sorted(labels.items()):
            k = key[lid]
            if k["kind"] != "supersession":
                continue
            for x in [k] + list(k.get("also", [])):
                if x["version"] != "v3a":
                    continue
                o = {m["mid"]: m for m in orig[k["user"]]["memories"]}
                ma, mb = o[x["a"]], o[x["b"]]
                group = "right" if verdict == "right" else ("harmful" if lid in HARMFUL else "harmless")
                rows.append({"link": lid, "group": group, "tag": tag, "user": k["user"],
                             "a": ma["value"], "b": mb["value"], "fate": fate(sims[k["user"]], ma, mb)})
        summary["v3a_links"] = rows
        summary["v3a_by_group"] = Counter((r["group"], r["fate"].split(" (")[0]) for r in rows)
    def plain(x):
        if isinstance(x, dict):
            return {(" | ".join(map(str, k)) if isinstance(k, tuple) else k): plain(v) for k, v in x.items()}
        if isinstance(x, list):
            return [plain(v) for v in x]
        return x
    summary = plain(summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
