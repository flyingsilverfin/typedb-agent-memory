#!/usr/bin/env python
"""RD1 Part B: three renderings of memory links in the reader's context on BEAM 100K (spec: var/rd1/spec_B.md).

    .venv/bin/python scripts/rd1_b.py sample     # seeded sample, ids only                      -> runs/rd1/b_sample.json
    .venv/bin/python scripts/rd1_b.py lines      # contexts for arms N, T, S + the run order    -> var/rd1/b/contexts.jsonl,
                                                 #                                                 runs/rd1/b_order.json
    .venv/bin/python scripts/rd1_b.py static     # model-free analysis, numbers only            -> runs/rd1/b_static.json
    .venv/bin/python scripts/rd1_b.py dryrun     # print 2 full reader prompts per arm (no model call)
    flock <lockfile> .venv/bin/python scripts/rd1_b.py run [--max-minutes M] [--concurrency C] [--limit N]
    .venv/bin/python scripts/rd1_b.py report     # paired bootstrap, numbers only               -> runs/rd1/b_metrics.json, b_report.md

Everything except `run` makes no chat-model call. `sample`, `lines`, `static` read embeddings from the on-disk cache
and stop if more than 50 texts are missing (the Mac is shared). `run` is the only subcommand that touches the chat
models (reader qwen3:30b-a3b-instruct-2507-q4_K_M, judge qwen3:14b-q8_0); it is resumable, chunked (6 questions), and
never kills or restarts anything on a stall. The script does not take the lock; wrap `run` with flock.
Text (contexts, rows, prompts) lives under var/rd1/b; runs/rd1 gets ids and numbers only.
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam import config  # noqa: E402
from tam.rd1 import b_design as D  # noqa: E402
from tam.rd1 import b_run as BR  # noqa: E402
from tam.rd1 import b_static as BS  # noqa: E402
from tam.rd1 import render_links as RL  # noqa: E402
from tam.tier1 import reader as reader_mod  # noqa: E402
from tam.tier1.items import Item, load_items  # noqa: E402

DS = "beam_100k"
VAR = ROOT / "var" / "rd1" / "b"
RUNS = ROOT / "runs" / "rd1"
CONTEXTS = VAR / "contexts.jsonl"
ROWS = VAR / "rows.jsonl"
ERRORS = VAR / "rows_failed.jsonl"
CACHE = VAR / "llm_calls.sqlite"
SAMPLE = RUNS / "b_sample.json"
ORDER = RUNS / "b_order.json"
STATIC = RUNS / "b_static.json"
METRICS = RUNS / "b_metrics.json"
REPORT = RUNS / "b_report.md"
PAIRS = ROOT / "bench" / "extraction" / "relation_pairs.json"
E1_STORES = ROOT / "runs" / "e1" / "v5_final_all"
E2B_STORES = ROOT / "runs" / "e2b" / "stores" / "final"
# The A2 fitw0 @8192 items. The Stage 2 dump has the 355 questions with evidence; scripts/typed_b1.py step "items"
# rebuilt the other 45 with the same arm code and wrote all 400 here (checked there against the dump). This script
# uses that file and checks it against the dump again.
DUMP = ROOT / "runs" / "arms" / "t1items" / "items" / "A2_fitw0@8192_beam_100k.jsonl"
ALL_ITEMS = ROOT / "runs" / "typed" / "b1" / "items" / "A2fitw0_beam_100k.jsonl"
ITEM_BUDGET = 8192
MAX_UNCACHED = 50


def log(*a) -> None:
    print(*a, file=sys.stderr, flush=True)


def jdump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def questions() -> list[dict]:
    return read_jsonl(config.DATA_DIR / "prepared" / DS / "questions.jsonl")


def beam_pairs() -> list[dict]:
    return [p for p in json.loads(PAIRS.read_text())["pairs"] if p["dataset"] == DS]


def udir(user: str) -> str:
    return user.replace(":", "_")


# ------------------------------------------------------------------------------------------------ the world
def stream_positions() -> dict:
    """user -> message id -> position in the user's message stream (prepared dataset order). A split message
    (`m5#p1`, `m5#p2`) has its parts under their own ids and its base id at the last part."""
    out: dict = {}
    counter: Counter = Counter()
    with open(config.DATA_DIR / "prepared" / DS / "adds.jsonl", encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            u = a["user_id"]
            d = out.setdefault(u, {})
            for mid in a["_message_ids"]:
                p = counter[u]
                counter[u] += 1
                d[mid] = p
                d[RL.base_id(mid)] = p              # the base id of a split message sits at its last part
    return out


class User:
    def __init__(self, user: str, pos: dict, emb):
        self.user = user
        self.e1 = json.loads((E1_STORES / udir(user) / "store.json").read_text())
        self.e2b = json.loads((E2B_STORES / udir(user) / "store.json").read_text())
        self.mems = self.e1["memories"]
        self.same_memories = ([(m["mid"], m["text"]) for m in self.e1["memories"]] ==
                              [(m["mid"], m["text"]) for m in self.e2b["memories"]])
        self.index = {m["mid"]: i for i, m in enumerate(self.mems)}
        self.mat = emb.embed([m["text"] for m in self.mems])
        self.pos = pos
        self.view_t = RL.build_view(self.mems, self.e1["supersessions"], (), self.e1["conflicts"], pos)
        self.view_s = RL.build_view(self.e2b["memories"], self.e2b["supersessions"], self.e2b.get("successions", []),
                                    self.e2b["conflicts"], pos)
        self.view_n = RL.build_view(self.mems, (), (), (), pos)
        self.views = {"N": self.view_n, "T": self.view_t, "S": self.view_s}


class World:
    def __init__(self):
        from tam.arms.embed import GuardedEmbedder
        from tam.models import Embedder
        self.emb = GuardedEmbedder(Embedder(), max_uncached=MAX_UNCACHED)
        self.pos = stream_positions()
        self._users: dict = {}

    def user(self, u: str) -> User:
        if u not in self._users:
            self._users[u] = User(u, self.pos[u], self.emb)
        return self._users[u]

    def query_vectors(self, qs: list[dict]) -> dict:
        v = self.emb.embed_queries([q["query"] for q in qs])
        return {q["qa_id"]: v[i] for i, q in enumerate(qs)}


# ------------------------------------------------------------------------------------------------ 1. sample
def cmd_sample(a) -> dict:
    smp = D.sample(questions(), beam_pairs())
    jdump(SAMPLE, smp)
    n_t = sum(len(v) for v in smp["target"].values())
    n_c = sum(len(v) for v in smp["control"].values())
    print(f"sample: {n_t} target questions ({ {k: len(v) for k, v in smp['target'].items()} }), "
          f"{n_c} controls over {len(smp['control'])} categories -> {SAMPLE}")
    return smp


def sampled_ids(smp: dict) -> list[str]:
    return [q for v in smp["target"].values() for q in v] + [q for v in smp["control"].values() for q in v]


# ------------------------------------------------------------------------------------------------ 2. lines
def check_items(base: dict) -> None:
    dumped = load_items(DUMP)
    bad = [k for k, v in dumped.items() if [i.as_dict() for i in v] != [i.as_dict() for i in base[k]]]
    if bad:
        raise SystemExit(f"lines: {len(bad)} of {len(dumped)} dumped questions differ from {ALL_ITEMS.name}: {bad[:3]}")
    log(f"lines: items file matches the Stage 2 dump on {len(dumped)} questions; "
        f"{len(base) - len(dumped)} more come from the typed_b1 rebuild")


def cmd_lines(a) -> None:
    smp = json.loads(SAMPLE.read_text()) if SAMPLE.exists() else cmd_sample(a)
    qs = {q["qa_id"]: q for q in questions()}
    ids = sampled_ids(smp)
    base = load_items(ALL_ITEMS)
    check_items(base)
    world = World()
    qlist = sorted((qs[i] for i in ids), key=lambda q: (RL.mem_no(q["user_id"].rsplit("-", 1)[1]), q["qa_id"]))
    qvec = world.query_vectors(qlist)
    ctxs, shas = [], {}
    for q in qlist:
        u = world.user(q["user_id"])
        order, scores = RL.rank_memories(u.mat, qvec[q["qa_id"]])
        top, dropped = RL.top_unique(u.mems, order, scores, RL.TOP_N)
        sc = {mid: float(scores[u.index[mid]]) for mid in top}
        rp = reader_mod.build_prompt(DS, q, base[q["qa_id"]], ITEM_BUDGET)
        kept = base[q["qa_id"]][:rp.n_kept]
        item_ids = sorted({RL.base_id(m) for it in base[q["qa_id"]] for m in it.message_ids})
        rec = {"qa_id": q["qa_id"], "user": q["user_id"], "category": q["category"],
               "n_items_total": len(base[q["qa_id"]]), "n_kept_8192": rp.n_kept,
               "items": [it.as_dict() for it in kept], "item_msg_ids_all": item_ids,
               "top10": top, "n_dup_dropped": dropped, "top10_cos": sc, "lines": {}, "line_meta": {},
               "prompt_sha": {}, "prompt_tokens_o200k": {}, "lines_tokens_o200k": {}}
        for arm in D.ARMS:
            lines = RL.render_arm(arm, u.views[arm], top, sc)
            litems = [Item(l.content, [f"mem:{l.mid}"], round(l.score, 6)) for l in lines]
            allitems = kept + litems
            p = reader_mod.build_prompt(DS, q, allitems, BR.BUDGET, top_k=BR.TOP_K)
            if p.n_kept != len(allitems) or p.truncated_to_top_k:
                raise SystemExit(f"lines: {q['qa_id']} arm {arm}: the budget {BR.BUDGET} dropped "
                                 f"{len(allitems) - p.n_kept} of {len(allitems)} items")
            rec["lines"][arm] = [i.as_dict() for i in litems]
            rec["line_meta"][arm] = [l.as_dict() for l in lines]
            rec["prompt_sha"][arm] = D.sha(p.prompt)
            rec["prompt_tokens_o200k"][arm] = p.prompt_tokens
            rec["lines_tokens_o200k"][arm] = reader_mod.count_tokens("\n".join(i.content for i in litems))
        ctxs.append(rec)
    classes = {c["qa_id"]: D.prompt_class(c["prompt_sha"]) for c in ctxs}
    order = D.run_order(smp, classes)
    VAR.mkdir(parents=True, exist_ok=True)
    with open(CONTEXTS, "w", encoding="utf-8") as f:
        for c in ctxs:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    jdump(ORDER, order)
    cnt = Counter((e["kind"], e["class"]) for e in order)
    lt = {arm: [c["lines_tokens_o200k"][arm] for c in ctxs] for arm in D.ARMS}
    pt = {arm: [c["prompt_tokens_o200k"][arm] for c in ctxs] for arm in D.ARMS}
    print(f"lines: {len(ctxs)} contexts -> {CONTEXTS}; order -> {ORDER}")
    print("  class counts (kind, class):", dict(sorted(cnt.items())))
    for arm in D.ARMS:
        print(f"  arm {arm}: line tokens max {max(lt[arm])} mean {np.mean(lt[arm]):.0f}; "
              f"prompt tokens max {max(pt[arm])} mean {np.mean(pt[arm]):.0f}")
    print(f"  embedding texts embedded now: {world.emb.uncached_used}; "
          f"positions fell back to evidence ids for {sum(u.view_t.pos_fallback for u in world._users.values())} memories; "
          f"memories differ between E1 and E2b for {[u.user for u in world._users.values() if not u.same_memories]}")


def load_contexts() -> dict:
    return {c["qa_id"]: c for c in read_jsonl(CONTEXTS)}


# ------------------------------------------------------------------------------------------------ 3. static
def pair_flags(u: User, p: dict, ctx: dict, qvec: np.ndarray) -> dict:
    scores_arr = u.mat @ qvec
    scores = {m["mid"]: float(scores_arr[i]) for i, m in enumerate(u.mems)}
    pm = BS.pick_pair_memories(u.mems, p, scores)
    old, new = pm["older"], pm["newer"]
    r = {"covered": bool(old and new), "merged": pm["merged"], "has_side_b": bool(p["side_b"]),
         "older_in_top10": bool(old in ctx["top10"]), "newer_in_top10": bool(new in ctx["top10"]),
         "ge_one_in_top10": bool(old in ctx["top10"] or new in ctx["top10"])}
    r["both_in_top10"] = r["older_in_top10"] and r["newer_in_top10"]
    r["older"], r["newer"] = old, new
    if not r["covered"] or pm["merged"]:
        return r
    e1 = u.view_t.sup
    r["e1_path"] = BS.has_path(e1, old, new)
    r["e1_path_reverse"] = BS.has_path(e1, new, old)
    r["e1_same_component"] = new in u.view_t.members(old)
    r["e2b_retire_path"] = BS.has_path(u.view_s.sup, old, new)
    r["e2b_retire_path_reverse"] = BS.has_path(u.view_s.sup, new, old)
    r["e2b_same_chain"] = new in u.view_s.members(old)
    weak = [(pr, f) for f, ps in u.view_s.weak_prev.items() for pr in ps]
    r["e2b_succession_direct"] = (old, new) in set(weak)
    r["e2b_succession_reverse"] = (new, old) in set(weak)
    r["e2b_succession_path"] = BS.has_path(weak, old, new)
    r["e2b_any_weak_either"] = (old, new) in set(weak) or (new, old) in set(weak)
    r["conflict_link"] = new in u.view_t.partners.get(old, [])
    r["key_older_before_newer"] = u.view_n.key[old] < u.view_n.key[new]       # (date, stream position) agrees with the label
    r["key_older_after_newer"] = u.view_n.key[old] > u.view_n.key[new]
    r["e1_link_retained_as_retire"] = r["e1_path"] and r["e2b_retire_path"]
    r["e1_link_demoted_to_succession"] = r["e1_path"] and not r["e2b_retire_path"] and r["e2b_succession_path"]
    r["e1_link_absent_from_e2b"] = r["e1_path"] and not r["e2b_retire_path"] and not r["e2b_succession_path"]
    for arm in ("T", "S"):
        j = BS.joined_in_lines(ctx["line_meta"][arm], old, new)
        for k, v in j.items():
            r[f"{arm}_joined_{k}"] = v
        r[f"{arm}_joined_any_and_both_in_top10"] = j["any"] and r["both_in_top10"]
    r["N_both_shown"] = BS.joined_in_lines(ctx["line_meta"]["N"], old, new)["both_shown"]
    return r


def evidence_flags(u: User, p: dict, ctx: dict) -> dict:
    A = set(p["side_a"]) | {RL.base_id(x) for x in p["side_a"]}
    B = set(p["side_b"]) | {RL.base_id(x) for x in p["side_b"]}
    mems = {m["mid"]: m for m in u.mems}

    def cites(mids, ids):
        return any(BS.cited_ids(mems[m]) & ids for m in mids)
    kept_ids = {RL.base_id(m) for it in ctx["items"] for m in it["message_ids"]}
    all_ids = set(ctx["item_msg_ids_all"])
    out = {"items_kept_A": bool(kept_ids & A), "items_kept_B": bool(kept_ids & B),
           "items_all100_A": bool(all_ids & A), "items_all100_B": bool(all_ids & B),
           "top10_A": cites(ctx["top10"], A), "top10_B": cites(ctx["top10"], B)}
    for arm in D.ARMS:
        shown = BS.shown_memories(ctx["line_meta"][arm])
        out[f"{arm}_lines_A"], out[f"{arm}_lines_B"] = cites(shown, A), cites(shown, B)
        out[f"{arm}_any_A"] = out[f"{arm}_lines_A"] or out["items_kept_A"]
        out[f"{arm}_any_B"] = out[f"{arm}_lines_B"] or out["items_kept_B"]
    for k in [k for k in list(out) if k.endswith("_A")]:
        out[k[:-1] + "both"] = out[k] and out[k[:-1] + "B"]
    return out


def cmd_static(a) -> dict:
    if not (CONTEXTS.exists() and ORDER.exists()):
        raise SystemExit("static: run `lines` first")
    ctxs, order = load_contexts(), json.loads(ORDER.read_text())
    qs = {q["qa_id"]: q for q in questions()}
    pairs = beam_pairs()
    world = World()
    res: dict = {"seed": D.SEED}
    # 1. classes
    cls = defaultdict(lambda: {"D": 0, "I": 0})
    for e in order:
        cls[e["kind"]][e["class"]] += 1
        cls["total"][e["class"]] += 1
        if e["kind"] == "control":
            cls[f"control:{e['category']}"][e["class"]] += 1
    res["classes"] = dict(cls)
    res["prompts_differ_pairs"] = {}
    for name, (x, y) in {"N_vs_T": ("N", "T"), "T_vs_S": ("T", "S"), "N_vs_S": ("N", "S")}.items():
        for kind in ("ku", "cr", "control"):
            ids = [e["qa_id"] for e in order if e["kind"] == kind]
            res["prompts_differ_pairs"].setdefault(name, {})[kind] = sum(
                ctxs[i]["prompt_sha"][x] != ctxs[i]["prompt_sha"][y] for i in ids)
    # 2. pairs
    tq = [qs[p["qa_id"]] for p in pairs]
    qvec = world.query_vectors(tq)
    rows = []
    for p in pairs:
        u = world.user(p["user"])
        ctx = ctxs[p["qa_id"]]
        f = pair_flags(u, p, ctx, qvec[p["qa_id"]])
        f.update(qa_id=p["qa_id"], kind=p["kind"], cls=next(e["class"] for e in order if e["qa_id"] == p["qa_id"]))
        f.update({"ev_" + k: v for k, v in evidence_flags(u, p, ctx).items()})
        rows.append(f)
    flag_keys = sorted({k for r in rows for k, v in r.items() if isinstance(v, bool)})

    def count(rs):
        return {"n": len(rs), **{k: int(sum(bool(r.get(k)) for r in rs)) for k in flag_keys}}
    res["pairs"] = {"all": count(rows), "knowledge_update": count([r for r in rows if r["kind"] == "knowledge_update"]),
                    "contradiction": count([r for r in rows if r["kind"] == "contradiction"])}
    res["pairs"]["class_D_pairs"] = count([r for r in rows if r["cls"] == "D"])
    # 3. assertions per arm over the 80 targets
    res["assertions"] = {}
    for arm in D.ARMS:
        per = []
        for p in pairs:
            u = world.user(p["user"])
            lab = BS.Labels(u.mems, [x for x in pairs if x["user"] == p["user"]])
            per.append(BS.line_assertions(ctxs[p["qa_id"]]["line_meta"][arm], lab, p["qa_id"]))
        keys = list(per[0])
        res["assertions"][arm] = {"sum": {k: int(sum(x[k] for x in per)) for k in keys},
                                  "mean_per_question": {k: round(float(np.mean([x[k] for x in per])), 3) for k in keys},
                                  "questions_with_a_link": int(sum(1 for x in per if x["links"] or x["weak"])),
                                  "questions_with_a_link_line": int(sum(1 for x in per if x["lines_with_link"]))}
        for kind in ("knowledge_update", "contradiction"):
            sel = [x for x, p in zip(per, pairs) if p["kind"] == kind]
            res["assertions"][arm]["mean_per_question_" + kind] = {
                k: round(float(np.mean([x[k] for x in sel])), 3) for k in keys}
    # 4. other checks
    n_dup = sum(c["n_dup_dropped"] for c in ctxs.values())
    res["checks"] = {
        "memories_identical_e1_e2b_users": sum(world.user(u).same_memories for u in {p["user"] for p in pairs}),
        "memories_differing_users": sorted(u for u in {p["user"] for p in pairs} if not world.user(u).same_memories),
        "users_checked": len({p["user"] for p in pairs}),
        "sampled_questions": len(ctxs), "top10_duplicates_dropped": n_dup,
        "questions_with_dropped_duplicates": sum(1 for c in ctxs.values() if c["n_dup_dropped"]),
        "memories_with_position_fallback": sum(world.user(u).view_t.pos_fallback for u in {p["user"] for p in pairs}),
        "dangling_links": {"E1": sum(world.user(u).view_t.dangling for u in world._users),
                           "E2b": sum(world.user(u).view_s.dangling for u in world._users)},
        "conflict_pairs_e1": sum(len(world.user(u).e1["conflicts"]) for u in world._users),
        "conflict_lines_per_arm": {arm: sum(1 for c in ctxs.values() for l in c["line_meta"][arm]
                                            if l["kind"] == "contradiction") for arm in ("T", "S")},
        "kept_items_8192": {"min": min(c["n_kept_8192"] for c in ctxs.values()),
                            "max": max(c["n_kept_8192"] for c in ctxs.values())},
        "lines_tokens_o200k_max": {arm: max(c["lines_tokens_o200k"][arm] for c in ctxs.values()) for arm in D.ARMS},
        "prompt_tokens_o200k_max": {arm: max(c["prompt_tokens_o200k"][arm] for c in ctxs.values()) for arm in D.ARMS},
        "uncached_embeddings_used": world.emb.uncached_used,
    }
    # what the lines look like
    shape = {}
    for arm in ("T", "S"):
        ls = [l for c in ctxs.values() for l in c["line_meta"][arm]]
        multi = [l for l in ls if l["kind"] in ("timeline", "chain")]
        views = {u: world.user(u).views[arm] for u in world._users}
        shape[arm] = {"lines": len(ls), "multi_member_lines": len(multi),
                      "members_distribution": dict(sorted(Counter(len(l["members"]) for l in multi).items())),
                      "lines_where_cap_applied": sum(1 for l in multi if "earlier left out" in l["content"]),
                      "multi_member_lines_all_same_date": 0, "lines_with_weak_notes": sum(1 for l in ls if l["weak"]),
                      "weak_notes": sum(len(l["weak"]) for l in ls),
                      "weak_notes_other_end_is_top10": 0}
        for c in ctxs.values():
            u = world.user(c["user"])
            for l in c["line_meta"][arm]:
                if l["kind"] in ("timeline", "chain"):
                    ds = {RL.date_of(u.views[arm].mem[x]) for x in l["members"]}
                    texts_ = [RL.norm_text(u.views[arm].mem[x]["text"]) for x in l["members"]]
                    shape[arm]["multi_member_lines_all_same_date"] += len(ds) == 1
                    shape[arm]["multi_member_lines_with_duplicate_text"] = shape[arm].get(
                        "multi_member_lines_with_duplicate_text", 0) + (len(set(texts_)) < len(texts_))
                shape[arm]["weak_notes_other_end_is_top10"] += sum(1 for _, o, _ in l["weak"] if o in c["top10"])
    res["checks"]["line_shape_all_115_questions"] = shape
    # pair label direction against the message stream (suspicion check)
    dirs = Counter()
    for p in pairs:
        pos = world.pos[p["user"]]
        a_ = [pos[x] for x in p["side_a"] if x in pos]
        b_ = [pos[x] for x in p["side_b"] if x in pos]
        if not a_ or not b_:
            dirs[(p["kind"], "side missing")] += 1
        else:
            dirs[(p["kind"], "a before b" if max(a_) < min(b_) else "b before a" if max(b_) < min(a_) else "overlap")] += 1
    res["checks"]["pair_side_order_in_stream"] = {f"{k}|{v}": n for (k, v), n in sorted(dirs.items())}
    jdump(STATIC, res)
    print(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------------------------------------ 4. dryrun
def prompt_of(ctx: dict, q: dict, arm: str) -> str:
    return reader_mod.build_prompt(DS, q, BR.arm_items(ctx, arm), BR.BUDGET, top_k=BR.TOP_K).prompt


def cmd_dryrun(a) -> None:
    ctxs, order = load_contexts(), json.loads(ORDER.read_text())
    qs = {q["qa_id"]: q for q in questions()}
    if a.qa_ids:
        picks = a.qa_ids.split(",")
    else:       # the first class-D target with a timeline/chain in T and S, and the first with a CONTRADICTION line
        def kinds(e, arm):
            return {l["kind"] for l in ctxs[e["qa_id"]]["line_meta"][arm]}
        targets = [e for e in order if e["class"] == "D" and e["kind"] in ("ku", "cr")]
        picks = [e["qa_id"] for e in targets if "timeline" in kinds(e, "T") and "chain" in kinds(e, "S")][:1]
        picks += [e["qa_id"] for e in targets if "contradiction" in kinds(e, "T")][:1]
    out = []
    for qa in picks:
        for arm in D.ARMS:
            prompt = prompt_of(ctxs[qa], qs[qa], arm)
            if a.elide_items:
                head, _, rest = prompt.partition("CONTEXT:\n")
                _, _, tail = rest.partition("\n\nQUESTION:\n")
                shown = "\n".join(l["content"] for l in ctxs[qa]["lines"][arm])
                prompt = (f"{head}CONTEXT:\n[... {len(ctxs[qa]['items'])} A2 items, identical in all arms, elided ...]\n"
                          f"{shown}\n\nQUESTION:\n{tail}")
            out.append(f"{'=' * 100}\n{qa}  arm {arm}  sha {ctxs[qa]['prompt_sha'][arm]}  "
                       f"o200k tokens {ctxs[qa]['prompt_tokens_o200k'][arm]}\n{'=' * 100}\n{prompt}\n")
    text = "\n".join(out)
    VAR.mkdir(parents=True, exist_ok=True)
    if not a.elide_items:
        (VAR / "dryrun.txt").write_text(text, encoding="utf-8")
    print(text)


# ------------------------------------------------------------------------------------------------ 5. run
def cmd_run(a) -> int:
    ctxs, order = load_contexts(), json.loads(ORDER.read_text())
    qs = {q["qa_id"]: q for q in questions()}
    reader, judge = BR.make_chats(CACHE)
    reader.identity()                      # GET /api/tags only: fails fast if a model is not installed
    judge.identity()
    BR.log(f"reader {reader.identity()}  judge {judge.identity()}")
    try:
        res = BR.run_loop(order, ctxs, qs, reader, judge, ROWS, ERRORS, chunk=BR.CHUNK, concurrency=a.concurrency,
                          max_minutes=a.max_minutes, limit=a.limit)
    except BR.RunAborted as e:
        BR.log(f"run aborted: {e}")
        return 2
    print(json.dumps(res))
    return 0


# ------------------------------------------------------------------------------------------------ 6. report
def cmd_report(a) -> None:
    order = json.loads(ORDER.read_text())
    rows = BR.read_rows(ROWS)
    if not rows:
        raise SystemExit("report: no rows yet")
    m = BR.build_metrics(order, rows)
    jdump(METRICS, m)
    REPORT.write_text(BR.render_report(m), encoding="utf-8")
    print(REPORT.read_text())


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sample", "lines", "static", "report"):
        sub.add_parser(name)
    d = sub.add_parser("dryrun")
    d.add_argument("--qa-ids", default="", help="comma separated; default: the first class-D target with a timeline "
                                                "and a chain, and the first with a CONTRADICTION line")
    d.add_argument("--elide-items", action="store_true", help="print only the template, the appended lines and the question")
    r = sub.add_parser("run")
    r.add_argument("--max-minutes", type=float, default=None, help="stop at the next chunk boundary after M minutes")
    r.add_argument("--concurrency", type=int, default=1)
    r.add_argument("--limit", type=int, default=None, help="at most N questions of the order in this invocation")
    a = ap.parse_args(argv)
    fn = {"sample": cmd_sample, "lines": cmd_lines, "static": cmd_static, "dryrun": cmd_dryrun, "run": cmd_run,
          "report": cmd_report}[a.cmd]
    rc = fn(a)
    return rc if isinstance(rc, int) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
