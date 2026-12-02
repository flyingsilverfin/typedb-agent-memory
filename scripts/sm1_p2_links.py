"""SM1 Phase 2, candidate 1: timelines built from strong-model links, on RD1 Part B's sample (BEAM 100K, 80 targets + 35 controls).
  links  : one strong-model call per question groups its 10 retrieved memories into update / contradiction links (needs gate; ledger p2_links)
  build  : contexts for arms BASE (the current service's items only) and SM (items + RD1 'T' timeline lines from the strong links)
  run    : reader qwen3:30b-a3b + judge qwen3:14b through RD1's runner (resumable; --max-minutes)
  report : paired SM-BASE differences, users resampled, targets / controls; link precision on E0's labelled pairs
Use .venv/bin/python under flock var/mac_chat.lock for links and run."""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import rd1_b as RB
from tam.rd1 import render_links as RL, b_run as BR, b_design as D, b_static as BS
from tam.sm1 import lib, tasks as T
from tam.tier1 import reader as reader_mod
from tam.tier1.items import Item

VAR = lib.VAR / "p2"; RUNS = lib.RUNS
CTX = VAR / "contexts.jsonl"; LINKS = VAR / "links.jsonl"; ROWS = VAR / "rows.jsonl"; ERR = VAR / "rows_failed.jsonl"
ARMS = ["BASE", "SM"]

SYS = ("You find version links among statements about one person. You get numbered statements, each with the date it was said. "
       "Report a pair when the later statement UPDATES the earlier one (exactly the same thing and property, and the value changed, "
       "was replaced, moved or stopped) or CONTRADICTS it (the same thing, both cannot be true, and the later one does not present "
       "itself as a change). Statements about different things, extra instances of the same kind, or the same value repeated are not "
       "links. Most statements have no link. Reply with JSON only: {\"links\": [{\"earlier\": n, \"later\": m, \"relation\": \"update\" or \"contradiction\"}]}")


def link_messages(rows):
    lines = ["[%d] (%s) %s" % (i, r["date"], r["text"]) for i, r in enumerate(rows, 1)]
    return [{"role": "system", "content": SYS}, {"role": "user", "content": "Statements:\n" + "\n".join(lines) + "\n\nJSON:"}]


def rd1_contexts():
    return RB.load_contexts(), json.loads(RB.ORDER.read_text())


def cmd_links(a):
    ctxs, order = rd1_contexts()
    world = RB.World()
    st = lib.Strong("p2_links", "p2", think=False, cap_s=a.cap)
    lib.require_gate()
    st.chat.backend.digest()
    done = lib.jsonl_load(LINKS)
    for e in order:
        q = e["qa_id"]
        if q in done: continue
        u = world.user(ctxs[q]["user"])
        top = ctxs[q]["top10"]
        # present oldest first so "earlier"/"later" are easy to read
        mids = sorted(top, key=lambda m: u.view_n.key[m])
        rows = [{"mid": m, "date": RL.date_of(u.view_n.mem[m]), "text": u.view_n.mem[m]["text"]} for m in mids]
        try:
            r = st.ask(q, link_messages(rows), max_tokens=900)
        except lib.CapReached:
            print("cap reached"); sys.exit(5)
        d = T.last_json(r["text"]) or {}
        out = []
        for l in d.get("links", []) if isinstance(d.get("links"), list) else []:
            try:
                x, y = int(l["earlier"]), int(l["later"]); rel = str(l["relation"]).lower()
            except Exception: continue  # noqa: BLE001,E701
            if 1 <= x <= len(mids) and 1 <= y <= len(mids) and x != y and rel in ("update", "contradiction"):
                o, n = sorted((mids[x - 1], mids[y - 1]), key=lambda m: u.view_n.key[m])
                out.append({"older": o, "newer": n, "relation": rel})
        lib.jsonl_append(LINKS, {"id": q, "links": out, "parsed": bool(d), "work_s": r["work_s"], "completion_tokens": r["completion_tokens"]})
        print(time.strftime("%H:%M:%S"), q, len(out), flush=True)


def cmd_build(a):
    ctxs, order = rd1_contexts()
    world = RB.World()
    qs = {q["qa_id"]: q for q in RB.questions()}
    links = lib.jsonl_load(LINKS)
    out = []
    for e in order:
        q = e["qa_id"]
        if q not in links: continue
        c = ctxs[q]; u = world.user(c["user"])
        sup = [(l["older"], l["newer"]) for l in links[q]["links"] if l["relation"] == "update"]
        con = [(l["older"], l["newer"]) for l in links[q]["links"] if l["relation"] == "contradiction"]
        view = RL.build_view(u.mems, sup, (), con, world.pos[c["user"]])
        sc = {m: c["top10_cos"][m] for m in c["top10"]}
        lines = RL.render_t(view, c["top10"], sc)
        kept = [Item(i["content"], list(i["message_ids"]), i.get("score")) for i in c["items"]]
        rec = {"qa_id": q, "user": c["user"], "category": c["category"], "items": c["items"], "top10": c["top10"],
               "lines": {"BASE": [], "SM": [Item(l.content, [f"mem:{l.mid}"], round(l.score, 6)).as_dict() for l in lines]},
               "line_meta": {"SM": [l.as_dict() for l in lines]}, "prompt_sha": {}, "n_links": len(sup) + len(con)}
        for arm in ARMS:
            its = kept + [Item(**i) for i in rec["lines"][arm]]
            p = reader_mod.build_prompt(RB.DS, qs[q], its, BR.BUDGET, top_k=BR.TOP_K)
            if p.n_kept != len(its): raise SystemExit(f"{q} {arm}: budget dropped items")
            rec["prompt_sha"][arm] = D.sha(p.prompt)
        out.append(rec)
    with open(CTX, "w") as f:
        for r in out: f.write(json.dumps(r) + "\n")
    differ = sum(r["prompt_sha"]["BASE"] != r["prompt_sha"]["SM"] for r in out)
    print("contexts", len(out), "BASE != SM", differ, "with links", sum(r["n_links"] > 0 for r in out))


def cmd_run(a):
    ctxs = {json.loads(l)["qa_id"]: json.loads(l) for l in open(CTX)}
    _, order = rd1_contexts()
    entries = [dict(e, arms=ARMS) for e in order if e["qa_id"] in ctxs]
    qs = {q["qa_id"]: q for q in RB.questions()}
    reader, judge = BR.make_chats(VAR / "llm_calls_reader.sqlite")
    reader.identity(); judge.identity()
    lib.require_gate()
    res = BR.run_loop(entries, ctxs, qs, reader, judge, ROWS, ERR, chunk=BR.CHUNK, concurrency=1, max_minutes=a.max_minutes)
    print(json.dumps(res))


def cmd_report(a):
    from tam.night3.common import boot_ci
    rows = BR.read_rows(ROWS)
    _, order = rd1_contexts()
    kind = {e["qa_id"]: e["kind"] for e in order}
    user = {e["qa_id"]: e["qa_id"].rsplit(":", 2)[0] for e in order}
    qids = [q for q in kind if (q, "BASE") in rows and (q, "SM") in rows]
    out = {"n_pairs_done": len(qids)}
    for name, sel in (("targets", lambda k: k in ("ku", "cr")), ("ku", lambda k: k == "ku"), ("cr", lambda k: k == "cr"), ("controls", lambda k: k == "control")):
        ids = [q for q in qids if sel(kind[q])]
        d = [rows[(q, "SM")]["score"] - rows[(q, "BASE")]["score"] for q in ids]
        out[name] = {**boot_ci(d, [user[q] for q in ids]), "base": round(100 * float(np.mean([rows[(q, "BASE")]["score"] for q in ids])), 2) if ids else None,
                     "better": sum(x > 0 for x in d), "worse": sum(x < 0 for x in d)}
    links = lib.jsonl_load(LINKS); world = RB.World(); ctx = RB.load_contexts()
    nl = sum(len(v["links"]) for v in links.values()); hit = 0; both = 0; joined = 0
    for p in RB.beam_pairs():
        c = ctx[p["qa_id"]]; u = world.user(p["user"]); lab = BS.Labels(u.mems, [p])
        hit += sum(lab.either(l["older"], l["newer"]) for l in links[p["qa_id"]]["links"])
        pm = BS.pick_pair_memories(u.mems, p, {m["mid"]: 0.0 for m in u.mems}); top = set(c["top10"])
        A, B = [m for m in pm["A"] if m in top], [m for m in pm["B"] if m in top]
        if A and B:
            both += 1
            joined += any(lab.either(l["older"], l["newer"]) for l in links[p["qa_id"]]["links"])
    out["links"] = {"questions": len(links), "with_links": sum(bool(v["links"]) for v in links.values()), "links": nl,
                    "links_matching_a_labelled_pair_of_their_question": hit, "labelled_pairs_with_both_sides_in_top10": both,
                    "of_which_joined_by_a_strong_link": joined, "link_calls_work_s": round(sum(v["work_s"] for v in links.values()), 1)}
    t, c = out["targets"], out["controls"]
    out["verdict"] = ("PASS" if t["mean"] is not None and t["mean"] >= 8 and t["lo"] > 0 and (c["lo"] is None or c["lo"] > -5) else "FAIL")
    (RUNS / "p2_links_metrics.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["links", "build", "run", "report"])
    ap.add_argument("--cap", type=float, default=4000.0); ap.add_argument("--max-minutes", type=float, default=None)
    a = ap.parse_args(); {"links": cmd_links, "build": cmd_build, "run": cmd_run, "report": cmd_report}[a.cmd](a)
