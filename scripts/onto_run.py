"""O1: ontology-grounded fact keys. Resumable extraction, key-quality metrics, and (optional) timeline answers.

    export TAM_VAR_DIR=$PWD/var/onto TAM_TYPEDB_HTTP=http://127.0.0.1:39129 TAM_TYPEDB_GRPC=127.0.0.1:32129
    .venv/bin/python -m server.ctl start                 # the ontology database ("onto", scripts/onto_load.py)

    # extraction over all 20 BEAM 100K users (resumable: rerun to continue; failed calls are retried)
    .venv/bin/python scripts/onto_run.py extract --out runs/onto/full --concurrency 2
    # metrics: v3 (B1's stores, read-only) vs O1a vs O1b vs the same pass's free keys, over all labelled pairs
    .venv/bin/python scripts/onto_run.py metrics --out runs/onto/full --v3 runs/typed/b1/sample
    # side-by-side keys, blind purity sample
    .venv/bin/python scripts/onto_run.py examples --out runs/onto/full --v3 runs/typed/b1/sample --n 10
    .venv/bin/python scripts/onto_run.py blind-make --out runs/onto/full --v3 runs/typed/b1/sample --n 30
    .venv/bin/python scripts/onto_run.py blind-score --out runs/onto/full
    # optional: timelines per (subject instance, property) through Tier 1 at 8,192 tokens
    .venv/bin/python scripts/onto_run.py timelines --out runs/onto/full --set smoke      # 17-question smoke
    .venv/bin/python scripts/onto_run.py timelines --out runs/onto/full --set governance # 160 BEAM questions
    # everything after B1 (extract, metrics, examples; --timelines adds both answer runs)
    .venv/bin/python scripts/onto_run.py all --out runs/onto/full --v3 runs/typed/b1/sample --concurrency 2

The pilot is the same code on one user: `extract --users beam_100k:conv-3 --out runs/onto/pilot --concurrency 1`.
Long unattended runs: the power guard may SIGSTOP every process for hours; nothing here kills or restarts on a
pause, and model calls simply resume.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam import config  # noqa: E402
from tam.onto import metrics as M  # noqa: E402
from tam.onto.run import Budget, UserRun, readable_dump  # noqa: E402

DS = "beam_100k"
ALL_USERS = [f"{DS}:conv-{i}" for i in range(1, 21)]
SMOKE_USERS = [f"{DS}:conv-3", f"{DS}:conv-1", "longmemeval_s:q368"]
GOV = ("knowledge_update", "contradiction", "temporal")


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%dT%H:%M:%S"), msg, flush=True)


def udir(out: Path, user: str) -> Path:
    return out / user.replace(":", "_")


def users_of(a) -> list[str]:
    if a.users:
        return [u.strip() for u in a.users.split(",") if u.strip()]
    return list(ALL_USERS) + (["longmemeval_s:q368"] if getattr(a, "with_smoke_user", False) else [])


# ------------------------------------------------------------------------------------------------ extract
def make_pipeline(a, live: bool = True):
    from tam.models import Embedder
    from tam.onto.store import QUERY_TASK, Ontology, OntoDB
    onto = Ontology.load()
    emb = Embedder()
    retriever = extractor = None
    if live:
        from tam.onto.extract import OntoExtractor, Retriever
        from tam.typedb import TypeDB
        db = OntoDB(TypeDB(), a.db)
        if not db.exists() or db.count() < len(onto) // 2:
            raise SystemExit(f"ontology database {a.db!r} is missing or incomplete: run scripts/onto_load.py first")
        qemb = Embedder(query_task=QUERY_TASK)

        def search(v, kind, k):          # only menu-eligible concepts (Ontology.menu_ok, stored as concept_menu)
            return db.search(v, kind, k, a.threshold, a.fetch, menu_only=True)
        retriever = Retriever(search, qemb.embed_queries, onto)
        extractor = OntoExtractor()
    return onto, emb, retriever, extractor


def cmd_extract(a, live: bool = True) -> dict:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if getattr(a, "reuse", None):        # cached replies of an earlier run (the pilot) are replayed, not re-asked
        import shutil
        for u in users_of(a):
            src, dst = udir(Path(a.reuse), u) / "extractions.jsonl", udir(out, u) / "extractions.jsonl"
            if src.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                log(f"{u}: reusing {src}")
    onto, emb, retriever, extractor = make_pipeline(a, live)
    budget = Budget(a.max_calls)
    users = users_of(a)
    results: dict[str, dict] = {}
    lock = threading.Lock()
    queue = list(users)

    def worker():
        while True:
            with lock:
                if not queue:
                    return
                u = queue.pop(0)
            try:
                r = UserRun(u, onto, out, emb, retriever, extractor, a.subject_threshold, a.max_adds).run(budget, log)
            except Exception as e:  # a user that fails is reported, the others continue
                log(f"{u}: FAILED {e!r}")
                r = {"user_id": u, "failed": repr(e)}
            results[u] = r
            log(f"{u}: done {json.dumps({k: v for k, v in r.items() if k != 'memories'})}")
    threads = [threading.Thread(target=worker) for _ in range(max(1, a.concurrency))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    summary = {"users": [results.get(u) for u in users], "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "settings": {"threshold": a.threshold, "fetch": a.fetch, "subject_threshold": a.subject_threshold,
                            "concurrency": a.concurrency, "max_adds": a.max_adds, "db": a.db}}
    (out / ("summary.json" if live else "summary_replay.json")).write_text(json.dumps(summary, indent=1))
    return summary


# ------------------------------------------------------------------------------------------------ metrics
def load_variants(a, users: list[str]) -> dict[str, dict[str, dict]]:
    """variant -> user -> store dump. v3 from --v3 (store.json per user), O1 variants from --out."""
    out: dict[str, dict[str, dict]] = {"v3": {}, "o1a": {}, "o1b": {}, "free": {}}
    for u in users:
        d = udir(Path(a.out), u)
        for v in ("o1a", "o1b", "free"):
            p = d / f"store_{v}.json"
            if p.exists():
                out[v][u] = json.loads(p.read_text(encoding="utf-8"))
        if a.v3:
            for base in a.v3.split(","):
                p = udir(Path(base), u) / "store.json"
                if p.exists():
                    out["v3"][u] = json.loads(p.read_text(encoding="utf-8"))
                    break
    return out


KEYINGS = [("v3", "v3", "slot"), ("v3c", "v3", "variant"), ("o1a", "o1a", "slot"), ("o1b", "o1b", "slot"),
           ("o1b_variant", "o1b", "variant"), ("free", "free", "slot")]


def cmd_metrics(a) -> dict:
    from tam.models import Embedder
    users = [u for u in users_of(a) if udir(Path(a.out), u).exists()]
    stores = load_variants(a, users)
    incomplete = [] if a.allow_incomplete else [u for u in users if not extraction_complete(Path(a.out), u)]
    # compare on the users every compared keying has, with a complete O1 extraction
    common = [u for u in users if all(u in stores[v] for v in ("o1a", "o1b")) and (u in stores["v3"] or not a.v3)
              and u not in incomplete]
    pairs = [p for p in M.beam_pairs(DS, [u for u in common if u.startswith(DS)])]
    emb = Embedder()
    qv = dict(zip([p.qa_id for p in pairs], emb.embed_queries([p.question for p in pairs]))) if pairs else {}
    res = {"users": common, "incomplete_excluded": incomplete, "pairs": len(pairs), "keyings": {}}
    for name, var, keying in KEYINGS:
        mems_by_user = {u: M.memories(stores[var][u], keying) for u in common if u in stores[var]}
        if not mems_by_user:
            continue
        allm = [m for ms in mems_by_user.values() for m in ms]
        texts = sorted({m.text for m in allm})
        tv = dict(zip(texts, emb.embed(texts)))
        vecs = {m.mid + "@" + u: tv[m.text] for u, ms in mems_by_user.items() for m in ms}
        # memory ids are per user: make them unique for the vector lookups
        mbu = {u: [M.Mem(m.mid + "@" + u, m.slot, m.text, m.evidence, m.value) for m in ms]
               for u, ms in mems_by_user.items()}
        pr = M.pair_recall(pairs, mbu, qv, vecs)
        per_user_stats = [M.slot_stats(ms) for ms in mbu.values()]
        purity = [M.purity_proxy(ms, vecs) for ms in mbu.values()]
        pn, ps = sum(p["pairs"] for p in purity), sum(p["same"] for p in purity)
        per_slot = [x for p in purity for x in p["per_slot"]]           # pooled over users: each slot counts once
        res["keyings"][name] = {
            "pair_recall": {k: v for k, v in pr.items() if k != "rows"},
            "rows": pr["rows"],
            "slots": {k: sum(s[k] for s in per_user_stats) for k in
                      ("memories", "slots", "multi_slots", "memories_in_multi", "pairs_in_slots")},
            "purity_proxy": {"pairs": pn, "same": ps, "micro": round(ps / pn, 3) if pn else None,
                             "macro": round(float(np.mean(per_slot)), 3) if per_slot else None,
                             "slots": len(per_slot), "threshold": M.PURITY_THRESHOLD}}
    stmts = []
    o1_recs, v3_recs = [], []
    for u in common:
        p = udir(Path(a.out), u) / "statements.jsonl"
        if p.exists():
            stmts += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        e = udir(Path(a.out), u) / "extractions.jsonl"
        if e.exists():
            o1_recs += [dict(json.loads(l), _u=u) for l in e.read_text(encoding="utf-8").splitlines() if l.strip()]
        if a.v3:
            for base in a.v3.split(","):
                e3 = udir(Path(base), u) / "extractions.jsonl"
                if e3.exists():
                    v3_recs += [dict(json.loads(l), _u=u) for l in e3.read_text(encoding="utf-8").splitlines()
                                if l.strip()]
                    break
    res["extraction"] = M.extraction_stats(stmts)
    for r in o1_recs + v3_recs:
        r["add_index"] = f"{r['_u']}#{r['add_index']}"
    res["tokens"] = M.token_overhead(o1_recs, v3_recs)
    out = Path(a.out)
    (out / "metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    md = metrics_md(res)
    (out / "metrics.md").write_text(md, encoding="utf-8")
    print(md)
    return res


def extraction_complete(out: Path, user: str) -> bool:
    p = udir(out, user) / "extractions.jsonl"
    if not p.exists():
        return False
    from tam.onto.run import load_adds
    done = {r["add_index"] for r in (json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())
            if "prompt_tokens" in r or r.get("skipped")}
    return len(done) >= len(load_adds(user))


def metrics_md(res: dict) -> str:
    L = [f"Users: {len(res['users'])}; labelled pairs: {res['pairs']}"
         + (f"; incomplete users left out: {', '.join(res['incomplete_excluded'])}" if res.get("incomplete_excluded")
            else ""), "",
         "| keying | pair recall, top (KU / CR) | near | any | merged | both sides extracted | memories | slots | "
         "memories in shared slots | purity proxy micro / macro (pairs) |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for name, k in res["keyings"].items():
        pr, s, p = k["pair_recall"], k["slots"], k["purity_proxy"]
        al = pr["all"]
        L.append(f"| {name} | {al.get('top')}/{al['n']} ({pr['knowledge_update'].get('top')} / "
                 f"{pr['contradiction'].get('top')}) | {al.get('near')} | {al.get('any')} | {al['merged']} | "
                 f"{al['covered']} | {s['memories']} | {s['slots']} | {s['memories_in_multi']} | "
                 f"{p['micro']} / {p['macro']} ({p['pairs']}) |")
    L += ["", "Pair recall: top = the question's nearest memory on each side share a slot (headline); near = a shared "
          "slot holds one side's nearest memory; any = any shared slot (loose); merged = one memory cites both sides "
          "(not linked). Purity proxy = share of same-slot memory pairs with text cosine >= 0.80; it is circular for "
          "the *variant* keyings (v3c, o1b_variant), whose slots were split by that same cosine."]
    e = res["extraction"]
    L += ["", f"O1 extraction: {e['statements']} statements, coverage {e['coverage']} (ontology property), "
          f"class {e['class_coverage']}; chosen property in menu top-5 {e['hit_top5']}, top-10 {e['hit_top10']}, "
          f"top-30 {e['hit_top30']}, from a known fact {e['from_known_fact']}; subject resolution "
          f"{e['subject_resolution']}; distinct properties {e['distinct_properties']}.", "",
          "Tokens: " + json.dumps(res["tokens"])]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ examples
def cmd_examples(a) -> None:
    from tam.models import Embedder
    from tam.onto.store import Ontology
    onto = Ontology.load()
    users = [u for u in users_of(a) if udir(Path(a.out), u).exists()]
    stores = load_variants(a, users)
    pairs = M.beam_pairs(DS, [u for u in users if u.startswith(DS)])
    side_ids = {m for p in pairs for m in p.side_a + p.side_b}
    emb = Embedder()
    rows = []
    for u in users:
        st = [json.loads(l) for l in (udir(Path(a.out), u) / "statements.jsonl").read_text().splitlines() if l]
        subj = {s["sid"]: s for s in json.loads((udir(Path(a.out), u) / "subjects.json").read_text())["subjects"]}
        v3m = M.memories(stores["v3"][u], "variant") if u in stores["v3"] else []
        v3vec = dict(zip([m.mid for m in v3m], emb.embed([m.text for m in v3m]))) if v3m else {}
        for s in st:
            cand = M.citing(v3m, s["evidence"])
            match, cos = None, None
            if cand:
                sv = emb.embed([s["text"]])[0]
                match = max(cand, key=lambda m: float(v3vec[m.mid] @ sv))
                cos = float(v3vec[match.mid] @ sv)
            plabel = (onto.get(s["property"]) or {}).get("label", s["property"]) if s.get("property") else None
            sname = subj.get(s["sid"], {}).get("name", s["sid"])
            rows.append({"user": u, "text": s["text"], "value": s["value"], "on_pair": bool(set(s["evidence"]) & side_ids),
                         "v3_key": match.slot if match else None, "v3_text": match.text if match else None,
                         "v3_cos": round(cos, 3) if cos is not None else None, "free_key": s["free_key"],
                         "o1a": f"{s['keys']['o1a']}" + (f"  ({s['subject']} | {plabel})" if plabel else "  (gap)"),
                         "o1b": f"{sname} [{(onto.get(subj.get(s['sid'], {}).get('class_id')) or {}).get('label', '-')}]"
                                f" | {plabel or 'gap: ' + s['free_key']}",
                         "prop_rank": s.get("prop_rank")})
    rows.sort(key=lambda r: (not r["on_pair"], -(r["v3_cos"] or 0)))
    chosen = [r for r in rows if r["on_pair"] and r["v3_key"]][: a.n // 2]
    rest = [r for r in rows if r not in chosen and r["v3_key"] and (r["v3_cos"] or 0) >= 0.8]
    import random
    random.Random(0).shuffle(rest)
    chosen += rest[: a.n - len(chosen)]
    md = ["| statement (O1 pass) | v3 key (matched v3 memory) | O1 free key | O1a key | O1b key | menu rank |",
          "|---|---|---|---|---|---:|"]
    for r in chosen:
        md.append(f"| {r['text'][:110]} | `{r['v3_key']}` | `{r['free_key']}` | `{r['o1a']}` | {r['o1b']} | "
                  f"{r['prop_rank'] or '-'} |")
    (Path(a.out) / "examples.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (Path(a.out) / "examples.json").write_text(json.dumps(chosen, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(md))


# ------------------------------------------------------------------------------------------------ blind purity
def cmd_blind_make(a) -> None:
    users = [u for u in users_of(a) if udir(Path(a.out), u).exists()]
    stores = load_variants(a, users)
    variants = {}
    for name, var, keying in KEYINGS:
        if name in ("o1b_variant",):
            continue
        ms = []
        for u in users:
            if u in stores[var]:
                ms += [M.Mem(m.mid + "@" + u, m.slot + "@" + u, m.text, m.evidence, m.value)
                       for m in M.memories(stores[var][u], keying)]
        if ms:
            variants[name] = ms
    items, key = M.make_blind(variants, a.n, a.seed)
    b = Path(a.out) / "blind"
    b.mkdir(exist_ok=True)
    (b / "items.json").write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")
    (b / "key.json").write_text(json.dumps(key, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(items)} pairs -> {b / 'items.json'} (key in key.json; labels go to labels.json: id -> same|different|unclear)")
    from tam.onto.store import Ontology
    stmts = []
    for u in users:
        p = udir(Path(a.out), u) / "statements.jsonl"
        if p.exists():
            stmts += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    fit, fkey = M.make_fit_sample(stmts, Ontology.load(), a.n_fit, a.seed)
    (b / "fit_items.json").write_text(json.dumps(fit, indent=1, ensure_ascii=False), encoding="utf-8")
    (b / "fit_key.json").write_text(json.dumps(fkey, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(fit)} property-fit items -> {b / 'fit_items.json'} (labels to fit_labels.json: id -> fit|loose|wrong)")


def cmd_blind_score(a) -> None:
    b = Path(a.out) / "blind"
    key = json.loads((b / "key.json").read_text())
    labels = json.loads((b / "labels.json").read_text())
    labels = {k: (v["label"] if isinstance(v, dict) else v) for k, v in labels.items()}
    res = M.score_blind(labels, key)
    for v, r in res.items():
        r["wilson_strict"] = M.wilson(r.get("same", 0), r["n"])
    if (b / "fit_labels.json").exists():
        fl = json.loads((b / "fit_labels.json").read_text())
        res["property_fit"] = M.score_fit({k: (v["label"] if isinstance(v, dict) else v) for k, v in fl.items()})
    (b / "scores.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------ timelines
def cmd_timelines(a) -> None:
    """Items with the top 10 timeline lines per (subject instance, property) prepended (o1a and o1b), then Tier 1."""
    from tam.models import Embedder
    from tam.tier1.items import normalise_items, write_items
    from tam.typed.render import StoreView, is_ordering, prepend, timeline_lines
    out = Path(a.out) / f"timelines_{a.set}"
    (out / "items").mkdir(parents=True, exist_ok=True)
    if a.set == "smoke":
        bases = {DS: ROOT / "runs/typed/b02/smoke_v3c/items/A2fitw0_beam_100k.jsonl",
                 "longmemeval_s": ROOT / "runs/typed/b02/smoke_v3c/items/A2fitw0_longmemeval_s.jsonl"}
    else:
        bases = {DS: ROOT / "runs/typed/b1/items/A2fitw0_beam_100k.jsonl"}
    emb = Embedder()
    pos_cache: dict = {}

    def positions(user_id):
        if user_id not in pos_cache:
            from tam.onto.run import load_adds
            from tam.typed.resolve import ms_to_datetime
            d, upos = {}, 0
            for add in load_adds(user_id):
                for m, mid in zip(add["messages"], add["_message_ids"]):
                    d[mid] = (ms_to_datetime(m.get("timestamp")).date().isoformat(), upos)
                    upos += 1
            pos_cache[user_id] = d
        return pos_cache[user_id]
    log_rows = []
    for ds, base_path in bases.items():
        if not base_path.exists():
            log(f"{ds}: base items {base_path} not found, skipped")
            continue
        qs = [json.loads(l) for l in open(config.DATA_DIR / "prepared" / ds / "questions.jsonl", encoding="utf-8")]
        base = {}
        with open(base_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                base[rec["qa_id"]] = normalise_items(rec)
        qs = [q for q in qs if q["qa_id"] in base and q.get("governance") in GOV
              and (udir(Path(a.out), q["user_id"]) / "store_o1b.json").exists()]
        if not qs:
            continue
        qvecs = emb.embed_queries([q["query"] for q in qs])
        for v in ("o1a", "o1b"):
            typed = {}
            for q, qv in zip(qs, qvecs):
                dump = readable_dump(json.loads((udir(Path(a.out), q["user_id"]) / f"store_{v}.json").read_text()))
                view = StoreView(dump)
                ms = [m for m in dump["memories"] if m["mid"] not in view.retracted]
                vecs = dict(zip([m["mid"] for m in ms], emb.embed([m["text"] for m in ms])))
                order = "date" if is_ordering(q["query"]) else "score"
                lines = timeline_lines(view, qv, vecs, n=10, order=order, pos=positions(q["user_id"]))
                typed[q["qa_id"]] = prepend(lines, base[q["qa_id"]], budget=8192, suppressed=view.suppressed())
                log_rows.append({"variant": v, "qa_id": q["qa_id"], "governance": q["governance"],
                                 "query": q["query"], "gold": q["answer"], "lines": [l.content for l in lines]})
            write_items(out / "items" / f"A2fitw0{v}_{ds}.jsonl", typed, f"A2fitw0{v}", ds)
        log(f"{ds}: {len(qs)} questions")
    (out / "lines.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in log_rows))
    if a.no_tier1:
        return
    for p in sorted((out / "items").glob("*.jsonl")):
        arm, ds = p.stem.split("_", 1)
        qa_ids = [json.loads(l)["qa_id"] for l in p.read_text().splitlines() if l.strip()]
        cmd = [sys.executable, str(ROOT / "scripts/tier1.py"), "--dataset", ds, "--items", str(p), "--arm", arm,
               "--budgets", "8192", "--qa-ids", ",".join(qa_ids), "--concurrency", str(a.tier1_concurrency),
               "--out", str(out / f"t1_{ds}_{arm}")]
        log(" ".join(cmd[:8]) + " ...")
        subprocess.run(cmd, check=True, cwd=ROOT)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["extract", "replay", "metrics", "examples", "blind-make", "blind-score",
                                    "timelines", "all"])
    ap.add_argument("--out", default=str(ROOT / "runs/onto/full"))
    ap.add_argument("--users", help="comma-separated user ids (default: the 20 BEAM 100K users)")
    ap.add_argument("--with-smoke-user", action="store_true", help="also extract longmemeval_s:q368 (the smoke)")
    ap.add_argument("--reuse", help="extract: copy each user's extractions.jsonl from this run dir first (e.g. the pilot)")
    ap.add_argument("--v3", help="v3 store directories, comma-separated (first hit per user), e.g. runs/typed/b1/sample")
    ap.add_argument("--db", default="onto")
    ap.add_argument("--concurrency", type=int, default=2, help="users in flight (one Add each)")
    ap.add_argument("--max-adds", type=int)
    ap.add_argument("--max-calls", type=int, default=100_000)
    ap.add_argument("--threshold", type=float, default=0.35, help="stage-1 cosine threshold of the HNSW lookup")
    ap.add_argument("--fetch", type=int, default=300, help="stage-1 over-fetch of the HNSW lookup")
    ap.add_argument("--subject-threshold", type=float, default=0.90)
    ap.add_argument("--allow-incomplete", action="store_true", help="metrics: keep users whose extraction stopped early")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--n-fit", type=int, default=40, help="blind-make: statements in the property-fit sample")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", choices=["smoke", "governance"], default="smoke")
    ap.add_argument("--no-tier1", action="store_true", help="timelines: build items only")
    ap.add_argument("--tier1-concurrency", type=int, default=1)
    ap.add_argument("--timelines", action="store_true", help="all: also the smoke and governance answer runs")
    a = ap.parse_args(argv)
    if a.cmd == "extract":
        cmd_extract(a)
    elif a.cmd == "replay":            # re-resolve cached replies with the current code, no model or TypeDB calls
        cmd_extract(a, live=False)
    elif a.cmd == "metrics":
        cmd_metrics(a)
    elif a.cmd == "examples":
        cmd_examples(a)
    elif a.cmd == "blind-make":
        cmd_blind_make(a)
    elif a.cmd == "blind-score":
        cmd_blind_score(a)
    elif a.cmd == "timelines":
        cmd_timelines(a)
    elif a.cmd == "all":
        cmd_extract(a)
        cmd_metrics(a)
        a.n = 10
        cmd_examples(a)
        if a.timelines:
            for s in ("smoke", "governance"):
                a.set = s
                cmd_timelines(a)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
