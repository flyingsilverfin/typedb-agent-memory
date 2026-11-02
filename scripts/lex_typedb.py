"""N1 in TypeDB: load Open English WordNet as data, check the closure functions against Python, disambiguate tag
senses with vector lookups, and run the chosen lexical variant as TypeQL with top-k parity and latency.

    export TAM_VAR_DIR=$PWD/var/lex TAM_TYPEDB_HTTP=http://127.0.0.1:39329 TAM_TYPEDB_GRPC=127.0.0.1:32329
    .venv/bin/python -m server.ctl start
    .venv/bin/python scripts/lex_typedb.py lexicon            # schema + WordNet + gloss embeddings (reachable synsets)
    .venv/bin/python scripts/lex_typedb.py functions          # hypernyms / hypernyms_within / lex_neighbourhood vs Python
    .venv/bin/python scripts/lex_typedb.py memories --set b1  # memories with lemma tags, IDF, tag lemmas, user senses
    .venv/bin/python scripts/lex_typedb.py wsd --set b1       # per-occurrence sense by bound vector lookup vs Python
    .venv/bin/python scripts/lex_typedb.py parity --set b1    # the chosen variant's top-10 vs Python, 200 memories
    .venv/bin/python -m server.ctl stop

Writes runs/lex/typedb.json (counts, checks, latencies).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.lex import data as LD, db as LDB, match as MT, variants as VR  # noqa: E402
from tam.lex.match import gloss_text  # noqa: E402
from tam.lex.normalize import normalise_sets  # noqa: E402
from tam.lex.wordnet import Lexicon  # noqa: E402
from tam.typedb import TypeDB, vector_given_json  # noqa: E402

OUT = ROOT / "runs/lex/typedb.json"


def report(key: str, value) -> None:
    d = json.loads(OUT.read_text()) if OUT.exists() else {}
    d[key] = value
    OUT.write_text(json.dumps(d, indent=1, default=float))


def pct(xs, q):
    xs = sorted(xs)
    return round(1000 * xs[min(len(xs) - 1, int(q * len(xs)))], 1)


def lat(xs):
    return {"n": len(xs), "median_ms": round(1000 * statistics.median(xs), 1), "p90_ms": pct(xs, 0.9),
            "p99_ms": pct(xs, 0.99), "max_ms": round(1000 * max(xs), 1)}


def gloss_vectors(lex, sets):
    from tam.models import Embedder
    emb = Embedder()
    syn, _ = LD.reachable_synsets(lex, sets, 3)
    syn = sorted(syn)
    texts = [gloss_text(lex, s) for s in syn]
    assert LD.uncached(emb, texts) == 0
    v = emb.embed(texts)
    return {s: v[i] for i, s in enumerate(syn)}, emb


def cmd_lexicon(a, lex, client):
    gvec, _ = gloss_vectors(lex, ["b1", "p2", "lme"])
    db = LDB.LexDB(client, a.db)
    c = db.create_lexicon(lex, gvec)
    c["source"] = lex.source
    report("lexicon", c)
    print(c)


def cmd_functions(a, lex, client):
    db = LDB.LexDB(client, a.db)
    rng = random.Random(0)
    # synsets reachable from the tags (the ones queries start from)
    gvec, _ = gloss_vectors(lex, ["b1", "p2", "lme"])
    sids = sorted(gvec)
    rng.shuffle(sids)
    sids = sids[: a.n]
    res = {"hypernyms": {"ok": 0, "n": 0, "lat": []}, "hypernyms_within_2": {"ok": 0, "n": 0, "lat": []},
           "lex_neighbourhood_1": {"ok": 0, "n": 0, "lat": []}, "lex_neighbourhood_2": {"ok": 0, "n": 0, "lat": []}}
    bad = []
    for sid in sids:
        rows, t = db.q(LDB.HYPERNYMS, [{"s": sid}])
        got = {r["aid"] for r in rows}
        want = set(lex.hypernym_closure(sid))
        r = res["hypernyms"]
        r["n"] += 1
        r["ok"] += got == want
        r["lat"].append(t)
        if got != want:
            bad.append(("hypernyms", sid, len(got), len(want)))
        rows, t = db.q(LDB.HYPERNYMS_WITHIN, [{"s": sid, "k": 2}])
        got = {r["aid"]: int(r["dmin"]) for r in rows}
        want = lex.hypernym_closure(sid, 2)
        r = res["hypernyms_within_2"]
        r["n"] += 1
        r["ok"] += got == want
        r["lat"].append(t)
        if got != want:
            bad.append(("within", sid, got, want))
        for k in (1, 2):
            rows, t = db.q(LDB.NEIGHBOURHOOD, [{"s": sid, "k": k}])
            got = {r["tid"] for r in rows}
            want = py_neighbourhood(lex, sid, k)
            r = res[f"lex_neighbourhood_{k}"]
            r["n"] += 1
            r["ok"] += got == want
            r["lat"].append(t)
            if got != want:
                bad.append((f"nbr{k}", sid, len(got), len(want), sorted(got ^ want)[:3]))
    out = {k: {"equal": f"{v['ok']} / {v['n']}", **lat(v["lat"])} for k, v in res.items()}
    out["mismatches"] = [str(b)[:300] for b in bad[:10]]
    report("functions", out)
    print(json.dumps(out, indent=1))


def py_neighbourhood(lex, sid, k):
    from tam.lex import wordnet as W
    kinds = W.UP + W.DOWN + ("mero_part", "mero_member", "mero_substance", "holo_part", "holo_member",
                             "holo_substance") + W.SIMILAR

    def step(s):
        out = set()
        syn = lex.synsets[s]
        for kk in kinds:
            out.update(syn.rels.get(kk, []))
        return out
    seen, frontier = set(), {sid}
    for _ in range(k):
        nxt = set()
        for s in frontier:
            nxt |= step(s)
        seen |= nxt
        frontier = nxt
    return seen


def user_rows(a, lex, kit_needed=True):
    """The store set's users as lemma-tag memories with per-user IDF and user senses (Python side)."""
    gvec, emb = gloss_vectors(lex, [a.set])
    dumps = LD.load_dumps(a.set)
    texts = {m["text"] for d in dumps.values() for m in LD.live(d)}
    tv = LD.embed_map(emb, texts)
    kit = VR.Kit(lex, gvec)
    users = {}
    datas = {}
    for uid, d in dumps.items():
        mems = LD.live(d)
        u = VR.UserData(uid, [m["mid"] for m in mems], [m["text"] for m in mems], LD.base_tags(a.set, d),
                        {m["mid"]: tv[m["text"]] for m in mems})
        tl = normalise_sets(u.tags, "lemma", kit.norm)
        datas[uid] = (u, tl)
    return datas, kit, gvec


def cmd_memories(a, lex, client):
    from tam.tags import score as S
    datas, kit, gvec = user_rows(a, lex)
    users = {}
    for uid, (u, tl) in datas.items():
        lists = [tl[m] for m in u.mids]
        w = S.idf(lists)
        df = {}
        for ts in lists:
            for t in set(ts):
                df[t] = df.get(t, 0) + 1
        us = MT.user_senses(tl, u.tvec, kit.si.senses, gvec)
        users[uid] = {"memories": [{"id": f"{uid}/{m}", "text": x, "tags": tl[m]} for m, x in zip(u.mids, u.texts)],
                      "idf": w, "df": df, "senses": us}
    db = LDB.LexDB(client, a.db)
    c = db.add_memories(users, lex)
    report(f"memories_{a.set}", c)
    print(c)


def py_wsd(datas, kit, gvec):
    """Python's per-occurrence sense choice and the H/wsd matrices (as scripts/lex_eval.py computes them)."""
    from tam.tags import score as S
    out = {}
    for uid, (u, tl) in datas.items():
        choice = {m: MT.choose_senses(u.tvec[m], tl[m], kit.si.senses, gvec) for m in u.mids}
        canon = VR.sense_canon(u, kit, tl, "wsd")
        lists = [canon[m] for m in u.mids]
        ut = S.UserTags(uid, u.mids, lists, S.idf(lists))
        H = 0.5 * S.exact(ut) + 0.5 * u.T
        out[uid] = {"choice": choice, "canon": canon, "H": H, "u": u}
    return out


def cmd_wsd(a, lex, client):
    """Disambiguate every memory's tags with TypeQL vector lookups, compare with Python, store the result."""
    import math
    from collections import Counter
    datas, kit, gvec = user_rows(a, lex)
    py = py_wsd(datas, kit, gvec)
    db = LDB.LexDB(client, a.db)
    try:
        db.define_wsd()
    except Exception as e:                                   # already defined on a rerun
        print("define_wsd:", str(e)[:200])
    agree = total = 0
    lats, bad = [], []
    max_err = 0.0
    emb_rows, syn_rows, use_rows = [], [], []
    for uid, (u, tl) in datas.items():
        canon_db = {}
        for m in u.mids:
            mid = f"{uid}/{m}"
            rows, t = db.qv(LDB.WSD_MEM, {"id": mid, "q": u.tvec[m]}, "q")
            lats.append(t)
            best = {}
            for r in rows:
                key = (-float(r["sc"]), int(r["r"]))
                if r["t"] not in best or key < best[r["t"]][0]:
                    best[r["t"]] = (key, r["sid"])
                py_sc = float(gvec[r["sid"]] @ u.tvec[m])
                max_err = max(max_err, abs(py_sc - float(r["sc"])))
            pyc = py[uid]["choice"][m]
            for t, sid in pyc.items():
                if sid is None:
                    continue
                total += 1
                got = best.get(t, (None, None))[1]
                agree += got == sid
                if got != sid and len(bad) < 10:
                    bad.append((mid, t, sid, got))
            chosen = sorted({sid for _, sid in best.values()})
            canon_db[m] = chosen
            syn_rows += [{"id": mid, "s": s} for s in chosen]
            emb_rows.append({"id": mid, "e": u.tvec[m]})
        df = Counter(s for m in u.mids for s in canon_db[m])
        n = len(u.mids)
        use_rows += [{"u": uid, "s": s, "df": int(c), "w": math.log(n / c)} for s, c in df.items()]
    c = db.add_wsd(emb_rows, syn_rows, use_rows)
    out = {"set": a.set, "occurrences": total, "same_choice_as_python": agree, "mismatches": [str(b) for b in bad],
           "max_cosine_error": max_err, "wsd_query": lat(lats), "loaded": c}
    report(f"wsd_{a.set}", out)
    print(json.dumps(out, indent=1))


def cmd_parity(a, lex, client):
    from tam.tags.db import same_up_to_ties
    datas, kit, gvec = user_rows(a, lex)
    py = py_wsd(datas, kit, gvec)
    db = LDB.LexDB(client, a.db)
    if a.form in ("fast", "split"):
        try:
            db.db.query(a.db, LDB.FAST_DEFINE, tx="schema")
            t0 = time.time()
            db.db.query(a.db, LDB.FAST_MASS, tx="write")
            print(f"stored WSD masses in {time.time() - t0:.1f} s")
        except Exception as e:                               # already there on a rerun
            print("fast define:", str(e)[:200])
    rng = random.Random(0)
    cand = [(uid, i) for uid, (u, tl) in datas.items() for i, m in enumerate(u.mids) if py[uid]["canon"][m]]
    rng.shuffle(cand)
    cand = cand[: a.n]
    ok, lats, fails = 0, [], []
    lat_e, lat_t = [], []
    q1 = (LDB.H_WSD if a.form == "pipeline" else LDB.H_WSD_FAST).replace("{k}", "10")
    q2 = LDB.T_TOP.replace("{k}", "10")
    for uid, i in cand:
        u = py[uid]["u"]
        m = u.mids[i]
        row = {"id": f"{uid}/{m}", "q": u.tvec[m]}
        if a.form == "split":
            rows_e, t1 = db.q(LDB.E_WSD, [{"id": row["id"]}])
            rows_t, t2 = db.qv(LDB.T_ALL, row, "q")
            e = {r["bid"].split("/", 1)[1]: float(r["e"]) for r in rows_e}
            got = {r["bid"].split("/", 1)[1]: 0.5 * e.get(r["bid"].split("/", 1)[1], 0.0) + 0.5 * float(r["tc"])
                   for r in rows_t}
            lats.append(t1 + t2)
            lat_e.append(t1)
            lat_t.append(t2)
            top = sorted(got.items(), key=lambda kv: -kv[1])[:10]
            H = py[uid]["H"]
            pys = {u.mids[j]: float(H[i, j]) for j in range(len(u.mids)) if j != i}
            good, why = same_up_to_ties(top, pys, 10, eps=1e-5)
            ok += good
            if not good and len(fails) < 10:
                fails.append((uid, m, why))
            continue
        rows, t = db.qv(q1, row, "q")
        got = {r["bid"].split("/", 1)[1]: float(r["score"]) for r in rows}
        if a.form == "fast":
            rows2, t2 = db.qv(q2, row, "q")
            t += t2
            for r in rows2:
                got.setdefault(r["bid"].split("/", 1)[1], 0.5 * float(r["tc"]))
        lats.append(t)
        top = sorted(got.items(), key=lambda kv: -kv[1])[:10]
        H = py[uid]["H"]
        pys = {u.mids[j]: float(H[i, j]) for j in range(len(u.mids)) if j != i}
        good, why = same_up_to_ties(top, pys, 10, eps=1e-5)
        ok += good
        if not good and len(fails) < 10:
            fails.append((uid, m, why))
    out = {"set": a.set, "variant": "H/wsd", "form": a.form, "memories": len(cand), "top10_equal_up_to_ties": ok,
           "fails": [str(f) for f in fails], "latency": lat(lats)}
    if lat_e:
        out["latency_E"] = lat(lat_e)
        out["latency_T_all"] = lat(lat_t)
    report(f"parity_{a.set}_{a.form}", out)
    print(json.dumps(out, indent=1))


def cmd_relvariant(a, lex, client):
    """S with WordNet synonyms + hypernyms within 2 (user senses): edges materialised in TypeQL with the closure
    function, checked against Python's G; then S top-10 parity and latency."""
    from tam.tags import score as S
    from tam.tags.db import same_up_to_ties
    from tam.lex.match import RelSpec
    datas, kit, gvec = user_rows(a, lex)
    db = LDB.LexDB(client, a.db)
    try:
        db.db.query(a.db, LDB.REL_DEFINE, tx="schema")
        t0 = time.time()
        db.db.query(a.db, LDB.REL_SYN_EDGES, tx="write")
        t1 = time.time()
        db.db.query(a.db, LDB.REL_HYP_EDGES, tx="write")
        t2 = time.time()
        built = {"syn_seconds": round(t1 - t0, 1), "hyp_seconds": round(t2 - t1, 1)}
    except Exception as e:                                   # already built on a rerun
        print("rel define/build:", str(e)[:300])
        built = {}
    spec = RelSpec(hyp_k=2)
    edge_ok = edge_n = 0
    edge_bad = []
    py = {}
    for uid, (u, tl) in datas.items():
        lists = [tl[m] for m in u.mids]
        ut = S.UserTags(uid, u.mids, lists, S.idf(lists))
        sf = VR.sense_fn(u, kit, tl, "usense")
        G = MT.relation_G(lex, ut.vocab, sf, spec)
        py[uid] = (u, S.soft(ut, G, 0.01))
        want = {}
        ii, jj = np.nonzero(np.triu(G, 1) > 0)
        for i, j in zip(ii, jj):
            x, y = sorted((ut.vocab[i], ut.vocab[j]))
            want[(x, y)] = round(float(G[i, j]), 6)
        rows, _ = db.q(LDB.REL_EDGES_OF, [{"u": uid}])
        got = {(r["tk"], r["tx"]): round(float(r["best"]), 6) for r in rows}
        edge_n += 1
        edge_ok += got == want
        if got != want and len(edge_bad) < 5:
            edge_bad.append((uid, len(got), len(want), sorted(set(got.items()) ^ set(want.items()))[:4]))
    rng = random.Random(0)
    cand = [(uid, i) for uid, (u, tl) in datas.items() for i, m in enumerate(u.mids) if tl[m]]
    rng.shuffle(cand)
    cand = cand[: a.n]
    ok, lats, fails = 0, [], []
    q = LDB.S_REL.replace("{k}", "10")
    for uid, i in cand:
        u, Sm = py[uid]
        m = u.mids[i]
        rows, t = db.q(q, [{"id": f"{uid}/{m}"}])
        lats.append(t)
        got = [(r["bid"].split("/", 1)[1], float(r["score"])) for r in rows]
        pys = {u.mids[j]: float(Sm[i, j]) for j in range(len(u.mids)) if j != i}
        good, why = same_up_to_ties(got, pys, 10, eps=1e-6)
        ok += good
        if not good and len(fails) < 10:
            fails.append((uid, m, why))
    out = {"set": a.set, "variant": "S/lemma/rel:syn+hyp2:usense", "edge_build": built,
           "users_with_equal_edges": f"{edge_ok} / {edge_n}", "edge_mismatches": [str(b)[:300] for b in edge_bad],
           "memories": len(cand), "top10_equal_up_to_ties": ok, "fails": [str(f) for f in fails],
           "latency": lat(lats)}
    report(f"relvariant_{a.set}", out)
    print(json.dumps(out, indent=1))


def cmd_glosssearch(a, lex, client):
    """The HNSW path: synsets whose gloss embedding is within cosine >= thr of a sense's gloss (two-stage global
    search, the query vector sent from the client), against brute force over the same vectors."""
    gvec, _ = gloss_vectors(lex, ["b1", "p2", "lme"])
    sids = sorted(gvec)
    X = np.stack([gvec[s] for s in sids]).astype(np.float32)
    db = LDB.LexDB(client, a.db)
    rng = random.Random(1)
    qs = rng.sample(sids, a.n)
    out = {}
    for thr in (0.8, 0.9):
        rec, lats, n_true = [], [], 0
        q = LDB.GLOSS_SEARCH.replace("{thr}", repr(thr)).replace("{fetch}", "400")
        for sid in qs:
            v = gvec[sid]
            sims = X @ v
            # identical gloss vectors are one shared attribute: compare sets of synset ids
            want = {sids[i] for i in np.flatnonzero(sims >= thr - 1e-6)}
            rows, t = db.qv(q, {"q": v}, "q")
            got = {r["sid"] for r in rows}
            lats.append(t)
            n_true += len(want)
            rec.append(len(got & want) / len(want) if want else 1.0)
        out[f"thr_{thr}"] = {"queries": len(qs), "mean_true_hits": round(n_true / len(qs), 2),
                             "recall": round(float(np.mean(rec)), 4), "latency": lat(lats)}
    report("gloss_search", out)
    print(json.dumps(out, indent=1))


def cmd_llmdata(a, lex, client):
    """Load the acronym tables and the tag definitions (b1's tag concepts) and check the lookups."""
    from tam.lex.normalize import Normaliser, acronyms_from_wordnet
    from tam.models import Embedder
    emb = Embedder()
    db = LDB.LexDB(client, a.db)
    try:
        db.db.query(a.db, LDB.LLM_SCHEMA.read_text(encoding="utf-8"), tx="schema")
    except Exception as e:                                    # already defined on a rerun
        print("llm schema:", str(e)[:200])
    wn = acronyms_from_wordnet(lex, lex.upper)
    llm = json.loads((ROOT / "runs/lex/acronyms.json").read_text())
    pairs = sorted({(k, e, "wordnet") for k, es in wn.items() for e in es} |
                   {(k.lower(), e.lower(), "llm") for k, es in llm.items() for e in es})
    words = sorted({x for k, e, _ in pairs for x in (k, e)})
    t0 = time.time()
    db._batched(LDB._INS_WORD_IF_NEW, [{"l": w} for w in words], batch=500)
    db._batched(LDB._INS_ABBR, [{"a": k, "b": e, "src": s} for k, e, s in pairs])
    load_abbr = round(time.time() - t0, 1)
    # definitions of b1's tag concepts (lemma tags)
    dd = json.loads((ROOT / "runs/lex/definitions.json").read_text())
    datas, kit, gvec = user_rows(a, lex)
    tags = sorted({t for u, tl in datas.values() for ts in tl.values() for t in ts})
    have = [t for t in tags if dd.get(t)]
    texts = [f"{t}: {dd[t]}" for t in have]
    assert LD.uncached(emb, texts) == 0
    V = emb.embed(texts)
    t0 = time.time()
    db._batched(LDB._INS_TDEF, [{"t": t, "d": dd[t], "e": V[i]} for i, t in enumerate(have)], vec_key="e", batch=200)
    load_def = round(time.time() - t0, 1)
    # checks: expansions of a few tags; definition HNSW search vs brute force
    exp = {}
    for t in ("2fa", "api", "cpu", "seo", "pin"):
        r, _ = db.q(LDB.EXPAND, [{"t": t}])
        exp[t] = sorted((x["l"], x["src"]) for x in r)
    rng = random.Random(2)
    qs = rng.sample(range(len(have)), min(a.n, len(have)))
    X = np.asarray(V, dtype=np.float32)
    rec, lats = [], []
    q = LDB.DEF_SEARCH.replace("{thr}", "0.85").replace("{fetch}", "400")
    for i in qs:
        sims = X @ X[i]
        want = {have[j] for j in np.flatnonzero(sims >= 0.85 - 1e-6)}
        r, t = db.qv(q, {"q": X[i]}, "q")
        lats.append(t)
        got = {x["t"] for x in r}
        rec.append(len(got & want) / len(want) if want else 1.0)
    out = {"abbreviations": len(pairs), "abbr_words": len(words), "abbr_seconds": load_abbr,
           "definitions_loaded": len(have), "of_tags": len(tags), "definition_seconds": load_def,
           "expansions": exp, "definition_search_0.85": {"queries": len(qs), "recall": round(float(np.mean(rec)), 4),
                                                          "latency": lat(lats)}}
    report("llm_data", out)
    print(json.dumps(out, indent=1))


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("lexicon", "functions", "memories", "wsd", "parity", "relvariant",
                                       "glosssearch", "llmdata"))
    ap.add_argument("--db", default="lex")
    ap.add_argument("--set", default="b1")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--form", default="pipeline", choices=("pipeline", "fast", "split"))
    a = ap.parse_args(argv)
    lex = Lexicon.load()
    client = TypeDB()
    if a.cmd == "lexicon":
        cmd_lexicon(a, lex, client)
    elif a.cmd == "functions":
        cmd_functions(a, lex, client)
    elif a.cmd == "memories":
        cmd_memories(a, lex, client)
    elif a.cmd == "llmdata":
        cmd_llmdata(a, lex, client)
    elif a.cmd == "glosssearch":
        cmd_glosssearch(a, lex, client)
    elif a.cmd == "relvariant":
        cmd_relvariant(a, lex, client)
    elif a.cmd == "wsd":
        cmd_wsd(a, lex, client)
    else:
        cmd_parity(a, lex, client)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
