"""KR1: run the registry arms against T1's labelled pairs. .venv/bin/python scripts/kr1_run.py"""
import json, math, sys, re, time, random
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import tags_eval as TE
from tam.onto import metrics as OM
from tam.tags import derive as D, score as S, evaluate as EV
from tam.kr1 import registry as R
from tam.models import Embedder
from tam import config

OUT = ROOT / "runs/kr1"; VAR = ROOT / "var/kr1"
SEEDS = 3; FINAL_SEEDS = 10
RS = (0.80, 0.85, 0.90, 0.95); AS = (0.50, 0.60, 0.70, 0.75)
ARMS = ("bare", "key+text", "key+gloss")
FORMS = ("shared", "adj1", "adj2", "shared+T", "adj1+T", "adj2+T")
t0 = time.time()

stores = TE.B1
users = sorted((p.name.replace("beam_100k_", "beam_100k:") for p in stores.iterdir()
                if p.is_dir() and p.name.startswith("beam_100k_") and (p / "store.json").exists()), key=TE.conv_no)
ctx = {u: TE.UserCtx(u, json.loads((stores / u.replace(":", "_") / "store.json").read_text())) for u in users}
odd = [u for u in users if TE.conv_no(u) % 2 == 1]; even = [u for u in users if TE.conv_no(u) % 2 == 0]

# ---- representations
def keystr(m): return re.sub(r"[|_\-]+", " ", m["slot"]).strip()
def gloss(m, ut, vocab_all):
    ws = []
    for w in D.split_words(m["text"], camel=False):
        lw = w.lower()
        if lw in ut: continue
        t = D.lemma(lw)
        if D._ok(t) and t not in ws: ws.append(t)
    return " ".join(ws)
reps = {}   # (uid, mid) -> {arm: string}
for u, c in ctx.items():
    ut = D.user_tokens(c.dump.get("user_name"))
    for m in c.mems:
        k = keystr(m)
        reps[(u, m["mid"])] = {"bare": k, "key+text": f"{k}: {m['text']}", "key+gloss": f"{k}: {gloss(m, ut, None)}"}
emb_new = Embedder(cache_path=VAR / "emb.sqlite")
emb_old = Embedder()
vec = {}
for arm in ARMS:
    strs = sorted({r[arm] for r in reps.values()})
    X = emb_new.embed(strs)
    vec[arm] = {s: X[i] for i, s in enumerate(strs)}
    print(arm, len(strs), f"{time.time()-t0:.0f}s", flush=True)
texts = sorted({m["text"] for c in ctx.values() for m in c.mems})
X = emb_old.embed(texts); tvec = {t: X[i] for i, t in enumerate(texts)}
gidf = {v: S.idf([ts for c in ctx.values() for ts in c.tag_lists(v)]) for v in D.VARIANTS}

pairs = OM.beam_pairs("beam_100k", users)
by_user = {}
for p in pairs: by_user.setdefault(p.user_id, []).append(p)
info = {}   # uid -> dict(T, H, pairs[(A,B,kind)], tbs)
for u in users:
    c = ctx[u]; n = len(c.mids)
    T = S.text_cosine([c.by_mid[m]["text"] for m in c.mids], tvec)
    ut = S.UserTags(u, c.mids, c.tag_lists("text"), S.idf(c.tag_lists("text")))
    H = 0.5 * S.exact(ut) + 0.5 * T
    pl = []
    for p in by_user.get(u, []):
        A = [c.idx[m.mid] for m in OM.citing(TE.c_mems(c), p.side_a)]
        B = [c.idx[m.mid] for m in OM.citing(TE.c_mems(c), p.side_b)]
        pl.append((p.qa_id, p.kind, A, B))
    info[u] = {"T": T, "H": H, "pairs": pl, "n": n,
               "V": {arm: np.stack([vec[arm][reps[(u, m)][arm]] for m in c.mids]) for arm in ARMS}}

def pair_ranks(u, M, seeds):
    """list per pair of mean 1/rank, r@1, r@5 over seeds"""
    n = info[u]["n"]; out = []
    tbs = [np.random.default_rng(1000 * s + TE.conv_no(u)).permutation(n) for s in range(seeds)]
    for qa, kind, A, B in info[u]["pairs"]:
        if not A or not B:
            out.append((qa, [math.inf] * seeds)); continue
        rs = []
        for tb in tbs:
            rs.append(EV.pair_rank(M, A, B, tb, {}))
        out.append((qa, rs))
    return out

def agg(rows):
    """rows: list of (qa, [ranks per seed]) -> dict mrr,r1,r5 (mean over seeds)"""
    ns = len(rows[0][1]) if rows else 1
    f = lambda g: float(np.mean([np.mean([g(r) for r in rs]) for _, rs in rows])) if rows else None
    return {"n": len(rows), "mrr": f(lambda r: 1 / r if math.isfinite(r) else 0), "r1": f(lambda r: r <= 1),
            "r5": f(lambda r: r <= 5)}

def mats(u, arm, Rr, Aa):
    key_of, edges, nk, reused = R.build(info[u]["V"][arm], Rr, Aa)
    T = info[u]["T"]
    out = {}
    for h, nm in ((0, "shared"), (1, "adj1"), (2, "adj2")):
        rel = R.relatedness(key_of, edges, nk, h)
        out[nm] = rel; out[nm + "+T"] = 0.5 * rel + 0.5 * T
    return out, (key_of, edges, nk, reused)

# ---- baselines
base = {}
for name in ("T", "H"):
    base[name] = {u: pair_ranks(u, info[u][name], FINAL_SEEDS) for u in users}
def sub(d, us): return [r for u in us for r in d[u]]
print("baselines", {k: {s: agg(sub(v, us)) for s, us in (("odd", odd), ("even", even), ("all", users))} for k, v in base.items()}, flush=True)

# ---- grid on odd users
grid = {}
for arm in ARMS:
    for Rr in RS:
        for Aa in AS:
            if Aa >= Rr: continue
            per = {f: [] for f in FORMS}
            for u in odd:
                ms, _ = mats(u, arm, Rr, Aa)
                for f in FORMS: per[f] += pair_ranks(u, ms[f], SEEDS)
            for f in FORMS: grid[(arm, Rr, Aa, f)] = agg(per[f])
    print(arm, "grid done", f"{time.time()-t0:.0f}s", flush=True)
best = {}
for arm in ARMS:
    for f in FORMS:
        k = max(((arm, Rr, Aa, f) for Rr in RS for Aa in AS if Aa < Rr), key=lambda k: grid[k]["mrr"])
        best[(arm, f)] = k
json.dump({"|".join(map(str, k)): v for k, v in grid.items()}, open(OUT / "grid_odd.json", "w"), indent=1)

# ---- final evaluation with frozen thresholds
res = {}; allrows = {}
for (arm, f), (_, Rr, Aa, _) in best.items():
    rows = {}
    for u in users:
        ms, _ = mats(u, arm, Rr, Aa)
        rows[u] = pair_ranks(u, ms[f], FINAL_SEEDS)
    allrows[f"{arm}|{f}"] = rows
    res[f"{arm}|{f}"] = {"R": Rr, "A": Aa, "odd": agg(sub(rows, odd)), "even": agg(sub(rows, even)), "all": agg(sub(rows, users))}

def boot(rows, ref, us, nb=2000, seed=0):
    rng = random.Random(seed)
    per = {u: (np.mean([np.mean([1 / r if math.isfinite(r) else 0 for r in rs]) for _, rs in rows[u]]) * len(rows[u]),
               np.mean([np.mean([1 / r if math.isfinite(r) else 0 for r in rs]) for _, rs in ref[u]]) * len(ref[u]),
               len(rows[u])) for u in us if rows[u]}
    ks = list(per); ds = []
    for _ in range(nb):
        s = [rng.choice(ks) for _ in ks]
        tot = sum(per[k][2] for k in s)
        ds.append((sum(per[k][0] for k in s) - sum(per[k][1] for k in s)) / tot)
    ds.sort()
    return {"delta": round(float((sum(v[0] for v in per.values()) - sum(v[1] for v in per.values())) / sum(v[2] for v in per.values())), 3),
            "lo": round(ds[int(.025 * nb)], 3), "hi": round(ds[int(.975 * nb)], 3)}
for k, rows in allrows.items():
    for s, us in (("even", even), ("all", users)):
        res[k][f"vsH_{s}"] = boot(rows, base["H"], us)
        res[k][f"vsT_{s}"] = boot(rows, base["T"], us)
res["T"] = {s: agg(sub(base["T"], us)) for s, us in (("odd", odd), ("even", even), ("all", users))}
res["H"] = {s: agg(sub(base["H"], us)) for s, us in (("odd", odd), ("even", even), ("all", users))}

# ---- registry shape
shape = {}
for (arm, f), (_, Rr, Aa, _) in best.items():
    if f != "adj1": continue
    nk = []; reuse = []; epk = []; lcc = []; keyeq = []
    for u in users:
        _, (key_of, edges, k, reused) = mats(u, arm, Rr, Aa)
        n = info[u]["n"]; nk.append(k); reuse.append(reused / n); epk.append(2 * len(edges) / k)
        lcc.append(R.components(k, edges) / k)
    shape[arm] = {"R": Rr, "A": Aa, "keys_per_user": round(float(np.mean(nk)), 1), "facts_per_user": round(sum(info[u]["n"] for u in users) / len(users), 1),
                  "reuse_rate": round(float(np.mean(reuse)), 3), "edges_per_key": round(float(np.mean(epk)), 2),
                  "lcc_share_mean": round(float(np.mean(lcc)), 3), "lcc_share_max": round(float(np.max(lcc)), 3)}
res["shape"] = shape
res["distinct_original_keys_per_user"] = round(float(np.mean([len({ctx[u].by_mid[m]["slot"] for m in ctx[u].mids}) for u in users])), 1)
json.dump(res, open(OUT / "results.json", "w"), indent=1)
json.dump({k: {u: [(qa, rs) for qa, rs in v] for u, v in rows.items()} for k, rows in allrows.items() if k.endswith("adj1") or k.endswith("shared")},
          open(VAR / "ranks.json", "w"))
print(json.dumps({k: v for k, v in res.items() if k != "shape"}, indent=1)[:6000]); print(json.dumps(shape, indent=1))
print("done", f"{time.time()-t0:.0f}s")
