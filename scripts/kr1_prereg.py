import hashlib, json, datetime, pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
DESIGN = """KR1 design (owner's open-vocabulary key registry). Per user, facts in time order (mid order). Each fact has a key
representation vector (arms: bare key string; key + fact text; key + gloss = key plus the fact text's content words).
Nearest existing registry key by cosine (registry key vector = normalised mean of its facts' vectors). If sim >= reuse
threshold R the fact joins that key; else a new key is created and a maybe_adjacent edge is added to every existing key
with sim >= adjacency threshold A (A < R). Adjacent keys are never merged. Relatedness of two facts: shared key (score 1),
1-hop maybe_adjacent (0.5); two-hop (0.25) as an extra form; each also blended 0.5*relatedness + 0.5*text cosine.
Baselines: T (text cosine) and H (T1: 0.5*E(key+text nouns, per-user IDF)+0.5*T). Evaluate on T1's 80 labelled pairs
(B1 stores, 20 BEAM 100K users) with tam/tags/evaluate.py ranks, 10 tie-break seeds. R in {0.80,0.85,0.90,0.95},
A in {0.50,0.60,0.70,0.75} with A<R; chosen per arm x relatedness form on odd users (MRR), reported on even users and on
all users with frozen thresholds. Paired bootstrap over users (2000 resamples) against H.
Bar: best KR arm beats H on MRR by >= +0.05 with the interval above 0 on the even users, AND >= 60% of 60 blind sampled
maybe_adjacent edges (30 nearest the adjacency threshold, 30 random) judged same-or-related with <= 20% unrelated
(one sonnet annotator, no similarities shown). Else NO EFFECT. Registry shape reported: keys/user, reuse rate,
adjacency edges/key, largest connected component share (hub = failure)."""
r = {"design": DESIGN, "sha256": hashlib.sha256(DESIGN.encode()).hexdigest(),
     "frozen_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
(ROOT / "runs/kr1/prereg.json").write_text(json.dumps(r, indent=1))
print(r["sha256"], r["frozen_utc"])
