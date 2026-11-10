# KR1: open-vocabulary key registry kept near by vector similarity

## Question
Can a per-user registry of free keys, linked at write time by `maybe_adjacent` edges (never merged), find the other side
of an update or contradiction better than T1's H (0.5 tag overlap + 0.5 text cosine)? Key hypothesis: embedding a key
with its context separates near-synonyms from noise where bare keys did not.

## Prereg
runs/kr1/prereg.json (sha256 19f75a18...a4db4, frozen 2026-11-10T16:05:13Z, before any result). Bar: best KR arm beats H
on MRR by >= +0.05 with interval above 0 on even users, and >= 60% sampled edges same-or-related with <= 20% unrelated.

## Method
B1 stores (20 BEAM 100K users, 4,106 memories), T1's 80 labelled pairs and evaluator (tam/tags/evaluate.py), 10 tie seeds.
Facts in mid order; registry key vector = mean of its facts; reuse threshold R in {.80,.85,.90,.95}, adjacency A in
{.50,.60,.70,.75}, A<R. Arms: bare key, key + fact text, key + gloss (content words of the text, no model). Relatedness:
shared key (1), 1-hop (0.5), 2-hop (0.25), each also blended 50/50 with T. R, A chosen per arm and form on odd users;
reported on even users and all users. Bootstrap over users (2000). Code: tam/kr1/registry.py, scripts/kr1_run.py,
scripts/kr1_edges.py. Baselines reproduce T1 (T 0.506, H 0.600). Not run: P2 real-tag stores, TypeDB storage (optional).

## Results (all 80 pairs, frozen thresholds; MRR / r@1 / r@5; even-user MRR and delta vs H [95% CI])
| config | R,A | all MRR | r@1 | r@5 | even MRR | even vs H |
|---|---|---|---|---|---|---|
| T | | 0.506 | 0.350 | 0.700 | 0.456 | |
| H | | 0.600 | 0.490 | 0.763 | 0.534 | |
| bare shared | .85,.5 | 0.342 | 0.256 | 0.465 | 0.345 | -0.189 [-0.299,-0.066] |
| bare adj1 | .95,.6 | 0.398 | 0.284 | 0.522 | 0.395 | -0.139 [-0.221,-0.046] |
| bare adj1+T | .95,.5 | 0.523 | 0.400 | 0.700 | 0.479 | -0.055 [-0.166,+0.059] |
| key+text shared | .8,.5 | 0.370 | 0.260 | 0.511 | 0.346 | -0.188 [-0.284,-0.077] |
| key+text adj1 | .9,.7 | 0.462 | 0.331 | 0.629 | 0.401 | -0.133 [-0.242,-0.050] |
| key+text shared+T | .85,.5 | 0.526 | 0.375 | 0.725 | 0.488 | -0.046 [-0.158,+0.041] |
| key+text adj1+T | .9,.7 | 0.528 | 0.388 | 0.700 | 0.482 | -0.052 [-0.173,+0.046] |
| key+gloss shared | .85,.5 | 0.266 | 0.212 | 0.348 | 0.228 | -0.306 [-0.389,-0.205] |
| key+gloss adj1 | .9,.75 | 0.438 | 0.322 | 0.576 | 0.389 | -0.145 [-0.231,-0.056] |
| key+gloss adj1+T | .95,.75 | 0.544 | 0.412 | 0.725 | 0.471 | -0.063 [-0.185,+0.046] |
2-hop is within 0.01 of 1-hop everywhere. Full table in runs/kr1/results.json, odd-user grid in runs/kr1/grid_odd.json.
Every KR arm sits below H; with T blended they sit slightly above T (0.52-0.54 vs 0.506) but not significantly so.

Registry shape (1-hop, chosen thresholds; 205 facts and 128.6 distinct extractor keys per user): bare 121 keys, reuse
0.42, 50.6 edges/key, largest component 98% of keys (max 100%); key+text 167 keys, reuse 0.19, 14.6 edges/key, LCC 91%;
key+gloss 152 keys, reuse 0.27, 7.1 edges/key, LCC 76% (max 94%). Adjacency collapses into one hub component in every arm.

Edge quality (key+gloss, R .95, A .75; 24,580 edges; 60 blind, sonnet, no similarities): same 2, related 45, unrelated 13
= 3% / 75% / 22% unrelated. Near-threshold 30: 1/20/9 (30% unrelated); random 30: 1/25/4 (13%). Edges are mostly
"related" (same thing, other attribute) and almost never the same attribute, which is not what an update finder needs.

Worked examples: none by id; pair ranks per config are in var/kr1/ranks.json (qa ids).

## Verdict
**NO EFFECT.** Best KR arm vs H on even users is -0.046 to -0.063 MRR (intervals include 0, upper bound +0.04 to +0.06,
nowhere near +0.05 lower bound), edge quality passes the related share (78%) but misses the unrelated cap (22% > 20%), and
the graph becomes one component. Context in the key embedding helps (key+text 0.370 vs bare 0.342 shared; adjacency
arms 0.44-0.46 vs 0.40) but doesn't reach T1's tags.

## Recommendation
Don't build the registry. Whatever gain exists comes from the text cosine blended in; keep H. If revisited, use the
adjacency only as a candidate filter with a strict A and a hub cap, and judge edges on same-attribute rather than related.
