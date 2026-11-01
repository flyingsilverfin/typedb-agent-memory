# Stage 3, experiment T1: tag sets instead of one fact key (offline, no new calls)

Stage 3 found that the free-text fact key (`thing|attribute`, one per memory) fails both ways: different things
merge under one generic key (`user|response_time` held a homepage time, a DB query time and the dashboard API
time) and one thing splits across keys (`user|project_deadline` vs `user|first_sprint_deadline`;
`user|deployment_platform = never` vs `user|render_com_deployment`). T1 tests the owner's alternative: give each
memory a **set of tags** and call two memories related by any overlap, weighting exact tag matches by rarity (IDF)
and adding embedding similarity between tags for near-synonyms (deadline / due date, latency / response time).
It runs offline on B1's stores (20 BEAM 100K users, 4,106 memories) with **pseudo-tags derived from the existing
extraction**: no extractor or chat-model call, only the cached embedder for tag strings, memory texts and the
80 questions.

```
cd /home/user/typedb-agent-memory
.venv/bin/python -m pytest tests/test_tags.py -q                         # no model, no server
.venv/bin/python scripts/tags_eval.py                                     # steps 1-4 -> runs/tags/results.json (40 s, cached embeddings)
.venv/bin/python scripts/tags_blind.py make && .venv/bin/python scripts/tags_blind.py score    # blind top-1 sample
.venv/bin/python scripts/tags_report.py                                   # runs/tags/report.md, examples.md, bootstrap.json
export TAM_VAR_DIR=$PWD/var/tags TAM_TYPEDB_HTTP=http://127.0.0.1:39229 TAM_TYPEDB_GRPC=127.0.0.1:32229
.venv/bin/python -m server.ctl start && .venv/bin/python scripts/tags_typedb.py all && .venv/bin/python -m server.ctl stop
```

| Piece | What it does |
| --- | --- |
| `tam/tags/derive.py` | Pseudo-tags per memory: key subject and attribute words, subject names, optional content nouns of the text |
| `tam/tags/score.py` | IDF (per user, global); E (weighted Dice), S (soft weighted Dice at tau), C, H; neighbours |
| `tam/tags/evaluate.py` | Ranks with ties, pair rank (any side, anchored), recall@k / MRR, judged-link loader, AUC, thresholds |
| `tam/tags/tags.tql`, `tam/tags/db.py` | The TypeDB form: schema, loader, E and S as TypeQL pipelines, the HNSW tag lookup, df / IDF checks |
| `scripts/tags_eval.py`, `tags_report.py`, `tags_blind.py`, `tags_typedb.py` | Evaluation, tables and examples, the fresh blind sample, TypeDB load / edges / parity / latency |
| `runs/tags/` | `results.json` (every number), `report.md` (all tables), `examples.md`, `bootstrap.json`, `blind/` (items, key, labels, reasons, scores), `typedb.json` |

## Verdict

* **Tags find the other side of an update or a contradiction more often than today's keys or text cosine, but only
  when they include content words of the text.** Tags from the key alone are no better than text cosine (MRR 0.514
  vs 0.506). Key words plus content nouns of the memory text (no model) reach recall@1 **0.465** and MRR **0.584**
  on the 80 labelled pairs, against **0.350 / 0.506** for text cosine T (MRR +0.079 [+0.005, +0.152]) and **0.412 /
  0.533** for today's slots ranked by cosine (+0.051 [−0.017, +0.120], not significant). Exact key equality links
  only 33 of 80 pairs at all (9 of 40 contradictions).
* **Blending tags with text cosine is the best configuration**: H = 0.5 · E(key + text nouns, per-user IDF) +
  0.5 · T, chosen on the odd users and tested on the even ones (test MRR 0.534 vs T 0.456 and slots+T 0.501); on
  all 80 pairs recall@1 0.490, MRR 0.600 (+0.094 [+0.030, +0.160] over T, +0.066 [+0.006, +0.129] over slots+T).
  The gain is mostly on contradictions (recall@1 0.33 vs 0.15 for T), where a never-claim and the positive
  statement are worded differently but share their thing words.
* **Soft tag matching adds nothing.** S at tau 0.8 or 0.9 equals exact overlap (MRR difference 0.000
  [−0.035, +0.039]); at 0.7 it hurts (−0.086 [−0.140, −0.037]). The embedder gives unrelated single words cosine
  0.55–0.7 (11% of conv-3's tag pairs reach 0.7, 0.4% reach 0.8), and at 0.8 true near-synonyms (deadline / due
  date 0.83, latency / response time 0.82, api / endpoint 0.85) sit beside noise (allow / open 0.82, input / issue
  0.80, option / priority 0.81). Pseudo-tags rarely need synonyms anyway: the extractor reuses its own words.
* **Tags are a recall device, not a same-thing judge.** On a fresh blind sample of top-1 neighbours of 40 random
  memories, the neighbour is the same attribute of the same thing for 35% (tags), 40% (H) and 45% (T); same or
  related 90%, 95% and 100%. Inside a slot (the judged Stage 3 links) key-derived tags are at chance (AUC 0.53) and
  text cosine is best (0.79 on Phase A's links). Tags cannot split a merged slot: two memories under one key get
  the same key tags, and only text nouns separate them (the dashboard API times rank each other first; the
  homepage time drops to rank 4).
* **Per-user and global IDF rank the same** (MRR +0.004 [−0.029, +0.033]), though per-user IDF does what it should:
  a user's project name on 90% of their memories weighs 0.08 per user against 3.1 globally.
* **TypeDB**: tags as shared attribute instances, per-user IDF on a `tag_use` relation, near-synonym edges built
  through the HNSW index. Exact overlap is one TypeQL pipeline (shared-tag join, grouped sum, both masses), **42 ms
  median** per memory; soft overlap 124 ms at tau 0.8; top-10 equal to Python for **200 / 200** memories under E,
  S0.8 and S0.9; the HNSW tag lookup takes 5.6 ms and finds every edge exact cosine finds.
* **Recommendation**: do not spend a dedicated re-extraction (about 6 Mac-hours for 20 users) on tags alone. Use
  the free pseudo-tags (key words + text nouns, per-user IDF, exact overlap) blended with text cosine to group
  memories for timelines; add a `tags` field (3–6 thing-and-attribute tags) to the next extraction pass that runs
  for another reason, and test it against these numbers. Details at the end.

## Method

### 1. Pseudo-tags (`tam/tags/derive.py`)

Per memory, from the B1 store dump: the key's subject part and attribute part (the `slot`, `subject|attribute`)
and the extractor's subject names, split on `|`, `_`, `-`, spaces and (in keys only) camelCase, lowercased, plurals
singularised by rule (deadlines → deadline, stories → story; status, analysis, physics stay), English stopwords,
a few template verbs (wants, uses, considering), single letters, numbers and version tokens (v5) dropped, the
user's own name mapped to `user`. Four variants:

| Variant | Tags | Distinct tags | Tags per memory: mean / median / p90 / max | On one memory only |
| --- | --- | ---: | --- | ---: |
| **key** | key words + subject-name words | 2,337 | 5.1 / 5 / 7 / 19 | 874 |
| phrase | key + each part and name as one phrase if multi-word, numbers kept (`sprint 1`, `response time ms`) | 6,089 | 6.7 / 6 / 10 / 25 | 3,667 |
| **text** | key + content nouns of the memory text: a word the same user's keys use somewhere, or a capitalised word not starting the sentence (Flask, Render, Zotero) | 2,427 | 6.5 / 6 / 9 / 23 | 815 |
| all | phrase + text | 6,179 | 8.1 / 8 / 11 / 26 | 3,608 |

Most frequent tags (key; memories, users): user (3,273, 20), date (313, 19), budget (252, 12), goal (244, 19),
concern (236, 16), preference (235, 20), project (220, 14), portfolio (188, 6), site (159, 1), tracker (156, 2),
reading (155, 6), app (151, 8), meeting (140, 16), weather (140, 3), montserrat (138, 15), strategy (135, 15),
deadline (128, 16). Examples:

```
"Craig Baker's project deadline is April 5, 2024."        user|project_deadline      key: user, project, deadline        text: + april
"The first sprint deadline is April 1, 2024."             user|first_sprint_deadline key: user, first, sprint, deadline text: + april
"Craig Baker has never deployed the app to any cloud platform."  user|deployment_platform  key: user, deployment, platform
"Craig Baker is deploying his Flask app on Render.com."   user|render_com_deployment  key: user, render, com, deployment  text: + flask
"Craig Baker's dashboard API response time is 250ms."     user|response_time         key: user, response, time      text: + dashboard, api
"The user's database query time was reduced ... 120ms"    user|response_time         key: user, response, time      text: + database, query
```

### 2. Weights

IDF w(t) = ln(N / df(t)) per user (N = the user's memories) or global (all 20 users pooled). A tag on every memory
weighs 0, a tag on one memory ln N (5.3 on average). Per-user IDF quantiles: p5 2.9, median 5.0, p95 5.6.
Generic tags get low weight per user and not globally:

| User | Tag | Share of the user's memories | IDF per user | IDF global |
| --- | --- | ---: | ---: | ---: |
| conv-2 | weather, app | 0.93 | 0.08 | 3.4, 3.3 |
| conv-3 | portfolio, site | 0.92 | 0.08 | 3.1, 3.3 |
| conv-1 | budget, tracker, project | 0.90 | 0.10 | 2.8, 3.3, 2.9 |
| conv-15 | shoe | 0.72 | 0.33 | 3.5 |
| conv-13 | reading | 0.70 | 0.35 | 3.3 |
| conv-5, 6, 13, 15 | user | 1.00 | 0.00 | 0.23 |

### 3. Scores between memories of one user

* **E, exact weighted overlap = weighted Dice**: 2 · Σ shared w / (Σ_A w + Σ_B w). Chosen over the plain
  normalised sum because it is symmetric, in [0, 1] and 1 only for identical sets; it ranks exactly as weighted
  Jaccard (J = D / (2 − D)); and it is the tau = 1 limit of S, so E and S share one scale and can be mixed. In
  TypeQL it is a shared-tag join with a grouped sum plus the two masses.
* **S, soft overlap at tau**: each tag of A is matched to its most similar tag of B (tag embeddings, tag strings
  embedded as documents; counted only at cosine ≥ tau; the same tag counts 1); A→B = Σ_t w(t) · that cosine;
  S = (A→B + B→A) / (Σ_A w + Σ_B w). S = E when nothing soft matches, and S ≥ E always (so max(E, S) = S).
  tau = 0.7, 0.8, 0.9.
* **C** = α · E + (1 − α) · S (soft matches discounted), α = 0.5, 0.75. **H** = 0.5 · tag score + 0.5 · T.
* Baselines: **K** = same slot (today's key; also the v3c "same thing?" variant key); **K+T** = same slot first,
  then text cosine (what slot timelines ranked by cosine give); **T** = cosine of the memory texts (T ≥ 0.80 is
  B0's "same thing?" check); **O** = O1 ontology keys (conv-3 pilot only, a different extraction pass).

92 configurations in all (4 variants × 2 weightings × E, 3 S, 6 C; H; baselines); every table is in
`runs/tags/report.md`.

### 4. Evaluation

**Pair recall.** BEAM 100K's 80 labelled pairs (2 knowledge-update and 2 contradiction questions per user; message
sets `original_info` / `updated_info` and `first_statement` / `second_statement`) mapped to memories with
`tam/onto/metrics.py` (a memory is on a side when it cites one of the side's messages). 79 pairs map to messages,
**75 are covered** (a memory on each side; KU 38, CR 37), 6 have one memory citing both sides. A pair's **rank**
under a score is the best rank, over every memory of either side, of a memory of the other side in its
neighbour list (all other memories of the user by score; a zero score is not a neighbour). recall@k = share of
pairs with rank ≤ k; MRR = mean 1 / rank. Denominator: all 80 pairs (uncovered = miss). Ties (frequent for E: memories
under one key have identical key tags) are broken by a fixed random order, averaged over 10 seeds. **Anchored**
(stricter, as O1's "top"): only from the question's nearest memory on each side.

**Precision proxy.** The 103 distinct judged links of Phase A (43), B0 (37) and B0.2 (23) (blind controls counted
once), each "same thing" unless judged `different-things` or `bad-extraction` (B0's calibration definition): 65
same. Per score: AUC, precision / recall at thresholds, top-1 agreement. Two caveats make this a narrow test:
90 of the 103 links share a slot (the resolver links inside a slot), so it measures **within-slot
discrimination**; and B0 / B0.2 links were only created at T ≥ 0.80, so T is range-restricted there. Phase A
(no cosine gate) is the fair subset. Because these labels cannot say how precise a neighbour **across** slots is,
a **fresh blind sample** was added: the top-1 neighbour of 40 random B1 memories under T, K+T, E (text) and H
(72 distinct pairs, shuffled, no keys or scores shown), labelled by one annotator agent as same (same attribute
of the same thing: one timeline), related (same specific thing or topic, different attribute) or unrelated.

## Results

### Pair recall (80 pairs, any mode unless stated)

| Score | r@1 | r@5 | r@10 | MRR | anchored r@1 | anchored MRR | KU r@1 / MRR | CR r@1 / MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| K: same slot (shares a slot at all: 33/80) | 0.246 | 0.396 | 0.410 | 0.312 | 0.225 | 0.282 | 0.40 / 0.49 | 0.09 / 0.13 |
| K: v3c variant (29/80) | 0.261 | 0.351 | 0.360 | 0.303 | 0.240 | 0.273 | 0.42 / 0.48 | 0.10 / 0.12 |
| K+T: slot, then cosine | 0.412 | 0.713 | 0.750 | 0.533 | 0.375 | 0.502 | 0.63 / 0.71 | 0.20 / 0.36 |
| T: text cosine | 0.350 | 0.700 | 0.775 | 0.506 | 0.287 | 0.453 | 0.55 / 0.67 | 0.15 / 0.34 |
| E key, per-user IDF | 0.392 | 0.696 | 0.762 | 0.514 | 0.369 | 0.493 | 0.52 / 0.63 | 0.27 / 0.40 |
| E key, global IDF | 0.384 | 0.688 | 0.787 | 0.515 | 0.344 | 0.485 | | |
| E phrase | 0.383 | 0.684 | 0.762 | 0.513 | 0.371 | 0.498 | | |
| **E text, per-user IDF** | **0.465** | **0.775** | 0.800 | **0.584** | 0.403 | 0.536 | 0.60 / 0.69 | 0.33 / 0.48 |
| E text, global IDF | 0.470 | 0.787 | 0.787 | 0.588 | 0.420 | 0.538 | | |
| E all | 0.446 | 0.762 | 0.812 | 0.573 | 0.396 | 0.530 | | |
| S0.7 key | 0.331 | 0.594 | 0.701 | 0.460 | 0.311 | 0.435 | | |
| S0.8 key | 0.381 | 0.708 | 0.762 | 0.508 | 0.346 | 0.479 | | |
| S0.9 key | 0.392 | 0.696 | 0.762 | 0.513 | 0.369 | 0.493 | | |
| S0.7 text | 0.383 | 0.625 | 0.725 | 0.498 | 0.345 | 0.456 | | |
| S0.8 text | 0.470 | 0.738 | **0.838** | 0.584 | 0.408 | 0.531 | 0.60 / 0.69 | 0.34 / 0.48 |
| S0.9 text | 0.465 | 0.775 | 0.800 | 0.584 | 0.403 | 0.537 | | |
| C α=0.5, tau 0.8, text | 0.440 | 0.738 | 0.812 | 0.566 | 0.390 | 0.528 | 0.58 / 0.67 | 0.31 / 0.46 |
| C α=0.75, tau 0.8, text | 0.453 | 0.762 | 0.812 | 0.578 | 0.403 | 0.538 | | |
| C α=0.5, tau 0.7, text | 0.470 | 0.762 | 0.775 | 0.577 | 0.432 | 0.546 | | |
| H: 0.5 E key + 0.5 T | 0.427 | 0.762 | 0.825 | 0.564 | 0.378 | 0.524 | | |
| **H: 0.5 E text + 0.5 T** | **0.490** | 0.762 | 0.825 | **0.600** | **0.440** | **0.549** | 0.65 / 0.72 | 0.33 / 0.48 |
| H: 0.5 S0.8 text + 0.5 T (best of grid, in-sample) | 0.515 | 0.725 | 0.812 | 0.607 | 0.453 | 0.559 | 0.70 / 0.75 | 0.33 / 0.47 |

On the 75 covered pairs (r@1 / MRR): T 0.373 / 0.539, K+T 0.440 / 0.569, E text 0.496 / 0.623, H 0.523 / 0.640.

**Paired bootstrap** over the 80 pairs (10,000 resamples; per-pair values are seed means), any mode:

| A vs B | MRR | r@1 | r@10 |
| --- | --- | --- | --- |
| E key vs T | +0.008 [−0.075, +0.089] | +0.043 [−0.064, +0.147] | −0.013 [−0.100, +0.087] |
| E text vs T | **+0.079 [+0.005, +0.152]** | **+0.115 [+0.002, +0.227]** | +0.025 [−0.062, +0.113] |
| E text vs K+T | +0.051 [−0.017, +0.120] | +0.053 [−0.045, +0.150] | +0.050 [−0.025, +0.125] |
| E text vs E key | **+0.071 [+0.008, +0.134]** | +0.072 [−0.011, +0.158] | +0.037 [−0.013, +0.087] |
| S0.8 text vs E text | −0.000 [−0.035, +0.039] | +0.005 [−0.045, +0.055] | +0.037 [+0.000, +0.087] |
| S0.7 text vs E text | **−0.086 [−0.140, −0.037]** | −0.082 [−0.158, −0.015] | −0.075 [−0.150, −0.013] |
| S0.8 key vs E key | −0.006 [−0.038, +0.026] | −0.011 [−0.050, +0.026] | +0.000 [−0.062, +0.062] |
| E text global vs per-user IDF | +0.004 [−0.029, +0.033] | +0.005 [−0.045, +0.055] | −0.013 [−0.062, +0.025] |
| E phrase vs E key | −0.000 [−0.016, +0.012] | −0.010 [−0.037, +0.007] | +0.000 [+0.000, +0.000] |
| H text vs T | **+0.094 [+0.030, +0.160]** | **+0.140 [+0.037, +0.240]** | +0.050 [−0.025, +0.125] |
| H text vs K+T | **+0.066 [+0.006, +0.129]** | +0.077 [−0.010, +0.165] | **+0.075 [+0.013, +0.138]** |
| K+T vs T | +0.028 [−0.026, +0.082] | +0.062 [−0.013, +0.138] | −0.025 [−0.087, +0.037] |

**Selection out of sample.** Choosing the tag configuration by MRR on the odd users (40 pairs) picks H (0.5 E text +
0.5 T) in both modes; on the even users (40 pairs) it scores r@1 0.405, r@10 0.775, MRR **0.534**, against T
0.325 / 0.725 / **0.456**, K+T 0.375 / 0.725 / **0.501**, E text 0.405 / 0.775 / 0.539. The grid's best on all 80
(H with S0.8, MRR 0.607) is in-sample.

**O (conv-3, 4 pairs).** In the O1 pilot (a different extraction pass) every keying, ontology or free, shares a slot
for 1 of 4 pairs and links none at "top". On B1's conv-3 memories, r@1 / r@10: T 0.50 / 0.75, K+T 0.50 / 0.75,
E key 0.60 / 0.75, E text 0.50 / 0.75, H 0.25 / 0.75. Four pairs say nothing either way; one of them
(contact-form API) has no memory on side A under any keying.

### Precision

**Judged Stage 3 links** (within-slot discrimination; 103 links, 65 same):

| Score | AUC all | AUC Phase A (43) | AUC B0 + B0.2 (60) | top-1 agreement P / R |
| --- | ---: | ---: | ---: | --- |
| K (slot) | 0.42 | 0.50 | 0.40 | 0.60 / 0.64 |
| K+T | 0.63 | 0.79 | 0.54 | 0.64 / 0.74 |
| **T** | **0.72** | **0.79** | **0.57** | **0.82** / 0.61 |
| E key | 0.53 | 0.59 | 0.46 | 0.63 / 0.66 |
| E text | 0.64 | 0.68 | 0.54 | 0.63 / 0.73 |
| S0.8 text | 0.63 | 0.68 | 0.54 | 0.66 / 0.69 |
| C 0.5 @ 0.8 text | 0.63 | 0.68 | 0.54 | 0.65 / 0.72 |
| H text | 0.68 | 0.75 | 0.55 | 0.67 / 0.72 |

At fixed thresholds on Phase A (21 of 43 same): T ≥ 0.80 keeps 15 at precision 0.87, recall 0.62 (the threshold
was calibrated on these links: in-sample); E text ≥ 0.6 keeps 21 at 0.62 / 0.62, ≥ 0.8 keeps 11 at 0.82 / 0.43;
H ≥ 0.8 keeps 9 at 1.00 / 0.43. The in-sample best-F1 thresholds keep almost everything (recall ≥ 0.98) for every
score: no tag threshold separates same from different inside a slot.

**Fresh blind sample** (top-1 neighbours of 40 random memories; out of sample; one annotator agent; 23 same, 44
related, 5 unrelated over 72 distinct pairs):

| Score | same | related | unrelated | same share [95% CI] | same or related [95% CI] |
| --- | ---: | ---: | ---: | --- | --- |
| T | 18 | 22 | 0 | 0.45 [0.31, 0.60] | 1.00 [0.91, 1.00] |
| K+T | 16 | 22 | 2 | 0.40 [0.26, 0.55] | 0.95 [0.84, 0.99] |
| E text | 14 | 22 | 4 | 0.35 [0.22, 0.51] | 0.90 [0.77, 0.96] |
| H text | 16 | 22 | 2 | 0.40 [0.26, 0.55] | 0.95 [0.84, 0.99] |

Of the four unrelated neighbours tags chose, two sit under one generic key, so their key tags are identical
(`user|stress_management_practice` for yoga classes and breathing exercises; `user|job_decision_deadline` for a
career-decision deadline and a declined bonus), one shares a place name (East Janethaven: a projector rental and
the user's home) and one an attribute (`age`: the user's and the son's).

## Examples

All from `runs/tags/examples.md` (labelled pairs, ranks are medians over seeds) and the Phase A stores (the
Stage 3 failure cases).

**The Stage 3 failures, scored** (rank of B in A's neighbour list; Phase A stores):

| A → B | K | T | E key | E text | S0.8 text | H |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| "project deadline is April 5" → "first sprint deadline is April 1" (one thing, two keys) | no link | 11 | 3 | **1** | **1** | 3 |
| "never deployed the app to any cloud platform" → "deploying his Flask app on Render.com" (contradiction, two keys) | no link | 2 | 4 | 3 | **1** | **1** |
| "dashboard API response time is 250ms" → "dashboard API ... now 300ms" (the update, same key) | same slot (4 tied) | 1 | 5 | **1** | **1** | **1** |
| "dashboard API response time is 250ms" → "homepage response time ~150ms" (different thing, same key) | same slot | 3 | 1 | 4 | 4 | 4 |
| "first sprint deadline is April 1" → "Sprint 2 deadline is 2024-04-20" (different things) | no link | 1 | 1 | 3 | 3 | 2 |

Text nouns split part of the merged `user|response_time` slot (dashboard / api), but not all: "homepage" is neither
a key word nor capitalised, so the homepage time keeps only `user, response, time` and still ranks 4th. And
numbers are not tags, so sprint 1 and sprint 2 share `sprint, deadline`.

**Labelled pairs found by tags and not by today's slots** (19 pairs at E-text rank ≤ 2 with no shared slot), e.g.:

* conv-10 CR "Have I ever completed a first draft of a screenplay?": "has never completed a first draft of any
  screenplay" ↔ "confidence score increased from 4 to 7 after completing her first draft" — E text rank 1 (shared
  `first, draft`), T rank 72 (T's top-1 is another never-claim about a *final* draft), no shared slot.
* conv-16 CR "Have I ever attended any financial workshops?": "never attended any financial workshops"
  (`user|financial_workshop_experience`) ↔ "considering a $500 workshop on investment basics"
  (`user|workshop_cost`) — E rank 1, T rank 6.
* conv-1 KU commits: "has 150 commits" (`commits_count`) ↔ "commits merged into the main branch has reached 165"
  (`commit_count`) — rank 1 under every score once plurals are singularised.
* conv-2 CR API key: "obtained her OpenWeather API key on 2024-03-10" ↔ "has never obtained an API key"
  (`api_key_obtained_date` vs `api_key_status`) — E rank 1 (0.75), T rank 3 (T prefers "using OpenWeather API
  v2.5").
* conv-8 CR cover letter: "never submitted his cover letter to Greg" ↔ "submitted his cover letter to Greg for
  review on April 10" (`cover_letter_review_status` vs `..._submission_date`) — rank 1 under tags and T.

**Missed by tags, found by text cosine**: conv-11 CR "two-factor authentication" vs "2FA" (E text rank 142, T 2:
no shared word, and the tag embeddings of `2fa` and `two`/`factor`/`authentication` are below 0.8); conv-6 KU
"7 mentees" vs "the 5 women she mentored" (`mentorship_count` vs `portfolio_integration`: no shared tag; S0.8 rank 1
through mentorship ~ mentored... only at the soft level).

**Soft matching**: helps on 3 covered pairs (the mentees above; sneaker budget conv-15 rank 31 → 7) and hurts on 9
(Flask routes conv-1 62 → 90; autocomplete bug conv-2 22 → 33; Zotero conv-7 4 → 7): a noisy 0.8 match adds weight
to many unrelated candidates at once.

**Missed by everything** (11 pairs, best rank > 10 under T, K+T, E, H): 5 are uncovered (no memory on one side:
conv-3 contact-form API, conv-8 remote days, conv-11 webinar date, conv-12 onboarding modules and Dennett), the rest
link statements with no shared thing word (conv-9 "immigration consultant session" vs a cost-of-living worry).

## The TypeDB form (`tam/tags/tags.tql`, `tam/tags/db.py`, `scripts/tags_typedb.py`)

Database `tags` on this experiment's own instance (`var/tags`, ports 39229 / 32229); the text variant with per-user
IDF; 20 users, 4,106 memories, 26,717 memory-tag ownerships, 2,427 tag concepts, 5,422 per-user tag statistics,
loaded in 8.5 s.

```
user_space (user_key @key, mem_count) ──holding── memory (mem_id @key, mem_text, mem_slot, tag @card(0..))
     │                                                     │ owns the SAME tag attribute instance as ...
     └──────────tag_use (tag_df, tag_idf)──────────── tag_concept (tag @key, tag_embedding HNSW cosine)
                                                           └──tag_similar (similarity) ── tag_concept
fun tag_mass($m: memory) -> double   # sum of the memory's per-user IDF
```

* **Tags are shared attribute instances**: every memory carrying "deadline" owns the same `tag` instance, and so
  does the `tag_concept` holding its embedding; the shared-tag join is an attribute join, no lookup table.
* **Per-user weights** live on `tag_use(space, concept)`. TypeQL has no `ln`, so the loader writes the IDF; the
  check recomputes df with a grouped count (`reduce $df = count groupby $t`: 0 mismatches over 5,422) and the IDF
  in TypeQL as n (x^(1/2n) − x^(−1/2n)), n = 1e5 (max error 7e-10 against the stored value).
* **Near-synonym edges from the vector index**: one two-stage lookup per tag concept, the query vector sent from the
  client, stage 1 the search alone so the planner takes the HNSW path (server/README.md); hits at cosine ≥ 0.8 become
  `tag_similar` edges. 2,427 lookups, **5.6 ms median** (p99 23 ms); 6,677 edges, every pair exact numpy cosine
  finds (directed recall 0.9999, the one miss found from the other side).

```
# E: weighted Dice, one pipeline. A's mass once; shared-tag join + grouped sum per neighbour; B's mass grouped; score.
given $id: string;
match $a isa memory, has mem_id == $id; let $ma = tag_mass($a);
match (space: $s, item: $a) isa holding; $a has tag $t; $c isa tag_concept, has tag $t;
      (space: $s, concept: $c) isa tag_use, has tag_idf $w;
      $b isa memory, has tag $t; (space: $s, item: $b) isa holding; not { $b is $a; };
reduce $shared = sum($w) groupby $a, $ma, $b;
match $b has tag $tb; $cb isa tag_concept, has tag $tb; (space: $s2, item: $b) isa holding;
      (space: $s2, concept: $cb) isa tag_use, has tag_idf $wb;
reduce $mb = sum($wb) groupby $a, $ma, $b, $shared;
match let $score = 2.0 * $shared / ($ma + $mb);
sort $score desc; limit 10;
match $b has mem_id $bid; select $bid, $score;
```

S uses the same frame; its numerator A→B + B→A is one sum over three disjoint kinds of terms keyed by the tag k they
weigh: k in A and B: 2 · idf(k); k in A only: idf(k) · its best edge to a tag of B; k in B only: idf(k) · its best
edge to a tag of A. One disjunction yields the rows, `reduce $best = max($v) groupby $a, $ma, $b, $k`, then k's
per-user IDF, a grouped sum, B's mass (full text in `tam/tags/db.py`).

| Query (per memory, top 10) | Equal to Python up to ties (200 seeded memories) | median | p90 | p99 | max |
| --- | ---: | ---: | ---: | ---: | ---: |
| E | **200 / 200** | **42 ms** | 52 | 62 | 63 |
| S, tau 0.8 | **200 / 200** | 124 ms | 206 | 287 | 396 |
| S, tau 0.9 | **200 / 200** | 81 ms | 102 | 114 | 149 |
| HNSW tag lookup (one tag, threshold 0.8) | 6,677 / 6,677 edges | 5.6 ms | 12.5 | 22.6 | 49 |

"Up to ties": the score lists agree within 1e-6, every memory Python scores above the 10th score is in TypeDB's
list, and every member's score matches Python's. Where the time goes (probes on 40 memories): the shared-tag join
and grouped sum alone take 10 ms; B's mass for ~200 candidates the rest. Stored masses (maintained like the IDF)
would make E ~10–15 ms; per-user IDF changes with every new memory, so masses and weights are derived data to
refresh in batches, not per Add.

**Shapes that failed or were slow on this snapshot** (worth adding to server/README.md's list):

* `{ $x is $y; ... } or { ... }` (binding a concept through `is` inside a disjunction): planner error QPL1 "no valid
  pattern ordering".
* A four-branch disjunction with `let $d = 1;` / `let $d = 2;` integer markers in the branches **panicked the
  server** (`executor/read/immediate_executor.rs:611`, "range end index 30 out of range for slice of length 16",
  in `IntersectionExecutor::may_activate_cartesian`); `ctl start` recovered it. The three-branch form above, without
  the markers, runs.
* A function returning `max` over no rows yields none, and `let $x = f(...)` then fails at runtime ("Cast failed ...
  none"); a third branch `{ $y isa memory; let $v = 0.0; }` makes it total.
* Calling a function per candidate row is not cached: `tag_mass($b)` per row cost ~0.4 ms each (94 ms for ~200
  candidates), a grouped-sum stage 33 ms; per-candidate query-local functions for S took 3.4 s.
* A stage that re-joins A's tags with B already bound from a `reduce` redoes A's expansion per candidate (~450 ms);
  computing everything from A outward in one stage and grouping afterwards is 3–4 times faster.

## In-sample caveats

* **Configuration choice** is in-sample on the 80 pairs: 92 configurations were scored on them. The grid was fixed
  before results (tau 0.7 / 0.8 / 0.9, α 0.5 / 0.75, β 0.5), but picking among them is selection; the odd/even
  split is the honest number for the chosen H (test MRR 0.534 vs T 0.456, K+T 0.501; 40 pairs each, wide).
* **Derivation tweaks seen on data**: version tokens (v5, v6) were dropped after seeing them match each other in the
  tag-similarity sample; the plural rule was fixed after the conv-1 commit-count example showed `commits` kept
  whole (an error in the stop list: "its" matched as a suffix). The fix moved E text's MRR from 0.582 to 0.584.
  The text-noun heuristic was designed before any pair result, from conv-3 memory samples.
* **The 0.80 threshold** for T is B0's calibration on Phase A's links, so T's precision there (0.87) is in-sample;
  B0 / B0.2 links exist only where T ≥ 0.80.
* **Fresh**: the blind top-1 sample (drawn after the results, seeded, one annotator agent, 40 per score, pairs
  overlapping between scores) and the dev/test split.
* **Transductive vocabulary**: the text variant picks nouns with the whole user store's key vocabulary, including
  keys of memories said later; a live system would use the vocabulary so far (slightly fewer text tags early on).
* **The precision table's global IDF** (rows `*/global` in `runs/tags/report.md`) is pooled over the judged stores
  only (the same 3 conversations extracted 3–4 ways), not over the 20 B1 users as in the pair-recall table.
* **TypeDB parity** covers E, S0.8 and S0.9 on 200 seeded memories of the text variant; S0.7 needs edges below 0.8,
  which were not built.
* A review pass (separate agent) re-derived S by brute force, checked the ranking, tie, anchored and seed-averaging
  code, the judged-link mapping (43 + 37 + 23 distinct after controls), the absence of label or question leakage in
  the scores, and the algebra of the three-branch TypeQL S: no bug that changes a number.

## Recommendation

**Is a real tag-extraction step worth it?** Not as a dedicated re-extraction now. What helped here was not the
idea of soft-matching tags but **more thing words per memory**: key words alone tie text cosine, key words plus a
crude noun pick from the text beat it by ~0.08 MRR and ~0.12 recall@1, and soft matching between tags added
nothing. An extractor asked for 3–6 tags per statement would fix exactly the cases the heuristic misses: a thing
named in lowercase (homepage), the same thing named two ways (2FA / two-factor authentication), and the specific
thing behind a generic key (homepage vs dashboard API vs DB query; sprint 1 vs sprint 2, which pseudo-tags merge
because numbers are dropped). That is plausibly another +0.05–0.10 recall@1, but the precision of a top-1
neighbour stays where text cosine is (35–45% same thing), so it would not make tags safe for supersession, and 80
pairs cannot resolve a gain of that size (intervals are ±0.07 MRR). A clean test costs a full 20-user pass (B1's
extraction took 5.3 h; a `tags` list adds roughly 15–30 completion tokens per statement, some +20–35% of B1's 583
completion tokens per call, and output is the slow part on the Mac). So: **add a `tags` field to the next
extraction pass that runs for another reason** (the O1 full run, a prompt revision) and compare against these
pseudo-tag numbers (`scripts/tags_eval.py --stores <dir>` scores any directory of store dumps; the pre-registered bar would be recall@1 ≥ 0.55 and MRR ≥ 0.65 on the 80 pairs for H, and a blind top-1
same share above T's 0.45). Ask for tags that name things and attributes (`dashboard api`, `response time`), keep
numbers inside thing names (`sprint 1`), and reuse the user's existing tags shown in KNOWN FACTS, the same way keys
are reused now.

**How tags should feed timelines and grouping (not supersession):**

1. **Group, do not link.** Use H = 0.5 · E(key + text nouns, per-user IDF) + 0.5 · T to collect related memories;
   never let a tag match supersede, close or mark a conflict (top-1 same share 35–40%; tags cannot tell sprint 1
   from sprint 2 or the user's age from the son's).
2. **Timeline lines from neighbourhoods, not from slots.** For each memory Search ranks for a question, add its
   top 2–3 tag neighbours above a floor (H ≥ ~0.6; tune on a fresh sample, not on these labels) and render them as
   one date-ordered line, labelled by the shared tags rather than by one key ("sprint, deadline: April 1 (said
   2024-03-15) → April 5 (said 2024-04-05, latest)"). This is what lets "project deadline April 5" and "first
   sprint deadline April 1" meet, and "never deployed" sit next to "deploying on Render.com", which v3c's slot
   timelines could not do.
3. **Keep the reader's job explicit**: the line shows both values with dates; the reader picks the latest or says
   the user said both. B1 showed related lines raise abstention errors (−10 points), so cap the group size, keep
   only neighbours above the floor, and track abstention when this replaces v3c's slot lines.
4. **In TypeDB**: compute neighbours at Add time (E as above, ~40 ms per new memory) or batch, and store them as a
   `related` relation with the score, instead of joining at Search; recompute the per-user IDF and masses in
   batches. Skip the soft edges unless real extracted tags show synonym drift; with pseudo-tags they only add noise.
