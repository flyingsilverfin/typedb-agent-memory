# E0: a frozen extraction benchmark (2026-11-02)

E0 turns every blind label of Stage 3, T1, N1, N2 and the O1 pilot into label sets that **transfer to a new
extractor**: they are attached to dataset message ids (and question ids), not to the memories one extraction
happened to write. A scorer reads any store that follows the store contract and reports the same numbers for
every extractor; a fixed blind protocol gives every extractor the same fresh precision check. No chat-model call,
no paid API: the cached local embedder only.

```
.venv/bin/python -m pytest tests/test_bench.py -q                                    # 14 tests, no model
.venv/bin/python scripts/bench_labels.py                                             # bench/extraction/*.json (5 s)
.venv/bin/python scripts/bench_score.py --stores runs/typed/b1/sample --name b1 --offline      # 11 s
.venv/bin/python scripts/bench_score.py --stores runs/typed/p2/stores --name p2 --offline      # 35 s
.venv/bin/python scripts/bench_score.py report b1 p2-beam p2                          # runs/bench/baselines.md
.venv/bin/python scripts/bench_blind.py make --stores <dir> --name <n>   # then two annotators, then: score --name <n>
```

| Piece | What it does |
| --- | --- |
| `tam/bench/stores.py` | The store contract, the named store sets the labels cite, dataset messages (role, Add) in one scan |
| `tam/bench/labels.py` | Converters from every label file on disk to the four transferable sets |
| `tam/bench/score.py` | The metrics (below) for any store directory |
| `tam/bench/speech.py` | Measuring heuristics: speech act of a message, numbered names, assistant-only tokens |
| `tam/bench/protocol.py` | The blind protocol: frozen users, stratified seeded sample, controls, rendering, stricter-of-two scorer |
| `bench/extraction/` | `relation_pairs.json`, `same_thing.json`, `speech_acts.json`, `attribution.json`, `manifest.json` (counts, sha256), `protocol.json`, `rubric.md`, `annotator_prompt.md`. Ids, labels and provenance only: no dataset or memory text (a test checks the keys) |
| `runs/bench/<name>/` | `scores.json` per store; `blind/` (review file with dataset text, key, labels); `baselines.md` |

## The store contract

A directory with `<user>/store.json` per user (`beam_100k_conv-1`, `longmemeval_s_q004`): `memories` with `mid`,
`text`, `evidence` (dataset message ids), `slot` (or `key`; `subject|attribute`), optional `subject`, `subjects`,
`tags`, `kind`, `value`, `card`; optional `retractions`; optional `extractions.jsonl` (one row per Add:
`prompt_tokens`, `completion_tokens`, `seconds`) for cost. Stage 3's TypedStore dumps already have this shape; an
E1 extractor with a subject registry writes `subject` and `slot = subject|attribute`, and intents or document
sources as other `kind`s.

## Label sets: sources, counts, what transfers

| Set | Items | From | Transfers as |
| --- | ---: | --- | --- |
| (a) relation pairs | **150**: BEAM 100K 40 knowledge-update + 40 contradiction; LongMemEval-S 70 knowledge-update | BEAM `source_chat_ids`; LongMemEval-S has_answer turns, earlier evidence session vs later (N1's definition) | message sets per side + question id; fully transferable (dataset labels). One BEAM pair (conv-12 KU 0) has no message on side B, so it is always a miss, as in T1 / P2 |
| (b) same thing | **748** message pairs: same 295, different 202, related 239, disputed 12 (1,177 of 1,388 judgments kept, 10 sources; 616 BEAM, 132 LongMemEval) | Stage 3 Phase A / B0 / B0.2 links (119), T1 blind top-1 (56), N1 blind_v2 / v3 top-1 (442, two annotators), N1 gaps (75), N2 rounds 1–2 same-slot pairs (427, two annotators on overlaps), O1 pilot (58) | (user-evidence messages of side A, of side B, verdict) + every judgment's provenance (store set, memory ids = anchors, raw label, annotator); 282 pairs judged more than once, 263 unanimous; of 228 pairs with two annotators, 214 agree |
| (c) speech acts | **75** user messages: 13 non-assertion (5 question, 3 request, 6 request-or-question, 1 pasted transcript), 60 assertion, 2 mixed | 265 memory judgments (Phase A 50, B0 70, B0.2 65, P2 2 × 40) on 180 memories: request-as-fact or pasted-transcript → non-assertion; correct and not trivial → assertion | message id + label + the anchors (the request-as-fact memory, or the correct one) |
| (d) attribution | **9** memories | memories tagged assistant-attributed | evidence, the Adds' message ids (window), the anchor |
| (e) protocol | 12 frozen users × 5 + 10 controls | `bench/extraction/protocol.json`, `rubric.md`, `annotator_prompt.md` | the same check for any extractor |

**Dropped as ambiguous** (b): 188 judgments whose two memories cite a common user message (one message stating two
facts: a message pair cannot carry that verdict), 23 N2 "unclear" or Stage 3 "bad-extraction" (one side is itself
wrong); no memory was missing from its store. (c): 1 request-as-fact memory citing two user messages. Verdict
mapping: same = Stage 3 links not judged different-things, N2 update / restatement / contradiction, T1 / N1 / O1
"same", gaps same-words / different-words / inference; different = different-things, N2 different, unrelated, O1
different, gaps not-same; related = T1 / N1 related, N2 addition (both hold: another trip, another order). A tie
between same and not-same is "disputed" and left out of the scores.

**How transfer works.** Pair recall needs only messages: a new memory is on a side when it cites one of the side's
messages. The judged memory pairs (b, c, d) are about specific facts in messages that often hold several, so each
label keeps its **anchors**; the scorer reads the anchor memory's text from the local store (runs/typed, runs/onto,
never committed) and aligns the new store's memories citing each side with the anchor by text cosine. "Same slot"
is then a property of the two aligned memories. A memory in no store set is never needed: everything resolves
through (store set, user, memory id).

**What does not transfer**: the link verdicts themselves (a supersession right or wrong) say nothing about another
extractor's links, only about which facts are the same thing, which is what (b) keeps; N1's tag-pair labels
(`runs/lex/tagpairs_*`: tag vs tag, no messages) and O1's property-fit labels (ontology properties) are left out;
the N1 gaps' "same words / not same as extracted" are kept only as same / different verdicts.

## Metrics (`tam/bench/score.py`)

* **Pair recall@1/5/10 and MRR** on (a), T1's method exactly (`tam/tags/evaluate.py`, any side, ties averaged over 10
  seeded orders, all pairs in the denominator) under K = same slot, T = text cosine, K+T, H/pseudo = 0.5 E(T1's
  derived tags: key words + text nouns, per-user IDF) + 0.5 T, and H/own = the same with the extractor's own `tags`.
  H/pseudo is the extractor-independent score (no tags needed); H/own measures a tags field.
* **Slot agreement** with (b): precision of "same slot" for "same thing" (not-same = different + related), recall,
  and "different kept apart" (the share of not-same pairs the extractor keeps in different slots: **slot purity**).
  Also on same vs different only, the loose "any memory of each side shares a slot", and per label source.
* **Request-as-fact reproduced**: share of (c)'s non-assertion messages where the store has a memory citing the
  message within cosine 0.80 of a request-as-fact anchor. **Assertion kept**: the same for the correct anchors (a
  gate must not lose them). Store-wide proxy: memories whose user evidence the heuristic calls non-assertion only.
* **Attribution reproduced** on (d) (a memory citing the item's Adds within 0.80 of the anchor); store-wide:
  memories citing an assistant message, and memories with a number or capitalised name that no cited user message
  holds but an assistant message of the same Adds does.
* **Numbers dropped**: memories about a numbered thing (user evidence names "sprint 1", "the second phase", "Q3",
  and the noun is in the memory) whose subject, slot and tags drop the number; and whose text drops it too.
* **Volume and cost**: memories per Add and per user, slots per user, calls, prompt / completion tokens per call.

## Baselines (`runs/bench/baselines.md`)

B1 = local qwen3-30b, prompt v3 (runs/typed/b1/sample, 20 BEAM 100K users); P2 = gpt-4o-mini, prompt v4
(runs/typed/p2/stores, the same 20 BEAM users + 128 LongMemEval-S users; "P2 BEAM" = its 20 BEAM users).

**The pair numbers reproduce the published ones exactly**: B1 T 0.350 / 0.506, K 0.246 / 0.312, K+T 0.412 / 0.533,
E text 0.465 / 0.584, **H 0.490 / 0.600** (T1); P2 K 0.287 / 0.332, T 0.350 / 0.482, K+T 0.367 / 0.495, **H real
tags 0.388 / 0.518**, H pseudo 0.417 / 0.543 (P2); LongMemEval-S on P2 T 0.686 / 0.717, **H 0.700 / 0.732** (N1)
(r@1 / MRR). Calls and tokens match STAGE3.md (1,033 and 1,031 BEAM calls; 8,920 P2 calls).

| Metric | B1 (local, v3) | P2 BEAM (gpt-4o-mini, v4) | P2 all (148 users) |
| --- | ---: | ---: | ---: |
| BEAM pairs covered (of 80) | 75 | 77 | 77 |
| BEAM K/slot r@1 / MRR | 0.246 / 0.312 | 0.287 / 0.332 | same |
| BEAM T r@1 / MRR | 0.350 / 0.506 | 0.350 / 0.482 | same |
| **BEAM H/pseudo r@1 / r@5 / r@10 / MRR** | **0.490** / 0.762 / 0.825 / **0.600** | **0.417** / 0.700 / 0.762 / **0.543** | same |
| BEAM H/own (model tags) r@1 / MRR | – | 0.388 / 0.518 | same |
| BEAM H/pseudo KU r@1 / CR r@1; odd / even users MRR | 0.65 / 0.33; 0.666 / 0.534 | 0.55 / 0.285; 0.580 / 0.506 | same |
| LongMemEval-S pairs covered (of 70); H/pseudo r@1 / MRR; H/own | – | – | 59; 0.700 / 0.734; 0.700 / 0.732 |
| Slot agreement, all labels: precision / recall / **different kept apart** (n) | 0.430 / 0.514 / 0.517 (587) | 0.529 / 0.414 / 0.728 (563) | 0.518 / 0.502 / 0.670 (693) |
| ... labels not drawn from B1's store (n) | 0.578 / 0.226 / 0.862 (253) | 0.466 / 0.454 / 0.587 (269) | 0.478 / 0.593 / 0.534 (399) |
| ... labels not drawn from P2's store (n) | 0.402 / 0.615 / 0.382 (399) | 0.630 / 0.299 / 0.868 (359) | 0.630 / 0.297 / 0.868 (360) |
| ... labels from neither (Stage 3 + O1, conv-1 / conv-3 / q368) (n) | 0.737 / 0.264 / 0.868 (91) | 0.684 / 0.241 / 0.838 (91) | 0.684 / 0.236 / 0.838 (92) |
| Request-as-fact reproduced (labelled messages of these users) | 3 / 4 | 4 / 4 | 6 / 13 (46%, CI 23–71) |
| Assertion kept | 44 / 47 (94%) | 44 / 47 (94%) | 53 / 60 (88%) |
| Memories whose user evidence is non-assertion only (heuristic) | 7% | 6% | 5% |
| Attribution errors reproduced | 2 / 3 | 2 / 3 | 3 / 9 |
| Memories citing an assistant message; with assistant-only tokens | 0%; 6.6% | 0%; 6.8% | 0%; 4.6% |
| **Numbers dropped** from subject / slot / tags (from the text too) | **70%** (23/33; 12%) | **86%** (19/22; 14%) | **86%** (100/116; 24%) |
| Memories per Add; per user; slots per user | 3.8; 205; 129 | 2.74; 148; 109 | 2.41; 158; 138 |
| Calls; prompt / completion tokens per call | 1,033; 5,554 / 605 | 1,031; 6,210 / 348 | 8,920; 6,327 / 321 |

Reading. The two extractions trade places on slot agreement depending on whose labels are used: every source
except Stage 3 / O1 drew its pairs **from one store by that store's own structure** (N2: consecutive memories of
one slot; T1 / N1: a score's top-1 neighbour), so on its own labels a store looks like it merges too much (N2's
pairs are all same-slot there) and on the other's like it splits. The fair comparisons are therefore on a common
subset: a new extractor X is compared with B1 on "not drawn from B1's store" (both scored on it) and with P2 on "not
drawn from P2's store". On the 91 labels from neither, both baselines keep different things apart 84–87% of the
time but put only a quarter of the same-thing pairs in one slot (recall 0.24–0.26): **the slots split one thing far
more than they merge two**. Both models drop the number from the identity of 70–86% of memories about a numbered
thing (`project|sprint_schedule` for sprint 1), while the text keeps it 76–88% of the time.

**The fresh blind check (e)** for B1 and P2 was made (`runs/bench/b1/blind/`, 40 items: B1 has no LongMemEval
users; `runs/bench/p2/blind/`, 70 items) but not labelled in E0; the earlier blind rounds stand as the baseline:
P2 17% wrong (stricter of two, n = 30), B0.2's local extractor 14% (n = 50).

## Targets for E1 / E2 (from NEXT_PLAN.md, in this benchmark's terms)

| Bar | Measure here | Baseline |
| --- | --- | --- |
| **wrong memories ≤ 10%** (E1) | `bench_blind.py` on the new store: 60 memories of the 12 frozen users + 10 controls, two annotators, stricter label; Wilson interval reported | P2 17%, B0.2 local 14% (earlier protocol, n = 30 / 50) |
| **pair r@1 ≥ 0.55** (E2; T1's bar also MRR ≥ 0.65) | BEAM 80 pairs, H/pseudo (and H/own if tags); LongMemEval-S 70 reported beside | B1 0.490 / 0.600; P2 0.417 / 0.543 (own tags 0.388 / 0.518) |
| **slot purity up** (E1) | "different kept apart" and same-slot precision on the common subset with the baseline (`same_vs_not_excl_b1` / `_excl_p2`), at no lower recall | B1 0.862 / 0.578 at recall 0.226 (excl. B1); P2 0.868 / 0.630 at recall 0.297 (excl. P2) |
| **update precision ≥ 60%** (E2) | not a store property: needs the typed-comparison links judged blind, N2's rubric (update / restatement / addition / contradiction / different / unclear) on a stratified sample of the new links; the speech-act and number metrics above are its leading indicators | N2: 32–51% (v1 / v2 pooled), current rule 16–18% |
| speech-act gate (E1, supporting) | request-as-fact reproduced → 0 of 13 with assertion kept ≥ 88% | P2 6 / 13, 53 / 60 |
| numbers kept in names (E1, supporting) | numbers dropped from identity well below 70% | B1 70%, P2 86% |

## Caveats

* **Small sets**: (c) has 13 non-assertion messages (only 4 on BEAM users) and (d) 9 attribution items, all from
  the three Stage 3 users and P2's blind sample; their rates have intervals of ±25–40 points. They are regression
  checks ("does the new extractor still store these?"), not estimates. A fresh blind round (e) with the
  `request-as-fact`, `pasted-as-fact` and `assistant-attributed` tags is what grows them.
* **The speech-act heuristic is weak**: on the 75 labelled messages it calls 3 of 13 non-assertion messages
  non-assertion and 6 of 60 assertion messages "pasted" (long BEAM messages with "Name:" lines); BEAM messages
  usually wrap facts in a request ("I'm working on X with a deadline of May 1, can you help ...?"), so the store-wide
  5–7% is a floor-ish proxy, not a measurement of the gate. E1's gate must be checked on (c) and the blind round.
* **Selection bias in (b)**, explained above; the per-source and per-store subsets are in each `scores.json`. The
  anchors make alignment exact on the store a label came from (median alignment cosine 0.97–1.0); on a new store
  the alignment cosine is reported (`align_cosine_median`, and the subset aligned at ≥ 0.80).
* **Annotators** are Claude agents throughout (two on N1, N2, P2; one elsewhere); their agreement is the only
  check. Stage 3's B0.2 annotators were measurably stricter than B0's (the controls), which is why the protocol
  carries 10 controls with agreed labels.
* **LongMemEval-S pairs** are N1's construction (has_answer turns by session time), not a dataset field; text cosine
  already finds most of them (the evidence sessions are the only ones on their topic).
* The BEAM pairs and the odd users were read while writing earlier rules (T1, N1, N2): pair recall is not fresh
  for the baselines; for a new extractor it is as fresh as the extractor's prompt is (do not tune prompts on them;
  use the odd users for tuning and report the even ones).
