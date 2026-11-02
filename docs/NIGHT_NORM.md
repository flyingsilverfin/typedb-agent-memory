# N2 (overnight): typed, normalised values to tell "changed" from "restated"

*(2026-11-01/02 overnight; all numbers from `runs/norm/`; no paid API, no chat-model call)*

Stage 3 found that code-decided supersession is right only 22–28% of the time (docs/STAGE3.md), because code
could not tell a value that **changed** (deadline April 1 → April 5; 150 → 165 commits; Chicago → the suburbs)
from the same value **restated or refined** (Python 3.11 / 3.11.2; 1.4 s / 1400 ms; 180KB twice; "Marshmallow" /
"Marshmallow 3.19.0"; "semantic HTML5" then "WCAG 2.1 AA"), nor detect contradictions. N2 asks whether storing
each memory's value as **normalised, typed facets** (numbers with units, versions, dates with precision, item
sets, canonical strings, polarity) in TypeDB lets deterministic code classify the relation between two memories
of one slot reliably.

## Answer

**Typed values fix restatement; they do not fix supersession.**

* On two fresh, blind, stratified samples of same-slot pairs (240 + 180 pairs, agent annotators, excluding the
  three users whose judged links the rules were written from), the classifier removes 80–98% of the restatements and 79–100% of the "both
  still hold" additions that the current rule turns into supersessions.
* But its "update" is right only **32% (local extraction) / 37% (gpt-4o-mini extraction)** of the time (v1,
  both rounds pooled; it keeps 81% / 75% of the real updates), against **18% / 16%** for the current rule (every
  different value supersedes). A second version (v2: dates are occurrences unless the sentence says the date
  moved; a target and a measured number are different attributes; strings need a strong change word), written
  after round 1 and tested on round 2, reaches **40% / 50%** there (43% / 51% pooled), keeping about two thirds of
  the real updates.
* What is left is not a value problem: **different things in one slot** (two budgets, two museums, two triangles,
  an essay and a conference paper, a car budget and a savings target) are 34–39% of v2's updates. A typed
  comparison of two values of the same type cannot see that they belong to different things.
* In-sample, on the Stage 3 judged links the rules were written from, the classifier looks far better (60%
  precision, 95% recall, 0 of 24 restatements called updates, 18 / 18 right on same-thing pairs). The gap between
  that and the fresh numbers is the gap between "two memories of the same thing" and "two memories of one slot".
* The TypeQL version reproduces the Python classifier exactly (1,324 / 1,324 pairs, label and rule id, for v1
  and for v2) at 0.10–0.12 s per pair in batch and 2.3 s per pair one at a time (505–517 queries).
* Replaying B0.2 with the classifier deciding supersession: of v3a's 6 harmful wrong supersessions 3 remain with
  v1 and 2 with v2; of its 5 right ones 4 remain with either. Supersessions per store set drop by 44–72%.

## What was built

```
.venv/bin/python -m pytest tests/test_norm.py -q                 # 29 unit tests (the Stage 3 error examples, v2 rules)
.venv/bin/python scripts/norm_eval.py [v2]                       # (a) judged links, (b) BEAM pairs -> runs/norm/eval*.json
.venv/bin/python scripts/norm_blind.py make|score|make2|score2   # (c) blind rounds 1 and 2
export TAM_VAR_DIR=$PWD/var/norm TAM_TYPEDB_HTTP=http://127.0.0.1:39429 TAM_TYPEDB_GRPC=127.0.0.1:32429
.venv/bin/python -m server.ctl start
.venv/bin/python scripts/norm_typedb.py [--version v2]           # TypeDB load, TypeQL classification, parity, latency
.venv/bin/python scripts/norm_sim.py --set b02|b1|p2 [--version v2]   # resolver replay with the classifier deciding
```

| Piece | What it does |
| --- | --- |
| `tam/norm/values.py` | The normaliser: a memory's value (and, for a bare value, its sentence and key) as typed atoms; polarity; residual tokens; items; cues |
| `tam/norm/relate.py` | The relation classifier: rules in precedence order, each result with a rule id; `version="v1"` (default, frozen for round 1) or `"v2"` |
| `tam/norm/norm.tql`, `tam/norm/db.py` | The TypeDB schema (memories, typed atoms, candidates) and the classifier as pre-registered TypeQL queries |
| `tam/norm/sim.py` | `ClassifiedStore`: Stage 3's resolver (v3a) where every supersession, conflict and history link first asks the classifier |
| `tam/norm/data.py` | Pair sets: judged links, BEAM labelled pairs, same-slot pairs |
| `runs/norm/` | `eval.json`, `eval_v2.json`, `blind/` and `blind2/` (pairs, key with the classifier's sha256 at freeze, labels, score), `typedb*.json`, `sim/` |

No chat model was called; embeddings came only from the cache (0 misses in every replay). No package was added
(units, dates and versions are parsed by ~1,000 lines of plain Python; pint and dateparser were not needed).

## The normaliser (`tam/norm/values.py`)

A value becomes a list of **atoms**:

| Atom | Parsed from | Stored as | Examples |
| --- | --- | --- | --- |
| quantity | number + unit, currency, %, counted noun, ratio, range, 2-D size; a bare number takes the unit of the same number in the sentence, else the key's suffix (`_ms`, `_kb`, `_count`) | [lo, hi] in a base unit (s, byte, m, kg, usd, %, `count:<noun>`, rates as `/day`), comparator (= ~ < >), the resolution of the written number; v2: modality (target / measured) from the cue word before it | "1.4 s" = "1400 ms"; "under 200KB" = (<, 200000 byte); "165 commits" = 165 `count:commit`; "5-7 months"; "4 out of 5" |
| version | `v5.3.0`, `version 2`, dotted numbers after a name; a bare version takes its name from the sentence ("Marshmallow 3.19.0") or the key (`python_version`) | name, components, prefix closure | "Bootstrap v5.3.0" = (bootstrap, 5.3.0) |
| date | ISO dates and date-times, month-name dates with or without a year (the year it was said), month-year, years after "in / since / by", ranges | minute interval at its precision (minute, day, month, year); role start / end | "April 5, 2024" = "2024-04-05" |
| clock | "3 PM", "16:30" | minute of the day | |
| status / bool | a lifecycle word leading a short value; yes / no | planned / in_progress / done / blocked / cancelled; true / false | "completed" = done |

Besides the atoms: **polarity** (pos; neg = a current negation: "no longer", "not X", value "no"; never = a
whole-past claim: value "never", tense ever, or "has never &lt;verb&gt;" with the value after it), **residual
tokens** (content words left after the atoms, case-folded, light-stemmed, no stopwords), **items** (split at
commas, "and", "&", ";"), **transitions** ("from X to Y", "up from X", "initially X ... now Y" mark X as the
old value), numbered-sequence mentions ("sprint 2", "the first sprint", "Q3"), and cues in the sentence (change,
"another", v2: date moved, strong change). All vocabularies are general English; nothing comes from a dataset.

## The relation classifier (`tam/norm/relate.py`)

A is the memory said first. The first rule that applies decides:

| Rule | Condition | Label |
| --- | --- | --- |
| E1 | both name the same sequence noun with disjoint numbers (sprint 1 / sprint 2) | unrelated |
| P1 | A positive, B a never-claim | contradiction |
| P2 / P2b | A a never-claim, B positive (P2b: B carries its own date before A was said) | update / contradiction |
| P3 / P4 | a current negation of the other's value (same predicate) | update |
| P5 | both negative | identical / equivalent |
| D-stale | in the first differing atom pair, B repeats the value A says it changed *from* | unknown |
| D-from | B's own sentence says it changed from a value that is not A's | unrelated |
| D-role | a start date against an end date or deadline | unrelated |
| D-event, D-another | two events; B says "another / an additional / a second" | addition |
| *v2* D-mod | a target number against a measured one ("trying to establish a 10:30 bedtime" / "has been going to bed at 11:30") | unrelated |
| *v2* D-occurrence | two different dates or times and B's sentence does not say the date moved (moved, rescheduled, postponed, extended, new, changed ...) | addition |
| D-&lt;kind&gt; | an aligned pair of atoms differs (quantity, version, date, clock, status, bool) | **update** |
| B1 | the only pairs are a limit against a measurement ("under 200KB" / "45KB") | unrelated |
| A-* | every aligned pair agrees: B adds detail / drops it / both / neither | refinement / generalisation / addition / identical, equivalent |
| N-&lt;kind&gt; | atoms of one kind that cannot align (version names differ, dimensions differ) | unrelated |
| V-drop / V-add | a version's name is the other value ("Marshmallow 3.19.0" / "Marshmallow") | generalisation / refinement |
| T | no pair: a value against the other memory's sentence atoms (the same rules, "-text") | as above, else unknown |
| S1–S6 | strings: equal tokens or items; superset; subset; B names A's value after "from / instead of" (S-old); overlap; a change cue in B (S-cue; v2: only a strong one: moved, switched, replaced, instead, no longer); many-valued; none | identical, refinement, generalisation, update, addition, unknown |

Atoms are aligned one-to-one by kind (versions by name, quantities by dimension, bare numbers and counted nouns
pairing with each other); when several aligned pairs differ, the first one decides (so in v2 a changed date ahead
of a changed number makes the pair an addition). Per pair: EQ, EQV (equal after conversion), FINER (a longer version, a finer date, a
more precise number within the other's rounding, an exact value for an approximate one, a range inside a range),
COARSER, DIFF, BOUND. Polarity is order-aware as the brief asks.

## In TypeDB (`tam/norm/norm.tql`, `tam/norm/db.py`)

Memories own their facets as typed attributes (`polarity`, `canon`, token sets as multi-valued string attributes,
cues as booleans, `said_min`, `event_hi`). Each atom is an entity with `a_lo` / `a_hi` (double, base unit),
`a_dim`, `a_cmp`, `a_step`, `a_num`, `a_mod`; versions own `v_key` and their **prefix closure** `v_prefix`
("3.11.2" owns "3", "3.11", "3.11.2", so "is a prefix of" is an equality); dates own a minute interval, precision
and role. A `candidate (earlier, later)` relation collects the classification, all in TypeQL:

1. `samev` (two atoms hold the same value: relative-tolerance equality with `abs` / `max`) for the "from" rules;
2. `pairable` atom pairs per comparison stage (value–value; A's sentence–B's value; A's value–B's sentence);
3. `aligned`: relate.align's greedy one-to-one alignment as iterated inserts (the i-th atom of A takes the
   lowest-ordinal free atom of B; strict pass, then loose);
4. the `outcome` of each aligned pair (31 ordered queries: tolerances, rounding, approximation, containment,
   prefix closure);
5. per-candidate `feat`ures, the string comparison, each stage's result, then the final label by precedence.

Each step is an ordered list of `match …; not { already decided }; insert …` queries (TypeQL has no if/else; a
computed `let` inside a disjunction branch is avoided, as server/README.md warns; attributes of different types
are compared by value, not joined).

| | v1 | v2 |
| --- | --- | --- |
| candidates (judged links, BEAM pairs on both store sets with both pair selections, every same-slot pair) | 1,324 (2,265 memories) | same |
| **parity with Python: label / label and rule id** | **1,324 / 1,324** | **1,324 / 1,324** |
| single-candidate runs (the queries restricted to one `cand_id`), parity | 40 / 40 | 40 / 40 |
| queries | 505 | 517 |
| classify all 1,324 in one write transaction | 137 s (0.10 s per pair) | 158 s (0.12 s per pair) |
| classify one pair (one write transaction), median / p90 of 40 | 2.3 s / 2.9 s | 2.3 s / 3.3 s |
| Python classify per pair (facets precomputed) | 14 µs | 17 µs |

The schema holds what Stage 3 lacked (typed values with units and precision), and TypeQL can make every
comparison the classifier needs. As an online decision procedure it is slow in this form: ~500 round trips per
pair, with the per-candidate feature queries taking 70% of the batch time. A per-Add batch is not a fix as
written: restricting the queries to a few candidates by a disjunction of their keys (`{ $ci == "c1"; } or …`)
made the planner far worse (v2, median of 3: 21 s for 1 candidate, 33 s for 5, 65 s for 20, against 2.3 s with a
single key literal and 0.12 s per pair for all 1,324; `runs/norm/typedb_batch_latency.json`). A pending-flag
attribute on the new candidates, or a few schema functions once the server caches function results per row
(server/README.md), would be the next things to try.

## Evaluation

### (a) The Stage 3 judged links (in-sample: these are the examples the rules were written from)

The resolvers' supersessions judged right or wrong in Phase A, B0 and B0.2; the current rule called all of them
updates. Pairs in the order said.

| Source | Links | Right | Current rule precision | v1 says update (right) | v1 precision / recall | v2 says update (right) | v2 precision / recall | Restatements called update (v1, v2) |
| --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| Phase A (v1 stores) | 41 | 9 | 22% | 14 (9) | 64% / 9 of 9 | 10 (7) | 70% / 7 of 9 | 0, 0 of 11 |
| B0 (v2) | 18 | 5 | 28% | 7 (5) | 71% / 5 of 5 | 5 (4) | 80% / 4 of 5 | 0, 0 of 7 |
| B0.2 (v3a, v3b) | 18 | 5 | 28% | 9 (4) | 44% / 4 of 5 | 8 (4) | 50% / 4 of 5 | 0, 0 of 6 |
| **all** | **77** | **19** | **25%** | **30 (18)** | **60% / 95%** | **23 (15)** | **65% / 79%** | **0, 0 of 24** |

On the 43 links whose sides are the same thing (not judged "different things" or "bad extraction") every
"update" is right in both versions. One pair is judged twice with opposite verdicts: the April 2 → April 15 peer
review is a right update in Phase A and "different things" in B0 and B0.2 (it is also one of v3a's six harmful
links below), so it counts as a lost update for v2 here and as a removed harmful link there. The one update v1 misses is Werkzeug.security → bcrypt ("is currently using
bcrypt": two strings and no change word); v2 also misses the new April 5 sprint deadline where its sentence has
no change word (Phase A, B0) and the April 2 → April 15 peer review (two dates, nothing says it moved). Conflicts (21 judged): the 7 right ones
are all contradictions; 5 of the wrong ones are "never, then did it" pairs, now updates (as B0's annotators read
them); 5 wrong ones stay contradictions (different things, a never-claim against a merely related statement).
Extensions: 3 of 4 right ones are refinements.

### (b) BEAM 100K's labelled pairs

80 pairs (40 knowledge_update, 40 contradiction) on each store set, mapped to memories by the messages they cite.
"question": the memory of each side nearest to the question; "any": some pair of a memory of each side (an upper
bound on what the classifier could find). v1 unless marked.

| Store set | KU → update or addition (question) | KU strictly update (v1 / v2) | KU, any pair | CR → contradiction (question) | CR, any pair |
| --- | --- | --- | --- | --- | --- |
| local (qwen3-30b, B1) | 27 / 40 (odd 13, even 14; 37 have both sides) | 27 / 22 | 32 / 37 | 20 / 40 (odd 10, even 10) | 26 / 37 |
| P2 (gpt-4o-mini) | 25 / 40 (odd 13, even 12; 35 have both sides) | 23 / 22 | 29 / 35 | 30 / 40 (odd 17, even 13) | 33 / 38 |

Most misses are the pair, not the rule: the question's nearest memories on the two sides are often other facts of
the same message (`unknown, T`: a date against a count), or a side was never extracted. Where both sides are the
facts asked about, KU pairs are `D-quantity` / `D-date` updates (150 → 165 commits, $600 → $650, April 1 → April
5, 87% → 90%). Contradictions are found when the extractor wrote the never-claim (P1); 2–3 pairs per set come out
as updates because the never-claim was said *before* the positive statement (the brief's order rule; BEAM counts
them as contradictions). The P2 extractor writes never-claims explicitly, hence 30 / 40. (Odd users' rows were
read while writing rules, and a dump of all 80 P2 pairs once early on: not fresh.)

### (c) Blind samples of same-slot pairs (fresh)

Consecutive memories of one slot variant (what v3a's resolver compares) on both store sets, values differing (so
the current rule supersedes every one), excluding the three users of the judged links. The annotators (Claude
subagents, two per round) saw the two sentences, when they were said and an excerpt of each cited user message,
nothing else, under a strict rubric (update / restatement / addition / contradiction / different / unclear). The
classifier was frozen (sha256 in each `key.json`) before each sample was drawn.

* **Round 1** (`runs/norm/blind/`): strata U (v1 says update) and N, 60 each per store set, 240 pairs; 40 shared:
  same label 33 / 40 (κ 0.77), same update decision 36 / 40.
* **Round 2** (`runs/norm/blind2/`, after v2 was written from round 1's errors): fresh pairs, strata by (v1, v2)
  update decisions UU / UN / NN (on this data v2's updates are a subset of v1's; v2's strong-cue list is not a
  subset of v1's cue list, but no pair fell into NU), 40 / 25 / 25 per store set, 180 pairs;
  20 shared: same label 15 / 20 (κ 0.67), same update decision 20 / 20.
* Where the two annotators of a shared pair disagree, the label that is not "update" is kept (strict for
  updates). Estimates weight each stratum by its population.

Population-weighted estimates (local: 327 same-slot pairs with different values; P2: 654). The two rounds
together nearly census the small strata (local: 80 of the 90 pairs both versions call updates, 45 of 55 that only
v1 calls updates), so the **pooled** columns are the headline; their intervals include the finite-population
correction (`runs/norm/blind_pooled.json`). Pooled v2 includes round 1's pairs, which v2's rules were written
from; v2's fresh test is round 2 alone.

| | Current rule, pooled | v1, round 1 | v1, round 2 | **v1, pooled** | v2, round 2 (fresh) | **v2, pooled** |
| --- | --- | --- | --- | --- | --- | --- |
| **local**: supersessions | 327 | 145 | 145 | 145 | 90 | 90 |
| precision of "update" | 18% [15–20] | 32% | 34% | **32% [29–35]** | 40% | **43% [39–46]** |
| recall of real updates | 100% | 75% | (100%)¹ | **81%** | 73%¹ | **67%** |
| **P2**: supersessions | 654 | 212 | 212 | 212 | 135 | 135 |
| precision of "update" | 16% [12–19] | 35% | 38% | **37% [32–42]** | 50% | **51% [43–58]** |
| recall of real updates | 100% | 77% | 69% | **75%** | 59% | **66%** |

¹ Round 2 found no real update among 25 local pairs neither version calls an update; pooled with round 1's 5 of
60 the local recall is 81% (v1) and 67% (v2). Odd and even users: round 1, 19 and 21 of 60 v1 updates real;
round 2, 18 of 40 v2 updates real for each.

What the supersessions are, by the annotators' label (population-weighted counts; each round weighs its own
strata, so the current rule's composition differs between rounds by sampling and annotator noise):

| local (327 pairs) | current rule, r1 | v1, r1 | current rule, r2 | v1, r2 | v2, r2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| real update | 61 | 46 | 49 | 49 | 36 |
| restatement | 66 | 5 | 45 | 9 | 9 |
| addition (both hold) | 89 | 19 | 58 | 7 | 0 |
| **different things** | 102 | 65 | 149 | 69 | 36 |
| unclear / contradiction | 10 | 10 | 26 | 11 | 9 |
| supersessions | 327 | 145 | 327 | 145 | 90 |

| P2 (654 pairs) | current rule, r1 | v1, r1 | current rule, r2 | v1, r2 | v2, r2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| real update | 96 | 74 | 115 | 80 | 68 |
| restatement | 150 | 25 | 178 | 19 | 3 |
| addition (both hold) | 274 | 46 | 193 | 16 | 10 |
| **different things** | 108 | 57 | 126 | 91 | 51 |
| unclear / contradiction | 25 | 11 | 42 | 6 | 3 |
| supersessions | 654 | 212 | 654 | 212 | 135 |

By rule, over the sampled v1 updates of both rounds: `D-quantity` was a real update 62 of 140 times, `D-date` 18
of 66. In round 2, v2's D-occurrence turned 37 of v1's date and time updates into additions: 9 were real updates,
23 different things, 5 other. The change-word rules for strings (`S-cue`, `S-cue-overlap`) were a real update
once in 24 (v2 keeps only strong change words). `D-mod` removed 3 updates, all different things.

### What the remaining errors are

* **Different things in one slot** (the largest group in every round): 3 hours at the Met / 2 hours at the
  Natural History Museum; a $2,000 advance accepted / a $1,500 one rejected; 12 transitions in an essay / 15 in a
  conference paper; API coverage 78% / core-module coverage 85%; a 5-day trip to New York / a 10-day trip to
  London; P(two heads) 1/4 / P(at least one head) 3/4; triangles (15, 20, 25 m) / (7, 24, 25 cm); a $15,000 car
  budget / a $5,000 savings target. Same type, same unit, different thing: no comparison of values can see it.
* **Another occurrence or item**: a second Instacart order, another will review, Saturday sessions added to a
  weekly plan, another donation. v2's date rule removes most of the date cases; quantity cases remain.
* **A target against a measurement**: v2's modality catches the explicit ones ("trying to establish", "wants");
  "scheduled to complete 15 cycles" / "completed 16" still passes.
* **Unchanged-but-different numbers on one day**: estate tax 15% then 12% in one session (annotators: a
  contradiction; the classifier: an update).
* **Restatement**: rare now (a $3,000 milestone and $3,200 saved on the same day; one problem's answer written
  twice).

## Simulation: the resolver with the classifier deciding (`tam/norm/sim.py`, `scripts/norm_sim.py`)

B0.2's 133 cached replies replayed through v3a's resolver, with every supersession, conflict and history link
first classified: only `update` supersedes; identical / equivalent / refinement / generalisation merge into the
earlier memory (a refinement taking its more specific value); contradiction links a conflict; the rest coexist.
The replay without the classifier reproduces v3a's store exactly (same memories and links). 0 embedding misses.

| v3a's judged supersessions | n | v1 decides | v2 decides |
| --- | ---: | --- | --- |
| **harmful** (a value still true marked replaced) | 6 | **3 remain**: 150KB CSS+JS → 100KB CSS budget; peer review April 2 → April 15; 85% function → 90% module coverage | **2 remain** (the budgets and the coverage goals); the peer reviews now coexist |
| | | gone: the 200KB per-image cap and the 45KB profile image coexist (a limit vs a measurement); Marshmallow 3.19.0 keeps its version ("wants to use Marshmallow" merged into it); the 250 ms latency stays current (the "200 response" statements coexist with it) | same |
| harmless wrong ones (restatements) | 7 | none superseded: 4 merged (1.4 s / 1400 ms, 180KB twice, Python 3.11 ↔ 3.11.2), 1 coexists, 2 restated into still-current memories | same |
| **right** | 5 | **4 remain** (Rachel → the suburbs, sprint deadline April 1 → 5, dashboard 300 → 250 ms, never → Bootstrap 5.3.0); Werkzeug → bcrypt coexists | **4 remain** (the sprint deadline has "new sprint deadline") |

| Store set (replayed, no labels except B0.2) | Supersessions: current rule → v1 → v2 | Conflicts | Merges (v1 / v2) |
| --- | --- | --- | --- |
| B0.2, 3 users (v3a) | 18 → 7 (4 right) → 6 (4 right) | 4 → 3 → 3 | 6 / 6 |
| B1, 20 BEAM users (local extraction) | 367² → 207 → 137 | 103 → 66 → 70 | 45 / 48 |
| P2, 148 users (gpt-4o-mini extraction) | 669² → 276 → 190 | 171 → 96 → 95 | 92 / 92 |

² Live links; docs/STAGE3.md's 370 (B1) and the stores' 674 (P2) also count 3 and 5 links voided by corrections.

With the blind estimates, the supersessions that remain are still more often wrong than right; what changed is
that restatements and additions no longer replace each other.

## What helped, what did not (blunt)

* **Helped, a lot: restatement.** Units, version prefixes, date precision, item sets and "the value it changed
  from" make every Stage 3 restatement example come out as not-an-update (0 / 24 in-sample) and remove 80–98% of
  the restatement supersessions on fresh pairs. This was the stated problem, and typed values solve it.
* **Helped: polarity with order.** Positive-then-never is a contradiction, never-then-positive an update: all 7
  right Stage 3 conflicts are found, and 30 / 40 BEAM contradiction pairs on the P2 extraction.
* **Helped somewhat: typed "different thing" signals.** A limit against a measurement, version names, sequence
  numbers (sprint 1 / 2), dimensions, "B's own change starts from another value", start vs end dates, and in v2
  dates as occurrences and target vs measured. Together they remove roughly half of the different-thing
  supersessions (v1 28–54%, v2 60–76% across the rounds), not all, and v2's date rule costs real updates (9 of the
  37 date updates it removed in round 2 were real).
* **Did not help: a change word for strings** (1 real update in 24 over both rounds). A different string with
  "now", "new" or "upgrade" in its sentence is not evidence of an update. Without it, string updates are found
  only when B names A's value as the old one ("instead of GitHub Pages"); Werkzeug → bcrypt is lost.
* **Did not help: anything about different things that share a type.** Two budgets, two coverage numbers, two
  trips, two probabilities: 35–47% of v1's and 34–39% of v2's updates (pooled). This is the slot's problem (one
  key holds several things, and the 0.80 "same thing?" cosine check does not separate them), not the value's.
* **"Update" precision stays far from usable**: 32–37% (v1, pooled) and 40–50% (v2, fresh round 2), from 16–18%
  for the current rule. Supersession by code is still wrong about every second time at best.

So: **typed values in TypeDB fix the change-vs-restatement problem, but restatement was the smaller part of the
supersession problem.** The larger part is that a slot is not one thing, and a value's type cannot tell which
thing it belongs to. The remaining lever is upstream (keys that name the thing, or a same-thing check that sees
the thing's qualifiers: museum, trip, paper, fund), or not deciding at all (v3c's timelines, which show every value
with its date and leave the choice to the reader).

## Caveats

* In-sample: (a) entirely; (b) mostly (odd users' rows were read while writing rules; all 80 P2 rows were read
  once early). v2's three rules were written from round 1's labelled errors, so v2's round-1 numbers (45% / 51%)
  are in-sample; round 2 is its fresh test (new pairs, but drawn from the same users as round 1). v1 is fresh on
  both rounds.
* The blind frame includes the odd BEAM users whose labelled-pair rows were read while writing v1, and the
  users of all 80 P2 pairs read once; the odd / even split shows no difference (19 / 21 and 18 / 18 real updates).
* The annotators are Claude agents (the rule author's model family) judging a 420-character excerpt of each
  cited message; their mutual agreement (the same update decision on 56 of 60 shared pairs) is the only check on
  them. 13 pairs over both rounds were "unclear", mostly because the excerpt does not support the statement.
  Strata are 25–60 pairs per round.
* Only consecutive same-variant pairs are classified (what the resolver compares); two memories in different
  slots never meet, so the missed knowledge updates of Stage 3 (one value under two keys) are untouched.
* The TypeQL classifier mirrors the Python one exactly; it is a correctness demonstration, not a fast path.
