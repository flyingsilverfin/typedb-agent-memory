# Stage 3, experiment O1: fact keys grounded in a fixed ontology

Stage 3 found that the weakest part of the typed layer is the **fact key**. The local extractor invents a free-text
key per statement (`portfolio_site|sprint_1_deadline`), so one attribute lands under two keys (the April 1 sprint
deadline under `portfolio_site|sprint_1_deadline`, the April 5 update under `sprint_1|deadline`) and different
attributes share one (`user|response_time` held a homepage time, a DB query time and an API time). O1 tests whether
keys become better when the attribute must be picked from a **fixed, general, published ontology** loaded into
TypeDB as data: per Add the extractor sees a menu of ontology properties and classes retrieved by vector
similarity, and the key becomes (subject, ontology property). There is no dynamic concept creation: a statement
that fits no concept keeps today's free key and counts as a coverage gap.

```
export TAM_VAR_DIR=$PWD/var/onto TAM_TYPEDB_HTTP=http://127.0.0.1:39129 TAM_TYPEDB_GRPC=127.0.0.1:32129
.venv/bin/python scripts/onto_fetch.py                     # schema.org 30.1 + Wikidata subset -> runs/onto/ontology.jsonl
.venv/bin/python -m server.ctl start                       # this experiment's own TypeDB instance
.venv/bin/python scripts/onto_load.py                      # embed concepts, load as data, check functions and lookup
.venv/bin/python -m pytest tests/test_onto.py tests/test_onto_run.py tests/test_onto_examples.py -q   # no server
.venv/bin/python -m pytest tests/test_onto_server.py -q -m server                                    # server
.venv/bin/python scripts/onto_run.py extract --users beam_100k:conv-3 --out runs/onto/pilot --concurrency 1
.venv/bin/python scripts/onto_run.py metrics --out runs/onto/pilot --users beam_100k:conv-3 --v3 runs/typed/b02/v3c
```

| Piece | What it does |
| --- | --- |
| `scripts/onto_fetch.py` | Downloads schema.org 30.1 and queries Wikidata; writes `runs/onto/ontology.jsonl` and `ontology_manifest.json` (raw files under `data/ontology/raw/`, gitignored) |
| `tam/onto/meta.tql` | The meta-schema: concepts as entities, an HNSW-indexed concept embedding, subsumption / domain / range / equivalence / inverse / related relations, recursive functions |
| `tam/onto/store.py` | `Ontology` (local index: closures, equivalence canonicalisation, menu eligibility) and `OntoDB` (loader, global two-stage lookup, function wrappers) |
| `tam/onto/extract.py`, `extract_common.py`, `examples.py` | Menu retrieval, the menu-constrained prompt (prompt v3's structure), per-call JSON schema, validation against the menu |
| `tam/onto/subjects.py` | Per-user subject instances for O1b: name normalisation, alias and embedding resolution |
| `tam/onto/run.py` | One extraction pass per user, three keyings of the same statements (O1a, O1b, the same pass's free keys) into three resolver stores |
| `tam/onto/metrics.py` | Pair recall, slot purity (proxy and blind sample), coverage, menu hit rate, token overhead, property-fit sample |
| `scripts/onto_load.py`, `scripts/onto_run.py` | Loader + checks; the resumable runner (extract, replay, metrics, examples, blind sample, timelines, all) |
| `runs/onto/` | `ontology.jsonl`, manifest, `load_report.json`, `pilot/` (the pilot run, metrics, examples, blind labels) |

## Pilot: one BEAM 100K user (conv-3), 34 Adds

conv-3 (Craig Baker's portfolio site; 2 knowledge-update and 2 contradiction questions; 34 Adds, all with a user
message) was extracted once with prompt `o1v2`, one call in flight beside B1 (34 calls, no error; plus 10 earlier
calls with `o1v1`, stopped and kept in `runs/onto/pilot_v0`). The v3 comparison is B0.2's pass over the same Adds
(`runs/typed/b02/v3c`, prompt v3, the same resolver configuration). `runs/onto/pilot/`: `metrics.md`,
`examples.md`, `blind/` (items, labels, key, scores), `timelines_smoke/lines.jsonl`.

**Verdict on this user: the ontology keys are not better than v3's free keys.** No keying links any of the four
labelled pairs at the headline strength; slots are coarser and less pure; only about a quarter of the chosen
properties fit the statement. The cause is visible in every table below: a general ontology has almost none of
the attributes this chat is about, and the model forces a neighbour instead of returning null.

| Keying | Pair recall: top (KU / CR) | near | any | Memories | Slots | Purity, blind (same / n) | Purity proxy micro / macro |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| v3 (B0.2 keys) | 0/4 (0 / 0) | 0 | 1 | 173 | 139 | 0.50 (9/18) | 0.36 / 0.52 |
| v3c (after the 0.80 split) | 0/4 | 0 | 1 | 173 | 148 | 0.57 (8/14) | (circular) |
| **O1a** (subject name, property) | 0/4 | 0 | 1 | 249 | 193 | **0.35 (8/23)** | 0.12 / 0.42 |
| **O1b** (subject instance, property) | 0/4 | 0 | 1 | 249 | 193 | **0.43 (10/23)** | 0.12 / 0.42 |
| O1b after the 0.80 split | 0/4 | 0 | 1 | 249 | 228 | | (circular) |
| free keys of the O1 pass | 0/4 | 0 | 0 (1 merged) | 263 | 254 | 0.44 (4/9) | 0.44 / 0.44 |

Blind purity: one random memory pair from each multi-memory slot (up to 30 per keying), shuffled and renamed,
labelled by one annotator agent with a strict rubric (same = the same most specific attribute of the same thing;
39 same, 48 different, 0 unclear over 87 pairs). The 95% intervals overlap (v3 0.29–0.71, O1b 0.26–0.63): n is
small, so the direction, not the size, is the finding. O1a and O1b slots coincide almost everywhere on this user
(the model reused the KNOWN FACTS names, so 244 of 276 subject mentions matched an instance exactly).

**The four labelled pairs:**

| Question | v3 | O1b | Why |
| --- | --- | --- | --- |
| KU first-sprint deadline (Apr 1 → Apr 5) | `portfolio_site|sprint_1_deadline` vs `sprint_1|deadline` | `sprint 1 | start date` vs `sprint 1 | end date` | the drift moved from the key text to the property: "start date" was picked for the deadline three times (menu ranks 4, 21, 29), then "end date" from add 9 on. The O1b timeline does read `sprint 1: end date: 2024-04-01 → 2024-04-05 (latest)`, from a later restatement, but the labelled message's memory sits under "start date" |
| KU gallery cards (8 → 10) | the labelled "8 cards" message gave no card-count memory in either pass | same; "10 cards" is `project-gallery | number of items`, while "a project gallery with 8 cards" from the neighbouring message went to `project-gallery | issue tracker URL` | extraction miss on side A, then a wrong property |
| CR Bootstrap (prefers 5.3.0 vs "never implemented") | different keys | `framework_preference` (gap) vs `describes a project that uses` | one side got no property |
| CR contact-form API | side A has no memory in either pass | same | extraction miss |

**Extraction:** 276 statements kept (8.1 per Add; v3: 173 memories), **coverage 0.61** (169 with a property),
class 0.82, 54 distinct properties (119 schema.org, 50 Wikidata uses). **Menu hit rate**: the chosen property was
in the retrieved top 5 for 54%, top 10 for 72%, top 30 for 91%, and from a known fact's inline tag for 9%.
**Property fit** (blind, 40 random statements with a property): **fit 11, loose 11, wrong 18 (27.5% fit, 95% CI
16–43%)**; almost all wrong ones are four catch-alls: "code sample type" (used 27 times, for scripts, functions,
class names and a sprint deadline), "perform time", "CSS property" for Bootstrap class names, "accessibility
control". Subjects: 31 instances; resolution exact 244, new 30, user 1, embedding 1 ("image_optimization_script"
→ "image_optimization_tool", 0.93). Near misses below the 0.90 threshold: "project-gallery" / "project-gallery-item"
0.87 (different), "modal" / "modal dialog" 0.81 (same), "sentry.config.js" / "Sentry" 0.81 (different), "Formspree
API" / "contact form" 0.76 (different): 0.90 keeps every wrong join out and misses one right one.

**Ten statements side by side** (`examples.md`: the first five cite a labelled pair's message; v3 key = the v3
memory citing the same message with the most similar text):

| Statement (O1 pass) | v3 key | O1b key (subject [class] \| property) | Menu rank |
| --- | --- | --- | ---: |
| Craig wants to use Bootstrap's navbar-expand-lg class for desktop responsiveness | `portfolio_site|navbar_responsiveness` | portfolio website [Web Application] \| CSS property | known |
| Craig wants to implement a contact form with validation | `portfolio_site|contact_form_validation` | portfolio website \| feature list | known |
| Craig wants his site to be accessible and follow semantic HTML5 tag usage | `portfolio_site|accessibility_goal` | portfolio website \| accessibility summary | 8 |
| The project gallery now has 10 cards | `portfolio_site|card_count` | project-gallery [Image Gallery] \| number of items | 6 |
| Craig is using Bootstrap 5.3.0 for the project gallery | `portfolio_site|css_framework` | project-gallery \| describes a project that uses | 8 |
| Craig will use Lighthouse, GTmetrix and WebPageTest for performance data | `portfolio_site|testing_tools` | portfolio website \| measurement method | 1 |
| Craig is upgrading from Bootstrap v5.3.0 to v5.3.1 | `portfolio_site|bootstrap_version` | gap: `bootstrap_version_target` | - |
| Craig wants the site to load under 1.5 s on 4G | `portfolio_site|load_time_after_ms` | portfolio website \| data size | known |
| Images loaded in 2.3 s on 4G before optimisation | `portfolio_site|load_time_before_ms` | load_time \| perform time | 5 |
| A "Failed to load resource ... 404" error for some images | `portfolio_site|image_load_error` | project-gallery \| error | 5 |

**Prompt-token overhead per Add** (same 34 Adds, the model's own counts): O1 **8,220** prompt tokens against v3's
**5,888** (+2,332, ×1.40); completion 1,055 against 868 (three more fields per statement, and more statements).
The menu block is 770 o200k tokens; the system prompt and examples grow by 169 and 924 o200k tokens (both are a
fixed, cacheable prefix); the rest is the longer KNOWN FACTS lines. Seconds per call 74 against v3's 40, but the
pilot shared the Mac with B1, so the token ratio (about 1.26× compute) is the better guide.

**What the pilot says for the full run.** Run it as planned (it is cheap relative to B1 and settles the question on
80 pairs instead of 4), but expect the same picture on project-heavy BEAM users: coverage near 60%, poor fit,
property-level drift. Three changes would test the idea more fairly, each needing its own pilot: (1) a small fixed
core of general properties on every menu (by a published criterion such as Wikidata usage counts) so "deadline",
"count" and "version" have a stable home; (2) a per-subject property memory: show the properties already used for
the chunk's subjects first, and retrieve the rest; (3) let null be the default for a property whose retrieval score
is below a floor, so near misses become gaps (free keys) rather than wrong merges.


## The ontology: published vocabularies only

No concept was written by hand or chosen by looking at benchmark data (AML forbids dataset-specific rules, and it
would overfit). `scripts/onto_fetch.py` is reproducible and idempotent (raw downloads are reused; a rerun without
network gives a byte-identical file); every query, raw result, sha256 and count is in
`runs/onto/ontology_manifest.json`.

| Source | Version, date | Licence | Kept |
| --- | --- | --- | --- |
| **schema.org** | release **30.1** (2026-09-16), `schemaorg-current-https.jsonld` + the release's types / properties CSVs, downloaded 2026-10-31 | **CC BY-SA 3.0** (schema.org FAQ #18; the repo's Apache-2.0 covers the site software) | all 922 types and 1,468 properties; 154 pending terms kept and flagged; 87 superseded terms and 546 enumeration members dropped; 13 `generic` properties (domain Thing: name, url, description, ...) |
| **Wikidata** properties, a general subset | public SPARQL endpoint, queried **2026-10-31** (24 queries, texts and results saved) | **CC0 1.0** | 1,513 properties: of the 3,143 with a content datatype (10,688 of ~14,000 are external identifiers), those that are `P31` instances of 101 property classes chosen by label for persons, organisations, places, events, health, education, work, software/computing and creative works (e.g. "Wikidata property related to software", "... for items about people"); 36 Wikimedia-internal or deprecated ones dropped |
| **Wikidata classes** | same | CC0 | 2,872 classes referenced as the domain (subject-type constraint) or range (value-type constraint) of those properties |

**6,775 concepts**: 3,794 classes, 2,981 properties, 17,157 aliases. Edges: 4,892 subsumption (subClassOf /
subPropertyOf / P279 / P1647, parents restricted to concepts in the set), 7,568 domain, 5,179 range, 299
equivalence (Wikidata P1628 / P1709 to schema.org), 85 inverse pairs (schema:inverseOf, P1696), 2,004 related
pairs (P1659). Each line of `runs/onto/ontology.jsonl` holds id, kind, label, aliases, description (plain text,
≤ 400 characters), source, parents, domain, range, equivalent, inverse, related, datatype, pending, generic.

**What may appear on a menu** (`Ontology.menu_ok`, stored as `concept_menu`; 2,849 properties, 809 classes):

* one concept per equivalence: a Wikidata property with a schema.org equivalent is shown as that schema.org property
  ("date of birth" -> "birth date"), so one attribute cannot get two keys from the two sources. Two schema.org
  concepts are never merged (P580 "start time" lists both startDate and startTime; a transitive closure also pulled
  in dateCreated): with several equivalents, the one whose label shares most words wins (119 properties, 175
  classes mapped);
* no generic schema.org property (domain Thing);
* classes: schema.org types only, and not enumerations ("Day Of Week", "Gender Type") or data types ("Text",
  "Date", "Duration"), which are values rather than things. The 2,872 Wikidata classes stay in the data as
  domains and ranges (many are very specific: "taxon", "chemical compound").

## Loaded as data: the meta-schema (`tam/onto/meta.tql`)

A separate schema in a separate database (`onto` on this experiment's instance); `schema/memory.tql` is untouched.

```
entity concept @abstract, owns concept_id @key, concept_label, concept_alias, concept_description,
    concept_source, concept_pending, concept_menu, concept_embedding (vector(1024) @index(hnsw:cosine));
entity class_concept sub concept;                       entity property_concept sub concept, owns concept_datatype, concept_generic;
relation subsumption (subconcept, superconcept);        relation domain_of (property, domain);
relation range_of (property, range);                    relation equivalence, inverse_of, related_property (member x2);
fun ancestors($c: concept) -> { concept }               fun descendants($c: concept) -> { concept }
fun applicable_properties($c: class_concept) -> { property_concept }    # domain is $c or an ancestor
```

`sub` and `super` are reserved words in TypeQL, hence `subconcept` / `superconcept`. No function takes a vector
(server/README.md crash pattern 2). Loading 6,775 concepts with their embeddings, aliases and relations takes 23 s
(`OntoDB.create`, given-row batches).

**Checks** (`scripts/onto_load.py`, `runs/onto/load_report.json`; `tests/test_onto_server.py`): `ancestors` (16
concepts), `descendants` (12, 1–4 ms each) and `applicable_properties` (6) all equal the local closure of the
file. The global lookup is two-stage, as server/README.md prescribes for a global search: stage 1 is the search
alone (`concept_embedding` unbound, so the planner takes the HNSW path), sorted and over-fetched; stage 2 joins
the hits to their concepts and keeps one kind (and `concept_menu true`):

```
given $q: vector(1024, "float32");
match let $e, $s in cosine_similarity_search(concept_embedding, $q, 0.35); sort $s desc; limit 300;
match $c isa property_concept, has concept_embedding $e, has concept_id $id, has concept_menu true;
sort $s desc; limit 14; select $id, $s;
```

Against exact brute force over the same vectors, top-10 recall is 1.000 for properties and 0.9995 for classes on
200 concept-text queries, and 1.000 for both on 12 synthetic probe sentences embedded as queries. The threshold is
the only cost control on the HNSW path (k grows ×4 while the k-th hit is above it): at 0.2, every query took
~200 ms (k grows to most of the 6,775 vectors); at 0.35, 77–86 ms median on probe queries with no recall loss at
k = 14; at 0.40, 28–40 ms but class recall 0.98; at 0.45, 14 ms and class recall 0.81. Concept texts are
embedded as documents ("label: description (also: aliases)"), queries with the instruction "Given a sentence
from a conversation, retrieve the ontology properties and classes that describe the facts it states"
(Qwen3-Embedding 0.6B, the cached `Embedder`).

## The menu-constrained extractor (`tam/onto/extract.py`, prompt `o1v2`)

Per Add:

1. **Segments.** The user messages are cut into query segments: speaker label and code blocks dropped, sentences
   split, long run-on sentences cut at clause boundaries (", ", " and ", " but ", ...) and regrouped to about 160
   characters; at most 8 per message and 48 per Add (11 per Add on average in the pilot user). Assistant turns are
   not used (facts come from the user's words).
2. **Retrieval.** Each segment is embedded as a query and looked up in TypeDB: top 8 properties and top 4 classes
   (over-fetched by 6, mapped to their canonical concept, filtered by `menu_ok`); 8 lookups run in parallel.
3. **Fusion.** Round robin over the segments (every segment's best hit, then every second-best, ...) up to **30
   properties and 15 classes**, so one long message cannot fill the menu.
4. **Prompt.** Prompt v3's structure: the CHUNK first, then the numbered menus (`p1 label — description cut at 70
   characters`, `c1 ...`), then KNOWN FACTS (the O1b store's current memories, up to 60 lines, chosen as v3 chooses
   its known keys), then the reminder. A known fact reads `first sprint [c16 Event] | p31 end date = 2024-04-01
   (latest text)`: a property or class not on this Add's menu gets an inline tag after the menu (p31.., c16..), so
   the model can reuse it; a coverage-gap fact shows its free key as in v3. Three synthetic worked examples (v3's,
   re-keyed, with menus of real concepts; `tam/onto/examples.py`) each include a statement with property null.
5. **Output.** v3's fields plus `subject` (a short name), `subject_class` (a class tag or null) and `property` (a
   property tag or null); `key` (the free "thing|attribute") is still required, as the coverage-gap key and a
   same-pass control; `updates` becomes a boolean. The JSON schema is built per call: `property` and
   `subject_class` are `null` or an enum of that menu's tags, so the grammar cannot emit an id that was not shown;
   `validate` checks again (an unknown tag becomes null and is logged; for an API without grammar-constrained
   decoding).

The system prompt says: choose by meaning, not by shared words; the description must fit both this kind of subject
and this kind of value; reuse a known fact's property; two attributes of one subject never share a property; null
is common for project-specific details, and a wrong property is worse than null. (The last two sentences were added
after the first 10 Adds of the pilot user, run with prompt `o1v1` and kept in `runs/onto/pilot_v0`, showed the
model filling the slot with unrelated properties, e.g. a 1200x800 target layout as "located in time zone". The pilot
below is therefore partly in-sample for the prompt.)

## Keys: O1a, O1b and the coverage gap

One extraction pass, three keyings of the same statements (`tam/onto/run.py`), each resolved into its own
`TypedStore` with the v3c configuration (0.80 "same thing?" check, ordered never-claims, echo-guard fix):

| Keying | Key with a property | Key without one (coverage gap) |
| --- | --- | --- |
| **O1a** | (normalised subject name, property id): `first_sprint|schema:endDate` | the model's free key |
| **O1b** | (subject instance, property id): `s0004|schema:endDate` | the model's free key |
| **free** | the model's free key, for every statement (same pass, a control for v3's keys) | |

**Subject instances (O1b, `tam/onto/subjects.py`).** Per user. A name resolves, first hit wins: the user (own name,
first name, "user", "I") -> `user`; **exact** normalised name (case, punctuation, leading articles and possessives,
"Craig Baker's portfolio" -> "portfolio"); **normalised** (each word singular, spaces and hyphens dropped:
"front-end" = "frontend", "API endpoints" = "API endpoint"); **embedding** cosine of the name embeddings
≥ **0.90** with the most similar instance; else a new instance. Two guards, both general: names that carry
different numbers never join ("sprint 1" / "sprint 2", "Python 3.11" / "3.12"), and a person never joins a
non-person. The class gate is deliberately soft: in `pilot_v0` the model tagged one website as Web Application,
Project, Software Source Code, Image Object and Link Role across 7 Adds, so a strict class check would block every
join. An instance keeps the first class it was given; the known-fact lines show it with a tag so the model can
reuse it.

## Key-quality metrics without annotators (`tam/onto/metrics.py`)

The unit is a memory of a store dump (restatements add evidence to the memory they restate), so v3 (B0.2's and B1's
stores, read-only) and the O1 keyings are measured the same way.

* **Pair recall.** BEAM 100K has 80 labelled pairs, 2 knowledge-update and 2 contradiction questions per user, each
  with two message sets: `original_info` / `updated_info` and `first_statement` / `second_statement`
  (`source_chat_ids`, BEAM message numbers, mapped to our message ids including split parts). A pair is linked
  when two *different* memories, one citing each side, share a slot. **top** (headline): the memory most similar to
  the question (query embedding) on side A and on side B share a slot; **near**: some shared slot holds one side's
  nearest memory; **any**: any shared slot (loose: a coarse keying gets several chances of an accidental shared
  slot from messages with many facts). One memory citing both sides is a **merge** (the update restated as the old
  value), never counted as linked. `covered` = both sides have a memory at all (the extraction ceiling).
* **Slot purity.** For slots with ≥ 2 memories, the share of memory pairs that are the same attribute of the same
  thing. Two estimates: a **proxy** (text cosine ≥ 0.80, B0's "same thing?" threshold, calibrated on 43 judged
  links: same-thing precision 0.87, recall 0.62, so it leans low; circular for the variant keyings, whose slots
  were split by that same cosine), micro over pairs and macro over slots, pooled over users; and a **blind sample**
  (`blind-make`: one random pair from each of 30 random multi-memory slots per keying, shuffled and renamed;
  annotators label same / different / unclear, strict: unclear counts as not same).
* **Coverage** (share of kept statements with an ontology property; echoes dropped by the guard are not counted),
  **class coverage**, **menu hit rate** (rank of the chosen property in the retrieved menu: top 5 / 10 / 30, or
  from a known fact's inline tag), subject resolution counts, **property fit** (a blind sample: does the chosen
  property name the statement's attribute? fit / loose / wrong).
* **Token overhead**: the model's prompt tokens per Add against prompt v3 on the same Adds, and the o200k size of
  the menu block and of the whole user turn (what gpt-4o-mini bills).

## The full run (after B1)

`scripts/onto_run.py all` extracts all 20 BEAM 100K users (resumable: rerun the same command to continue; a failed
menu or model call is recorded and retried on the next run; an embedding failure stops that user so its later Adds
never see a store with a hole), then computes the metrics for v3 (B1's stores, read-only), v3c, O1a, O1b, O1b after
the "same thing?" split, and the same pass's free keys over all 80 labelled pairs, then writes the side-by-side
examples. `--reuse runs/onto/pilot` replays the pilot's 34 conv-3 replies instead of asking again. Users whose
extraction is incomplete are left out of the metrics and named in `metrics.md`.

```
cd /home/user/typedb-agent-memory
export TAM_VAR_DIR=$PWD/var/onto TAM_TYPEDB_HTTP=http://127.0.0.1:39129 TAM_TYPEDB_GRPC=127.0.0.1:32129
.venv/bin/python -m server.ctl start          # the "onto" database is already loaded; check: scripts/onto_load.py --skip-load
nohup .venv/bin/python scripts/onto_run.py all --out runs/onto/full --reuse runs/onto/pilot \
    --v3 runs/typed/b1/sample --concurrency 2 > runs/onto/full.log 2>&1 &
# then the blind samples (annotators label runs/onto/full/blind/{items,fit_items}.json), and the score:
.venv/bin/python scripts/onto_run.py blind-make --out runs/onto/full --v3 runs/typed/b1/sample --n 30 --n-fit 60
.venv/bin/python scripts/onto_run.py blind-score --out runs/onto/full
.venv/bin/python -m server.ctl stop
```

Optional answer-level check (`--with-smoke-user --timelines` on `all`, or `timelines --set smoke|governance` after
it): timelines per (subject instance, property) for O1a and O1b (`readable_dump`: one line per slot, not per
"same thing?" variant), prepended to A2 fitw0 at 8,192 tokens, through Tier 1: the 17-question smoke (B0.2's
items; needs `longmemeval_s:q368` extracted, 62 more Adds) and the 160 BEAM governance questions (B1's base items).
Compare with B1's arms with `scripts/tier1.py compare`.

**Mac hours** (Ollama, qwen3-30b-a3b, after B1 so the Mac is idle):

| Step | Work | Estimate |
| --- | --- | ---: |
| Extraction | 997 calls (1,031 Adds with a user message, minus the pilot's 34), 2 in flight. Per call O1 needs 8,220 prompt + 1,055 completion tokens against v3's 5,888 + 868 on the same Adds: about 1.26× v3's compute (370 tok/s prefill, 20 tok/s generation, TIER1.md). B0.2 ran v3 at 21.7 s per Add with 2 in flight, so about 27 s per Add; the pilot ran at 74 s per call with 1 in flight beside B1's 2 | **7.5–10 h** |
| Retrieval | ~11 segments per Add, embedded as queries (one batch) and looked up in TypeDB (8 parallel lookups, ~85 ms each): ~2 s per Add, overlapped with the other call in flight | (included) |
| Metrics and examples | embeddings of the O1 and v3 memory texts (~10,000 short texts, most v3 ones cached) | 0.2 h |
| Optional: smoke | 62 Adds for q368, then 17 questions × 2 arms through Tier 1 | 0.7 h |
| Optional: governance | 160 questions × 2 arms (O1a, O1b) through Tier 1 at ~45 s per answer + judge | 4 h |
| **Total** | extraction + metrics; with both answer checks | **8–10 h; 13–15 h** |

## Open risks

* **Coverage of long-tail project attributes.** A general ontology has persons, places, works and software, but not
  a sprint's deadline, a gallery's card count or an API's response time; the pilot user's chat is almost entirely
  such attributes. The model then either returns null (coverage gap: the free key, so v3's drift is back) or, more
  often, forces a near miss: a deadline as "start date", a card count as "issue tracker URL", a target layout as
  "display size (diagonal)", code of every kind as "code sample type". A forced near miss is the worse failure for
  keys: it is consistent enough to merge different attributes under one slot (low purity) and inconsistent enough
  to split one attribute across two (the April 1 deadline under "start date", the April 5 one under "end date").
* **Property-level drift replaces key drift.** Free keys drift because the model renames the attribute; ontology
  keys drift because the model picks a different neighbour from a different menu. The menu changes with every
  Add (it is retrieved from that Add's text), so the property chosen for an attribute last week may not be on
  this week's menu; the inline tags of KNOWN FACTS help only when the earlier fact is among the 60 lines shown.
* **Coarse slots and cardinality.** A broad property ("describes a project that uses", "code sample type") holds
  many values; the resolver fixes a slot's cardinality from its first statement, so a first one-valued use turns
  later items into a timeline of replacements ("Bootstrap v5.3.0 → Sass v1.56.1 (latest)"). A per-property
  cardinality (Wikidata's single-value constraint) would be needed before timelines rely on these slots.
* **Prompt-token cost per Add under gpt-4o-mini.** About +2,300 input tokens per Add (+40%) and +190 output
  tokens. Over one AML pass of the four datasets (49,575 Adds: LoCoMo 399, LongMemEval-S 33,785, BEAM 100K 1,080,
  BEAM 1M 14,311) at $0.15 / $0.60 per million: about +$17 input and +$6 output, on a v3 baseline of about $70
  (+33%); prompt caching of the fixed system-and-examples prefix (4,435 o200k tokens for O1, 3,342 for v3) at half
  price takes about $16 off O1 and $12 off v3. Small in dollars, but it adds latency per Add (the menu needs one
  embedding batch and ~11 × 2 TypeDB lookups) and grows with the menu size.
* **In-sample design choices.** The two prompt sentences on null and fit were added after the pilot user's first
  10 Adds, and the subject threshold was read off the pilot's nearest-name cosines; both should be judged on the
  19 other users.
* **Ontology selection.** The Wikidata subset is chosen by property classes, so general-purpose properties outside
  them (P582 "end time", P585 "point in time", P1114 "quantity") are missing; schema.org's endDate / startDate /
  duration / numberOfItems cover part of that. Adding them changes the menu, so it would need its own pilot.
