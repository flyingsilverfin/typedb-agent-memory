# Night experiment N1: lexical knowledge in TypeDB for the "same thing?" problem

*(final, 2026-11-02 06:30 UTC. All numbers are after the fixes found by a review pass, see "Bugs found and fixed".
The local-LLM steps ran after 03:45 UTC as required; LongMemEval tags got no LLM definitions, see "Local-LLM
knowledge".)*

T1 (docs/STAGE3_TAGS.md) found that rarity-weighted tag overlap blended with text cosine (H) finds the labelled
partner of an update or contradiction far better than keys, but that **soft** tag matching by embedding added
nothing: the embedder scores unrelated single words at cosine 0.55–0.7 and puts deadline / due date (0.83) next to
allow / open (0.82). N1 asks whether **lexical knowledge** — normalisation, stemming and lemmatisation, WordNet
synonyms, hypernyms, meronyms and derivations, dictionary definitions, acronym expansion, sense disambiguation —
stored in TypeDB decides better which tags (and so which memories) name the same thing.

```
cd /home/user/typedb-agent-memory
.venv/bin/python -m pytest tests/test_lex.py -q                              # no model, no server
.venv/bin/python scripts/lex_embed.py --sets b1,p2 --tags && .venv/bin/python scripts/lex_embed.py --sets lme   # glosses
.venv/bin/python scripts/lex_eval.py --set b1|p2|lme [--acr runs/lex/acronyms.json --defn runs/lex/definitions.json]
.venv/bin/python scripts/lex_report.py                     # families, cross-fitted selection, pooled bootstrap -> runs/lex/report.md
.venv/bin/python scripts/lex_diag.py --set b1|p2|lme       # where lexical links fall (labelled pairs vs all pairs)
.venv/bin/python scripts/lex_tagpairs.py make|score --out runs/lex/tagpairs_v2    # blind tag-pair precision per matcher
.venv/bin/python scripts/lex_blind.py make|score --out runs/lex/blind_v2          # blind top-1 precision, best variant vs H
.venv/bin/python scripts/lex_gaps.py make|score            # why H misses pairs (blind)
.venv/bin/python scripts/lex_judge.py                      # AUC of same vs not on three label sets
.venv/bin/python scripts/lex_llm.py acronyms|define        # local LLM (Ollama), only after 03:45 UTC
export TAM_VAR_DIR=$PWD/var/lex TAM_TYPEDB_HTTP=http://127.0.0.1:39329 TAM_TYPEDB_GRPC=127.0.0.1:32329
.venv/bin/python -m server.ctl start
.venv/bin/python scripts/lex_typedb.py lexicon|functions|memories|wsd|parity|relvariant --set b1 [--form pipeline|fast|split]
.venv/bin/python -m server.ctl stop
```

| Piece | What it does |
| --- | --- |
| `tam/lex/wordnet.py` | Open English WordNet 2025+ parsed into synsets (gloss, lemmas, relations), sense relations, irregular forms, morphy, a usable sense order |
| `tam/lex/normalize.py` | Normalisers (fold, Porter, Snowball, WordNet lemma), WordNet collocations in text, acronym tables and canonical acronym tags |
| `tam/lex/match.py` | Tag-to-tag G from WordNet relations or gloss-embedding cosine; sense choice per occurrence (WSD) or per user |
| `tam/lex/variants.py` | A configuration (normaliser, additions, matcher) -> one user's E / S / H matrices (T1's weighted Dice) |
| `tam/lex/data.py` | The three store sets and their labelled pairs (BEAM pairs; LongMemEval-S knowledge-update pairs from has_answer turns) |
| `tam/lex/lex.tql`, `lex_wsd.tql`, `db.py` | The TypeDB form: WordNet as data, memories with lemma tags, closure functions, WSD by vector lookup, H/wsd and the hypernym variant as TypeQL |
| `tam/lex/lex_llm.tql` | Acronym / expansion pairs and LLM tag definitions (HNSW) as data |
| `scripts/lex_*.py`, `tests/test_lex.py`, `tests/test_lex_server.py` | Embedding, evaluation, report, diagnostics, blind samples, local-LLM terms, TypeDB load / checks / parity; unit tests |
| `runs/lex/` | `results_<set>[_acr2_defn].json`, `report.md`, `report_llm.md`, `diag_<set>[_acr2_defn].json`, `tagpairs_v2/`, `tagpairs_v3/`, `blind_v2/`, `blind_v3/`, `gaps/`, `judge.json`, `typedb.json`, `examples.md`, `acronyms.json`, `definitions.json`, `llm_calls.jsonl` |
| `data/lexicon/` | `english-wordnet-2025-plus.xml.gz` (CC BY 4.0, sha256 `31f4af16…b586bc`) and its pickle |

Package added: `nltk` (`uv add`; only the Porter and Snowball stemmers, no NLTK data). No paid API; embeddings by the
cached local qwen3-embedding:0.6b (15,060 new texts before 03:45: glosses, P2 tag strings, lemma strings; about
8,500 after: LongMemEval tag and lemma strings, 4,105 definitions); chat by the local qwen3:30b-a3b-instruct-2507,
only after 03:45 (289 calls).

## Verdict

* **No lexical variant finds the labelled partner more often than T1's H.** Over 230 labelled pairs (BEAM 100K's
  80 on B1's local extraction with pseudo-tags, the same 80 on P2's gpt-4o-mini extraction with real tags, 70
  LongMemEval-S knowledge-update pairs on P2's extraction), every normalisation and every H-form matcher at tau ≥ 0.8
  (WordNet relations, glosses, LLM acronyms and definitions) sits within ±0.004 MRR of H pooled (H 0.612); looser
  gloss matching (0.7–0.75) costs up to −0.012, and the best in-sample H form, gloss-or-LLM definitions at 0.75, is
  +0.005. Tags without text cosine (E and S forms) stay below H except on B1, where E with WordNet collocations
  reaches 0.616 (cross-fitted on that set +0.017 [−0.023, +0.062], but −0.004 and −0.032 on the other two sets).
  Choosing the best lexical configuration
  honestly (on odd users, scored on even users and vice versa, per store set) gives **0.602, worse than H**
  (−0.010 [−0.019, −0.002]): the selection fits noise. LLM definitions for every BEAM tag reach the level of T1's
  bare tag-string soft match and no further (BEAM MRR 0.567 at 0.75, against 0.573 for T1's tag-string S0.8 and
  0.559 for H; all inside the noise).
* **Why: the misses are not vocabulary gaps.** Of the 86 covered pairs whose partner is not H's top-1, a blind
  annotator found the two statements name what they share with **the same words in 48**, are **not the same thing
  as extracted in 30**, need inference in 4, and use **different words with the same meaning in only 4** ("7
  mentees" / "the 5 women she mentored", "2FA" / "two-factor authentication", "user authentication" / "user
  registration and login", "family-friendly movies" / "animated films for family movie night"). A perfect lexicon
  could move at most ~2% of all pairs. WordNet synonymy links the two sides of 0–1 labelled pairs per BEAM set; the
  LLM acronym table moves the 2FA pairs up (rank 16 → 4) and shuffles a few others by one to four ranks, net 0.000.
* **Lexical links are not more precise than the bare-word embedding.** Blind tag-pair labels (two annotator agents,
  κ 0.86–0.92): WordNet synonymy with the user's sense of each tag names the same thing **36–43%** of the time
  (20–28% unrelated); with any of a tag's first three senses 25% (39% unrelated); gloss-embedding cosine ≥ 0.9
  36–41%; LLM definitions ≥ 0.9 **41%** (0% unrelated, the rest related or broader); derivation 37–41% (word-class
  pairs); hypernyms 1–5%. T1's bare tag-string cosine ≥ 0.9: **27–40%** (4% unrelated). A dictionary trades the
  embedder's calibration problem for a sense problem (dashboard = a car's instrument panel; Flask = a bottle;
  "API", "2FA" absent); context-aware LLM definitions remove the sense errors but link related things, not the same
  thing.
* **Top-1 precision is unchanged**: on 80 random B1 + LongMemEval memories the top-1 neighbour is the same thing for
  17 under H and 16 under WSD synset tags (T 16); on 80 B1 + P2 memories 20 under H, 18 under WSD, 20 under the
  gloss/LLM-definition matcher (T 21). Text cosine stays the best same-thing judge (AUC 0.85 on 192 blind pairs; H
  0.79, H/wsd 0.80, H with definitions 0.79).
* **TypeDB works for this and is fast enough, but buys nothing here.** All of OEWN loads as data in 2.6 minutes; the
  recursive closure functions equal Python on 200 / 200 synsets (0.9–3.7 ms median); word-sense disambiguation as a
  bound vector lookup reproduces Python's choice for 24,606 / 24,606 tag occurrences (4.3 ms per memory); the best
  variant of the first round (H/wsd) runs as TypeQL with top-10 equal to Python on 200 / 200 memories (106 ms as E +
  cosine, 476 ms as one pipeline); the hypernym variant's per-user edges are built by TypeQL with the closure
  function and equal Python's for 20 / 20 users, S top-10 200 / 200 at 89 ms; acronyms and LLM definitions load as
  data with an HNSW definition index (recall 1.0, 3.7 ms).
* **Recommendation: do not add a lexicon to the identity decision.** Keep H (tags + text cosine) for grouping, and
  put the effort where the misses are: extraction (30 of 86 misses are not the same thing as extracted) and ranking
  among memories that share the same words (48 of 86). If anything lexical is kept, keep a small acronym table as
  data (2FA ↔ two-factor authentication, API, SEO: 156 rows from 14 local-model calls) for the rare case it covers;
  it costs nothing and does no harm (pooled +0.000). Lexical knowledge in TypeDB is not a real advantage for the
  identity problem on these benchmarks: the problem is not lexical.

## Method

### The lexicon

Open English WordNet **2025+** (the 2025 edition with the curated proper-noun section; CC BY 4.0; release
`2025-edition`, `english-wordnet-2025-plus.xml.gz`, sha256
`31f4af16c54b532fd5484d4cc33aee588a31bb5b70683ae8197842fde5b586bc`): 120,564 synsets, 152,459 lemmas (67,716
multi-word), 212,659 senses, 4,412 irregular forms; hypernym / hyponym 93,395, instance 8,599, part / member /
substance meronymy 22,312, similar 23,176, also 2,950; sense-level derivation 74,606, pertainym 8,067, antonym
7,990. "due date" is a lemma (with "maturity date": the date an obligation must be repaid; hypernym *date*),
"deadline" another (the point in time at which something must be completed); "response time" and "latency" share a
synset; "2FA", "API" and "two-factor authentication" are absent; "dashboard" has only the car and carriage senses,
"flask" only the bottle.

Sense order: the XML lists a lemma's entries by id, so parts of speech come out alphabetically (adjective before
noun) and capitalised entries before lower-case ones; only the order inside one entry is WordNet's frequency order.
`Lexicon.ordered_entries` sorts nouns first (tags name things), then verbs, adjectives, adverbs, and lower case before
Title case ("turkey" the bird before Turkey the country).

| Store set | distinct tags (lemma) | in WordNet | multi-word | multi-word in WordNet |
| --- | ---: | ---: | ---: | ---: |
| b1 (B1 local extraction, T1 pseudo-tags) | 2,375 | 1,972 (83%) | 0 | 0 |
| p2 (P2 gpt-4o-mini, real tags, BEAM) | 3,296 | 1,660 (50%) | 1,479 | 81 |
| lme (P2, real tags, 78 LongMemEval-S KU users) | 12,532 | 5,694 (45%) | 6,116 | 589 |

Gloss embeddings ("head lemma: gloss", documents) only for synsets reachable from the tags: the first three senses
(and the first three noun senses) of every tag's lemma and of every WordNet noun collocation in the memory texts:
12,784 synsets.

### Variants (98 lexical configurations per store set, fixed before results except the two marked post-hoc)

T1's frame throughout: per-user IDF, E = weighted Dice of the normalised tag sets, S = soft weighted Dice with a
tag-to-tag similarity G, H = 0.5 · E-or-S + 0.5 · T (text cosine). Base tags: T1's pseudo-tags "text" on b1, the
model's real tags (phrase + words) on p2 and lme.

* **Normalisation** (E and H): `fold` (case, punctuation, phrases without spaces), `porter`, `snowball`, `lemma`
  (morphy, nouns first; phrases WordNet knows stay one lemma; no morphy on tokens of ≤ 3 characters), `+colloc`
  (WordNet noun collocations in the text added as tags), `+acr` (canonical acronym tag from WordNet's own table: 540
  acronyms with 633 expansions, e.g. CPU, GPS, PIN, ETF, GPA; an acronym that is also an ordinary word counts only when
  written in capitals in the text), and sense canonicalisation: `first` (first-sense synset), `wsd` (the synset whose
  gloss is closest to this memory's text), `usense` (the user's dominant sense), `lemma+first` / `lemma+usense`
  (lemma kept, synset added); post-hoc `wsdn` / `usensen` (noun senses only).
* **Matching** (S and H, lemma tags): WordNet relations `syn` (shared synset, G = 1), `+hyp1` / `+hyp2` (hypernym
  within 1 or 2 steps, G = 0.8^d), `+mero` (G = 0.5), `+der` (derivation / pertainym / participle, G = 0.8), `+sim`
  (similar / also, G = 0.8), `allrel`, each with senses `first`, `cap3` (any of the first three) or `usense`; and
  `gloss` (gloss-embedding cosine, max over sense pairs) at tau 0.70–0.90 with the same sense modes. Baselines: T,
  K+T, E, H and T1's S (`tagemb`, bare tag-string cosine) at 0.8 / 0.9.

### Evaluation

* **Pair recall** as T1 (`tam/tags/evaluate.py`): best rank of an other-side memory in the neighbour list of any
  memory of either side; ties by fixed random orders averaged over 10 seeds; denominator all pairs. BEAM: the 80
  pairs on both store sets (75 / 77 covered). LongMemEval-S: per knowledge-update question of the 78 P2 users, side
  A = has_answer turns of the earlier evidence session, side B = the later session (by session time); 70 questions
  have evidence in two sessions (6 abstention questions have none, 2 one turn), **59 covered**.
* **Honest selection**: within each family the configuration with the best MRR on the odd users is scored on the
  even users and vice versa; pooled cross-fitted values. Everything else in-sample, labelled so. Paired bootstraps
  (10,000; pooled over the store sets with a BEAM question as one cluster, since it appears in b1 and p2).
* **Link diagnostics**: share of labelled pairs whose sides gain a new lexical link against the share of all
  memory pairs of the same users.
* **Tag-pair precision**: 20 random linked tag pairs per matcher (18 WordNet / gloss matchers, 326 distinct pairs
  over the three sets; then 11 definition and tag-string matchers, 196 pairs), shown blind with one context sentence per tag; same / broader-narrower / part-whole / related / unrelated;
  shares weighted by inverse inclusion probability (a pair drawn for one matcher counts for every matcher linking it),
  bootstrap intervals. Two annotator agents (the same model, independent runs): agreement 0.94, κ 0.92, same-vs-not
  0.99 on the newly labelled items (0.92 / κ 0.89 on the earlier 394-pair sample).
* **Top-1 precision**: 40 random memories of b1 and 40 of lme (seed 23), top-1 neighbour under T, H and H/wsd, 121
  distinct pairs blind; T1's rubric (same attribute of the same thing / related / unrelated), "when unsure, related";
  two annotators (agreement 0.975, κ 0.94).
* **Missed pairs**: the closest cross-side memory pair under H for each covered pair H does not rank first (86),
  blind, labelled by how the shared thing is named.
* **AUC** of same vs not on Stage 3's 103 judged links, T1's 72 blind pairs and N1's 120 blind pairs.

## Results

### Pair recall: baselines

| Store set | Score | r@1 | r@5 | r@10 | MRR |
| --- | --- | ---: | ---: | ---: | ---: |
| b1 | T | 0.350 | 0.700 | 0.775 | 0.506 |
| b1 | E | 0.465 | 0.775 | 0.800 | 0.584 |
| b1 | **H** | **0.490** | 0.762 | 0.825 | **0.600** |
| b1 | H with T1's S0.8 | 0.515 | 0.725 | 0.812 | 0.607 |
| p2 | T | 0.350 | 0.637 | 0.688 | 0.482 |
| p2 | E | 0.385 | 0.688 | 0.750 | 0.518 |
| p2 | **H** | **0.388** | 0.662 | 0.762 | **0.518** |
| p2 | H with T1's S0.8 | 0.400 | 0.700 | 0.762 | 0.538 |
| lme | T | 0.686 | 0.743 | 0.814 | 0.717 |
| lme | E | 0.669 | 0.757 | 0.786 | 0.706 |
| lme | **H** | **0.700** | 0.757 | 0.814 | **0.732** |

b1 and p2 reproduce T1 (0.600) and P2 (0.518) exactly. LongMemEval's pairs are easy for text cosine: the evidence
sessions are the only ones on their topic in a haystack of unrelated chats.

### Pair recall: lexical families (H forms; MRR)

| Family | b1 best in-sample | b1 cross-fitted − H | p2 best in-sample | p2 cross-fitted − H | lme best in-sample | lme cross-fitted − H |
| --- | --- | --- | --- | --- | --- | --- |
| normalisation | wsd 0.614 | −0.017 [−0.042, +0.003] | lemma+colloc+acr 0.524 | −0.005 [−0.023, +0.014] | lemma+first 0.734 | −0.005 [−0.021, +0.006] |
| WordNet relations | syn+sim, user sense 0.605 | −0.007 [−0.022, 0.000] | syn+hyp1, cap3 0.524 | −0.001 [−0.007, +0.004] | allrel, first 0.733 | −0.002 [−0.004, 0.000] |
| gloss embedding | user sense @0.75 0.605 | −0.004 [−0.009, 0.000] | cap3 @0.7 0.524 | −0.006 [−0.028, +0.017] | first @0.7 0.733 | −0.008 [−0.025, +0.003] |
| all lexical | wsd 0.614 | −0.011 [−0.032, +0.004] | lemma+colloc+acr 0.524 | −0.012 [−0.035, +0.009] | lemma+first 0.734 | −0.005 [−0.021, +0.006] |
| post-hoc noun-first WSD | wsdn 0.615 | −0.007 [−0.028, +0.007] | usensen 0.520 | +0.002 [0.000, +0.006] | usensen 0.732 | 0.000 |
| **H (reference)** | **0.600** | | **0.518** | | **0.732** | |

E and S forms (tags without text cosine) stay below H except on b1 (E/lemma+colloc 0.616, E/wsd 0.601; 39 of 50
E/S forms beat E there, 14 on p2, 5 on lme); all rows per set in `runs/lex/report.md`.

**Pooled** (230 pairs; cluster bootstrap):

| Configuration | MRR | − H MRR [95%] | − H r@1 [95%] |
| --- | ---: | --- | --- |
| H (T1) | 0.612 | | |
| Porter / Snowball stemming | 0.614 | +0.002 [0.000, +0.007] | +0.004 [0.000, +0.013] |
| lemma + first-sense synset | 0.614 | +0.003 [−0.006, +0.012] | +0.009 [−0.009, +0.026] |
| WSD synset tags (H/wsd) | 0.613 | +0.001 [−0.014, +0.016] | 0.000 [−0.027, +0.027] |
| lemma + collocations + WordNet acronyms | 0.613 | +0.001 [−0.006, +0.009] | +0.004 [−0.009, +0.021] |
| WordNet synonyms, user sense | 0.612 | +0.000 [−0.001, +0.002] | 0.000 |
| all WordNet relations, user sense | 0.613 | +0.002 [−0.002, +0.007] | +0.004 [0.000, +0.013] |
| synonyms + hypernyms ≤ 2, first 3 senses | 0.611 | −0.001 [−0.010, +0.009] | +0.004 [−0.009, +0.021] |
| gloss ≥ 0.8, user sense | 0.612 | 0.000 [−0.001, +0.002] | 0.000 |
| **cross-fitted best lexical H, per store set** | **0.602** | **−0.010 [−0.019, −0.002]** | |
| T | 0.562 | −0.050 [−0.082, −0.018] | −0.066 [−0.114, −0.018] |

Lemmatisation, folding and WordNet's acronyms change almost no pair (H/lemma has H's MRR on all three sets: pseudo-tags are
already singular nouns, real tags rarely differ only by inflection). WSD moves 27 pairs on b1 (18 up, 9 down, mostly
by one rank) by re-weighting, not by new links: per-occurrence WSD by embedding cosine is itself noisy. It gives
"project" the verb sense *communicate vividly* in 158 of 264 b1 occurrences, "user" *a person who takes drugs* in
2,207 of 3,275, "flask" *the quantity a flask will hold* in 20 of 22 on p2; 22% of a b1 user's WordNet tags split over two or more
senses (17% p2, 11% lme). The same embedder that cannot calibrate bare words cannot pick senses either.

### Why H misses pairs: the ceiling for any lexicon (blind, 86 pairs)

| How the shared thing is named | b1 | p2 | lme | all |
| --- | ---: | ---: | ---: | ---: |
| the same words (or plain inflections / derivations) | 18 | 30 | 0 | **48** |
| not the same thing as extracted (a goal vs a fact; two different trips) | 10 | 10 | 10 | **30** |
| **different words with the same meaning** (a lexicon could connect them) | 3 | 1 | 0 | **4** |
| only through inference or world knowledge | 3 | 1 | 0 | **4** |

The 48 same-word misses lose to other memories that share as many words (the user's project name, "budget",
"probability"); the 30 not-same are extraction gaps (the labelled message produced a different fact). Only 4 of 86
(5%) are vocabulary problems, and WordNet knows none of the four pairings.

### Where lexical links fall

Share of labelled pairs whose two sides gain a new link (two different lemma tags linked; links already given by a
shared tag excluded) against the share of all memory pairs of the same users:

| Matcher | b1 labelled · all pairs | p2 labelled · all | lme labelled · all |
| --- | --- | --- | --- |
| WordNet synonym, user sense | 0 / 75 · 0.36% | 1 / 77 · 0.26% | 1 / 59 · 0.13% |
| WordNet synonym, first 3 senses | 1 / 75 · 1.2% | 1 / 77 · 0.91% | 4 / 59 · 0.51% |
| hypernym ≤ 1, user sense | 4 / 75 · 2.2% | 5 / 77 · 2.8% | 6 / 59 · 0.91% |
| hypernym ≤ 2, first 3 senses | 23 / 75 · 15.9% | 15 / 77 · 12.5% | 22 / 59 · 7.2% |
| meronym, first 3 senses | 1 / 75 · 0.85% | 1 / 77 · 0.32% | 2 / 59 · 0.28% |
| derivation, first 3 senses | 4 / 75 · 1.3% | 0 / 77 · 1.2% | 1 / 59 · 0.40% |
| gloss ≥ 0.8, first 3 senses | 7 / 75 · 6.0% | 2 / 77 · 5.2% | 10 / 59 · 2.3% |
| WordNet collocation in text | 7 / 75 · 0.80% | 1 / 77 · 0.62% | 3 / 59 · 0.12% |
| WordNet acronym (new links only) | 5 / 75 · 2.3% | 3 / 77 · 2.4% | 0 / 59 · 0.03% |

On BEAM, broad matchers land on labelled pairs about as often as on any pair of the user (lift 1.5–2.4 for
hypernyms, 0.5–1.6 for glosses at 0.8). On LongMemEval the lift is 5–40, because a haystack of unrelated chats makes any topical
link rare — but there text cosine already finds those pairs. The specific links (collocations, adjective
similarity) touch 1–7 pairs that mostly already share the words they are made of ("cover letter", "conditional
probability"). The WordNet acronym links on BEAM are "PM" (3 PM) and "AI": times of day and a topic word.

### Tag-pair precision (blind, 326 pairs, annotator A; B's "same" shares within ±0.02, other columns ±0.05)

Weighted shares of the linked tag pairs (`runs/lex/tagpairs_v2/scores.json`; `scores_b.json` for annotator B):

| Matcher | linked pairs | same [95%] | broader / narrower | part | related | unrelated |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| WordNet synonym, user sense | 201 | **0.43** [0.32, 0.55] | 0.07 | 0.01 | 0.28 | 0.20 |
| WordNet synonym, first 3 senses | 534 | 0.25 [0.17, 0.34] | 0.08 | 0.01 | 0.28 | 0.39 |
| hypernym ≤ 1, user sense | 1,166 | 0.03 [0.00, 0.08] | 0.30 | 0.00 | 0.23 | 0.44 |
| hypernym ≤ 2, first 3 senses | 6,511 | 0.02 [0.00, 0.07] | 0.12 | 0.00 | 0.34 | 0.52 |
| meronym, user sense | 116 | 0.07 [0.00, 0.17] | 0.00 | 0.53 | 0.27 | 0.13 |
| derivation, user sense | 334 | 0.41 [0.26, 0.56] | 0.08 | 0.00 | 0.31 | 0.20 |
| similar / also, first 3 senses | 31 | 0.03 [0.00, 0.10] | 0.05 | 0.00 | 0.47 | 0.45 |
| gloss ≥ 0.80, user sense | 859 | 0.16 [0.10, 0.23] | 0.10 | 0.00 | 0.44 | 0.30 |
| gloss ≥ 0.85, user sense | 328 | 0.35 [0.25, 0.45] | 0.08 | 0.01 | 0.31 | 0.25 |
| gloss ≥ 0.90, user sense | 215 | 0.41 [0.30, 0.53] | 0.07 | 0.01 | 0.30 | 0.21 |
| T1 tag-string cosine ≥ 0.80 (b1, p2; earlier sample) | 4,401 | 0.10 | 0.16 | 0.00 | 0.46 | 0.29 |
| T1 tag-string cosine ≥ 0.85 (earlier sample) | 1,300 | 0.17 | 0.24 | 0.00 | 0.53 | 0.06 |
| T1 tag-string cosine ≥ 0.90 (earlier sample) | 299 | 0.40 | 0.04 | 0.00 | 0.48 | 0.07 |

**Definitions against bare words** (a third sample, 196 pairs over all three sets with T1's tag-string cosine now
on LongMemEval too; 42 labels reused, 154 new; annotators A / B, κ 0.86; `runs/lex/tagpairs_v3/`):

| Matcher | linked pairs | same A / B | broader / narrower | related | unrelated |
| --- | ---: | --- | ---: | ---: | ---: |
| LLM definition cosine ≥ 0.80 (tags WordNet lacks, BEAM) | 376 | 0.16 / 0.16 | 0.17 | 0.66 | **0.00** |
| LLM definition cosine ≥ 0.85 | 144 | 0.36 / 0.37 | 0.19 | 0.42 | **0.00** |
| LLM definition cosine ≥ 0.90 | 50 | 0.41 / 0.44 | 0.37 | 0.22 | **0.00** |
| gloss or LLM definition, user sense, ≥ 0.85 | 478 | 0.30 / 0.26 | 0.14 | 0.34 | 0.20 |
| gloss or LLM definition, user sense, ≥ 0.90 | 265 | 0.38 / 0.38 | 0.17 | 0.20 | 0.23 |
| gloss, user sense, ≥ 0.90 | 215 | 0.38 / 0.36 | 0.12 | 0.20 | 0.29 |
| WordNet synonym, user sense | 201 | 0.38 / 0.36 | 0.10 | 0.21 | 0.28 |
| T1 tag-string cosine ≥ 0.80 (all three sets) | 17,176 | 0.04 / 0.02 | 0.16 | 0.34 | 0.42 |
| T1 tag-string cosine ≥ 0.85 | 5,414 | 0.11 / 0.05 | 0.16 | 0.49 | 0.17 |
| T1 tag-string cosine ≥ 0.90 | 1,282 | 0.40 / 0.27 | 0.15 | 0.36 | 0.04 |

The local model's definitions, written for the tag as used in one of the user's sentences, are the only matcher
with no unrelated links: they never confuse senses. But what they link is mostly related, not the same thing
("weather app" / "openweather", "goodread" / "reading goal", "storytelling" / "storytelling technique"); at the
threshold where "same" reaches 41% they link only 50 tag pairs in all.

Without a sense choice WordNet synonymy is noise ("java" / "coffee" for java moss, "pop" / "soda" for Funko Pop,
"pct" / "percentage" for the Patent Cooperation Treaty, "custom" / "habit"); with the user's dominant sense it
matches a 0.9 bare-word cosine with more unrelated links. Derivation is "same" when it only changes word class
(validate / validation). Hypernymy is almost never the same thing and gives the broader / narrower relation only a
third of the time. Embedded definitions are no better calibrated than the bare words at the same number of links.

### Top-1 precision (blind, 80 memories)

| Score | same (A / B) | related (A) | unrelated (A) | same share A [95% CI] |
| --- | ---: | ---: | ---: | --- |
| T | 16 / 18 | 60 | 4 | 0.20 [0.13, 0.30] |
| H (T1) | 17 / 19 | 58 | 5 | 0.21 [0.14, 0.31] |
| H/wsd | 16 / 18 | 59 | 5 | 0.20 [0.13, 0.30] |

A second sample with the definition matcher (`runs/lex/blind_v3/`, 40 b1 + 40 p2 memories, seed 23; 65 labels
reused, 78 new; the two annotator runs agree on every new item):

| Score | same (A / B) | related (A) | unrelated (A) |
| --- | ---: | ---: | ---: |
| T | 21 / 23 | 58 | 1 |
| H (T1) | 20 / 22 | 57 | 3 |
| H/wsd | 18 / 20 | 59 | 3 |
| H, gloss or LLM definition ≥ 0.8, user sense | 20 / 22 | 57 | 3 |

The definition matcher changes the top-1 neighbour of 6 of 80 memories, WSD of 19; the definition matcher's six
carry H's labels, WSD loses three "same" neighbours and gains one.

(First sample: b1: H 13 / 40, lme 4 / 40. These annotators are stricter than T1's, which had H at 16 / 40 on another b1 sample.)
H/wsd changes the top-1 neighbour of 12 of 80 memories; 11 keep their label, one "same" becomes "related".

### Can lexical knowledge judge "same thing"? (AUC on independent labels)

| Score | Stage 3 judged links (103, 65 same; within-slot) | T1 blind (72, 23 same) | N1 blind (120, 19 same) | both blind sets (192, 42 same) |
| --- | --- | --- | --- | --- |
| T (text cosine) | **0.72** [0.61, 0.82] | **0.86** [0.74, 0.94] | **0.84** [0.73, 0.93] | **0.85** [0.79, 0.91] |
| H (T1) | 0.68 [0.57, 0.77] | 0.75 [0.63, 0.86] | 0.81 [0.70, 0.90] | 0.79 [0.72, 0.86] |
| H/wsd | 0.70 | 0.78 | 0.82 | 0.80 |
| H/lemma+colloc | 0.68 | 0.76 | 0.83 | 0.81 |
| H, gloss ≥ 0.85, user sense | 0.68 | 0.75 | 0.81 | 0.79 |
| H, gloss or LLM definition ≥ 0.85 | 0.69 | 0.74 | 0.81 | 0.79 |
| H, T1 tag-string S0.8 | 0.67 | 0.74 | 0.79 | 0.77 |
| E (tags alone) | 0.64 | 0.67 | 0.75 | 0.72 |

Text cosine remains the best same-thing judge; every tag score, lexical or not, dilutes it. (The N1 column uses the
first blind sample, `runs/lex/blind/`; 119 of its 121 items are those of the post-fix `blind_v2`.)

### Examples (`runs/lex/examples.md`; rank of B in A's neighbour list / of A in B's, seed-0 ties)

| Case | T | H | H/wsd | + LLM acronyms | gloss / LLM definition ≥ 0.85 | T1 tag-string S0.8 |
| --- | --- | --- | --- | --- | --- | --- |
| b1: "never implemented two-factor authentication" → "will enable 2FA" (contradiction) | 3 / 16 | 16 / 64 | 13 / 54 | **4 / 14** | 16 / 64 | 43 / 79 |
| b1: "implemented two-factor authentication" → "review the implementation of 2FA" | 3 / 3 | 13 / 43 | 11 / 26 | **6 / 8** | 13 / 43 | 41 / 46 |
| p2: the same pair on P2's real tags (`two factor authentication` vs `2fa`) | 4 / 2 | 8 / 18 | 6 / 9 | 4 / 7 | **4 / 10** | 7 / 11 |
| b1: "7 mentees" → "the 5 women she mentored" (labelled update) | 2 / 3 | 24 / 21 | 30 / 17 | 25 / 21 | 25 / 21 | 37 / 23 |
| b1: "never deployed the app" → "error deploying to Render.com" (contradiction) | 77 / 24 | 81 / 28 | 71 / 29 | 81 / 28 | 81 / 28 | 83 / 43 |
| p2: the same contradiction | 46 / 31 | 4 / 5 | 4 / 5 | 4 / 5 | 4 / 5 | 4 / 6 |
| b1: dashboard API 300ms → 250ms (update) | 2 / 2 | 1 / 2 | 2 / 2 | 1 / 2 | 1 / 2 | 1 / 2 |
| p2: homepage response time → dashboard API response time (different things; lower is worse) | 3 / 5 | 4 / 10 | **2** / 10 | 4 / 13 | 4 / 10 | 6 / 10 |

Found by lexical knowledge: the 2FA pairs, through the LLM acronym table (WordNet has no "2FA") or, on real tags, an
LLM definition. Missed by everything lexical: "mentees" / "mentored" (B1's pseudo-tags of the "5 women" memory are
`user, portfolio, integration`: there is no tag to match; text cosine has it at 2), and "never deployed" vs a Render
error on B1 (the never-claim's tags are `budget, tracker, project, deployment, status`, generic for this user). The
merge problem is untouched: WSD even moves the homepage response time closer to the dashboard API time (rank 4 → 2),
because "response time" has one sense.

## TypeDB (`tam/lex/lex.tql`, `tam/lex/lex_wsd.tql`, `tam/lex/db.py`, `scripts/lex_typedb.py`)

Database `lex` on this experiment's own instance (`var/lex`, ports 39329 / 32329); numbers in `runs/lex/typedb.json`
(the pre-fix run is kept as `typedb_prefix.json`).

```
word (lemma_form @key) ──sense (sense_key @key, sense_rank)── synset (synset_id @key, gloss, pos, gloss_embedding HNSW)
                           └─derivation (member x2)─┘          ├─hypernymy (hyponym, hypernym; rel_kind "instance")
                                                               ├─meronymy (part, whole; part | member | substance)
                                                               └─similarity (member x2; similar | also)
tag_concept (tag @key) ──tag_lemma── word         user_space ──tag_sense (space, concept, synset)── synset
memory (mem_id, mem_text, tag*, mem_embedding HNSW) ──mem_synset (item, synset)      sense_use (space, synset; tag_idf)
lex_edge (space, member x2; lex_sim)              tag_use (space, concept; tag_idf)
fun hypernyms($s) -> {synset}        fun hypernyms_within($s, $k) -> {synset, integer}
fun lex_step($s) -> {synset}         fun lex_neighbourhood($s, $k) -> {synset}       fun tag_mass($m)   fun wsd_mass($m)
```

**Load.** All of OEWN 2025+ as data in 156 s (given-row batches of 2,000): 120,564 synsets, 152,459 words, 212,659
senses, 101,994 hypernymy, 22,312 meronymy, 13,063 similarity, 45,443 derivation links (each symmetric link once),
12,784 gloss embeddings. B1's 20 users: 4,106 memories, 26,697 lemma-tag ownerships, 2,375 tag concepts (1,972
linked to a word), 5,390 per-user IDF rows, 4,827 per-user senses, in 4 s.

**Functions against Python** (200 random synsets reachable from the tags; idle server):

| Function | equal | median | p90 | p99 |
| --- | ---: | ---: | ---: | ---: |
| `hypernyms` (recursive closure) | 200 / 200 | 1.8 ms | 2.7 | 5 |
| `hypernyms_within(·, 2)` (path lengths; min per ancestor) | 200 / 200 | 0.9 ms | 1.1 | 1.3 |
| `lex_neighbourhood(·, 1)` (any relation, either direction) | 200 / 200 | 1.2 ms | 1.8 | 3.7 |
| `lex_neighbourhood(·, 2)` | 200 / 200 | 3.7 ms | 9.7 | 33 |

**Sense disambiguation as a vector lookup.** Per memory, one query joins its tags to their WordNet word, the first
three senses by rank and their gloss embeddings, and scores them against the memory's text vector sent from the
client (bound shape: the gloss embedding is bound before the search, so it is an exact cosine per bound vector);
the client takes the argmax per tag. **24,606 / 24,606** occurrences get Python's sense (max cosine difference
3.5e-7); 4.3 ms median per memory (p99 24 ms).

**H/wsd, the best variant, as TypeQL** (memories link to the chosen synsets; per-user IDF over canonical keys:
`sense_use` for synsets, `tag_use` for tags WordNet does not know; H = 0.5 · weighted Dice + 0.5 · text cosine);
top-10 against Python on 200 seeded memories:

| Form | top-10 equal (up to ties) | median | p90 | p99 |
| --- | ---: | ---: | ---: | ---: |
| one pipeline: A's mass (`wsd_mass`); every memory B of the user with its text cosine (bound search); shared IDF over a three-branch disjunction (synset / unknown tag / zero); B's mass the same way; H; sort; limit | **200 / 200** | 476 ms | 599 | 684 |
| two requests: masses stored (computed by `wsd_mass` in TypeDB); shared-key join from A outward with the cosine of those candidates; plus the top 10 by cosine; the client keeps the best 10 of the union (exact: a memory sharing nothing scores 0.5 · T) | **200 / 200** | 169 ms | 215 | 272 |
| split: E alone over the canonical keys (77 ms; 44 ms in an earlier run) + cosine of all the user's memories (29 ms); the client blends | **200 / 200** | 106 ms | 129 | 154 |

**The hypernym variant with the closure function** (S over lemma tags; G = 1 for the same user sense, 0.8^d for a
hypernym within 2): per-user `lex_edge`s are built by TypeQL itself (`let $y2, $d in hypernyms_within($y1, 2); let
$v = 0.8 ^ $d; insert ...`, 11 s for 20 users) and equal Python's G, every edge and value, for **20 / 20** users; S
as T1's three-branch soft pipeline over those edges: top-10 equal for **200 / 200** memories, 89 ms median (p99 211).

**Gloss lookup through the HNSW index** (two-stage global search, the query vector from the client): synsets whose
gloss embedding is within cosine 0.8 / 0.9 of a sense's gloss, 200 queries against brute force over the 12,784
vectors: recall **1.000** at both thresholds, 6.1 / 5.4 ms median. Glosses are well separated: a gloss has on
average 1.7 neighbours (itself included) at ≥ 0.8 among all reachable synsets, against 11% of bare tag-word pairs
at ≥ 0.7 in T1.

**TypeQL pitfalls found** (worth adding to server/README.md; the first is pinned by `tests/test_lex_server.py`):

* **Variables local to one branch of a disjunction are not part of its answers**, so rows that differ only in such a
  variable collapse. A `sum` over `{ ...synset $y... } or { ...tag $t... }` counted equal IDF values once:
  `wsd_mass` returned 24.58 instead of 40.04 for a memory whose 12 keys carry 9 distinct values. Bind the
  distinguishing variable under one name in every branch (`$k`: a synset in one branch, a tag concept in the other).
* A branch that leaves such a shared variable unbound (a zero branch `{ let $v = 0.0; }`) is rejected (REP44
  "variable 'k' must be bound"); bind it to something unique per row (here the candidate memory itself, through its
  key: `$b has mem_id $x; $k isa memory, has mem_id $x;`; `is` cannot be used inside a disjunction).
* An attribute type cannot share a label with a relation type (`similarity` the WordNet relation vs a score
  attribute: SVL2).
* `given` variables are dropped by a `reduce`, so the text-cosine search must sit before the reduce and be carried
  through its `groupby`.

## Bugs found and fixed (all numbers above are after the fixes)

A review pass (separate agent, read-only, brute-force checks) and the TypeDB parity checks found:

* **Sense order across parts of speech was alphabetical** (the XML's entry order): "patent" → *open* (adjective)
  first, "weather" → *weather side*, 3–4% of tag occurrences had no noun sense among the first three. Fixed
  (`ordered_entries`); every sense-based number rerun (results, diagnostics, a new tag-pair sample reusing 46
  earlier labels, the blind top-1 sample reusing 119 of 121, TypeDB). The conclusion did not move (pooled H/wsd
  +0.004 before in this run's logs, +0.001 after).
* morphy on short tokens ("js" → "j", "css" → "cs", "ios" → "io"): skipped for ≤ 3 characters; morphy depended on set
  iteration order ("enrolled" → enrol or enroll by process): sorted; sense rank in TypeDB must follow the
  de-duplicated sense order ("KB" / "kB" merged under "kb").
* Acronyms that are ordinary words ("pin", "bar", "it") no longer map from lower-cased tags; the diagnostics' acronym
  row excludes pairs that already share the tag.
* Process: a watcher that waited on the LLM process id with `kill -0` never fired because the finished process
  stayed a zombie (re-parented to an init that does not reap); 90 minutes of the LLM window were lost, which is why
  LongMemEval tags have no definitions.
* Verified correct by brute force: `relation_G` and `gloss_G` (140 real tags, 0 mismatches), meronymy direction,
  hypernym distances, the tag-string S baseline (reproduces T1's S0.8 exactly), pair ranks (T1's), cross-fitting,
  LongMemEval side order, the tag-pair inclusion probabilities, the non-vacuity of the parity checks.

## Local-LLM knowledge (after 03:45 UTC)

`scripts/lex_llm.py`, the local qwen3:30b-a3b-instruct-2507 on the Mac through Ollama (no paid API), two calls in
flight, strict JSON schema, every request and reply cached in `runs/lex/llm_calls.jsonl` (289 calls, 184K prompt /
91K completion tokens, 14 s median per call). Each term is shown with one memory text that uses it, so the answer is
for the sense the user's chats use.

* **Acronyms** (`runs/lex/acronyms.json`): 264 tags of 2–6 characters written in capitals in their sentence and not
  in WordNet's own table → **156 expansions** (14 calls, 4 minutes): 2fa → two-factor authentication, api,
  seo, aes, anova, apa, aria, apm; plus some noise (product codes: "1512ga" → "coway ap-1512ga", "8l" → "lens",
  "10c3" → "10 choose 3"). Merged with WordNet's table (540 acronyms, 633 expansions) as the `acr2` normalisation.
* **Definitions** (`runs/lex/definitions.json`): one sentence of at most 20 words for **1,819 BEAM tags WordNet does
  not know** (122 calls, 33 minutes) and **2,286 BEAM tags it does** (153 calls, 18 minutes): "flask" → *a lightweight
  web framework for Python*, "dashboard" → *a visual interface displaying key data and metrics*, "2fa" → *a security
  method requiring two forms of authentication*. Variants: `defn` (gloss of the user's sense for WordNet tags, the
  LLM definition for the others, "tag: definition" embedded) and `llmdef` (the LLM definition for every tag that has
  one). **LongMemEval tags got no definitions**: the 6,527 LongMemEval tags WordNet lacks would have taken about
  two more hours at the measured rate (1,819 tags in 33 minutes), and a watcher bug (waiting on a zombie process id) cost 90 minutes of the window,
  so LongMemEval runs `acr2` only; its `defn` is the gloss matcher.

| Variant (H forms, MRR) | b1 | p2 | lme | BEAM pooled (160) − H [95%] |
| --- | ---: | ---: | ---: | --- |
| H (T1) | 0.600 | 0.518 | 0.732 | (0.559) |
| lemma + LLM acronyms (`acr2`) | 0.604 | 0.515 | 0.732 | 0.000 [−0.004, +0.004] |
| gloss or LLM definition ≥ 0.75, user sense | 0.603 | 0.531 | 0.731 (gloss only) | +0.008 [−0.004, +0.023] |
| gloss or LLM definition ≥ 0.85, user sense | 0.599 | 0.526 | 0.732 (gloss only) | +0.003 [−0.001, +0.011] |
| LLM definition for every tag ≥ 0.75 | 0.607 | 0.527 | — | +0.008 [−0.013, +0.031] |
| LLM definition for every tag ≥ 0.85 | 0.599 | 0.524 | — | +0.003 [−0.001, +0.009] |
| T1's bare tag-string S ≥ 0.8 | 0.607 | 0.538 | 0.731 | +0.014 [−0.014, +0.042] |

(In-sample; the cross-fitted family selections are −0.004 to +0.003 against H, `runs/lex/report_llm.md`.) Where
definitions link labelled pairs they do so with high lift on P2's real tags (definition ≥ 0.85: 8 of 77 labelled
pairs against 0.9% of all pairs; T1's tag strings ≥ 0.85: 22 of 77 against 8.4%) — "two factor authentication" /
"2fa", "reference" / "citation", "writing block" / "writing time" — but those pairs mostly already rank near the top
through shared words and text cosine, so MRR moves by ≤ 0.01. The 2FA pair itself: H rank 16 → 4 with the LLM
acronym table (b1), 8 → 4 with acronyms or definitions (p2); text cosine alone has it at 3–4.

**In TypeDB** (`tam/lex/lex_llm.tql`, `scripts/lex_typedb.py llmdata`): the 789 acronym / expansion pairs (WordNet's
633 plus the model's 156, 1,445 words, the missing ones added as words without senses) as an `abbreviation (short,
long)` relation with its source; the definitions of B1's 2,375 tag concepts as `tag_definition` with an HNSW-indexed
`definition_embedding`. A global definition lookup (two-stage, cosine ≥ 0.85) finds every tag brute force finds
(recall 1.000 on 200 queries) in 3.7 ms median.
