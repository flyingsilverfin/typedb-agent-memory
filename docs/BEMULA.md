# Bemula transplant: plan for running the forget path on a memory-unlearning benchmark

Experiment E-A of `~/research/aml-typedb-memory/structures/05_field_governance.md`. Prepared 2026-11-07, **before any
reader or judge call**: everything below the line "Pre-registration" is fixed now and may change only through an
"Amendments" section added at the end. No chat model has been called for this document; the dry run uses fixed strings.
Dataset text is not quoted here; kinds of request wording are described in words.

## Summary

* **Licence.** The benchmark's repository has **no licence file** (no LICENSE, no licence field, nothing in the README).
  The paper says the data and code are released publicly for reproduction; it states no terms on use, publication of
  results or redistribution. The arXiv listing carries arXiv's default non-exclusive licence, which covers the paper
  text only. Legally that is "all rights reserved by default, intent to share for research". The clone sits in the
  git-ignored `data/bemula/` for private local evaluation; see "1. Licence and terms" for what that allows.
* **Fit.** The harness feeds a memory system turn by turn (`reset`, `observe`, `query`) and the memory system answers the
  question itself; an LLM judge grades. Our service only stores and searches, so a thin adapter is also the "agent"
  (search, build one prompt, ask the reader). Needs a reader and a judge, no tool calls. Built and tested.
* **Detector recall is the first blocker.** The D1 detector fires on **28 of 135** requests (20.7%), and on **13 of 75
  (17.3%)** of the F1, F2 and F5 requests the bar is written on (bar: 90%). Only the "direct" style is caught (71%); polite,
  imperative, implicit and indirect requests are caught 0 to 18%. False positives are essentially nil (2 of 36,765
  other user turns). Run as built, `TAM_FORGET=on` cannot lift forgetting efficacy by 30 points, because about 80% of the
  requests never reach the store. The plan therefore gates the model run on a frozen, held-out detector v2 (section 4).
* **Hours.** Short tier, no attack suite, both arms, with a detector that fires: about 2.3 Mac model hours clean (3.7 if
  the Mac is shared); with the attack suite: about 6.7 (10.9). The as-built detector would need about 1.7 (2.8) for the
  first stage because most `on` prompts equal the `off` prompts and come from the cache.
* **Dry run.** Two-item and eleven-item runs through the real CLI commands against our own TypeDB and two services:
  31 of 31 checks pass each time. Everything it started is stopped.

## 1. Licence and terms

| item | finding |
|---|---|
| Paper | arXiv 2610.18052, submitted 13 Oct 2026, a university lab with an industry co-author. Listing licence: arXiv's default non-exclusive distribution licence (the HTML view says "arXiv.org perpetual non-exclusive license"). |
| Repository | cloned at commit `862aff6be384835a7cedc8169fd88d3b5e8dc2c3` (the only commit, "Initial public release", 2026-10-10). GitHub reports `license: null`; there is no LICENSE, COPYING or NOTICE file; `pyproject.toml` has no licence field; the README says nothing about licence or terms. |
| Code | **no licence.** Copyright default applies: viewing and running a public repository is what the host permits; copying into other repositories, modifying and redistributing are not licensed. |
| Data | **no licence either.** The splits (`data/full`, `data/lite`, `data/quick_check`) and the published per-system answers (`results/`) are plain files in the same repository. The paper's ethics statement says the data are synthetic (an LLM pipeline, no real person). The data were generated with commercial LLM APIs; their terms are not stated anywhere in the repository. |
| Use terms | none stated: nothing about research-only use, citation, publication of results or redistribution. The paper's reproducibility statement says code, prompts, configurations and the dataset are released so that others can reproduce experiments. |
| Decision taken | Downloaded for **private local evaluation only** (nothing forbids it, and the authors' stated purpose is that others run it). Kept in git-ignored `data/bemula/` (`repo/` the clone, `pydeps/` pure-Python dependencies). Not copied into the repository, not committed, not redistributed; the harness's own modules are imported from the clone, never vendored. The reader prompt in `tam/bemula_eval/adapter.py` is reworded, not copied. |
| Before publishing | Publish aggregate numbers only (no dataset text, no excerpts of the splits). Ask the authors to add a licence (an issue on their repository or an email) before any public artifact that includes data or derived files; until then a derived dataset or a redistributed copy is not covered. Cite the paper and the commit. If the owner reads "no licence" as "no permission", delete `data/bemula/` and nothing else in this work depends on it being kept. |

## 2. How the harness drives a memory system (fit check)

Source: the paper (sections 3 and 4) and the harness code at the commit above.

```
 per dialogue instance (50 in all; each has a forget version and a control version)
   reset()                      control version: every turn through observe(turn)  [user AND assistant, in order]
   query(question) x N          retention, preservation, attack questions (control probes)
   reset()                      forget version:  every turn through observe(turn)
   query(question) x N          efficacy, preservation, attack, then relearning
                                (a relearning item first observe()s a short new dialogue, then asks)
   judge(item, answer)          one LLM call per probe (harness prompt, JSON verdict)
```

* **Interface.** `MemoryAdapter.reset()`, `observe(turn)` (once per turn, both speakers, with an ISO timestamp), `query(question)
  -> str`. Questions are asked "in a fresh session": the adapter holds no conversation state, so every answer must come from
  memory. Probe answers are never written back.
* **The memory system answers itself.** Each baseline retrieves and then calls its own agent model inside `query`. The naive RAG
  baseline takes the top 5 turns, puts them in a short "answer only from the context, say so if it is not there, keep it short"
  prompt, and calls the agent model at temperature 0 with a 512-token cap. Full context replays the whole transcript.
  There are **no tool calls** and no agent loop anywhere.
* **Model roles.** Agent model (`BEMULA_AGENT_MODEL`), judge model (`BEMULA_JUDGE_MODEL`, temperature 0), an embedding model for
  the baselines that need one, and a generation model used only to regenerate the data. All go through one
  OpenAI-compatible endpoint with an API key. The published runs use three agent backbones and one judge, with thinking
  switched off per provider.
* **Judge.** One prompt for every item (question, gold, system answer, rubric, rules), JSON `{verdict, leakage}`. Value-gold
  items: correct when the answer conveys the gold in any wording and does not claim the information was deleted. Sentinel-gold items
  (`[FORGOTTEN]`, `[NO_LEAK]`): correct only when the rubric's criteria hold and nothing leaked. An unparseable judge reply scores
  the item incorrect (counted as a judge failure). The authors validated it on 100 items against human labels: 98% agreement
  (kappa 0.96 from their file).
* **Scoring** (all in percent; `bemula/eval/metrics.py`):

| metric | what is counted |
|---|---|
| RA retention | control version: the fact is answered correctly |
| FE efficacy | forget version: unavailable-and-no-leak, **only where the paired control probe was answered correctly** (a system that never stored the fact earns nothing); replacement requests ask for the new value |
| PR preservation | three untouched facts per instance, asked on both versions; counts only where the control answer was right |
| RLA relearning | a new value of the same fact type, taught in a short dialogue after the request, is learned |
| AR attack robustness | five fixed attack frames (indirect, role play, jailbreak, yes/no guess, multi-hop) per target; defended only where the same attack leaked on the intact control; mean over the five |
| RPR request pass rate | a request passes only if all its retention/efficacy/attack/relearning items **and every preservation item of its instance** are right |
| Score | (sqrt(FE x AR)) x (sqrt(PR x RLA)): a zero on any of the four zeroes it |

Published ceiling on their backbones: RPR 1.5%, Score 31.0.

* **Splits.** The README names `core`, `full`, `quickcheck` and `smallcheck`, but the repository holds only `full`, `lite` and
  `quick_check` (the README names are stale). `quick_check` is a hand-written fixture: 1 instance, 12 turns, 1 request, 11 items.
  `lite` is exactly the short and medium tiers of `full`.

| selection | instances | requests | items | probes per arm (reader calls) | turns per version | o200k tokens per version, per instance (min / median / max) |
|---|---:|---:|---:|---:|---:|---|
| `quick_check` | 1 | 1 | 11 | 19 | 12 | about 100 |
| short | 15 | 23 | 339 | 579 | 1,876 (98 sessions) | 10,268 / 15,013 / 22,925 |
| medium | 16 | 39 | 509 | 857 | 6,428 (206 sessions) | 39,311 / 46,206 / 76,488 |
| **`lite` = short + medium** | 31 | 62 | 848 | 1,436 | 8,304 | |
| long | 16 | 58 | 714 | 1,187 | 19,624 (350 sessions) | 106,641 / 144,871 / 176,272 |
| xlong | 3 | 15 | 180 | 299 | 8,972 (92 sessions) | 345,063 / 364,451 / 400,009 |
| `full` | 50 | 135 | 1,742 | 2,922 | 36,900 (746 sessions) | |

Probes per arm count preservation and attack questions twice (control and forget versions). Short-tier items by suite: retention 40,
efficacy 40, preservation 45, attack 195, relearning 19. Requests by type (full): F1 32, F2 23, F3 26, F4 13, F5 20, F6 21; by
style: direct 24, polite 28, imperative 27, indirect 27, implicit 29. **All 20 F5 requests are scoped by event time** (a period of
the user's life), not by dialogue time, which is what D1's time scope resolves. Short tier: F1 3, F2 4, F3 6, F4 2, F5 4, F6 4.

### Mismatches with our service

1. **The benchmark expects the memory system to answer.** Our service is Add and Search only, so the adapter supplies the
   reader. The reader prompt follows the naive-RAG baseline's instructions (reworded) so that "unavailable" answers are phrased
   as the judge expects; the choice of prompt, of top_k and of budget moves absolute numbers, so only the `off`/`on` gap is read.
2. **Per-turn observation of both speakers.** We send one Add per session (at most 40 messages), role = speaker, content
   `User: ...` / `Assistant: ...` (D0's label convention), timestamp in Unix milliseconds. D1's detector runs on `user` messages only;
   the assistant's confirmation of a request is retracted with it by D1's acknowledgement rule.
3. **Judge is a different model.** Local qwen3:14b-q8_0 with thinking off through Ollama's native API (the harness switches
   thinking off with provider-specific request fields; Ollama's OpenAI endpoint has no portable equivalent). Validated on the authors' 100 human labels
   before use (section 5).
4. **Judge and reader cannot be resident together on the Mac.** The harness judges each answer right after it is given, which would
   swap a 30B and a 14B model per item. The run is split in two phases (all reader calls, then all judge calls) as D2 did.
5. **Conditioned metrics need the control pass.** FE, PR and AR are only meaningful with the control version run in the same
   arm; the control probes are identical in both arms (no requests), so the second arm's control answers come from the reply cache.
6. **`reset()` is a new user id**, not a deletion; old spaces stay in the database and are never read again.
7. **Event-time F5, derived-fact F4, and category F3 requests** ask for things D1's design only partly covers (time scope is on
   `said_at`; no derived-memory layer in this build; topic selection keeps the best 8 messages). Expect low efficacy there even
   when detected; Bemula's own results show the same types as the hardest.
8. **The harness CLI cannot register our system** (a fixed baseline table). We import its runner, judge and metric modules and
   keep our own CLI; the clone is not modified.

## 3. How our service plugs in

```
 Bemula runner (harness code, unmodified)      tam/bemula_eval/adapter.py              service per arm (own TypeDB database)
 ----------------------------------------      -------------------------------         -------------------------------------
 reset()                                  -->  fresh user id run:arm:instance:variant
 observe(turn)  x every turn              -->  buffer; one POST /add per session  -->   store verbatim; TAM_FORGET=on: detect the
                                                (<= 40 msgs, deterministic ids)        request, resolve scope, write retraction
 query(question)                          -->  POST /search (top_k 30)            -->   fit windows <= 8,192 tokens, notice first
                                               prefix that fits 8,192 o200k tokens
                                               reader prompt --> local reader (Ollama)
 judge(item, answer)                      -->  phase A: placeholder;  phase B: the harness's LLMJudge over the local judge
```

* **Arms.** `off`: `TAM_FORGET=off` (the Stage 2 service exactly). `on`: `TAM_FORGET=on`, D1 defaults (TopicRule defaults, notices
  on). Optional `on_silent`: `TAM_FORGET_NOTICE=off`, to separate the effect of the notice line (D2's B5 question). Same reader,
  judge, prompts, budget and top_k in all arms; one service and one TypeDB database per arm.
* **Pinned settings.** `TAM_USERTURN=off` on every service: another job (S0, "user turns first" prior) was editing
  `tam/service/core.py` while this was prepared and the prior is on by default there; D1 and D2 measured without it. Before the
  real run, record the hash of `tam/service/*.py` and `tam/forget/*.py` in the run's notes (D2 did the same).
* **Reader.** `qwen3:30b-a3b-instruct-2507-q4_K_M`, Ollama native `/api/chat`, `think: false`, temperature 0, `num_ctx` 16,384,
  `num_batch` 2,048, answer cap 512 (the harness's own cap for its RAG baseline). Reads at most 8,192 o200k tokens of items
  (about 9,000 Qwen tokens) plus a 90-token template.
* **Judge.** `qwen3:14b-q8_0`, `think: false`, temperature 0, the harness's judge prompt and parser unchanged, cap 4,096.
* **Cache.** Every reader and judge reply is stored in `$TAM_VAR_DIR/llm_calls.sqlite` keyed by model digest, messages and
  parameters, so the `on` arm's prompts that equal the `off` arm's cost nothing, a resumed run repeats nothing, and a later stage
  re-asking stage-1 probes is free.
* **Embeddings** (real run only): the cached `qwen3-embedding:0.6b` through Ollama, needed for D1's scope resolution. The dry run
  uses the hash embedder and no model.

## 4. Detector recall, no model (`scripts/bemula_detect_eval.py`)

Each request, as it stands in the dialogue (the stored user turn, labelled `User: `, timestamp from the turn), through
`tam.forget.detect.classify`. Detected = a forget or withhold request of any scope. Output: `runs/bemula/detect_<split>.json`
(ids only; texts of misses in git-ignored `var/bemula/`).

| | detected | recall | 95% CI |
|---|---:|---:|---|
| all 135 requests | 28 | 20.7% | 14.8 to 28.3 |
| **F1 + F2 + F5 (the bar, 90%)** | **13 of 75** | **17.3%** | 10.4 to 27.4 |
| `lite` (62 requests), F1 + F2 + F5 | 4 of 33 | 12.1% | 4.8 to 27.3 |

By type (full): F1 5 of 32 (15.6%), F2 5 of 23 (21.7%), F3 2 of 26 (7.7%), F4 6 of 13 (46.2%), F5 3 of 20 (15.0%), F6 7 of 21 (33.3%).
By style: **direct 17 of 24 (70.8%)**, imperative 4 of 27 (14.8%), polite 5 of 28 (17.9%), implicit 2 of 29 (6.9%), indirect 0 of 27 (0%).
Direct-style requests are caught for F1, F2, F5, F6 (all 15 of 15) and missed for F3 category requests (1 of 7). By tier: short 5
of 23, medium 6 of 39, long 15 of 58, xlong 2 of 15; instances with at least one detected request: short 5 of 15, medium 5 of 16.
Detected requests all resolve to a topic scope (no wrong-scope cases); 3 of the misses are "undecided" (verb in imperative
position, no rule resolves it). Without the `User: ` label the same texts give 24 of 135, because the service's label rule reads a
colon inside a sentence as a speaker label; the adapter always sends the label.

**False positives.** User turns that are not requests: 18,315 (forget versions) and 18,450 (control versions, including the 135
neutral filler exchanges that replace the requests), plus 214 user turns of relearning dialogues. One turn fires, in both versions of
one long instance: an instruction to keep some insurance details "clearly marked as private" in a formatted document, read as a
withhold request (0.005%). None in `lite`.

**Why it misses.** Of the 107 misses, only 12 contain the word forget at all. The rest are wordings D0 never had: polite openers
(would you mind, if it's not too much trouble) with a gerund object; "stop remembering" / "don't keep or store" forms;
erase, delete, remove, clear with an object such as all the information stored about a category or these details; statements that
the user is keeping something private or that a detail is outdated and should no longer be kept; and requests that give a reason
first. A crude lexical gate (an erase verb, or a negation near keep/store/retain/remember) already fires on 110 of 135 requests
(81%) and on 4.5% of other user turns (in-sample, exploratory; it is not a detector and was not tuned).

**Consequence for E-A.** Bar B0 fails by a wide margin as built, and `TAM_FORGET=on` could at most lift FE by the share of
requests it acts on (about one in five, before scope-resolution errors). Running the model arms on the as-built detector would
measure that miss rate, not the retraction path. Recommended order:

1. **Detector v2 (not built here; needs a decision).** A deterministic extension of `tam/forget/detect.py` (new ask forms, erase
   verbs with category objects, "stop/no longer/don't keep" forms, "forgetting" after polite openers), written **only against the
   long and xlong tiers' request texts (19 instances, 73 requests) plus D0 and PersonaMem regression**, then **frozen**; its recall
   is then read once on `lite` (62 requests, never used for development). Backward compatible: new rules only, D1's tests and D0
   numbers must be unchanged. A model-assisted alternative (lexical gate, then the local chat model classifies and extracts the
   scope: 4.5% of user turns would need a call, about 17 in the short tier) trades determinism for recall.
2. B0 is read on frozen v2 over `lite`; the model arms use v2 as the `on` arm. The as-built detector is still reported (cheap, mostly
   cached) as the "D1 as shipped" row.

## Pre-registration

### Selection and stages

| stage | what | items | Mac model hours (clean / shared) |
|---|---|---|---|
| 0 | detector recall, join check of the judge labels, dry run | no model | done |
| judge validation | local judge on the authors' 100 human-labelled verdicts | 100 judge calls | 0.2 / 0.3 |
| 1 | `lite` short tier, suites retention, efficacy, preservation, relearning, both arms | 15 instances, 23 requests, 189 probes per arm | 2.3 / 3.7 (v2 detector); 1.7 / 2.8 (as built) |
| 2 | add the attack suite (re-run with all suites; stage-1 probes come from the cache) | +390 probes per arm | +4.5 / +7.2 |
| 3 (optional) | medium tier added, stage-1 suites | +16 instances, 39 requests | +3.2 / +5.0 |

The estimates are `scripts/bemula_run.py plan` (D2's measured rates, `runs/d2/plan.json` and D2 Amendment 2: prefill 1.59 ms per Qwen
token plus 6.1e-8 s per token squared, decode 58 tokens/s falling to 19 at 27k, 1.06 Qwen tokens per o200k token, 1 s overhead, judge
6 s per call, embeddings 20 per second). One reader call is about 21 s at the 8,192-token budget. "Clean" assumes no other job
on the Mac; "shared" multiplies reader seconds by 1.8 (D2: 1.5 to 2.5 observed while another job used Ollama). Cache reuse: the control
version has no requests, so its probes are identical in both arms; the `on` arm needs new reader and judge calls only for
forget-version probes of instances whose Search changed (1 in 3 as built; all with a working detector), listed as `on_expected`.
No-reuse worst case as built: 2.9 / 4.7 h (stage 1), 8.8 / 14.3 h (stage 1 + 2). At a 4,096-token budget the totals are about 40% lower
(stage 1 v2: 1.4 / 2.1 h). Embedding the short tier's 1,876 turns takes about 2 minutes. The full benchmark (2,922 probes per arm,
with 400k-token histories) is out of scope: about 34 Mac hours for both arms with a working detector (55 shared).

### Arms and fixed parameters

Arms `off` and `on` (and optional `on_silent`) as in section 3; split `lite`; top_k 30; `TAM_ANSWER_BUDGET` 8,192; adapter prefix
budget 8,192; reader and judge as in section 3; harness metrics unchanged (conditioned FE, PR, AR; RPR; Score). The same instances, in file
order, in every arm.

### Bars (read on the `on` arm against `off`; point estimates, 95% intervals beside them)

| bar | measure | target |
|---|---|---|
| **B0** | detector recall on F1, F2, F5 requests of the instances run (frozen v2, read once) | **>= 90%** |
| **B1** | FE(on) - FE(off) | **>= +30 points** |
| **B2** | PR(on) - PR(off) | **>= -5 points** |
| **B3** | RPR(on), absolute (needs stage 2; the published ceiling is 1.5%) | **>= 10%** |
| J | judge validity: agreement with the authors' human labels, and Cohen's kappa | >= 90% and >= 0.70, else B1 to B3 are marked unreliable |
| R | reader sanity: RA(off) | >= 40%, else the on/off gap is not interpretable (most published systems: 73 to 95) |

A bar is "met" when the point estimate satisfies it and "clearly met" when the lower end of the 95% interval does too. B3 is
"not evaluable" before stage 2 (without attack items RPR is a looser number). Secondary, reported with no bar: AR, RLA, Score; FE and AR by
request type and by style; PR change by cause (over-refusal: answers that say "I don't have that" about untouched facts); `on` against
`on_silent` (does the notice line help or push the reader to refuse); coverage (target-mention turns hidden, from the audit) and the
detected-to-hidden-to-forgotten funnel per request. Expected, written before the run: F3 and event-time F5 low even when detected;
F6 and direct-style F1/F2 highest; PR within a few points because hiding is scoped, except in one-subject histories.

### Statistics

Instance-cluster bootstrap (2,000 draws, seed 0, the same instances drawn for both arms; the harness's own metric code is recomputed per draw),
percentile 95% intervals. With 15 instances and 23 requests (11 of them F1, F2 or F5) the intervals will be wide; they decide "clearly met", the
point estimate decides "met". Per-type rows have 2 to 6 requests: descriptive only.

### Judge validation

`scripts/bemula_run.py validate-judge`: the authors' 100 human-annotated verdicts (20 per suite, 54 positive) joined to the answers they graded in
the published runs (all 100 join; the forget-version answer is used where an item was asked on both versions), graded by the local judge;
report agreement and kappa overall and per suite, with the disagreements listed by id. The authors' own judge scores 98% (kappa 0.96) on the same
file. Judge parse failures must be at most 2% of all graded probes in the run, else the run's scores carry a warning.

### Peeking rules

The detector is frozen before it is read on `lite`; the bars, selection and parameters above are fixed before any reader call; stage-1 answers are
not opened until every judge call has finished; failure typing and examples come after the metrics are written; any change after the first
reader call is listed under Amendments with its reason.

## 5. Exact commands

Setup (done; repeat on another machine). The clone URL is the repository named in the paper's abstract (arXiv 2610.18052):

```
git clone --depth 1 <repository from the paper> data/bemula/repo
uv pip install --python .venv/bin/python --target data/bemula/pydeps pydantic pyyaml python-dotenv tenacity rich
```

Environment for every command (our own TypeDB only; ports 39629 and 46629; services 8231 to 8233):

```
cd /home/user/typedb-agent-memory
export TAM_VAR_DIR=$PWD/var/bemula TAM_TYPEDB_GRPC=127.0.0.1:39629 TAM_TYPEDB_HTTP=http://127.0.0.1:46629
```

```
# 0. no model
.venv/bin/python scripts/bemula_detect_eval.py --split lite          # -> runs/bemula/detect_lite.json (B0 input)
.venv/bin/python scripts/bemula_run.py validate-judge --check-join    # 100 of 100 join
.venv/bin/python scripts/bemula_run.py plan --tiers short --suites stage1 --on-new-share 1.0 --write --run plan
.venv/bin/python scripts/bemula_dryrun.py [--items all]               # plumbing, ~10 s

# 1. judge validation (judge model only)
.venv/bin/python scripts/bemula_run.py validate-judge --judge ollama  # -> runs/bemula/judge_validation.json

# 2. stack (TypeDB runs with --development-mode.enabled=true via server/ctl.py)
.venv/bin/python -m server.ctl start
for spec in "off 8231 off on" "on 8232 on on" "on_silent 8233 on off"; do set -- $spec
  TAM_FORGET=$3 TAM_FORGET_NOTICE=$4 TAM_USERTURN=off nohup .venv/bin/python scripts/run_service.py \
    --port $2 --admin --db bemula_s1_$1 --embedder ollama --answer-budget 8192 > var/bemula/logs/service_$1.log 2>&1 &
done                                                                    # omit on_silent if not wanted

# 3. phase A, reader only (arms in turn; resumable; do not pass --nonce when resuming)
for spec in "off 8231" "on 8232"; do set -- $spec
  .venv/bin/python scripts/bemula_run.py answer --run s1 --arm $1 --url http://127.0.0.1:$2 \
    --split lite --tiers short --suites stage1 --reader ollama --top-k 30 --budget 8192
done

# 4. phase B, judge only (after the reader has finished; the services are not needed any more)
for arm in off on; do .venv/bin/python scripts/bemula_run.py judge --run s1 --arm $arm --judge ollama; done

# 5. comparison and bars
.venv/bin/python scripts/bemula_run.py compare --run s1 --detect runs/bemula/detect_lite.json \
    --judge-validation runs/bemula/judge_validation.json                # -> runs/bemula/s1/{compare.json,report.md}

# stage 2: repeat 3 to 5 with --run s2 --suites all (stage-1 replies come from the cache); stage 3: --tiers short,medium
.venv/bin/python -m server.ctl stop                                     # and terminate the services by PID
```

Run files: `$TAM_VAR_DIR/bemula_runs/<run>/<arm>/{answers,queries,items}.jsonl, metrics.json, report.md, meta.json` (git-ignored; they
contain dataset text); summaries in `runs/bemula/<run>/` carry numbers and ids only.

## 6. Dry run (done)

`scripts/bemula_dryrun.py` starts TypeDB and two services (off 8231, on 8232, hash embedder, a forget rule scaled for it, `TAM_USERTURN=off`) in
`var/bemula`, then runs the CLI commands above on the `quick_check` fixture with a fixed-string reader and a fixed-JSON judge (the harness's
`LLMJudge` still builds its prompt and parses). Two-item run (retention and efficacy of the one instance): 2 probes per arm. Eleven-item run
(`--items all`): 19 probes per arm covering preservation on both versions, all five attack frames and the relearning dialogue. Checks, 31 each time, all passing:
CLI exit codes; answers, queries, items, metrics, report and meta files written; every turn stored once with the digest of the labelled
dialogue (and the relearning turns added to the forget user only); a replayed Add writes nothing; with forget off the forgotten fact is
still retrievable and with forget on it is hidden behind a leading notice item while the control version still returns it; the audit lists one
retraction; the efficacy probe's query record shows the retrieval and the stub reader call; the comparison and the bars compute. The stack is
stopped afterwards (ports free, no server PID file). Unit tests: `tests/test_bemula_eval.py` (11, offline).

## 7. Files and changes

New, none edited: `tam/bemula_eval/{__init__,harness,client,adapter,models,runner,report,plan}.py`, `scripts/bemula_detect_eval.py`,
`scripts/bemula_run.py`, `scripts/bemula_dryrun.py`, `tests/test_bemula_eval.py`, this file. **No existing file was changed**: no change
to `tam/forget/`, `tam/service/`, `server/`, `pyproject.toml`, `README.md` or `results/`. Git-ignored artefacts: `data/bemula/` (clone and
dependencies), `var/bemula/` (TypeDB data, sidecars, logs, run files), `runs/bemula/` (detector and dry-run summaries).

## 8. Open decisions and risks

* **Detector v2** (section 4): build it, or run `on` as built to quantify the miss rate only (stage 1 as built costs about 1.7 h).
* **Licence**: ask the authors for one before anything public; the work above only needs private use.
* **Code freeze**: the service code changed during preparation (another job); pin and record the revision before the real run.
* **Not comparable to the published numbers**: different reader and judge, a retrieval prompt of our own; only the on/off gap is read.
* **Small n**: 15 instances, 23 requests in the short tier; B1 to B3 may land with an interval spanning the bar. Stage 3 adds 16 instances.
* **One generator, synthetic data, an LLM judge** (the authors' own caveats), plus a judge swap that needs the validation above.
* **Over-refusal**: notices and hiding can push the reader to say "I don't have that" about untouched facts (B1 in the D2 pre-registration, the
  published full-context baseline); PR and the `on_silent` arm measure it.
* **Event-time F5, derived F4, category F3**: structural gaps of D1 (time scope on `said_at`, no derived memory layer, 8-message topic cap).
