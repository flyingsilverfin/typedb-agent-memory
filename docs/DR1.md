# DR1: local dress rehearsal of the served service (2026-11-07)

**Status.** Pre-registered before any answer was read (hash and time in `runs/dr1/prereg.json`). Results: section 2 (written after the run).
Local stand-in models only: every number is directional and is **not** an AML score.

<!-- PREREG-START -->
## 1. Pre-registration (frozen)

**Questions.** (1) Do the default-off flags `TAM_TAIL_PACK` (pack) and `TAM_DATES` (dates) of docs/SH1.md help the reader's answers when the
service is used as AML uses it (Add, then Search over HTTP)? (2) Where does today's service (S0) stand against InvMem's public code with our
embedder (A1, docs/STAGE2.md)? Same reader and judge for every arm.

**1.0 Looked at before the freeze.** Question metadata (dataset, category, user) to draw the sample; the service's Search replies (ids, token
counts, how many lists differ between configurations, id-to-message mapping checks); A1's lists (token counts); the timing fields of a
4-question pilot outside the sample (S0, PACK, CTRL, DATES, BOTH, A1; 692 s of model compute; answers, scores and judge replies not read).
Pilot facts that set the design: prefill is about 285 tokens/s at 30k, so a 30k prompt costs about 100 s; an arm whose prompt shares a
prefix with the previous call on the same question (PACK, CTRL, BOTH after S0) costs 1 to 35 s, so all arms are run question by question in
the order S0, PACK, CTRL, DATES, BOTH, A1 with one reader call at a time. After the pilot the sample was enlarged and all datasets moved
to the larger budgets (below); no answer was involved. The session was interrupted at about 13:28 UTC and resumed at 19:00 UTC; two
capture files that were null-padded by the crash were deleted and re-captured, TypeDB data re-verified (section 2.5).

**1.1 Models and scoring.** Reader `qwen3:30b-a3b-instruct-2507-q4_K_M`, judge `qwen3:14b-q8_0`, Ollama on the Mac, temperature 0, thinking off.
Prompts and judges are Tier 1's (AML's templates, docs/TIER1.md): binary CORRECT/WRONG for LoCoMo-Refined and LongMemEval-S, batched rubric
judge for BEAM, event ordering by `final_score`. s_i x100. Reader or judge errors are retried (3 rounds), then score 0 and are flagged; a
sensitivity analysis drops them. Every call is cached (`var/dr1/work/llm_calls.sqlite`), so identical prompts give identical answers.

**1.2 System and arms.** TypeDB 3.14.1 `--development-mode.enabled=true` (gRPC 58629, HTTP 59629, `var/dr1`), one database holding all four
datasets in full (565 users, 333,587 messages, 49,575 Adds), ingested over HTTP with token auth by the service (port 8320), real
embedder with the shared cache. Search: `top_k` 100, `fit` assembly, vectors only, user-turn prior on. Arms (the list the reader gets):
S0 flags off; BOTH `TAM_TAIL_PACK=1 TAM_DATES=1`; PACK pack only (BEAM 1M); DATES dates only (group T); CTRL token-matched control for the pack
(BEAM 1M): S0's list with its last item extended by random messages of the same user that no S0 item and no pack line holds, as `[date] content`
lines, to the pack's token count (seeded by question id); A1 InvMem commit 31ab7bf, its own defaults, exact 320-token chunk vectors
(0 parent-vector fallbacks), 100 items.

**1.3 Budgets.** Service `TAM_ANSWER_BUDGET` and reader budget (whole prompt, o200k, items dropped whole from the end, same rule for A1):
30,000 for LongMemEval-S, BEAM 100K, BEAM 1M; 24,000 for LoCoMo-Refined (Qwen/o200k is 1.16 there; 32,768-token context). The shipped default
is 32,768; 30,000 is the largest that fits the local context. Context overflows are flagged (`context_fallback`).

**1.4 Sample.** 137 questions, seed 20261107 (`scripts/dr1_sample.py`, `runs/dr1/sample.json`), strata dataset x category, abstention its own
category: LoCoMo 44 (temporal 28, single-hop 6, multi-hop 6, open-domain 4); LongMemEval-S 31 (temporal-reasoning 10, abstention 6, knowledge-update 4,
multi-session 4, single-session-user 3, -assistant 2, -preference 2); BEAM 100K 30 (temporal 5, event ordering 5, abstention 4, contradiction 3,
information extraction 3, 2 each of the other five); BEAM 1M 32 from 12 of its 35 users (abstention 4, temporal 4, 3 each of the rest). Groups: T = LoCoMo
temporal, LongMemEval temporal-reasoning, BEAM temporal_reasoning (47); O = event ordering (8); R = explicit recall (17); ABS = abstention (14).
Nested order, chunks of 8.

**1.5 Statistics.** Arm A minus arm B paired by question; 95% percentile interval from a user-clustered bootstrap (10,000, seed 20261107);
sign test. Contrasts: BOTH-S0 (flags), S0-A1 (standing), BOTH-A1 (exploratory); secondary PACK-S0, CTRL-S0, PACK-CTRL, DATES-S0. "Overall" is the unweighted mean
over an over-sampled mix, not a population estimate. Exploratory: effect among changed prompts, by change in evidence inside the prompt.

**1.6 Bars (`scripts/dr1_analyse.py`).** Dates: group T mean difference >= +8 with lower bound > 0 (also the LoCoMo-temporal cell). Pack: BEAM 1M >= +3, lower > 0.
Overall >= +3, lower > 0. Credible harm: any gated stratum (datasets, T, R, ABS, categories with n >= 8) whose whole interval is below 0. Labels: WIN (bar met, no credible harm); BAR MET BUT HARM CHECK FAILS;
DIRECTIONAL (point reaches the bar, interval includes 0); HARM; NO EFFECT RESOLVED. Point estimates below -5 are listed as a watch list and do not change a label.
S0 vs A1: AHEAD (lower > 0), BEHIND (upper < 0), NON-INFERIOR (lower > -5), else UNRESOLVED. The single-flag contrast decides a flag when its arm covers >= 25 (T) / >= 20 (BEAM 1M) questions, else BOTH.
PACK-CTRL > 0 reads as content, PACK ~ CTRL > S0 as length, PACK ~ CTRL < S0 as length harming.

**1.7 Recommendation rule.** ON by default only for WIN. HOLD for DIRECTIONAL or NO EFFECT RESOLVED without credible harm (this run does not support default-on; offline evidence decides). OFF for HARM or credible harm.

**1.8 What n resolves.** With discordance d = 0.25, SE ~ 100*sqrt(d/n): overall (137) 4.3, LoCoMo (44) 7.5, BEAM 1M (32) 8.8, T (47) 7.3, R (17) 12, ABS (14) 13; the minimum effect detectable at 80% power is 2.8 SE: overall ~12, T ~20, BEAM 1M ~25. The +3 bars cannot be met with an interval above 0 unless the true effect is several times larger. The run can show large effects and gross harm, not small gains.

**1.9 Compute and cuts.** Model compute = load + prompt evaluation + generation of uncached calls (docs/CO1.md Amendment 1). All arms run in chunk order until compute >= 27,000 s (checked before each chunk); the analysis set is the whole chunks finished. Pilot (692 s) is extra; total target ~8 h, hard cap 11 h. Mac jobs run under `flock var/mac_chat.lock`.

**1.10 Operations.** Recorded: ingest throughput and wall time per dataset, Add latency, retries, failures, digest verification; Search p50/p95/p99 over HTTP (1 and 8 in flight); TypeDB and service memory and disk; restarts; TypeDB restart time and replay identity; docs/SERVICE.md contract check (scripts/contract_check.py) on BOTH and S0 (25 checks, no FAIL expected). Bars: 0 failures, 0 digest mismatches, flags-on p99 <= 1.5x flags-off.

**1.11 Not tested.** AML's handling of a 5,700-token item; the paid reader; 117,760 tokens; the shipped 32,768 budget itself; A1 under AML's real budget.
<!-- PREREG-END -->

## 2. Results (analysis run once, 2026-11-08 after the run; section 1 unchanged)

All numbers are judged accuracy x100 with local stand-in models: **directional, not AML scores.**

### 2.1 What ran
Main run 19:30 to 03:11 UTC: 17 of 18 chunks, **136 of 137 questions** (LoCoMo 43, LongMemEval-S 31, BEAM 100K 30, BEAM 1M 32; 69 users; T 46, O 8, R 17, ABS 14), all six arms.
**Mac model compute: 27,497 s main + 692 s pilot = 28,189 s = 7.83 h** (cap 11 h; the 27,000 s cut was passed by one chunk). No reader error and no context fallback in any arm; one BEAM 1M temporal question has a judge-parse failure in S0 and A1 (scored 0, as are its other four arms; the driver does not retry parse failures and the analysis has no sensitivity block for them; dropping it moves BOTH-S0 to +3.85, S0-A1 to -3.20, PACK-S0 to -1.44, DATES-S0 T to +15.56, labels unchanged).
Compute per question (s): S0 26 (LoCoMo) to 117 (BEAM 100K); BOTH 16 to 77; A1 11 to 77; PACK/CTRL ~39 (prefix reuse).
Mean prompt tokens (o200k): S0 19.9k, BOTH 23.6k, A1 14.2k, PACK/CTRL 29.7k (BEAM 1M). BOTH's prompt differs from S0's on 131 of 136 questions.

### 2.2 Verdicts against the pre-registered bars
| Contrast | Stratum | Mean [95% CI] | n | Label |
|---|---|---|---|---|
| BOTH - S0 | overall | +3.8 [-3.9, +11.4] | 136 | DIRECTIONAL |
| BOTH - S0 | T (dates) | +15.2 [-2.9, +31.9] | 46 | DIRECTIONAL |
| DATES - S0 | T | +15.2 [0.0, +29.4] | 46 | DIRECTIONAL (lower bound 0.0, not above 0) |
| DATES - S0 | LoCoMo temporal | +29.6 [+7.1, +51.9] | 27 | WIN (cell bar +8) |
| BOTH - S0 | BEAM 1M (pack) | -1.7 [-5.8, 0.0] | 32 | NO EFFECT RESOLVED |
| PACK - S0 | BEAM 1M | -1.4 [-8.0, +5.0] | 32 | NO EFFECT RESOLVED |
| CTRL - S0 | BEAM 1M | -2.2 [-5.3, +0.8] | 32 | (control) |
| PACK - CTRL | BEAM 1M | +0.8 [-7.2, +7.7] | 32 | content vs length unresolved |
| S0 - A1 | overall | -3.2 [-8.3, +2.1] | 136 | UNRESOLVED |

By dataset, S0 - A1: LoCoMo -7.0 [-17.1, +5.0], LongMemEval -3.2 [-16.1, +6.5], BEAM 100K -1.4 [-11.4, +6.0], BEAM 1M +0.4 [-9.2, +9.0] (all UNRESOLVED); groups: R +4.4 (non-inferior), O +9.7 [-0.4, +25.0] (non-inferior), T -4.4, ABS -7.1 [-21.4, 0.0]. Arm means overall: S0 45.3, BOTH 49.1, A1 48.5.
Labels rest on edges: BOTH-S0 LongMemEval-S and ABS have upper bound exactly 0.00 and BEAM 1M +0.02, so HOLD rather than OFF depends on bootstrap ties at zero; DATES-S0 T lower bound is exactly 0.0, so it is not a WIN.
**Recommendation (rule 1.7): dates HOLD, pack HOLD** (neither WIN, no credible harm in the single-flag contrasts).

### 2.3 Reading it
* **Dates** help where DT1 said: LoCoMo temporal +29.6 (10 better, 2 worse), the only cell that clears its bar. They do not help elsewhere: LongMemEval temporal-reasoning -10 (0 better, 1 worse), BEAM 0. BOTH on LongMemEval-S is -12.9 [-29.0, 0.0] with LongMemEval abstention -33 (0 / 2) and preference -50 (0 / 1); these small cells touch 0 and appear in BOTH, not DATES. The pack is the more likely cause: on the harmed abstention and preference questions BOTH's prompt is 7k to 10k tokens longer than S0's while dates add about 250 tokens; BOTH-DATES on T is 0.0 [-9.4, +8.3] and the LongMemEval temporal -20 splits between dates (-10) and the pack on top. Dates on abstention was not run, so it cannot be excluded. Watch list (point < -5): LongMemEval-S, ABS (-14.3 [-35.7, 0.0]), LME temporal-reasoning.
* **Pack**: no gain and a point-estimate dip on BEAM 1M (-1.4; CTRL, the same tokens of random messages, -2.2), so the extra 20% context is at best neutral for this reader. SH1's recall gain was small here (evidence in prompt 0.932 to 0.939 overall, BEAM 1M +0.7 points, not +3.4); the 6 BOTH questions that gained evidence averaged -5.7 [-18.8, +1.5] and the 3 PACK ones on BEAM 1M +1.8. PACK-CTRL is unresolved.
* **Versus InvMem**: nothing resolved either way; overall S0 trails A1 by 3.2 (interval includes 0 and +2); LoCoMo is the weakest dataset for S0 (-7.0) and BEAM 1M the closest (+0.4). S0 at 24k to 30k leads on explicit recall and event ordering, not significantly.
* **Resolution** (observed): overall SE ~3.9 (MDE ~11); a dataset (n 30 to 43) SE 1 to 8 for BOTH-S0 (BEAM mostly identical scores) and 4 to 6 for S0-A1. The +3 bars could not be cleared with an interval above 0 except by a large effect, as pre-registered.

### 2.4 Recommendation
Do not turn either flag on by default on this evidence. Dates: the LoCoMo temporal gain is large and credible, the cost elsewhere (LongMemEval, abstention) is unresolved and sits in BOTH rather than DATES alone; turning it on is a reasonable bet only if the target mix is LoCoMo-like, and a larger LongMemEval/abstention check should come first. Pack: no answer benefit shown; keep off.

### 2.5 Operations (full detail in `runs/dr1/ingest_*.json`, `capture_*.json`, `ops_restart.json`, `contract_*.json`)
* **Ingest over HTTP** (full corpora, 565 users, 333,587 messages, 49,575 Adds, embeddings from cache, 8 users in flight): LoCoMo 11 s (35 Adds/s, 522 msg/s); BEAM 100K 14 s (78/s, 420); BEAM 1M 230 s (62/s, 326); LongMemEval-S 899 s (38/s, 275). Add p50/p99: 0.19/0.34, 0.08/0.17, 0.11/0.20, 0.19/0.40 s. Retries 0, failures 0, digest mismatches 0 (also on a full idempotent replay after the interruption: 0 mismatches). Chunk embedding for A1 ran at 18.5 texts/s on the Mac (55,358 texts, 2,989 s; `a1_embed.json` was overwritten by the idempotent resume run, which embedded 0).
* **Search over HTTP** (one at a time, top_k 100): BEAM 1M @30k p50/p99 S0 328/420 ms, BOTH 371/473 ms (1.13x); 8k-budget captures 2,282 Searches each: S0 200/245 ms, BOTH 219/262 ms; 8 in flight p50/p99 279/494 ms. First Searches after a restart are slow (up to 3.3 s). 0 failures, 0 retries in 6,722 recorded Searches. Machine load average was ~11 on 10 cores when checked at the start (not recorded afterwards). Flags-on p99 was 1.13x (30k) and 1.07x (8k) of flags-off, inside the 1.5x bar.
* **TypeDB**: RSS 2.2 GB and data 3.7 GB (+0.8 GB sidecar) after the full ingest; service RSS 350 MB. Restart: 6 s to ready, service 5 s, first Search 629 ms, 35 of 35 replies identical to the earlier capture.
* **Contract checks** (docs/SERVICE.md, 25 checks) on BOTH and S0: 25 PASS, 0 FAIL each. Restarts: one session interruption (no data lost), about a dozen service restarts for configurations (not counted exactly), one TypeDB restart test.

### 2.6 Deviations and disclosures
* After the pilot and before the freeze the sample grew 126 to 137 and budgets moved from 8,192 to 24,000/30,000 (section 1.0); chunk 17 (1 question) was not run because the cap was reached; analysis set 136.
* The first 8k captures (`*_8192`, full pools) were used for operations numbers only.
* The pilot drew 5 questions; the BEAM 100K one was not run (4 were). Review fixes (Fable): judge-parse disclosure, LongMemEval attribution toward the pack, evidence-recall wording, SE range, ops wording; headline numbers all reproduced.
* Items and rows are written ASCII-escaped because Tier 1 splits files with `str.splitlines`.
* No amendment after the freeze other than the logged interruption note (no answers read).
* Limits: one local reader and judge, small n, over-sampled mix, A1 read at the same local budget (its lists average 14k tokens), 5,700-token pack items untested against AML.

### 2.7 Commands
`scripts/dr1_ingest.py`; `scripts/dr1_sample.py`; `scripts/dr1_a1.py embed|search`; `var/dr1/run_captures{,2}.sh` (`scripts/dr1_serve.sh`, `scripts/dr1_capture.py`); `var/dr1/run_contract.sh`; `scripts/dr1_items.py`; `scripts/dr1_prereg.py freeze|amend`; `flock var/mac_chat.lock scripts/dr1_run.py --primary-arms S0,PACK,CTRL,DATES,BOTH,A1 --primary-seconds 27000`; `scripts/dr1_ops.py restart-check`; `scripts/dr1_analyse.py`. Row files: `var/dr1/work/answers/`.
