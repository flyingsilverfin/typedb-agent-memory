# SM1 handoff (state at 2026-12-01 ~19:15 UTC)

**State: Phase 0 done, waiting on the model.** The power-guard gate passes (checked with `tam.sm1.lib.guard_status()`), but
`qwen3.8:27b` is not in `/api/tags` yet (only qwen3:14b-q8_0, qwen3:14b, the 30B-A3B reader, the embedder). No Mac chat call has been made.
No scored output exists, so the pre-registration is not frozen yet.

## Written (all model-free, tested only by running the prepare steps)
- `tam/sm1/lib.py`: gate check (read-only), work-seconds ledger (`runs/sm1/compute.json`, carries across restarts), cached chat wrapper that logs tokens, seconds, tok/s and thinking size per call to `var/sm1/calls/<task>.jsonl`.
- `tam/sm1/link.py`, `tam/sm1/tasks.py`: prompts, parsers and scorers for candidates 1 to 4 (PR1 and VF1 reuse the original prompts unchanged).
- `scripts/sm1_prepare.py` (run: `link`, `link_lme`, `tasks`): inputs under `var/sm1/inputs/` (dataset text), ids-only orders `runs/sm1/orders.json` (seeded; pilot items disjoint from scoring items), `runs/sm1/link_pools_summary.json`.
- `scripts/sm1_run.py <linkj|linkr|pr1|vf1|dg> --phase pilot|p1 --think on|off`: resumable, exits 4 if the gate is closed, 5 at cap, 6 if the model is missing. Caps in `runs/sm1/config.json` (pilot 300 s per task; Phase 1 sums to 12,900 s, so pilot 1,500 + Phase 1 12,900 = 4 h).

## Model-free facts found (for the prereg)
- LINK-J: 104 E2 links, 38 strict-right (36.5%, matches E2); 10 controls; 30 diagnostic items (10 used as pilot). Scoring order has 114 ids.
- LINK-R: 80 BEAM pairs, 74 covered by E1 stores; pool of 30 earlier memories by cosine holds the earlier memory for 64 of 80 (ceiling 0.80). Same-pool cosine baseline r@1 0.4375, MRR 0.529 (E1 published 0.500/0.620 with a different protocol).
- PR1: bar "evidence kept >= 0.90" is impossible as an absolute: the top 30 shown holds only 0.826 of gold on the 122 answerable questions (small model kept 0.416). Planned documented change: kept / available-in-top-30 >= 0.90 (small model 0.504), tokens cut >= 40% versus the S0 folder (small model 90%).
- DG: 182 duration questions; strong model matches events, code computes; direct-answer reference scored with the same +-1 rule.
- Candidate 5 (forgetting): no restatement labels exist and a labelling path would need an external annotator; plan is to record it as skipped.

## To resume
1. `curl http://host.docker.internal:11434/api/tags` shows `qwen3.8:27b`; re-check the gate.
2. Pilot (10 items each, think on and off) per task, in the background under `flock var/mac_chat.lock`, pid recorded, e.g. `nohup flock /home/user/typedb-agent-memory/var/mac_chat.lock .venv/bin/python scripts/sm1_run.py pr1 --phase pilot --think on > var/sm1/pilot_pr1_on.log 2>&1 &`.
3. Choose think mode per task from s/call and tok/s; write `think` into `runs/sm1/config.json`; write docs/SM1.md section 1 and `runs/sm1/prereg.json` (sha256 of scripts, `tam/sm1/*`, config, section 1); not yet written: `scripts/sm1_analyse.py` (bootstrap, users resampled), `scripts/sm1_prereg.py`, tests, Phase 2 arm code.
4. Then Phase 1 runs, analysis, Phase 2 for passing arms, Fable reviewer.

## Update 2026-12-01T20:46:06Z
Pilot done (3,126 s), prereg frozen (runs/sm1/prereg.json). Phase 1 running: driver var/sm1/p1_all.sh (pid in var/sm1/p1_all.pid, log var/sm1/p1_all.log), order linkj, linkr, pr1, vf1, dg; rows var/sm1/rows/p1_*.jsonl; resume = rerun the driver (resumable, caps carry). Then: .venv/bin/python scripts/sm1_analyse.py. Phase 2 addendum not yet written.

## Update 2026-12-02T05:23:36Z
Phase 1 finished (13,085 s incl. pilot): metrics runs/sm1/phase1_metrics.json (rerun scripts/sm1_analyse.py). Phase 2 prereg: runs/sm1/prereg_p2.json. Running (queued behind flock): var/sm1/p2_run.pid (RD1 reader/judge on BASE vs SM, rows var/sm1/p2/rows.jsonl, resume = rerun `scripts/sm1_p2_links.py run --max-minutes 300`), then var/sm1/p2_vf1.pid (VF1 extension). After: `scripts/sm1_p2_links.py report`, pooled VF1 analysis, write docs/SM1.md section 2 and 4, Fable review.

## Final state 2026-12-02T07:47:48Z
All SM1 work finished: Phase 1, Phase 2 (candidate 1), VF1 extension, Fable review (fixes applied, see docs/SM1.md section 5). No jobs running. Files: docs/SM1.md, runs/sm1/*.json, var/sm1 (rows with dataset text). Mac work: pilot 3,126 s + Phase 1 9,959 s + Phase 2 links 1,025 s + VF1 extension 4,290 s + the Phase 2 reader/judge run (about 4,500 s wall, not in the ledger).
