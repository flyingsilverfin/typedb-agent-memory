# UB1 handoff (updated as work proceeds)

* Prereg frozen 2026-11-10T01:00:07Z (runs/ub1/prereg.json). Items built (var/ub1/items/R1..R5.jsonl).
* Run: `flock var/mac_chat.lock .venv/bin/python scripts/ub1_run.py R1 R2 R3 R4 R5` (resumable; rows in var/ub1/answers, compute in runs/ub1/compute.json). Log var/ub1/run.log.
* Next: extraction (subset runs/ub1/subset.json; XS by sonnet subagent, XL local), analysis script scripts/ub1_analyse.py, docs/UB1.md results.
* 01:26 UTC: R1 done (1527 s compute; judge dominates, ~9 s/call; estimate ~8000 s total). X-strong extraction files done (var/ub1/x_strong; the subagent skimmed parts of 16 long prompts). X-local queued (var/ub1/xlocal.log). A chain script runs `ub1_extract.py items` then `ub1_run.py XS XL` after X-local; log var/ub1/chain.log.
* 02:48 UTC: R1-R5 done, 6456 s compute (R1 1527, R5 2609). X-local extraction and XS/XL runs chained (var/ub1/chain.log). Then: ub1_analyse.py, write results into docs/UB1.md.
* 03:45 UTC: ALL DONE. Results in docs/UB1.md section 4-7; metrics runs/ub1/metrics.json.
