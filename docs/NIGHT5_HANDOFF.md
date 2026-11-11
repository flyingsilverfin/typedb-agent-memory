# NIGHT5 handoff (updated after each step)

* Started 2026-11-11 03:00 UTC. Budget about 8 h Mac compute (hard cap 10 h). Shared code: `tam/night5/common.py` (stall-protected chat: client timeout 600 s, 3 attempts, `var/night5/stalls.jsonl`, stalled calls (> 400 s Ollama-side) excluded from the work counter; reuses tam/night4 unchanged), own cache `var/night5/llm_calls.sqlite`.
* TypeDB (NIGHT3 copy `var/night3`, dev mode) and the service on 8330 (TAM_DATES on, budget 30000) are running for captures; stop at the end: `bash var/night3/serve.sh stop; bash var/night3/serve.sh typedb-stop`.
* **VG2 started** 03:10 UTC; prereg frozen 03:10:09 (`runs/vg2/prereg.json`); caps main 13,000 s, big 4,000 s (work seconds). Rows var/vg2/{main,big}/answers.
* EV2 prepared (sample, S1 captures, items) but not run; its prereg is frozen only after VG2 finishes (no EV2 answer exists yet).
* **VG2 DONE: NOT CONFIRMED.** Main (146 of 248 questions finished prefix, 182 analysed incl. unchanged zeros): VG-S1 targets +6.65 [+0.61, +12.62] n 109 (14 up, 5 down); controls +0.86 [-5.2, +6.85] n 73. VG-gated: targets +6.65 [+1.24,+12.27], controls -0.59 [-6.14,+4.75]. Big budget (30,000) subset: targets +6.25 [0.0,+17.1] n 20, controls +9.1 [0,+23] n 11. Work 13,067 + 4,048 s, no stalls. Details docs/VG2.md (results section to be written).
* **EV2 DONE: NO EFFECT** (65 targets, 27 controls; cap 12,000 s hit, 12,202 s work, no stalls). Reviewer pending.
