# EL1 handoff (state at checkpoint)

DONE (2026-11-09): all steps finished, see docs/EL1.md and runs/el1/results.json. Earlier state:

Done:
- Prereg frozen: runs/el1/prereg.json (sha256 of tam/el1/design.txt, UTC time inside). Written before any result. Note: the HARM sentence in the design text is garbled; intended meaning: HARM = other-question E-T interval wholly below -1.0 at a (budget, slice) pair, or target E-T interval wholly below 0.
- Code: tam/el1/arms.py, tam/el1/design.txt, scripts/el1_run.py.
- BEAM 100K rows complete: var/el1/rows_beam_100k.jsonl (20 users, P2 stores, arms T, E/C/Es/Cs at slices 2000/4000, budgets 8192/32768).
- BEAM 1M: probe (10 questions) works from cache; rows_beam_1m.jsonl currently holds only the probe and must be regenerated.

Next:
1. .venv/bin/python scripts/el1_run.py --dataset beam_1m --stores runs/e2c/stores/change   (run in background)
2. Write scripts/el1_analyze.py: user-clustered bootstrap (10,000, seed 0) of E-T, C-T, E-C on target categories (event_ordering, summarization, multi_session_reasoning) vs others, per budget/slice, pooled and per dataset; role coverage; truncation share; strict (Es/Cs) arms. Output runs/el1/*.json.
3. Write docs/EL1.md with verdict (PASS / NO EFFECT / HARM per prereg bar) and recommendation.
Known issue: total list cap of 100 items means 4000-token slices of C can crowd out T entirely; report it, optionally add a post-hoc line-cap sensitivity (label post hoc).
Usage at start: 34% weekly.
