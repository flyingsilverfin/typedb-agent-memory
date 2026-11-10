# NIGHT3 handoff (updated after each experiment)

* Started 2026-11-10 04:30 UTC. Compute budget 8 h (cap 10 h). Shared helpers: tam/night3/{common,multi}.py, scripts/night3_prereg.py, scripts/night3_capture.py. Own TypeDB copy: var/night3 (env.sh, serve.sh; gRPC 60629, HTTP 61629, service 8330).
* **PR1 DONE** (07:45 UTC): NO EFFECT. Best model-free K10 BEAM +1.0 [-5.8,+8.3]; SEL -9.6 [-21.8,+3.1] (evidence kept 0.15 on BEAM), abstention +35.7 [14,64] on 14 q. K20 partial (32 q), T8192 not run (cap). Mac compute 11,040 s (3.07 h). Doc docs/PR1.md, runs/pr1/metrics.json.
* Next: DT3 (start TypeDB + service from var/night3/serve.sh, capture s0/dates, scripts/dt3_items.py, freeze, scripts/dt3_run.py), then QD1, VF1, then fable review of PR1+DT3.
* **DT3 DONE** (10:20 UTC): DATES WIN (primary +2.6 [0.0,+7.7], n 45), DG WIN (+4.4 [0.0,+11.4]); only 48 of 148 questions finished (cap), LoCoMo temporal n=3. Compute 9,449 s. Doc docs/DT3.md, runs/dt3/metrics.json. Cumulative Mac compute 20,489 s (5.69 h). TypeDB stopped.
* Next: QD1 (cap trimmed to 4,500 s to fit the night), VF1 (cap 3,000 s), then fable review of PR1+DT3.
* **QD1 DONE** (12:00 UTC): HARM by rule (controls -18.8 [-34.0,-4.4]; targeted +11.6 [-0.8,+27.1]); 48 of 54 questions. Compute 5,065 s. Cumulative 25,554 s (7.10 h). TypeDB stopped. Script label precedence fixed after first run (disclosed in docs/QD1.md 2.3).
* Next: VF1 (cap 3,000 s; with 7.1 h used this reaches ~7.9 h): sample runs/vf1/sample.json built; freeze, classify, run; then fable review.
* **VF1 DONE** (12:30 UTC): STOPPED by rule, classifier precision 0.727 (<0.8), recall 0.31; no reader calls. Exploratory LME-only precision 0.875. Compute 847 s. Cumulative 26,401 s (7.33 h).
* Next: fable review of PR1 + DT3, then final report.
* **Fable review DONE**: numbers reproduce; corrections appended to docs/PR1.md and docs/DT3.md (per-arm compute figures, SELT +8.1 not +5.4; DT3 lower bounds are 0.0 by construction since no question got worse, only 2 of 45 primary scores changed). ALL DONE. Total Mac compute 26,401 s (7.33 h).
