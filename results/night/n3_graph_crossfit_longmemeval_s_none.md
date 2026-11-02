## longmemeval_s, extraction none (n = 479 questions with evidence; out-of-sample: parameters chosen on the other half of the users)

| strategy family | 8,192: recall, vs A2 fitw0 | 32,768: recall, vs A2 fitw0 | 117,760: recall, vs A2 fitw0 |
|---|---:|---:|---:|
| userturn | 99.1, +0.1 [+0.0, +0.2] | 99.6, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| userturn+safe | 99.1, +0.1 [+0.0, +0.2] | 99.6, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |

Baseline A2 fitw0: 8,192 99.0, 32,768 99.6, 117,760 99.6

**userturn**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `userturn_w0.25_c5` (in-sample 99.4 vs base 99.4); even -> `userturn_w0.25_c20` (in-sample 98.8 vs base 98.6)
* 32,768: odd -> `userturn_w0.5_c3` (in-sample 99.7 vs base 99.6); even -> `userturn_w0.25_c3` (in-sample 99.6 vs base 99.6)
* 117,760: odd -> `userturn_w0.5_c3` (in-sample 99.9 vs base 99.7); even -> `userturn_w0.25_c3` (in-sample 99.6 vs base 99.6)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:knowledge-update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:multi-session | 98.6, +0.2 [+0.0, +0.6] | 99.2, +0.0 [+0.0, +0.0] | 99.4, +0.0 [+0.0, +0.0] |
| cat:single-session-assistant | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-preference | 98.9, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-user | 98.4, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:temporal-reasoning | 99.0, +0.1 [+0.0, +0.4] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:temporal | 99.0, +0.1 [+0.0, +0.4] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |

**userturn+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `userturn_w0.25_c5` (in-sample 99.4 vs base 99.4); even -> `userturn_w0.25_c20` (in-sample 98.8 vs base 98.6)
* 32,768: odd -> `userturn_w0.5_c3` (in-sample 99.7 vs base 99.6); even -> `userturn_w0.25_c3` (in-sample 99.6 vs base 99.6)
* 117,760: odd -> `userturn_w0.5_c3` (in-sample 99.9 vs base 99.7); even -> `userturn_w0.25_c3` (in-sample 99.6 vs base 99.6)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:knowledge-update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:multi-session | 98.6, +0.2 [+0.0, +0.6] | 99.2, +0.0 [+0.0, +0.0] | 99.4, +0.0 [+0.0, +0.0] |
| cat:single-session-assistant | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-preference | 98.9, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-user | 98.4, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:temporal-reasoning | 99.0, +0.1 [+0.0, +0.4] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:temporal | 99.0, +0.1 [+0.0, +0.4] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
