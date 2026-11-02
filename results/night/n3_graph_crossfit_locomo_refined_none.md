## locomo_refined, extraction none (n = 1380 questions with evidence; out-of-sample: parameters chosen on the other half of the users)

| strategy family | 8,192: recall, vs A2 fitw0 | 32,768: recall, vs A2 fitw0 | 117,760: recall, vs A2 fitw0 |
|---|---:|---:|---:|
| window | 95.8, +0.0 [-0.4, +0.4] | 97.3, +0.0 [-0.3, +0.4] | 97.3, +0.0 [-0.3, +0.4] |
| userturn | 95.8, +0.0 [+0.0, +0.0] | 97.2, +0.0 [+0.0, +0.0] | 97.2, +0.0 [+0.0, +0.0] |
| window+safe | 95.8, +0.0 [-0.4, +0.4] | 97.3, +0.0 [-0.3, +0.4] | 97.3, +0.0 [-0.3, +0.4] |
| userturn+safe | 95.8, +0.0 [+0.0, +0.0] | 97.2, +0.0 [+0.0, +0.0] | 97.2, +0.0 [+0.0, +0.0] |

Baseline A2 fitw0: 8,192 95.8, 32,768 97.2, 117,760 97.2

**window**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `window_n10_win2_w2_c3` (in-sample 97.0 vs base 96.7); even -> `window_n5_win1_w1_c3` (in-sample 95.2 vs base 95.1)
* 32,768: odd -> `window_n20_win2_w1_c3` (in-sample 98.2 vs base 98.0); even -> `window_n5_win1_w0.5_c3` (in-sample 97.2 vs base 96.7)
* 117,760: odd -> `window_n20_win2_w1_c3` (in-sample 98.2 vs base 98.0); even -> `window_n5_win1_w0.5_c3` (in-sample 97.2 vs base 96.7)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:multi-hop | 90.2, +0.1 [-0.8, +1.2] | 94.5, -0.6 [-1.4, +0.0] | 94.5, -0.6 [-1.4, +0.0] |
| cat:open-domain | 83.3, -3.0 [-7.6, +0.4] | 88.6, -0.8 [-2.3, +0.0] | 88.6, -0.8 [-2.3, +0.0] |
| cat:single-hop | 97.4, +0.2 [-0.4, +0.8] | 98.0, +0.2 [-0.3, +0.8] | 98.0, +0.2 [-0.3, +0.8] |
| cat:temporal | 98.2, +0.2 [+0.0, +0.5] | 99.1, +0.2 [+0.0, +0.5] | 99.1, +0.2 [+0.0, +0.5] |
| gov:temporal | 98.2, +0.2 [+0.0, +0.5] | 99.1, +0.2 [+0.0, +0.5] | 99.1, +0.2 [+0.0, +0.5] |

**userturn**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `userturn_w0.25_c3` (in-sample 96.7 vs base 96.7); even -> `userturn_w0.25_c3` (in-sample 95.1 vs base 95.1)
* 32,768: odd -> `userturn_w0.25_c3` (in-sample 98.0 vs base 98.0); even -> `userturn_w0.25_c3` (in-sample 96.7 vs base 96.7)
* 117,760: odd -> `userturn_w0.25_c3` (in-sample 98.0 vs base 98.0); even -> `userturn_w0.25_c3` (in-sample 96.7 vs base 96.7)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:multi-hop | 90.1, +0.0 [+0.0, +0.0] | 95.1, +0.0 [+0.0, +0.0] | 95.1, +0.0 [+0.0, +0.0] |
| cat:open-domain | 86.3, +0.0 [+0.0, +0.0] | 89.4, +0.0 [+0.0, +0.0] | 89.4, +0.0 [+0.0, +0.0] |
| cat:single-hop | 97.2, +0.0 [+0.0, +0.0] | 97.8, +0.0 [+0.0, +0.0] | 97.8, +0.0 [+0.0, +0.0] |
| cat:temporal | 98.0, +0.0 [+0.0, +0.0] | 98.9, +0.0 [+0.0, +0.0] | 98.9, +0.0 [+0.0, +0.0] |
| gov:temporal | 98.0, +0.0 [+0.0, +0.0] | 98.9, +0.0 [+0.0, +0.0] | 98.9, +0.0 [+0.0, +0.0] |

**window+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `window_n10_win2_w2_c3` (in-sample 97.0 vs base 96.7); even -> `window_n5_win1_w1_c3` (in-sample 95.2 vs base 95.1)
* 32,768: odd -> `window_n20_win2_w1_c3` (in-sample 98.2 vs base 98.0); even -> `window_n5_win1_w0.5_c3` (in-sample 97.2 vs base 96.7)
* 117,760: odd -> `window_n20_win2_w1_c3` (in-sample 98.2 vs base 98.0); even -> `window_n5_win1_w0.5_c3` (in-sample 97.2 vs base 96.7)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:multi-hop | 90.2, +0.1 [-0.8, +1.2] | 94.5, -0.6 [-1.4, +0.0] | 94.5, -0.6 [-1.4, +0.0] |
| cat:open-domain | 83.3, -3.0 [-7.6, +0.4] | 88.6, -0.8 [-2.3, +0.0] | 88.6, -0.8 [-2.3, +0.0] |
| cat:single-hop | 97.4, +0.2 [-0.4, +0.8] | 98.0, +0.2 [-0.3, +0.8] | 98.0, +0.2 [-0.3, +0.8] |
| cat:temporal | 98.2, +0.2 [+0.0, +0.5] | 99.1, +0.2 [+0.0, +0.5] | 99.1, +0.2 [+0.0, +0.5] |
| gov:temporal | 98.2, +0.2 [+0.0, +0.5] | 99.1, +0.2 [+0.0, +0.5] | 99.1, +0.2 [+0.0, +0.5] |

**userturn+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `userturn_w0.25_c3` (in-sample 96.7 vs base 96.7); even -> `userturn_w0.25_c3` (in-sample 95.1 vs base 95.1)
* 32,768: odd -> `userturn_w0.25_c3` (in-sample 98.0 vs base 98.0); even -> `userturn_w0.25_c3` (in-sample 96.7 vs base 96.7)
* 117,760: odd -> `userturn_w0.25_c3` (in-sample 98.0 vs base 98.0); even -> `userturn_w0.25_c3` (in-sample 96.7 vs base 96.7)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:multi-hop | 90.1, +0.0 [+0.0, +0.0] | 95.1, +0.0 [+0.0, +0.0] | 95.1, +0.0 [+0.0, +0.0] |
| cat:open-domain | 86.3, +0.0 [+0.0, +0.0] | 89.4, +0.0 [+0.0, +0.0] | 89.4, +0.0 [+0.0, +0.0] |
| cat:single-hop | 97.2, +0.0 [+0.0, +0.0] | 97.8, +0.0 [+0.0, +0.0] | 97.8, +0.0 [+0.0, +0.0] |
| cat:temporal | 98.0, +0.0 [+0.0, +0.0] | 98.9, +0.0 [+0.0, +0.0] | 98.9, +0.0 [+0.0, +0.0] |
| gov:temporal | 98.0, +0.0 [+0.0, +0.0] | 98.9, +0.0 [+0.0, +0.0] | 98.9, +0.0 [+0.0, +0.0] |
