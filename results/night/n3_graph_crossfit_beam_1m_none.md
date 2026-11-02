## beam_1m, extraction none (n = 609 questions with evidence; out-of-sample: parameters chosen on the other half of the users)

| strategy family | 8,192: recall, vs A2 fitw0 | 32,768: recall, vs A2 fitw0 | 117,760: recall, vs A2 fitw0 |
|---|---:|---:|---:|
| window | 58.3, -0.9 [-1.7, -0.2] | 72.2, +1.2 [+0.7, +1.9] | 78.5, +2.1 [+1.4, +2.9] |
| userturn | 68.0, +8.8 [+7.2, +10.5] | 71.5, +0.5 [-0.2, +1.3] | 76.3, -0.1 [-0.4, +0.3] |
| window+safe | 59.2, +0.0 [+0.0, +0.0] | 72.2, +1.2 [+0.7, +1.9] | 78.5, +2.1 [+1.4, +2.9] |
| userturn+safe | 68.0, +8.8 [+7.2, +10.5] | 71.5, +0.5 [-0.2, +1.3] | 76.3, -0.1 [-0.4, +0.3] |

Baseline A2 fitw0: 8,192 59.2, 32,768 71.0, 117,760 76.4

**window**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `window_n5_win1_w0.5_c3` (in-sample 57.4 vs base 58.5); even -> `window_n5_win1_w0.5_c3` (in-sample 59.3 vs base 60.0)
* 32,768: odd -> `window_n20_win1_w2_c5` (in-sample 71.5 vs base 69.5); even -> `window_n10_win1_w2_c3` (in-sample 73.7 vs base 72.6)
* 117,760: odd -> `window_n40_win2_w2_c3` (in-sample 78.4 vs base 76.1); even -> `window_n40_win2_w2_c20` (in-sample 78.9 vs base 76.6)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 75.5, -0.3 [-2.0, +1.4] | 86.7, +1.8 [+0.4, +4.0] | 89.3, +1.1 [+0.1, +2.3] |
| cat:event_ordering | 14.6, -2.7 [-4.3, -1.3] | 29.7, +0.8 [+0.1, +1.5] | 40.0, +6.4 [+4.9, +8.0] |
| cat:information_extraction | 71.0, -0.5 [-4.6, +2.5] | 83.7, +2.1 [+0.0, +5.7] | 88.5, +1.9 [+0.0, +5.5] |
| cat:instruction_following | 78.2, -1.5 [-4.4, +0.0] | 87.8, +1.5 [+0.0, +3.7] | 92.7, +3.4 [+0.7, +6.6] |
| cat:knowledge_update | 84.3, -0.2 [-1.8, +1.3] | 94.0, +1.5 [+0.0, +3.5] | 95.5, +0.8 [+0.0, +1.9] |
| cat:multi_session_reasoning | 54.6, +0.1 [-1.1, +1.3] | 70.8, -0.1 [-0.8, +0.6] | 81.1, +2.1 [-0.3, +4.8] |
| cat:preference_following | 59.2, -0.4 [-2.3, +1.1] | 79.0, +2.4 [-0.0, +5.0] | 84.1, +1.6 [-0.5, +4.2] |
| cat:summarization | 12.5, +0.8 [-0.4, +2.3] | 26.8, +1.1 [+0.4, +2.0] | 40.6, +0.4 [-1.1, +1.9] |
| cat:temporal_reasoning | 74.1, -3.4 [-6.4, -1.0] | 90.5, +0.0 [+0.0, +0.0] | 94.2, +1.2 [-1.1, +3.5] |
| gov:contradiction | 75.5, -0.3 [-2.0, +1.4] | 86.7, +1.8 [+0.4, +4.0] | 89.3, +1.1 [+0.1, +2.3] |
| gov:knowledge_update | 84.3, -0.2 [-1.8, +1.3] | 94.0, +1.5 [+0.0, +3.5] | 95.5, +0.8 [+0.0, +1.9] |
| gov:temporal | 44.3, -3.0 [-4.7, -1.6] | 60.1, +0.4 [+0.0, +0.8] | 67.1, +3.8 [+2.3, +5.3] |

**userturn**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `userturn_w1_c100` (in-sample 66.9 vs base 58.5); even -> `userturn_w1_c100` (in-sample 69.3 vs base 60.0)
* 32,768: odd -> `userturn_w1_c100` (in-sample 70.9 vs base 69.5); even -> `userturn_w0.25_c100` (in-sample 73.4 vs base 72.6)
* 117,760: odd -> `userturn_w0.25_c20` (in-sample 76.1 vs base 76.1); even -> `userturn_w0.25_c10` (in-sample 76.6 vs base 76.6)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 84.2, +8.4 [+4.8, +12.5] | 84.5, -0.3 [-2.2, +0.9] | 87.7, -0.5 [-1.4, +0.0] |
| cat:event_ordering | 28.8, +11.6 [+8.7, +14.7] | 30.6, +1.6 [+0.9, +2.5] | 33.5, -0.2 [-0.8, +0.5] |
| cat:information_extraction | 73.2, +1.7 [-3.0, +7.0] | 80.9, -0.8 [-3.1, +1.0] | 87.8, +1.2 [+0.0, +3.1] |
| cat:instruction_following | 88.5, +8.8 [+2.9, +15.4] | 88.5, +2.2 [+0.0, +5.9] | 89.2, +0.0 [+0.0, +0.0] |
| cat:knowledge_update | 91.0, +6.5 [+3.9, +9.6] | 91.3, -1.2 [-2.3, -0.2] | 94.2, -0.5 [-1.4, +0.0] |
| cat:multi_session_reasoning | 61.8, +7.3 [+2.8, +12.0] | 72.0, +1.0 [-1.7, +3.8] | 78.6, -0.4 [-1.7, +0.6] |
| cat:preference_following | 78.5, +18.9 [+12.1, +26.2] | 78.3, +1.6 [-0.8, +5.3] | 82.4, +0.0 [-1.5, +1.5] |
| cat:summarization | 14.0, +2.3 [-0.4, +5.3] | 24.8, -0.8 [-3.1, +1.2] | 39.8, -0.4 [-1.4, +0.5] |
| cat:temporal_reasoning | 90.8, +13.3 [+8.2, +19.0] | 91.6, +1.1 [+0.0, +2.7] | 93.2, +0.2 [+0.0, +0.7] |
| gov:contradiction | 84.2, +8.4 [+4.8, +12.5] | 84.5, -0.3 [-2.2, +0.9] | 87.7, -0.5 [-1.4, +0.0] |
| gov:knowledge_update | 91.0, +6.5 [+3.9, +9.6] | 91.3, -1.2 [-2.3, -0.2] | 94.2, -0.5 [-1.4, +0.0] |
| gov:temporal | 59.8, +12.5 [+9.5, +15.6] | 61.1, +1.4 [+0.6, +2.3] | 63.4, +0.0 [-0.3, +0.5] |

**window+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `A2fitw0` (in-sample 58.5 vs base 58.5); even -> `A2fitw0` (in-sample 60.0 vs base 60.0)
* 32,768: odd -> `window_n20_win1_w2_c5` (in-sample 71.5 vs base 69.5); even -> `window_n10_win1_w2_c3` (in-sample 73.7 vs base 72.6)
* 117,760: odd -> `window_n40_win2_w2_c3` (in-sample 78.4 vs base 76.1); even -> `window_n40_win2_w2_c20` (in-sample 78.9 vs base 76.6)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 75.8, +0.0 [+0.0, +0.0] | 86.7, +1.8 [+0.4, +4.0] | 89.3, +1.1 [+0.1, +2.3] |
| cat:event_ordering | 17.2, +0.0 [+0.0, +0.0] | 29.7, +0.8 [+0.1, +1.5] | 40.0, +6.4 [+4.9, +8.0] |
| cat:information_extraction | 71.5, +0.0 [+0.0, +0.0] | 83.7, +2.1 [+0.0, +5.7] | 88.5, +1.9 [+0.0, +5.5] |
| cat:instruction_following | 79.7, +0.0 [+0.0, +0.0] | 87.8, +1.5 [+0.0, +3.7] | 92.7, +3.4 [+0.7, +6.6] |
| cat:knowledge_update | 84.5, +0.0 [+0.0, +0.0] | 94.0, +1.5 [+0.0, +3.5] | 95.5, +0.8 [+0.0, +1.9] |
| cat:multi_session_reasoning | 54.5, +0.0 [+0.0, +0.0] | 70.8, -0.1 [-0.8, +0.6] | 81.1, +2.1 [-0.3, +4.8] |
| cat:preference_following | 59.6, +0.0 [+0.0, +0.0] | 79.0, +2.4 [-0.0, +5.0] | 84.1, +1.6 [-0.5, +4.2] |
| cat:summarization | 11.7, +0.0 [+0.0, +0.0] | 26.8, +1.1 [+0.4, +2.0] | 40.6, +0.4 [-1.1, +1.9] |
| cat:temporal_reasoning | 77.4, +0.0 [+0.0, +0.0] | 90.5, +0.0 [+0.0, +0.0] | 94.2, +1.2 [-1.1, +3.5] |
| gov:contradiction | 75.8, +0.0 [+0.0, +0.0] | 86.7, +1.8 [+0.4, +4.0] | 89.3, +1.1 [+0.1, +2.3] |
| gov:knowledge_update | 84.5, +0.0 [+0.0, +0.0] | 94.0, +1.5 [+0.0, +3.5] | 95.5, +0.8 [+0.0, +1.9] |
| gov:temporal | 47.3, +0.0 [+0.0, +0.0] | 60.1, +0.4 [+0.0, +0.8] | 67.1, +3.8 [+2.3, +5.3] |

**userturn+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `userturn_w1_c100` (in-sample 66.9 vs base 58.5); even -> `userturn_w1_c100` (in-sample 69.3 vs base 60.0)
* 32,768: odd -> `userturn_w1_c100` (in-sample 70.9 vs base 69.5); even -> `userturn_w0.25_c100` (in-sample 73.4 vs base 72.6)
* 117,760: odd -> `userturn_w0.25_c20` (in-sample 76.1 vs base 76.1); even -> `userturn_w0.25_c10` (in-sample 76.6 vs base 76.6)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 84.2, +8.4 [+4.8, +12.5] | 84.5, -0.3 [-2.2, +0.9] | 87.7, -0.5 [-1.4, +0.0] |
| cat:event_ordering | 28.8, +11.6 [+8.7, +14.7] | 30.6, +1.6 [+0.9, +2.5] | 33.5, -0.2 [-0.8, +0.5] |
| cat:information_extraction | 73.2, +1.7 [-3.0, +7.0] | 80.9, -0.8 [-3.1, +1.0] | 87.8, +1.2 [+0.0, +3.1] |
| cat:instruction_following | 88.5, +8.8 [+2.9, +15.4] | 88.5, +2.2 [+0.0, +5.9] | 89.2, +0.0 [+0.0, +0.0] |
| cat:knowledge_update | 91.0, +6.5 [+3.9, +9.6] | 91.3, -1.2 [-2.3, -0.2] | 94.2, -0.5 [-1.4, +0.0] |
| cat:multi_session_reasoning | 61.8, +7.3 [+2.8, +12.0] | 72.0, +1.0 [-1.7, +3.8] | 78.6, -0.4 [-1.7, +0.6] |
| cat:preference_following | 78.5, +18.9 [+12.1, +26.2] | 78.3, +1.6 [-0.8, +5.3] | 82.4, +0.0 [-1.5, +1.5] |
| cat:summarization | 14.0, +2.3 [-0.4, +5.3] | 24.8, -0.8 [-3.1, +1.2] | 39.8, -0.4 [-1.4, +0.5] |
| cat:temporal_reasoning | 90.8, +13.3 [+8.2, +19.0] | 91.6, +1.1 [+0.0, +2.7] | 93.2, +0.2 [+0.0, +0.7] |
| gov:contradiction | 84.2, +8.4 [+4.8, +12.5] | 84.5, -0.3 [-2.2, +0.9] | 87.7, -0.5 [-1.4, +0.0] |
| gov:knowledge_update | 91.0, +6.5 [+3.9, +9.6] | 91.3, -1.2 [-2.3, -0.2] | 94.2, -0.5 [-1.4, +0.0] |
| gov:temporal | 59.8, +12.5 [+9.5, +15.6] | 61.1, +1.4 [+0.6, +2.3] | 63.4, +0.0 [-0.3, +0.5] |

**Abstention questions (no evidence; n = 70): what the chosen configurations add to the reader's prefix**

| configuration | 8,192: new msgs / tokens / share | 32,768: new msgs / tokens / share | 117,760: new msgs / tokens / share |
|---|---:|---:|---:|
| `window_n5_win1_w0.5_c3` | 1.19 / 934 / 11.9% | 2.4 / 862 / 2.8% | 2.77 / 1254 / 1.2% |
| `window_n20_win1_w2_c5` | 4.94 / 3766 / 47.9% | 10.87 / 4644 / 15.7% | 22.74 / 10674 / 11.5% |
| `window_n10_win1_w2_c3` | 2.96 / 1943 / 24.5% | 6.81 / 2491 / 8.6% | 12.07 / 5586 / 5.5% |
| `window_n40_win2_w2_c3` | 3.0 / 2093 / 26.8% | 6.33 / 3396 / 11.0% | 51.37 / 20511 / 24.2% |
| `window_n40_win2_w2_c20` | 14.13 / 7930 / 98.4% | 18.99 / 14299 / 44.2% | 51.8 / 20585 / 24.4% |
| `userturn_w1_c100` | 46.84 / 2840 / 36.1% | 26.81 / 5000 / 19.3% | 24.73 / 10873 / 12.1% |
| `userturn_w0.25_c100` | 11.0 / 683 / 8.8% | 10.8 / 2026 / 6.9% | 10.63 / 4261 / 5.1% |
| `userturn_w0.25_c20` | 10.96 / 681 / 8.7% | 10.6 / 2015 / 6.8% | 10.63 / 4261 / 5.1% |
| `userturn_w0.25_c10` | 7.96 / 504 / 6.6% | 8.29 / 1675 / 5.7% | 10.31 / 4243 / 5.1% |
| `A2fitw0` | 0.0 / 0 / 0.0% | 0.0 / 0 / 0.0% | 0.0 / 0 / 0.0% |
