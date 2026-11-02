## beam_100k, extraction b1 (n = 355 questions with evidence; out-of-sample: parameters chosen on the other half of the users)

| strategy family | 8,192: recall, vs A2 fitw0 | 32,768: recall, vs A2 fitw0 | 117,760: recall, vs A2 fitw0 |
|---|---:|---:|---:|
| memhop | 79.2, +3.0 [+1.2, +4.8] | 89.4, -0.2 [-0.7, +0.2] | 98.3, +0.1 [-0.6, +0.9] |
| nbrhop | 79.0, +2.8 [+1.0, +4.7] | 90.2, +0.6 [-0.8, +1.9] | 97.4, -0.8 [-1.4, -0.3] |
| subject | 77.2, +1.0 [-0.2, +2.3] | 89.4, -0.2 [-0.9, +0.3] | 98.3, +0.0 [+0.0, +0.1] |
| subject_block | 77.5, +1.3 [+0.2, +2.5] | 90.0, +0.4 [+0.1, +0.8] | 98.2, +0.0 [+0.0, +0.0] |
| fuse | 79.5, +3.2 [+0.8, +5.7] | 90.1, +0.5 [-0.7, +1.7] | 97.8, -0.5 [-1.0, +0.0] |
| window | 73.2, -3.0 [-4.6, -1.5] | 90.2, +0.6 [-0.4, +1.4] | 98.4, +0.1 [-0.4, +0.8] |
| userturn | 84.4, +8.2 [+5.8, +10.7] | 91.5, +1.9 [+0.9, +2.9] | 98.3, +0.0 [-0.3, +0.3] |
| ut_memhop | 84.5, +8.3 [+5.9, +10.8] | 91.4, +1.8 [+0.8, +2.8] | 97.8, -0.4 [-1.0, +0.1] |
| ut_nbrhop | 84.8, +8.6 [+6.0, +11.3] | 92.0, +2.4 [+1.3, +3.5] | 97.5, -0.7 [-1.4, -0.1] |
| any | 79.5, +3.2 [+0.8, +5.7] | 90.2, +0.6 [-0.8, +1.9] | 97.6, -0.7 [-1.2, -0.1] |
| memhop+safe | 77.4, +1.2 [+0.0, +2.4] | 89.4, -0.2 [-0.5, +0.1] | 98.3, +0.1 [-0.6, +0.9] |
| nbrhop+safe | 79.1, +2.9 [+1.1, +4.7] | 90.2, +0.6 [-0.8, +1.9] | 97.4, -0.8 [-1.4, -0.3] |
| subject+safe | 77.2, +1.0 [-0.2, +2.2] | 89.4, -0.2 [-0.9, +0.3] | 98.3, +0.0 [+0.0, +0.1] |
| subject_block+safe | 77.5, +1.3 [+0.2, +2.5] | 90.0, +0.4 [+0.1, +0.8] | 98.2, +0.0 [+0.0, +0.0] |
| fuse+safe | 79.0, +2.8 [+1.1, +4.5] | 90.1, +0.5 [-0.6, +1.5] | 98.4, +0.1 [-0.2, +0.4] |
| window+safe | 76.2, +0.0 [+0.0, +0.0] | 90.2, +0.6 [-0.4, +1.4] | 98.4, +0.1 [-0.4, +0.8] |
| userturn+safe | 80.4, +4.2 [+2.4, +6.0] | 90.9, +1.2 [+0.3, +2.3] | 98.3, +0.0 [-0.3, +0.3] |
| ut_memhop+safe | 80.9, +4.7 [+2.9, +6.5] | 91.4, +1.8 [+0.8, +2.8] | 97.8, -0.4 [-1.0, +0.1] |
| ut_nbrhop+safe | 81.5, +5.2 [+3.2, +7.3] | 92.1, +2.5 [+1.4, +3.7] | 97.9, -0.3 [-0.9, +0.3] |
| any+safe | 79.4, +3.2 [+1.4, +5.0] | 90.2, +0.6 [-0.8, +1.9] | 97.6, -0.7 [-1.2, -0.1] |

Baseline A2 fitw0: 8,192 76.2, 32,768 89.6, 117,760 98.2

**memhop**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `memhop_k40_w0.5_c100` (in-sample 79.1 vs base 76.0); even -> `memhop_k40_w0.5_c20` (in-sample 79.3 vs base 76.4)
* 32,768: odd -> `memhop_k40_w1_c100` (in-sample 90.5 vs base 89.7); even -> `memhop_k10_win1_w1_c3` (in-sample 90.2 vs base 89.5)
* 117,760: odd -> `memhop_k40_win1_w0.5_c3` (in-sample 98.3 vs base 97.7); even -> `memhop_k20_win1_w1_c3` (in-sample 99.4 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 94.5, +1.2 [-2.5, +6.2] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 59.5, +10.4 [+5.5, +15.3] | 75.6, +1.8 [-0.3, +4.1] | 95.8, +1.2 [-1.1, +3.6] |
| cat:information_extraction | 77.9, -1.2 [-7.5, +5.8] | 93.3, +0.0 [+0.0, +0.0] | 100.0, +2.5 [+0.0, +7.5] |
| cat:instruction_following | 87.5, +0.8 [-6.2, +6.2] | 98.8, +0.0 [+0.0, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 95.2, +3.3 [+0.4, +7.1] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 77.5, +7.3 [+1.1, +14.3] | 89.6, -0.3 [-0.8, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 91.5, +2.6 [+0.0, +7.7] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 25.5, +1.1 [-2.2, +4.4] | 49.9, -4.0 [-7.0, -1.2] | 90.9, -2.1 [-4.7, -0.1] |
| cat:temporal_reasoning | 98.8, +1.2 [-2.5, +6.2] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 94.5, +1.2 [-2.5, +6.2] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 95.2, +3.3 [+0.4, +7.1] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 79.1, +5.8 [+2.5, +9.2] | 87.8, +0.9 [-0.2, +2.1] | 97.9, +0.6 [-0.6, +1.9] |

**nbrhop**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `nbrhop_mem10_h2hst_n3f0.55_sd8_ti3_w0.5_c100` (in-sample 80.0 vs base 76.0); even -> `nbrhop_msg10_h2hst_n3f0.55_sd8_ti3_w0.5_c10` (in-sample 80.2 vs base 76.4)
* 32,768: odd -> `nbrhop_msg10_h2hst_n3f0.55_sd8_ti3_w0.5_c100` (in-sample 91.7 vs base 89.7); even -> `nbrhop_msg20_h1t_ti3_w0.5_c10` (in-sample 91.6 vs base 89.5)
* 117,760: odd -> `nbrhop_mem10_h2hst_n3f0.55_sd8_ti3_w1_c20` (in-sample 98.8 vs base 97.7); even -> `nbrhop_mem20_h1s_sd8_w0.5_c3` (in-sample 98.8 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 92.8, -0.5 [-5.5, +4.5] | 99.5, +3.8 [+0.0, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 60.5, +11.3 [+6.5, +16.3] | 82.1, +8.4 [+3.9, +13.2] | 92.0, -2.6 [-5.3, -0.2] |
| cat:information_extraction | 72.9, -6.2 [-12.9, -0.8] | 94.6, +1.2 [+0.0, +3.8] | 96.7, -0.8 [-2.5, +0.0] |
| cat:instruction_following | 88.1, +1.5 [-5.4, +7.3] | 96.2, -2.5 [-7.5, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 95.2, +3.3 [+0.0, +7.5] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 76.1, +5.9 [+1.1, +11.2] | 90.5, +0.7 [-2.4, +4.5] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 97.4, +8.6 [+0.8, +17.9] | 97.4, -2.6 [-7.7, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 25.7, +1.4 [-2.1, +4.8] | 49.4, -4.5 [-9.2, -0.0] | 90.2, -2.8 [-5.8, -0.5] |
| cat:temporal_reasoning | 97.5, +0.0 [-3.8, +3.8] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 92.8, -0.5 [-5.5, +4.5] | 99.5, +3.8 [+0.0, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 95.2, +3.3 [+0.0, +7.5] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 79.0, +5.7 [+2.5, +8.9] | 91.1, +4.2 [+1.8, +6.8] | 96.0, -1.3 [-2.7, -0.1] |

**subject**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `subject_msg10_ns2_w1_c5` (in-sample 77.6 vs base 76.0); even -> `subject_msg20_ns2_w1_c20` (in-sample 77.9 vs base 76.4)
* 32,768: odd -> `subject_msg10_ns2_w0.5_c3` (in-sample 90.3 vs base 89.7); even -> `subject_mem10_ns1_w1_c20` (in-sample 89.8 vs base 89.5)
* 117,760: odd -> `subject_msg10_ns2_w0.5_c3` (in-sample 97.9 vs base 97.7); even -> `subject_msg10_ns1_w0.5_c3` (in-sample 98.8 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 92.6, -0.6 [-4.4, +3.1] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 52.6, +3.5 [+0.2, +8.0] | 75.0, +1.2 [+0.0, +3.2] | 94.5, +0.0 [+0.0, +0.0] |
| cat:information_extraction | 79.2, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 84.2, -2.5 [-8.8, +2.5] | 98.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:knowledge_update | 93.1, +1.2 [+0.0, +3.8] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 72.2, +2.0 [-0.8, +5.6] | 89.8, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 94.0, +5.1 [+0.0, +12.8] | 97.4, -2.6 [-7.7, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 24.6, +0.3 [-0.7, +1.2] | 53.6, -0.2 [-1.9, +1.5] | 93.3, +0.3 [+0.0, +1.0] |
| cat:temporal_reasoning | 97.5, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 92.6, -0.6 [-4.4, +3.1] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 93.1, +1.2 [+0.0, +3.8] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 75.1, +1.8 [+0.0, +4.1] | 87.5, +0.6 [+0.0, +1.6] | 97.3, +0.0 [+0.0, +0.0] |

**subject_block**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `subject_mem10_ns2_block_w1_c20_cf0.25` (in-sample 78.0 vs base 76.0); even -> `subject_msg20_ns2_block_w1_c40_cf0.5` (in-sample 78.0 vs base 76.4)
* 32,768: odd -> `subject_msg10_ns2_block_w1_c20_cf0.1` (in-sample 90.3 vs base 89.7); even -> `subject_msg10_ns2_block_w1_c20_cf0.1` (in-sample 89.7 vs base 89.5)
* 117,760: odd -> `subject_msg10_ns1_block_w1_c10_cf0.1` (in-sample 97.7 vs base 97.7); even -> `subject_msg10_ns1_block_w1_c10_cf0.1` (in-sample 98.8 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 93.2, +0.0 [-3.8, +3.8] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 53.6, +4.5 [+1.1, +8.9] | 75.7, +2.0 [+0.4, +4.2] | 94.5, +0.0 [+0.0, +0.0] |
| cat:information_extraction | 79.2, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 84.8, -1.9 [-7.5, +1.9] | 98.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:knowledge_update | 93.1, +1.2 [+0.0, +3.8] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 74.2, +4.0 [+0.6, +8.1] | 91.3, +1.5 [+0.0, +4.2] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 91.5, +2.6 [+0.0, +7.7] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 25.8, +1.5 [-0.2, +3.4] | 53.9, +0.0 [-0.5, +0.5] | 93.0, +0.0 [+0.0, +0.0] |
| cat:temporal_reasoning | 97.5, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 93.2, +0.0 [-3.8, +3.8] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 93.1, +1.2 [+0.0, +3.8] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 75.5, +2.2 [+0.5, +4.6] | 87.9, +1.0 [+0.2, +2.2] | 97.3, +0.0 [+0.0, +0.0] |

**fuse**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `fuse_k10_msg10_h1hst_n3f0.55_sd8_ti3_w0.5_c100` (in-sample 80.4 vs base 76.0); even -> `fuse_k20_msg10_h1hst_n3f0.55_sd8_ti3_w1_c100` (in-sample 80.5 vs base 76.4)
* 32,768: odd -> `fuse_k10_msg10_h1hst_n3f0.55_sd8_ti3_w1_c100` (in-sample 91.3 vs base 89.7); even -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c20` (in-sample 91.6 vs base 89.5)
* 117,760: odd -> `fuse_k10_msg10_h1hst_n3f0.55_sd8_ti3_w1_c20` (in-sample 98.6 vs base 97.7); even -> `fuse_k10_msg10_h1h_n3f0.55_w0.5_c10` (in-sample 98.9 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 90.2, -3.0 [-11.0, +4.5] | 97.0, +1.2 [-2.5, +5.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 66.4, +17.2 [+9.3, +25.1] | 81.8, +8.0 [+2.7, +13.5] | 92.1, -2.4 [-5.2, +0.1] |
| cat:information_extraction | 76.7, -2.5 [-9.2, +5.0] | 94.6, +1.2 [+0.0, +3.8] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 88.8, +2.1 [-5.0, +9.6] | 98.8, +0.0 [+0.0, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 94.2, +2.3 [-2.5, +7.5] | 97.1, -0.8 [-2.5, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 78.9, +8.7 [+2.7, +15.0] | 90.1, +0.3 [-2.2, +3.5] | 98.9, -0.2 [-0.8, +0.0] |
| cat:preference_following | 92.3, +3.4 [-7.7, +14.5] | 97.4, -2.6 [-7.7, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 23.7, -0.6 [-5.7, +4.1] | 50.6, -3.3 [-7.8, +0.9] | 92.6, -0.3 [-3.4, +2.5] |
| cat:temporal_reasoning | 98.8, +1.2 [-2.5, +6.2] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 90.2, -3.0 [-11.0, +4.5] | 97.0, +1.2 [-2.5, +5.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 94.2, +2.3 [-2.5, +7.5] | 97.1, -0.8 [-2.5, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 82.5, +9.2 [+4.6, +14.2] | 90.9, +4.0 [+1.4, +6.9] | 96.0, -1.2 [-2.6, +0.1] |

**window**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `window_n5_win1_w0.5_c3` (in-sample 72.4 vs base 76.0); even -> `window_n5_win1_w0.5_c3` (in-sample 74.0 vs base 76.4)
* 32,768: odd -> `window_n20_win1_w1_c5` (in-sample 90.2 vs base 89.7); even -> `window_n20_win1_w2_c100` (in-sample 91.0 vs base 89.5)
* 117,760: odd -> `window_n20_win2_w0.5_c3` (in-sample 98.0 vs base 97.7); even -> `window_n5_win2_w0.5_c3` (in-sample 99.4 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 89.6, -3.6 [-9.2, +0.0] | 98.2, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 43.0, -6.2 [-11.1, -1.8] | 75.9, +2.2 [-0.3, +5.4] | 94.2, -0.3 [-1.7, +0.9] |
| cat:information_extraction | 74.6, -4.6 [-10.8, +0.0] | 91.2, -2.1 [-7.5, +1.2] | 100.0, +2.5 [+0.0, +7.5] |
| cat:instruction_following | 84.2, -2.5 [-7.5, +0.0] | 98.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:knowledge_update | 90.6, -1.2 [-3.8, +0.0] | 99.2, +1.2 [+0.0, +3.8] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 68.1, -2.1 [-6.2, +1.7] | 89.1, -0.8 [-2.1, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 83.8, -5.1 [-12.8, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 24.2, -0.2 [-3.2, +2.9] | 56.2, +2.3 [-1.2, +6.1] | 91.7, -1.3 [-3.4, +0.0] |
| cat:temporal_reasoning | 96.2, -1.2 [-3.8, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 89.6, -3.6 [-9.2, +0.0] | 98.2, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 90.6, -1.2 [-3.8, +0.0] | 99.2, +1.2 [+0.0, +3.8] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 69.6, -3.7 [-6.6, -1.2] | 88.0, +1.1 [-0.2, +2.7] | 97.1, -0.2 [-0.8, +0.5] |

**userturn**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `userturn_w1_c100` (in-sample 84.8 vs base 76.0); even -> `userturn_w1_c100` (in-sample 84.0 vs base 76.4)
* 32,768: odd -> `userturn_w0.5_c100` (in-sample 91.2 vs base 89.7); even -> `userturn_w0.5_c100` (in-sample 91.8 vs base 89.5)
* 117,760: odd -> `userturn_w0.25_c20` (in-sample 98.0 vs base 97.7); even -> `userturn_w0.25_c3` (in-sample 98.6 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 97.0, +3.8 [+0.0, +8.8] | 98.2, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 77.0, +27.9 [+21.3, +34.9] | 85.3, +11.6 [+6.3, +17.6] | 94.4, -0.1 [-2.8, +2.2] |
| cat:information_extraction | 74.6, -4.6 [-12.5, +3.3] | 95.0, +1.7 [+0.0, +4.6] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 98.8, +12.1 [+3.8, +21.7] | 98.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:knowledge_update | 97.9, +6.0 [+1.7, +11.3] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 81.7, +11.5 [+4.2, +19.5] | 92.5, +2.6 [+0.3, +5.6] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 100.0, +11.1 [+2.6, +21.4] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 27.4, +3.1 [-1.6, +7.9] | 52.1, -1.7 [-5.2, +1.5] | 93.2, +0.2 [-1.7, +2.0] |
| cat:temporal_reasoning | 100.0, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 97.0, +3.8 [+0.0, +8.8] | 98.2, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 97.9, +6.0 [+1.7, +11.3] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 88.5, +15.2 [+10.7, +20.0] | 92.7, +5.8 [+3.0, +9.0] | 97.2, -0.1 [-1.4, +1.1] |

**ut_memhop**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `ut_memhop_k20_g0.25_w1_c100` (in-sample 85.4 vs base 76.0); even -> `ut_memhop_k20_g0.5_w1_c100` (in-sample 84.2 vs base 76.4)
* 32,768: odd -> `ut_memhop_k10_g1_w0.5_c100` (in-sample 91.3 vs base 89.7); even -> `ut_memhop_k10_g0.25_w0.5_c100` (in-sample 92.1 vs base 89.5)
* 117,760: odd -> `ut_memhop_k40_g0.5_w2_c20` (in-sample 98.1 vs base 97.7); even -> `ut_memhop_k40_g1_w0.5_c10` (in-sample 98.5 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 97.0, +3.8 [+0.0, +8.8] | 98.2, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 77.8, +28.7 [+22.2, +35.5] | 85.0, +11.3 [+6.2, +16.8] | 95.2, +0.7 [-1.4, +2.9] |
| cat:information_extraction | 74.6, -4.6 [-12.5, +3.3] | 95.0, +1.7 [+0.0, +4.6] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 97.5, +10.8 [+2.9, +20.4] | 98.8, +0.0 [+0.0, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 97.9, +6.0 [+1.7, +11.3] | 97.9, +0.0 [+0.0, +0.0] | 99.2, -0.4 [-1.2, +0.0] |
| cat:multi_session_reasoning | 83.0, +12.8 [+5.3, +20.9] | 92.0, +2.2 [-0.3, +5.2] | 97.4, -1.8 [-4.5, +0.0] |
| cat:preference_following | 100.0, +11.1 [+2.6, +21.4] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 27.2, +2.9 [-1.9, +7.8] | 51.6, -2.3 [-6.9, +1.9] | 91.8, -1.1 [-4.1, +1.6] |
| cat:temporal_reasoning | 100.0, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 97.0, +3.8 [+0.0, +8.8] | 98.2, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 97.9, +6.0 [+1.7, +11.3] | 97.9, +0.0 [+0.0, +0.0] | 99.2, -0.4 [-1.2, +0.0] |
| gov:temporal | 88.9, +15.6 [+11.2, +20.4] | 92.5, +5.6 [+3.0, +8.7] | 97.6, +0.3 [-0.7, +1.5] |

**ut_nbrhop**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `ut_nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_g0.25_w1_c100` (in-sample 84.7 vs base 76.0); even -> `ut_nbrhop_msg20_h1t_ti3_g0.25_w1_c100` (in-sample 85.1 vs base 76.4)
* 32,768: odd -> `ut_nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_g0.25_w0.5_c100` (in-sample 91.8 vs base 89.7); even -> `ut_nbrhop_msg20_h2hst_n3f0.55_sd8_ti3_g0.25_w0.5_c100` (in-sample 92.5 vs base 89.5)
* 117,760: odd -> `ut_nbrhop_msg20_h1t_ti3_g1_w0.5_c100` (in-sample 98.4 vs base 97.7); even -> `ut_nbrhop_msg20_h2hst_n3f0.55_sd8_ti3_g0.25_w1_c5` (in-sample 98.4 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 98.2, +5.0 [+1.2, +10.0] | 99.5, +3.8 [+0.0, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 83.7, +34.6 [+26.6, +42.9] | 89.3, +15.5 [+9.7, +21.8] | 92.4, -2.1 [-5.3, +0.6] |
| cat:information_extraction | 71.2, -7.9 [-16.7, +0.8] | 93.3, +0.0 [+0.0, +0.0] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 96.2, +9.6 [+2.5, +17.9] | 98.8, +0.0 [+0.0, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 97.3, +5.4 [+1.2, +10.8] | 97.9, +0.0 [+0.0, +0.0] | 99.2, -0.4 [-1.2, +0.0] |
| cat:multi_session_reasoning | 83.7, +13.5 [+5.7, +21.8] | 91.9, +2.1 [-1.4, +6.1] | 97.4, -1.8 [-4.5, +0.0] |
| cat:preference_following | 100.0, +11.1 [+2.6, +21.4] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 27.5, +3.2 [-2.2, +8.5] | 53.6, -0.3 [-4.6, +3.8] | 92.0, -0.9 [-5.0, +3.2] |
| cat:temporal_reasoning | 100.0, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 98.2, +5.0 [+1.2, +10.0] | 99.5, +3.8 [+0.0, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 97.3, +5.4 [+1.2, +10.8] | 97.9, +0.0 [+0.0, +0.0] | 99.2, -0.4 [-1.2, +0.0] |
| gov:temporal | 91.8, +18.5 [+13.2, +24.3] | 94.7, +7.8 [+4.5, +11.3] | 96.2, -1.1 [-2.7, +0.3] |

**any**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `fuse_k10_msg10_h1hst_n3f0.55_sd8_ti3_w0.5_c100` (in-sample 80.4 vs base 76.0); even -> `fuse_k20_msg10_h1hst_n3f0.55_sd8_ti3_w1_c100` (in-sample 80.5 vs base 76.4)
* 32,768: odd -> `nbrhop_msg10_h2hst_n3f0.55_sd8_ti3_w0.5_c100` (in-sample 91.7 vs base 89.7); even -> `nbrhop_msg20_h1t_ti3_w0.5_c10` (in-sample 91.6 vs base 89.5)
* 117,760: odd -> `nbrhop_mem10_h2hst_n3f0.55_sd8_ti3_w1_c20` (in-sample 98.8 vs base 97.7); even -> `memhop_k20_win1_w1_c3` (in-sample 99.4 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 90.2, -3.0 [-11.0, +4.5] | 99.5, +3.8 [+0.0, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 66.4, +17.2 [+9.3, +25.1] | 82.1, +8.4 [+3.9, +13.2] | 93.4, -1.1 [-4.3, +1.8] |
| cat:information_extraction | 76.7, -2.5 [-9.2, +5.0] | 94.6, +1.2 [+0.0, +3.8] | 96.7, -0.8 [-2.5, +0.0] |
| cat:instruction_following | 88.8, +2.1 [-5.0, +9.6] | 96.2, -2.5 [-7.5, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 94.2, +2.3 [-2.5, +7.5] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 78.9, +8.7 [+2.7, +15.0] | 90.5, +0.7 [-2.4, +4.5] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 92.3, +3.4 [-7.7, +14.5] | 97.4, -2.6 [-7.7, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 23.7, -0.6 [-5.7, +4.1] | 49.4, -4.5 [-9.2, -0.0] | 90.0, -3.0 [-6.0, -0.7] |
| cat:temporal_reasoning | 98.8, +1.2 [-2.5, +6.2] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 90.2, -3.0 [-11.0, +4.5] | 99.5, +3.8 [+0.0, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 94.2, +2.3 [-2.5, +7.5] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 82.5, +9.2 [+4.6, +14.2] | 91.1, +4.2 [+1.8, +6.8] | 96.7, -0.6 [-2.2, +1.0] |

**memhop+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `memhop_k10_w0.5_c3` (in-sample 77.3 vs base 76.0); even -> `memhop_k40_w2_c5` (in-sample 79.2 vs base 76.4)
* 32,768: odd -> `memhop_k40_w0.5_c3` (in-sample 90.2 vs base 89.7); even -> `memhop_k10_win1_w1_c3` (in-sample 90.2 vs base 89.5)
* 117,760: odd -> `memhop_k40_win1_w0.5_c3` (in-sample 98.3 vs base 97.7); even -> `memhop_k20_win1_w1_c3` (in-sample 99.4 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 94.5, +1.2 [+0.0, +3.8] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 53.7, +4.6 [+0.8, +8.5] | 74.8, +1.0 [+0.0, +2.7] | 95.8, +1.2 [-1.1, +3.6] |
| cat:information_extraction | 75.8, -3.3 [-7.5, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 100.0, +2.5 [+0.0, +7.5] |
| cat:instruction_following | 85.4, -1.2 [-7.5, +3.8] | 98.8, +0.0 [+0.0, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 94.0, +2.1 [+0.0, +5.4] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 75.2, +5.0 [+1.3, +9.5] | 89.6, -0.3 [-0.8, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 88.9, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 24.2, -0.1 [-2.2, +1.8] | 50.7, -3.1 [-5.5, -1.1] | 90.9, -2.1 [-4.7, -0.1] |
| cat:temporal_reasoning | 100.0, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 94.5, +1.2 [+0.0, +3.8] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 94.0, +2.1 [+0.0, +5.4] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 76.9, +3.5 [+1.1, +6.2] | 87.4, +0.5 [+0.0, +1.4] | 97.9, +0.6 [-0.6, +1.9] |

**nbrhop+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `nbrhop_msg10_h1hst_n3f0.55_sd8_ti3_w0.5_c10` (in-sample 79.4 vs base 76.0); even -> `nbrhop_msg10_h2hst_n3f0.55_sd8_ti3_w0.5_c10` (in-sample 80.2 vs base 76.4)
* 32,768: odd -> `nbrhop_msg10_h2hst_n3f0.55_sd8_ti3_w0.5_c100` (in-sample 91.7 vs base 89.7); even -> `nbrhop_msg20_h1t_ti3_w0.5_c10` (in-sample 91.6 vs base 89.5)
* 117,760: odd -> `nbrhop_mem10_h2hst_n3f0.55_sd8_ti3_w1_c20` (in-sample 98.8 vs base 97.7); even -> `nbrhop_mem20_h1s_sd8_w0.5_c3` (in-sample 98.8 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 93.2, +0.0 [-5.0, +5.0] | 99.5, +3.8 [+0.0, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 57.2, +8.1 [+4.1, +12.1] | 82.1, +8.4 [+3.9, +13.2] | 92.0, -2.6 [-5.3, -0.2] |
| cat:information_extraction | 75.8, -3.3 [-8.8, +0.0] | 94.6, +1.2 [+0.0, +3.8] | 96.7, -0.8 [-2.5, +0.0] |
| cat:instruction_following | 87.5, +0.8 [-6.2, +6.2] | 96.2, -2.5 [-7.5, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 94.8, +2.9 [+0.0, +6.7] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 77.1, +6.9 [+1.9, +12.2] | 90.5, +0.7 [-2.4, +4.5] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 97.4, +8.6 [+0.8, +17.9] | 97.4, -2.6 [-7.7, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 24.9, +0.5 [-1.8, +2.7] | 49.4, -4.5 [-9.2, -0.0] | 90.2, -2.8 [-5.8, -0.5] |
| cat:temporal_reasoning | 98.8, +1.2 [-2.5, +6.2] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 93.2, +0.0 [-5.0, +5.0] | 99.5, +3.8 [+0.0, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 94.8, +2.9 [+0.0, +6.7] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 78.0, +4.7 [+1.7, +7.6] | 91.1, +4.2 [+1.8, +6.8] | 96.0, -1.3 [-2.7, -0.1] |

**subject+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `subject_msg10_ns1_w1_c10` (in-sample 77.2 vs base 76.0); even -> `subject_msg20_ns2_w1_c20` (in-sample 77.9 vs base 76.4)
* 32,768: odd -> `subject_msg10_ns2_w0.5_c3` (in-sample 90.3 vs base 89.7); even -> `subject_mem10_ns1_w1_c20` (in-sample 89.8 vs base 89.5)
* 117,760: odd -> `subject_msg10_ns2_w0.5_c3` (in-sample 97.9 vs base 97.7); even -> `subject_msg10_ns1_w0.5_c3` (in-sample 98.8 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 93.2, +0.0 [-3.8, +3.8] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 53.1, +3.9 [+0.8, +8.3] | 75.0, +1.2 [+0.0, +3.2] | 94.5, +0.0 [+0.0, +0.0] |
| cat:information_extraction | 79.2, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 84.2, -2.5 [-8.8, +2.5] | 98.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:knowledge_update | 93.1, +1.2 [+0.0, +3.8] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 73.5, +3.3 [+0.0, +7.5] | 89.8, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 91.5, +2.6 [+0.0, +7.7] | 97.4, -2.6 [-7.7, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 24.6, +0.3 [-0.7, +1.2] | 53.6, -0.2 [-1.9, +1.5] | 93.3, +0.3 [+0.0, +1.0] |
| cat:temporal_reasoning | 97.5, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 93.2, +0.0 [-3.8, +3.8] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 93.1, +1.2 [+0.0, +3.8] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 75.3, +2.0 [+0.4, +4.3] | 87.5, +0.6 [+0.0, +1.6] | 97.3, +0.0 [+0.0, +0.0] |

**subject_block+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `subject_mem10_ns2_block_w1_c20_cf0.25` (in-sample 78.0 vs base 76.0); even -> `subject_msg20_ns2_block_w1_c40_cf0.5` (in-sample 78.0 vs base 76.4)
* 32,768: odd -> `subject_msg10_ns2_block_w1_c20_cf0.1` (in-sample 90.3 vs base 89.7); even -> `subject_msg10_ns2_block_w1_c20_cf0.1` (in-sample 89.7 vs base 89.5)
* 117,760: odd -> `subject_msg10_ns1_block_w1_c10_cf0.1` (in-sample 97.7 vs base 97.7); even -> `subject_msg10_ns1_block_w1_c10_cf0.1` (in-sample 98.8 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 93.2, +0.0 [-3.8, +3.8] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 53.6, +4.5 [+1.1, +8.9] | 75.7, +2.0 [+0.4, +4.2] | 94.5, +0.0 [+0.0, +0.0] |
| cat:information_extraction | 79.2, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 84.8, -1.9 [-7.5, +1.9] | 98.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:knowledge_update | 93.1, +1.2 [+0.0, +3.8] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 74.2, +4.0 [+0.6, +8.1] | 91.3, +1.5 [+0.0, +4.2] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 91.5, +2.6 [+0.0, +7.7] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 25.8, +1.5 [-0.2, +3.4] | 53.9, +0.0 [-0.5, +0.5] | 93.0, +0.0 [+0.0, +0.0] |
| cat:temporal_reasoning | 97.5, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 93.2, +0.0 [-3.8, +3.8] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 93.1, +1.2 [+0.0, +3.8] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 75.5, +2.2 [+0.5, +4.6] | 87.9, +1.0 [+0.2, +2.2] | 97.3, +0.0 [+0.0, +0.0] |

**fuse+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `fuse_k10_msg10_h1hst_n3f0.55_sd8_ti3_w0.5_c100` (in-sample 80.4 vs base 76.0); even -> `fuse_k10_msg10_h1h_n3f0.55_w0.5_c5` (in-sample 79.8 vs base 76.4)
* 32,768: odd -> `fuse_k10_msg10_h1hst_n3f0.55_sd8_ti3_w1_c3` (in-sample 90.3 vs base 89.7); even -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c20` (in-sample 91.6 vs base 89.5)
* 117,760: odd -> `fuse_k20_msg10_h1h_n3f0.55_w0.5_c3` (in-sample 98.2 vs base 97.7); even -> `fuse_k10_msg10_h1h_n3f0.55_w0.5_c10` (in-sample 98.9 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 93.2, +0.0 [-5.0, +5.0] | 97.0, +1.2 [-2.5, +5.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 57.1, +8.0 [+3.5, +12.7] | 80.5, +6.7 [+2.7, +11.4] | 94.6, +0.1 [-1.8, +1.7] |
| cat:information_extraction | 76.7, -2.5 [-6.7, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 86.2, -0.4 [-6.7, +4.6] | 98.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:knowledge_update | 94.8, +2.9 [+0.0, +6.7] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 76.8, +6.6 [+2.2, +11.5] | 90.9, +1.0 [-1.0, +4.0] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 97.4, +8.6 [+0.8, +17.9] | 97.4, -2.6 [-7.7, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 23.3, -1.0 [-4.4, +1.9] | 51.6, -2.2 [-6.2, +1.1] | 94.3, +1.3 [-1.0, +3.6] |
| cat:temporal_reasoning | 100.0, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 93.2, +0.0 [-5.0, +5.0] | 97.0, +1.2 [-2.5, +5.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 94.8, +2.9 [+0.0, +6.7] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 78.6, +5.3 [+2.5, +8.1] | 90.2, +3.3 [+1.2, +5.7] | 97.3, +0.0 [-0.9, +0.9] |

**window+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `A2fitw0` (in-sample 76.0 vs base 76.0); even -> `A2fitw0` (in-sample 76.4 vs base 76.4)
* 32,768: odd -> `window_n20_win1_w1_c5` (in-sample 90.2 vs base 89.7); even -> `window_n20_win1_w2_c100` (in-sample 91.0 vs base 89.5)
* 117,760: odd -> `window_n20_win2_w0.5_c3` (in-sample 98.0 vs base 97.7); even -> `window_n5_win2_w0.5_c3` (in-sample 99.4 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 93.2, +0.0 [+0.0, +0.0] | 98.2, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 49.1, +0.0 [+0.0, +0.0] | 75.9, +2.2 [-0.3, +5.4] | 94.2, -0.3 [-1.7, +0.9] |
| cat:information_extraction | 79.2, +0.0 [+0.0, +0.0] | 91.2, -2.1 [-7.5, +1.2] | 100.0, +2.5 [+0.0, +7.5] |
| cat:instruction_following | 86.7, +0.0 [+0.0, +0.0] | 98.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:knowledge_update | 91.9, +0.0 [+0.0, +0.0] | 99.2, +1.2 [+0.0, +3.8] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 70.2, +0.0 [+0.0, +0.0] | 89.1, -0.8 [-2.1, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 88.9, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 24.3, +0.0 [+0.0, +0.0] | 56.2, +2.3 [-1.2, +6.1] | 91.7, -1.3 [-3.4, +0.0] |
| cat:temporal_reasoning | 97.5, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 93.2, +0.0 [+0.0, +0.0] | 98.2, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 91.9, +0.0 [+0.0, +0.0] | 99.2, +1.2 [+0.0, +3.8] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 73.3, +0.0 [+0.0, +0.0] | 88.0, +1.1 [-0.2, +2.7] | 97.1, -0.2 [-0.8, +0.5] |

**userturn+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `userturn_w1_c100` (in-sample 84.8 vs base 76.0); even -> `userturn_w0.25_c5` (in-sample 79.0 vs base 76.4)
* 32,768: odd -> `userturn_w0.5_c100` (in-sample 91.2 vs base 89.7); even -> `userturn_w1_c20` (in-sample 91.7 vs base 89.5)
* 117,760: odd -> `userturn_w0.25_c20` (in-sample 98.0 vs base 97.7); even -> `userturn_w0.25_c3` (in-sample 98.6 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 94.5, +1.2 [+0.0, +3.8] | 98.2, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 65.3, +16.1 [+10.3, +22.4] | 83.7, +9.9 [+5.3, +15.1] | 94.4, -0.1 [-2.8, +2.2] |
| cat:information_extraction | 73.8, -5.4 [-12.1, -0.4] | 93.3, +0.0 [-3.8, +3.8] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 93.8, +7.1 [+1.2, +13.8] | 98.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:knowledge_update | 95.6, +3.8 [+0.0, +8.8] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 77.7, +7.5 [+1.9, +14.4] | 90.8, +1.0 [-1.8, +3.7] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 92.3, +3.4 [+0.0, +9.4] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 25.3, +1.0 [-2.1, +4.1] | 51.4, -2.5 [-6.4, +0.9] | 93.2, +0.2 [-1.7, +2.0] |
| cat:temporal_reasoning | 100.0, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 94.5, +1.2 [+0.0, +3.8] | 98.2, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 95.6, +3.8 [+0.0, +8.8] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 82.6, +9.3 [+5.6, +13.3] | 91.8, +4.9 [+2.5, +7.8] | 97.2, -0.1 [-1.4, +1.1] |

**ut_memhop+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `ut_memhop_k20_g0.25_w1_c100` (in-sample 85.4 vs base 76.0); even -> `ut_memhop_k10_g0.5_w1_c5` (in-sample 79.0 vs base 76.4)
* 32,768: odd -> `ut_memhop_k10_g1_w0.5_c100` (in-sample 91.3 vs base 89.7); even -> `ut_memhop_k10_g0.25_w0.5_c100` (in-sample 92.1 vs base 89.5)
* 117,760: odd -> `ut_memhop_k40_g0.5_w2_c20` (in-sample 98.1 vs base 97.7); even -> `ut_memhop_k40_g1_w0.5_c10` (in-sample 98.5 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 94.5, +1.2 [+0.0, +3.8] | 98.2, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 67.1, +18.0 [+12.4, +23.9] | 85.0, +11.3 [+6.2, +16.8] | 95.2, +0.7 [-1.4, +2.9] |
| cat:information_extraction | 73.8, -5.4 [-12.1, -0.4] | 95.0, +1.7 [+0.0, +4.6] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 93.8, +7.1 [+1.2, +13.8] | 98.8, +0.0 [+0.0, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 96.9, +5.0 [+0.8, +10.4] | 97.9, +0.0 [+0.0, +0.0] | 99.2, -0.4 [-1.2, +0.0] |
| cat:multi_session_reasoning | 79.5, +9.3 [+3.0, +16.6] | 92.0, +2.2 [-0.3, +5.2] | 97.4, -1.8 [-4.5, +0.0] |
| cat:preference_following | 92.3, +3.4 [+0.0, +9.4] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 25.2, +0.9 [-2.3, +4.1] | 51.6, -2.3 [-6.9, +1.9] | 91.8, -1.1 [-4.1, +1.6] |
| cat:temporal_reasoning | 100.0, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 94.5, +1.2 [+0.0, +3.8] | 98.2, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 96.9, +5.0 [+0.8, +10.4] | 97.9, +0.0 [+0.0, +0.0] | 99.2, -0.4 [-1.2, +0.0] |
| gov:temporal | 83.6, +10.2 [+6.6, +14.2] | 92.5, +5.6 [+3.0, +8.7] | 97.6, +0.3 [-0.7, +1.5] |

**ut_nbrhop+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `ut_nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_g0.25_w1_c100` (in-sample 84.7 vs base 76.0); even -> `ut_nbrhop_msg20_h1t_ti3_g0.25_w1_c5` (in-sample 79.5 vs base 76.4)
* 32,768: odd -> `ut_nbrhop_msg20_h2hst_n3f0.55_sd8_ti3_g0.25_w0.5_c100` (in-sample 91.7 vs base 89.7); even -> `ut_nbrhop_msg20_h2hst_n3f0.55_sd8_ti3_g0.25_w0.5_c100` (in-sample 92.5 vs base 89.5)
* 117,760: odd -> `ut_nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_g0.25_w1_c20` (in-sample 98.3 vs base 97.7); even -> `ut_nbrhop_msg20_h2hst_n3f0.55_sd8_ti3_g0.25_w1_c5` (in-sample 98.4 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 95.8, +2.5 [+0.0, +6.2] | 99.5, +3.8 [+0.0, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 71.8, +22.7 [+15.2, +30.8] | 90.1, +16.4 [+10.3, +22.9] | 94.6, +0.1 [-2.0, +2.2] |
| cat:information_extraction | 70.8, -8.3 [-15.8, -2.5] | 92.9, -0.4 [-1.2, +0.0] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 93.8, +7.1 [+1.2, +13.8] | 98.8, +0.0 [+0.0, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 96.9, +5.0 [+0.8, +10.4] | 97.9, +0.0 [+0.0, +0.0] | 99.2, -0.4 [-1.2, +0.0] |
| cat:multi_session_reasoning | 80.6, +10.4 [+4.3, +17.6] | 92.6, +2.8 [-0.8, +7.0] | 97.7, -1.5 [-4.2, +0.0] |
| cat:preference_following | 92.3, +3.4 [+0.0, +9.4] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 25.8, +1.5 [-2.6, +5.5] | 53.4, -0.5 [-4.9, +3.7] | 93.1, +0.1 [-3.6, +4.0] |
| cat:temporal_reasoning | 100.0, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 95.8, +2.5 [+0.0, +6.2] | 99.5, +3.8 [+0.0, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 96.9, +5.0 [+0.8, +10.4] | 97.9, +0.0 [+0.0, +0.0] | 99.2, -0.4 [-1.2, +0.0] |
| gov:temporal | 85.9, +12.6 [+8.0, +17.6] | 95.1, +8.2 [+4.8, +11.8] | 97.3, +0.0 [-1.0, +1.1] |

**any+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `fuse_k10_msg10_h1hst_n3f0.55_sd8_ti3_w0.5_c100` (in-sample 80.4 vs base 76.0); even -> `nbrhop_msg10_h2hst_n3f0.55_sd8_ti3_w0.5_c10` (in-sample 80.2 vs base 76.4)
* 32,768: odd -> `nbrhop_msg10_h2hst_n3f0.55_sd8_ti3_w0.5_c100` (in-sample 91.7 vs base 89.7); even -> `nbrhop_msg20_h1t_ti3_w0.5_c10` (in-sample 91.6 vs base 89.5)
* 117,760: odd -> `nbrhop_mem10_h2hst_n3f0.55_sd8_ti3_w1_c20` (in-sample 98.8 vs base 97.7); even -> `memhop_k20_win1_w1_c3` (in-sample 99.4 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 93.2, +0.0 [-6.2, +6.2] | 99.5, +3.8 [+0.0, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 59.6, +10.4 [+5.7, +15.2] | 82.1, +8.4 [+3.9, +13.2] | 93.4, -1.1 [-4.3, +1.8] |
| cat:information_extraction | 76.7, -2.5 [-6.7, +0.0] | 94.6, +1.2 [+0.0, +3.8] | 96.7, -0.8 [-2.5, +0.0] |
| cat:instruction_following | 87.5, +0.8 [-6.2, +6.2] | 96.2, -2.5 [-7.5, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 94.8, +2.9 [+0.0, +6.7] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 77.6, +7.4 [+2.3, +13.0] | 90.5, +0.7 [-2.4, +4.5] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 97.4, +8.6 [+0.8, +17.9] | 97.4, -2.6 [-7.7, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 24.0, -0.4 [-4.1, +3.0] | 49.4, -4.5 [-9.2, -0.0] | 90.0, -3.0 [-6.0, -0.7] |
| cat:temporal_reasoning | 98.8, +1.2 [-2.5, +6.2] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 93.2, +0.0 [-6.2, +6.2] | 99.5, +3.8 [+0.0, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 94.8, +2.9 [+0.0, +6.7] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 79.2, +5.8 [+2.6, +9.2] | 91.1, +4.2 [+1.8, +6.8] | 96.7, -0.6 [-2.2, +1.0] |

**Abstention questions (no evidence; n = 40): what the chosen configurations add to the reader's prefix**

| configuration | 8,192: new msgs / tokens / share | 32,768: new msgs / tokens / share | 117,760: new msgs / tokens / share |
|---|---:|---:|---:|
| `memhop_k40_w0.5_c100` | 13.55 / 1407 / 18.1% | 6.53 / 1707 / 5.8% | 4.92 / 2377 / 2.7% |
| `memhop_k40_w0.5_c20` | 13.4 / 1384 / 17.8% | 6.53 / 1707 / 5.8% | 4.92 / 2377 / 2.7% |
| `memhop_k40_w1_c100` | 17.7 / 1962 / 24.8% | 7.33 / 1898 / 6.4% | 6.2 / 3406 / 3.8% |
| `memhop_k10_win1_w1_c3` | 2.75 / 1749 / 22.3% | 4.3 / 2326 / 7.6% | 4.5 / 1830 / 1.6% |
| `memhop_k40_win1_w0.5_c3` | 2.62 / 1222 / 15.6% | 4.08 / 2785 / 9.1% | 8.93 / 4053 / 3.9% |
| `memhop_k20_win1_w1_c3` | 2.77 / 1471 / 18.8% | 3.8 / 2704 / 9.0% | 5.67 / 2558 / 2.5% |
| `nbrhop_mem10_h2hst_n3f0.55_sd8_ti3_w0.5_c100` | 21.8 / 2012 / 25.5% | 27.32 / 5622 / 19.8% | 15.6 / 5472 / 5.8% |
| `nbrhop_msg10_h2hst_n3f0.55_sd8_ti3_w0.5_c10` | 9.82 / 1021 / 13.1% | 15.8 / 4437 / 15.4% | 13.32 / 4897 / 5.2% |
| `nbrhop_msg10_h2hst_n3f0.55_sd8_ti3_w0.5_c100` | 22.9 / 2070 / 26.1% | 29.1 / 6653 / 23.3% | 14.7 / 4991 / 5.4% |
| `nbrhop_msg20_h1t_ti3_w0.5_c10` | 9.93 / 1048 / 13.5% | 15.3 / 4385 / 15.2% | 14.6 / 5964 / 6.1% |
| `nbrhop_mem10_h2hst_n3f0.55_sd8_ti3_w1_c20` | 19.12 / 1990 / 25.6% | 23.6 / 4960 / 18.1% | 21.95 / 8754 / 9.0% |
| `nbrhop_mem20_h1s_sd8_w0.5_c3` | 2.45 / 287 / 3.8% | 4.6 / 1870 / 6.3% | 2.7 / 1328 / 1.5% |
| `subject_msg10_ns2_w1_c5` | 2.0 / 286 / 3.7% | 2.2 / 842 / 2.8% | 1.23 / 691 / 0.8% |
| `subject_msg20_ns2_w1_c20` | 2.95 / 394 / 5.1% | 2.55 / 933 / 3.2% | 1.35 / 755 / 0.9% |
| `subject_msg10_ns2_w0.5_c3` | 1.4 / 163 / 2.1% | 2.02 / 773 / 2.6% | 0.97 / 534 / 0.6% |
| `subject_mem10_ns1_w1_c20` | 0.9 / 108 / 1.4% | 1.23 / 589 / 1.9% | 0.07 / 52 / 0.1% |
| `subject_msg10_ns1_w0.5_c3` | 0.97 / 100 / 1.3% | 1.62 / 715 / 2.4% | 0.17 / 101 / 0.1% |
| `subject_mem10_ns2_block_w1_c20_cf0.25` | 2.1 / 159 / 2.0% | 0.75 / 100 / 0.3% | 0.28 / 17 / 0.0% |
| `subject_msg20_ns2_block_w1_c40_cf0.5` | 2.98 / 338 / 4.3% | 1.07 / 203 / 0.6% | 0.25 / 19 / 0.0% |
| `subject_msg10_ns2_block_w1_c20_cf0.1` | 1.7 / 184 / 2.4% | 0.8 / 172 / 0.5% | 0.15 / 13 / 0.0% |
| `subject_msg10_ns1_block_w1_c10_cf0.1` | 1.05 / 112 / 1.4% | 0.25 / 74 / 0.2% | 0.03 / 4 / 0.0% |
| `fuse_k10_msg10_h1hst_n3f0.55_sd8_ti3_w0.5_c100` | 18.68 / 1873 / 23.7% | 16.73 / 3451 / 12.1% | 12.12 / 5150 / 5.4% |
| `fuse_k20_msg10_h1hst_n3f0.55_sd8_ti3_w1_c100` | 30.35 / 2882 / 36.6% | 21.73 / 4653 / 16.5% | 15.32 / 7380 / 7.8% |
| `fuse_k10_msg10_h1hst_n3f0.55_sd8_ti3_w1_c100` | 28.82 / 2795 / 35.5% | 19.45 / 3690 / 13.1% | 14.95 / 7209 / 7.7% |
| `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c20` | 18.23 / 1844 / 23.6% | 21.55 / 4184 / 14.8% | 16.15 / 6225 / 6.4% |
| `fuse_k10_msg10_h1hst_n3f0.55_sd8_ti3_w1_c20` | 18.0 / 1971 / 25.0% | 17.02 / 3381 / 12.1% | 14.72 / 7192 / 7.7% |
| `fuse_k10_msg10_h1h_n3f0.55_w0.5_c10` | 7.3 / 962 / 12.3% | 6.78 / 1988 / 6.8% | 5.2 / 2428 / 2.4% |
| `window_n5_win1_w0.5_c3` | 1.7 / 1142 / 14.6% | 0.9 / 307 / 1.1% | 0.2 / 46 / 0.1% |
| `window_n20_win1_w1_c5` | 4.97 / 3245 / 41.5% | 7.62 / 3299 / 10.6% | 5.9 / 2337 / 2.1% |
| `window_n20_win1_w2_c100` | 9.62 / 5877 / 75.6% | 9.12 / 3956 / 12.9% | 5.9 / 2337 / 2.1% |
| `window_n20_win2_w0.5_c3` | 3.0 / 1887 / 23.9% | 3.17 / 2169 / 7.0% | 5.9 / 2448 / 2.2% |
| `window_n5_win2_w0.5_c3` | 2.33 / 1592 / 20.6% | 1.98 / 1088 / 3.5% | 3.8 / 1584 / 1.4% |
| `userturn_w1_c100` | 42.05 / 3223 / 40.8% | 27.3 / 5113 / 18.9% | 9.45 / 3934 / 4.1% |
| `userturn_w0.5_c100` | 22.98 / 1830 / 23.2% | 20.15 / 3847 / 13.4% | 6.53 / 2697 / 2.9% |
| `userturn_w0.25_c20` | 11.22 / 864 / 11.2% | 13.7 / 2848 / 9.4% | 4.4 / 1912 / 2.0% |
| `userturn_w0.25_c3` | 2.65 / 205 / 2.7% | 4.53 / 1036 / 3.5% | 3.88 / 1877 / 1.9% |
| `ut_memhop_k20_g0.25_w1_c100` | 41.95 / 3293 / 41.5% | 27.48 / 5434 / 20.2% | 9.62 / 4059 / 4.2% |
| `ut_memhop_k20_g0.5_w1_c100` | 41.75 / 3331 / 41.8% | 27.93 / 5753 / 21.3% | 9.75 / 4172 / 4.4% |
| `ut_memhop_k10_g1_w0.5_c100` | 23.15 / 1972 / 25.0% | 20.7 / 4448 / 15.6% | 6.62 / 2823 / 3.0% |
| `ut_memhop_k10_g0.25_w0.5_c100` | 23.25 / 1900 / 23.9% | 20.27 / 4076 / 14.2% | 6.62 / 2755 / 3.0% |
| `ut_memhop_k40_g0.5_w2_c20` | 18.55 / 1682 / 21.8% | 19.52 / 4120 / 15.2% | 11.8 / 5036 / 5.0% |
| `ut_memhop_k40_g1_w0.5_c10` | 9.68 / 1086 / 14.0% | 11.45 / 2623 / 9.4% | 8.32 / 4185 / 4.7% |
| `ut_nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_g0.25_w1_c100` | 46.83 / 3690 / 46.6% | 29.43 / 5501 / 20.7% | 12.57 / 4638 / 4.7% |
| `ut_nbrhop_msg20_h1t_ti3_g0.25_w1_c100` | 46.48 / 3666 / 46.4% | 29.23 / 5444 / 20.5% | 12.47 / 4625 / 4.7% |
| `ut_nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_g0.25_w0.5_c100` | 31.38 / 2602 / 33.0% | 25.27 / 4816 / 17.3% | 11.38 / 4150 / 4.3% |
| `ut_nbrhop_msg20_h2hst_n3f0.55_sd8_ti3_g0.25_w0.5_c100` | 33.12 / 2720 / 34.3% | 26.7 / 5174 / 18.6% | 12.95 / 4308 / 4.5% |
| `ut_nbrhop_msg20_h1t_ti3_g1_w0.5_c100` | 46.35 / 4108 / 52.2% | 36.17 / 8939 / 33.1% | 18.88 / 7723 / 8.3% |
| `ut_nbrhop_msg20_h2hst_n3f0.55_sd8_ti3_g0.25_w1_c5` | 4.88 / 452 / 5.8% | 6.65 / 1459 / 5.1% | 11.88 / 4318 / 4.3% |
| `memhop_k10_w0.5_c3` | 1.52 / 210 / 2.8% | 2.62 / 1267 / 4.2% | 2.1 / 939 / 0.8% |
| `memhop_k40_w2_c5` | 4.9 / 645 / 8.5% | 5.42 / 1584 / 5.5% | 5.78 / 3286 / 3.7% |
| `memhop_k40_w0.5_c3` | 2.98 / 354 / 4.5% | 3.98 / 1256 / 4.3% | 4.53 / 2347 / 2.6% |
| `nbrhop_msg10_h1hst_n3f0.55_sd8_ti3_w0.5_c10` | 9.57 / 1014 / 13.0% | 14.22 / 4140 / 14.2% | 11.78 / 5106 / 5.3% |
| `subject_msg10_ns1_w1_c10` | 1.25 / 161 / 2.1% | 1.62 / 729 / 2.5% | 0.17 / 101 / 0.1% |
| `fuse_k10_msg10_h1h_n3f0.55_w0.5_c5` | 4.47 / 575 / 7.3% | 6.0 / 1858 / 6.4% | 5.2 / 2428 / 2.4% |
| `fuse_k10_msg10_h1hst_n3f0.55_sd8_ti3_w1_c3` | 3.0 / 360 / 4.7% | 5.8 / 2012 / 7.1% | 12.22 / 6299 / 6.6% |
| `fuse_k20_msg10_h1h_n3f0.55_w0.5_c3` | 2.95 / 390 / 5.0% | 5.2 / 1771 / 6.2% | 6.1 / 2936 / 3.0% |
| `A2fitw0` | 0.0 / 0 / 0.0% | 0.0 / 0 / 0.0% | 0.0 / 0 / 0.0% |
| `userturn_w0.25_c5` | 4.4 / 362 / 4.7% | 6.08 / 1205 / 4.1% | 4.08 / 1891 / 2.0% |
| `userturn_w1_c20` | 18.73 / 1536 / 19.8% | 18.35 / 3535 / 12.7% | 9.35 / 3927 / 4.1% |
| `ut_memhop_k10_g0.5_w1_c5` | 5.0 / 549 / 7.1% | 6.5 / 1408 / 5.1% | 8.4 / 3956 / 3.9% |
| `ut_nbrhop_msg20_h1t_ti3_g0.25_w1_c5` | 4.9 / 483 / 6.2% | 6.4 / 1354 / 4.8% | 11.18 / 4539 / 4.5% |
| `ut_nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_g0.25_w1_c20` | 18.77 / 1657 / 21.4% | 19.48 / 3647 / 13.4% | 12.5 / 4633 / 4.7% |
