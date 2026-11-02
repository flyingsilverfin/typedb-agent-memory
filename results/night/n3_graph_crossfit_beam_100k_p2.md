## beam_100k, extraction p2 (n = 355 questions with evidence; out-of-sample: parameters chosen on the other half of the users)

| strategy family | 8,192: recall, vs A2 fitw0 | 32,768: recall, vs A2 fitw0 | 117,760: recall, vs A2 fitw0 |
|---|---:|---:|---:|
| memhop | 79.6, +3.4 [+1.7, +5.2] | 89.8, +0.2 [-0.3, +0.6] | 98.4, +0.1 [-0.5, +0.9] |
| nbrhop | 79.4, +3.2 [+1.0, +5.4] | 89.7, +0.1 [-1.5, +1.5] | 98.1, -0.1 [-0.6, +0.2] |
| subject | 77.2, +1.0 [+0.1, +2.0] | 89.7, +0.1 [-0.1, +0.4] | 98.3, +0.0 [+0.0, +0.1] |
| subject_block | 77.7, +1.4 [+0.7, +2.4] | 89.9, +0.3 [+0.0, +0.6] | 98.2, +0.0 [+0.0, +0.0] |
| fuse | 78.4, +2.1 [-0.2, +4.4] | 91.1, +1.5 [+0.6, +2.5] | 97.8, -0.5 [-1.0, +0.1] |
| window | 77.5, +1.3 [+0.2, +2.4] | 90.1, +0.5 [-0.4, +1.3] | 98.4, +0.1 [-0.4, +0.8] |
| userturn | 84.4, +8.2 [+5.8, +10.7] | 91.5, +1.9 [+0.9, +2.9] | 98.3, +0.0 [-0.3, +0.3] |
| ut_memhop | 84.5, +8.3 [+5.9, +10.8] | 91.7, +2.1 [+1.2, +3.2] | 97.7, -0.5 [-1.1, -0.0] |
| ut_nbrhop | 84.6, +8.4 [+6.0, +11.1] | 90.8, +1.1 [-0.0, +2.3] | 97.5, -0.7 [-1.6, +0.2] |
| any | 77.9, +1.7 [-0.5, +3.8] | 89.7, +0.1 [-1.5, +1.5] | 98.0, -0.2 [-0.6, +0.1] |
| memhop+safe | 77.6, +1.4 [+0.2, +2.5] | 89.8, +0.2 [-0.3, +0.6] | 98.4, +0.1 [-0.5, +0.9] |
| nbrhop+safe | 79.6, +3.4 [+2.0, +4.9] | 89.7, +0.1 [-1.5, +1.5] | 98.0, -0.2 [-0.7, +0.1] |
| subject+safe | 77.4, +1.1 [+0.1, +2.3] | 89.7, +0.1 [-0.1, +0.4] | 98.3, +0.0 [+0.0, +0.1] |
| subject_block+safe | 77.7, +1.4 [+0.7, +2.4] | 89.9, +0.3 [+0.0, +0.6] | 98.2, +0.0 [+0.0, +0.0] |
| fuse+safe | 77.9, +1.7 [+0.3, +3.0] | 91.1, +1.5 [+0.6, +2.5] | 97.6, -0.6 [-1.2, -0.1] |
| window+safe | 76.6, +0.4 [-0.5, +1.1] | 90.1, +0.5 [-0.4, +1.3] | 98.4, +0.1 [-0.4, +0.8] |
| userturn+safe | 80.4, +4.2 [+2.4, +6.0] | 90.9, +1.2 [+0.3, +2.3] | 98.3, +0.0 [-0.3, +0.3] |
| ut_memhop+safe | 81.0, +4.8 [+3.0, +6.7] | 91.7, +2.1 [+1.2, +3.2] | 97.7, -0.5 [-1.1, -0.0] |
| ut_nbrhop+safe | 82.1, +5.8 [+3.8, +8.0] | 90.7, +1.1 [+0.3, +2.0] | 97.5, -0.8 [-1.5, +0.1] |
| any+safe | 79.6, +3.4 [+2.0, +4.9] | 89.7, +0.1 [-1.5, +1.5] | 98.0, -0.2 [-0.6, +0.1] |

Baseline A2 fitw0: 8,192 76.2, 32,768 89.6, 117,760 98.2

**memhop**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `memhop_k40_w0.5_c20` (in-sample 81.0 vs base 76.0); even -> `memhop_k40_w0.5_c100` (in-sample 78.8 vs base 76.4)
* 32,768: odd -> `memhop_k40_w2_c5` (in-sample 90.5 vs base 89.7); even -> `memhop_k5_w1_c3` (in-sample 90.2 vs base 89.5)
* 117,760: odd -> `memhop_k40_win1_w0.5_c3` (in-sample 98.1 vs base 97.7); even -> `memhop_k20_win1_w0.5_c3` (in-sample 99.3 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 95.2, +2.0 [-2.8, +7.3] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 60.9, +11.8 [+7.8, +15.9] | 75.8, +2.0 [+0.4, +3.9] | 95.8, +1.2 [-0.6, +3.2] |
| cat:information_extraction | 74.2, -5.0 [-10.4, -0.8] | 93.3, +0.0 [+0.0, +0.0] | 100.0, +2.5 [+0.0, +7.5] |
| cat:instruction_following | 90.6, +4.0 [-0.6, +10.6] | 98.8, +0.0 [+0.0, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 95.0, +3.1 [+0.4, +6.7] | 97.1, -0.8 [-2.5, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 79.5, +9.3 [+2.8, +16.1] | 89.8, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 94.0, +5.1 [+0.0, +12.8] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 24.6, +0.3 [-2.7, +3.4] | 54.1, +0.2 [-2.9, +3.0] | 91.3, -1.7 [-4.2, +0.3] |
| cat:temporal_reasoning | 97.5, +0.0 [-3.8, +3.8] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 95.2, +2.0 [-2.8, +7.3] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 95.0, +3.1 [+0.4, +6.7] | 97.1, -0.8 [-2.5, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 79.2, +5.9 [+3.0, +8.9] | 87.9, +1.0 [+0.2, +2.0] | 97.9, +0.6 [-0.3, +1.6] |

**nbrhop**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `nbrhop_msg20_h2hst_n3f0.55_sd8_ti3_w0.5_c100` (in-sample 80.8 vs base 76.0); even -> `nbrhop_msg20_h1t_ti3_w0.5_c100` (in-sample 79.2 vs base 76.4)
* 32,768: odd -> `nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_w2_c100` (in-sample 92.1 vs base 89.7); even -> `nbrhop_mem10_h2hst_n3f0.55_sd8_ti3_w0.5_c100` (in-sample 91.6 vs base 89.5)
* 117,760: odd -> `nbrhop_msg20_h1t_ti3_w0.5_c100` (in-sample 99.0 vs base 97.7); even -> `nbrhop_msg10_h1t_ti3_w0.5_c3` (in-sample 99.1 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 92.0, -1.2 [-8.8, +5.0] | 98.2, +2.5 [-2.5, +7.5] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 64.7, +15.5 [+7.8, +23.5] | 82.8, +9.1 [+3.7, +15.0] | 94.9, +0.4 [-1.0, +2.0] |
| cat:information_extraction | 74.2, -5.0 [-10.4, -0.8] | 92.5, -0.8 [-2.5, +0.0] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 90.6, +4.0 [-5.0, +13.1] | 95.0, -3.8 [-10.0, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 96.0, +4.2 [+0.8, +8.3] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 78.0, +7.8 [+1.9, +14.3] | 91.3, +1.5 [-1.0, +4.4] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 94.0, +5.1 [+0.0, +12.8] | 94.0, -6.0 [-13.7, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 23.5, -0.9 [-5.2, +3.4] | 51.8, -2.0 [-7.0, +3.6] | 92.4, -0.5 [-3.5, +2.1] |
| cat:temporal_reasoning | 96.2, -1.2 [-5.0, +2.5] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 92.0, -1.2 [-8.8, +5.0] | 98.2, +2.5 [-2.5, +7.5] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 96.0, +4.2 [+0.8, +8.3] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 80.5, +7.1 [+2.4, +12.0] | 91.4, +4.5 [+1.7, +7.7] | 97.5, +0.2 [-0.5, +1.0] |

**subject**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `subject_msg20_ns1_w1_c5` (in-sample 77.8 vs base 76.0); even -> `subject_msg20_ns1_w2_c10` (in-sample 77.3 vs base 76.4)
* 32,768: odd -> `subject_msg10_ns2_w2_c3` (in-sample 90.3 vs base 89.7); even -> `subject_mem20_ns1_w1_c20` (in-sample 90.0 vs base 89.5)
* 117,760: odd -> `subject_msg10_ns2_w0.5_c3` (in-sample 97.8 vs base 97.7); even -> `subject_msg10_ns1_w1_c5` (in-sample 99.0 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 94.5, +1.2 [-2.5, +5.0] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 54.4, +5.3 [+1.6, +9.7] | 75.3, +1.5 [+0.0, +3.5] | 94.5, +0.0 [+0.0, +0.0] |
| cat:information_extraction | 78.3, -0.8 [-2.5, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 86.7, +0.0 [+0.0, +0.0] | 98.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:knowledge_update | 91.9, +0.0 [+0.0, +0.0] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 71.2, +1.0 [-0.5, +3.1] | 89.8, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 91.5, +2.6 [+0.0, +7.7] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 25.3, +1.0 [+0.0, +2.1] | 53.4, -0.5 [-2.5, +1.5] | 93.3, +0.3 [+0.0, +0.9] |
| cat:temporal_reasoning | 96.2, -1.2 [-3.8, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 94.5, +1.2 [-2.5, +5.0] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 91.9, +0.0 [+0.0, +0.0] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 75.3, +2.0 [-0.4, +4.6] | 87.7, +0.8 [+0.0, +1.7] | 97.3, +0.0 [+0.0, +0.0] |

**subject_block**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `subject_msg20_ns1_block_w1_c10_cf0.25` (in-sample 77.8 vs base 76.0); even -> `subject_msg20_ns1_block_w1_c40_cf0.25` (in-sample 78.0 vs base 76.4)
* 32,768: odd -> `subject_msg10_ns2_block_w1_c20_cf0.1` (in-sample 90.4 vs base 89.7); even -> `subject_msg20_ns1_block_w1_c40_cf0.1` (in-sample 89.9 vs base 89.5)
* 117,760: odd -> `subject_msg10_ns1_block_w1_c10_cf0.1` (in-sample 97.7 vs base 97.7); even -> `subject_msg10_ns1_block_w1_c40_cf0.1` (in-sample 98.8 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 95.8, +2.5 [+0.0, +6.2] | 97.0, +1.2 [+0.0, +3.8] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 55.0, +5.9 [+1.6, +10.8] | 74.7, +0.9 [+0.0, +2.3] | 94.5, +0.0 [+0.0, +0.0] |
| cat:information_extraction | 79.2, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 86.7, +0.0 [+0.0, +0.0] | 98.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:knowledge_update | 91.9, +0.0 [+0.0, +0.0] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 71.3, +1.1 [+0.0, +2.9] | 89.8, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 91.5, +2.6 [+0.0, +7.7] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 25.3, +1.0 [+0.2, +2.0] | 54.1, +0.2 [+0.0, +0.6] | 93.0, +0.0 [+0.0, +0.0] |
| cat:temporal_reasoning | 97.5, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 95.8, +2.5 [+0.0, +6.2] | 97.0, +1.2 [+0.0, +3.8] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 91.9, +0.0 [+0.0, +0.0] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 76.2, +2.9 [+0.7, +5.6] | 87.3, +0.5 [+0.0, +1.2] | 97.3, +0.0 [+0.0, +0.0] |

**fuse**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c100` (in-sample 79.6 vs base 76.0); even -> `fuse_k20_msg10_h1hst_n3f0.55_sd8_ti3_w1_c100` (in-sample 80.2 vs base 76.4)
* 32,768: odd -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w2_c20` (in-sample 91.9 vs base 89.7); even -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w1_c20` (in-sample 91.4 vs base 89.5)
* 117,760: odd -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c20` (in-sample 98.8 vs base 97.7); even -> `fuse_k10_msg10_h1hst_n3f0.55_sd8_ti3_w1_c3` (in-sample 98.9 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 91.7, -1.6 [-8.3, +5.1] | 100.0, +4.2 [+0.5, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 65.4, +16.3 [+8.3, +24.1] | 81.7, +7.9 [+3.3, +13.1] | 93.5, -1.0 [-3.3, +0.9] |
| cat:information_extraction | 72.9, -6.2 [-11.7, -1.7] | 93.3, +0.0 [+0.0, +0.0] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 81.9, -4.8 [-15.6, +5.6] | 98.8, +0.0 [+0.0, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 97.1, +5.2 [+1.5, +9.6] | 97.5, -0.4 [-1.2, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 77.7, +7.5 [+2.4, +12.9] | 91.2, +1.4 [-1.0, +4.3] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 91.5, +2.6 [-5.1, +12.8] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 24.6, +0.3 [-3.6, +4.3] | 54.1, +0.2 [-4.3, +4.7] | 91.0, -2.0 [-6.3, +2.2] |
| cat:temporal_reasoning | 97.5, +0.0 [-3.8, +3.8] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 91.7, -1.6 [-8.3, +5.1] | 100.0, +4.2 [+0.5, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 97.1, +5.2 [+1.5, +9.6] | 97.5, -0.4 [-1.2, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 81.4, +8.1 [+3.6, +12.8] | 90.8, +4.0 [+1.6, +6.7] | 96.8, -0.5 [-1.7, +0.5] |

**window**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `window_n20_win2_w1_c20_cf0.05` (in-sample 76.8 vs base 76.0); even -> `window_n20_win2_w1_c20_cf0.05` (in-sample 78.3 vs base 76.4)
* 32,768: odd -> `window_n20_win1_w1_c20_cf0.05` (in-sample 90.4 vs base 89.7); even -> `window_n20_win1_w2_c100` (in-sample 91.0 vs base 89.5)
* 117,760: odd -> `window_n20_win2_w0.5_c3` (in-sample 98.0 vs base 97.7); even -> `window_n5_win2_w0.5_c3` (in-sample 99.4 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 93.2, +0.0 [+0.0, +0.0] | 98.2, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 51.5, +2.4 [-0.1, +4.8] | 75.6, +1.9 [-0.6, +5.1] | 94.2, -0.3 [-1.7, +0.9] |
| cat:information_extraction | 79.6, +0.4 [+0.0, +1.2] | 91.2, -2.1 [-7.5, +1.2] | 100.0, +2.5 [+0.0, +7.5] |
| cat:instruction_following | 86.0, -0.6 [-6.9, +4.4] | 98.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:knowledge_update | 94.2, +2.3 [+0.0, +5.4] | 99.2, +1.2 [+0.0, +3.8] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 72.4, +2.2 [-1.0, +5.9] | 90.0, +0.2 [-0.6, +1.0] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 91.5, +2.6 [+0.0, +7.7] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 25.9, +1.5 [+0.3, +3.1] | 54.5, +0.6 [-2.1, +3.3] | 91.7, -1.3 [-3.4, +0.0] |
| cat:temporal_reasoning | 98.8, +1.2 [+0.0, +3.8] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 93.2, +0.0 [+0.0, +0.0] | 98.2, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 94.2, +2.3 [+0.0, +5.4] | 99.2, +1.2 [+0.0, +3.8] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 75.1, +1.8 [+0.2, +3.6] | 87.8, +0.9 [-0.3, +2.5] | 97.1, -0.2 [-0.8, +0.5] |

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

* 8,192: odd -> `ut_memhop_k20_g0.25_w1_c100` (in-sample 84.9 vs base 76.0); even -> `ut_memhop_k20_g0.25_w1_c100` (in-sample 84.1 vs base 76.4)
* 32,768: odd -> `ut_memhop_k10_g0.5_w0.5_c100` (in-sample 91.3 vs base 89.7); even -> `ut_memhop_k10_g0.5_w0.5_c100` (in-sample 92.1 vs base 89.5)
* 117,760: odd -> `ut_memhop_k40_g0.5_w2_c20` (in-sample 98.1 vs base 97.7); even -> `ut_memhop_k40_g0.25_w0.5_c5` (in-sample 98.6 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 97.0, +3.8 [+0.0, +8.8] | 98.8, +3.0 [+0.0, +6.8] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 77.0, +27.8 [+21.3, +34.7] | 84.9, +11.1 [+6.0, +17.1] | 93.9, -0.7 [-2.6, +1.3] |
| cat:information_extraction | 74.6, -4.6 [-12.5, +3.3] | 95.0, +1.7 [+0.0, +4.6] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 98.8, +12.1 [+3.8, +21.7] | 98.8, +0.0 [+0.0, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 97.9, +6.0 [+1.7, +11.3] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 83.0, +12.8 [+5.3, +20.9] | 92.5, +2.6 [+0.3, +5.6] | 97.4, -1.8 [-4.5, +0.0] |
| cat:preference_following | 100.0, +11.1 [+2.6, +21.4] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 26.6, +2.3 [-2.2, +6.9] | 54.3, +0.4 [-3.4, +4.0] | 92.0, -1.0 [-3.7, +1.6] |
| cat:temporal_reasoning | 100.0, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 97.0, +3.8 [+0.0, +8.8] | 98.8, +3.0 [+0.0, +6.8] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 97.9, +6.0 [+1.7, +11.3] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 88.5, +15.2 [+10.7, +19.9] | 92.5, +5.6 [+2.8, +8.7] | 97.0, -0.3 [-1.3, +0.7] |

**ut_nbrhop**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `ut_nbrhop_msg20_h1t_ti3_g0.25_w1_c100` (in-sample 84.8 vs base 76.0); even -> `ut_nbrhop_msg20_h2hst_n3f0.55_sd8_ti3_g0.25_w1_c100` (in-sample 84.9 vs base 76.4)
* 32,768: odd -> `ut_nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_g1_w0.5_c100` (in-sample 91.9 vs base 89.7); even -> `ut_nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_g0.25_w2_c20` (in-sample 92.5 vs base 89.5)
* 117,760: odd -> `ut_nbrhop_msg20_h2hst_n3f0.55_sd8_ti3_g1_w0.5_c20` (in-sample 98.7 vs base 97.7); even -> `ut_nbrhop_msg20_h1t_ti3_g1_w0.5_c5` (in-sample 98.5 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 98.2, +5.0 [+1.2, +10.0] | 100.0, +4.2 [+0.5, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 80.2, +31.1 [+23.1, +39.7] | 84.1, +10.3 [+5.7, +15.2] | 92.8, -1.7 [-4.9, +1.1] |
| cat:information_extraction | 72.5, -6.7 [-15.4, +1.7] | 89.6, -3.8 [-9.2, +1.2] | 99.6, +2.1 [-1.2, +7.5] |
| cat:instruction_following | 97.5, +10.8 [+2.9, +20.4] | 98.8, +0.0 [+0.0, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 97.9, +6.0 [+1.7, +11.3] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 82.7, +12.5 [+5.0, +20.7] | 90.2, +0.4 [-2.7, +3.5] | 97.7, -1.5 [-4.2, +0.0] |
| cat:preference_following | 100.0, +11.1 [+2.6, +21.4] | 100.0, +0.0 [+0.0, +0.0] | 99.2, -0.8 [-2.6, +0.0] |
| cat:summarization | 27.3, +3.0 [-2.3, +8.3] | 52.8, -1.1 [-5.6, +4.1] | 89.3, -3.6 [-8.5, +0.9] |
| cat:temporal_reasoning | 100.0, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 98.2, +5.0 [+1.2, +10.0] | 100.0, +4.2 [+0.5, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 97.9, +6.0 [+1.7, +11.3] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 90.1, +16.8 [+11.6, +22.4] | 92.0, +5.2 [+2.6, +8.0] | 96.4, -0.9 [-2.4, +0.6] |

**any**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `memhop_k40_w0.5_c20` (in-sample 81.0 vs base 76.0); even -> `fuse_k20_msg10_h1hst_n3f0.55_sd8_ti3_w1_c100` (in-sample 80.2 vs base 76.4)
* 32,768: odd -> `nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_w2_c100` (in-sample 92.1 vs base 89.7); even -> `nbrhop_mem10_h2hst_n3f0.55_sd8_ti3_w0.5_c100` (in-sample 91.6 vs base 89.5)
* 117,760: odd -> `nbrhop_msg20_h1t_ti3_w0.5_c100` (in-sample 99.0 vs base 97.7); even -> `memhop_k20_win1_w0.5_c3` (in-sample 99.3 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 91.7, -1.6 [-7.4, +4.0] | 98.2, +2.5 [-2.5, +7.5] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 64.5, +15.4 [+8.0, +22.7] | 82.8, +9.1 [+3.7, +15.0] | 94.9, +0.3 [-1.1, +1.9] |
| cat:information_extraction | 72.9, -6.2 [-11.7, -1.7] | 92.5, -0.8 [-2.5, +0.0] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 84.4, -2.3 [-11.9, +7.1] | 95.0, -3.8 [-10.0, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 95.0, +3.1 [+0.4, +6.7] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 78.0, +7.8 [+1.9, +14.3] | 91.3, +1.5 [-1.0, +4.4] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 88.9, +0.0 [-7.7, +7.7] | 94.0, -6.0 [-13.7, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 22.9, -1.5 [-5.0, +2.0] | 51.8, -2.0 [-7.0, +3.6] | 91.8, -1.1 [-3.2, +0.0] |
| cat:temporal_reasoning | 97.5, +0.0 [-3.8, +3.8] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 91.7, -1.6 [-7.4, +4.0] | 98.2, +2.5 [-2.5, +7.5] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 95.0, +3.1 [+0.4, +6.7] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 81.0, +7.7 [+3.3, +12.3] | 91.4, +4.5 [+1.7, +7.7] | 97.4, +0.2 [-0.5, +0.9] |

**memhop+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `memhop_k10_w1_c10` (in-sample 77.9 vs base 76.0); even -> `memhop_k20_w1_c5` (in-sample 78.3 vs base 76.4)
* 32,768: odd -> `memhop_k40_w2_c5` (in-sample 90.5 vs base 89.7); even -> `memhop_k5_w1_c3` (in-sample 90.2 vs base 89.5)
* 117,760: odd -> `memhop_k40_win1_w0.5_c3` (in-sample 98.1 vs base 97.7); even -> `memhop_k20_win1_w0.5_c3` (in-sample 99.3 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 95.0, +1.8 [+0.0, +4.8] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 53.6, +4.5 [+0.9, +8.1] | 75.8, +2.0 [+0.4, +3.9] | 95.8, +1.2 [-0.6, +3.2] |
| cat:information_extraction | 77.9, -1.2 [-3.8, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 100.0, +2.5 [+0.0, +7.5] |
| cat:instruction_following | 84.8, -1.9 [-8.1, +2.5] | 98.8, +0.0 [+0.0, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 93.8, +1.9 [+0.0, +5.0] | 97.1, -0.8 [-2.5, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 75.3, +5.1 [+1.0, +9.8] | 89.8, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 88.9, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 25.2, +0.9 [-0.7, +2.9] | 54.1, +0.2 [-2.9, +3.0] | 91.3, -1.7 [-4.2, +0.3] |
| cat:temporal_reasoning | 98.8, +1.2 [+0.0, +3.8] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 95.0, +1.8 [+0.0, +4.8] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 93.8, +1.9 [+0.0, +5.0] | 97.1, -0.8 [-2.5, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 76.2, +2.9 [+0.8, +5.1] | 87.9, +1.0 [+0.2, +2.0] | 97.9, +0.6 [-0.3, +1.6] |

**nbrhop+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `nbrhop_msg20_h1t_ti3_w0.5_c5` (in-sample 80.4 vs base 76.0); even -> `nbrhop_msg20_h1t_ti3_w0.5_c5` (in-sample 78.7 vs base 76.4)
* 32,768: odd -> `nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_w2_c100` (in-sample 92.1 vs base 89.7); even -> `nbrhop_mem10_h2hst_n3f0.55_sd8_ti3_w0.5_c100` (in-sample 91.6 vs base 89.5)
* 117,760: odd -> `nbrhop_msg20_h1t_ti3_w0.5_c100` (in-sample 99.0 vs base 97.7); even -> `nbrhop_mem10_h1h_n3f0.55_w0.5_c5` (in-sample 98.9 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 95.8, +2.5 [+0.0, +6.2] | 98.2, +2.5 [-2.5, +7.5] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 53.1, +4.0 [+0.9, +7.3] | 82.8, +9.1 [+3.7, +15.0] | 94.5, -0.0 [-1.2, +1.3] |
| cat:information_extraction | 79.2, +0.0 [+0.0, +0.0] | 92.5, -0.8 [-2.5, +0.0] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 92.9, +6.2 [+0.0, +13.8] | 95.0, -3.8 [-10.0, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 95.2, +3.3 [+0.0, +7.5] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 76.5, +6.3 [+2.0, +11.1] | 91.3, +1.5 [-1.0, +4.4] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 94.0, +5.1 [+0.0, +12.8] | 94.0, -6.0 [-13.7, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 25.6, +1.3 [-0.1, +3.2] | 51.8, -2.0 [-7.0, +3.6] | 92.2, -0.7 [-3.6, +1.6] |
| cat:temporal_reasoning | 98.8, +1.2 [+0.0, +3.8] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 95.8, +2.5 [+0.0, +6.2] | 98.2, +2.5 [-2.5, +7.5] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 95.2, +3.3 [+0.0, +7.5] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 75.9, +2.6 [+0.8, +4.8] | 91.4, +4.5 [+1.7, +7.7] | 97.3, -0.0 [-0.6, +0.7] |

**subject+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `subject_msg20_ns1_w1_c5` (in-sample 77.8 vs base 76.0); even -> `subject_msg10_ns1_w1_c5` (in-sample 77.2 vs base 76.4)
* 32,768: odd -> `subject_msg10_ns2_w2_c3` (in-sample 90.3 vs base 89.7); even -> `subject_mem20_ns1_w1_c20` (in-sample 90.0 vs base 89.5)
* 117,760: odd -> `subject_msg10_ns2_w0.5_c3` (in-sample 97.8 vs base 97.7); even -> `subject_msg10_ns1_w1_c5` (in-sample 99.0 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 95.8, +2.5 [+0.0, +6.2] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 54.4, +5.3 [+1.6, +9.7] | 75.3, +1.5 [+0.0, +3.5] | 94.5, +0.0 [+0.0, +0.0] |
| cat:information_extraction | 78.3, -0.8 [-2.5, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 84.2, -2.5 [-7.5, +0.0] | 98.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:knowledge_update | 93.1, +1.2 [+0.0, +3.8] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 71.2, +1.0 [-0.5, +3.1] | 89.8, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 91.5, +2.6 [+0.0, +7.7] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 25.5, +1.2 [+0.2, +2.4] | 53.4, -0.5 [-2.5, +1.5] | 93.3, +0.3 [+0.0, +0.9] |
| cat:temporal_reasoning | 97.5, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 95.8, +2.5 [+0.0, +6.2] | 95.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 93.1, +1.2 [+0.0, +3.8] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 75.9, +2.6 [+0.8, +5.0] | 87.7, +0.8 [+0.0, +1.7] | 97.3, +0.0 [+0.0, +0.0] |

**subject_block+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `subject_msg20_ns1_block_w1_c10_cf0.25` (in-sample 77.8 vs base 76.0); even -> `subject_msg20_ns1_block_w1_c40_cf0.25` (in-sample 78.0 vs base 76.4)
* 32,768: odd -> `subject_msg10_ns2_block_w1_c20_cf0.1` (in-sample 90.4 vs base 89.7); even -> `subject_msg20_ns1_block_w1_c40_cf0.1` (in-sample 89.9 vs base 89.5)
* 117,760: odd -> `subject_msg10_ns1_block_w1_c10_cf0.1` (in-sample 97.7 vs base 97.7); even -> `subject_msg10_ns1_block_w1_c40_cf0.1` (in-sample 98.8 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 95.8, +2.5 [+0.0, +6.2] | 97.0, +1.2 [+0.0, +3.8] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 55.0, +5.9 [+1.6, +10.8] | 74.7, +0.9 [+0.0, +2.3] | 94.5, +0.0 [+0.0, +0.0] |
| cat:information_extraction | 79.2, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 86.7, +0.0 [+0.0, +0.0] | 98.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:knowledge_update | 91.9, +0.0 [+0.0, +0.0] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 71.3, +1.1 [+0.0, +2.9] | 89.8, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 91.5, +2.6 [+0.0, +7.7] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 25.3, +1.0 [+0.2, +2.0] | 54.1, +0.2 [+0.0, +0.6] | 93.0, +0.0 [+0.0, +0.0] |
| cat:temporal_reasoning | 97.5, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 95.8, +2.5 [+0.0, +6.2] | 97.0, +1.2 [+0.0, +3.8] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 91.9, +0.0 [+0.0, +0.0] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 76.2, +2.9 [+0.7, +5.6] | 87.3, +0.5 [+0.0, +1.2] | 97.3, +0.0 [+0.0, +0.0] |

**fuse+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c10` (in-sample 79.5 vs base 76.0); even -> `fuse_k20_msg10_h1hst_n3f0.55_sd8_ti3_w0.5_c3` (in-sample 78.1 vs base 76.4)
* 32,768: odd -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w2_c20` (in-sample 91.9 vs base 89.7); even -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w1_c20` (in-sample 91.4 vs base 89.5)
* 117,760: odd -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c20` (in-sample 98.8 vs base 97.7); even -> `fuse_k10_msg20_h1h_n3f0.55_w0.5_c3` (in-sample 98.8 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 93.8, +0.5 [-3.2, +4.2] | 100.0, +4.2 [+0.5, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 53.4, +4.2 [+1.4, +7.4] | 81.7, +7.9 [+3.3, +13.1] | 93.0, -1.5 [-3.6, +0.0] |
| cat:information_extraction | 75.4, -3.8 [-8.3, -0.4] | 93.3, +0.0 [+0.0, +0.0] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 85.6, -1.0 [-7.5, +4.2] | 98.8, +0.0 [+0.0, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 95.8, +4.0 [+0.6, +8.1] | 97.5, -0.4 [-1.2, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 75.8, +5.6 [+1.3, +10.4] | 91.2, +1.4 [-1.0, +4.3] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 91.5, +2.6 [+0.0, +7.7] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 26.0, +1.6 [+0.1, +3.5] | 54.1, +0.2 [-4.3, +4.7] | 89.9, -3.1 [-7.1, +0.6] |
| cat:temporal_reasoning | 98.8, +1.2 [+0.0, +3.8] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 93.8, +0.5 [-3.2, +4.2] | 100.0, +4.2 [+0.5, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 95.8, +4.0 [+0.6, +8.1] | 97.5, -0.4 [-1.2, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 76.0, +2.7 [+1.0, +4.8] | 90.8, +4.0 [+1.6, +6.7] | 96.5, -0.8 [-1.8, +0.0] |

**window+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `A2fitw0` (in-sample 76.0 vs base 76.0); even -> `window_n20_win2_w1_c20_cf0.05` (in-sample 78.3 vs base 76.4)
* 32,768: odd -> `window_n20_win1_w1_c20_cf0.05` (in-sample 90.4 vs base 89.7); even -> `window_n20_win1_w2_c100` (in-sample 91.0 vs base 89.5)
* 117,760: odd -> `window_n20_win2_w0.5_c3` (in-sample 98.0 vs base 97.7); even -> `window_n5_win2_w0.5_c3` (in-sample 99.4 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 93.2, +0.0 [+0.0, +0.0] | 98.2, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 50.7, +1.6 [+0.3, +3.4] | 75.6, +1.9 [-0.6, +5.1] | 94.2, -0.3 [-1.7, +0.9] |
| cat:information_extraction | 79.2, +0.0 [+0.0, +0.0] | 91.2, -2.1 [-7.5, +1.2] | 100.0, +2.5 [+0.0, +7.5] |
| cat:instruction_following | 85.4, -1.2 [-7.5, +3.8] | 98.8, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:knowledge_update | 94.2, +2.3 [+0.0, +5.4] | 99.2, +1.2 [+0.0, +3.8] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 69.9, -0.3 [-2.5, +1.5] | 90.0, +0.2 [-0.6, +1.0] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 88.9, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 25.6, +1.3 [+0.2, +2.8] | 54.5, +0.6 [-2.1, +3.3] | 91.7, -1.3 [-3.4, +0.0] |
| cat:temporal_reasoning | 97.5, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 93.2, +0.0 [+0.0, +0.0] | 98.2, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 94.2, +2.3 [+0.0, +5.4] | 99.2, +1.2 [+0.0, +3.8] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 74.1, +0.8 [+0.1, +1.7] | 87.8, +0.9 [-0.3, +2.5] | 97.1, -0.2 [-0.8, +0.5] |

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

* 8,192: odd -> `ut_memhop_k20_g0.25_w1_c100` (in-sample 84.9 vs base 76.0); even -> `ut_memhop_k10_g0.25_w2_c5` (in-sample 79.2 vs base 76.4)
* 32,768: odd -> `ut_memhop_k10_g0.5_w0.5_c100` (in-sample 91.3 vs base 89.7); even -> `ut_memhop_k10_g0.5_w0.5_c100` (in-sample 92.1 vs base 89.5)
* 117,760: odd -> `ut_memhop_k40_g0.5_w2_c20` (in-sample 98.1 vs base 97.7); even -> `ut_memhop_k40_g0.25_w0.5_c5` (in-sample 98.6 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 94.5, +1.2 [+0.0, +3.8] | 98.8, +3.0 [+0.0, +6.8] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 66.1, +17.0 [+11.3, +23.0] | 84.9, +11.1 [+6.0, +17.1] | 93.9, -0.7 [-2.6, +1.3] |
| cat:information_extraction | 73.8, -5.4 [-12.1, -0.4] | 95.0, +1.7 [+0.0, +4.6] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 93.8, +7.1 [+1.2, +13.8] | 98.8, +0.0 [+0.0, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 97.5, +5.6 [+1.2, +11.0] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 80.1, +9.9 [+3.9, +17.1] | 92.5, +2.6 [+0.3, +5.6] | 97.4, -1.8 [-4.5, +0.0] |
| cat:preference_following | 92.3, +3.4 [+0.0, +9.4] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 25.9, +1.6 [-1.8, +5.1] | 54.3, +0.4 [-3.4, +4.0] | 92.0, -1.0 [-3.7, +1.6] |
| cat:temporal_reasoning | 100.0, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 94.5, +1.2 [+0.0, +3.8] | 98.8, +3.0 [+0.0, +6.8] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 97.5, +5.6 [+1.2, +11.0] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 83.1, +9.8 [+6.2, +13.6] | 92.5, +5.6 [+2.8, +8.7] | 97.0, -0.3 [-1.3, +0.7] |

**ut_nbrhop+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `ut_nbrhop_msg20_h1t_ti3_g0.25_w1_c100` (in-sample 84.8 vs base 76.0); even -> `ut_nbrhop_msg20_h1t_ti3_g0.25_w1_c5` (in-sample 79.6 vs base 76.4)
* 32,768: odd -> `ut_nbrhop_msg20_h1t_ti3_g0.25_w1_c5` (in-sample 90.3 vs base 89.7); even -> `ut_nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_g0.25_w2_c20` (in-sample 92.5 vs base 89.5)
* 117,760: odd -> `ut_nbrhop_msg20_h2hst_n3f0.55_sd8_ti3_g1_w0.5_c20` (in-sample 98.7 vs base 97.7); even -> `A2fitw0` (in-sample 98.8 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 97.0, +3.8 [+0.0, +8.8] | 100.0, +4.2 [+0.5, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 69.1, +19.9 [+13.1, +27.4] | 80.9, +7.1 [+3.8, +11.0] | 91.5, -3.1 [-5.8, -0.9] |
| cat:information_extraction | 72.1, -7.1 [-14.2, -1.7] | 91.2, -2.1 [-5.4, +0.0] | 99.6, +2.1 [-1.2, +7.5] |
| cat:instruction_following | 95.0, +8.3 [+2.1, +16.2] | 98.8, +0.0 [+0.0, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 96.9, +5.0 [+0.8, +10.4] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 81.2, +11.0 [+4.9, +18.2] | 90.3, +0.4 [-2.2, +3.1] | 98.9, -0.2 [-0.8, +0.0] |
| cat:preference_following | 94.9, +6.0 [+0.0, +13.7] | 100.0, +0.0 [+0.0, +0.0] | 99.2, -0.8 [-2.6, +0.0] |
| cat:summarization | 27.2, +2.9 [-1.0, +6.9] | 54.1, +0.3 [-2.8, +3.3] | 89.2, -3.8 [-7.2, -0.9] |
| cat:temporal_reasoning | 100.0, +2.5 [+0.0, +6.2] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 97.0, +3.8 [+0.0, +8.8] | 100.0, +4.2 [+0.5, +8.8] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 96.9, +5.0 [+0.8, +10.4] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 84.5, +11.2 [+7.0, +15.9] | 90.4, +3.5 [+1.8, +5.7] | 95.7, -1.5 [-2.9, -0.4] |

**any+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `nbrhop_msg20_h1t_ti3_w0.5_c5` (in-sample 80.4 vs base 76.0); even -> `nbrhop_msg20_h1t_ti3_w0.5_c5` (in-sample 78.7 vs base 76.4)
* 32,768: odd -> `nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_w2_c100` (in-sample 92.1 vs base 89.7); even -> `nbrhop_mem10_h2hst_n3f0.55_sd8_ti3_w0.5_c100` (in-sample 91.6 vs base 89.5)
* 117,760: odd -> `nbrhop_msg20_h1t_ti3_w0.5_c100` (in-sample 99.0 vs base 97.7); even -> `memhop_k20_win1_w0.5_c3` (in-sample 99.3 vs base 98.8)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:contradiction_resolution | 95.8, +2.5 [+0.0, +6.2] | 98.2, +2.5 [-2.5, +7.5] | 100.0, +0.0 [+0.0, +0.0] |
| cat:event_ordering | 53.1, +4.0 [+0.9, +7.3] | 82.8, +9.1 [+3.7, +15.0] | 94.9, +0.3 [-1.1, +1.9] |
| cat:information_extraction | 79.2, +0.0 [+0.0, +0.0] | 92.5, -0.8 [-2.5, +0.0] | 97.5, +0.0 [+0.0, +0.0] |
| cat:instruction_following | 92.9, +6.2 [+0.0, +13.8] | 95.0, -3.8 [-10.0, +0.0] | 98.8, -1.2 [-3.8, +0.0] |
| cat:knowledge_update | 95.2, +3.3 [+0.0, +7.5] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| cat:multi_session_reasoning | 76.5, +6.3 [+2.0, +11.1] | 91.3, +1.5 [-1.0, +4.4] | 99.2, +0.0 [+0.0, +0.0] |
| cat:preference_following | 94.0, +5.1 [+0.0, +12.8] | 94.0, -6.0 [-13.7, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:summarization | 25.6, +1.3 [-0.1, +3.2] | 51.8, -2.0 [-7.0, +3.6] | 91.8, -1.1 [-3.2, +0.0] |
| cat:temporal_reasoning | 98.8, +1.2 [+0.0, +3.8] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:contradiction | 95.8, +2.5 [+0.0, +6.2] | 98.2, +2.5 [-2.5, +7.5] | 100.0, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 95.2, +3.3 [+0.0, +7.5] | 97.9, +0.0 [+0.0, +0.0] | 99.6, +0.0 [+0.0, +0.0] |
| gov:temporal | 75.9, +2.6 [+0.8, +4.8] | 91.4, +4.5 [+1.7, +7.7] | 97.4, +0.2 [-0.5, +0.9] |

**Abstention questions (no evidence; n = 40): what the chosen configurations add to the reader's prefix**

| configuration | 8,192: new msgs / tokens / share | 32,768: new msgs / tokens / share | 117,760: new msgs / tokens / share |
|---|---:|---:|---:|
| `memhop_k40_w0.5_c20` | 13.95 / 1419 / 18.1% | 7.28 / 1720 / 5.7% | 6.95 / 3296 / 3.4% |
| `memhop_k40_w0.5_c100` | 14.25 / 1442 / 18.4% | 7.28 / 1720 / 5.7% | 6.95 / 3296 / 3.4% |
| `memhop_k40_w2_c5` | 4.97 / 634 / 8.3% | 6.05 / 1743 / 5.9% | 7.47 / 3846 / 3.9% |
| `memhop_k5_w1_c3` | 0.82 / 132 / 1.7% | 1.98 / 930 / 3.1% | 0.03 / 25 / 0.0% |
| `memhop_k40_win1_w0.5_c3` | 2.62 / 1242 / 15.6% | 4.03 / 2562 / 8.4% | 9.4 / 4082 / 4.0% |
| `memhop_k20_win1_w0.5_c3` | 2.67 / 1335 / 16.9% | 3.98 / 2648 / 8.7% | 6.92 / 2916 / 2.6% |
| `nbrhop_msg20_h2hst_n3f0.55_sd8_ti3_w0.5_c100` | 23.3 / 2144 / 27.5% | 29.45 / 6970 / 24.4% | 16.88 / 6153 / 6.5% |
| `nbrhop_msg20_h1t_ti3_w0.5_c100` | 18.12 / 1748 / 22.4% | 21.75 / 5502 / 18.9% | 13.35 / 5779 / 6.2% |
| `nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_w2_c100` | 40.42 / 3805 / 48.3% | 30.62 / 7502 / 26.5% | 21.12 / 10465 / 11.0% |
| `nbrhop_mem10_h2hst_n3f0.55_sd8_ti3_w0.5_c100` | 22.27 / 2039 / 25.8% | 28.25 / 5923 / 20.7% | 17.3 / 6238 / 6.6% |
| `nbrhop_msg10_h1t_ti3_w0.5_c3` | 2.92 / 300 / 3.9% | 7.55 / 3077 / 10.4% | 8.5 / 4163 / 4.5% |
| `subject_msg20_ns1_w1_c5` | 1.18 / 183 / 2.3% | 1.7 / 786 / 2.7% | 0.25 / 185 / 0.2% |
| `subject_msg20_ns1_w2_c10` | 1.38 / 219 / 2.9% | 1.77 / 811 / 2.7% | 0.25 / 185 / 0.2% |
| `subject_msg10_ns2_w2_c3` | 1.32 / 156 / 2.0% | 1.98 / 885 / 3.0% | 0.38 / 242 / 0.3% |
| `subject_mem20_ns1_w1_c20` | 1.93 / 317 / 4.0% | 2.23 / 1088 / 3.6% | 0.23 / 138 / 0.1% |
| `subject_msg10_ns2_w0.5_c3` | 1.23 / 149 / 2.0% | 1.7 / 712 / 2.4% | 0.38 / 242 / 0.3% |
| `subject_msg10_ns1_w1_c5` | 1.2 / 181 / 2.3% | 1.6 / 735 / 2.5% | 0.17 / 115 / 0.1% |
| `subject_msg20_ns1_block_w1_c10_cf0.25` | 1.18 / 128 / 1.6% | 0.3 / 62 / 0.2% | 0.03 / 2 / 0.0% |
| `subject_msg20_ns1_block_w1_c40_cf0.25` | 1.2 / 132 / 1.7% | 0.5 / 121 / 0.4% | 0.03 / 2 / 0.0% |
| `subject_msg10_ns2_block_w1_c20_cf0.1` | 1.45 / 115 / 1.5% | 0.5 / 56 / 0.2% | 0.07 / 5 / 0.0% |
| `subject_msg20_ns1_block_w1_c40_cf0.1` | 0.97 / 84 / 1.1% | 0.3 / 63 / 0.2% | 0.03 / 2 / 0.0% |
| `subject_msg10_ns1_block_w1_c10_cf0.1` | 1.02 / 79 / 1.0% | 0.23 / 40 / 0.1% | 0.03 / 2 / 0.0% |
| `subject_msg10_ns1_block_w1_c40_cf0.1` | 1.02 / 79 / 1.0% | 0.23 / 40 / 0.1% | 0.03 / 2 / 0.0% |
| `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c100` | 20.55 / 1962 / 25.2% | 20.82 / 4098 / 14.2% | 13.2 / 5497 / 6.0% |
| `fuse_k20_msg10_h1hst_n3f0.55_sd8_ti3_w1_c100` | 25.65 / 2460 / 31.1% | 18.8 / 4407 / 15.2% | 13.55 / 6827 / 7.2% |
| `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w2_c20` | 18.65 / 1949 / 24.9% | 19.73 / 4301 / 14.8% | 19.27 / 9646 / 10.2% |
| `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w1_c20` | 18.65 / 1937 / 24.6% | 19.62 / 4182 / 14.4% | 17.9 / 8456 / 9.1% |
| `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c20` | 17.23 / 1719 / 22.1% | 18.45 / 3849 / 13.2% | 13.15 / 5494 / 6.0% |
| `fuse_k10_msg10_h1hst_n3f0.55_sd8_ti3_w1_c3` | 3.0 / 357 / 4.6% | 5.95 / 2206 / 7.4% | 10.95 / 5787 / 6.2% |
| `window_n20_win2_w1_c20_cf0.05` | 3.02 / 270 / 3.5% | 4.4 / 1695 / 5.5% | 5.75 / 2376 / 2.3% |
| `window_n20_win1_w1_c20_cf0.05` | 2.62 / 242 / 3.1% | 6.45 / 2336 / 7.7% | 5.9 / 2337 / 2.1% |
| `window_n20_win1_w2_c100` | 9.62 / 5877 / 75.6% | 9.12 / 3956 / 12.9% | 5.9 / 2337 / 2.1% |
| `window_n20_win2_w0.5_c3` | 3.0 / 1887 / 23.9% | 3.17 / 2169 / 7.0% | 5.9 / 2448 / 2.2% |
| `window_n5_win2_w0.5_c3` | 2.33 / 1592 / 20.6% | 1.98 / 1088 / 3.5% | 3.8 / 1584 / 1.4% |
| `userturn_w1_c100` | 42.05 / 3223 / 40.8% | 27.3 / 5113 / 18.9% | 9.45 / 3934 / 4.1% |
| `userturn_w0.5_c100` | 22.98 / 1830 / 23.2% | 20.15 / 3847 / 13.4% | 6.53 / 2697 / 2.9% |
| `userturn_w0.25_c20` | 11.22 / 864 / 11.2% | 13.7 / 2848 / 9.4% | 4.4 / 1912 / 2.0% |
| `userturn_w0.25_c3` | 2.65 / 205 / 2.7% | 4.53 / 1036 / 3.5% | 3.88 / 1877 / 1.9% |
| `ut_memhop_k20_g0.25_w1_c100` | 41.92 / 3301 / 41.5% | 27.15 / 5297 / 19.5% | 9.45 / 3966 / 4.1% |
| `ut_memhop_k10_g0.5_w0.5_c100` | 23.4 / 1959 / 24.9% | 20.73 / 4542 / 15.8% | 6.62 / 2788 / 3.0% |
| `ut_memhop_k40_g0.5_w2_c20` | 18.45 / 1681 / 21.7% | 19.18 / 3956 / 14.6% | 11.4 / 4914 / 4.9% |
| `ut_memhop_k40_g0.25_w0.5_c5` | 4.9 / 514 / 6.6% | 6.47 / 1594 / 5.6% | 6.83 / 3281 / 3.4% |
| `ut_nbrhop_msg20_h1t_ti3_g0.25_w1_c100` | 45.73 / 3648 / 45.8% | 28.55 / 5330 / 20.0% | 12.1 / 4815 / 4.9% |
| `ut_nbrhop_msg20_h2hst_n3f0.55_sd8_ti3_g0.25_w1_c100` | 48.25 / 3768 / 47.3% | 29.57 / 5704 / 21.3% | 13.8 / 4857 / 4.9% |
| `ut_nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_g1_w0.5_c100` | 42.08 / 3759 / 47.6% | 33.92 / 8916 / 32.1% | 17.12 / 7444 / 8.2% |
| `ut_nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_g0.25_w2_c20` | 18.7 / 1613 / 21.1% | 19.3 / 3746 / 13.7% | 11.38 / 4394 / 4.5% |
| `ut_nbrhop_msg20_h2hst_n3f0.55_sd8_ti3_g1_w0.5_c20` | 19.43 / 2007 / 26.0% | 28.35 / 7798 / 29.1% | 19.9 / 7829 / 8.3% |
| `ut_nbrhop_msg20_h1t_ti3_g1_w0.5_c5` | 5.0 / 539 / 6.9% | 12.43 / 4854 / 17.4% | 13.57 / 6746 / 7.2% |
| `memhop_k10_w1_c10` | 2.45 / 353 / 4.5% | 2.83 / 1257 / 4.3% | 0.57 / 347 / 0.4% |
| `memhop_k20_w1_c5` | 4.05 / 541 / 7.0% | 3.65 / 1379 / 4.7% | 3.33 / 1588 / 1.6% |
| `nbrhop_msg20_h1t_ti3_w0.5_c5` | 4.97 / 526 / 6.8% | 9.95 / 3602 / 12.3% | 11.85 / 5672 / 6.0% |
| `nbrhop_mem10_h1h_n3f0.55_w0.5_c5` | 4.03 / 511 / 6.6% | 6.25 / 2320 / 7.8% | 3.23 / 1611 / 1.8% |
| `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c10` | 9.82 / 1057 / 13.5% | 12.03 / 2806 / 9.8% | 12.47 / 5444 / 5.9% |
| `fuse_k20_msg10_h1hst_n3f0.55_sd8_ti3_w0.5_c3` | 3.0 / 377 / 4.9% | 6.67 / 2438 / 8.4% | 9.62 / 4720 / 5.0% |
| `fuse_k10_msg20_h1h_n3f0.55_w0.5_c3` | 3.0 / 365 / 4.7% | 5.47 / 1998 / 6.7% | 5.88 / 2982 / 3.3% |
| `A2fitw0` | 0.0 / 0 / 0.0% | 0.0 / 0 / 0.0% | 0.0 / 0 / 0.0% |
| `userturn_w0.25_c5` | 4.4 / 362 / 4.7% | 6.08 / 1205 / 4.1% | 4.08 / 1891 / 2.0% |
| `userturn_w1_c20` | 18.73 / 1536 / 19.8% | 18.35 / 3535 / 12.7% | 9.35 / 3927 / 4.1% |
| `ut_memhop_k10_g0.25_w2_c5` | 4.92 / 473 / 6.1% | 6.58 / 1361 / 4.8% | 10.38 / 4822 / 4.7% |
| `ut_nbrhop_msg20_h1t_ti3_g0.25_w1_c5` | 4.9 / 475 / 6.2% | 6.62 / 1451 / 5.0% | 10.93 / 4740 / 4.7% |
