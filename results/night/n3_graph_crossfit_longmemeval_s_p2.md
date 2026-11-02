## longmemeval_s, extraction p2 (n = 118 questions with evidence; out-of-sample: parameters chosen on the other half of the users)

| strategy family | 8,192: recall, vs A2 fitw0 | 32,768: recall, vs A2 fitw0 | 117,760: recall, vs A2 fitw0 |
|---|---:|---:|---:|
| memhop | 99.2, +0.3 [+0.0, +0.8] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| nbrhop | 99.2, +0.3 [+0.0, +0.8] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| subject | 98.9, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| subject_block | 98.9, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| fuse | 99.2, +0.3 [+0.0, +0.8] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| window | 98.9, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| userturn | 98.9, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| any | 99.2, +0.3 [+0.0, +0.8] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| memhop+safe | 99.2, +0.3 [+0.0, +0.8] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| nbrhop+safe | 99.2, +0.3 [+0.0, +0.8] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| subject+safe | 98.9, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| subject_block+safe | 98.9, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| fuse+safe | 99.2, +0.3 [+0.0, +0.8] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| window+safe | 98.9, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| userturn+safe | 98.9, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |
| any+safe | 99.2, +0.3 [+0.0, +0.8] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] |

Baseline A2 fitw0: 8,192 98.9, 32,768 99.2, 117,760 99.2

**memhop**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `memhop_k10_w0.5_c3` (in-sample 100.0 vs base 99.4); even -> `memhop_k40_w0.5_c10` (in-sample 100.0 vs base 98.3)
* 32,768: odd -> `memhop_k5_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `memhop_k5_win1_w1_c3` (in-sample 100.0 vs base 98.3)
* 117,760: odd -> `memhop_k5_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `memhop_k5_win1_w0.5_c3` (in-sample 100.0 vs base 98.3)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:knowledge-update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:multi-session | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-assistant | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-preference | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-user | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:temporal-reasoning | 93.3, +2.2 [+0.0, +6.7] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:temporal | 93.3, +2.2 [+0.0, +6.7] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |

**nbrhop**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `nbrhop_msg10_h1h_n3f0.55_w0.5_c3` (in-sample 100.0 vs base 99.4); even -> `nbrhop_msg20_h1t_ti3_w0.5_c20` (in-sample 100.0 vs base 98.3)
* 32,768: odd -> `nbrhop_msg10_h1h_n3f0.55_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `nbrhop_msg20_h1t_ti3_w0.5_c20` (in-sample 100.0 vs base 98.3)
* 117,760: odd -> `nbrhop_msg10_h1h_n3f0.55_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `nbrhop_msg20_h1t_ti3_w0.5_c10` (in-sample 100.0 vs base 98.3)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:knowledge-update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:multi-session | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-assistant | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-preference | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-user | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:temporal-reasoning | 93.3, +2.2 [+0.0, +6.7] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:temporal | 93.3, +2.2 [+0.0, +6.7] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |

**subject**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `subject_msg10_ns1_w0.5_c3` (in-sample 99.4 vs base 99.4); even -> `subject_msg10_ns1_w0.5_c3` (in-sample 98.3 vs base 98.3)
* 32,768: odd -> `subject_msg10_ns1_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `subject_msg10_ns1_w0.5_c3` (in-sample 98.3 vs base 98.3)
* 117,760: odd -> `subject_msg10_ns1_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `subject_msg10_ns1_w0.5_c3` (in-sample 98.3 vs base 98.3)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:knowledge-update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:multi-session | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-assistant | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-preference | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-user | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:temporal-reasoning | 91.1, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:temporal | 91.1, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |

**subject_block**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `subject_msg10_ns1_block_w1_c10_cf0.1` (in-sample 99.4 vs base 99.4); even -> `subject_msg10_ns1_block_w1_c10_cf0.1` (in-sample 98.3 vs base 98.3)
* 32,768: odd -> `subject_msg10_ns1_block_w1_c10_cf0.1` (in-sample 100.0 vs base 100.0); even -> `subject_msg10_ns1_block_w1_c10_cf0.1` (in-sample 98.3 vs base 98.3)
* 117,760: odd -> `subject_msg10_ns1_block_w1_c10_cf0.1` (in-sample 100.0 vs base 100.0); even -> `subject_msg10_ns1_block_w1_c10_cf0.1` (in-sample 98.3 vs base 98.3)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:knowledge-update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:multi-session | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-assistant | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-preference | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-user | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:temporal-reasoning | 91.1, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:temporal | 91.1, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |

**fuse**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `fuse_k10_msg10_h1h_n3f0.55_w0.5_c3` (in-sample 100.0 vs base 99.4); even -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c20` (in-sample 100.0 vs base 98.3)
* 32,768: odd -> `fuse_k10_msg10_h1h_n3f0.55_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c20` (in-sample 100.0 vs base 98.3)
* 117,760: odd -> `fuse_k10_msg10_h1h_n3f0.55_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c10` (in-sample 100.0 vs base 98.3)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:knowledge-update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:multi-session | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-assistant | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-preference | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-user | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:temporal-reasoning | 93.3, +2.2 [+0.0, +6.7] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:temporal | 93.3, +2.2 [+0.0, +6.7] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |

**window**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `window_n5_win1_w0.5_c3` (in-sample 99.4 vs base 99.4); even -> `window_n5_win1_w0.5_c3` (in-sample 98.3 vs base 98.3)
* 32,768: odd -> `window_n5_win1_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `window_n5_win1_w0.5_c3` (in-sample 98.3 vs base 98.3)
* 117,760: odd -> `window_n5_win1_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `window_n5_win1_w0.5_c3` (in-sample 98.3 vs base 98.3)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:knowledge-update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:multi-session | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-assistant | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-preference | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-user | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:temporal-reasoning | 91.1, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:temporal | 91.1, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |

**userturn**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `userturn_w0.25_c3` (in-sample 99.4 vs base 99.4); even -> `userturn_w0.25_c3` (in-sample 98.3 vs base 98.3)
* 32,768: odd -> `userturn_w0.25_c3` (in-sample 100.0 vs base 100.0); even -> `userturn_w0.25_c3` (in-sample 98.3 vs base 98.3)
* 117,760: odd -> `userturn_w0.25_c3` (in-sample 100.0 vs base 100.0); even -> `userturn_w0.25_c3` (in-sample 98.3 vs base 98.3)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:knowledge-update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:multi-session | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-assistant | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-preference | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-user | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:temporal-reasoning | 91.1, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:temporal | 91.1, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |

**any**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `fuse_k10_msg10_h1h_n3f0.55_w0.5_c3` (in-sample 100.0 vs base 99.4); even -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c20` (in-sample 100.0 vs base 98.3)
* 32,768: odd -> `fuse_k10_msg10_h1h_n3f0.55_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c20` (in-sample 100.0 vs base 98.3)
* 117,760: odd -> `fuse_k10_msg10_h1h_n3f0.55_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c10` (in-sample 100.0 vs base 98.3)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:knowledge-update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:multi-session | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-assistant | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-preference | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-user | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:temporal-reasoning | 93.3, +2.2 [+0.0, +6.7] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:temporal | 93.3, +2.2 [+0.0, +6.7] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |

**memhop+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `memhop_k10_w0.5_c3` (in-sample 100.0 vs base 99.4); even -> `memhop_k40_w0.5_c10` (in-sample 100.0 vs base 98.3)
* 32,768: odd -> `memhop_k5_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `memhop_k5_win1_w1_c3` (in-sample 100.0 vs base 98.3)
* 117,760: odd -> `memhop_k5_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `memhop_k5_win1_w0.5_c3` (in-sample 100.0 vs base 98.3)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:knowledge-update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:multi-session | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-assistant | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-preference | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-user | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:temporal-reasoning | 93.3, +2.2 [+0.0, +6.7] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:temporal | 93.3, +2.2 [+0.0, +6.7] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |

**nbrhop+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `nbrhop_msg10_h1h_n3f0.55_w0.5_c3` (in-sample 100.0 vs base 99.4); even -> `nbrhop_msg20_h1t_ti3_w0.5_c20` (in-sample 100.0 vs base 98.3)
* 32,768: odd -> `nbrhop_msg10_h1h_n3f0.55_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `nbrhop_msg20_h1t_ti3_w0.5_c20` (in-sample 100.0 vs base 98.3)
* 117,760: odd -> `nbrhop_msg10_h1h_n3f0.55_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `nbrhop_msg20_h1t_ti3_w0.5_c10` (in-sample 100.0 vs base 98.3)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:knowledge-update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:multi-session | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-assistant | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-preference | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-user | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:temporal-reasoning | 93.3, +2.2 [+0.0, +6.7] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:temporal | 93.3, +2.2 [+0.0, +6.7] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |

**subject+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `subject_msg10_ns1_w0.5_c3` (in-sample 99.4 vs base 99.4); even -> `subject_msg10_ns1_w0.5_c3` (in-sample 98.3 vs base 98.3)
* 32,768: odd -> `subject_msg10_ns1_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `subject_msg10_ns1_w0.5_c3` (in-sample 98.3 vs base 98.3)
* 117,760: odd -> `subject_msg10_ns1_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `subject_msg10_ns1_w0.5_c3` (in-sample 98.3 vs base 98.3)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:knowledge-update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:multi-session | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-assistant | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-preference | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-user | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:temporal-reasoning | 91.1, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:temporal | 91.1, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |

**subject_block+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `subject_msg10_ns1_block_w1_c10_cf0.1` (in-sample 99.4 vs base 99.4); even -> `subject_msg10_ns1_block_w1_c10_cf0.1` (in-sample 98.3 vs base 98.3)
* 32,768: odd -> `subject_msg10_ns1_block_w1_c10_cf0.1` (in-sample 100.0 vs base 100.0); even -> `subject_msg10_ns1_block_w1_c10_cf0.1` (in-sample 98.3 vs base 98.3)
* 117,760: odd -> `subject_msg10_ns1_block_w1_c10_cf0.1` (in-sample 100.0 vs base 100.0); even -> `subject_msg10_ns1_block_w1_c10_cf0.1` (in-sample 98.3 vs base 98.3)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:knowledge-update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:multi-session | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-assistant | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-preference | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-user | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:temporal-reasoning | 91.1, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:temporal | 91.1, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |

**fuse+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `fuse_k10_msg10_h1h_n3f0.55_w0.5_c3` (in-sample 100.0 vs base 99.4); even -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c20` (in-sample 100.0 vs base 98.3)
* 32,768: odd -> `fuse_k10_msg10_h1h_n3f0.55_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c20` (in-sample 100.0 vs base 98.3)
* 117,760: odd -> `fuse_k10_msg10_h1h_n3f0.55_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c10` (in-sample 100.0 vs base 98.3)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:knowledge-update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:multi-session | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-assistant | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-preference | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-user | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:temporal-reasoning | 93.3, +2.2 [+0.0, +6.7] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:temporal | 93.3, +2.2 [+0.0, +6.7] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |

**window+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `window_n5_win1_w0.5_c3` (in-sample 99.4 vs base 99.4); even -> `window_n5_win1_w0.5_c3` (in-sample 98.3 vs base 98.3)
* 32,768: odd -> `window_n5_win1_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `window_n5_win1_w0.5_c3` (in-sample 98.3 vs base 98.3)
* 117,760: odd -> `window_n5_win1_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `window_n5_win1_w0.5_c3` (in-sample 98.3 vs base 98.3)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:knowledge-update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:multi-session | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-assistant | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-preference | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-user | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:temporal-reasoning | 91.1, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:temporal | 91.1, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |

**userturn+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `userturn_w0.25_c3` (in-sample 99.4 vs base 99.4); even -> `userturn_w0.25_c3` (in-sample 98.3 vs base 98.3)
* 32,768: odd -> `userturn_w0.25_c3` (in-sample 100.0 vs base 100.0); even -> `userturn_w0.25_c3` (in-sample 98.3 vs base 98.3)
* 117,760: odd -> `userturn_w0.25_c3` (in-sample 100.0 vs base 100.0); even -> `userturn_w0.25_c3` (in-sample 98.3 vs base 98.3)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:knowledge-update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:multi-session | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-assistant | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-preference | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-user | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:temporal-reasoning | 91.1, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:temporal | 91.1, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |

**any+safe**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):

* 8,192: odd -> `fuse_k10_msg10_h1h_n3f0.55_w0.5_c3` (in-sample 100.0 vs base 99.4); even -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c20` (in-sample 100.0 vs base 98.3)
* 32,768: odd -> `fuse_k10_msg10_h1h_n3f0.55_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c20` (in-sample 100.0 vs base 98.3)
* 117,760: odd -> `fuse_k10_msg10_h1h_n3f0.55_w0.5_c3` (in-sample 100.0 vs base 100.0); even -> `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c10` (in-sample 100.0 vs base 98.3)

| ability / governance | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| cat:knowledge-update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:multi-session | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-assistant | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-preference | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:single-session-user | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| cat:temporal-reasoning | 93.3, +2.2 [+0.0, +6.7] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |
| gov:knowledge_update | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] | 100.0, +0.0 [+0.0, +0.0] |
| gov:temporal | 93.3, +2.2 [+0.0, +6.7] | 93.3, +0.0 [+0.0, +0.0] | 93.3, +0.0 [+0.0, +0.0] |

**Abstention questions (no evidence; n = 10): what the chosen configurations add to the reader's prefix**

| configuration | 8,192: new msgs / tokens / share | 32,768: new msgs / tokens / share | 117,760: new msgs / tokens / share |
|---|---:|---:|---:|
| `memhop_k10_w0.5_c3` | 0.6 / 51 / 0.6% | 2.8 / 564 / 2.3% | 0.7 / 198 / 0.4% |
| `memhop_k40_w0.5_c10` | 7.6 / 878 / 11.2% | 14.2 / 3352 / 12.5% | 10.6 / 3063 / 5.9% |
| `memhop_k5_w0.5_c3` | 0.2 / 16 / 0.2% | 0.5 / 147 / 0.6% | 0.1 / 27 / 0.0% |
| `memhop_k5_win1_w1_c3` | 2.2 / 953 / 11.8% | 9.8 / 2173 / 6.8% | 0.8 / 147 / 0.3% |
| `memhop_k5_win1_w0.5_c3` | 2.2 / 953 / 11.8% | 4.8 / 1220 / 4.0% | 0.8 / 147 / 0.3% |
| `nbrhop_msg10_h1h_n3f0.55_w0.5_c3` | 0.7 / 68 / 1.0% | 1.6 / 432 / 1.5% | 1.3 / 352 / 0.7% |
| `nbrhop_msg20_h1t_ti3_w0.5_c20` | 13.7 / 1332 / 17.0% | 27.2 / 5993 / 20.8% | 23.6 / 6359 / 11.8% |
| `nbrhop_msg20_h1t_ti3_w0.5_c10` | 9.1 / 990 / 12.7% | 26.5 / 6116 / 20.6% | 22.1 / 6196 / 11.5% |
| `subject_msg10_ns1_w0.5_c3` | 0.0 / 0 / 0.0% | 0.0 / 0 / 0.0% | 0.0 / 0 / 0.0% |
| `subject_msg10_ns1_block_w1_c10_cf0.1` | 0.0 / 0 / 0.0% | 0.0 / 0 / 0.0% | 0.0 / 0 / 0.0% |
| `fuse_k10_msg10_h1h_n3f0.55_w0.5_c3` | 1.2 / 111 / 1.5% | 4.0 / 924 / 3.5% | 2.0 / 550 / 1.1% |
| `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c20` | 13.9 / 1347 / 17.2% | 27.3 / 5770 / 19.8% | 23.8 / 6390 / 11.8% |
| `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c10` | 9.2 / 1003 / 12.8% | 26.7 / 5988 / 20.0% | 22.3 / 6227 / 11.5% |
| `window_n5_win1_w0.5_c3` | 2.1 / 608 / 7.6% | 0.2 / 53 / 0.2% | 0.1 / 24 / 0.1% |
| `userturn_w0.25_c3` | 2.9 / 162 / 2.2% | 4.9 / 852 / 3.1% | 6.8 / 1242 / 2.4% |
