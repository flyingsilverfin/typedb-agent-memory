### A2fitw0v3c vs A2fitw0 (beam_100k, longmemeval_s; success: False, {'target_gain_ci_above_0': False, 'no_harm_ci_low_not_below_-2': False})

errors: {'arm': 10, 'base': 9, 'either_arm': 14, 'reader': 0}

| Set | n | A2 fitw0 | + arm | Difference [95% CI], points | better / worse / same |
| --- | ---: | ---: | ---: | ---: | --- |
| **target** | 238 | 31.0 | 33.6 | +2.6 [-2.0, +7.1] | 39 / 24 / 175 |
| **no harm** | 290 | 44.7 | 44.8 | +0.1 [-3.5, +3.6] | 28 / 27 / 235 |
| all | 528 | 38.5 | 39.8 | +1.2 [-1.6, +4.0] | 67 / 51 / 410 |
| abstention | 51 | 27.4 | 33.3 | +5.9 [-5.9, +17.6] | 7 / 4 / 40 |
| target, no error in either arm | 225 | 32.8 | 35.6 | +2.8 [-2.0, +7.6] | 39 / 24 / 162 |
| no harm, no error in either arm | 289 | 44.9 | 45.0 | +0.1 [-3.3, +3.7] | 28 / 27 / 234 |
| beam_100k: all | 400 | 32.4 | 33.5 | +1.1 [-1.3, +3.6] | 50 / 36 / 314 |
| beam_100k: target | 160 | 15.5 | 15.7 | +0.2 [-2.9, +3.2] | 24 / 15 / 121 |
| beam_100k: no harm | 240 | 43.6 | 45.4 | +1.8 [-1.8, +5.4] | 26 / 21 / 193 |
| beam_100k: abstention | 40 | 27.5 | 37.5 | +10.0 [-2.5, +22.5] | 6 / 2 / 32 |
| beam_100k: governance knowledge_update | 40 | 30.0 | 27.5 | -2.5 [-12.5, +5.0] | 1 / 2 / 37 |
| beam_100k: governance contradiction | 40 | 10.6 | 16.9 | +6.2 [+2.5, +10.0] | 11 / 1 / 28 |
| beam_100k: governance temporal | 80 | 10.7 | 9.2 | -1.5 [-5.7, +2.1] | 12 / 12 / 56 |
| beam_100k: abstention | 40 | 27.5 | 37.5 | +10.0 [-2.5, +22.5] | 6 / 2 / 32 |
| beam_100k: contradiction_resolution | 40 | 10.6 | 16.9 | +6.2 [+2.5, +10.0] | 11 / 1 / 28 |
| beam_100k: event_ordering | 40 | 7.5 | 8.3 | +0.8 [-1.7, +3.2] | 10 / 8 / 22 |
| beam_100k: information_extraction | 40 | 63.1 | 65.8 | +2.7 [-6.7, +12.5] | 5 / 4 / 31 |
| beam_100k: instruction_following | 40 | 39.4 | 44.4 | +5.0 [+0.0, +12.5] | 2 / 0 / 38 |
| beam_100k: knowledge_update | 40 | 30.0 | 27.5 | -2.5 [-12.5, +5.0] | 1 / 2 / 37 |
| beam_100k: multi_session_reasoning | 40 | 40.2 | 39.7 | -0.5 [-6.6, +5.9] | 2 / 4 / 34 |
| beam_100k: preference_following | 40 | 71.2 | 64.4 | -6.9 [-15.0, +0.0] | 1 / 4 / 35 |
| beam_100k: summarization | 40 | 20.1 | 20.6 | +0.5 [-5.2, +5.9] | 10 / 7 / 23 |
| beam_100k: temporal_reasoning | 40 | 13.8 | 10.0 | -3.8 [-11.2, +2.5] | 2 / 4 / 34 |
| beam_100k context | items kept 79.2 / 86.4, prompt tokens 99080 / 98456, evidence 0.983 / 0.982 | | | | |
| longmemeval_s: all | 128 | 57.8 | 59.4 | +1.6 [-7.0, +10.2] | 17 / 15 / 96 |
| longmemeval_s: target | 78 | 62.8 | 70.5 | +7.7 [-3.9, +20.5] | 15 / 9 / 54 |
| longmemeval_s: no harm | 50 | 50.0 | 42.0 | -8.0 [-20.0, +2.0] | 2 / 6 / 42 |
| longmemeval_s: abstention | 11 | 27.3 | 18.2 | -9.1 [-36.4, +18.2] | 1 / 2 / 8 |
| longmemeval_s: knowledge-update | 78 | 62.8 | 70.5 | +7.7 [-3.9, +20.5] | 15 / 9 / 54 |
| longmemeval_s: multi-session | 18 | 27.8 | 27.8 | +0.0 [-16.7, +16.7] | 1 / 1 / 16 |
| longmemeval_s: single-session-assistant | 5 | 80.0 | 60.0 | -20.0 [-80.0, +40.0] | 1 / 2 / 2 |
| longmemeval_s: single-session-preference | 1 | 0.0 | 0.0 | +0.0 [+0.0, +0.0] | 0 / 0 / 1 |
| longmemeval_s: single-session-user | 11 | 81.8 | 81.8 | +0.0 [+0.0, +0.0] | 0 / 0 / 11 |
| longmemeval_s: temporal-reasoning | 15 | 46.7 | 26.7 | -20.0 [-40.0, +0.0] | 0 / 3 / 12 |
| longmemeval_s context | items kept 100.0 / 99.8, prompt tokens 49076 / 47521, evidence 0.992 / 0.928 | | | | |

### A2fitw0v4t vs A2fitw0 (beam_100k, longmemeval_s; success: False, {'target_gain_ci_above_0': False, 'no_harm_ci_low_not_below_-2': False})

errors: {'arm': 8, 'base': 9, 'either_arm': 12, 'reader': 0}

| Set | n | A2 fitw0 | + arm | Difference [95% CI], points | better / worse / same |
| --- | ---: | ---: | ---: | ---: | --- |
| **target** | 238 | 31.0 | 34.5 | +3.5 [-0.7, +7.8] | 42 / 26 / 170 |
| **no harm** | 290 | 44.7 | 45.8 | +1.1 [-2.4, +4.7] | 33 / 26 / 231 |
| all | 528 | 38.5 | 40.7 | +2.2 [-0.5, +5.0] | 75 / 52 / 401 |
| abstention | 51 | 27.4 | 29.4 | +2.0 [-9.8, +15.7] | 6 / 5 / 40 |
| target, no error in either arm | 227 | 32.5 | 36.2 | +3.7 [-0.8, +8.2] | 42 / 26 / 159 |
| no harm, no error in either arm | 289 | 44.9 | 46.0 | +1.1 [-2.3, +4.7] | 33 / 26 / 230 |
| beam_100k: all | 400 | 32.4 | 34.5 | +2.1 [-0.2, +4.5] | 58 / 38 / 304 |
| beam_100k: target | 160 | 15.5 | 17.6 | +2.1 [-0.9, +5.2] | 29 / 18 / 113 |
| beam_100k: no harm | 240 | 43.6 | 45.8 | +2.2 [-1.0, +5.5] | 29 / 20 / 191 |
| beam_100k: abstention | 40 | 27.5 | 32.5 | +5.0 [-7.5, +20.0] | 5 / 3 / 32 |
| beam_100k: governance knowledge_update | 40 | 30.0 | 34.4 | +4.4 [-5.0, +13.8] | 3 / 1 / 36 |
| beam_100k: governance contradiction | 40 | 10.6 | 16.2 | +5.6 [+1.9, +9.4] | 10 / 1 / 29 |
| beam_100k: governance temporal | 80 | 10.7 | 9.9 | -0.8 [-4.4, +2.8] | 16 / 16 / 48 |
| beam_100k: abstention | 40 | 27.5 | 32.5 | +5.0 [-7.5, +20.0] | 5 / 3 / 32 |
| beam_100k: contradiction_resolution | 40 | 10.6 | 16.2 | +5.6 [+1.9, +9.4] | 10 / 1 / 29 |
| beam_100k: event_ordering | 40 | 7.5 | 7.3 | -0.3 [-3.2, +3.1] | 13 / 12 / 15 |
| beam_100k: information_extraction | 40 | 63.1 | 67.4 | +4.3 [-1.9, +12.4] | 4 / 3 / 33 |
| beam_100k: instruction_following | 40 | 39.4 | 44.4 | +5.0 [-0.6, +13.1] | 3 / 1 / 36 |
| beam_100k: knowledge_update | 40 | 30.0 | 34.4 | +4.4 [-5.0, +13.8] | 3 / 1 / 36 |
| beam_100k: multi_session_reasoning | 40 | 40.2 | 43.9 | +3.7 [-0.1, +9.0] | 5 / 2 / 33 |
| beam_100k: preference_following | 40 | 71.2 | 66.2 | -5.0 [-11.2, +0.0] | 0 / 3 / 37 |
| beam_100k: summarization | 40 | 20.1 | 20.2 | +0.1 [-6.0, +5.8] | 12 / 8 / 20 |
| beam_100k: temporal_reasoning | 40 | 13.8 | 12.5 | -1.2 [-7.5, +5.0] | 3 / 4 / 33 |
| beam_100k context | items kept 79.2 / 86.3, prompt tokens 99080 / 99151, evidence 0.983 / 0.982 | | | | |
| longmemeval_s: all | 128 | 57.8 | 60.2 | +2.3 [-6.2, +10.9] | 17 / 14 / 97 |
| longmemeval_s: target | 78 | 62.8 | 69.2 | +6.4 [-5.1, +17.9] | 13 / 8 / 57 |
| longmemeval_s: no harm | 50 | 50.0 | 46.0 | -4.0 [-16.0, +8.0] | 4 / 6 / 40 |
| longmemeval_s: abstention | 11 | 27.3 | 18.2 | -9.1 [-36.4, +18.2] | 1 / 2 / 8 |
| longmemeval_s: knowledge-update | 78 | 62.8 | 69.2 | +6.4 [-5.1, +17.9] | 13 / 8 / 57 |
| longmemeval_s: multi-session | 18 | 27.8 | 38.9 | +11.1 [-11.1, +33.3] | 3 / 1 / 14 |
| longmemeval_s: single-session-assistant | 5 | 80.0 | 60.0 | -20.0 [-80.0, +40.0] | 1 / 2 / 2 |
| longmemeval_s: single-session-preference | 1 | 0.0 | 0.0 | +0.0 [+0.0, +0.0] | 0 / 0 / 1 |
| longmemeval_s: single-session-user | 11 | 81.8 | 81.8 | +0.0 [+0.0, +0.0] | 0 / 0 / 11 |
| longmemeval_s: temporal-reasoning | 15 | 46.7 | 26.7 | -20.0 [-40.0, +0.0] | 0 / 3 / 12 |
| longmemeval_s context | items kept 100.0 / 99.8, prompt tokens 49076 / 47831, evidence 0.992 / 0.928 | | | | |

