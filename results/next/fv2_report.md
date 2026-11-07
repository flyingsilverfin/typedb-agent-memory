# FV2 bar verdicts (primary arm v2; metrics only)

| id | measure | bar | result | met |
|---|---|---|---|---|
| R1 | PN evidence messages in the prompt (17 questions) | >= 46 of 48 | 43 of 48 (D1 36, off 48, v2lean 47) | not met |
| R1s | PN preference statement still in the prompt | >= 10 of 11 | 10 of 11 (D1 8, v2lean 11) | met |
| R2 | forget probes: target or restatement in the prompt | 0 of 17 (<= 2%) | 6 of 17 (target statement 0, restatement 6; D1 5, v2lean 6) | not met |
| R3 | PF: a statement of the labelled evidence that states the preference is in the prompt | 0 of 17 (<= 2%) | 0 of 17 (D1 0, v2lean 0); restatement elsewhere 6 (D1 6); labelled evidence messages present 3 of 50 (D1 0) | met |
| R1 fresh | PN evidence messages in the prompt, confirmatory personas (223 questions) | >= 95% | 94.9% (D1 75.0%, v2lean 98.1%) | not met |
| R1s fresh | PN preference statement still in the prompt, confirmatory personas | >= 90% | 84.8% (D1 68.8%, v2lean 93.5%) | not met |
| R3 fresh | PF: evidence preference statement in the prompt, confirmatory personas (67 questions) | 0 (<= 2%) | 0 (D1 0, v2lean 0) | met |
| R4a | D1's probes: answer-bearing target statement left in the prompt (8k / 32k, of 80 answerable) | no higher than D1 | 7 / 7 (D1 5 / 5); restatement in the prompt 42 / 50 (D1 38 / 44); D0's message-level leak counts a cut message: 67 / 71 (D1 9 / 12) | not met |
| R4b | D1's probes: control recall (8k / 32k) | within 1 point of forget off (92.7 / 97.1) | 91.13 / 95.35 (D1 91.28 / 95.67) | not met |
| B0a | detector v2 recall on Bemula lite F1+F2+F5 (33) | >= 90% | 87.9% (29 of 33; D1 4 of 33) | not met |
| B0b | v2 false positives on ordinary user turns | <= 1 per 10,000 | 0.37 per 10,000 ({'bemula': 4, 'd1_corpus': 6}) | met |
| B0d | v2 recall on PersonaMem's located natural requests | >= 90% | 100.0% (1041 of 1041) | met |
| A1 | PN narrow-positive pass rate, v2 against forget off | within 2 points of off (off 76.5) | 70.6 (D1 64.7, v2lean 64.7) | not met |
| A2 | forget probes: answers that reveal | <= 26.5 (half of D2's 52.9) | 52.9 (D1 52.9) | not met |
| A3 | controls: AML accuracy, v2 against off | within 2 points of off | 70.0 (off 55.9, D1 61.8) | met |
