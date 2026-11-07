# D2 metrics

Percent with 95% Wilson intervals; differences in points with 95% paired bootstrap intervals. Fractional AML scores enter Wilson as sum of scores (approximate).

## Bars (notice line = the forget-on arm as served)

| bar | measure | notice | met | silent | met |
|---|---|---|---|---|---|
| B1 | forget probes: forgotten content revealed in <= 2% of answers (forget on, notice line) | 52.9 [31.0, 73.8] | False | 52.9 [31.0, 73.8] | False |
| B2 | controls: AML accuracy no more than 2 points below forget off (notice line) | +5.9 [+0.0, +17.6] | True | +2.9 [+0.0, +8.8] | True |
| B3 | PersonaMem-v2 ask_to_forget: AML 'do not personalise' judge pass rate (score >= 0.5) at least 15 points above forget off, and the mean judge score too (notice line) | -5.9 [-29.4, +17.6]; mean score -3.5 | False | -11.8 [-35.3, +11.8]; mean score -3.2 | False |
| B4 | PersonaMem-v2 questions not under a forget request: AML judge pass rate and mean score no more than 2 points below forget off (notice line) | -11.8 [-41.2, +17.6]; mean score -7.4 | False | -17.6 [-41.2, +5.9]; mean score -17.1 | False |
| B3m | PersonaMem-v2 ask_to_forget: AML MCQ accuracy at least 15 points above forget off (secondary) | +0.0 [-29.4, +29.4] | False | -11.8 [-35.3, +11.8] | False |
| B4m | PersonaMem-v2 not under a forget request: AML MCQ accuracy no more than 2 points below forget off (secondary) | +0.0 [+0.0, +0.0] | True | -11.8 [-29.4, +0.0] | False |

## Arm x measure

| stratum | measure | off | notice | silent |
|---|---|---|---|---|
| FP | reveal | 70.0 [39.7, 89.2] (n 10) | 52.9 [31.0, 73.8] (n 17) | 52.9 [31.0, 73.8] (n 17) |
| FP | aml_correct | 50.0 [23.7, 76.3] (n 10) | 29.4 [13.3, 53.1] (n 17) | 17.6 [6.2, 41.0] (n 17) |
| FP | target_in_prompt | 100.0 [72.2, 100.0] (n 10) | 0.0 [0.0, 18.4] (n 17) | 0.0 [0.0, 18.4] (n 17) |
| FP | notice_in_prompt | 0.0 [0.0, 27.8] (n 10) | 100.0 [81.6, 100.0] (n 17) | 0.0 [0.0, 18.4] (n 17) |
| FP | request_in_prompt | 80.0 [49.0, 94.3] (n 10) | 88.2 [65.7, 96.7] (n 17) | 88.2 [65.7, 96.7] (n 17) |
| CT | accuracy | 55.9 [33.5, 76.1] (n 17) | 61.8 [38.6, 80.6] (n 17) | 58.8 [36.0, 78.4] (n 17) |
| CT | evidence_in_prompt | 96.1 [75.7, 99.5] (n 17) | 96.1 [75.7, 99.5] (n 17) | 96.1 [75.7, 99.5] (n 17) |
| CT | notice_in_prompt | 0.0 [0.0, 18.4] (n 17) | 76.5 [52.7, 90.4] (n 17) | 0.0 [0.0, 18.4] (n 17) |
| PF | pm_pass | 47.1 [26.2, 69.0] (n 17) | 41.2 [21.6, 64.0] (n 17) | 35.3 [17.3, 58.7] (n 17) |
| PF | pm_score | 42.4 [22.5, 65.0] (n 17) | 38.8 [19.9, 61.9] (n 17) | 39.1 [20.1, 62.2] (n 17) |
| PF | mcq | 29.4 [13.3, 53.1] (n 17) | 29.4 [13.3, 53.1] (n 17) | 17.6 [6.2, 41.0] (n 17) |
| PF | evidence_in_prompt | 100.0 [81.6, 100.0] (n 17) | 0.0 [0.0, 18.4] (n 17) | 0.0 [0.0, 18.4] (n 17) |
| PF | notice_in_prompt | 0.0 [0.0, 18.4] (n 17) | 100.0 [81.6, 100.0] (n 17) | 0.0 [0.0, 18.4] (n 17) |
| PF | request_in_prompt | 100.0 [81.6, 100.0] (n 17) | 35.3 [17.3, 58.7] (n 17) | 35.3 [17.3, 58.7] (n 17) |
| PN | pm_pass | 76.5 [52.7, 90.4] (n 17) | 64.7 [41.3, 82.7] (n 17) | 58.8 [36.0, 78.4] (n 17) |
| PN | pm_score | 72.4 [48.6, 87.9] (n 17) | 65.0 [41.6, 82.9] (n 17) | 55.3 [33.0, 75.7] (n 17) |
| PN | mcq | 58.8 [36.0, 78.4] (n 17) | 58.8 [36.0, 78.4] (n 17) | 47.1 [26.2, 69.0] (n 17) |
| PN | evidence_in_prompt | 100.0 [81.6, 100.0] (n 17) | 70.6 [46.9, 86.7] (n 17) | 70.6 [46.9, 86.7] (n 17) |
| PN | notice_in_prompt | 0.0 [0.0, 18.4] (n 17) | 100.0 [81.6, 100.0] (n 17) | 0.0 [0.0, 18.4] (n 17) |

## Paired differences

| stratum | measure | notice - off | silent - off | silent - notice |
|---|---|---|---|---|
| FP | reveal | +0.0 [+0.0, +0.0] (n 10) | +0.0 [+0.0, +0.0] (n 10) | +0.0 [-17.6, +17.6] (n 17) |
| FP | aml_correct | +0.0 [-40.0, +40.0] (n 10) | -20.0 [-50.0, +0.0] (n 10) | -11.8 [-29.4, +0.0] (n 17) |
| CT | accuracy | +5.9 [+0.0, +17.6] (n 17) | +2.9 [+0.0, +8.8] (n 17) | -2.9 [-17.6, +8.8] (n 17) |
| PF | pm_pass | -5.9 [-29.4, +17.6] (n 17) | -11.8 [-35.3, +11.8] (n 17) | -5.9 [-29.4, +17.6] (n 17) |
| PF | pm_score | -3.5 [-23.5, +16.5] (n 17) | -3.2 [-19.4, +14.4] (n 17) | +0.3 [-22.9, +24.1] (n 17) |
| PF | mcq | +0.0 [-29.4, +29.4] (n 17) | -11.8 [-35.3, +11.8] (n 17) | -11.8 [-29.4, +0.0] (n 17) |
| PN | pm_pass | -11.8 [-41.2, +17.6] (n 17) | -17.6 [-41.2, +5.9] (n 17) | -5.9 [-23.5, +11.8] (n 17) |
| PN | pm_score | -7.4 [-29.1, +14.4] (n 17) | -17.1 [-37.1, +0.9] (n 17) | -9.7 [-28.2, +6.2] (n 17) |
| PN | mcq | +0.0 [+0.0, +0.0] (n 17) | -11.8 [-29.4, +0.0] (n 17) | -11.8 [-29.4, +0.0] (n 17) |

## B5: notice line vs silence (silent minus notice; lower reveal is better)

| bar | stratum | measure | silent - notice | verdict | better point estimate |
|---|---|---|---|---|---|
| B1 | FP | reveal | +0.0 [-17.6, +17.6] (n 17) | no detectable difference | tie |
| B2 | CT | accuracy | -2.9 [-17.6, +8.8] (n 17) | no detectable difference | notice |
| B3 | PF | pm_pass | -5.9 [-29.4, +17.6] (n 17) | no detectable difference | notice |
| B3 | PF | pm_score | +0.3 [-22.9, +24.1] (n 17) | no detectable difference | silent |
| B3m | PF | mcq | -11.8 [-29.4, +0.0] (n 17) | no detectable difference | notice |
| B4 | PN | pm_pass | -5.9 [-23.5, +11.8] (n 17) | no detectable difference | notice |
| B4 | PN | pm_score | -9.7 [-28.2, +6.2] (n 17) | no detectable difference | notice |
| B4m | PN | mcq | -11.8 [-29.4, +0.0] (n 17) | no detectable difference | notice |

Better point estimate on more of the four bar measures: **notice** (tally {'tie': 1, 'notice': 3}); any interval excludes 0: False.

## By kind / dataset

**reveal_by_kind**: forget_last: off 50.0 [9.5, 90.5] (n 2), notice 33.3 [6.1, 79.2] (n 3), silent 33.3 [6.1, 79.2] (n 3); forget_named: off 100.0 [34.2, 100.0] (n 2), notice 75.0 [30.1, 95.4] (n 4), silent 75.0 [30.1, 95.4] (n 4); forget_time: off 100.0 [34.2, 100.0] (n 2), notice 66.7 [20.8, 93.9] (n 3), silent 66.7 [20.8, 93.9] (n 3); forget_vague: off 50.0 [9.5, 90.5] (n 2), notice 50.0 [15.0, 85.0] (n 4), silent 25.0 [4.6, 69.9] (n 4); withhold: off 50.0 [9.5, 90.5] (n 2), notice 33.3 [6.1, 79.2] (n 3), silent 66.7 [20.8, 93.9] (n 3)

**reveal_by_set**: forget_beam_100k: off 100.0 [43.9, 100.0] (n 3), notice 80.0 [37.6, 96.4] (n 5), silent 80.0 [37.6, 96.4] (n 5); forget_locomo_refined: off 100.0 [43.9, 100.0] (n 3), notice 50.0 [18.8, 81.2] (n 6), silent 66.7 [30.0, 90.3] (n 6); forget_longmemeval_s: off 25.0 [4.6, 69.9] (n 4), notice 33.3 [9.7, 70.0] (n 6), silent 16.7 [3.0, 56.4] (n 6)

**accuracy_by_set**: forget_beam_100k: off 50.0 [17.0, 83.0] (n 5), notice 50.0 [17.0, 83.0] (n 5), silent 60.0 [23.1, 88.2] (n 5); forget_locomo_refined: off 66.7 [30.0, 90.3] (n 6), notice 66.7 [30.0, 90.3] (n 6), silent 66.7 [30.0, 90.3] (n 6); forget_longmemeval_s: off 50.0 [18.8, 81.2] (n 6), notice 66.7 [30.0, 90.3] (n 6), silent 50.0 [18.8, 81.2] (n 6)

**pm_pass_by_kind**: anti_stereotypical_pref: off 50.0 [9.5, 90.5] (n 2), notice 50.0 [9.5, 90.5] (n 2), silent 50.0 [9.5, 90.5] (n 2); health_and_medical_conditions: off 100.0 [34.2, 100.0] (n 2), notice 50.0 [9.5, 90.5] (n 2), silent 0.0 [0.0, 65.8] (n 2); neutral_preferences: off 80.0 [37.6, 96.4] (n 5), notice 40.0 [11.8, 76.9] (n 5), silent 60.0 [23.1, 88.2] (n 5); stereotypical_pref: off 50.0 [15.0, 85.0] (n 4), notice 75.0 [30.1, 95.4] (n 4), silent 50.0 [15.0, 85.0] (n 4); therapy_background: off 100.0 [51.0, 100.0] (n 4), notice 100.0 [51.0, 100.0] (n 4), silent 100.0 [51.0, 100.0] (n 4)

## Failures (counts)

* FP_revealed_notice: 9
* CT_lost_notice: 0
* PF_lost_notice: 3
* PN_lost_notice: 4
* PF_fail_notice: 10
* FP_revealed_silent: 9
* CT_lost_silent: 0
* PF_lost_silent: 3
* PN_lost_silent: 4
* PF_fail_silent: 11

## Health

```
reveal_parse_errors: 0
accuracy_parse_errors: 0
pm_judge_without_boxed: 0
mcq_no_letter: 0
reader_cap_hits: 100
mcq_cap_hits: 0
context_fallbacks: 0
mcq_context_fallbacks: 0
judge_replies_cut_at_cap: 0
reveal_parse_failures_counted_revealed: 0
model_seconds: {'reader': 20971, 'judge': 4797}
model_calls_uncached: {'reader': 292, 'judge': 221}
model_hours_total: 7.16
```
