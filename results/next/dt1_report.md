# DT1 answer-run metrics (generated; metrics only)

| group | n | off | on | diff | 95% CI (user-clustered) | on better | off better | prompt changed |
|---|---|---|---|---|---|---|---|---|
| temporal | 113 | 27.0 | 43.8 | +16.8 | [+5.3, +25.8] | 23 | 4 | 85 |
| controls | 37 | 53.4 | 53.4 | +0.0 | [+0.0, +0.0] | 0 | 0 | 21 |
| locomo_refined temporal | 53 | 32.1 | 69.8 | +37.7 | [+22.2, +49.0] | 22 | 2 | 53 |
| locomo_refined controls | 15 | 73.3 | 73.3 | +0.0 | [+0.0, +0.0] | 0 | 0 | 15 |
| longmemeval_s temporal | 34 | 35.3 | 32.4 | -2.9 | [-8.8, +0.0] | 0 | 1 | 22 |
| longmemeval_s controls | 11 | 54.5 | 54.5 | +0.0 | [+0.0, +0.0] | 0 | 0 | 4 |
| beam_100k temporal | 26 | 6.0 | 5.9 | -0.1 | [-0.9, +0.7] | 1 | 1 | 10 |
| beam_100k controls | 11 | 25.0 | 25.0 | +0.0 | [+0.0, +0.0] | 0 | 0 | 2 |
| anchored-only | 2 | 0.0 | 50.0 | +50.0 | [+0.0, +100.0] | 1 | 0 | 2 |
| day | 10 | 50.0 | 90.0 | +40.0 | [+14.3, +85.7] | 4 | 0 | 10 |
| day+anchored | 8 | 62.5 | 75.0 | +12.5 | [-25.0, +57.1] | 2 | 1 | 8 |
| month | 6 | 0.0 | 83.3 | +83.3 | [+57.1, +100.0] | 5 | 0 | 6 |
| month+anchored | 1 | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | 0 | 0 | 1 |
| other | 9 | 66.7 | 66.7 | +0.0 | [-23.1, +42.9] | 1 | 1 | 9 |
| range | 1 | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | 0 | 0 | 1 |
| range+anchored | 7 | 0.0 | 42.9 | +42.9 | [+0.0, +50.0] | 3 | 0 | 7 |
| year | 9 | 11.1 | 77.8 | +66.7 | [+37.5, +88.9] | 6 | 0 | 9 |
| event_ordering | 13 | 11.9 | 11.7 | -0.2 | [-1.6, +1.4] | 1 | 1 | 5 |
| temporal_reasoning | 13 | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | 0 | 0 | 5 |

```
{
 "temporal_diff_at_least_5_and_ci_above_0": true,
 "controls_loss_at_most_1": true,
 "temporal_harm_point_estimate_below_minus_2": false
}
```
