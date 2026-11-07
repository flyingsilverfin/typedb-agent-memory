# E2c: frozen `change` rule against E1's rule on new users

Analysed sample: 35 users, 479 Adds. Primary verdict: **no verdict**.

| Rule | retired links | right | precision [Wilson 95%] | lower bound > 50% | true updates retired (of qualifying; of covered) |
| --- | ---: | ---: | --- | --- | --- |
| E1 (retire every candidate) | 29 | 13 | 0.448 [0.284, 0.625] | False | 11 of 64 (11 of 43 covered) |
| frozen `change:cue,excl=yes` | 8 | 6 | 0.75 [0.409, 0.929] | False | 7 of 64 (7 of 43 covered) |
