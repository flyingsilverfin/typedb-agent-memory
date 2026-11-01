Users: 1; labelled pairs: 4

| keying | pair recall, top (KU / CR) | near | any | merged | both sides extracted | memories | slots | memories in shared slots | purity proxy micro / macro (pairs) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| v3 | 0/4 (0 / 0) | 0 | 1 | 0 | 3 | 173 | 139 | 52 | 0.356 / 0.517 (59) |
| v3c | 0/4 (0 / 0) | 0 | 1 | 0 | 3 | 173 | 148 | 39 | 0.488 / 0.712 (43) |
| o1a | 0/4 (0 / 0) | 0 | 1 | 0 | 3 | 249 | 193 | 79 | 0.119 / 0.419 (177) |
| o1b | 0/4 (0 / 0) | 0 | 1 | 0 | 3 | 249 | 193 | 79 | 0.119 / 0.419 (177) |
| o1b_variant | 0/4 (0 / 0) | 0 | 1 | 0 | 3 | 249 | 228 | 39 | 0.792 / 0.87 (24) |
| free | 0/4 (0 / 0) | 0 | 0 | 1 | 3 | 263 | 254 | 18 | 0.444 / 0.444 (9) |

Pair recall: top = the question's nearest memory on each side share a slot (headline); near = a shared slot holds one side's nearest memory; any = any shared slot (loose); merged = one memory cites both sides (not linked). Purity proxy = share of same-slot memory pairs with text cosine >= 0.80; it is circular for the *variant* keyings (v3c, o1b_variant), whose slots were split by that same cosine.

O1 extraction: 276 statements, coverage 0.612 (ontology property), class 0.822; chosen property in menu top-5 0.538, top-10 0.716, top-30 0.911, from a known fact 0.089; subject resolution {'new': 30, 'exact': 244, 'embedding': 1, 'user': 1}; distinct properties 54.

Tokens: {"adds_both": 34, "o1_prompt_mean": 8219.8, "v3_prompt_mean": 5888.0, "delta_mean": 2331.8, "delta_ratio": 1.396, "o1_completion_mean": 1055.2, "v3_completion_mean": 867.6, "o1_seconds_mean": 74.1, "v3_seconds_mean": 39.7, "o200k_menu_mean": 770.1, "o200k_user_turn_mean": 3442.8}
