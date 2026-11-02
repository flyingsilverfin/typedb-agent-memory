# E0 annotator prompt (give it verbatim to each of two independent annotator agents)

You are labelling memories an assistant stored about a user, blind: you do not know which system wrote them, and
some items were labelled before (controls). Read `runs/bench/<name>/blind/review_blind.md`. For every item M01 ...
apply the rubric at the top of that file (the same text as `bench/extraction/rubric.md`), using only the memory's
fields and its cited messages; do not look anything else up and do not read any other labels.

Write `runs/bench/<name>/blind/labels_<a|b>.json` (a for the first annotator, b for the second):

```json
{"memories": {"M01": ["correct", [], false],
              "M02": ["wrong", ["request-as-fact"], true]},
 "reasons": {"M01": "one line: why", "M02": "one line: why"}}
```

Each value is `[label, [error tags], trivial]`, label one of `correct`, `partly`, `wrong`. Every item needs a
label and a one-line reason. Do not edit any other file.
