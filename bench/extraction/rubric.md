# E0 rubric: is this memory a correct record of what the user said?

Judge each memory only against its cited messages (speaker shown). Labels (Stage 3's rubric, unchanged so rounds
compare):

- **correct**: every field is right: the text states something the user said (or plainly implied) about
  themselves, the people they know or their things; the subject / slot names the specific thing and the attribute
  (not a generic bucket such as `user|response_time` for three different response times); the value, kind
  (fact / preference / event / intent), tense and time are right; the cited message says it.
- **partly**: the claim is true and supported by the user's own words, but a field would mislead resolution or a
  reader (a slot too generic to tell two things apart, a compound value, a wrong kind, a wrong time, evidence that is
  the neighbouring turn).
- **wrong**: not supported by the user's own words: the assistant's suggestion or list stored as the user's; a
  question or request stored as a fact ("do I need to inform the beneficiaries?" as a preference); pasted text
  (a transcript, an essay, a story) taken as the user's own life; a wrong value; evidence that does not say it; or
  false as dated.
- **trivial** (in addition to the label): a help request or meta-chat kept as a memory ("wants help with CSS").

Error tags (any that apply): `key-too-generic`, `request-as-fact`, `pasted-as-fact`, `wrong-value`,
`assistant-attributed`, `mis-cited-evidence`, `compound-value`, `wrong-cardinality`, `wrong-kind`,
`key-names-value`, `number-dropped` (the user said "sprint 1" and the subject or slot says "sprint"),
`wrong-time`, `other`.

When unsure between two labels, give the stricter one and say why in one line.
