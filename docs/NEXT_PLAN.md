# Next: deletion and extraction (plan, 2026-11-02)

The full plan with diagrams is on the project's design page (section "Next: deletion and extraction").
Everything runs on local models; paid calls are off (tam/spend.py cap defaults to 0).

## Why
- Deletion: AML's deletion and forgetting questions (~114 in Cycle 1, inferred) are the widest open-source gap
  (open-source top ten ~7 points, commercial leaders ~44); sensitive-information questions (~72) are adjacent.
  The schema's retraction relation and suppression functions are validated on the alpha but untested end to end.
- Extraction: the measured bottleneck. 30 of 86 missed labelled pairs are different things as extracted (N1);
  different things sharing a slot are 34-47% of remaining wrong updates (N2); questions stored as facts, the
  assistant's words attributed to the user, numbers dropped from names; gpt-4o-mini did not fix it (P2).

## Deletion design
- Request kinds: forget (hide memories and their source messages; notice line), withhold (keep, never return
  text), sensitive (return only when directly asked; PersonaMem-v2 sensitive preferences), undo (revocation).
- TypeDB: targets resolved through subject entities and aliases (vector lookup) plus recursive part-of closure,
  time and message scopes; one retraction relation per request; every Search template already calls the
  suppression functions, so no path can leak (property test); audit is one query.
- Tests: synthetic forget probes injected into LoCoMo, LongMemEval and BEAM (named subject, vague reference,
  time scope, last message, undo) with control questions; PersonaMem-v2 sensitive preferences; Doc-PP
  non-disclosure. Measures: leakage (must be 0), scope coverage, collateral, local reader answer.

## Extraction design
- Speech-act gate in code before the model (assertion / question / request / pasted text); requests become
  intent memories, pasted text a document source.
- Evidence chosen by code from user turns only.
- Per-user subject registry in TypeDB (people, projects, components, places; aliases; kinds; part-of; numbers
  kept in names); the extractor picks from a short menu of the user's own subjects or proposes a new one.
- Schema validation of every insert; typed comparison at insert (N2 classifier) merges restatements, links
  updates and contradictions; rendering stays per-fact timelines.

## Phases
| Phase | Builds | Bar to continue | Mac |
|---|---|---|---|
| D0, E0 | probe generator; PersonaMem-v2 and Doc-PP loaders; frozen extraction benchmark from all blind labels | reproducible | ~1 h |
| E1 | speech-act gate, evidence by code, subject registry | wrong memories <= 10%; slot purity up | ~2 h |
| D1 | retraction kinds, target resolution, enforcement, notice line, audit | leakage 0; coverage >= 90% (named subject); collateral <= 2 pts | ~1 h |
| E2 | typed insert validation and comparison; BEAM 100K all users + LongMemEval subset | pair r@1 >= 0.55; update precision >= 60% | ~6 h |
| D2, E3 | local answer runs at 32,768 tokens (forget probes, sensitive, governance + no-harm) | pre-registered before reading | ~8 h |

Optional after E3: paid gpt-4o-mini confirmation at 32,768 tokens (~$5), only with the owner's approval.
