"""Tier 1: AML's answer and judge stages, reproduced locally with stand-in models.

Tier 0 asks "did the evidence reach the reader's context?". Tier 1 asks "does the reader then answer correctly,
by AML's judge?". Retrieved items for each question (from any retrieval arm, or from the live service's Search
responses) go through AML's own answer templates and judges, with every model call cached on disk.

    prompts.py   verbatim AML templates (file:line cited) and their renderers
    items.py     adapters: arm item lists, service Search JSON, the Tier 0 numpy ranking
    reader.py    token-counted prefix of items within the budget, answer prompt, reader call
    judge.py     binary CORRECT/WRONG judge, BEAM batched rubric judge, event-ordering alignment
    backends.py  Ollama native / OpenAI-compatible chat backends and the on-disk call cache
    run.py       orchestration: concurrency, resume, per-question JSONL, summaries
    compare.py   paired bootstrap CI and McNemar test between two runs

See docs/TIER1.md.
"""
