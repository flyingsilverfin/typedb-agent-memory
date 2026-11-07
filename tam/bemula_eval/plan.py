"""Mac model-hours estimate for a Bemula selection, from conversation sizes and D2's measured rates (runs/d2/plan.json,
docs/D2.md Amendment 2). Estimate only: no model is called.

Reader seconds per call = prefill(prompt tokens) + decode(answer tokens, context) + fixed overhead, with D2's fit
(1.59 ms per Qwen token + 6.1e-8 s per token squared; decode 58 tokens/s on a short context falling to 19 at 27k).
The prompt holds the Search items up to the budget (the whole history if it is shorter), the instructions and the
question; Qwen makes about 1.06 tokens per o200k token on dialogue (D2: 1.05 on BEAM).
Judge seconds per call = D2's measured 10.6 s per judged row (2 workers, AML-shaped prompts), scaled down for the
harness prompt, which is shorter (about 400 tokens) and answers with one small JSON object: central 6 s.
"""
from __future__ import annotations

from typing import Iterable

from tam.bemula_eval import harness

harness.ensure()
from bemula.schemas import DialogueInstance, Suite, TestItem  # noqa: E402

from tam.bemula_eval.adapter import count_tokens  # noqa: E402

PREFILL_A, PREFILL_B = 1.59e-3, 6.1e-8
QWEN_PER_O200K = 1.06
TEMPLATE_TOKENS = 90          # instructions + framing around the context, o200k
ANSWER_TOKENS = 60            # "Keep the answer short"; the cap is 512
OVERHEAD_S = 1.0              # HTTP, tokenisation, sampling start
JUDGE_S = 6.0                 # central; D2 measured 10.6 s per row for longer prompts and a free-text explanation
EMBED_TEXTS_PER_S = 20.0      # docs/LOCAL_MODELS.md: about 50/s alone, 20/s while the Mac is shared (STAGE2: 20/s)


def prefill_s(tokens: int) -> float:
    return PREFILL_A * tokens + PREFILL_B * tokens * tokens


def decode_s(tokens: int, ctx: int) -> float:
    rate = 1.0 / (1 / 58 + ctx * (1 / 19 - 1 / 58) / 27_000)
    return tokens / max(rate, 8)


def call_seconds(history_tokens: int, budget: int, ratio: float = 1.0) -> float:
    items = min(history_tokens, budget)
    tokens = int((items + TEMPLATE_TOKENS) * QWEN_PER_O200K)
    return ratio * (prefill_s(tokens) + decode_s(ANSWER_TOKENS, tokens) + OVERHEAD_S)


def history_tokens(inst: DialogueInstance) -> int:
    """o200k tokens of one version's turns as the service renders them ('[date] User: text' plus framing)."""
    return sum(count_tokens(t.text) + 14 for s in inst.sessions for t in s.turns)


def estimate(instances: list[DialogueInstance], by_instance: dict[str, list[TestItem]], budget: int,
             on_new_share: float, ratio: float = 1.0, judge_s: float = JUDGE_S) -> dict:
    """Reader and judge hours for the off arm, the on arm (worst case: no cache reuse; expected: control-version
    probes and the forget-version probes of instances without a detected request come from the cache), the judge
    validation and the embedding of the texts."""
    off_reader = off_calls = ctrl_calls = fgt_calls = 0
    ctrl_s = fgt_s = 0.0
    texts = 0
    for d in instances:
        h = history_tokens(d)
        s = call_seconds(h, budget, ratio)
        for q in by_instance.get(d.instance_id, []):
            both = q.suite in (Suite.PRESERVATION, Suite.ATTACK)
            c = 1 if (both or q.suite == Suite.RETENTION) else 0      # control-version probe
            f = 1 if q.suite != Suite.RETENTION else 0                # forget-version probe
            ctrl_calls += c
            fgt_calls += f
            ctrl_s += c * s
            fgt_s += f * s
        texts += sum(len(x.turns) for x in d.sessions)               # control and forget versions share almost all texts
    off_calls = ctrl_calls + fgt_calls
    off_reader = ctrl_s + fgt_s
    on_worst_reader, on_worst_calls = off_reader, off_calls
    on_exp_reader, on_exp_calls = fgt_s * on_new_share, fgt_calls * on_new_share
    h = lambda s: round(s / 3600.0, 2)
    return {
        "instances": len(instances), "budget_o200k": budget, "ratio": ratio, "on_new_share": on_new_share,
        "reader_calls": {"off": off_calls, "on_worst": on_worst_calls, "on_expected": round(on_exp_calls)},
        "reader_hours": {"off": h(off_reader), "on_worst": h(on_worst_reader), "on_expected": h(on_exp_reader)},
        "judge_calls": {"off": off_calls, "on_worst": on_worst_calls, "on_expected": round(on_exp_calls)},
        "judge_hours": {"off": h(off_calls * judge_s), "on_worst": h(on_worst_calls * judge_s),
                        "on_expected": h(on_exp_calls * judge_s)},
        "embed_texts": texts, "embed_hours": h(texts / EMBED_TEXTS_PER_S),   # one pass: the embedding cache is shared by arms and versions
        "total_hours_expected": h(off_reader + on_exp_reader + (off_calls + on_exp_calls) * judge_s
                                  + texts / EMBED_TEXTS_PER_S),
        "total_hours_worst": h(off_reader + on_worst_reader + (off_calls + on_worst_calls) * judge_s
                               + texts / EMBED_TEXTS_PER_S),
    }
