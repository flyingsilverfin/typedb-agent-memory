"""The reader: AML's answer prompt filled with the budgeted prefix of retrieved items, then one model call.

Faithfulness decisions (the AML text is quoted in docs/TIER1.md):

* Budget. AML: "The shared 128,000-token Answer window reserves 8,192 output tokens and 2,048 safety tokens,
  leaving 117,760 input tokens. If needed, Answer keeps a token-counted prefix of Search candidates in returned
  rank order; the question, options, instructions, and archived Search response remain intact." Read here as:
  the whole rendered prompt, counted with o200k_base (gpt-4o-mini's tokenizer), must fit the budget; candidates
  are dropped whole from the end (a prefix of candidates, never a cut item); the template and the question are
  never cut. `scope="items"` counts only the joined items instead, for comparison with Tier 0's budget columns.
* Slot. The orchestrator's record is not published. Items go into one list in the first slot each pipeline
  reads, which AML's `memory_text` joins with "\n": `speaker_1_memories` for LoCoMo-Refined and LongMemEval
  (speaker_2_memories empty; one user_id per sample means one ranked list), `context` for BEAM
  (`context_text`, data/beam/pipeline.py:156-159).
* Names. LoCoMo-Refined: the conversation's speaker_a / speaker_b. LongMemEval has no speaker names, so the
  record carries none and AML's own defaults apply: "speaker 1" / "speaker 2" (data/locomo-refined/pipeline.py:
  110-112). The item contents already carry "User: " / "Assistant: " labels.
* Parameters. temperature 0; BEAM max_tokens 512; LoCoMo/LongMemEval send none (a safety cap is applied locally
  and every hit is flagged); AML strips the returned text.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache

import tiktoken

from tam import config
from tam.tier1 import prompts
from tam.tier1.items import TOP_K, Item

DATASET_KIND = {
    "locomo_refined": "binary",
    "longmemeval_s": "binary",
    "longmemeval_refined": "binary",
    "beam_100k": "beam",
    "beam_1m": "beam",
}

AML_BUDGET = 117_760
DEFAULT_BUDGETS = (8_192, 30_000)
SAFETY_MAX_TOKENS = 1_024  # local guard where AML sends no max_tokens (answers are one phrase); flagged when hit

_enc = tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    return len(_enc.encode(text, disallowed_special=()))


def kind_of(dataset: str) -> str:
    try:
        return DATASET_KIND[dataset]
    except KeyError:
        raise ValueError(f"Tier 1 has no AML pipeline mapping for dataset {dataset!r}") from None


@lru_cache(maxsize=8)
def speaker_names(dataset: str) -> dict[str, tuple[str, str]]:
    """user_id -> (speaker_1_name, speaker_2_name) for the open-ended template."""
    if dataset == "locomo_refined":
        out: dict[str, tuple[str, str]] = {}
        raw = config.DATA_DIR / "raw" / "locomo_refined" / "conversations.jsonl"
        if raw.exists():
            for line in raw.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    c = json.loads(line)
                    out[f"locomo_refined:{c['sample_id']}"] = (c["speaker_a"], c["speaker_b"])
            return out
        # Fallback: the first two distinct content labels per user, in Add order.
        labels: dict[str, list[str]] = {}
        with open(config.DATA_DIR / "prepared" / dataset / "adds.jsonl", encoding="utf-8") as f:
            for line in f:
                add = json.loads(line)
                seen = labels.setdefault(add["user_id"], [])
                for m in add["messages"]:
                    lab = m["content"].split(": ", 1)[0]
                    if len(seen) < 2 and lab not in seen and len(lab) < 40:
                        seen.append(lab)
        return {u: (v + ["speaker 2"])[:2] if len(v) < 2 else (v[0], v[1]) for u, v in labels.items()}
    return {}


def default_speakers(dataset: str) -> tuple[str, str]:
    return ("speaker 1", "speaker 2")  # AML's own defaults (data/locomo-refined/pipeline.py:110-112)


def answer_record(dataset: str, question: dict, contents: list[str]) -> dict:
    """The record AML's pipeline `answer` subcommand would read for this question."""
    if kind_of(dataset) == "beam":
        return {"id": question["qa_id"], "question": question["query"], "context": list(contents)}
    s1, s2 = speaker_names(dataset).get(question["user_id"], default_speakers(dataset))
    return {"id": question["qa_id"], "question": question["query"], "speaker_1_name": s1,
            "speaker_1_memories": list(contents), "speaker_2_name": s2, "speaker_2_memories": ""}


def render_answer(dataset: str, record: dict) -> str:
    if kind_of(dataset) == "beam":
        return prompts.render_beam_answer_prompt(record)
    return prompts.render_open_ended_answer_prompt(record)


@dataclass
class ReaderPrompt:
    prompt: str
    n_items: int              # items offered (after the top_k cap)
    n_kept: int               # rank-order prefix that fits
    prompt_tokens: int        # o200k_base, whole prompt
    items_tokens: int         # o200k_base, the kept items joined with "\n"
    kept_message_ids: list[str] = field(default_factory=list)
    truncated_to_top_k: bool = False


def build_prompt(dataset: str, question: dict, items: list[Item], budget: int, scope: str = "prompt",
                 top_k: int = TOP_K, tok_cache: dict[str, int] | None = None) -> ReaderPrompt:
    if scope not in ("prompt", "items"):
        raise ValueError("scope must be 'prompt' or 'items'")
    truncated = len(items) > top_k
    items = items[:top_k]
    contents = [it.content for it in items]
    tok_cache = tok_cache if tok_cache is not None else {}

    def toks(s: str) -> int:
        n = tok_cache.get(s)
        if n is None:
            n = tok_cache[s] = count_tokens(s)
        return n

    def render(k: int) -> str:
        return render_answer(dataset, answer_record(dataset, question, contents[:k]))

    def measure(k: int) -> int:
        if scope == "prompt":
            return count_tokens(render(k))
        return count_tokens("\n".join(contents[:k]))

    # Estimate with per-item counts (+1 per newline separator), then settle on the exact count.
    base = count_tokens(render(0)) if scope == "prompt" else 0
    k, total = 0, base
    for c in contents:
        step = toks(c) + (1 if k else 0)
        if total + step > budget:
            break
        total += step
        k += 1
    while k < len(contents) and measure(k + 1) <= budget:
        k += 1
    while k > 0 and measure(k) > budget:
        k -= 1
    prompt = render(k)
    mids = [m for it in items[:k] for m in it.message_ids]
    return ReaderPrompt(prompt=prompt, n_items=len(items), n_kept=k, prompt_tokens=count_tokens(prompt),
                        items_tokens=count_tokens("\n".join(contents[:k])), kept_message_ids=mids,
                        truncated_to_top_k=truncated)


def aml_answer_max_tokens(dataset: str) -> int | None:
    return prompts.BEAM_ANSWER_MAX_TOKENS if kind_of(dataset) == "beam" else prompts.BINARY_ANSWER_MAX_TOKENS


def read(chat, dataset: str, prompt: str, think: bool | None = False,
         safety_max_tokens: int = SAFETY_MAX_TOKENS) -> tuple[str, dict]:
    """One reader call. Returns (answer, call record). AML strips the text (pipeline.py:165, beam :275)."""
    aml_max = aml_answer_max_tokens(dataset)
    sent = aml_max if aml_max is not None else safety_max_tokens
    comp = chat.complete([{"role": "user", "content": prompt}], max_tokens=sent, think=think, temperature=0.0)
    rec = comp.call_record("reader", chat.model)
    rec["aml_max_tokens"] = aml_max
    rec["sent_max_tokens"] = sent
    if aml_max is None and comp.finish_reason == "length":
        rec["safety_cap_hit"] = True
    return comp.text.strip(), rec


def check_context(budget: int, dataset: str, reader_ctx: int, safety_max_tokens: int = SAFETY_MAX_TOKENS,
                  tokenizer_slack: float = 1.05) -> None:
    """Refuse budgets the reader's context cannot hold (prompt + reserved output, with slack because the local
    model's tokenizer is not o200k). The 117,760 budget needs a 128k reader (gpt-oss-20b at 131,072, or the paid
    gpt-4o-mini): pass --reader-api/--reader-model/--reader-ctx for it."""
    out = aml_answer_max_tokens(dataset) or safety_max_tokens
    need = int(budget * tokenizer_slack) + out
    if need > reader_ctx:
        raise ValueError(f"budget {budget} needs about {need} tokens of reader context (prompt x{tokenizer_slack} "
                         f"for tokenizer drift + {out} output) but the reader has {reader_ctx}. For {AML_BUDGET} use "
                         "a 128k reader, e.g. --reader-model gpt-oss:20b-128k --reader-ctx 131072, or "
                         "--reader-api openai --reader-model gpt-4o-mini --reader-ctx 128000.")
