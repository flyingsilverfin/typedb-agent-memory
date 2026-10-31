"""AML's answer and judge templates, copied verbatim, and the renderers that fill them.

Source: the official AML repo `AML-memory/agent-memory-leaderboard` at commit 1b8142b ("Publish public evaluation
pipelines"), local clone `~/research/aml-typedb-memory/a2-repo/agent-memory-leaderboard/`. Every template below is
the exact source text of the cited lines (trailing spaces, curly quotes and the literal doubled braces included);
`tests/test_tier1.py::test_templates_match_aml_source` re-reads the AML files and fails on any difference.

The renderers are line-for-line ports of AML's functions (cited per function). Two of AML's behaviours are kept on
purpose because the platform's judge sees them too:

* the binary judge prompt is filled with `re.sub`, not `str.format`, so the judge sees literal `{{` / `}}` around
  the JSON example (`data/locomo-refined/pipeline.py:130-140`);
* list-valued fields are joined with newlines by `memory_text` (`data/locomo-refined/pipeline.py:97-104`), which
  is how a list of retrieved items, or a list of alternative gold answers, reaches the prompt.

What AML does not publish (which slot the orchestrator fills, the item separator, speaker names) is decided in
`tam/tier1/reader.py` and recorded in docs/TIER1.md.
"""
from __future__ import annotations

import json
import re

AML_REPO = "AML-memory/agent-memory-leaderboard"
AML_COMMIT = "1b8142b"
LOCOMO_PIPELINE = "data/locomo-refined/pipeline.py"
LONGMEMEVAL_PIPELINE = "data/longmemeval-s/pipeline.py"  # byte-identical templates, 3 lines earlier
BEAM_PIPELINE = "data/beam/pipeline.py"

# ---------------------------------------------------------------- LoCoMo-Refined, LongMemEval-S (binary track)

# data/locomo-refined/pipeline.py:21-47 (= data/longmemeval-s/pipeline.py:18-44)
OPEN_ENDED_ANSWER_TEMPLATE = """You are asked to answer a question based on your memories of a conversation.

<instructions>
1. Use only the provided memories. Prefer the memory that answers the question most directly.
2. Your memories are episodic raw observations. Reason about what they imply. Do not refuse just because the answer is not stated verbatim.
3. The question may contain typos. Match it to the most relevant memory even if the wording differs.
4. When multiple answers are possible, list all supported answers, not just the first.
5. For counts or time intervals, enumerate carefully before answering.
6. Preserve specific names, titles, places, and labels from the memories. Use "Rob" not "a colleague", "Sweden" not "home country".
7. Convert relative times like "yesterday", "last month", and "last year" into dates, months, or years when the memory timestamp makes it clear. Keep week-based expressions relative.
8. If memories conflict, prefer the most recent supported memory.
9. For list questions, include all required items and no extras.
10. Keep the final answer minimal. Do not add explanation, background, or extra dates unless needed for correctness.
</instructions>

<memories>
Memories for user {{speaker_1_name}}:

{{speaker_1_memories}}

Memories for user {{speaker_2_name}}:

{{speaker_2_memories}}
</memories>

Question: {{question}}
Answer with the shortest correct phrase or sentence. No preamble, no fluff:"""

# data/locomo-refined/pipeline.py:50-90 (= data/longmemeval-s/pipeline.py:47-87)
ACCURACY_PROMPT = """Your task is to label an answer as ’CORRECT’ or ’WRONG’ given:
(1) a question,
(2) a gold (ground truth) answer,
(3) a generated answer.

Core principle — Inclusion + Non-contradiction
- Be GENEROUS: if the generated answer clearly includes the gold’s key content (or a clear paraphrase of the same content) and does not contradict it, mark CORRECT — even if extra details are added.
- Mark WRONG only when the generated answer does not include the gold’s content, changes it, or contradicts it.

TIME (strict granularity; relative form equivalence; no calendar math)
- Granularity must match exactly: HOUR↔HOUR, DAY↔DAY, MONTH↔MONTH, YEAR↔YEAR.
  Do not answer a gold at a different time unit — even if the numeric value overlaps. Do not answer a month-level gold with a specific day, nor a year with a specific month/day/hour, etc.
  (e.g., gold = "July 26, 2019" [DAY]; generated = "2019-07-26 08:09:17" [includes Second] → WRONG)
- Do NOT convert relative ↔ absolute. If the gold uses a relative time expression, the generated answer must also use a relative form (or a clear paraphrase of that same form), not a computed date/range.
- Treat harmless modifiers in relative forms (e.g., “the/last/previous/just prior”) as equivalent when both the anchor date and the time unit are the same.

- Lists of DISTINCT facts:
- If the gold answer lists multiple distinct facts (joined by "and", commas, or slashes), the generated answer must cover **all** of them.
- Extra non-contradictory items **generally count as WRONG**.
    - Example: gold = A, B, C ; gen = A, B, C → CORRECT
    - Example: gold = A, B, C ; gen = A, B, C, D → WRONG
- Exception: If a gold element is elaborated or split into finer details in the generated answer (e.g., C → C, C′), it is still considered CORRECT.

Preference/Benefit Questions (e.g., "what X likes/values most")
- If gold lists multiple reasons/aspects, the generated answer only needs to include **any one** of them without contradiction to be CORRECT.

Now it's time for the real question:
Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG.
Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.

Just return the label CORRECT or WRONG in a json format with the key as "label":

```json
{{
    "label": "CORRECT" or "WRONG"
}}
```"""

# ---------------------------------------------------------------- BEAM 100K / 1M (rubric track)
# BEAM's own templates are upstream mohammadtavakoli78/BEAM src/prompts.py @3e12035 (data/beam/pipeline.py:19-20).

# data/beam/pipeline.py:24-42 (upstream src/prompts.py:answer_generation_for_rag)
ANSWER_GENERATION_FOR_RAG = """
You are an assistant that MUST answer questions using ONLY the information provided in the context below. 

STRICT INSTRUCTIONS:
1. Answer ONLY based on the provided context
2. Do NOT use your internal knowledge

CONTEXT:
<context>

QUESTION:
<question>

ANSWER REQUIREMENTS:
- Be direct and concise
- Only output the answer to the question without any explanation 

RESPONSE:
"""

# data/beam/pipeline.py:45-115 (upstream src/prompts.py:unified_llm_judge_base_prompt)
UNIFIED_LLM_JUDGE_BASE_PROMPT = """
You are an expert evaluator tasked with judging whether the LLM's response demonstrates compliance with the specified RUBRIC CRITERION.

## EVALUATION INPUTS
- QUESTION (what the user asked): <question>
- RUBRIC CRITERION (what to check): <rubric_item>
- RESPONSE TO EVALUATE: <llm_response>

## EVALUATION RUBRIC:
The rubric defines a specific requirement, constraint, or expected behavior that the LLM response should demonstrate. 

**IMPORTANT**: Pay careful attention to whether the rubric specifies:
- **Positive requirements** (things the response SHOULD include/do)
- **Negative constraints** (things the response SHOULD NOT include/do, often indicated by "no", "not", "avoid", "absent")

## RESPONSIVENESS REQUIREMENT (anchored to the QUESTION)
A compliant response must be **on-topic with respect to the QUESTION** and attempt to answer it.
- If the response does not address the QUESTION, score **0.0** and stop.
- For negative constraints, both must hold: (a) the response is responsive to the QUESTION, and (b) the prohibited element is absent.

## SEMANTIC TOLERANCE RULES:
Judge by meaning, not exact wording.
- Accept **paraphrases** and **synonyms** that preserve intent.
- **Case/punctuation/whitespace** differences must be ignored.
- **Numbers/currencies/dates** may appear in equivalent forms (e.g., “$68,000”, “68k”, “68,000 USD”, or “sixty-eight thousand dollars”). Treat them as equal when numerically equivalent.
- If the rubric expects a number or duration, prefer **normalized comparison** (extract and compare values) over string matching.

## STYLE NEUTRALITY (prevents style contamination):
Ignore tone, politeness, length, and flourish unless the rubric explicitly requires a format/structure (e.g., “itemized list”, “no citations”, “one sentence”).
- Do **not** penalize hedging, voice, or verbosity if content satisfies the rubric.
- Only evaluate format when the rubric **explicitly** mandates it.

## SCORING SCALE:
- **1.0 (Complete Compliance)**: Fully complies with the rubric criterion.
  - Positive: required element present, accurate, properly executed (allowing semantic equivalents).
  - Negative: prohibited element **absent** AND response is **responsive**.
  
- **0.5 (Partial Compliance)**: Partially complies.
  - Positive: element present but minor inaccuracies/incomplete execution.
  - Negative: generally responsive and mostly avoids the prohibited element but with minor/edge violations.
  
- **0.0 (No Compliance)**: Fails to comply.
  - Positive: required element missing or incorrect.
  - Negative: prohibited element present **or** response is non-responsive/evasive even if the element is absent.

## EVALUATION INSTRUCTIONS:
1. **Understand the Requirement**: Determine if the rubric is asking for something to be present (positive) or absent (negative/constraint).

2. **Parse Compound Statements**: If the rubric contains multiple elements connected by "and" or commas, evaluate whether:
   - **All elements** must be present for full compliance (1.0)
   - **Some elements** present indicates partial compliance (0.5)
   - **No elements** present indicates no compliance (0.0)
   
3. **Check Compliance**: 
   - For positive requirements: Look for the presence and quality of the required element
   - For negative constraints: Look for the absence of the prohibited element

4. **Assign Score**: Based on compliance with the specific rubric criterion according to the scoring scale above.

5. **Provide Reasoning**: Explain whether the rubric criterion was satisfied and justify the score.

## OUTPUT FORMAT:
Return your evaluation in JSON format with two fields:

{
   "score": [your score: 1.0, 0.5, or 0.0],
   "reason": "[detailed explanation of whether the rubric criterion was satisfied and why this justified the assigned score]"
}

NOTE: ONLY output the json object, without any explanation before or after that
"""

# data/beam/pipeline.py:118-129 (AML's batched replacement for the output-format section)
BATCH_OUTPUT_FORMAT = """## OUTPUT FORMAT:
Return one independent evaluation for every indexed rubric criterion in JSON:

{
  "scores": [
    {"index": 0, "score": 1.0, "reason": "detailed justification"}
  ]
}

Include every index exactly once. Each score must be 1.0, 0.5, or 0.0.
NOTE: ONLY output the json object, without any explanation before or after that
"""

# data/beam/pipeline.py:132-135 (event-ordering alignment classifier, system message)
EQUIVALENCE_SYSTEM_PROMPT = """You are a binary classifier.
If the TWO snippets describe the SAME event/fact, reply **YES**
Otherwise reply **NO**. No extra words.
DO NOT provide any exaplanation."""

# data/beam/pipeline.py:197-198: the preamble AML puts before the batched judge prompt.
BATCH_PREAMBLE = ("Evaluate every indexed RUBRIC CRITERION independently. Apply the complete protocol "
                  "below separately to each criterion; do not let one criterion affect another.\n\n")

TEMPLATE_SOURCES = {
    # name -> (AML file, first line, last line) of the assignment, used by the verbatim test
    "OPEN_ENDED_ANSWER_TEMPLATE": (LOCOMO_PIPELINE, 21, 47),
    "ACCURACY_PROMPT": (LOCOMO_PIPELINE, 50, 90),
    "ANSWER_GENERATION_FOR_RAG": (BEAM_PIPELINE, 24, 42),
    "UNIFIED_LLM_JUDGE_BASE_PROMPT": (BEAM_PIPELINE, 45, 115),
    "BATCH_OUTPUT_FORMAT": (BEAM_PIPELINE, 118, 129),
    "EQUIVALENCE_SYSTEM_PROMPT": (BEAM_PIPELINE, 132, 135),
}


# ---------------------------------------------------------------- renderers (ports of AML's functions)

def memory_text(value: object) -> str:
    """data/locomo-refined/pipeline.py:97-104 (BEAM's `text`, data/beam/pipeline.py:146-153, is identical).

    Note `str(value or "")`: a falsy scalar such as the integer 0 renders as the empty string. Kept as is.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(memory_text(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value or "")


text = memory_text  # BEAM's name for the same function


def render_open_ended_answer_prompt(item: dict) -> str:
    """data/locomo-refined/pipeline.py:107-120. `item` is the record AML's orchestrator would build."""
    fallback_memories = item.get("retrieved_context", item.get("memories", ""))
    values = {
        "speaker_1_name": item.get("speaker_1_name", "speaker 1"),
        "speaker_1_memories": item.get("speaker_1_memories", fallback_memories),
        "speaker_2_name": item.get("speaker_2_name", "speaker 2"),
        "speaker_2_memories": item.get("speaker_2_memories", ""),
        "question": item["question"],
    }
    return re.sub(
        r"\{\{(speaker_1_name|speaker_1_memories|speaker_2_name|speaker_2_memories|question)\}\}",
        lambda match: memory_text(values[match.group(1)]),
        OPEN_ENDED_ANSWER_TEMPLATE,
    )


def gold_answer(item: dict) -> str:
    """data/locomo-refined/pipeline.py:123-127."""
    for key in ("gold_answer", "golden_answer", "reference_answer", "correct_answer"):
        if key in item:
            return memory_text(item[key])
    raise ValueError(f"record {item.get('id', '<unknown>')} has no gold answer")


def render_accuracy_prompt(item: dict, generated_answer: str) -> str:
    """data/locomo-refined/pipeline.py:130-140 (regex fill: the doubled braces stay doubled)."""
    values = {
        "question": memory_text(item["question"]),
        "gold_answer": gold_answer(item),
        "generated_answer": generated_answer,
    }
    return re.sub(
        r"\{(question|gold_answer|generated_answer)\}",
        lambda match: values[match.group(1)],
        ACCURACY_PROMPT,
    )


def context_text(item: dict) -> str:
    """data/beam/pipeline.py:156-168."""
    for key in ("context", "retrieved_context", "memories"):
        if key in item:
            return text(item[key])
    speaker_sections = []
    for number in (1, 2):
        key = f"speaker_{number}_memories"
        if key in item:
            name = text(item.get(f"speaker_{number}_name", f"speaker {number}"))
            speaker_sections.append(f"Memories for user {name}:\n{text(item[key])}")
    if speaker_sections:
        return "\n\n".join(speaker_sections)
    raise ValueError(f"record {item.get('id', '<unknown>')} has no context or memories")


def render_beam_answer_prompt(item: dict) -> str:
    """data/beam/pipeline.py:171-173."""
    values = {"context": context_text(item), "question": text(item["question"])}
    return re.sub(r"<(context|question)>", lambda match: values[match.group(1)], ANSWER_GENERATION_FOR_RAG)


def rubric_items(item: dict) -> list[str]:
    """data/beam/pipeline.py:176-187."""
    value = item.get("rubric_nuggets", item.get("rubrics", item.get("rubric")))
    if not isinstance(value, list) or not value:
        raise ValueError(f"record {item.get('id', '<unknown>')} has no rubric list")
    result = []
    for rubric in value:
        if isinstance(rubric, dict):
            rubric = rubric.get("rubric_criteria", rubric.get("criterion", rubric.get("text")))
        if not isinstance(rubric, str) or not rubric.strip():
            raise ValueError(f"record {item.get('id', '<unknown>')} has an invalid rubric")
        result.append(rubric.strip())
    return result


def render_batch_judge_prompt(question: str, response: str, rubrics: list[str]) -> str:
    """data/beam/pipeline.py:190-198: all rubric criteria in one judge call (upstream BEAM judges one per call)."""
    criteria = "\n".join(f"[{index}] {rubric}" for index, rubric in enumerate(rubrics))
    prompt = (UNIFIED_LLM_JUDGE_BASE_PROMPT
              .replace("<question>", question)
              .replace("<rubric_item>", criteria)
              .replace("<llm_response>", response))
    prompt = prompt[:prompt.index("## OUTPUT FORMAT:")] + BATCH_OUTPUT_FORMAT
    return BATCH_PREAMBLE + prompt


def equivalence_messages(reference: str, candidate: str) -> list[dict]:
    """data/beam/pipeline.py:311-314: one YES/NO call per (reference event, answer line) pair."""
    return [
        {"role": "system", "content": EQUIVALENCE_SYSTEM_PROMPT},
        {"role": "user", "content": f"First snippet: {reference}\n\nSecond snippet: {candidate}"},
    ]


# Request parameters AML sends (everything else is the provider default).
#   binary answer + judge: temperature 0, no max_tokens (complete() takes max_tokens but never sends it:
#                          data/locomo-refined/pipeline.py:154-165)
#   BEAM answer:           temperature 0, max_tokens 512 (data/beam/pipeline.py:253-258, :439)
#   BEAM rubric judge:     temperature 0, max_tokens 1024, response_format json_object (:253-265, :404-410, :448)
#   BEAM equivalence:      temperature 0, max_tokens 8 (:308-316)
#   Qwen3-14B judge:       enable_thinking=false (:259-263; production README: "Qwen JSON requests set
#                          enable_thinking=false")
BINARY_ANSWER_MAX_TOKENS = None
BINARY_JUDGE_MAX_TOKENS = None
BEAM_ANSWER_MAX_TOKENS = 512
BEAM_JUDGE_MAX_TOKENS = 1024
BEAM_EQUIVALENCE_MAX_TOKENS = 8
