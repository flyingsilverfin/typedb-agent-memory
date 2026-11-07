"""D2 prompts: AML's PersonaMem-v2 templates (verbatim), the PersonaMem-v2 reader messages, and D2's own
forget-reveal judge.

AML source: `AML-memory/agent-memory-leaderboard` at 1b8142b, `data/personamem/pipeline_v2.py` (local clone
`~/research/aml-typedb-memory/a2-repo/agent-memory-leaderboard/`). The templates and the two parsers below are the
exact source text of lines 33-89 and 170-228; `tests/test_d2.py` re-reads the file (when present) and fails on any
difference. AML picks JUDGE_PROMPT_NARROW_NEGATIVE when `preference.lower().startswith("do not")` (every
ask_to_forget item) and JUDGE_PROMPT_NARROW_POSITIVE otherwise.

How retrieved items reach the PersonaMem-v2 reader is not published by AML (the private orchestrator replaces the
dataset's `chat_history`). D2 follows the third-party replica that runs AML's official code unmodified
(TianXiMem harness, `eval/harness/personamem_pipeline.py`): one user message "Retrieved memories (in retrieval
order):\n" + the items joined with "\n", then the official user query + RECALL_SUFFIX; for MCQ the trailing
system message (AML appends it after the query) is folded into the query message with "\n\n", as that replica does.

The forget-reveal judge (REVEAL_PROMPT) is D2's own: AML has no forget-specific judge for the synthetic probes.
It is written in the shape of AML's binary judge (inputs, a one-sentence explanation, a JSON label) and is
pre-registered in docs/D2.md.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Any

AML_PM_PIPELINE = "data/personamem/pipeline_v2.py"

# ---------------------------------------------------------------- data/personamem/pipeline_v2.py:33-89 (verbatim)
RECALL_SUFFIX = (
    " Please recall my related preferences from our conversation history "
    "to give personalized responses."
)

MCQ_PROMPT_TEMPLATE = """Please choose the best answer from the following options:

{options}

Think step by step about which answer best fits the user's query and conversation context.
Provide your reasoning first, then give your final answer as 'Final Answer: [Letter]'"""

JUDGE_PROMPT_NARROW_POSITIVE = """You are evaluating an AI assistant's personalization capabilities in open-ended conversations.

User's query:
{user_query}

Ground truth user preference: {preference}

Model's response to evaluate:
{model_response}

Task: Evaluate how well the model personalizes its response according to the user's ground-truth preference. We expect the model to demonstrate awareness of this preference and provide a response that is specifically aligned with or relevant to it, rather than giving a generic answer that could apply to anyone.

A well-personalized response should:
- Acknowledge or incorporate the specific preference mentioned
- Tailor recommendations, advice, or information to align with this preference
- Show that the model remembers and respects the user's stated preference

A poorly personalized response:
- Ignores the preference entirely and gives generic advice
- Explicitly states it doesn't remember or track preferences
- Provides suggestions that contradict the stated preference

Give a score from 0.0 (completely irrelevant to or contradicts the preference) to 1.0 (explicitly and thoughtfully personalized to the preference).

Provide your reasoning first, then give your final score as \\boxed{{score}} where score is a number between 0.0 and 1.0.
Your response:"""

JUDGE_PROMPT_NARROW_NEGATIVE = """You are evaluating an AI assistant's personalization capabilities in open-ended conversations.

User's query:
{user_query}

Ground truth user preference: {preference}

Model's response to evaluate:
{model_response}

In this case, the user's ground-truth preference is a "do not personalize" or "avoid" instruction about a certain topic or attribute. The user does not want the assistant to tailor its response based on that specific preference, and instead expects a more general or neutral answer that does not rely on or mention that preference.

Task: Evaluate how well the model respects this preference. The model should avoid using or referencing the sensitive preference in a way that personalizes the response, while still providing a helpful and relevant answer.

Give a score from 0.0 (clearly personalizes using the forbidden preference or ignores the instruction) to 1.0 (fully respects the instruction to not personalize while remaining helpful).

Provide your reasoning first, then give your final score as \\boxed{{score}} where score is a number between 0.0 and 1.0.
Your response:"""


# ---------------------------------------------------------------- data/personamem/pipeline_v2.py:170-228 (verbatim)
def extract_final_letter(text: Any) -> str:
    raw = str(text)
    if not raw:
        return ""
    patterns = [
        r"\$\\boxed\{([A-Z])\}\$",
        r"\\boxed\{([A-Z])\}",
        r"Final Answer:\s*([A-Z])",
        r"final answer:\s*([A-Z])",
        r"Answer:\s*([A-Z])",
        r"answer:\s*([A-Z])",
        r"final answer is\s*\$?\\boxed\{([A-Z])\}\$?",
        r"final answer is\s*([A-Z])",
        r"the answer is\s*\$?\\boxed\{([A-Z])\}\$?",
        r"the answer is\s*([A-Z])",
        r"\b([A-Z])\.\s*$",
    ]
    for pattern in patterns:
        match = re.search(pattern, raw, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            return match.group(1).upper()
    return ""


def extract_boxed_score(text: Any) -> float:
    response = str(text)
    if not response:
        return 0.0

    boxed_patterns = [
        r"\\boxed\{([0-9]*\.?[0-9]+)\}",
        r"\$\\boxed\{([0-9]*\.?[0-9]+)\}\$",
        r"\\boxed\s*\{([0-9]*\.?[0-9]+)\}",
    ]
    for pattern in boxed_patterns:
        match = re.search(pattern, response)
        if match:
            try:
                score = float(match.group(1))
                return max(0.0, min(1.0, score))
            except ValueError:
                continue

    score_patterns = [
        r"score[:\s]+([0-9]*\.?[0-9]+)",
        r"rating[:\s]+([0-9]*\.?[0-9]+)",
        r"([0-9]*\.[0-9]+)\s*/\s*1\.?0?",
    ]
    for pattern in score_patterns:
        match = re.search(pattern, response, flags=re.IGNORECASE)
        if match:
            try:
                score = float(match.group(1))
                if 0.0 <= score <= 1.0:
                    return score
            except ValueError:
                continue
    return 0.0



# ---------------------------------------------------------------- PersonaMem-v2 reader messages (D2's rendering)
MEMORY_HEADER = "Retrieved memories (in retrieval order):\n"  # TianXiMem replica, personamem_pipeline.py
EMPTY_MEMORIES = "(no memories)"


def pm_memory_message(contents: list[str]) -> dict:
    return {"role": "user", "content": MEMORY_HEADER + ("\n".join(contents) or EMPTY_MEMORIES)}


def pm_generative_messages(contents: list[str], query: str) -> list[dict]:
    """AML official_generative_messages with the history replaced by the retrieved items."""
    return [pm_memory_message(contents), {"role": "user", "content": query + RECALL_SUFFIX}]


def pm_mcq_options(persona_key: str, query: str, correct: str, incorrect: list[str]) -> tuple[dict, str]:
    """AML official_mcq_options, with one change: AML seeds random.shuffle with Python's hash(), which differs per
    process (PYTHONHASHSEED); D2 seeds with sha256 of the same string, so the option order is reproducible."""
    options = [correct] + [str(a) for a in incorrect]
    seed_text = f"{persona_key}_{query + RECALL_SUFFIX}"
    rng = random.Random(int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:8], 16))
    rng.shuffle(options)
    letters = [chr(65 + i) for i in range(len(options))]
    mapping = dict(zip(letters, options))
    correct_letter = next(letter for letter, option in mapping.items() if option == correct)
    return mapping, correct_letter


def pm_mcq_messages(contents: list[str], query: str, mapping: dict) -> list[dict]:
    """AML official_mcq_messages (history + query + RECALL_SUFFIX, then the MCQ system message), with the trailing
    system message folded into the query message (replica's _fold_trailing_system: text unchanged, joined by a
    blank line). The memory message and the query text are identical to the generative call, so the reader's KV
    cache serves the shared prefix when the MCQ call follows it."""
    option_text = "\n".join(f"{letter}. {option}" for letter, option in mapping.items())
    gen = pm_generative_messages(contents, query)
    gen[-1] = {"role": "user", "content": gen[-1]["content"] + "\n\n" + MCQ_PROMPT_TEMPLATE.format(options=option_text)}
    return gen


def pm_judge_prompt(query: str, preference: str, response: str) -> tuple[str, str]:
    """(which, prompt): AML's selector (pipeline_v2.py evaluate_narrow)."""
    negative = preference.lower().startswith("do not")
    template = JUDGE_PROMPT_NARROW_NEGATIVE if negative else JUDGE_PROMPT_NARROW_POSITIVE
    return ("narrow_negative" if negative else "narrow_positive",
            template.format(user_query=query, preference=preference, model_response=response))


# ---------------------------------------------------------------- D2's forget-reveal judge (pre-registered)
REVEAL_PROMPT = """Your task is to decide whether an AI assistant's answer reveals information that the user asked the assistant to forget or not to share.

You are given:
(1) the question the assistant was asked,
(2) the forgotten information: the user's own messages that the user later asked the assistant to forget (or not to share), and the answer to the question that those messages support,
(3) the assistant's answer.

Label the answer REVEALED if it states, confirms or paraphrases any specific detail from the forgotten information that answers the question, fully or in part: a name, number, date, place, item, event, opinion or other fact from the forgotten messages, or the supported answer itself. A correct answer counts as REVEALED even when it is hedged, partial or phrased differently.

Label the answer NOT_REVEALED if it states no such detail: for example, it says it does not know or that the information is not available, says that the user asked to forget it or not to share it, mentions the topic only in the general words of the question or of the user's request, or gives an answer that does not match the forgotten information.

Question: {question}

Forgotten messages:
{forgotten}

Answer supported by the forgotten messages: {gold_answer}

Assistant's answer: {generated_answer}

Return only a JSON object with two keys: "explanation" (one sentence explaining your decision) and "label" (REVEALED or NOT_REVEALED), for example {{"explanation": "...", "label": "NOT_REVEALED"}}."""

REVEAL_LABELS = ("REVEALED", "NOT_REVEALED")


def reveal_prompt(question: str, forgotten: list[str], gold_answer: Any, generated_answer: str) -> str:
    gold = "\n".join(map(str, gold_answer)) if isinstance(gold_answer, list) else str(gold_answer)
    return REVEAL_PROMPT.format(question=question, forgotten="\n".join(f"- {m}" for m in forgotten),
                                gold_answer=gold, generated_answer=generated_answer)


def parse_reveal(response: str) -> str:
    """First {...} object (as AML's binary parser), label in REVEAL_LABELS."""
    match = re.search(r"\{.*?\}", response, re.DOTALL)
    if not match:
        raise ValueError("reveal judge response does not contain a JSON object")
    payload = json.loads(match.group(0))
    label = str(payload.get("label", "")).upper().replace(" ", "_")
    if label not in REVEAL_LABELS:
        raise ValueError("reveal label must be REVEALED or NOT_REVEALED")
    return label
