"""AML's judges, ported line for line, plus the per-question score s_i in [0, 1].

* LoCoMo-Refined, LongMemEval-S: one call with `ACCURACY_PROMPT`; the first `{...}` in the response is parsed and
  its `label` must be CORRECT or WRONG (data/locomo-refined/pipeline.py:143-151); s_i = 1 if CORRECT else 0.
* BEAM: one batched call with every rubric nugget (data/beam/pipeline.py:190-198), JSON mode, max_tokens 1024;
  strict parse (:201-243); `llm_judge_score` = mean of the nugget scores in {0, 0.5, 1} (:420).
  `event_ordering` questions also get the LLM alignment (:320-341: one YES/NO call per (reference, answer line)
  pair, max_tokens 8) and `final_score` = F1 x (tau_b + 1) / 2 (:367-388).

Which value is s_i for an event_ordering question is not stated by AML. The code writes `llm_judge_score` for
every BEAM record and an extra `event_ordering` block for these; production runs a dedicated "BEAM event
alignment" phase (16 workers), which would be wasted if its result were unused, and the block's headline value is
named `final_score`. Default here: s_i = `final_score`. Upstream BEAM's own report uses `tau_norm` instead
(BEAM src/evaluation/report_results.py:42-45). All three are recorded per question and the summary reports the
dataset score under each choice.

Abstention questions (`_abstention`) get no special treatment, as in AML: LongMemEval `_abs` items are judged by
the same binary prompt against their gold ("You did not mention this information..."), and BEAM abstention items
by their rubric nugget. (Upstream LongMemEval has a separate abstention judge prompt; AML does not use it.)

Judge output AML cannot parse aborts AML's public run. Here the question gets s_i = 0 and `error` is set, so the
count is visible in the summary. The exception is an event_ordering question scored by the alignment
(`final_score` or `tau_norm`): its s_i does not depend on the rubric reply, so it keeps the alignment score and the
error flag. The judge call itself is cached (temperature 0 would give the same text again).
"""
from __future__ import annotations

import json
import math
import re

from tam.tier1 import prompts

JUDGE_SAFETY_MAX_TOKENS = 1_024  # binary judge: AML sends no max_tokens; a one-sentence explanation + JSON
EO_SCORE_FIELDS = ("final_score", "llm_judge_score", "tau_norm")


# ---------------------------------------------------------------- parsers (AML ports)

def parse_judge_label(response: str) -> str:
    """data/locomo-refined/pipeline.py:143-151 (first, non-greedy `{...}`)."""
    match = re.search(r"\{.*?\}", response, re.DOTALL)
    if not match:
        raise ValueError("judge response does not contain a JSON object")
    payload = json.loads(match.group(0))
    label = str(payload.get("label", "")).upper()
    if label not in {"CORRECT", "WRONG"}:
        raise ValueError("judge label must be CORRECT or WRONG")
    return label


def parse_json_object(response: str) -> dict:
    """data/beam/pipeline.py:201-216."""
    candidate = response.strip()
    if candidate.startswith("```"):
        fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", candidate, re.DOTALL)
        if fenced:
            candidate = fenced.group(1)
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", candidate, re.DOTALL)
        if not match:
            raise ValueError("model response does not contain a JSON object") from None
        payload = json.loads(match.group(0))
    if not isinstance(payload, dict):
        raise ValueError("model response must be a JSON object")
    return payload


def parse_rubric_scores(response: str, count: int) -> list[dict]:
    """data/beam/pipeline.py:219-243."""
    payload = parse_json_object(response)
    raw_scores = payload.get("scores")
    if not isinstance(raw_scores, list):
        raise ValueError("judge response must contain a scores list")
    scores = {}
    for item in raw_scores:
        if not isinstance(item, dict):
            raise ValueError("every score must be an object")
        try:
            index = int(item["index"])
            score = float(item["score"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("every score needs a numeric index and score") from error
        if index in scores or not 0 <= index < count:
            raise ValueError("score indices must be unique and in range")
        if score not in {0.0, 0.5, 1.0}:
            raise ValueError("scores must be exactly 0, 0.5, or 1")
        reason = item.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("every score needs a non-empty reason")
        scores[index] = {"index": index, "score": score, "reason": reason.strip()}
    if set(scores) != set(range(count)):
        raise ValueError("judge must return every rubric index exactly once")
    return [scores[index] for index in range(count)]


# ---------------------------------------------------------------- event ordering (AML ports)

def kendall_tau_b(first: list[int], second: list[int]) -> float:
    """data/beam/pipeline.py:344-364 (0.0 when undefined; scipy, used upstream, would give NaN)."""
    concordant = discordant = first_ties = second_ties = 0
    for left in range(len(first)):
        for right in range(left + 1, len(first)):
            first_delta = first[left] - first[right]
            second_delta = second[left] - second[right]
            if first_delta == 0 and second_delta == 0:
                continue
            if first_delta == 0:
                first_ties += 1
            elif second_delta == 0:
                second_ties += 1
            elif first_delta * second_delta > 0:
                concordant += 1
            else:
                discordant += 1
    denominator = math.sqrt(
        (concordant + discordant + first_ties) *
        (concordant + discordant + second_ties)
    )
    return (concordant - discordant) / denominator if denominator else 0.0


def event_ordering_metrics(reference: list[str], system: list[str]) -> dict:
    """data/beam/pipeline.py:367-388."""
    true_positive = len(set(reference) & set(system))
    false_positive = len([item for item in system if item not in reference])
    false_negative = len([item for item in reference if item not in system])
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    union = list(dict.fromkeys(reference + system))
    tie_rank = len(union) + 1

    def ranks(sequence: list[str]) -> list[int]:
        positions = {item: index + 1 for index, item in enumerate(sequence)}
        return [positions.get(item, tie_rank) for item in union]

    tau_norm = (kendall_tau_b(ranks(reference), ranks(system)) + 1) / 2
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tau_norm": tau_norm,
        "final_score": tau_norm * f1,
    }


def align_with_llm(chat, reference: list[str], system: list[str], think: bool | None = False):
    """data/beam/pipeline.py:302-341: each answer line is matched to the first unused reference event the judge
    calls equivalent ("yes" anywhere in the reply), sequentially, as AML does. Returns
    (reference, system_output, decisions, calls)."""
    used: set[int] = set()
    system_output: list[str] = []
    decisions: list[dict] = []
    calls: list[dict] = []
    for candidate in system:
        matched_index = None
        for index, expected in enumerate(reference):
            if index in used:
                continue
            comp = chat.complete(prompts.equivalence_messages(expected, candidate),
                                 max_tokens=prompts.BEAM_EQUIVALENCE_MAX_TOKENS, think=think, temperature=0.0)
            calls.append(comp.call_record("equivalence", chat.model))
            if "yes" in comp.text.strip().casefold():
                matched_index = index
                break
        if matched_index is None:
            system_output.append(candidate)
        else:
            system_output.append(reference[matched_index])
            used.add(matched_index)
        decisions.append({"line": candidate, "matched": matched_index})
    return reference, system_output, decisions, calls


# ---------------------------------------------------------------- judges

def judge_binary(chat, question: dict, answer: str, think: bool | None = False,
                 safety_max_tokens: int = JUDGE_SAFETY_MAX_TOKENS) -> dict:
    record = {"id": question["qa_id"], "question": question["query"], "gold_answer": question["answer"]}
    prompt = prompts.render_accuracy_prompt(record, answer)
    comp = chat.complete([{"role": "user", "content": prompt}], max_tokens=safety_max_tokens, think=think,
                         temperature=0.0)
    call = comp.call_record("judge", chat.model)
    if comp.finish_reason == "length":
        call["safety_cap_hit"] = True
    response = comp.text.strip()
    label, error = None, None
    try:
        label = parse_judge_label(response)
    except ValueError as e:  # includes json.JSONDecodeError
        error = f"{type(e).__name__}: {e}"
    return {"score": 1.0 if label == "CORRECT" else 0.0, "label": label, "judge_response": response,
            "error": error, "calls": [call]}


def judge_beam(chat, question: dict, answer: str, eo_field: str = "final_score",
               think: bool | None = False) -> dict:
    if eo_field not in EO_SCORE_FIELDS:
        raise ValueError(f"eo_field must be one of {EO_SCORE_FIELDS}")
    record = {"id": question["qa_id"], "question": question["query"], "rubric": question.get("_rubric"),
              "category": question.get("category")}
    rubrics = prompts.rubric_items(record)
    prompt = prompts.render_batch_judge_prompt(prompts.text(record["question"]), answer, rubrics)
    comp = chat.complete([{"role": "user", "content": prompt}], max_tokens=prompts.BEAM_JUDGE_MAX_TOKENS,
                         json_mode=True, think=think, temperature=0.0)
    calls = [comp.call_record("judge", chat.model)]
    response = comp.text.strip()
    out: dict = {"judge_response": response, "error": None, "llm_judge_score": None, "rubric_scores": None}
    try:
        scores = parse_rubric_scores(response, len(rubrics))
        out["rubric_scores"] = [{"rubric": r, "score": s["score"], "reason": s["reason"]}
                                for r, s in zip(rubrics, scores)]
        out["llm_judge_score"] = sum(s["score"] for s in scores) / len(scores)
    except ValueError as e:
        out["error"] = f"{type(e).__name__}: {e}"
    question_type = record.get("question_type", record.get("category"))
    value = out["llm_judge_score"]
    if question_type == "event_ordering":
        reference, system, decisions, eq_calls = align_with_llm(chat, rubrics, answer.split("\n"), think)
        out["event_ordering"] = event_ordering_metrics(reference, system)
        out["alignment"] = decisions
        calls += eq_calls
        if eo_field != "llm_judge_score":
            value = out["event_ordering"][eo_field]
        out["score_field"] = eo_field
    else:
        out["score_field"] = "llm_judge_score"
    out["score"] = float(value) if value is not None else 0.0
    out["calls"] = calls
    return out


def judge(chat, dataset_kind: str, question: dict, answer: str, eo_field: str = "final_score",
          think: bool | None = False) -> dict:
    if dataset_kind == "binary":
        return judge_binary(chat, question, answer, think=think)
    if dataset_kind == "beam":
        return judge_beam(chat, question, answer, eo_field=eo_field, think=think)
    raise ValueError(f"unknown dataset kind {dataset_kind!r}")
