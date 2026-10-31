"""LongMemEval-S (cleaned, 2025-09) as AML sends it: 500 questions, each its own haystack and user.

Label hygiene: the source session ids carry an ``answer_`` prefix on evidence sessions and turns carry
``has_answer``. Neither reaches the Add payload: users, sessions and messages get opaque positional ids
(``q<n>``, ``s<n>``, ``t<n>``), and ``_abs`` (abstention) question ids appear only in questions.jsonl.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

from . import common
from .common import PreparedWriter, Question

NAME = "longmemeval_s"
LOADER_VERSION = 1
HF_REPO = "xiaowu0162/longmemeval-cleaned"
REVISION = "98d7416c24c778c2fee6e6f3006e7a073259d48f"
FILE = "longmemeval_s_cleaned.json"
SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"  # = the HF LFS oid
URL = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{REVISION}/{FILE}"
SOURCE = f"https://huggingface.co/datasets/{HF_REPO}/blob/{REVISION}/{FILE}"
LICENSE = "MIT (HF dataset card and github.com/xiaowu0162/LongMemEval LICENSE)"

LABELS = {"user": "User", "assistant": "Assistant"}
GOVERNANCE = {"knowledge-update": "knowledge_update", "temporal-reasoning": "temporal"}

NOTES = [
    "One user per question (haystack); ids are positional (q<n> in file order, s<n> haystack position, t<n> turn "
    "position), so neither 'answer_' session ids nor '_abs' question ids reach the Add payload. The original "
    "question_id is in questions.jsonl as _source_id.",
    "Content: 'User: <text>' / 'Assistant: <text>' (labels seen verbatim in Cycle-2 traffic), text verbatim.",
    "Timestamps: each session's haystack_dates value ('2023/05/20 (Sat) 02:21') read as UTC, the same value on "
    "every message of the session. Dates are not repeated in the text. question_date -> question_time.",
    "Evidence: turns with has_answer=true (message level). Session-level evidence (answer_session_ids) is kept "
    "as _evidence_sessions, mapped to the opaque session ids.",
    "Abstention questions (question_id ending '_abs') keep their question_type as category and are flagged "
    "_abstention=true; LongMemEval's own retrieval metrics skip them.",
]


def input_fingerprint() -> str:
    return common.fingerprint(NAME, LOADER_VERSION, REVISION, SHA256, code=[__file__])


def fetch(raw_dir: Path, force: bool = False) -> Path:
    return common.fetch(URL, raw_dir / FILE, sha256=SHA256, force=force)


def prepare(raw_dir: Path, out_dir: Path, force: bool = False) -> dict:
    path = fetch(raw_dir, force)
    return build(path, out_dir, provenance={
        "files": {FILE: {"sha256": SHA256, "origin": common.FETCH_LOG.get(str(path), "cache")}}})


def build(path: Path, out_dir: Path, provenance: dict | None = None) -> dict:
    """Write the prepared files from a longmemeval_s JSON array (no fetching; used by ``prepare`` and the tests)."""
    w = PreparedWriter(NAME, out_dir)
    n_abs = n_abs_with_evidence = 0
    empty_turns = 0
    unsorted_haystacks = 0
    sessions_after_question = 0
    no_turn_evidence = 0
    unique_turns: set[tuple[str, int]] = set()
    session_hash: dict[str, str] = {}
    session_conflicts = 0
    total_turns = 0
    answer_tokens: Counter = Counter()
    has_answer_text = 0
    try:
        for qi, item in enumerate(common.iter_json_array(path)):
            user = f"{NAME}:q{qi:03d}"
            w.begin_user(user)
            sids, dates, sessions = item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]
            if not (len(sids) == len(dates) == len(sessions)):
                raise ValueError(f"{item['question_id']}: haystack lengths differ")
            stamps = [common.parse_lme_time(d) for d in dates]
            if stamps != sorted(stamps):
                unsorted_haystacks += 1
            q_ms = common.parse_lme_time(item["question_date"])
            sessions_after_question += sum(1 for t in stamps if t > q_ms)
            evidence, ev_sessions = [], []
            answer_sids = set(item["answer_session_ids"])
            for pos, (sid, ts, turns) in enumerate(zip(sids, stamps, sessions, strict=True)):
                session_id = f"{user}:s{pos}"
                if sid in answer_sids:
                    ev_sessions.append(session_id)
                digest = hashlib.sha1(repr([(t["role"], t["content"]) for t in turns]).encode()).hexdigest()
                if session_hash.setdefault(sid, digest) != digest:
                    session_conflicts += 1
                rendered = []
                for ti, turn in enumerate(turns):
                    total_turns += 1
                    unique_turns.add((sid, ti))
                    text = turn["content"]
                    answer_tokens.update(common.natural_tokens([text], r"answer_\w*"))
                    has_answer_text += text.count("has_answer")
                    mid = f"{session_id}:t{ti}"
                    if turn.get("has_answer"):
                        evidence.append(mid)
                    if not text.strip():
                        empty_turns += 1
                        continue
                    # a system turn (none in the release) becomes role user, label "user" in render_message
                    rendered += common.render_message(turn["role"], LABELS.get(turn["role"]), text, ts, mid)
                w.add_session(session_id, pos, rendered, len(turns))
            missing = answer_sids - set(sids)
            if missing:
                raise ValueError(f"{item['question_id']}: answer sessions outside the haystack: {missing}")
            qtype = item["question_type"]
            is_abs = item["question_id"].endswith("_abs")
            n_abs += is_abs
            n_abs_with_evidence += is_abs and bool(evidence)
            no_turn_evidence += not evidence
            w.add_question(Question(
                qa_id=user, query=item["question"], answer=item["answer"], category=qtype, category_raw=qtype,
                evidence=evidence, question_time=common.ms_to_iso(q_ms), governance=GOVERNANCE.get(qtype),
                extra={"_source_id": item["question_id"], "_abstention": is_abs, "_evidence_sessions": ev_sessions},
            ))
            w.end_user()
        notes = NOTES + [
            f"{empty_turns} source turns have empty content and are not sent (no evidence turn is empty).",
            f"{no_turn_evidence} questions have no has_answer turn (all abstention items); {n_abs} abstention "
            f"questions in total, {n_abs_with_evidence} of them with has_answer turns.",
            f"{unsorted_haystacks} haystacks are not in chronological order in the source; sessions are sent in "
            "source order (the platform keeps source order).",
            f"{sessions_after_question} haystack sessions are dated after their question_date.",
            f"Haystacks share sessions: {total_turns} source turns in total but only {len(unique_turns)} unique "
            f"(source session id, turn) pairs across {len(session_hash)} unique source sessions; "
            f"{session_conflicts} source session ids have different content in different haystacks.",
            "'answer_' tokens occurring naturally in the source text (code identifiers): "
            + (", ".join(f"{k} x{v}" for k, v in sorted(answer_tokens.items())) or "none")
            + f"; 'has_answer' in source text: {has_answer_text}x.",
        ]
        return w.finish({
            "dataset": NAME, "source": SOURCE, "revision": REVISION, "license": LICENSE,
            "prepared_at": common.now_iso(), "loader_version": LOADER_VERSION,
            "input_fingerprint": input_fingerprint(),
            **(provenance or {}),
            "counts": {"source_turns": total_turns, "unique_source_turns": len(unique_turns),
                       "unique_source_sessions": len(session_hash), "empty_turns_skipped": empty_turns,
                       "abstention_questions": n_abs},
            "leak_check": {"answer_tokens_in_source_text": dict(sorted(answer_tokens.items())),
                           "has_answer_in_source_text": has_answer_text},
            "notes": notes,
        })
    except BaseException:
        w.abort()
        raise
