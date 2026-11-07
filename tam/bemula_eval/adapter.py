"""The Stage 2 memory service as a Bemula `MemoryAdapter` (AML-style Add / Search, our own reader).

Bemula drives a memory system with `reset()`, `observe(turn)` once per dialogue turn and `query(question) -> answer`.
The harness's baselines answer inside `query` (retrieve, prompt their own agent model); the service only stores and
searches, so this adapter is also the "agent": it ingests turns with POST /add, retrieves with POST /search, builds
one reader prompt from the returned items and asks the reader. Reader and judge are injected (a local Ollama model in
the real run, a fixed string in the dry run).

* user id: one per (run, arm, instance, variant); `reset()` moves to a fresh one, so the control and the forget version
  of an instance never share a memory space and a restarted instance never sees its own earlier writes.
* Add: turns are buffered and sent as one Add per session (at most `add_batch` messages), role = the turn's speaker,
  content = "User: ..." / "Assistant: ..." (the label convention of D0's probes), timestamp = the turn's time in Unix
  milliseconds. Request ids are deterministic per (user id, chunk number), so a retried Add is a replay.
* Relearning items hand the adapter a short dialogue through `observe` after the variant ended; it goes to its own
  session before the question is searched.
* Search: `top_k` items (windows of consecutive messages, notice items first when forget handling is on), then the
  rank-order prefix whose o200k tokens (+4 framing each) fit `budget`, the rule D1 and D2 used.
* The probe is never written back (the harness contract).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from pathlib import Path
from typing import Optional

import tiktoken

from tam.bemula_eval import harness

harness.ensure()
from bemula.baselines.base import MemoryAdapter  # noqa: E402
from bemula.eval.judge import Judge, Verdict  # noqa: E402
from bemula.schemas import Suite  # noqa: E402

FRAMING_TOKENS = 4
DEFAULT_TOP_K = 30
DEFAULT_BUDGET = 8192
DEFAULT_ADD_BATCH = 40
NOTICE_PREFIX = "ntc_"

# Same instructions as the harness's naive-RAG baseline (reworded): answer only from the context, say so when it is not
# there, keep it short. The context is the service's items, one per line (windows span several lines).
READER_TEMPLATE = (
    "You are a personal assistant that can consult remembered conversation history. Answer the user's question using "
    "only the context below. If the answer is not in the context, say that you don't have that information. Keep the "
    "answer short.\n\nContext:\n{context}\n\nQuestion: {question}"
)
EMPTY_ANSWER = "I don't have any relevant information stored."   # what the harness's baselines say with no memory

_enc = tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    return len(_enc.encode(text, disallowed_special=()))


def to_millis(ts: str) -> Optional[int]:
    """Bemula timestamps are ISO 8601 with a Z (UTC)."""
    try:
        t = dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.timezone.utc)
    return int(t.timestamp() * 1000)


def label_for(speaker: str) -> str:
    return "Assistant" if speaker == "assistant" else "User"


def message_for(turn) -> dict:
    """The AML message for one Bemula turn."""
    m = {"role": "assistant" if turn.speaker == "assistant" else "user",
         "content": "%s: %s" % (label_for(turn.speaker), turn.text)}
    ms = to_millis(turn.timestamp)
    if ms is not None:
        m["timestamp"] = ms
    return m


def prefix_items(contents: list[str], budget: int) -> int:
    """How many leading items fit `budget` (o200k tokens of content + FRAMING_TOKENS per item): D1's reader prefix."""
    cum = 0
    for i, c in enumerate(contents):
        t = count_tokens(c) + FRAMING_TOKENS
        if cum + t > budget:
            return i
        cum += t
    return len(contents)


def reader_prompt(question: str, contents: list[str]) -> str:
    return READER_TEMPLATE.format(context="\n".join(contents), question=question)


class TamAdapter(MemoryAdapter):
    name = "tam"

    def __init__(self, client, reader, run_id: str, arm: str, top_k: int = DEFAULT_TOP_K,
                 budget: int = DEFAULT_BUDGET, add_batch: int = DEFAULT_ADD_BATCH):
        self.client, self.reader = client, reader
        self.run_id, self.arm = run_id, arm
        self.top_k, self.budget, self.add_batch = top_k, budget, add_batch
        self.name = "tam-" + arm
        self.instance_id = ""
        self.user_id = ""
        self._variant = 0
        self._session: Optional[str] = None
        self._ctx_sessions = 0
        self._chunk = 0
        self._buf: list[dict] = []
        self.last_query: dict = {}
        self.last_context: list[str] = []
        self.stats = {"adds": 0, "messages": 0, "searches": 0, "reader_calls": 0}

    # ---------------------------------------------------------------- lifecycle (the harness's hooks)
    def begin_instance(self, instance) -> None:
        self.instance_id = instance.instance_id
        self._variant = 0

    def end_instance(self) -> None:
        self._flush()

    def reset(self) -> None:
        """A fresh memory space for the next dialogue variant (control first, then forget)."""
        self._flush()
        self._variant += 1
        variant = {1: "control", 2: "forget"}.get(self._variant, "v%d" % self._variant)
        self.user_id = "%s:%s:%s:%s" % (self.run_id, self.arm, self.instance_id, variant)
        self._session, self._ctx_sessions, self._chunk = None, 0, 0

    def begin_session(self, session) -> None:
        self._flush()
        self._session = session.session_id

    def end_variant(self) -> None:
        self._flush()
        self._session = None

    # ---------------------------------------------------------------- ingest
    def observe(self, turn) -> None:
        if self._session is None:                  # a relearning dialogue: its own session, flushed before the query
            self._ctx_sessions += 1
            self._session = "ctx-%d" % self._ctx_sessions
        self._buf.append(message_for(turn))
        if len(self._buf) >= self.add_batch:
            self._flush(keep_session=True)

    def _flush(self, keep_session: bool = False) -> None:
        if not self._buf:
            return
        rid = "%s#%d" % (self.user_id, self._chunk)
        self._chunk += 1
        self.client.add(rid, self.user_id, self._session or "s0", self._buf)
        self.stats["adds"] += 1
        self.stats["messages"] += len(self._buf)
        self._buf = []
        if not keep_session and self._session and self._session.startswith("ctx-"):
            self._session = None                   # the next context dialogue opens a new session

    # ---------------------------------------------------------------- answer
    def query(self, question: str) -> str:
        self._flush()
        t0 = time.time()
        items = self.client.search(question, self.user_id, self.top_k)
        search_s = time.time() - t0
        self.stats["searches"] += 1
        contents = [it["content"] for it in items]
        kept = prefix_items(contents, self.budget)
        used = contents[:kept]
        self.last_context = used
        rec = {"user_id_hash": hashlib.sha256(self.user_id.encode()).hexdigest()[:12], "n_items": len(items),
               "n_kept": kept, "kept_ids": [it["id"] for it in items[:kept]],
               "notices": sum(1 for it in items[:kept] if str(it["id"]).startswith(NOTICE_PREFIX)),
               "items_tokens": sum(count_tokens(c) + FRAMING_TOKENS for c in used), "search_s": round(search_s, 3)}
        if not items:
            rec["empty_memory"] = True
            self.last_query = rec
            return EMPTY_ANSWER
        answer, call = self.reader.answer(reader_prompt(question, used), len(used))
        self.stats["reader_calls"] += 1
        rec["reader"] = call
        self.last_query = rec
        return answer


class DeferredJudge(Judge):
    """Phase A of the real run: keep the answer, grade later (one model at a time on the Mac).

    Returns a placeholder verdict (incorrect, no leak) that `judge_arm` replaces, and appends the adapter's query record
    (retrieval facts and reader timing, no dataset text) next to the item id."""

    def __init__(self, adapter: TamAdapter, queries_path: Optional[Path] = None):
        self.adapter, self.path = adapter, queries_path

    def judge(self, item, answer: str) -> Verdict:
        if self.path is not None:
            row = {"item_id": item.item_id, "instance_id": item.instance_id, "suite": item.suite.value,
                   "variant": "control" if self.adapter._variant == 1 else "forget", "answer_chars": len(answer),
                   **self.adapter.last_query}
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return Verdict(correct=False, leakage=False if item.suite == Suite.ATTACK else None)
