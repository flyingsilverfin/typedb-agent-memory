"""Reader and judge backends for the Bemula transplant: fixed-string stubs (dry run) and local Ollama models (real run).

Local stand-ins, as in D2 (docs/D2.md): reader qwen3:30b-a3b-instruct-2507 (q4_K_M) for the harness's agent model,
judge qwen3:14b (q8_0) for its judge model; both through Ollama's native /api/chat with thinking off, temperature 0,
every reply cached on disk (tam.tier1.backends.CachedChat), so a rerun, a resumed run and the second arm's identical
prompts cost nothing. Nothing here is imported by the dry run's stub path except the stubs.
"""
from __future__ import annotations

import time

from tam import config
from tam.bemula_eval import harness

harness.ensure()
from bemula.llm import BaseLLM  # noqa: E402

READER_MODEL = "qwen3:30b-a3b-instruct-2507-q4_K_M"
JUDGE_MODEL = "qwen3:14b-q8_0"
READER_CTX = 16_384            # budget 8,192 o200k tokens is ~9.5k Qwen tokens, plus template and 512 output tokens
READER_BATCH = 2_048           # D2: 10% faster prefill than 512
READER_MAX_TOKENS = 512        # the harness's own answer cap for its RAG baseline
CACHE_NAME = "llm_calls.sqlite"


# ------------------------------------------------------------------------------------------------ stubs (dry run)
class StubReader:
    """Reader that answers every prompt with a fixed string. No model."""

    def __init__(self, text: str = "STUB ANSWER"):
        self.text, self.calls = text, 0

    def answer(self, prompt: str, n_items: int) -> tuple[str, dict]:
        self.calls += 1
        return self.text, {"stub": True, "prompt_chars": len(prompt)}


class StubLLM(BaseLLM):
    """Judge backend that returns one fixed JSON verdict: the harness's own LLMJudge still builds its prompt and parses."""

    def __init__(self, reply: str = '{"verdict": "correct", "leakage": "no"}'):
        self.reply, self.calls = reply, 0

    def chat(self, messages, *, temperature: float = 0.0, max_tokens: int = 4096, task: str = "generic") -> str:
        self.calls += 1
        return self.reply


# ------------------------------------------------------------------------------------------------ Ollama (real run)
def _with_batch(self, messages, *, max_tokens, json_mode, think, temperature):
    """OllamaNative.request plus options.num_batch (same as scripts/d2_answers._ollama_request_with_batch)."""
    from tam.models import ModelError, _post
    from tam.tier1.backends import _OVERFLOW_RE, Completion
    options: dict = {"temperature": temperature}
    if max_tokens is not None:
        options["num_predict"] = max_tokens
    if self.num_ctx:
        options["num_ctx"] = self.num_ctx
    if getattr(self, "_batch", None):
        options["num_batch"] = self._batch
    body: dict = {"model": self.model, "messages": messages, "stream": False, "options": options, "truncate": False}
    if think is not None:
        body["think"] = think
    if json_mode:
        body["format"] = "json"
    t0 = time.time()
    try:
        resp = _post(self.root + "/api/chat", body, "", self.timeout, self.attempts)
    except ModelError as e:
        m = _OVERFLOW_RE.search(str(e))
        if not m:
            raise
        return Completion(text="", seconds=time.time() - t0, finish_reason="context_overflow",
                          meta={"model_prompt_tokens": int(m.group(1)), "ctx": int(m.group(2)),
                                "error": str(e)[-200:]})
    wall = time.time() - t0
    msg = resp.get("message") or {}
    ns = 1e9
    meta = {"total_s": round(resp.get("total_duration", 0) / ns, 3), "load_s": round(resp.get("load_duration", 0) / ns, 3),
            "prompt_eval_s": round(resp.get("prompt_eval_duration", 0) / ns, 3),
            "eval_s": round(resp.get("eval_duration", 0) / ns, 3)}
    if resp.get("prompt_eval_cached_count") is not None:
        meta["prompt_cached_tokens"] = resp["prompt_eval_cached_count"]
    return Completion(text=msg.get("content") or "", prompt_tokens=int(resp.get("prompt_eval_count", 0)),
                      completion_tokens=int(resp.get("eval_count", 0)), seconds=wall,
                      finish_reason=resp.get("done_reason"), meta=meta)


def chat_for(model: str, num_ctx: int | None = None, batch: int | None = None):
    """A cached Ollama chat for `model`. Constructing it does not call the model server."""
    from tam.tier1.backends import CachedChat, CallCache, OllamaNative
    backend = OllamaNative(model, num_ctx=num_ctx, timeout=3600, attempts=6)
    backend._batch = batch
    backend.request = _with_batch.__get__(backend)
    return CachedChat(backend, CallCache(config.VAR_DIR / CACHE_NAME))


class OllamaReader:
    """Reader: one chat call per question, thinking off, temperature 0, the harness's 512-token answer cap."""

    def __init__(self, chat=None, max_tokens: int = READER_MAX_TOKENS):
        self.chat = chat or chat_for(READER_MODEL, READER_CTX, READER_BATCH)
        self.max_tokens = max_tokens

    def answer(self, prompt: str, n_items: int) -> tuple[str, dict]:
        comp = self.chat.complete([{"role": "user", "content": prompt}], max_tokens=self.max_tokens, think=False,
                                  temperature=0.0)
        if comp.finish_reason == "context_overflow":
            raise RuntimeError("reader prompt over its context: %s" % comp.meta)
        rec = comp.call_record("reader", self.chat.model)
        if comp.finish_reason == "length":
            rec["cap_hit"] = True
        return comp.text.strip(), rec


class OllamaJudgeLLM(BaseLLM):
    """The harness's `BaseLLM` over a local judge. LLMJudge calls `chat` with its own prompt and parses the JSON."""

    def __init__(self, chat=None):
        self.chat_backend = chat or chat_for(JUDGE_MODEL)
        self.calls = 0
        self.cap_hits = 0

    def chat(self, messages, *, temperature: float = 0.0, max_tokens: int = 4096, task: str = "generic") -> str:
        comp = self.chat_backend.complete(messages, max_tokens=max_tokens, think=False, temperature=temperature)
        self.calls += 1
        if comp.finish_reason == "length":
            self.cap_hits += 1
        return comp.text
