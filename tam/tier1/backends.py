"""Chat backends for the Tier 1 reader and judge, and the on-disk cache that makes reruns free.

Two APIs:

* `OllamaNative`: Ollama's `/api/chat`. Needed for `think: false` (AML's judge is Qwen3-14B with thinking off;
  the OpenAI-compatible `/v1` endpoint has no portable switch for it), and it reports done_reason, the model's
  own prompt token count and per-phase durations. `truncate: false` asks Ollama to fail instead of silently
  dropping the start of an over-long prompt (which would drop AML's instructions).
* `OpenAICompat`: any OpenAI-compatible `/chat/completions` endpoint: the paid reader (gpt-4o-mini) or judge
  (SiliconFlow Qwen/Qwen3-14B) later, or Ollama's `/v1`. It uses `tam.models._post`, the same retrying HTTP helper
  as `tam.models.ChatModel`; ChatModel itself cannot send `response_format: json_object` (AML's BEAM judge) and
  drops `finish_reason`, so it is not used directly.

`CachedChat` wraps a backend: every call is keyed by sha256 of (api, model, model digest, messages, parameters)
and stored in sqlite before it is returned, so a rerun, a resumed run, or a second arm that produces the same
prompt costs nothing. Errors are never cached. A shared semaphore caps calls in flight to the model server.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

from tam import config
from tam.models import ModelError, _post


@dataclass
class Completion:
    text: str
    prompt_tokens: int = 0          # the model's own count (Qwen tokenizer for Ollama), not o200k
    completion_tokens: int = 0
    seconds: float = 0.0            # wall clock of the original call, including queueing at the server
    finish_reason: str | None = None
    meta: dict = field(default_factory=dict)
    cached: bool = False

    def call_record(self, kind: str, model: str) -> dict:
        d = {"kind": kind, "model": model, "seconds": round(self.seconds, 3), "prompt_tokens": self.prompt_tokens,
             "completion_tokens": self.completion_tokens, "finish_reason": self.finish_reason,
             "cached": self.cached}
        if self.meta:
            d["meta"] = self.meta
        return d


class ModelNotAvailable(ModelError):
    pass


# Ollama with truncate=false: 'request (49014 tokens) exceeds the available context size (32768 tokens), ...'
_OVERFLOW_RE = re.compile(r"request \((\d+) tokens\) exceeds the available context size \((\d+) tokens\)")


def ollama_root(base_url: str) -> str:
    """http://host:11434/v1 -> http://host:11434"""
    return base_url.rstrip("/").removesuffix("/v1")


def ollama_tags(base_url: str = config.MODEL_URL, timeout: float = 15.0) -> dict[str, str]:
    """Installed models -> digest, from GET /api/tags."""
    with urllib.request.urlopen(ollama_root(base_url) + "/api/tags", timeout=timeout) as resp:
        data = json.loads(resp.read().decode())
    return {m["name"]: m.get("digest", "") for m in data.get("models", [])}


def full_tag(model: str) -> str:
    return model if ":" in model else model + ":latest"


class OllamaNative:
    api = "ollama-native"

    def __init__(self, model: str, base_url: str = config.MODEL_URL, timeout: float = 1800.0, attempts: int = 4,
                 num_ctx: int | None = None):
        self.model = model
        self.root = ollama_root(base_url)
        self.timeout = timeout
        self.attempts = attempts
        self.num_ctx = num_ctx  # None: the server's OLLAMA_CONTEXT_LENGTH (changing it reloads the model)
        self._digest: str | None = None

    def digest(self) -> str:
        if self._digest is None:
            try:
                tags = ollama_tags(self.root)
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                raise ModelError(f"cannot reach Ollama at {self.root}: {e!r}") from None
            d = tags.get(full_tag(self.model))
            if d is None:
                raise ModelNotAvailable(f"model {self.model!r} is not installed on {self.root}; "
                                        f"on the Mac run: ollama pull {self.model}")
            self._digest = d
        return self._digest

    def identity(self) -> dict:
        return {"api": self.api, "model": self.model, "digest": self.digest()}

    def request(self, messages: list[dict], *, max_tokens: int | None, json_mode: bool, think: bool | None,
                temperature: float) -> Completion:
        options: dict = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        if self.num_ctx:
            options["num_ctx"] = self.num_ctx
        body: dict = {"model": self.model, "messages": messages, "stream": False, "options": options,
                      "truncate": False}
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
            # Returned as an outcome (not raised) so the reader can shrink the prompt; never cached.
            return Completion(text="", seconds=time.time() - t0, finish_reason="context_overflow",
                              meta={"model_prompt_tokens": int(m.group(1)), "ctx": int(m.group(2)),
                                    "error": str(e)[-200:]})
        wall = time.time() - t0
        msg = resp.get("message") or {}
        ns = 1e9
        meta = {"total_s": round(resp.get("total_duration", 0) / ns, 3),
                "load_s": round(resp.get("load_duration", 0) / ns, 3),
                "prompt_eval_s": round(resp.get("prompt_eval_duration", 0) / ns, 3),
                "eval_s": round(resp.get("eval_duration", 0) / ns, 3)}
        if resp.get("prompt_eval_cached_count") is not None:
            meta["prompt_cached_tokens"] = resp["prompt_eval_cached_count"]
        if msg.get("thinking"):
            meta["thinking_chars"] = len(msg["thinking"])
        return Completion(text=msg.get("content") or "", prompt_tokens=int(resp.get("prompt_eval_count", 0)),
                          completion_tokens=int(resp.get("eval_count", 0)), seconds=wall,
                          finish_reason=resp.get("done_reason"), meta=meta)


class OpenAICompat:
    api = "openai"

    def __init__(self, model: str, base_url: str = config.MODEL_URL, api_key: str = config.MODEL_API_KEY,
                 timeout: float = 1800.0, attempts: int = 6, send_enable_thinking: bool | None = None):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.attempts = attempts
        # AML sends enable_thinking=false only to SiliconFlow's Qwen/Qwen3-14B (data/beam/pipeline.py:259-263).
        if send_enable_thinking is None:
            send_enable_thinking = (self.base_url == "https://api.siliconflow.cn/v1" and model == "Qwen/Qwen3-14B")
        self.send_enable_thinking = send_enable_thinking

    def identity(self) -> dict:
        return {"api": self.api, "model": self.model, "base_url": self.base_url}

    def request(self, messages: list[dict], *, max_tokens: int | None, json_mode: bool, think: bool | None,
                temperature: float) -> Completion:
        body: dict = {"model": self.model, "messages": messages, "temperature": temperature}
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.send_enable_thinking and think is not None:
            body["enable_thinking"] = think
        t0 = time.time()
        resp = _post(self.base_url + "/chat/completions", body, self.api_key, self.timeout, self.attempts)
        usage = resp.get("usage") or {}
        choice = resp["choices"][0]
        return Completion(text=(choice.get("message") or {}).get("content") or "",
                          prompt_tokens=int(usage.get("prompt_tokens", 0)),
                          completion_tokens=int(usage.get("completion_tokens", 0)), seconds=time.time() - t0,
                          finish_reason=choice.get("finish_reason"))


def make_backend(api: str, model: str, base_url: str | None = None, api_key: str | None = None, **kw):
    if api == "ollama":
        return OllamaNative(model, base_url or config.MODEL_URL, **kw)
    if api == "openai":
        return OpenAICompat(model, base_url or config.MODEL_URL,
                            config.MODEL_API_KEY if api_key is None else api_key, **kw)
    raise ValueError(f"unknown api {api!r} (ollama | openai)")


class CallCache:
    """sqlite: key -> the Completion of a successful call. Safe across threads of one process."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._db = sqlite3.connect(str(path), check_same_thread=False, timeout=60)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS calls (k TEXT PRIMARY KEY, request TEXT NOT NULL, "
                         "response TEXT NOT NULL, created REAL NOT NULL)")
        self._lock = threading.Lock()

    @staticmethod
    def key(identity: dict, messages: list[dict], params: dict) -> str:
        blob = json.dumps({"identity": identity, "messages": messages, "params": params}, sort_keys=True,
                          ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Completion | None:
        with self._lock:
            row = self._db.execute("SELECT response FROM calls WHERE k = ?", (key,)).fetchone()
        if row is None:
            return None
        d = json.loads(row[0])
        d["cached"] = True
        return Completion(**d)

    def put(self, key: str, request: dict, completion: Completion) -> None:
        d = asdict(completion)
        d.pop("cached", None)
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO calls (k, request, response, created) VALUES (?, ?, ?, ?)",
                             (key, json.dumps(request, ensure_ascii=False), json.dumps(d, ensure_ascii=False),
                              time.time()))
            self._db.commit()

    def __len__(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM calls").fetchone()[0]


class CachedChat:
    """A backend plus the cache plus an in-flight limit. `complete` is what the reader and judge call."""

    def __init__(self, backend, cache: CallCache | None = None, inflight: threading.Semaphore | None = None):
        self.backend = backend
        self.cache = cache
        self.inflight = inflight
        self._identity: dict | None = None
        self._lock = threading.Lock()
        self.stats = {"calls": 0, "cache_hits": 0}

    @property
    def model(self) -> str:
        return self.backend.model

    def identity(self) -> dict:
        if self._identity is None:
            self._identity = self.backend.identity()
        return self._identity

    def complete(self, messages: list[dict], *, max_tokens: int | None = None, json_mode: bool = False,
                 think: bool | None = None, temperature: float = 0.0) -> Completion:
        params = {"temperature": temperature, "max_tokens": max_tokens, "json_mode": json_mode, "think": think}
        key = CallCache.key(self.identity(), messages, params) if self.cache is not None else None
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                with self._lock:
                    self.stats["calls"] += 1
                    self.stats["cache_hits"] += 1
                return hit
        if self.inflight:
            with self.inflight:
                comp = self.backend.request(messages, max_tokens=max_tokens, json_mode=json_mode, think=think,
                                            temperature=temperature)
        else:
            comp = self.backend.request(messages, max_tokens=max_tokens, json_mode=json_mode, think=think,
                                        temperature=temperature)
        if self.cache is not None and comp.finish_reason != "context_overflow":
            # An overflow depends on the server's context size, which is not in the key; Ollama rejects before
            # prefill, so asking again is cheap.
            self.cache.put(key, {"identity": self.identity(), "params": params}, comp)
        with self._lock:
            self.stats["calls"] += 1
        return comp
