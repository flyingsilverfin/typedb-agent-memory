"""Model clients over any OpenAI-compatible endpoint.

Stage 0 to 3 point at Ollama on the Mac (http://host.docker.internal:11434/v1). Stage 4 points the same code at
the paid API by changing TAM_MODEL_URL, TAM_MODEL_API_KEY and the model names. Nothing else changes.

Embeddings are cached on disk by (model, dimensions, text) so a dataset is embedded once per model.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tam import config, spend

# Qwen3-Embedding is asymmetric: queries carry a one-line task instruction, documents carry none.
# text-embedding-v4 (the hosted member of the same family) takes the same convention.
DEFAULT_QUERY_TASK = "Given a question about a past conversation, retrieve the conversation messages that answer it"

RETRY_STATUSES = {408, 409, 425, 429, 500, 502, 503, 504}


class ModelError(RuntimeError):
    pass


def _post(url: str, body: dict, api_key: str, timeout: float, attempts: int = 6) -> dict:
    paid = spend.is_paid(url)
    if paid:
        spend.check(str(body.get("model", "")))  # raises SpendCapReached at the cap
    resp = _post_raw(url, body, api_key, timeout, attempts)
    if paid:
        spend.record(url, body, resp)
    return resp


def _post_raw(url: str, body: dict, api_key: str, timeout: float, attempts: int = 6) -> dict:
    data = json.dumps(body).encode()
    delay = 2.0
    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(url, data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        if api_key:
            req.add_header("Authorization", "Bearer " + api_key)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")[:500]
            if e.code not in RETRY_STATUSES or attempt == attempts:
                raise ModelError(f"HTTP {e.code} from {url}: {text}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == attempts:
                raise ModelError(f"cannot reach {url}: {e!r}") from None
        time.sleep(delay)
        delay = min(delay * 2, 60.0)
    raise AssertionError("unreachable")


class EmbeddingCache:
    """sqlite cache: key = sha256(model, dims, text) -> float32 blob. Safe across threads in one process."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS emb (k BLOB PRIMARY KEY, v BLOB NOT NULL)")
        self._lock = threading.Lock()

    @staticmethod
    def key(model: str, dims: int, text: str) -> bytes:
        return hashlib.sha256(f"{model}\x00{dims}\x00{text}".encode()).digest()

    def get_many(self, keys: list[bytes]) -> dict[bytes, np.ndarray]:
        out: dict[bytes, np.ndarray] = {}
        with self._lock:
            for i in range(0, len(keys), 500):
                part = keys[i:i + 500]
                q = "SELECT k, v FROM emb WHERE k IN (%s)" % ",".join("?" * len(part))
                for k, v in self._db.execute(q, part):
                    out[k] = np.frombuffer(v, dtype=np.float32)
        return out

    def put_many(self, items: list[tuple[bytes, np.ndarray]]) -> None:
        with self._lock:
            self._db.executemany("INSERT OR REPLACE INTO emb (k, v) VALUES (?, ?)",
                                 [(k, v.astype(np.float32).tobytes()) for k, v in items])
            self._db.commit()


@dataclass
class Embedder:
    model: str = config.EMBED_MODEL
    dims: int = config.EMBED_DIM
    base_url: str = config.MODEL_URL
    api_key: str = config.MODEL_API_KEY
    batch_size: int = 64
    send_dimensions: bool = False  # True for providers that take a `dimensions` parameter (text-embedding-v4)
    query_task: str = DEFAULT_QUERY_TASK
    timeout: float = 600.0
    cache_path: Path | None = field(default_factory=lambda: config.CACHE_DIR / "embeddings.sqlite")

    def __post_init__(self):
        self._cache = EmbeddingCache(self.cache_path) if self.cache_path else None

    def _call(self, texts: list[str]) -> np.ndarray:
        body: dict = {"model": self.model, "input": texts}
        if self.send_dimensions:
            body["dimensions"] = self.dims
        resp = _post(self.base_url.rstrip("/") + "/embeddings", body, self.api_key, self.timeout)
        rows = sorted(resp["data"], key=lambda d: d["index"])
        arr = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
        if arr.shape != (len(texts), self.dims):
            raise ModelError(f"expected {(len(texts), self.dims)} embeddings, got {arr.shape}")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-12)

    def embed(self, texts: list[str], progress: bool = False) -> np.ndarray:
        """Embed texts as documents. Returns (n, dims) float32, L2-normalised, in input order."""
        if not texts:
            return np.zeros((0, self.dims), dtype=np.float32)
        out = np.zeros((len(texts), self.dims), dtype=np.float32)
        todo = list(range(len(texts)))
        keys = None
        if self._cache:
            keys = [EmbeddingCache.key(self.model, self.dims, t) for t in texts]
            hit = self._cache.get_many(list(set(keys)))
            todo = []
            for i, k in enumerate(keys):
                if k in hit:
                    out[i] = hit[k]
                else:
                    todo.append(i)
        # Deduplicate identical texts inside this call.
        uniq: dict[str, list[int]] = {}
        for i in todo:
            uniq.setdefault(texts[i], []).append(i)
        items = list(uniq.items())
        t0, done = time.time(), 0
        for b in range(0, len(items), self.batch_size):
            batch = items[b:b + self.batch_size]
            vecs = self._call([t for t, _ in batch])
            puts = []
            for (t, idxs), v in zip(batch, vecs):
                for i in idxs:
                    out[i] = v
                if self._cache:
                    puts.append((keys[idxs[0]], v))
            if puts:
                self._cache.put_many(puts)
            done += len(batch)
            if progress and (b // self.batch_size) % 20 == 0:
                rate = done / max(time.time() - t0, 1e-6)
                print(f"  embedded {done}/{len(items)} new texts ({rate:.0f}/s)", flush=True)
        return out

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        """Embed questions with the model's query instruction."""
        return self.embed([f"Instruct: {self.query_task}\nQuery:{q}" for q in queries])


@dataclass
class ChatResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float


@dataclass
class ChatModel:
    model: str = config.CHAT_MODEL
    base_url: str = config.MODEL_URL
    api_key: str = config.MODEL_API_KEY
    timeout: float = 1800.0

    def chat(self, messages: list[dict], temperature: float = 0.0, max_tokens: int | None = None,
             json_schema: dict | None = None, schema_name: str = "output") -> ChatResult:
        body: dict = {"model": self.model, "messages": messages, "temperature": temperature}
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if json_schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": schema_name, "schema": json_schema, "strict": True}}
        t0 = time.time()
        resp = _post(self.base_url.rstrip("/") + "/chat/completions", body, self.api_key, self.timeout)
        usage = resp.get("usage") or {}
        return ChatResult(text=resp["choices"][0]["message"]["content"] or "",
                          prompt_tokens=int(usage.get("prompt_tokens", 0)),
                          completion_tokens=int(usage.get("completion_tokens", 0)),
                          seconds=time.time() - t0)

    def chat_json(self, messages: list[dict], json_schema: dict, **kw) -> tuple[dict, ChatResult]:
        res = self.chat(messages, json_schema=json_schema, **kw)
        try:
            return json.loads(res.text), res
        except json.JSONDecodeError as e:
            raise ModelError(f"model returned invalid JSON: {e}: {res.text[:300]!r}") from None


_HASH_TOKEN_RE = None


class HashEmbedder:
    """Deterministic, model-free 1024-d unit vectors for tests and load runs (no network, no GPU).

    v = normalise(0.85 * normalise(bag of words) + 0.15 * normalise(text noise)), where the bag of words is a
    signed feature-hashing of lower-cased word tokens (sublinear tf, 4 slots per token) and the noise is seeded by
    sha256 of the exact text. Identical texts give bit-identical vectors (like a real embedder with a cache), texts
    that share words are similar, and different texts with the same words still differ slightly. Same interface as
    Embedder: embed(texts) and embed_queries(queries); queries carry no instruction prefix.
    """

    SLOTS_PER_TOKEN = 4

    def __init__(self, dims: int = config.EMBED_DIM, bow_weight: float = 0.85):
        self.dims = dims
        self.model = "hash-bow-v1"
        self.bow_weight = bow_weight
        self._token_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._lock = threading.Lock()

    def _token_slots(self, tok: str) -> tuple[np.ndarray, np.ndarray]:
        hit = self._token_cache.get(tok)
        if hit is not None:
            return hit
        d = hashlib.blake2b(tok.encode("utf-8"), digest_size=4 * self.SLOTS_PER_TOKEN).digest()
        raw = np.frombuffer(d, dtype="<u4")
        idx = (raw % self.dims).astype(np.int64)
        sign = np.where((raw >> 31) & 1, -1.0, 1.0)
        out = (idx, sign)
        with self._lock:
            if len(self._token_cache) > 100_000:
                self._token_cache.clear()
            self._token_cache[tok] = out
        return out

    def _one(self, text: str) -> np.ndarray:
        global _HASH_TOKEN_RE
        if _HASH_TOKEN_RE is None:
            import re
            _HASH_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
        counts: dict[str, int] = {}
        for tok in _HASH_TOKEN_RE.findall(text.lower()):
            counts[tok] = counts.get(tok, 0) + 1
        bow = np.zeros(self.dims, dtype=np.float64)
        for tok, n in counts.items():
            idx, sign = self._token_slots(tok)
            np.add.at(bow, idx, sign * (1.0 + np.log(n)))
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()[:8], "little")
        noise = np.random.default_rng(seed).standard_normal(self.dims)
        noise /= np.linalg.norm(noise)
        nb = np.linalg.norm(bow)
        v = (self.bow_weight * bow / nb if nb > 0 else 0.0) + (1.0 - self.bow_weight) * noise
        v = v / np.linalg.norm(v)
        return v.astype(np.float32)

    def embed(self, texts: list[str], progress: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dims), dtype=np.float32)
        return np.stack([self._one(t) for t in texts])

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        return self.embed(queries)
