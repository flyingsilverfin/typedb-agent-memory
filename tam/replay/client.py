"""AML-faithful Add/Search client for memory-api-v1.1 (docs/SERVICE.md).

It does over HTTP what the Agent Memory Leaderboard platform does, as far as the platform documents it. Sources
(AML study, ~/research/aml-typedb-memory/a2-repo/NOTES.md §2 and §7):

* Add is retried on 408, 409, 425, 429, 500, 502, 503, 504 and 524, at most 32 attempts, "the same logical write
  keeps the same request_id and payload". Here every attempt sends the same bytes.
* Search is retried on 408, 425, 429, 500, 502, 503, 504; "Search 409 and other permanent 4xx responses fail
  without retry". The organisers' answer to GitHub issue #19 gives 6 attempts per round for Search.
* Backoff (issue #19): Add 10, 20, 40, then 60 s; Search 1.5, 3, 6, 12, 20 s.
* 429: "the platform honors a valid Retry-After value up to 60 seconds; when absent, it waits 60 seconds".
* Timeouts (issue #19): 1,800 s I/O, 10 s connect.
* "Even with HTTP 200, the stage fails if Add omits success=true or mis-echoes an ID, or if Search omits the data
  array or an item lacks id / content." A 200 that fails validation is final, never retried.

Assumed, because AML does not say (docs/REPLAY.md lists them): transport errors (connection refused or reset,
client timeout) are retried like a 5xx with the normal backoff; Retry-After is read only on 429 and values above
60 s are capped at 60 s; no jitter. `RetryPolicy.time_scale` multiplies every wait so tests can run the same
schedule in milliseconds.
"""
from __future__ import annotations

import asyncio
import email.utils
import json
import time
from dataclasses import dataclass, field
from datetime import timezone
from typing import Any, Callable, Optional

import httpx

ADD_RETRY_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 524})
SEARCH_RETRY_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})
AUTH_SCHEMES = ("bearer", "token", "x-api-key", "none")

# Statuses recorded for attempts that got no HTTP response.
TIMEOUT = "timeout"
CONNECT_ERROR = "connect_error"
TRANSPORT_ERROR = "transport_error"


def encode_json(obj: Any) -> bytes:
    """The bytes the client sends: compact UTF-8 JSON, non-ASCII kept as is (what httpx's json= sends)."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def auth_headers(scheme: str, token: Optional[str]) -> dict[str, str]:
    """Headers for one of AML's auth schemes (Token, Bearer or X-Api-Key)."""
    if not token or scheme == "none":
        return {}
    if scheme == "bearer":
        return {"Authorization": f"Bearer {token}"}
    if scheme == "token":
        return {"Authorization": f"Token {token}"}
    if scheme == "x-api-key":
        return {"X-Api-Key": token}
    raise ValueError(f"unknown auth scheme {scheme!r}; use one of {AUTH_SCHEMES}")


def parse_retry_after(value: Optional[str], now: Optional[float] = None) -> Optional[float]:
    """Seconds from a Retry-After header (delta-seconds or HTTP-date), or None when absent or invalid."""
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        seconds = float(value)
        return seconds if seconds >= 0 and seconds == seconds else None
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:  # "-0000" parses as naive; HTTP dates are UTC
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, when.timestamp() - (time.time() if now is None else now))


@dataclass(frozen=True)
class RetryPolicy:
    add_max_attempts: int = 32
    search_max_attempts: int = 6
    add_backoff: tuple[float, ...] = (10.0, 20.0, 40.0, 60.0)
    search_backoff: tuple[float, ...] = (1.5, 3.0, 6.0, 12.0, 20.0)
    retry_after_cap: float = 60.0
    retry_after_default: float = 60.0  # 429 without Retry-After
    time_scale: float = 1.0  # multiplies every wait (backoff and Retry-After); 0.01 for local tests
    retry_transport_errors: bool = True
    request_timeout: float = 1800.0
    connect_timeout: float = 10.0

    def wait_before_retry(self, endpoint: str, failed_attempt: int, status: Any, retry_after: Optional[str]) -> float:
        """Seconds to wait after attempt number `failed_attempt` (1-based) failed with `status`."""
        if status == 429:
            parsed = parse_retry_after(retry_after)
            base = min(parsed, self.retry_after_cap) if parsed is not None else self.retry_after_default
        else:
            schedule = self.add_backoff if endpoint == "add" else self.search_backoff
            base = schedule[min(failed_attempt, len(schedule)) - 1]
        return base * self.time_scale


@dataclass
class Attempt:
    status: Any  # int HTTP status, or TIMEOUT / CONNECT_ERROR / TRANSPORT_ERROR
    latency: float
    wait_after: float = 0.0


@dataclass
class CallResult:
    endpoint: str  # "add" | "search"
    key: str  # request_id for Add, a caller label for Search
    started: float  # wall clock at the first attempt
    latency: float = 0.0  # first attempt start to final outcome, retry waits included
    attempts: list[Attempt] = field(default_factory=list)
    ok: bool = False
    error: Optional[str] = None  # why it failed: retries_exhausted:<s>, http_<s>, contract:<...>, invalid_json
    body: Any = None  # parsed JSON of the final 200

    @property
    def n_attempts(self) -> int:
        return len(self.attempts)

    @property
    def final_status(self) -> Any:
        return self.attempts[-1].status if self.attempts else None

    def summary(self) -> dict:
        return {"endpoint": self.endpoint, "key": self.key, "started": round(self.started, 3),
                "latency_s": round(self.latency, 4), "attempts": self.n_attempts,
                "statuses": [a.status for a in self.attempts], "ok": self.ok, "error": self.error}


def validate_add_reply(body: Any, request: dict) -> Optional[str]:
    """AML's Add check on a 200: success must be true and every id echoed byte for byte."""
    if not isinstance(body, dict):
        return "reply is not a JSON object"
    if body.get("success") is not True:
        return f"success is {body.get('success')!r}, not true"
    for key in ("request_id", "user_id", "session_id"):
        if key not in body:
            return f"{key} missing from the reply"
        got, want = body[key], request[key]
        if not isinstance(got, str) or got.encode("utf-8", "surrogatepass") != want.encode("utf-8", "surrogatepass"):
            return f"{key} not echoed byte for byte: sent {want!r}, got {got!r}"[:300]
    return None


def validate_search_body(body: Any, top_k: int) -> Optional[str]:
    """AML's Search check on a 200: a `data` array of at most top_k items, each with non-empty id and content."""
    if not isinstance(body, dict) or not isinstance(body.get("data"), list):
        return "response must be an object with a 'data' array"
    data = body["data"]
    if len(data) > top_k:
        return f"{len(data)} items for top_k={top_k} (the platform fails, it does not truncate)"
    for item in data:
        if not isinstance(item, dict):
            return f"item is not an object: {str(item)[:120]}"
        if not isinstance(item.get("id"), str) or not item["id"]:
            return f"item without a non-empty string id: {str(item)[:120]}"
        content = item.get("content")
        if not ((isinstance(content, str) and content) or (isinstance(content, list) and content)):
            return f"item {item['id']!r} has empty or invalid content"
        score = item.get("score")
        if score is not None and (not isinstance(score, (int, float)) or isinstance(score, bool)):
            return f"item {item['id']!r} score is not a number"
        created = item.get("created_at")
        if created is not None and not isinstance(created, str):
            return f"item {item['id']!r} created_at is not a string"
    return None


class AMLClient:
    """Async client that plays the AML platform against any service implementing docs/SERVICE.md."""

    def __init__(self, base_url: str, *, auth_scheme: str = "bearer", token: Optional[str] = None,
                 policy: Optional[RetryPolicy] = None, max_connections: int = 512,
                 add_path: str = "/add", search_path: str = "/search", health_path: str = "/health"):
        self.base_url = base_url.rstrip("/")
        self.policy = policy or RetryPolicy()
        self.auth = auth_headers(auth_scheme, token)
        self.add_url = self.base_url + add_path
        self.search_url = self.base_url + search_path
        self.health_url = self.base_url + health_path
        self.timeout = httpx.Timeout(self.policy.request_timeout, connect=self.policy.connect_timeout, pool=None)
        self.http = httpx.AsyncClient(
            timeout=self.timeout,
            limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_connections),
        )

    async def aclose(self) -> None:
        await self.http.aclose()

    async def __aenter__(self) -> "AMLClient":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    # -------------------------------------------------------------------------------------------- AML calls
    async def add(self, payload: dict, *, body: Optional[bytes] = None,
                  first_attempt_timeout: Optional[float] = None) -> CallResult:
        """One logical Add: the same bytes on every attempt, AML's retry rules, echo validation on 200."""
        body = encode_json(payload) if body is None else body
        return await self._call(
            "add", self.add_url, body, str(payload.get("request_id")), ADD_RETRY_STATUSES,
            self.policy.add_max_attempts, lambda reply: validate_add_reply(reply, payload), first_attempt_timeout)

    async def search(self, payload: dict, *, body: Optional[bytes] = None, key: str = "") -> CallResult:
        """One Search round: AML's retry rules (6 attempts), body validation on 200."""
        body = encode_json(payload) if body is None else body
        top_k = payload.get("top_k") if isinstance(payload.get("top_k"), int) else 100
        return await self._call(
            "search", self.search_url, body, key or str(payload.get("user_id")), SEARCH_RETRY_STATUSES,
            self.policy.search_max_attempts, lambda reply: validate_search_body(reply, top_k), None)

    async def _call(self, endpoint: str, url: str, body: bytes, key: str, retry_statuses: frozenset,
                    max_attempts: int, validate: Callable[[Any], Optional[str]],
                    first_attempt_timeout: Optional[float]) -> CallResult:
        result = CallResult(endpoint=endpoint, key=key, started=time.time())
        t0 = time.perf_counter()
        headers = {"Content-Type": "application/json", **self.auth}
        for attempt_no in range(1, max_attempts + 1):
            timeout = (httpx.Timeout(first_attempt_timeout) if attempt_no == 1 and first_attempt_timeout
                       else self.timeout)
            a0 = time.perf_counter()
            response: Optional[httpx.Response] = None
            try:
                response = await self.http.post(url, content=body, headers=headers, timeout=timeout)
                status: Any = response.status_code
            except httpx.TimeoutException:
                status = TIMEOUT
            except httpx.ConnectError:
                status = CONNECT_ERROR
            except httpx.TransportError:
                status = TRANSPORT_ERROR
            attempt = Attempt(status=status, latency=time.perf_counter() - a0)
            result.attempts.append(attempt)

            if status == 200:
                try:
                    reply = response.json()
                except ValueError:
                    result.error = "contract:invalid_json"
                    break
                problem = validate(reply)
                if problem:
                    result.error = "contract:" + problem
                    break
                result.ok, result.body = True, reply
                break
            if isinstance(status, int) and 200 <= status < 300:
                result.error = f"contract:unexpected_status_{status}"  # 202 needs an approved status URL
                break
            retryable = status in retry_statuses if isinstance(status, int) else self.policy.retry_transport_errors
            if not retryable:
                result.error = f"http_{status}"
                break
            if attempt_no == max_attempts:
                result.error = f"retries_exhausted:{status}"
                break
            retry_after = response.headers.get("retry-after") if response is not None else None
            attempt.wait_after = self.policy.wait_before_retry(endpoint, attempt_no, status, retry_after)
            await asyncio.sleep(attempt.wait_after)
        result.latency = time.perf_counter() - t0
        return result

    # -------------------------------------------------------------------------------------------- other calls
    async def health(self, timeout: float = 10.0) -> Any:
        """Unauthenticated GET /health: the HTTP status, or a transport error label."""
        try:
            response = await self.http.get(self.health_url, timeout=timeout)
            return response.status_code
        except httpx.TimeoutException:
            return TIMEOUT
        except httpx.ConnectError:
            return CONNECT_ERROR
        except httpx.TransportError:
            return TRANSPORT_ERROR

    async def post_raw(self, path_or_url: str, body: Any, *, headers: Optional[dict] = None,
                       auth: bool = True, timeout: Optional[float] = None) -> httpx.Response:
        """One POST without retries. `body` may be bytes (sent as is), str, or JSON-serialisable."""
        url = path_or_url if path_or_url.startswith("http") else self.base_url + path_or_url
        if isinstance(body, bytes):
            content = body
        elif isinstance(body, str):
            content = body.encode("utf-8")
        else:
            content = encode_json(body)
        h = {"Content-Type": "application/json", **(self.auth if auth else {}), **(headers or {})}
        return await self.http.post(url, content=content, headers=h,
                                    timeout=self.timeout if timeout is None else httpx.Timeout(timeout))

    async def admin(self, path: str, payload: dict, *, deadline_s: float = 900.0) -> tuple[Any, Any]:
        """POST to an admin endpoint, retrying transport errors and 5xx/429 until `deadline_s` (restarts).

        Returns (status, parsed body or None). A 4xx is returned at once (admin disabled is 404/403).
        """
        t_end = time.monotonic() + deadline_s
        wait = 0.5
        while True:
            try:
                response = await self.post_raw(path, payload, timeout=120.0)
                status: Any = response.status_code
                if status < 500 and status != 429:
                    try:
                        return status, response.json()
                    except ValueError:
                        return status, None
            except httpx.TimeoutException:
                status = TIMEOUT
            except httpx.TransportError:
                status = TRANSPORT_ERROR
            if time.monotonic() + wait > t_end:
                return status, None
            await asyncio.sleep(wait)
            wait = min(wait * 2, 15.0)

    async def user_stats(self, user_id: str, *, deadline_s: float = 900.0) -> tuple[Any, Any]:
        return await self.admin("/admin/user_stats", {"user_id": user_id}, deadline_s=deadline_s)

    async def owners(self, ids: list[str], *, deadline_s: float = 900.0) -> tuple[Any, Any]:
        return await self.admin("/admin/owner", {"ids": ids}, deadline_s=deadline_s)
