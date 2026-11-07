"""HTTP client for the memory service (docs/SERVICE.md): AML-style Add and Search, plus the admin audit."""
from __future__ import annotations

import time
from typing import Optional

import httpx

RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504, 524}   # AML's retry set for Add (Search: the same minus 409/524)


class ServiceError(RuntimeError):
    pass


class ServiceClient:
    def __init__(self, url: str, token: Optional[str] = None, timeout: float = 1800.0, tries: int = 20):
        self.url = url.rstrip("/")
        self.tries = tries
        headers = {"Authorization": "Bearer " + token} if token else {}
        self.http = httpx.Client(base_url=self.url, headers=headers, timeout=timeout)
        self.requests = 0

    def close(self) -> None:
        self.http.close()

    def _post(self, path: str, body: dict) -> dict:
        delay = 0.5
        last = ""
        for _ in range(self.tries):
            try:
                r = self.http.post(path, json=body)
            except httpx.HTTPError as e:
                last = repr(e)
                r = None
            if r is not None:
                self.requests += 1
                if r.status_code == 200:
                    return r.json()
                last = "HTTP %d: %s" % (r.status_code, r.text[:200])
                if r.status_code not in RETRY_STATUS:     # 400 and 409 are bugs of the caller, never retried
                    raise ServiceError("%s -> %s" % (path, last))
            time.sleep(delay)
            delay = min(delay * 2, 10.0)
        raise ServiceError("%s failed after %d tries (%s)" % (path, self.tries, last))

    def health(self) -> bool:
        try:
            return self.http.get("/health", timeout=5).status_code == 200
        except httpx.HTTPError:
            return False

    def add(self, request_id: str, user_id: str, session_id: str, messages: list[dict]) -> dict:
        """POST /add. A retry carries the same request_id and payload, so it is a replay, never a second write."""
        return self._post("/add", {"request_id": request_id, "user_id": user_id, "session_id": session_id,
                                   "messages": messages})

    def search(self, query: str, user_id: str, top_k: int) -> list[dict]:
        return self._post("/search", {"query": query, "user_id": user_id, "top_k": top_k})["data"]

    def admin(self, path: str, body: Optional[dict] = None) -> dict:
        if body is None:
            r = self.http.get(path)
            if r.status_code != 200:
                raise ServiceError("%s -> HTTP %d: %s" % (path, r.status_code, r.text[:200]))
            return r.json()
        return self._post(path, body)
