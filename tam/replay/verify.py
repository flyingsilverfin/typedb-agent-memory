"""Expected per-user state, computed the way docs/SERVICE.md defines `/admin/user_stats`.

`content_digest` is "sha256 over the sorted list of hex sha256 digests of every stored message's verbatim
content (one digest per stored message, duplicates included)". SERVICE.md does not pin how the list is
serialised before hashing, so the comparison accepts any of the serialisations in `DIGEST_FORMS` and reports
which one the service used; each of them changes when a message is lost, duplicated or altered. The primary
form (what the mock service and `content_digest()` return) is the plain concatenation of the sorted hex digests.

`distinct_messages` is not defined further either: it is accepted when it equals the number of stored messages
(distinct logical messages) or the number of distinct contents. `messages`, `add_requests`, `sessions` and the
digest are checked exactly.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Iterable, Optional

DIGEST_FORMS = {
    "concat": lambda hexes: "".join(hexes),
    "newline": lambda hexes: "\n".join(hexes),
    "json": lambda hexes: json.dumps(hexes),
    "json_compact": lambda hexes: json.dumps(hexes, separators=(",", ":")),
}
PRIMARY_FORM = "concat"


def message_digest(content: str) -> bytes:
    """Raw sha256 of one message's verbatim content (UTF-8)."""
    return hashlib.sha256(content.encode("utf-8", "surrogatepass")).digest()


def digest_forms(raw_digests: Iterable[bytes]) -> dict[str, str]:
    hexes = sorted(d.hex() for d in raw_digests)
    return {name: hashlib.sha256(form(hexes).encode("utf-8")).hexdigest() for name, form in DIGEST_FORMS.items()}


def content_digest(contents: Iterable[str]) -> str:
    """The primary content_digest of a list of message contents (what the mock service returns)."""
    return digest_forms(message_digest(c) for c in contents)[PRIMARY_FORM]


@dataclass
class Expected:
    messages: int = 0
    add_requests: int = 0
    sessions: int = 0
    distinct_contents: int = 0
    digests: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"messages": self.messages, "add_requests": self.add_requests, "sessions": self.sessions,
                "content_digest": self.digests.get(PRIMARY_FORM)}


def split_digests(blob: bytes) -> list[bytes]:
    return [blob[i:i + 32] for i in range(0, len(blob), 32)]


def expected_from(adds: Iterable[tuple[str, bytes]]) -> Expected:
    """Expected stats from acknowledged Adds given as (session_id sent, concatenated 32-byte message digests)."""
    raw: list[bytes] = []
    sessions: set[str] = set()
    n_adds = 0
    for session_id, blob in adds:
        n_adds += 1
        sessions.add(session_id)
        raw.extend(split_digests(blob))
    return Expected(messages=len(raw), add_requests=n_adds, sessions=len(sessions),
                    distinct_contents=len(set(raw)), digests=digest_forms(raw))


def compare(expected: Expected, got: Any) -> tuple[bool, list[str], Optional[str]]:
    """(ok, problems, digest form matched). `got` is the user_stats body (None or {} for an unknown user)."""
    if not isinstance(got, dict):
        got = {}
    problems: list[str] = []
    n = got.get("messages", 0) or 0
    if n != expected.messages:
        problems.append(f"messages {n} != expected {expected.messages}")
    distinct = got.get("distinct_messages", n)
    if distinct not in (expected.messages, expected.distinct_contents):
        problems.append(f"distinct_messages {distinct} != expected {expected.messages} "
                        f"(or {expected.distinct_contents} distinct contents)")
    if (got.get("add_requests", 0) or 0) != expected.add_requests:
        problems.append(f"add_requests {got.get('add_requests')} != expected {expected.add_requests}")
    if "sessions" in got and (got.get("sessions") or 0) != expected.sessions:
        problems.append(f"sessions {got.get('sessions')} != expected {expected.sessions}")
    form = None
    digest = got.get("content_digest")
    if expected.messages == 0 and not got:
        form = "empty"
    else:
        for name, value in expected.digests.items():
            if isinstance(digest, str) and digest.lower() == value:
                form = name
                break
        if form is None:
            problems.append("content_digest differs from every accepted serialisation")
    return not problems, problems, form


def classify(expected: Expected, got: Any) -> str:
    """lost / duplicated / altered / counts, for a mismatch report."""
    n = (got or {}).get("messages", 0) if isinstance(got, dict) else 0
    if n < expected.messages:
        return "lost"
    if n > expected.messages:
        return "duplicated"
    return "altered" if (got or {}).get("add_requests") == expected.add_requests else "counts"


def match_with_indeterminate(acked: list[tuple[str, bytes]], indeterminate: list[tuple[str, bytes]], got: Any,
                             max_indeterminate: int = 8) -> Optional[int]:
    """Smallest number of unacknowledged Adds whose inclusion explains `got`, or None.

    An Add that failed or was cancelled at shutdown may or may not have been persisted; either state is fine as
    long as it is stored once or not at all.
    """
    if not indeterminate or len(indeterminate) > max_indeterminate:
        return None
    for k in range(1, len(indeterminate) + 1):
        for subset in combinations(indeterminate, k):
            ok, _, _ = compare(expected_from(list(acked) + list(subset)), got)
            if ok:
                return k
    return None
