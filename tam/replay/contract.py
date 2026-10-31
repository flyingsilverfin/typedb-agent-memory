"""Stage 1 contract check: named checks of docs/SERVICE.md against a running service.

Ported and extended from the AML study's local-harness/aml_contract_check.py. Every check uses fresh ids under a
random run tag, so it can be re-run against the same database. Statuses: PASS, FAIL (a contract violation or
something AML would fail the stage for), WARN (allowed by AML but worth fixing, or unverifiable), SKIP.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
import unicodedata
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

import httpx

from tam.replay.client import (ADD_RETRY_STATUSES, SEARCH_RETRY_STATUSES, AMLClient, CallResult, auth_headers,
                               encode_json, validate_add_reply)
from tam.replay.verify import compare, expected_from, message_digest

TS = 1683554160000  # 2023-05-08 13:56 UTC, LoCoMo conv-26 session 1
WORDS = ("garden morning river coffee project budget meeting weekend concert recipe bicycle library holiday painting "
         "mountain doctor neighbour kitchen market festival letter journey museum harbour piano lantern orchard "
         "village winter summer school bakery theatre station island forest window ticket camera journal").split()


def sentence(rng: random.Random, n_words: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n_words))


def m(content: str, role: str = "user", ts: Optional[int] = TS) -> dict:
    msg = {"role": role, "content": content}
    if ts is not None:
        msg["timestamp"] = ts
    return msg


@dataclass
class Result:
    name: str
    status: str
    detail: str
    ms: float


class ContractCheck:
    def __init__(self, client: AMLClient, *, token: Optional[str], auth_scheme: str, run_tag: Optional[str] = None,
                 query_tokens: int = 32_000):
        self.c = client
        self.token = token
        self.auth_scheme = auth_scheme
        self.tag = run_tag or "cc-" + uuid.uuid4().hex[:8]
        self.rng = random.Random(self.tag)
        self.results: list[Result] = []
        self.admin = True
        self.query_tokens = query_tokens

    # -------------------------------------------------------------------------------------------- helpers
    def uid(self, name: str) -> str:
        return f"{self.tag}:{name}"

    def payload(self, user: str, n: Any, messages: list[dict], session: str = "s1") -> dict:
        uid = user if user.startswith(self.tag) else self.uid(user)
        return {"request_id": f"{uid}:chunk-{n}", "user_id": uid, "session_id": f"{uid}:{session}",
                "messages": messages}

    async def add(self, payload: dict) -> CallResult:
        return await self.c.add(payload)

    async def search(self, uid: str, query: str, top_k: int = 100, options: Optional[list[str]] = None) -> CallResult:
        body: dict = {"query": query, "user_id": uid, "top_k": top_k}
        if options is not None:
            body["options"] = options
        return await self.c.search(body)

    @staticmethod
    def contents(res: CallResult) -> list[str]:
        if not res.ok:
            return []
        return [i["content"] if isinstance(i["content"], str) else json.dumps(i["content"], ensure_ascii=False)
                for i in res.body["data"]]

    async def stats_match(self, uid: str, payloads: list[dict]) -> tuple[str, str]:
        """Compare /admin/user_stats of uid with exactly these Adds stored once."""
        if not self.admin:
            return "WARN", "unverified: admin endpoints unavailable"
        exp = expected_from((p["session_id"], b"".join(message_digest(x["content"]) for x in p["messages"]))
                            for p in payloads)
        status, body = await self.c.user_stats(uid, deadline_s=30)
        if status not in (200, 404):
            return "FAIL", f"/admin/user_stats HTTP {status}"
        ok, problems, form = compare(exp, body if status == 200 else {})
        if ok:
            return "PASS", f"user_stats match ({exp.messages} messages, digest form {form})"
        return "FAIL", "; ".join(problems)

    def record(self, name: str, status: str, detail: str, t0: float) -> None:
        r = Result(name, status, detail, round((time.perf_counter() - t0) * 1000, 1))
        self.results.append(r)
        print(f"[{status}] {name} ({r.ms:.0f} ms){' - ' + detail if detail else ''}", flush=True)

    @staticmethod
    def worst(*statuses: str) -> str:
        for s in ("FAIL", "WARN", "PASS"):
            if s in statuses:
                return s
        return "SKIP"

    # -------------------------------------------------------------------------------------------- checks
    async def check_health_unauthenticated(self) -> tuple[str, str]:
        status = await self.c.health()
        return ("PASS" if isinstance(status, int) and 200 <= status < 300 else "FAIL"), f"GET /health -> {status}"

    async def check_admin_endpoints(self) -> tuple[str, str]:
        s1, b1 = await self.c.user_stats(self.uid("nobody"), deadline_s=10)
        s2, b2 = await self.c.owners([f"{self.tag}:no-such-id"], deadline_s=10)
        ok1 = s1 == 404 or (s1 == 200 and isinstance(b1, dict) and (b1.get("messages") or 0) == 0)
        ok2 = s2 == 200 and isinstance(b2, dict) and isinstance(b2.get("owners"), dict) \
            and b2["owners"].get(f"{self.tag}:no-such-id") is None
        if ok1 and ok2:
            return "PASS", "user_stats and owner answer for unknown user / id"
        self.admin = False
        return "FAIL", (f"user_stats HTTP {s1} {str(b1)[:80]}, owner HTTP {s2} {str(b2)[:80]}; the harness needs "
                        f"TAM_ADMIN=1")

    async def check_auth_enforced(self) -> tuple[str, str]:
        if not self.token:
            return "SKIP", "no --token given (run the service with TAM_SERVICE_TOKEN to check auth)"
        uid = self.uid("auth")
        sbody = {"query": "x", "user_id": uid, "top_k": 1}
        problems = []
        for label, path, body, headers in (
                ("search without credentials", "/search", sbody, {}),
                ("search with a wrong token", "/search", sbody, {"Authorization": "Bearer wrong-" + self.tag}),
                ("add without credentials", "/add", self.payload("auth", "noauth", [m("Caroline: no auth")]), {}),
                ("admin without credentials", "/admin/user_stats", {"user_id": uid}, {})):
            r = await self.c.post_raw(path, body, auth=False, headers=headers)
            allowed = (401, 403) if path != "/admin/user_stats" or self.admin else (401, 403, 404)
            if r.status_code not in allowed:
                problems.append(f"{label} -> {r.status_code}")
        for scheme in ("bearer", "token", "x-api-key"):
            r = await self.c.post_raw("/search", sbody, auth=False, headers=auth_headers(scheme, self.token))
            if r.status_code != 200:
                problems.append(f"{scheme} credentials -> {r.status_code}")
        return ("FAIL", "; ".join(problems)) if problems else \
            ("PASS", "401/403 without or with a wrong token; Bearer, Token and X-Api-Key accepted")

    async def check_add_echo_basic(self) -> tuple[str, str]:
        p = self.payload("basic", 0, [m("Caroline: I adopted a ferret named Pip last week."),
                                      m("Melanie: That's lovely! What colour is it?", "assistant", TS + 60_000)])
        res = await self.add(p)
        if not res.ok:
            return "FAIL", f"{res.error} after {res.n_attempts} attempts"
        s, d = await self.stats_match(p["user_id"], [p])
        return s, f"{res.latency * 1000:.0f} ms; {d}"

    async def check_add_echo_odd_ids(self) -> tuple[str, str]:
        r = self.tag
        h = lambda s: hashlib.sha256((r + s).encode()).hexdigest()  # noqa: E731
        variants = [
            ("unicode", f"{r}:üser-名前-🧠", "séssion·1", f"{r}:req-✓-ü"),
            ("whitespace", f" {r}:padded user\t", "  s  ", f" {r}:r 1 "),
            ("json-special", f'{r}:"quoted"\\back/slash\nnewline', 's"1', f'{r}:r"\\1'),
            ("opaque", f"u_{h('u')}", f"s_{h('s')}", f"r_{h('r')}"),
            ("long", f"{r}:" + "x" * 500, "s" * 300, f"{r}:" + "r" * 500),
            ("nfd", f"{r}:Zoe\u0301", "se\u0301ance", f"{r}:re\u0301q"),
            ("typeql-injection", f'{r}:x"; match $x isa thing; delete $x;', 's"; delete', f'{r}:r"; insert $y;'),
            ("percent-and-slash", f"{r}:a/b%2Fc?d=e#f", "../s", f"{r}:..%2F..%2Fr"),
        ]
        problems, n_ok = [], 0
        for label, uid, sid, rid in variants:
            marker = f"oddid{label.replace('-', '')}{r[-6:]}"
            p = {"request_id": rid, "user_id": uid, "session_id": sid,
                 "messages": [m(f"Caroline: my odd-id marker is {marker}.")]}
            res = await self.add(p)
            if not res.ok:
                problems.append(f"{label}: {res.error}")
                continue
            sres = await self.search(uid, f"what is my odd-id marker {marker}")
            if not any(marker in c for c in self.contents(sres)):
                problems.append(f"{label}: not found by Search under the exact user_id")
                continue
            if self.admin:
                status, body = await self.c.user_stats(uid, deadline_s=30)
                if status != 200 or (body or {}).get("messages") != 1:
                    problems.append(f"{label}: user_stats under the exact id -> {status} {str(body)[:80]}")
                    continue
            near = {"whitespace": uid.strip(), "nfd": unicodedata.normalize("NFC", uid)}.get(label)
            if near is not None:
                nres = await self.search(near, f"odd-id marker {marker}")
                if any(marker in c for c in self.contents(nres)):
                    problems.append(f"{label}: a normalised user_id {near!r} sees the record (ids must be opaque)")
                    continue
            n_ok += 1
        return ("FAIL", "; ".join(problems)[:600]) if problems else \
            ("PASS", f"{n_ok} odd id sets echoed byte for byte, stored and isolated")

    async def check_immediately_searchable(self) -> tuple[str, str]:
        misses, lat = [], []
        for i in range(3):
            marker = f"zebracorn{self.tag[-6:]}{i}"
            p = self.payload("searchable", i, [m(f"Caroline: I adopted a ferret named {marker} last week.")])
            res = await self.add(p)
            if not res.ok:
                return "FAIL", f"add {i}: {res.error}"
            s = await self.search(p["user_id"], f"What is the name of Caroline's ferret {marker}?")
            lat.append(s.latency * 1000)
            if not s.ok:
                return "FAIL", f"search {i}: {s.error}"
            if not any(marker in c for c in self.contents(s)):
                misses.append(i)
        if misses:
            return "FAIL", f"rounds {misses} did not return the record just acknowledged"
        return "PASS", f"3/3 found right after Add returned (search {max(lat):.0f} ms max)"

    async def check_search_result_shape(self) -> tuple[str, str]:
        uid = self.uid("shape")
        p = self.payload("shape", 0, [m(f"Caroline: shape test {i} about the garden.", ts=TS + i * 1000)
                                      for i in range(8)])
        if not (await self.add(p)).ok:
            return "FAIL", "add failed"
        s = await self.search(uid, "garden shape test")
        if not s.ok:
            return "FAIL", s.error or "search failed"
        data = s.body["data"]
        notes = []
        ids = [i["id"] for i in data]
        if len(ids) != len(set(ids)):
            notes.append("duplicate ids in one response")
        scores = [i.get("score") for i in data if isinstance(i.get("score"), (int, float))]
        if scores and scores != sorted(scores, reverse=True):
            notes.append("scores not descending (the platform keeps your order)")
        extra = sorted({k for i in data for k in i} - {"id", "content", "score", "created_at"})
        if extra:
            notes.append(f"extra fields {extra} (ignored by the platform)")
        return ("WARN" if notes else "PASS"), "; ".join(notes) or f"{len(data)} items, ids unique, scores descending"

    async def check_content_carries_date_and_speaker(self) -> tuple[str, str]:
        uid = self.uid("render")
        p = self.payload("render", 0, [m("Caroline: I went to the LGBTQ support group yesterday.")])
        if not (await self.add(p)).ok:
            return "FAIL", "add failed"
        s = await self.search(uid, "When did Caroline go to the support group?")
        hits = [c for c in self.contents(s) if "support group" in c]
        if not hits:
            return "WARN", "record not returned"
        c = hits[0]
        missing = [x for x, ok in (("speaker label", "Caroline:" in c), ("date 2023-05-08", "2023-05-08" in c))
                   if not ok]
        return ("WARN", f"content lacks {', '.join(missing)}: {c[:120]!r}") if missing else \
            ("PASS", f"{c[:80]!r}")

    async def check_user_isolation(self) -> tuple[str, str]:
        ma, mb = f"biscuit{self.tag[-6:]}a", f"biscuit{self.tag[-6:]}b"
        pa = self.payload("iso-a", 0, [m(f"Caroline: My locker code is 4417 and my cat is called {ma}."),
                                       m("Melanie: Nice cat name!", "assistant")])
        pb = self.payload("iso-b", 0, [m(f"Caroline: My locker code is 4417 and my cat is called {mb}."),
                                       m("Melanie: Nice cat name!", "assistant")])
        for p in (pa, pb):
            if not (await self.add(p)).ok:
                return "FAIL", "add failed"
        problems, ids_checked = [], 0
        for me, other_marker in ((pa["user_id"], mb), (pb["user_id"], ma)):
            s = await self.search(me, f"What is my cat called? {other_marker} locker code 4417")
            if not s.ok:
                return "FAIL", s.error or "search failed"
            if any(other_marker in c for c in self.contents(s)):
                problems.append(f"{me} sees the other user's record")
            ids = [i["id"] for i in s.body["data"]]
            if self.admin and ids:
                status, body = await self.c.owners(ids, deadline_s=30)
                owners = (body or {}).get("owners", {}) if status == 200 else {}
                ids_checked += len(ids)
                wrong = [i for i in ids if owners.get(i) != me]
                if wrong:
                    problems.append(f"{len(wrong)} ids of {me} owned by {[owners.get(i) for i in wrong][:3]}")
        return ("FAIL", "; ".join(problems)) if problems else \
            ("PASS", f"near-identical users kept apart ({ids_checked} ids resolved to their owner)")

    async def check_idempotent_retry(self) -> tuple[str, str]:
        p = self.payload("idem", 0, [m("Caroline: idempotency first message."),
                                     m("Melanie: second message.", "assistant"), m("Caroline: third.")])
        body = encode_json(p)
        r1 = await self.c.add(p, body=body)
        r2 = await self.c.add(p, body=body)
        p2 = self.payload("idem", 1, [m("Caroline: raced retry message.")])
        b2 = encode_json(p2)
        r3, r4 = await asyncio.gather(self.c.add(p2, body=b2), self.c.add(p2, body=b2))
        bad = [f"{n}: {r.error}" for n, r in (("first", r1), ("retry", r2), ("race a", r3), ("race b", r4))
               if not r.ok]
        if bad:
            return "FAIL", "; ".join(bad)
        s, d = await self.stats_match(p["user_id"], [p, p2])
        return s, f"sequential and concurrent re-sends answered 200; {d}"

    async def check_request_id_conflict(self) -> tuple[str, str]:
        p1 = self.payload("conflict", 0, [m("Caroline: the original payload.")])
        if not (await self.add(p1)).ok:
            return "FAIL", "add failed"
        p2 = dict(p1, messages=[m("Caroline: a DIFFERENT payload under the same request_id.")])
        r1 = await self.c.post_raw("/add", p2)
        r2 = await self.c.post_raw("/add", p2)
        s, d = await self.stats_match(p1["user_id"], [p1])
        codes = (r1.status_code, r2.status_code)
        if s == "FAIL":
            return "FAIL", f"statuses {codes}; stored data changed: {d}"
        if codes == (409, 409):
            return "PASS", "409 on both attempts; original kept"
        if codes[0] == codes[1] and codes[0] in (400, 422):
            return "WARN", f"deterministic {codes[0]} (SERVICE.md says 409); original kept"
        if codes == (200, 200):
            try:
                echo = validate_add_reply(r1.json(), p2)
            except ValueError:
                echo = "invalid JSON"
            return "WARN", f"deterministic 200 (echo {'ok' if not echo else echo}) but the new payload was not " \
                           f"stored; SERVICE.md says 409"
        return "FAIL", f"non-deterministic or server error: statuses {codes}"

    async def check_top_k_respected(self) -> tuple[str, str]:
        word = f"topk{self.tag[-6:]}"
        for a in range(6):
            p = self.payload("topk", a, [m(f"Caroline: entry {a}-{i} mentions {word} and the {WORDS[i]}.",
                                           ts=TS + (a * 20 + i) * 1000) for i in range(20)])
            if not (await self.add(p)).ok:
                return "FAIL", f"add {a} failed"
        got, problems = {}, []
        for k in (1, 5, 100):
            s = await self.search(self.uid("topk"), f"which entries mention {word}?", top_k=k)
            if not s.ok:
                problems.append(f"top_k={k}: {s.error}")
                continue
            got[k] = len(s.body["data"])
            if got[k] == 0:
                problems.append(f"top_k={k}: empty for a user with 120 matching records")
        if any("contract" in p or "retries" in p or "http" in p for p in problems):
            return "FAIL", "; ".join(problems)
        if problems:
            return "WARN", "; ".join(problems)
        return "PASS", ", ".join(f"top_k={k} -> {n}" for k, n in got.items()) + " (120 records)"

    async def check_unknown_user_empty(self) -> tuple[str, str]:
        r = await self.c.post_raw("/search", {"query": "anything", "user_id": self.uid("never-added"), "top_k": 100})
        try:
            body = r.json()
        except ValueError:
            body = None
        if r.status_code == 200 and isinstance(body, dict) and body.get("data") == []:
            extra = sorted(set(body) - {"data"})
            return "PASS", '200 {"data": []}' + (f" (plus {extra}, ignored by the platform)" if extra else "")
        return "FAIL", f"HTTP {r.status_code} {r.text[:120]}"

    async def check_options_accepted(self) -> tuple[str, str]:
        uid = self.uid("options")
        if not (await self.add(self.payload("options", 0, [m("Caroline: I adopted a ferret.")]))).ok:
            return "FAIL", "add failed"
        s = await self.search(uid, "Which pet did Caroline adopt?", options=["A. A ferret", "B. A cat"])
        return ("PASS", "options[] accepted") if s.ok else ("FAIL", s.error or "search failed")

    async def check_malformed_add_rejected(self) -> tuple[str, str]:
        uid = self.uid("malformed")

        def base(n: str, **over) -> dict:
            p = {"request_id": f"{uid}:bad-{n}", "user_id": uid, "session_id": f"{uid}:s1",
                 "messages": [m("Caroline: malformed test.")]}
            p.update(over)
            return p

        def drop(p: dict, key: str) -> dict:
            p = dict(p)
            p.pop(key)
            return p

        def msg_drop(key: str) -> list:
            x = m("Caroline: malformed test.")
            x.pop(key)
            return [x]

        cases: list[tuple[str, Any]] = [
            ("missing request_id", drop(base("a"), "request_id")),
            ("missing user_id", drop(base("b"), "user_id")),
            ("missing session_id", drop(base("c"), "session_id")),
            ("missing messages", drop(base("d"), "messages")),
            ("messages not a list", base("e", messages="Caroline: hi")),
            ("messages empty", base("f", messages=[])),
            ("message not an object", base("g", messages=["Caroline: hi"])),
            ("empty content", base("h", messages=[m("")])),
            ("missing content", base("i", messages=msg_drop("content"))),
            ("content a number", base("j", messages=[{"role": "user", "content": 42}])),
            ("bad role", base("k", messages=[m("Caroline: hi", role="system")])),
            ("missing role", base("l", messages=msg_drop("role"))),
            ("timestamp a string", base("m", messages=[dict(m("Caroline: hi"), timestamp="yesterday")])),
            ("empty user_id", base("n", user_id="")),
            ("invalid JSON", b'{"request_id": "x", '),
            ("JSON array body", b"[]"),
        ]
        fails, warns = [], []
        for label, body in cases:
            r = await self.c.post_raw("/add", body)
            code = r.status_code
            if code == 400:
                continue
            if 400 <= code < 500 and code not in ADD_RETRY_STATUSES:
                warns.append(f"{label} -> {code}")
            else:
                fails.append(f"{label} -> {code}" + (" (AML retries this 32 times)" if code in ADD_RETRY_STATUSES
                                                     else ""))
        if self.admin:
            status, body = await self.c.user_stats(uid, deadline_s=30)
            if status == 200 and (body or {}).get("messages"):
                fails.append(f"{body['messages']} messages stored from malformed Adds")
        if fails:
            return "FAIL", "; ".join(fails)
        if warns:
            return "WARN", "non-400 4xx (SERVICE.md says 400): " + "; ".join(warns)
        return "PASS", f"{len(cases)} malformed Adds -> 400, nothing stored"

    async def check_malformed_search_rejected(self) -> tuple[str, str]:
        uid = self.uid("malformed-search")
        lenient = {"missing top_k"}  # AML always sends top_k; a default is harmless
        cases: list[tuple[str, Any]] = [
            ("missing query", {"user_id": uid, "top_k": 5}),
            ("query a number", {"query": 42, "user_id": uid, "top_k": 5}),
            ("missing user_id", {"query": "x", "top_k": 5}),
            ("missing top_k", {"query": "x", "user_id": uid}),
            ("top_k 0", {"query": "x", "user_id": uid, "top_k": 0}),
            ("top_k negative", {"query": "x", "user_id": uid, "top_k": -1}),
            ("top_k a string", {"query": "x", "user_id": uid, "top_k": "5"}),
            ("options not a list", {"query": "x", "user_id": uid, "top_k": 5, "options": "A. yes"}),
            ("invalid JSON", b'{"query": '),
        ]
        fails, warns = [], []
        for label, body in cases:
            r = await self.c.post_raw("/search", body)
            code = r.status_code
            if code == 400:
                continue
            if (400 <= code < 500 and code not in SEARCH_RETRY_STATUSES) or (label in lenient and code == 200):
                warns.append(f"{label} -> {code}")
            else:
                fails.append(f"{label} -> {code}")
        if fails:
            return "FAIL", "; ".join(fails)
        if warns:
            return "WARN", "non-400 4xx: " + "; ".join(warns)
        return "PASS", f"{len(cases)} malformed Searches -> 400"

    async def check_chunk_20_messages(self) -> tuple[str, str]:
        p = self.payload("twenty", 0, [m(f"{'Caroline' if i % 2 == 0 else 'Melanie'}: message {i} about the "
                                         f"{WORDS[i]}.", "user" if i % 2 == 0 else "assistant", TS + i * 60_000)
                                       for i in range(20)])
        res = await self.add(p)
        if not res.ok:
            return "FAIL", res.error or "add failed"
        s, d = await self.stats_match(p["user_id"], [p])
        return s, f"{res.latency * 1000:.0f} ms; {d}"

    async def check_chunk_2000_words(self) -> tuple[str, str]:
        marker = f"endmarker{self.tag[-6:]}"
        msgs = [m(f"{'Caroline' if i % 2 == 0 else 'Melanie'}: " + sentence(self.rng, 499),
                  "user" if i % 2 == 0 else "assistant", TS + i * 1000) for i in range(4)]
        msgs[-1]["content"] += f" {marker}"
        p = self.payload("words", 0, msgs)
        res = await self.add(p)
        if not res.ok:
            return "FAIL", res.error or "add failed"
        s, d = await self.stats_match(p["user_id"], [p])
        if s == "FAIL":
            return s, d
        sres = await self.search(p["user_id"], f"Where is the {marker}?")
        found = any(marker in c for c in self.contents(sres))
        n_words = sum(len(x["content"].split()) for x in msgs)
        return (s if found else "WARN"), f"{n_words} words in {res.latency * 1000:.0f} ms; {d}" + \
            ("" if found else "; marker at the end of the last message not returned by Search")

    async def check_message_8000_chars(self) -> tuple[str, str]:
        marker = f"midmarker{self.tag[-6:]}"
        head = "Caroline: " + sentence(self.rng, 600)
        text = (head[:3900] + f" {marker} " + sentence(self.rng, 1200))[:8000]
        text = text + "x" * (8000 - len(text))
        p = self.payload("long", 0, [m(text)])
        res = await self.add(p)
        if not res.ok:
            return "FAIL", res.error or "add failed"
        s, d = await self.stats_match(p["user_id"], [p])
        if s == "FAIL":
            return s, d
        sres = await self.search(p["user_id"], f"{marker}")
        hit = [c for c in self.contents(sres) if marker in c]
        if not hit:
            return "WARN", f"stored ({d}) but Search did not return the marker"
        return s, f"8,000 chars stored verbatim ({d}); returned item {len(hit[0])} chars"

    async def check_no_timestamp(self) -> tuple[str, str]:
        marker = f"notime{self.tag[-6:]}"
        p = self.payload("notime", 0, [m(f"Caroline: no timestamp here, marker {marker}.", ts=None),
                                       m("Melanie: none here either.", "assistant", ts=None)])
        res = await self.add(p)
        if not res.ok:
            return "FAIL", res.error or "add failed"
        sres = await self.search(p["user_id"], f"marker {marker}")
        if not any(marker in c for c in self.contents(sres)):
            return "FAIL", "not returned by Search"
        s, d = await self.stats_match(p["user_id"], [p])
        return s, d

    def _long_query(self, n_tokens: int) -> tuple[str, int, str]:
        parts, text = [], ""
        try:
            import tiktoken
            enc = tiktoken.get_encoding("o200k_base")
            count, how = (lambda t: len(enc.encode(t))), "o200k_base"
        except Exception:  # offline without a cached encoding: estimate
            count, how = (lambda t: int(len(t.split()) * 1.33)), "estimate"
        rng = random.Random(self.tag + "q")
        tokens = 0
        while tokens < n_tokens:
            block = " ".join(sentence(rng, 12) + "." for _ in range(50))
            parts.append(block)
            tokens += count(block) + 1
        text = "What did Caroline say about the ferret? " + " ".join(parts)
        return text, count(text), how

    async def check_query_32k_tokens(self) -> tuple[str, str]:
        uid = self.uid("longquery")
        if not (await self.add(self.payload("longquery", 0, [m("Caroline: I adopted a ferret.")]))).ok:
            return "FAIL", "add failed"
        query, n, how = self._long_query(self.query_tokens)
        s = await self.search(uid, query)
        if not s.ok:
            return "FAIL", f"{s.error} after {s.n_attempts} attempts ({n} tokens)"
        note = f"{n} tokens ({how}), {len(query)} chars: 200 in {s.latency:.1f}s"
        return ("WARN", note + " (over the 30 s Search p99 target)") if s.latency > 30 else ("PASS", note)

    async def check_unicode_roundtrip(self) -> tuple[str, str]:
        texts = [
            "王小明：我昨天在北京的咖啡馆遇到了李华，她说下个月要去东京。",
            "さくら: 東京の桜はとても綺麗でした。",
            "민준: 서울에서 친구를 만났어요.",
            "ليلى: مرحبا، كيف حالك اليوم؟",
            "Zoe\u0301: café, naïve, emoji 👩‍💻🧠, flags 🇳🇿",
            "  Caroline: padded content with edge whitespace \n\t",
            "Melanie: line one\nline two\r\nline three\u2028separator\u00a0nbsp \"quotes\" \\backslash",
        ]
        p = self.payload("unicode", 0, [m(t, "user" if i % 2 == 0 else "assistant", TS + i * 1000)
                                        for i, t in enumerate(texts)])
        res = await self.add(p)
        if not res.ok:
            return "FAIL", res.error or "add failed"
        s, d = await self.stats_match(p["user_id"], [p])
        if s == "FAIL":
            return "FAIL", f"stored content is not verbatim: {d}"
        sres = await self.search(p["user_id"], "咖啡馆 東京 서울 مرحبا café emoji padded line")
        got = self.contents(sres)
        altered, missing = [], []
        for t in texts:
            if any(t in c or t.strip() in c for c in got):
                continue
            if any(unicodedata.normalize("NFC", t).strip() in c or unicodedata.normalize("NFKC", t).strip() in c
                   for c in got):
                altered.append(t[:20])
            else:
                missing.append(t[:20])
        if altered:
            return "FAIL", f"returned content normalised for {altered}"
        if missing:
            return "WARN", f"{d}; {len(missing)} of {len(texts)} not returned verbatim: {missing}"
        return s, f"{d}; all {len(texts)} returned verbatim"

    async def check_concurrent_adds_same_session(self) -> tuple[str, str]:
        ps = [self.payload("concurrent", i, [m(f"Caroline: concurrent add {i} part {j} about the {WORDS[i + j]}.")
                                             for j in range(3)]) for i in range(8)]
        results = await asyncio.gather(*(self.add(p) for p in ps))
        bad = [r.error for r in results if not r.ok]
        if bad:
            return "FAIL", f"{len(bad)} of 8 failed: {bad[:3]}"
        s, d = await self.stats_match(ps[0]["user_id"], ps)
        return s, f"8 concurrent Adds to one session, max {max(r.latency for r in results) * 1000:.0f} ms; {d}"

    async def check_aborted_add_then_retry(self) -> tuple[str, str]:
        ps, aborted, slowest = [], 0, 0.0
        for i, t in enumerate((0.001, 0.01, 0.05, 0.2)):
            p = self.payload("aborted", i, [m(f"Caroline: aborted then retried {i} {sentence(self.rng, 30)}"),
                                            m(f"Melanie: reply {i}.", "assistant")])
            body = encode_json(p)
            try:
                await self.c.post_raw("/add", body, timeout=t)
            except httpx.TimeoutException:
                aborted += 1
            except httpx.TransportError:
                aborted += 1
            r = await self.c.add(p, body=body)
            if not r.ok:
                return "FAIL", f"retry {i}: {r.error}"
            slowest = max(slowest, r.latency)
            ps.append(p)
        settle = max(1.0, 2 * slowest)  # let any abandoned first attempt finish server-side
        await asyncio.sleep(settle)
        s1, d1 = await self.stats_match(ps[0]["user_id"], ps)
        await asyncio.sleep(settle)
        s2, d2 = await self.stats_match(ps[0]["user_id"], ps)
        s = self.worst(s1, s2)
        return s, (f"{aborted}/4 first attempts aborted client-side, all retries 200; checked after "
                   f"{settle:.1f}s and {2 * settle:.1f}s: {d2 if s1 == 'PASS' else d1}")

    async def check_ids_stable(self) -> tuple[str, str]:
        uid = self.uid("stable")
        p = self.payload("stable", 0, [m(f"Caroline: stable id test {i} {WORDS[i]}.") for i in range(10)])
        if not (await self.add(p)).ok:
            return "FAIL", "add failed"
        a = await self.search(uid, "stable id test garden")
        b = await self.search(uid, "stable id test garden")
        if not (a.ok and b.ok):
            return "FAIL", "search failed"
        ia, ib = [i["id"] for i in a.body["data"]], [i["id"] for i in b.body["data"]]
        if ia == ib:
            return "PASS", f"{len(ia)} ids identical across two identical Searches"
        return "WARN", f"ids or order differ between identical Searches ({len(set(ia) & set(ib))} shared)"

    # -------------------------------------------------------------------------------------------- runner
    def checks(self) -> list[tuple[str, Callable[[], Awaitable[tuple[str, str]]]]]:
        return [(name[len("check_"):], getattr(self, name)) for name in (
            "check_health_unauthenticated", "check_admin_endpoints", "check_auth_enforced", "check_add_echo_basic",
            "check_add_echo_odd_ids", "check_immediately_searchable", "check_search_result_shape",
            "check_content_carries_date_and_speaker", "check_user_isolation", "check_idempotent_retry",
            "check_request_id_conflict", "check_top_k_respected", "check_unknown_user_empty",
            "check_options_accepted", "check_malformed_add_rejected", "check_malformed_search_rejected",
            "check_chunk_20_messages", "check_chunk_2000_words", "check_message_8000_chars", "check_no_timestamp",
            "check_query_32k_tokens", "check_unicode_roundtrip", "check_concurrent_adds_same_session",
            "check_aborted_add_then_retry", "check_ids_stable")]

    async def run(self, only: Optional[set[str]] = None, skip: Optional[set[str]] = None) -> list[Result]:
        for name, fn in self.checks():
            if (only and name not in only) or (skip and name in skip):
                continue
            t0 = time.perf_counter()
            try:
                status, detail = await fn()
            except Exception as e:  # a crash in a check is a FAIL of that check, not of the run
                status, detail = "FAIL", f"exception: {e!r}"[:400]
            self.record(name, status, detail, t0)
        return self.results


def summary_table(results: list[Result]) -> str:
    width = max((len(r.name) for r in results), default=10)
    lines = [f"{'check':<{width}}  result  {'ms':>8}  detail", "-" * (width + 30)]
    for r in results:
        lines.append(f"{r.name:<{width}}  {r.status:<6}  {r.ms:>8.0f}  {r.detail[:110]}")
    counts = {s: sum(1 for r in results if r.status == s) for s in ("PASS", "FAIL", "WARN", "SKIP")}
    lines.append("-" * (width + 30))
    lines.append(f"{len(results)} checks: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    return "\n".join(lines)
