"""Stage 1 service against the pinned TypeDB: the service runs in-process on a random port, against a fresh database,
with the hash embedder and the msg assembly (one Search item per message). Needs the server (python -m server.ctl start); otherwise these tests skip.

The TypeDB restart test (last in this file) stops and restarts the shared server through server.ctl; set
TAM_TEST_NO_RESTART=1 to skip it when something else is using the server.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from tam.models import HashEmbedder
from tam.service import queries as Q
from tam.service.app import make_server, serve_in_thread
from tam.service.core import MemoryService, ServiceConfig, message_key, user_ref
from tam.service.keywords import KeywordIndex
from tam.typedb import Transaction, TypeDB, TypeDBConnectionError

pytestmark = pytest.mark.server
ROOT = Path(__file__).resolve().parent.parent


class Running:
    def __init__(self, svc: MemoryService, server, client: httpx.Client, db: str):
        self.svc, self.server, self.client, self.db = svc, server, client, db

    def add(self, body, **kw):
        return self.client.post("/add", json=body, **kw)

    def search(self, query, user_id, top_k=10, **extra):
        return self.client.post("/search", json=dict(query=query, user_id=user_id, top_k=top_k, **extra))

    def stats(self, user_id):
        r = self.client.post("/admin/user_stats", json={"user_id": user_id})
        assert r.status_code == 200, r.text
        return r.json()

    def owners(self, ids):
        return self.client.post("/admin/owner", json={"ids": ids}).json()["owners"]


def start_service(tdb: TypeDB, db: str, tmp: Path, *, admin=True, token=None, **cfg_kw) -> Running:
    cfg = ServiceConfig(database=db, sidecar_dir=tmp / "sidecar", log_dir=tmp / "log", admin=admin,
                        typedb_timeout_s=30, startup_wait_s=30, **cfg_kw)
    svc = MemoryService(cfg, embedder=HashEmbedder(), db=TypeDB(timeout=30))
    svc.start()
    server = make_server(svc, "127.0.0.1", 0, admin=admin, token=token or "",
                         request_log=tmp / "log" / "requests.log")
    serve_in_thread(server)
    headers = {"Authorization": "Bearer " + token} if token else {}
    client = httpx.Client(base_url="http://127.0.0.1:%d" % server.server_address[1], timeout=120, headers=headers)
    return Running(svc, server, client, db)


def stop_service(r: Running) -> None:
    r.server.shutdown()
    r.server.server_close()
    r.server.request_log.close()
    r.client.close()
    r.svc.close()


@pytest.fixture(scope="module")
def svc(tdb: TypeDB, db_factory, tmp_path_factory) -> Running:
    """The Stage 1 contract tests run the msg assembly (one item per message, the soak's Search); the Stage 2 window
    assembler (the default, fit) has its own tests in test_service_fit.py."""
    r = start_service(tdb, db_factory("svc"), tmp_path_factory.mktemp("svc"), assembly="msg")
    yield r
    stop_service(r)


def body(rid, uid, sid, msgs):
    return {"request_id": rid, "user_id": uid, "session_id": sid, "messages": msgs}


def msg(content, ts=None, role="user"):
    m = {"role": role, "content": content}
    if ts is not None:
        m["timestamp"] = ts
    return m


def digest(contents):
    hexes = sorted(hashlib.sha256(c.encode()).hexdigest() for c in contents)
    return hashlib.sha256("".join(hexes).encode()).hexdigest()


def strip_prefix(content: str) -> str:
    return content[19:] if content.startswith("[") and content[17:19] == "] " else content


# ------------------------------------------------------------------------------------------------ startup check
def test_startup_check_passes_on_service_db(svc: Running):
    info = svc.svc.startup
    assert info["templates"]["analyzed"] == len(Q.LIBRARY)
    assert info["templates"]["dry_run"] >= len(Q.LIBRARY)
    r = svc.client.get("/health")
    assert r.status_code == 200


def test_startup_check_names_a_broken_template(tdb: TypeDB, svc: Running):
    bad = Q.Template(name="bad_attr", text="given $u: string; match $sp isa memory_space, has user_kye == $u; "
                                          "select $sp;", kind="read", params=("u",))
    with pytest.raises(Q.TemplateError) as e:
        Q.check_library(tdb, svc.db, list(Q.LIBRARY.values()) + [bad])
    assert e.value.name == "bad_attr" and e.value.stage == "analyze"
    unbound = Q.Template(name="bad_select", text="given $u: string; match $sp isa memory_space, has user_key == $u; "
                                                "select $x;", kind="read", params=("u",))
    with pytest.raises(Q.TemplateError) as e:
        Q.check_library(tdb, svc.db, [unbound])
    assert e.value.name == "bad_select"


def test_startup_dry_run_catches_what_analyze_cannot(tdb: TypeDB, svc: Running, monkeypatch):
    """A wrong given type passes the analyzer (repro/I7) but fails the dry run: the sample user key is not a
    number, so decoding the given row fails (GVN3)."""
    wrong = Q.Template(name="find_space", text="given $u: integer; match $sp isa memory_space, has user_key == $u; "
                                               "select $sp;", kind="read", params=("u",))
    lib = dict(Q.LIBRARY, find_space=wrong)
    with pytest.raises(Q.TemplateError) as e:
        Q.check_library(tdb, svc.db, lib.values())
    assert e.value.name == "find_space" and e.value.stage == "dry-run"


def test_service_start_fails_fast_on_a_broken_library(tdb: TypeDB, db_factory, tmp_path, monkeypatch):
    broken = dict(Q.LIBRARY)
    broken["count_sessions"] = Q.Template(name="count_sessions", kind="read", params=("u",),
                                          text="given $u: string; match $sp isa memory_spaze; reduce $n = count;")
    monkeypatch.setattr(Q, "LIBRARY", broken)
    cfg = ServiceConfig(database=db_factory("broken"), sidecar_dir=tmp_path / "sc", log_dir=tmp_path / "log")
    s = MemoryService(cfg, embedder=HashEmbedder(), db=TypeDB(timeout=30))
    with pytest.raises(Q.TemplateError) as e:
        s.start()
    assert "count_sessions" in str(e.value)
    assert not s.ready
    s.close()


# ------------------------------------------------------------------------------------------------ Add basics
def test_add_echoes_ids_byte_for_byte(svc: Running):
    ids = ('req "1" \\u0041 é', 'user/é/世界 "q" \\u12', 'sess\n\t 1 ')
    r = svc.add(body(*ids, [msg("A: hello", 1683554160000)]))
    assert r.status_code == 200, r.text
    assert r.json() == {"success": True, "request_id": ids[0], "user_id": ids[1], "session_id": ids[2]}
    hits = svc.search("hello", ids[1]).json()["data"]
    assert [h["content"] for h in hits] == ["[2023-05-08 13:56] A: hello"]


@pytest.mark.parametrize("bad", [
    {"request_id": "r", "user_id": "u", "session_id": "s", "messages": []},
    {"request_id": "r", "user_id": "u", "messages": [{"role": "user", "content": "x"}]},
    {"request_id": "r", "user_id": "u", "session_id": "s", "messages": [{"role": "user", "content": ""}]},
    {"request_id": "r", "user_id": "u", "session_id": "s",
     "messages": [{"role": "user", "content": "x", "timestamp": "yesterday"}]},
    ["not", "an", "object"],
])
def test_add_invalid_payload_is_400(svc: Running, bad):
    r = svc.add(bad)
    assert r.status_code == 400 and "error" in r.json()


def test_invalid_json_and_unknown_paths(svc: Running):
    r = svc.client.post("/add", content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 400
    assert svc.client.post("/nope", json={}).status_code == 404
    assert svc.client.get("/add").status_code == 405


def test_idempotent_add_same_payload(svc: Running):
    b = body("idem-1", "idem-user", "s1", [msg("User: my cat is called Biscuit", 1683554160000),
                                          msg("Assistant: Biscuit is a lovely name", 1683554161000, "assistant")])
    first = svc.add(b)
    assert first.status_code == 200
    for _ in range(3):
        again = svc.add(b)
        assert again.status_code == 200 and again.json() == first.json()
    st = svc.stats("idem-user")
    assert (st["messages"], st["distinct_messages"], st["add_requests"], st["sessions"]) == (2, 2, 1, 1)
    assert st["content_digest"] == digest([m["content"] for m in b["messages"]])


def test_reused_request_id_with_different_payload_is_409(svc: Running):
    b = body("idem-2", "idem-user-2", "s1", [msg("User: one", 1)])
    assert svc.add(b).status_code == 200
    changed = body("idem-2", "idem-user-2", "s1", [msg("User: two", 1)])
    r = svc.add(changed)
    assert r.status_code == 409 and "different payload" in r.json()["error"]
    assert svc.add(changed).status_code == 409  # deterministic on every retry
    assert svc.add(b).status_code == 200
    st = svc.stats("idem-user-2")
    assert st["messages"] == 1 and st["content_digest"] == digest(["User: one"])


def test_same_request_id_under_another_user_is_independent(svc: Running):
    assert svc.add(body("shared-rid", "rid-user-a", "s", [msg("a text")])).status_code == 200
    assert svc.add(body("shared-rid", "rid-user-b", "s", [msg("b text")])).status_code == 200
    assert svc.stats("rid-user-a")["messages"] == 1 and svc.stats("rid-user-b")["messages"] == 1


def test_commit_landed_but_reply_lost_is_retried_correctly(svc: Running, monkeypatch):
    """The commit succeeds but its HTTP response is lost: the service must re-read the add_request ledger, find the
    request, and return success without writing twice."""
    real_commit = Transaction.commit
    calls = {"n": 0}

    def flaky_commit(self):
        real_commit(self)
        calls["n"] += 1
        if calls["n"] == 1:
            raise TypeDBConnectionError("simulated: response lost after the commit landed")

    monkeypatch.setattr(Transaction, "commit", flaky_commit)
    b = body("lost-reply", "lost-user", "s1", [msg("User: the commit landed", 5), msg("User: twice?", 6)])
    r = svc.add(b)
    assert r.status_code == 200, r.text
    monkeypatch.setattr(Transaction, "commit", real_commit)
    st = svc.stats("lost-user")
    assert (st["messages"], st["add_requests"]) == (2, 1)
    assert svc.svc.keywords.count("lost-user") == 2
    assert {h["content"] for h in svc.search("commit landed", "lost-user").json()["data"]} == {
        "[1970-01-01 00:00] User: the commit landed", "[1970-01-01 00:00] User: twice?"}


def test_crash_after_commit_before_sidecar_write_is_repaired_on_retry(svc: Running, monkeypatch):
    b = body("crash-1", "crash-user", "s1", [msg("User: zanzibar marmalade recipe", 7), msg("User: other", 8)])

    def boom(*a, **k):
        raise OSError("simulated crash before the sidecar write")

    monkeypatch.setattr(svc.svc.keywords, "add", boom)
    r = svc.add(b)
    assert r.status_code == 500  # AML retries 500
    monkeypatch.undo()
    assert svc.svc.keywords.count("crash-user") == 0
    assert svc.stats("crash-user")["messages"] == 2  # TypeDB has it
    r = svc.add(b)
    assert r.status_code == 200
    assert svc.svc.keywords.count("crash-user") == 2
    hits = svc.svc.keywords.search("crash-user", "zanzibar marmalade")
    assert [m for m, _ in hits] == [message_key("crash-user", "crash-1", 0)]


def test_sidecar_rows_lost_later_are_repaired_by_replay(svc: Running):
    b = body("repair-1", "repair-user", "s1", [msg("User: quokka photos from Rottnest", 9)])
    assert svc.add(b).status_code == 200
    mid = message_key("repair-user", "repair-1", 0)
    svc.svc.keywords.delete([mid])
    assert svc.svc.keywords.search("repair-user", "quokka") == []
    assert svc.add(b).status_code == 200
    assert [m for m, _ in svc.svc.keywords.search("repair-user", "quokka")] == [mid]
    log = (Path(svc.server.request_log.path)).read_text().splitlines()
    assert any('"sidecar_repaired":1' in line for line in log)


def test_startup_repairs_only_users_whose_counts_differ(svc: Running):
    """Start-up reconciliation rebuilds the sidecar for mismatched users only, not the whole index."""
    for u in ("rc-a", "rc-b", "rc-c"):
        assert svc.add(body("rc-" + u, u, "s1", [msg("User: kayak trip on the fjord", 5),
                                                 msg("User: second message", 6)])).status_code == 200
    lost = message_key("rc-b", "rc-rc-b", 1)
    svc.svc.keywords.delete([lost])
    before = svc.svc.keywords.counts_by_user()
    assert before["rc-b"] == 1 and before["rc-a"] == 2
    out = svc.svc._reconcile_sidecar()
    assert out["repaired"]["users"] == 1 and out["repaired"]["rows"] == 2
    assert svc.svc.keywords.counts_by_user()["rc-b"] == 2


def test_rebuild_keywords_from_typedb(svc: Running):
    for i in range(3):
        b = body("rb-%d" % i, "rb-user", "s%d" % (i % 2), [msg("User: pangolin fact %d" % i, i)])
        assert svc.add(b).status_code == 200
    total_before = svc.svc.keywords.count()
    rb_rows = svc.svc.keywords.contents("rb-user")
    svc.svc.keywords.replace_user("rb-user", [])
    assert svc.svc.keywords.count("rb-user") == 0
    assert svc.svc.rebuild_keywords("rb-user")["rows"] == 3
    assert svc.svc.keywords.contents("rb-user") == rb_rows
    svc.svc.keywords.replace_all([])
    out = svc.svc.rebuild_keywords()
    assert out["rows"] == total_before == svc.svc._count_all_messages()
    assert svc.svc.keywords.contents("rb-user") == rb_rows
    assert len(svc.svc.keywords.search("rb-user", "pangolin")) == 3


def test_rebuild_keywords_command(tdb: TypeDB, svc: Running, tmp_path):
    env = dict(os.environ, TAM_DB=svc.db, TAM_VAR_DIR=str(tmp_path))
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_service.py"), "--rebuild-keywords",
                        "--embedder", "hash"], env=env, cwd=str(ROOT), capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["rows"] == svc.svc._count_all_messages()
    k = KeywordIndex(tmp_path / "sidecar" / ("%s.sqlite" % svc.db))
    assert k.count() == out["rows"]
    k.close()


# ------------------------------------------------------------------------------------------------ Search
def test_unknown_user_returns_empty(svc: Running):
    r = svc.search("anything at all", "never-seen-user-%d" % time.time_ns(), top_k=50)
    assert r.status_code == 200 and r.json() == {"data": []}


def test_top_k_bounds(svc: Running):
    msgs = [msg("User: topk message number %d about gardening" % i, 1683554160000 + i * 60000) for i in range(12)]
    assert svc.add(body("topk-1", "topk-user", "s1", msgs)).status_code == 200
    for k, n in ((1, 1), (5, 5), (12, 12), (100, 12)):
        data = svc.search("gardening", "topk-user", top_k=k).json()["data"]
        assert len(data) == n, k
        assert all(d["id"] and d["content"] for d in data)
        scores = [d["score"] for d in data]
        assert scores == sorted(scores, reverse=True)
    for bad in (0, -1, "5", None):
        assert svc.search("gardening", "topk-user", top_k=bad).status_code == 400, bad
    assert svc.client.post("/search", json={"query": "gardening", "user_id": "topk-user"}).status_code == 400


def test_missing_timestamps(svc: Running):
    b = body("nots-1", "nots-user", "s1", [msg("User: no clock here"), msg("Bot: nor here", role="assistant")])
    assert svc.add(b).status_code == 200
    data = svc.search("clock", "nots-user").json()["data"]
    assert {d["content"] for d in data} == {"User: no clock here", "Bot: nor here"}
    assert all("created_at" not in d for d in data)


def test_search_rendering_and_created_at(svc: Running):
    b = body("render-1", "render-user", "s1", [msg("Caroline: went to the support group", 1683554160123)])
    assert svc.add(b).status_code == 200
    d = svc.search("support group", "render-user").json()["data"][0]
    assert d["content"] == "[2023-05-08 13:56] Caroline: went to the support group"
    assert d["created_at"] == "2023-05-08T13:56:00.123Z"
    assert d["id"].startswith("msg_") and isinstance(d["score"], float)


def test_long_messages_round_trip(svc: Running):
    texts = ["User: " + ("lorem ipsum dolor sit amet %d " % i) * 400 for i in range(3)]
    texts = [t[:8000] for t in texts]
    assert all(len(t) == 8000 for t in texts)
    b = body("long-1", "long-user", "s1", [msg(t, 1000 + i) for i, t in enumerate(texts)])
    assert svc.add(b).status_code == 200
    data = svc.search("lorem ipsum", "long-user", top_k=10).json()["data"]
    assert sorted(strip_prefix(d["content"]) for d in data) == sorted(texts)
    assert svc.stats("long-user")["content_digest"] == digest(texts)


def test_32k_token_query_returns(svc: Running):
    assert svc.add(body("bigq-1", "bigq-user", "s1", [msg("User: the meeting is on Tuesday", 1)])).status_code == 200
    query = " ".join("tuesday meeting word%d" % (i % 5000) for i in range(11_000))  # ~33k tokens
    t0 = time.time()
    r = svc.search(query, "bigq-user", top_k=5)
    assert r.status_code == 200, r.text
    assert time.time() - t0 < 30
    assert [strip_prefix(d["content"]) for d in r.json()["data"]] == ["User: the meeting is on Tuesday"]


def test_unicode_round_trip(svc: Running):
    texts = ["User: 我昨天去了北京，吃了烤鸭。", "User: emoji 🦆🎉 and combining é (é)",
             "User: quotes \" ' and backslashes \\ \\n \\u00e9 \\uD83D literal", "User: tabs\tand\r\nnewlines\n",
             "  User: leading and trailing spaces  ", "User: NUL \x00 inside", "Ρωμαϊκά: ελληνικά κείμενα"]
    b = body("uni-1", "uni-用户", "会话", [msg(t, 2000 + i) for i, t in enumerate(texts)])
    assert svc.add(b).status_code == 200
    data = svc.search("北京 烤鸭 emoji quotes tabs spaces NUL ελληνικά", "uni-用户", top_k=20).json()["data"]
    assert sorted(strip_prefix(d["content"]) for d in data) == sorted(texts)
    assert svc.stats("uni-用户")["content_digest"] == digest(texts)
    cjk = svc.search("我昨天去了北京，吃了烤鸭。", "uni-用户", top_k=1).json()["data"]
    assert strip_prefix(cjk[0]["content"]) == texts[0]


def test_isolation_near_identical_texts(svc: Running):
    users = ["iso-a", "iso-b", "iso-c"]
    base = "User: my sister Hannah lives in Lisbon and teaches piano"
    for i, u in enumerate(users):
        texts = [base, base + " (%s)" % u, "User: unrelated note %d" % i]  # one text identical across users
        assert svc.add(body("iso-%d" % i, u, "s1", [msg(t, 3000 + j) for j, t in enumerate(texts)])).status_code == 200
    for u in users:
        data = svc.search("sister Hannah Lisbon piano", u, top_k=100).json()["data"]
        assert len(data) == 3
        owners = svc.owners([d["id"] for d in data])
        assert set(owners.values()) == {u}, owners
        assert all("(iso-" not in d["content"] or "(%s)" % u in d["content"] for d in data)
    # the post-filter: an id from another user is never fetched for this user
    other = message_key("iso-b", "iso-1", 0)
    rows = Q.run(svc.svc.db, Q.LIBRARY["fetch_messages"], [{"u": "iso-a", "mid": other}], database=svc.db).rows
    assert rows == []


def test_isolation_post_filter_drops_foreign_sidecar_rows(svc: Running):
    """Even if the sidecar were corrupted to list another user's message under this user, Search never returns it."""
    assert svc.add(body("pf-a", "pf-user-a", "s", [msg("User: okapi sighting")])).status_code == 200
    assert svc.add(body("pf-b", "pf-user-b", "s", [msg("User: okapi sighting in the zoo")])).status_code == 200
    foreign = message_key("pf-user-b", "pf-b", 0)
    k = svc.svc.keywords
    with k._write_tx() as c:  # forge a row: B's message id under A's user token
        c.execute("UPDATE msg SET user_key = ?, utok = ? WHERE message_id = ?",
                  ("pf-user-a", __import__("tam.service.keywords", fromlist=["user_token"]).user_token("pf-user-a"),
                   foreign))
    data = svc.search("okapi zoo", "pf-user-a", top_k=10).json()["data"]
    assert "msg_" + foreign not in [d["id"] for d in data]
    assert set(svc.owners([d["id"] for d in data]).values()) == {"pf-user-a"}
    svc.svc.rebuild_keywords("pf-user-a")
    svc.svc.rebuild_keywords("pf-user-b")


def test_concurrent_adds_one_user_one_session_in_order(svc: Running):
    uid, n_req, per = "conc-user", 8, 5
    bodies = [body("conc-%d" % r, uid, "s-shared", [msg("User: chunk %d message %d about llamas" % (r, j), 4000 + j)
                                                    for j in range(per)]) for r in range(n_req)]
    results = [None] * n_req
    barrier = threading.Barrier(n_req)

    def go(i):
        c = httpx.Client(base_url=str(svc.client.base_url), timeout=120)
        barrier.wait()
        results[i] = c.post("/add", json=bodies[i])
        c.close()

    ts = [threading.Thread(target=go, args=(i,)) for i in range(n_req)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert [r.status_code for r in results] == [200] * n_req
    st = svc.stats(uid)
    assert (st["messages"], st["add_requests"], st["sessions"]) == (n_req * per, n_req, 1)
    rows = Q.run(svc.svc.db, Q.LIBRARY["user_messages"], [{"u": uid, "lo": 0, "hi": 10_000}], database=svc.db).rows
    seqs = sorted(r["s"] for r in rows)
    assert seqs == list(range(n_req * per)), "seq must be unique and gapless"
    by_seq = [r["c"] for r in sorted(rows, key=lambda r: r["s"])]
    for r in range(n_req):  # each Add's messages are contiguous and in order
        pos = [by_seq.index(m["content"]) for m in bodies[r]["messages"]]
        assert pos == list(range(pos[0], pos[0] + per))


def test_concurrent_adds_many_users_with_shared_texts(svc: Running):
    """Different users writing identical long texts at once (STC2 territory): all succeed, nothing duplicated."""
    shared = "Assistant: That sounds like a wonderful plan, let me know how it goes!"
    users = ["shared-%d" % i for i in range(12)]

    def go(u):
        c = httpx.Client(base_url=str(svc.client.base_url), timeout=120)
        out = [c.post("/add", json=body("%s-r%d" % (u, k), u, "s", [msg(shared, 5000 + k, "assistant"),
                                                                     msg("User: %s turn %d" % (u, k), 5001 + k)]))
               for k in range(3)]
        c.close()
        return out

    res = {}
    ts = [threading.Thread(target=lambda u=u: res.__setitem__(u, go(u))) for u in users]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert all(r.status_code == 200 for u in users for r in res[u])
    for u in users:
        st = svc.stats(u)
        assert st["messages"] == 6 and st["distinct_messages"] == 6
        data = svc.search("wonderful plan", u, top_k=20).json()["data"]
        assert set(svc.owners([d["id"] for d in data]).values()) == {u}


def test_owner_endpoint(svc: Running):
    assert svc.add(body("own-1", "own-user", "s", [msg("User: x")])).status_code == 200
    mid = "msg_" + message_key("own-user", "own-1", 0)
    assert svc.owners([mid, "msg_ffff", ""]) == {mid: "own-user", "msg_ffff": None, "": None}


def test_user_stats_unknown_user(svc: Running):
    st = svc.stats("stats-nobody")
    assert st == {"user_id": "stats-nobody", "messages": 0, "distinct_messages": 0, "add_requests": 0, "sessions": 0,
                  "content_digest": hashlib.sha256(b"").hexdigest()}


def test_request_log_has_latency_and_no_content(svc: Running):
    secret = "User: the secret passphrase is heliotrope-%d" % time.time_ns()
    assert svc.add(body("log-1", "log-user", "s", [msg(secret)])).status_code == 200
    svc.search("heliotrope passphrase", "log-user")
    text = Path(svc.server.request_log.path).read_text()
    assert "heliotrope" not in text and "log-user" not in text
    recs = [json.loads(line) for line in text.splitlines()]
    mine = [r for r in recs if r.get("user") == user_ref("log-user")]
    assert {r["path"] for r in mine} == {"/add", "/search"} and all(r["ms"] >= 0 for r in mine)


def test_lost_exchanges_are_retried_only_briefly(svc: Running, monkeypatch):
    """A TypeDB that answers /health but loses every exchange: the Add gives up after a bounded number of attempts
    with 503 (AML retries), and nothing is half-written."""
    calls = {"n": 0}
    real_commit = Transaction.commit

    def lost(self):
        calls["n"] += 1
        self.close()
        raise TypeDBConnectionError("simulated: exchange lost, server still healthy")

    monkeypatch.setattr(Transaction, "commit", lost)
    r = svc.add(body("lost-twice", "lost-user-2", "s", [msg("User: never committed")]))
    assert r.status_code == 503, r.text
    assert calls["n"] == svc.svc.cfg.lost_exchange_attempts
    monkeypatch.setattr(Transaction, "commit", real_commit)
    assert svc.stats("lost-user-2")["messages"] == 0
    assert svc.add(body("lost-twice", "lost-user-2", "s", [msg("User: never committed")])).status_code == 200
    assert svc.stats("lost-user-2")["messages"] == 1


def test_one_response_even_if_the_request_log_fails(svc: Running, monkeypatch):
    def broken(rec):
        raise OSError("disk full")

    monkeypatch.setattr(svc.server.request_log, "_fh", type("F", (), {"write": staticmethod(broken)})())
    c = httpx.Client(base_url=str(svc.client.base_url), timeout=30)
    for i in range(3):  # same keep-alive connection: a second response would desync these
        r = c.post("/add", json=body("logfail-%d" % i, "logfail-user", "s", [msg("User: %d" % i)]))
        assert r.status_code == 200 and r.json()["request_id"] == "logfail-%d" % i
        assert c.post("/search", json={"query": "x", "user_id": "logfail-user", "top_k": 1}).status_code == 200
    c.close()


def test_sidecar_writer_self_heals_after_a_failed_commit(tmp_path):
    k = KeywordIndex(tmp_path / "kw.sqlite")
    k._writer.execute("BEGIN")  # simulate a COMMIT that failed and left the writer inside a transaction
    assert k.add("u", [("m1", "hello world")]) == 1
    assert [m for m, _ in k.search("u", "hello")] == ["m1"]
    k.close()


# ------------------------------------------------------------------------------------------------ auth and admin
def test_auth_and_admin_gating(tdb: TypeDB, db_factory, tmp_path):
    r = start_service(tdb, db_factory("auth"), tmp_path, admin=False, token="s3cret-token")
    try:
        base = str(r.client.base_url)
        plain = httpx.Client(base_url=base, timeout=30)
        b = body("a1", "auth-user", "s", [msg("User: hi")])
        assert plain.get("/health").status_code == 200  # unauthenticated
        assert plain.post("/add", json=b).status_code == 401
        assert plain.post("/search", json={"query": "hi", "user_id": "auth-user"}).status_code == 401
        assert plain.post("/add", json=b, headers={"Authorization": "Bearer wrong"}).status_code == 401
        for h in ({"Authorization": "Bearer s3cret-token"}, {"Authorization": "Token s3cret-token"},
                  {"X-Api-Key": "s3cret-token"}):
            assert plain.post("/add", json=b, headers=h).status_code == 200, h
        assert r.client.post("/admin/user_stats", json={"user_id": "auth-user"}).status_code == 404
        assert r.client.post("/admin/owner", json={"ids": []}).status_code == 404
        plain.close()
    finally:
        stop_service(r)


# ------------------------------------------------------------------------------------------------ TypeDB restart (last)
def _ctl(*args, timeout=180):
    return subprocess.run([sys.executable, "-m", "server.ctl", *args], cwd=str(ROOT), capture_output=True,
                          text=True, timeout=timeout)


@pytest.mark.skipif(os.environ.get("TAM_TEST_NO_RESTART") == "1", reason="TAM_TEST_NO_RESTART=1")
def test_typedb_restart_during_idle_503_then_recovers(svc: Running):
    assert svc.add(body("rs-1", "restart-user", "s", [msg("User: before the restart", 1)])).status_code == 200
    stopped = _ctl("stop")
    assert stopped.returncode == 0, stopped.stdout + stopped.stderr
    try:
        t0 = time.time()
        r = svc.add(body("rs-2", "restart-user", "s", [msg("User: during the outage", 2)]))
        assert r.status_code == 503, r.text
        r = svc.search("restart", "restart-user")
        assert r.status_code == 503, r.text
        assert svc.client.get("/health").status_code == 503
        assert time.time() - t0 < 20, "503s must come quickly"
    finally:
        started = _ctl("start")
        assert started.returncode == 0, started.stdout + started.stderr
    deadline = time.time() + 60
    while svc.client.get("/health").status_code != 200:
        assert time.time() < deadline, "service did not recover"
        time.sleep(0.5)
    # the retried Add now succeeds (fresh sign-in), and both messages are searchable
    assert svc.add(body("rs-2", "restart-user", "s", [msg("User: during the outage", 2)])).status_code == 200
    data = svc.search("restart outage", "restart-user").json()["data"]
    assert {strip_prefix(d["content"]) for d in data} == {"User: before the restart", "User: during the outage"}
    assert svc.stats("restart-user")["messages"] == 2
