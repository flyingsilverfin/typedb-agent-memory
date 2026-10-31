"""Unit tests for the Stage 1 service that need no server: payload parsing, ids, rendering, fusion, the keyword
sidecar and the hash embedder."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from tam.models import HashEmbedder
from tam.service import queries as Q
from tam.service.core import (BadRequest, message_key, parse_add, parse_search, render_time, request_key, rrf,
                              session_key, speaker_label, timestamp_to_datetime, truncate_tokens)
from tam.service.keywords import KeywordIndex, fts_expression, query_terms


def add_body(**kw):
    body = {"request_id": "r1", "user_id": "u1", "session_id": "s1",
            "messages": [{"role": "user", "content": "Caroline: hi", "timestamp": 1683554160000}]}
    body.update(kw)
    return body


# ------------------------------------------------------------------------------------------------ parsing
@pytest.mark.parametrize("bad", [
    None, [], "x",
    {"user_id": "u", "session_id": "s", "messages": [{"role": "user", "content": "x"}]},
    add_body(request_id=""), add_body(user_id=5), add_body(session_id=None),
    add_body(messages=[]), add_body(messages="hi"), add_body(messages=[{"role": "user"}]),
    add_body(messages=[{"role": "user", "content": ""}]), add_body(messages=[{"role": "user", "content": 7}]),
    add_body(messages=[{"role": 3, "content": "x"}]),
    add_body(messages=[{"role": "user", "content": "x", "timestamp": "2023-01-01"}]),
    add_body(messages=[{"role": "user", "content": "x", "timestamp": True}]),
    add_body(messages=[{"role": "user", "content": "x", "timestamp": float("nan")}]),
    add_body(messages=[{"role": "user", "content": "x", "timestamp": 10 ** 18}]),
    add_body(messages=["x"]),
    add_body(user_id="bad \ud800 surrogate"),
])
def test_parse_add_rejects(bad):
    with pytest.raises(BadRequest):
        parse_add(bad)


def test_parse_add_roles_required_but_not_interpreted():
    """A role is required (400 without one); any role string is accepted and never drives behaviour."""
    req = parse_add(add_body(messages=[{"role": "user", "content": "Gina: a"}, {"role": "Assistant", "content": "b"},
                                       {"role": "system", "content": "c"}, {"role": "narrator", "content": "d"}]))
    assert [m.role for m in req.messages] == ["user", "assistant", "system", "user"]
    for bad in ({"content": "x"}, {"role": None, "content": "x"}, {"role": 3, "content": "x"},
                {"role": "", "content": "x"}):
        with pytest.raises(BadRequest):
            parse_add(add_body(messages=[bad]))


def test_payload_hash_is_canonical():
    a = parse_add(add_body())
    b = parse_add(json.loads(json.dumps({k: add_body()[k] for k in reversed(list(add_body()))})))
    assert a.payload_hash == b.payload_hash
    c = parse_add(add_body(messages=[{"role": "user", "content": "Caroline: hi", "timestamp": 1683554160000.0}]))
    assert c.payload_hash == a.payload_hash
    for change in (dict(session_id="s2"), dict(messages=[{"role": "user", "content": "Caroline: hi!",
                                                          "timestamp": 1683554160000}]),
                   dict(messages=[{"role": "user", "content": "Caroline: hi"}])):
        assert parse_add(add_body(**change)).payload_hash != a.payload_hash


def test_ids_are_scoped_and_unambiguous():
    assert message_key("u1", "r1", 0) != message_key("u2", "r1", 0)
    assert message_key("u1", "r1", 0) != message_key("u1", "r1", 1)
    assert message_key("a\x00b", "c", 0) != message_key("a", "b\x00c", 0)
    assert request_key("u1", "r1") != request_key("u2", "r1")
    assert len(message_key("u", "r", 0)) == 32 and len(request_key("u", "r")) == 32
    assert session_key("u1", "s1").endswith(":s1") and session_key("u1", "s1") != session_key("u2", "s1")


@pytest.mark.parametrize("content,label", [
    ("Caroline: Hey Mel!", "Caroline"), ("User: a: b", "User"), ("no label", None), ("line one\nB: x", None),
    ("x" * 99 + ": y", "x" * 99), ("x" * 100 + ": y", None), ("10:30 tomorrow", None), (": x", None),
    ("Corpus: {\"a\": 1}", "Corpus"),
])
def test_speaker_label(content, label):
    assert speaker_label(content) == label


def test_timestamps_and_rendering():
    t, canon = timestamp_to_datetime(1683554160000, "m")
    assert t == "2023-05-08T13:56:00.000000" and canon == 1683554160000
    t2, _ = timestamp_to_datetime(1683554160123, "m")
    assert t2 == "2023-05-08T13:56:00.123000"
    assert timestamp_to_datetime(None, "m") is None
    assert render_time("2023-05-08T13:56:00.000000000") == ("[2023-05-08 13:56] ", "2023-05-08T13:56:00Z")
    assert render_time("2023-05-08T13:56:00.123000000") == ("[2023-05-08 13:56] ", "2023-05-08T13:56:00.123Z")
    assert render_time("2023-05-08T13:56:07") == ("[2023-05-08 13:56] ", "2023-05-08T13:56:07Z")
    assert render_time(None) == ("", None)


def test_parse_search():
    s = parse_search({"query": "q", "user_id": "u", "top_k": 5, "options": ["A. x"]})
    assert (s.top_k, s.options) == (5, ["A. x"])
    assert parse_search({"query": "q", "user_id": "u", "top_k": 10 ** 6}).top_k == 1000
    assert parse_search({"query": "q", "user_id": "u", "top_k": 3.0}).top_k == 3
    for bad in ({"query": "q", "user_id": "u", "top_k": -1}, {"query": "q", "user_id": "u", "top_k": "5"},
                {"query": "q", "user_id": "u"}, {"query": "q", "user_id": "u", "top_k": 0},
                {"query": "q", "user_id": "u", "top_k": True}, {"query": 1, "user_id": "u"}, {"query": "q"},
                {"query": "q", "user_id": "u", "options": "A"}):
        with pytest.raises(BadRequest):
            parse_search(bad)


def test_rrf():
    fused = rrf([["a", "b", "c"], ["c", "d"]], k=60)
    s = dict(fused)
    assert s["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert [m for m, _ in fused][0] == "c"
    assert set(s) == {"a", "b", "c", "d"}
    assert rrf([[], []]) == []


def test_truncate_tokens():
    assert truncate_tokens("short", 10) == "short"
    long = "word " * 40_000
    out = truncate_tokens(long, 8192)
    assert 0 < len(out) < len(long) and long.startswith(out[:100])


# ------------------------------------------------------------------------------------------------ queries
def test_library_templates_are_parameterised():
    for t in Q.LIBRARY.values():
        assert '"' not in t.text.replace('"float32"', "").replace('"user"', ""), t.name  # no literals smuggled in
        for p in t.params:
            assert "$" + p in t.text.split(";", 1)[1], (t.name, p)
    assert Q.recall_template(10).name == "vector_recall_50"
    assert Q.recall_template(200).name == "vector_recall_200"
    assert Q.recall_template(300).name == "vector_recall_400"
    assert Q.recall_template(10_000).name == "vector_recall_2000"
    for name in ("fetch_messages_meta", "session_bounds", "session_seqs", "session_range"):  # window assembly
        assert Q.LIBRARY[name].kind == "read" and "has user_key == $u" in Q.LIBRARY[name].text, name


def test_rows_json_checks_parameters():
    t = Q.LIBRARY["find_space"]
    assert json.loads(Q.rows_json(t, [{"u": "a\"b\\u00e9 世界"}])) == [{"u": "a\"b\\u00e9 世界"}]
    with pytest.raises(ValueError):
        Q.rows_json(t, [{"u": "a", "x": 1}])
    with pytest.raises(ValueError):
        Q.rows_json(t, [{}])
    t2 = Q.LIBRARY["vector_recall_50"]
    rows = json.loads(Q.rows_json(t2, [{"u": "a"}], vectors={"q": [[0.5] * 1024]}))
    assert rows[0]["q"]["valueType"] == 'vector(1024, "float32")' and len(rows[0]["q"]["value"]) == 1024


# ------------------------------------------------------------------------------------------------ keywords
def test_query_terms_and_escaping():
    assert query_terms("What did I do with the Fox?") == ["fox"]
    assert query_terms("what did i do") == ["what", "did", "i", "do"]  # nothing but stopwords: keep them
    assert len(query_terms(" ".join("w%d" % i for i in range(1000)))) == 64
    expr = fts_expression("uabc", ['a"b', "NEAR"])
    assert expr == 'utok : "uabc" AND content : ("a""b" OR "NEAR")'


def test_keyword_index_isolation_and_repair(tmp_path):
    k = KeywordIndex(tmp_path / "kw.sqlite")
    assert k.add("alice", [("a1", "the red fox jumps"), ("a2", "a blue whale")]) == 2
    assert k.add("alice", [("a1", "the red fox jumps")]) == 0
    k.add("bob", [("b1", "the red fox jumps")])
    assert [m for m, _ in k.search("alice", "red fox")] == ["a1"]
    assert [m for m, _ in k.search("bob", "red fox")] == ["b1"]
    assert k.search("carol", "red fox") == []
    assert k.search("alice", 'fox" OR "whale') != []  # quotes cannot break out of the term
    assert k.search("alice", "*** ((( :::") == []
    k.delete(["a1"])
    assert k.missing(["a1", "a2"]) == {"a1"}
    assert k.add("alice", [("a1", "the red fox jumps"), ("a2", "a blue whale")]) == 1
    assert k.replace_all([("alice", [("a9", "green")])]) == {"users": 1, "rows": 1}
    assert k.count() == 1 and k.search("bob", "fox") == [] and [m for m, _ in k.search("alice", "green")] == ["a9"]
    assert k.integrity_check()
    k.close()


def test_keyword_index_unicode(tmp_path):
    k = KeywordIndex(tmp_path / "kw.sqlite")
    k.add("u", [("m1", "Ich war im Café in Zürich"), ("m2", "我喜欢猫 and dogs")])
    assert [m for m, _ in k.search("u", "cafe zurich")] == ["m1"]
    assert [m for m, _ in k.search("u", "我喜欢猫")] == ["m2"]
    k.close()


# ------------------------------------------------------------------------------------------------ embedder
def test_hash_embedder():
    h = HashEmbedder()
    v = h.embed(["I graduated in Business Administration", "What degree did I graduate in?", "a fox",
                 "I graduated in Business Administration"])
    assert v.shape == (4, 1024) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
    assert np.array_equal(v[0], v[3])
    assert v[0] @ v[1] > v[0] @ v[2]
    assert np.array_equal(h.embed_queries(["a fox"])[0], v[2])
    assert h.embed([]).shape == (0, 1024)
    assert np.isfinite(h.embed(["", "!!!"])).all()


def test_content_digest_definition():
    contents = ["b", "a", "a"]
    digests = sorted(hashlib.sha256(c.encode()).hexdigest() for c in contents)
    assert len(digests) == 3  # duplicates included
