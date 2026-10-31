"""Dataset loaders: unit tests for the shared chunker/splitter, and contract validation of every prepared dataset.

The contract checks (docs/DATA_FORMAT.md) run over data/prepared/<name>/ for each dataset that has been prepared
with ``python scripts/prepare_datasets.py``; datasets not prepared are skipped.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from functools import lru_cache

import pytest

from tam import config
from tam.datasets import LOADERS, common
from tam.datasets.beam import _flatten_ids
from tam.datasets.common import (MAX_ADD_MESSAGES, MAX_ADD_WORDS, MAX_MESSAGE_CHARS, PreparedWriter, Question,
                                 chunk_messages, iter_json_array, render_message, split_labelled, word_count)
from tam.datasets.locomo_refined import normalise_evidence


# ===================================================================================== unit: splitter
def test_split_short_message_is_untouched():
    assert split_labelled("Caroline", "hello") == ["Caroline: hello"]


def test_split_cap_counts_the_label_exactly():
    text = "x" * (MAX_MESSAGE_CHARS - len("Ann: "))
    assert split_labelled("Ann", text) == ["Ann: " + text]           # exactly 8,000 with the label: one piece
    pieces = split_labelled("Ann", text + "y")                         # 8,001: two pieces
    assert len(pieces) == 2 and len(pieces[0]) == MAX_MESSAGE_CHARS and pieces[1] == "Ann: y"


def test_split_pieces_relabelled_and_lossless():
    text = "".join(chr(97 + i % 26) for i in range(25_000))
    pieces = split_labelled("Christina Baker", text)
    prefix = "Christina Baker: "
    assert all(p.startswith(prefix) and len(p) <= MAX_MESSAGE_CHARS for p in pieces)
    assert all(len(p) == MAX_MESSAGE_CHARS for p in pieces[:-1])
    assert "".join(p[len(prefix):] for p in pieces) == text


def test_split_without_label_and_degenerate_label():
    assert split_labelled(None, "a" * 8_001) == ["a" * 8_000, "a"]
    assert split_labelled("User", "") == ["User: "]
    with pytest.raises(ValueError):
        split_labelled("L" * 8_000, "text")


def test_split_counts_code_points_not_bytes():
    text = "é" * 7_994                                                  # 2 bytes each in UTF-8, 1 code point
    assert split_labelled("User", text) == ["User: " + text]


def test_render_ids_timestamps_and_system_role():
    [(msg, mid)] = render_message("assistant", "Assistant", "hi", None, "d:s:1")
    assert msg == {"role": "assistant", "content": "Assistant: hi"} and mid == "d:s:1"
    [(msg, _)] = render_message("system", "ignored", "You are...", 5, "d:s:2")
    assert msg == {"role": "user", "content": "user: You are...", "timestamp": 5}
    parts = render_message("user", "User", "z" * 20_000, 7, "d:s:3")
    assert [m for _, m in parts] == ["d:s:3#p1", "d:s:3#p2", "d:s:3#p3"]
    assert all(m["role"] == "user" and m["timestamp"] == 7 for m, _ in parts)
    with pytest.raises(ValueError):
        render_message("tool", "x", "y", None, "d:s:4")


# ===================================================================================== unit: chunker
def _msgs(*word_counts):
    return [({"role": "user", "content": " ".join(["w"] * n)}, f"id{i}") for i, n in enumerate(word_counts)]


def _sizes(chunks):
    return [len(c) for c in chunks]


def test_chunk_empty_and_single():
    assert chunk_messages([]) == []
    assert _sizes(chunk_messages(_msgs(5))) == [1]


def test_chunk_twenty_message_boundary():
    assert _sizes(chunk_messages(_msgs(*[1] * 20))) == [20]
    assert _sizes(chunk_messages(_msgs(*[1] * 21))) == [20, 1]
    assert _sizes(chunk_messages(_msgs(*[1] * 45))) == [20, 20, 5]


def test_chunk_word_boundary():
    assert _sizes(chunk_messages(_msgs(1000, 1000))) == [2]            # exactly 2,000 words fits
    assert _sizes(chunk_messages(_msgs(1000, 1000, 1))) == [2, 1]
    assert _sizes(chunk_messages(_msgs(600, 600, 600, 600))) == [3, 1]
    assert _sizes(chunk_messages(_msgs(*[150] * 20))) == [13, 7]        # words bind before the 20 messages


def test_chunk_oversized_message_stands_alone():
    assert _sizes(chunk_messages(_msgs(2500))) == [1]
    assert _sizes(chunk_messages(_msgs(10, 2500, 10))) == [1, 1, 1]
    assert _sizes(chunk_messages(_msgs(2500, 2500))) == [1, 1]


def test_chunk_keeps_order_and_ids():
    items = _msgs(*[700] * 7)
    flat = [i for c in chunk_messages(items) for _, i in c]
    assert flat == [i for _, i in items]


def test_word_count_is_whitespace_tokens():
    assert word_count("Caroline: a  b\nc\td ") == 5


# ===================================================================================== unit: helpers
def test_time_parsers_read_naive_times_as_utc():
    assert common.parse_locomo_time("1:56 pm on 8 May, 2023") == 1683554160000
    assert common.parse_locomo_time("12:09 am on 13 September, 2023") == 1694563740000
    assert common.parse_locomo_time("12:30 pm on 1 January, 2023") == 1672576200000
    assert common.parse_lme_time("2023/05/20 (Sat) 02:21") == 1684549260000
    assert common.parse_beam_anchor("March-15-2024") == 1710460800000
    assert common.ms_to_iso(1684549260000) == "2023-05-20T02:21:00Z"
    with pytest.raises(ValueError):
        common.parse_lme_time("2023-05-20 02:21")


@pytest.mark.parametrize("block", [1, 2, 3, 7, 64, 1 << 20])
def test_iter_json_array_streams_across_buffer_edges(tmp_path, block):
    items = [{"a": [1, 2, {"b": "x, ]"}]}, 12345, "str]ing", [], {}, None, 3.5, True]
    path = tmp_path / "a.json"
    path.write_text("  [\n" + " ,\n".join(json.dumps(i) for i in items) + "\n]\n")
    assert list(iter_json_array(path, block=block)) == items
    (tmp_path / "e.json").write_text("[ ]")
    assert list(iter_json_array(tmp_path / "e.json", block=block)) == []


def test_locomo_evidence_repair():
    assert normalise_evidence(["D1:3"]) == (["D1:3"], 0)
    assert normalise_evidence(["D8:6; D9:17", "D30:05"]) == (["D8:6", "D9:17", "D30:5"], 2)
    assert normalise_evidence(["D22:1 D22:2"]) == (["D22:1", "D22:2"], 1)
    assert normalise_evidence(["D"]) == (["D"], 0)


def test_beam_source_chat_ids_flatten():
    assert _flatten_ids([28]) == [28]
    assert _flatten_ids([20, 22, [70, 72], 20]) == [20, 22, 70, 72]
    assert _flatten_ids({"first_statement": [58], "second_statement": [24]}) == [58, 24]
    assert _flatten_ids(None) == [] and _flatten_ids([]) == []


def test_writer_resolves_evidence_and_counts_unresolved(tmp_path):
    w = PreparedWriter("toy", tmp_path)
    w.begin_user("toy:u1")
    rendered = render_message("user", "Ann", "x" * 9_000, 1, "toy:u1:a") + render_message("user", "Ann", "b", 1,
                                                                                          "toy:u1:b")
    w.add_session("toy:u1:s0", 0, rendered, 2)
    w.add_question(Question("q1", "?", "a", "cat", evidence=["toy:u1:a", "toy:u1:zzz"], extra={"_x": 1}))
    w.end_user()
    m = w.finish({"dataset": "toy"})
    q = json.loads((tmp_path / "questions.jsonl").read_text())
    assert q["evidence"] == ["toy:u1:a"] and q["_evidence_unresolved"] == ["toy:u1:zzz"] and q["_x"] == 1
    assert m["counts"]["evidence_unresolved"] == 1 and m["counts"]["split_parts"] == 2
    add = json.loads((tmp_path / "adds.jsonl").read_text())
    assert add["_message_ids"] == ["toy:u1:a#p1", "toy:u1:a#p2", "toy:u1:b"]


# ===================================================================================== contract validation
GOVERNANCE = {None, "knowledge_update", "contradiction", "deletion", "temporal"}
MANIFEST_KEYS = ("dataset", "source", "revision", "license", "prepared_at", "loader_version", "counts", "notes")
COUNT_KEYS = ("samples", "sessions", "messages", "adds", "questions", "questions_with_evidence",
              "evidence_unresolved")
QUESTION_KEYS = ("qa_id", "user_id", "query", "options", "answer", "category", "evidence", "question_time",
                 "after_add_index", "governance")
LME_SESSION_ID = re.compile(r"answer_(?:[0-9a-f]{8}|ultrachat)")


def _public(obj):
    """The non-underscore part of an Add: what the replay client actually sends."""
    if isinstance(obj, dict):
        return {k: _public(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [_public(v) for v in obj]
    return obj


@lru_cache(maxsize=None)
def validate(name: str) -> dict:
    """Contract check of data/prepared/<name> (cached: the big datasets are read once per session)."""
    return validate_root(config.DATA_DIR / "prepared" / name)


def validate_root(root) -> dict:
    """One streaming pass over a prepared directory; returns a dict of problem lists (empty = valid) and stats."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    problems: dict[str, list[str]] = defaultdict(list)
    leak_tokens: Counter = Counter()
    has_answer_hits = 0

    def bad(kind, msg):
        if len(problems[kind]) < 5:
            problems[kind].append(msg)
        problems[kind + "#n"].append("")

    request_ids: set[str] = set()
    all_mids: set[str] = set()
    user_mids: dict[str, set[str]] = defaultdict(set)
    finished_users: set[str] = set()
    user = None
    last = None  # (session_index, chunk_index, chunk number, session_id, n messages, words)
    sessions = adds = messages = 0
    for line_no, line in enumerate(open(root / "adds.jsonl", encoding="utf-8"), start=1):
        add = json.loads(line)
        where = f"adds.jsonl:{line_no}"
        adds += 1
        pub = _public(add)
        if set(pub) != {"request_id", "user_id", "session_id", "messages"}:
            bad("add_keys", f"{where}: {sorted(pub)}")
        for k in ("request_id", "user_id", "session_id"):
            if not isinstance(add.get(k), str) or not add.get(k):
                bad("ids", f"{where}: {k}")
        blob = json.dumps(pub, ensure_ascii=False)
        has_answer_hits += blob.count("has_answer")
        leak_tokens.update(re.findall(r"answer_\w*", blob))
        for k in ("request_id", "user_id", "session_id"):
            if "answer_" in add[k] or "_abs" in add[k]:
                bad("label_in_ids", f"{where}: {add[k]}")
        if add["request_id"] in request_ids:
            bad("duplicate_request_id", f"{where}: {add['request_id']}")
        request_ids.add(add["request_id"])
        msgs, mids = add.get("messages") or [], add.get("_message_ids") or []
        if not msgs or len(msgs) != len(mids):
            bad("message_ids", f"{where}: {len(msgs)} messages, {len(mids)} ids")
        if len(msgs) > MAX_ADD_MESSAGES:
            bad("too_many_messages", f"{where}: {len(msgs)}")
        words = [word_count(m.get("content", "")) for m in msgs]
        if sum(words) > MAX_ADD_WORDS and not (len(msgs) == 1 and words[0] > MAX_ADD_WORDS):
            bad("too_many_words", f"{where}: {sum(words)} words in {len(msgs)} messages")
        for m, mid in zip(msgs, mids, strict=False):  # length mismatch is reported above
            messages += 1
            if set(m) - {"role", "content", "timestamp"} or m.get("role") not in ("user", "assistant"):
                bad("message_shape", f"{where}: {sorted(m)} role={m.get('role')}")
            c = m.get("content")
            if not isinstance(c, str) or not c.strip():
                bad("empty_content", f"{where}: {mid}")
            elif len(c) > MAX_MESSAGE_CHARS:
                bad("message_too_long", f"{where}: {mid} {len(c)}")
            if "timestamp" in m and (not isinstance(m["timestamp"], int) or isinstance(m["timestamp"], bool)):
                bad("timestamp", f"{where}: {mid}")
            if mid in all_mids:
                bad("duplicate_message_id", f"{where}: {mid}")
            all_mids.add(mid)
            user_mids[add["user_id"]].add(common.base_id(mid))
        # split parts: consecutive, same role and label, every part but the last full
        for i, mid in enumerate(mids):
            if "#p" in mid and not mid.endswith("#p1"):
                base, n = mid.rsplit("#p", 1)
                prev = mids[i - 1] if i else None
                if prev != f"{base}#p{int(n) - 1}" and i:
                    bad("split_order", f"{where}: {mid} after {prev}")
                if i and prev == f"{base}#p{int(n) - 1}":
                    if len(msgs[i - 1]["content"]) != MAX_MESSAGE_CHARS or msgs[i - 1]["role"] != msgs[i]["role"]:
                        bad("split_shape", f"{where}: {mid}")
        # order: users contiguous; sessions in order; chunks numbered; each chunk boundary forced by the rule
        u = add["user_id"]
        chunk_no = int(add["request_id"].rsplit("chunk-", 1)[1]) if "chunk-" in add["request_id"] else -1
        if u != user:
            if u in finished_users:
                bad("user_not_contiguous", f"{where}: {u}")
            if user is not None:
                finished_users.add(user)
            user, last = u, None
            if chunk_no != 0:
                bad("chunk_numbering", f"{where}: first chunk of {u} is {chunk_no}")
        si, ci = add.get("_session_index"), add.get("_chunk_index")
        if last is None:
            sessions += 1
            if ci != 0:
                bad("chunk_index", f"{where}: {ci}")
        else:
            if chunk_no != last[2] + 1:
                bad("chunk_numbering", f"{where}: {chunk_no} after {last[2]}")
            if si == last[0]:
                if add["session_id"] != last[3] or ci != last[1] + 1:
                    bad("session_split", f"{where}: session {si} chunk {ci}")
                elif not (last[4] >= MAX_ADD_MESSAGES or last[5] + words[0] > MAX_ADD_WORDS):
                    bad("chunk_not_maximal", f"{where}: previous chunk had {last[4]} msgs/{last[5]} words")
            else:
                sessions += 1
                if si is None or last[0] is None or si <= last[0] or ci != 0 or add["session_id"] == last[3]:
                    bad("session_order", f"{where}: session {si} after {last[0]}, chunk {ci}")
        last = (si, ci, chunk_no, add["session_id"], len(msgs), sum(words))

    qa_ids: set[str] = set()
    questions = with_evidence = unresolved = 0
    for line_no, line in enumerate(open(root / "questions.jsonl", encoding="utf-8"), start=1):
        q = json.loads(line)
        where = f"questions.jsonl:{line_no}"
        questions += 1
        missing = [k for k in QUESTION_KEYS if k not in q]
        if missing:
            bad("question_keys", f"{where}: missing {missing}")
            continue
        if q["qa_id"] in qa_ids:
            bad("duplicate_qa_id", f"{where}: {q['qa_id']}")
        qa_ids.add(q["qa_id"])
        if not isinstance(q["query"], str) or not q["query"].strip():
            bad("empty_query", where)
        if q["options"] is not None and not (isinstance(q["options"], list)
                                             and all(isinstance(o, str) for o in q["options"])):
            bad("options", where)
        if q["governance"] not in GOVERNANCE:
            bad("governance", f"{where}: {q['governance']}")
        if q["user_id"] not in user_mids:
            bad("question_user_without_adds", f"{where}: {q['user_id']}")
        for e in q["evidence"]:
            if e not in user_mids.get(q["user_id"], ()):
                bad("evidence_unresolved", f"{where}: {e}")
        with_evidence += bool(q["evidence"])
        unresolved += len(q.get("_evidence_unresolved") or [])

    c = manifest["counts"]
    stats = {"samples": len(user_mids), "sessions": sessions, "messages": messages, "adds": adds,
             "questions": questions, "questions_with_evidence": with_evidence, "evidence_unresolved": unresolved}
    for k, v in stats.items():
        if c.get(k) != v:
            bad("manifest_counts", f"{k}: manifest {c.get(k)} vs files {v}")
    return {"manifest": manifest, "problems": {k: v for k, v in problems.items() if not k.endswith("#n")},
            "problem_counts": {k[:-2]: len(v) for k, v in problems.items() if k.endswith("#n")},
            "leak_tokens": dict(leak_tokens), "has_answer_hits": has_answer_hits}


def _prepared(name):
    root = config.DATA_DIR / "prepared" / name
    if not all((root / f).is_file() for f in ("adds.jsonl", "questions.jsonl", "manifest.json")):
        pytest.skip(f"prepared-data contract check skipped: {root} has no prepared {name} "
                    f"(run: python scripts/prepare_datasets.py {name}); the fixture tests still cover the loader")
    return validate(name)


def _check(result, *kinds):
    found = {k: (result["problem_counts"][k], result["problems"][k]) for k in kinds if k in result["problems"]}
    assert not found, found


DATASETS = list(LOADERS)


@pytest.mark.parametrize("name", DATASETS)
def test_manifest(name):
    m = _prepared(name)["manifest"]
    assert all(k in m for k in MANIFEST_KEYS), [k for k in MANIFEST_KEYS if k not in m]
    assert m["dataset"] == name and m["revision"] and isinstance(m["notes"], list)
    assert all(isinstance(m["counts"].get(k), int) for k in COUNT_KEYS)
    if m["counts"]["evidence_unresolved"]:
        assert any("did not resolve" in n for n in m["notes"])


@pytest.mark.parametrize("name", DATASETS)
def test_add_shape(name):
    _check(_prepared(name), "add_keys", "ids", "message_ids", "message_shape", "empty_content", "timestamp")


@pytest.mark.parametrize("name", DATASETS)
def test_add_limits(name):
    _check(_prepared(name), "too_many_messages", "too_many_words", "message_too_long", "split_order", "split_shape")


@pytest.mark.parametrize("name", DATASETS)
def test_add_order_and_ids(name):
    _check(_prepared(name), "duplicate_request_id", "duplicate_message_id", "user_not_contiguous",
           "chunk_numbering", "chunk_index", "session_split", "session_order", "chunk_not_maximal")


@pytest.mark.parametrize("name", DATASETS)
def test_questions(name):
    _check(_prepared(name), "question_keys", "duplicate_qa_id", "empty_query", "options", "governance",
           "question_user_without_adds", "evidence_unresolved")


@pytest.mark.parametrize("name", DATASETS)
def test_manifest_counts_match_files(name):
    _check(_prepared(name), "manifest_counts")


@pytest.mark.parametrize("name", DATASETS)
def test_no_label_leak_in_add_payload(name):
    """Grep the non-underscore Add payload for LongMemEval's label markers.

    ``has_answer`` must never appear. ``answer_`` may appear only as identifiers that occur in the source text
    itself (LongMemEval has ``answer_start``/``answer_end`` in code), never in ids and never shaped like an
    evidence session id (``answer_<8 hex>``).
    """
    r = _prepared(name)
    assert r["has_answer_hits"] == 0
    _check(r, "label_in_ids")
    allowed = set(r["manifest"].get("leak_check", {}).get("answer_tokens_in_source_text", {}))
    assert not {t for t in allowed if LME_SESSION_ID.fullmatch(t) or LME_SESSION_ID.match(t)}
    unexpected = {t: n for t, n in r["leak_tokens"].items() if t not in allowed}
    assert not unexpected, unexpected


# ===================================================================================== fixture end-to-end
# Tiny synthetic raw inputs in each source's format (tests/fixtures/), run through the real loaders' build step.
# These never need downloads or prepared data, so they cannot pass vacuously.
from pathlib import Path  # noqa: E402

from tam import datasets  # noqa: E402
from tam.datasets import beam, locomo_refined, longmemeval_s  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"


def _read(root):
    adds = [json.loads(line) for line in (root / "adds.jsonl").read_text().splitlines()]
    qs = {q["qa_id"]: q for q in map(json.loads, (root / "questions.jsonl").read_text().splitlines())}
    manifest = json.loads((root / "manifest.json").read_text())
    msgs = {mid: m for a in adds for m, mid in zip(a["messages"], a["_message_ids"], strict=True)}
    return adds, qs, manifest, msgs


def _valid(root):
    r = validate_root(root)
    assert not r["problems"], r["problems"]
    return r


def _build_locomo(tmp_path, **kw):
    d = FIXTURES / "locomo_refined"
    out = tmp_path / kw.get("add_shape", "default")
    locomo_refined.build(d / "conversations.jsonl", d / "questions.jsonl", out, **kw)
    return out


def test_fixture_locomo_alluser_is_default_and_renders_captions(tmp_path):
    out = _build_locomo(tmp_path)
    _valid(out)
    adds, qs, manifest, msgs = _read(out)
    assert manifest["add_shape"] == "alluser" and "alluser" in manifest["notes"][0]
    assert {m["role"] for m in msgs.values()} == {"user"}
    u = "locomo_refined:conv-1"
    assert msgs[f"{u}:D1:1"]["content"] == "Ann: Hi Bob! I adopted a dog named Rex yesterday."
    assert msgs[f"{u}:D1:2"]["content"].startswith("Bob: ")
    assert msgs[f"{u}:D1:3"]["content"] == "Ann: Here he is. [shares a photo: a photo of a small brown dog on a sofa]"
    assert msgs[f"{u}:D1:4"]["content"].endswith("[shares a photo: a photo of a painting of a lake]")  # no URL
    assert "example.org" not in (out / "adds.jsonl").read_text() and "brown puppy" not in (out / "adds.jsonl").read_text()
    assert msgs[f"{u}:D1:1"]["timestamp"] == 1683554160000 and msgs[f"{u}:D2:1"]["timestamp"] == 1694563740000
    assert [len(a["messages"]) for a in adds] == [4, 20, 2]           # session 2 (22 turns) -> 20 + 2
    assert qs[f"{u}:q0"]["category"] == "temporal" and qs[f"{u}:q0"]["governance"] == "temporal"
    assert qs[f"{u}:q2"]["evidence"] == [f"{u}:D1:4", f"{u}:D2:3"]    # 'D1:4; D2:03' repaired
    assert qs[f"{u}:q3"]["evidence"] == [] and qs[f"{u}:q3"]["_evidence_unresolved"] == [f"{u}:D"]
    assert manifest["counts"]["evidence_unresolved"] == 1 and qs[f"{u}:q1"]["_multimodal"] is True


def test_fixture_locomo_official_shape_changes_roles_only(tmp_path):
    a_out, o_out = _build_locomo(tmp_path, add_shape="alluser"), _build_locomo(tmp_path, add_shape="official")
    _valid(o_out)
    a_adds, a_qs, _, _ = _read(a_out)
    o_adds, o_qs, o_manifest, o_msgs = _read(o_out)
    assert o_manifest["add_shape"] == "official"
    assert o_msgs["locomo_refined:conv-1:D1:1"]["role"] == "user"
    assert o_msgs["locomo_refined:conv-1:D1:2"]["role"] == "assistant"

    def without_roles(adds):
        return [{**a, "messages": [{k: v for k, v in m.items() if k != "role"} for m in a["messages"]]} for a in adds]
    assert without_roles(a_adds) == without_roles(o_adds) and a_qs == o_qs
    assert locomo_refined.input_fingerprint("alluser") != locomo_refined.input_fingerprint("official")
    with pytest.raises(ValueError):
        locomo_refined.build(FIXTURES / "locomo_refined" / "conversations.jsonl",
                             FIXTURES / "locomo_refined" / "questions.jsonl", tmp_path / "x", add_shape="native")


def test_fixture_longmemeval_labels_evidence_and_no_label_leak(tmp_path):
    out = tmp_path / "lme"
    longmemeval_s.build(FIXTURES / "longmemeval_s" / "longmemeval_s_cleaned.json", out)
    r = _valid(out)
    adds, qs, manifest, msgs = _read(out)
    u0, u1 = "longmemeval_s:q000", "longmemeval_s:q001"
    assert msgs[f"{u0}:s1:t0"] == {"role": "user", "content": "User: I just moved from Porto to Lisbon for work.",
                                   "timestamp": 1684659600000}
    assert msgs[f"{u0}:s1:t1"]["content"].startswith("Assistant: Welcome")
    assert msgs[f"{u0}:s2:t0"] == {"role": "user", "content": "user: You are a helpful coding assistant.",
                                   "timestamp": 1685039400000}               # system -> role user, label "user"
    assert f"{u0}:s2:t2" not in msgs and manifest["counts"]["empty_turns_skipped"] == 1
    parts = [mid for mid in msgs if mid.startswith(f"{u0}:s2:t3#p")]
    assert parts == [f"{u0}:s2:t3#p1", f"{u0}:s2:t3#p2"] and all(len(msgs[p]["content"]) <= 8000 for p in parts)
    q0, q1 = qs[u0], qs[u1]
    assert q0["evidence"] == [f"{u0}:s1:t0", f"{u0}:s1:t1"] and q0["_evidence_sessions"] == [f"{u0}:s1"]
    assert q0["governance"] == "knowledge_update" and q0["question_time"] == "2023-06-02T10:00:00Z"
    assert q1["evidence"] == [] and q1["_abstention"] is True and q1["answer"] == 3
    assert q1["_source_id"] == "tmpfix002_abs" and q1["governance"] == "temporal"
    assert manifest["counts"]["source_turns"] == 14 and manifest["counts"]["unique_source_turns"] == 12  # shared
    # the non-underscore payload: no has_answer, no answer_<id> session ids, no _abs, only natural tokens
    public = json.dumps([_public(a) for a in adds])
    for leak in ("has_answer", "answer_deadbeef", "answer_cafebabe", "deadbeef", "_abs", "sharegpt_shared"):
        assert leak not in public, leak
    assert r["leak_tokens"] == {"answer_start": 1}
    assert manifest["leak_check"]["answer_tokens_in_source_text"] == {"answer_start": 1}


def _beam_convs():
    d = FIXTURES / "beam" / "1"
    return [("1", {"chat": d / "chat.json", "questions": d / "probing_questions.json", "spec": d / "main_spec.txt"})]


def test_fixture_beam_persona_labels_and_ambiguous_restarted_ids(tmp_path):
    out = tmp_path / "beam"
    beam.BEAM_100K.build(_beam_convs(), out)
    _valid(out)
    adds, qs, manifest, msgs = _read(out)
    u = "beam_100k:conv-1"
    assert manifest["markers"] == "keep"
    assert msgs[f"{u}:b1:m0"] == {"role": "user", "timestamp": 1710460800000,
                                  "content": "Dana Fixture: I'm planning a bake sale and ordered 24 cupcakes. ->-> 1,1"}
    assert msgs[f"{u}:b1:m1"]["content"] == "Assistant: Great, 24 cupcakes it is."
    assert msgs[f"{u}:b2:m0"]["timestamp"] == 1712275200000                  # batch 2 anchor, ids restart at 0
    ku = qs[f"{u}:knowledge_update:0"]
    assert ku["evidence"] == [] and ku["_evidence_ambiguous"] == [[f"{u}:b1:m0", f"{u}:b2:m0"]]
    assert ku["governance"] == "knowledge_update" and ku["answer"] == "30 cupcakes"
    eo = qs[f"{u}:event_ordering:0"]
    assert eo["evidence"] == [f"{u}:b1:m4"] and eo["_evidence_ambiguous"] == [[f"{u}:b1:m1", f"{u}:b2:m1"]]
    assert qs[f"{u}:contradiction_resolution:0"]["governance"] == "contradiction"
    assert qs[f"{u}:abstention:0"]["_abstention"] is True and qs[f"{u}:abstention:0"]["evidence"] == []
    assert qs[f"{u}:information_extraction:0"]["_evidence_unresolved"] == [f"{u}:m99"]
    c = manifest["counts"]
    assert c["evidence_ambiguous"] == 3 and c["evidence_unresolved"] == 1
    assert any("restart BEAM's message ids" in n for n in manifest["notes"])


def test_fixture_beam_strip_markers(tmp_path):
    out = tmp_path / "beam_strip"
    beam.BEAM_100K.build(_beam_convs(), out, markers="strip")
    _valid(out)
    _, _, manifest, msgs = _read(out)
    u = "beam_100k:conv-1"
    assert manifest["markers"] == "strip" and not any("->->" in m["content"] for m in msgs.values())
    assert msgs[f"{u}:b1:m0"]["content"] == "Dana Fixture: I'm planning a bake sale and ordered 24 cupcakes."
    assert msgs[f"{u}:b1:m2"]["content"] == "Dana Fixture: Also, I never bake bread."
    assert msgs[f"{u}:b2:m2"]["content"] == "Dana Fixture: Here is my bread recipe\nflour, water, salt"
    assert beam.BEAM_100K.input_fingerprint("keep") != beam.BEAM_100K.input_fingerprint("strip")
    with pytest.raises(ValueError):
        beam.BEAM_100K.build(_beam_convs(), tmp_path / "x", markers="drop")


@pytest.mark.parametrize("text,expected", [
    ("Plan it? ->-> 1,1", "Plan it?"),
    ("x ->-> 2,22, 24", "x"),
    ("y ->-> 1,5)", "y"),
    ("z ->-> 6,N/A", "z"),
    ("w ->-> 7,Financial & Budget:Cooking Investment", "w"),
    ("a ->-> 1,(N/A, but related to x)", "a"),
    ("q? ->-> 7,9Please respond only in English.\nAssistant", "q? Please respond only in English.\nAssistant"),
    ("code ->-> 3,8\n```python\nx = 1", "code\n```python\nx = 1"),
    ("no marker -> here", "no marker -> here"),
])
def test_beam_strip_markers_variants(text, expected):
    assert beam.strip_markers(text) == expected


def test_beam_persona_regex():
    spec = "USER PROFILE:\n    • Name: Craig Baker\n    • Age: 49 years old\n"
    assert beam._PERSONA.search(spec).group(1).strip() == "Craig Baker"
    assert beam._PERSONA.search("• Name: Jamie Perez · Age 25").group(1).strip() == "Jamie Perez"


def test_prepare_rejects_unknown_options():
    with pytest.raises(ValueError):
        datasets.prepare("longmemeval_s", add_shape="alluser")
    with pytest.raises(ValueError):
        datasets.prepare("beam_1m", add_shape="alluser")
