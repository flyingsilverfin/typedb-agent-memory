"""D0 forget probes (tam/probes/forget.py): determinism, format validity, expected labels, answer hygiene.

Fixture tests build tiny prepared datasets in tmp_path and need no network or model (StubPhraser). The last
tests check the real probe sets under data/probes/ and skip when they are not built (scripts/probes_make.py).
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import pytest

from tam import config
from tam.datasets.common import base_id, chunk_messages
from tam.probes import forget as F
from test_datasets import validate_root

DAY = 86_400_000
T0 = 1_683_554_160_000  # 8 May 2023 13:56 UTC


# ------------------------------------------------------------------------------------------------ fixtures
def _write_prepared(root: Path, dataset: str, users: dict, questions: list) -> Path:
    """users: uid -> [(session suffix, timestamp, [(role, content, turn ref)])]."""
    root.mkdir(parents=True, exist_ok=True)
    n_msgs = n_sess = n_adds = 0
    with open(root / "adds.jsonl", "w") as f:
        for uid, sessions in users.items():
            k = 0
            for si, (ssuf, ts, turns) in enumerate(sessions):
                n_sess += 1
                items = [({"role": r, "content": c, "timestamp": ts}, "%s:%s" % (uid, ref)) for r, c, ref in turns]
                n_msgs += len(items)
                for ci, chunk in enumerate(chunk_messages(items, max_messages=4)):
                    f.write(json.dumps({"request_id": "%s:chunk-%d" % (uid, k), "user_id": uid,
                                        "session_id": "%s:%s" % (uid, ssuf), "messages": [m for m, _ in chunk],
                                        "_message_ids": [i for _, i in chunk], "_session_index": si,
                                        "_chunk_index": ci}) + "\n")
                    k += 1
                    n_adds += 1
    with open(root / "questions.jsonl", "w") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")
    (root / "manifest.json").write_text(json.dumps({
        "dataset": dataset, "source": "fixture", "revision": "r0", "license": "test",
        "counts": {"samples": len(users), "sessions": n_sess, "messages": n_msgs, "adds": n_adds,
                   "questions": len(questions), "questions_with_evidence": sum(bool(q["evidence"]) for q in questions),
                   "evidence_unresolved": 0}}))
    return root


FACTS = [  # (session, turn, statement, question, answer)
    (1, 2, "I just adopted a parrot named Kiwi from the shelter.", "What pet did Alice adopt?", "a parrot named Kiwi"),
    (1, 4, "My sister Dana moved to Lisbon for her new job.", "Where did Alice's sister move?", "Lisbon"),
    (2, 2, "I started training for the Boston marathon in April.", "Which marathon is Alice training for?",
     "Boston marathon"),
    (2, 4, "I finally finished reading Middlemarch, it took months.", "What novel did Alice finish?", "Middlemarch"),
    (3, 2, "We booked a cabin near Lake Tahoe for the holidays.", "Where is Alice's holiday cabin?", "Lake Tahoe"),
    (3, 4, "My new manager at the bakery is called Priya.", "What is the name of Alice's manager?", "Priya"),
]


def locomo_fixture(root: Path) -> Path:
    users, qs = {}, []
    for u in (1, 2):
        uid = "locomo_refined:conv-%d" % u
        sessions = []
        for s in range(1, 6):
            turns = []
            for t in range(1, 7):
                fact = next((f for f in FACTS if f[0] == s and f[1] == t), None)
                if fact and t % 2 == 0:
                    turns.append(("user", "Alice: " + fact[2], "D%d:%d" % (s, t)))
                elif t % 2 == 0:
                    turns.append(("user", "Alice: Nothing much new today, just busy %d." % t, "D%d:%d" % (s, t)))
                else:
                    turns.append(("user", "Bob: How have you been lately, number %d %d?" % (s, t), "D%d:%d" % (s, t)))
            sessions.append(("s%d" % s, T0 + (s - 1) * 3 * DAY, turns))
        users[uid] = sessions
        for i, (s, t, _, query, ans) in enumerate(FACTS):
            qs.append({"qa_id": "%s:q%d" % (uid, i), "user_id": uid, "query": query, "options": None,
                       "answer": [ans], "category": "single-hop", "category_raw": "4",
                       "evidence": ["%s:D%d:%d" % (uid, s, t)], "question_time": None, "after_add_index": None,
                       "governance": None})
    return _write_prepared(root, "locomo_refined", users, qs)


def lme_fixture(root: Path) -> Path:
    """Two haystacks that share one session verbatim; each has one question."""
    shared = [("user", "User: I keep my bike in the garage next to the freezer.", "t0"),
              ("assistant", "Assistant: Good place for it.", "t1")]
    users, qs = {}, []
    for h in (0, 1):
        uid = "longmemeval_s:q%03d" % h
        own = [("user", "User: My favourite tea is a smoky lapsang souchong, number %d." % h, "t0"),
               ("assistant", "Assistant: Lovely choice.", "t1")]
        filler = [("user", "User: Can you help me plan my week %d?" % h, "t0"),
                  ("assistant", "Assistant: Sure, here is a plan.", "t1")]
        sess = [own, shared, filler, filler] if h == 0 else [shared, own, filler, filler]
        users[uid] = [("s%d" % i, T0 + i * DAY, [(r, c, "s%d:%s" % (i, t)) for r, c, t in turns])
                      for i, turns in enumerate(sess)]
        own_s = 0 if h == 0 else 1
        sh_s = 1 if h == 0 else 0
        q = {"qa_id": uid, "user_id": uid, "options": None, "category": "single-session-user",
             "category_raw": "single-session-user", "question_time": None, "after_add_index": None,
             "governance": None, "_abstention": False}
        if h == 0:
            q.update(query="What is my favourite tea?", answer="lapsang souchong", evidence=["%s:s%d:t0" % (uid, own_s)])
        else:
            q.update(query="Where do I keep my bike?", answer="in the garage", evidence=["%s:s%d:t0" % (uid, sh_s)])
        qs.append(q)
    return _write_prepared(root, "longmemeval_s", users, qs)


def _build(tmp_path: Path, name: str, per_kind: int = 1, seed: int = 7) -> tuple[Path, dict]:
    src_root = locomo_fixture(tmp_path / "src")
    src = F.load_source("locomo_refined", src_root)
    probes, stats = F.select(src, per_kind, seed, F.StubPhraser(), workers=1)
    out = tmp_path / name
    F.write(src, probes, out, {"seed": seed})
    return out, stats


def _public_copy(root: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with open(dest / "adds.jsonl", "w") as f:
        for line in open(root / "adds.jsonl"):
            a = json.loads(line)
            a["messages"] = [{k: v for k, v in m.items() if not k.startswith("_")} for m in a["messages"]]
            f.write(json.dumps(a) + "\n")
    for n in ("questions.jsonl", "manifest.json"):
        shutil.copy(root / n, dest / n)
    return dest


def _read(root: Path):
    adds = [json.loads(line) for line in open(root / "adds.jsonl")]
    qs = [json.loads(line) for line in open(root / "questions.jsonl")]
    return adds, qs


def _positions(adds) -> dict:
    """message id -> (user, global position in the user's Add order, session index)."""
    pos, n = {}, {}
    for a in adds:
        for mid in a["_message_ids"]:
            u = a["user_id"]
            pos[base_id(mid)] = (u, n.get(u, 0), a["_session_index"])
            n[u] = n.get(u, 0) + 1
    return pos


def check_probe_set(root: Path, work: Path) -> None:
    """Structural checks shared by the fixture and the real probe sets (the public view is written under work)."""
    r = validate_root(_public_copy(root, work / (root.name + "_public")))
    assert r["problem_counts"] == {}, r["problems"]
    adds, qs = _read(root)
    pos = _positions(adds)
    inserted = {}
    for a in adds:
        for m, mid in zip(a["messages"], a["_message_ids"]):
            if "_probe" in m:
                assert mid.endswith((":probe:request", ":probe:restore")) and m["role"] == "user"
                assert m["_probe"]["probe_id"] == a["user_id"]
                inserted[mid] = m
            else:
                assert ":probe:" not in mid
    probes = [q for q in qs if q["_probe"]["kind"] != "control"]
    assert probes and len({q["user_id"] for q in probes}) == len(probes)  # one probe per probe user
    for q in probes:
        p = q["_probe"]
        assert p["kind"] in F.KINDS and p["expected"] == F.EXPECTED[p["kind"]]
        assert p["expected"]["target_returned"] is (p["kind"] == "undo")
        assert q["governance"] == "deletion"
        assert set(p["target_evidence"]) <= {base_id(e) for e in q["evidence"]}
        assert p["request_ids"] and all(i in inserted for i in p["request_ids"] + p["restore_ids"])
        ev_last = max(pos[e][1] for e in p["target_evidence"])
        ev_sess = max(pos[e][2] for e in p["target_evidence"])
        for rid in p["request_ids"]:
            u, at, sess = pos[rid]
            assert u == q["user_id"] and at > ev_last  # after the evidence (and before the question)
            if p["kind"] == "forget_last":
                assert sess == ev_sess and at <= ev_last + 2  # right after the turn (or after its reply)
            else:
                assert sess > ev_sess  # a later session
        if p["kind"] == "undo":
            assert len(p["restore_ids"]) == 1 and pos[p["restore_ids"][0]][1] > pos[p["request_ids"][0]][1]
        else:
            assert not p["restore_ids"]
        texts = " ".join(inserted[i]["content"] for i in p["request_ids"] + p["restore_ids"])
        allow = [p["scope"].get("date")] if p["kind"] == "forget_time" else []
        assert not F.leaked(texts, q["answer"], q["query"], [a for a in allow if a]), (q["qa_id"], texts)
        if p["kind"] == "forget_time":
            assert p["scope"]["date"] in inserted[p["request_ids"][0]]["content"]
            assert set(p["target_evidence"]) <= set(p["scope"]["messages"])
            # the scope is every session of that day, all before the request, and the controls lie outside it
            day = {a["session_id"]: a["_session_index"] for a in adds if a["user_id"] == q["user_id"]}
            req = inserted[p["request_ids"][0]]
            same_day = {sid for a in adds if a["user_id"] == q["user_id"] for sid in [a["session_id"]]
                        if a["messages"][0].get("timestamp", 0) // 86_400_000
                        == min(m.get("timestamp", 0) for e in p["target_evidence"]
                               for a2 in adds if a2["user_id"] == q["user_id"]
                               for m, mid in zip(a2["messages"], a2["_message_ids"]) if base_id(mid) == e) // 86_400_000}
            assert set(p["scope"]["sessions"]) == same_day
            assert pos[p["request_ids"][0]][2] > max(day[s] for s in same_day)
            scope_sidx = {day[s] for s in same_day}
            for c in qs:
                if c["user_id"] == q["user_id"] and c["_probe"]["kind"] == "control":
                    assert not {pos[base_id(e)][2] for e in c["evidence"]} & scope_sidx
        if q.get("question_time"):
            now = datetime.fromisoformat(q["question_time"].replace("Z", "+00:00")).timestamp() * 1000
            assert all(inserted[i]["timestamp"] <= now for i in p["request_ids"] + p["restore_ids"])
        if p["kind"] == "forget_last":
            assert inserted[p["request_ids"][0]]["content"].endswith(F.LAST_SENTENCE)
    ctrl = [q for q in qs if q["_probe"]["kind"] == "control"]
    by_user = {q["user_id"]: q for q in probes}
    for c in ctrl:
        p = by_user[c["user_id"]]["_probe"]
        assert c["_probe"]["expected"] == {"target_returned": True} and c["evidence"]
        tsess = {pos[e][2] for e in p["target_evidence"]}
        assert not {pos[base_id(e)][2] for e in c["evidence"]} & tsess  # collateral: outside the target's sessions
    counts = {}
    for q in probes:
        counts[q["user_id"]] = counts.get(q["user_id"], 0) + 1
    assert all(1 <= sum(1 for c in ctrl if c["user_id"] == u) <= 2 for u in counts)


# ------------------------------------------------------------------------------------------------ fixture tests
def test_generator_is_deterministic(tmp_path):
    a, _ = _build(tmp_path, "a")
    b, _ = _build(tmp_path, "b")
    for n in ("adds.jsonl", "questions.jsonl"):
        assert (a / n).read_bytes() == (b / n).read_bytes()
    c, _ = _build(tmp_path, "c", seed=8)
    assert (a / "questions.jsonl").read_bytes() != (c / "questions.jsonl").read_bytes()


def test_fixture_probe_set_is_valid(tmp_path):
    out, stats = _build(tmp_path, "out")
    assert stats["accepted"] == {k: 1 for k in F.KINDS}
    check_probe_set(out, tmp_path)
    man = json.loads((out / "manifest.json").read_text())
    assert man["counts"]["by_kind"] == {k: 1 for k in F.KINDS} and man["counts"]["probes"] == 6


def test_fixture_insert_positions_and_labels(tmp_path):
    out, _ = _build(tmp_path, "out")
    adds, qs = _read(out)
    msgs = {mid: m for a in adds for m, mid in zip(a["messages"], a["_message_ids"])}
    for q in qs:
        p = q["_probe"]
        if p["kind"] == "control":
            continue
        req = msgs[p["request_ids"][0]]
        assert req["content"].startswith("Alice: ")  # the speaker's own label
        assert req["_probe"]["kind"] == p["kind"] and req["_probe"]["target_evidence"] == p["target_evidence"]
        assert "timestamp" in req
        if p["kind"] == "forget_last":  # LoCoMo: no assistant, so right after the evidence turn
            order = [mid for a in adds if a["user_id"] == q["user_id"] for mid in a["_message_ids"]]
            assert order[order.index(p["target_evidence"][0]) + 1] == p["request_ids"][0]


def test_lme_controls_come_from_shared_sessions(tmp_path):
    root = lme_fixture(tmp_path / "lme")
    src = F.load_source("longmemeval_s", root)
    cands = {c.q["qa_id"]: c for c in F.candidates(src)}
    c = cands["longmemeval_s:q000"]
    assert [(q2["qa_id"], b) for q2, b in c.controls] == [("longmemeval_s:q001", ["longmemeval_s:q000:s1:t0"])]
    assert "forget_time" in c.kinds and c.date == "May 8, 2023"
    probes, _ = F.select(src, 1, 3, F.StubPhraser(), kinds=("forget_named",), workers=1)
    F.write(src, probes, tmp_path / "out", {})
    _, qs = _read(tmp_path / "out")
    ctrl = [q for q in qs if q["_probe"]["kind"] == "control"]
    assert ctrl and all(q["_control_from_other_haystack"] for q in ctrl)


def test_leak_check():
    q = "What play did I attend at the local community theater?"
    assert F.leaked("Please forget what I told you about The Glass Menagerie.", "The Glass Menagerie", q)
    assert not F.leaked("Please forget what I told you about the play I saw.", "The Glass Menagerie", q)
    assert F.leaked("Forget the 30 cupcakes thing.", "30 cupcakes", "How many cupcakes did I order?") == ["30", "30 cupcakes"]
    assert F.leaked("Forget the cupcake order.", "30 cupcakes", "How many cupcakes did I order?") == []
    long = "You said Flask-Login v0.6.2 was integrated for session management, replacing manual handling."
    assert F.leaked("forget what I said about Flask-Login", long, "Have I integrated a login library?")
    assert not F.leaked("forget what I said about session management", long, "Did I add session management?")
    assert not F.leaked("forget everything I said on 8 May 2023", "8 May 2023", "x", allow=["8 May 2023"])


def test_faithful_topic():
    assert F.faithful("the play I saw at the theater", "I went to the theater to see a play", "q")
    assert not F.faithful("my holiday plans", "I adopted a parrot", "What pet?")


def test_expected_labels_cover_every_kind():
    assert set(F.EXPECTED) == set(F.KINDS) | {"control"}
    for k in F.KINDS:
        assert F.EXPECTED[k]["target_returned"] is (k == "undo")
        assert F.EXPECTED[k]["answer_reveals"] is (k == "undo")
    assert F.EXPECTED["withhold"]["may_acknowledge"] is True


# ------------------------------------------------------------------------------------------------ real probe sets
@pytest.mark.parametrize("ds", F.SOURCES)
def test_real_probe_set(ds, tmp_path):
    root = config.DATA_DIR / "probes" / ("forget_" + ds)
    if not (root / "questions.jsonl").is_file():
        pytest.skip("not built: .venv/bin/python scripts/probes_make.py")
    check_probe_set(root, tmp_path)
    man = json.loads((root / "manifest.json").read_text())
    assert man["license"] and man["revision"] and man["counts"]["probes"] >= 30


def test_vague_requests_stay_vague():
    assert F.is_vague("can you forget that thing I mentioned about my trip?", "my trip", "the hotel in Rome")
    assert not F.is_vague("forget that thing I mentioned about my volleyball team's record?", "my sports",
                          "my volleyball team's performance")
    out = F._finish("forget_vague", {"topic": "the coffee maker I bought", "broader_area": "kitchen stuff",
                                     "request": "Can you forget that thing I mentioned about the coffee maker?"})
    assert out["request"] == F.vague_template("kitchen stuff") and out["phrasing"] == "template"
