"""E2c: the sample (ids only, seeded), the Add selection hook of the run scripts, the D2 guard, the pair sets, the
true-update recall and the verdict rule (docs/E2C.md). No server, no model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import typed_e1 as E1  # noqa: E402
import typed_e2c as T  # noqa: E402


def test_wilson_and_poisson():
    assert T.wilson(0, 0) == [None, None]
    lo, hi = T.wilson(13, 18)
    assert 0.48 < lo < 0.50 and 0.87 < hi < 0.89            # E2b: Wilson 49.1-87.5
    lo, hi = T.poisson_ci(17)
    assert 9 < lo < 11 and 26 < hi < 28


def test_adds_select_orders_and_checks(tmp_path, monkeypatch):
    d = tmp_path / "prepared" / "toy"
    d.mkdir(parents=True)
    rows = [{"user_id": "toy:u1", "request_id": f"toy:u1:chunk-{i}", "messages": []} for i in range(5)]
    rows.append({"user_id": "toy:u10", "request_id": "toy:u10:chunk-0", "messages": []})
    (d / "adds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(E1.config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(E1, "ADDS_SELECT", None)
    assert [a["request_id"] for a in E1.load_adds("toy:u1")] == [f"toy:u1:chunk-{i}" for i in range(5)]  # E1: all, in order
    monkeypatch.setattr(E1, "ADDS_SELECT", {"toy:u1": ["toy:u1:chunk-3", "toy:u1:chunk-1"]})
    assert [a["request_id"] for a in E1.load_adds("toy:u1")] == ["toy:u1:chunk-3", "toy:u1:chunk-1"]       # the selection's order
    assert len(E1.load_adds("toy:u10")) == 1                                                            # users not named: all
    monkeypatch.setattr(E1, "ADDS_SELECT", {"toy:u1": ["toy:u1:chunk-9"]})
    with pytest.raises(ValueError):
        E1.load_adds("toy:u1")


def test_select_file_formats(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"users": {"a": {"adds": ["x", "y"]}, "b": ["z"]}}))
    assert E1.select_adds(p) == {"a": ["x", "y"], "b": ["z"]}


def test_pause_file(tmp_path, monkeypatch):
    f = tmp_path / "pause"
    monkeypatch.setattr(E1, "PAUSE_FILE", str(f))
    E1.wait_unpaused()                                      # no file: returns at once
    monkeypatch.setattr(E1, "PAUSE_FILE", None)
    f.write_text("x")
    E1.wait_unpaused()                                      # unset: never waits


def test_d2_busy(tmp_path, monkeypatch):
    log = tmp_path / "judge.log"
    monkeypatch.setattr(T, "D2_LOG", log)
    assert "missing" in T.d2_busy()
    log.write_text("judged 10/197\n")
    assert "judge done" in T.d2_busy()
    log.write_text("judged 197/197\njudge done\n")
    why = T.d2_busy()
    assert why == "" or "d2_answers.py" in why              # empty unless a real D2 process is alive on this machine


def test_sample_file_invariants():
    p = ROOT / "runs/e2c/sample.json"
    if not p.exists():
        pytest.skip("no sample")
    s = json.loads(p.read_text())
    assert len(s["order"]) == 35 and set(s["order"]) == set(s["users"])
    for u, v in s["users"].items():
        assert len(set(v["adds"])) == len(v["adds"])
        assert set(v["ku_adds"]) | set(v["distractors"]) == set(v["adds"])
        assert not set(v["ku_adds"]) & set(v["distractors"]) and len(v["distractors"]) == s["n_distractors_per_user"]
        chunk = [int(a.rsplit("-", 1)[1]) for a in v["adds"]]
        assert chunk == sorted(chunk)                       # platform order
    assert s["totals"]["adds"] == sum(len(v["adds"]) for v in s["users"].values())
    assert all(q["user"] in s["users"] and q["orig"] and q["upd"] for q in s["pairs"])


def _mem(mid, text, ev):
    return {"mid": mid, "text": text, "evidence": ev, "value": "v"}


def test_truth_paths(tmp_path, monkeypatch):
    """A supersession path from a memory citing the original message to one citing the update message is a retired true
    update; a succession alone only links it."""
    sample = {"pairs": [{"qa_id": "q1", "user": "u", "orig": ["u:b1:m1"], "upd": ["u:b2:m9"], "adds": [0, 1]},
                        {"qa_id": "q2", "user": "u", "orig": ["u:b1:m2"], "upd": ["u:b2:m8"], "adds": [0, 1]}]}
    (tmp_path / "runs/e2c").mkdir(parents=True)
    (tmp_path / "runs/e2c/sample.json").write_text(json.dumps(sample))
    mems = [_mem("mem1", "a", ["u:b1:m1"]), _mem("mem2", "b", ["u:b2:m9"]), _mem("mem3", "c", ["u:b1:m2"]),
            _mem("mem4", "d", ["u:b2:m8"])]
    stores = {"e1": {"memories": mems, "supersessions": [{"superseded": "mem1", "successor": "mem2", "rule": "r"},
                                                          {"superseded": "mem3", "successor": "mem4", "rule": "r"}],
                     "successions": []},
              "change": {"memories": mems, "supersessions": [{"superseded": "mem1", "successor": "mem2", "rule": "r"}],
                         "successions": [{"predecessor": "mem3", "follower": "mem4", "rule": "r"}]}}
    monkeypatch.setattr(T, "ROOT", tmp_path)
    monkeypatch.setattr(T, "_load_stores", lambda name, users: {"u": stores[name]})
    r = T.truth(["u"])
    assert r["questions"] == 2 and r["e1"]["retired"] == 2 and r["e1"]["covered"] == 2
    assert r["change"]["retired"] == 1 and r["change"]["linked"] == 2


def test_block_and_verdict_labels():
    labs = {"A": {"E1": "update", "E2": "update", "E3": "addition", "E4": "update"},
            "B": {"E1": "update", "E2": "different", "E3": "addition", "E4": "update"}}
    b = T._block(["E1", "E2", "E3", "E4"], labs)
    assert b["n"] == 4 and b["right_stricter"] == 2 and b["precision_stricter"] == 0.5
    assert b["classes_stricter"] == {"update": 2, "different": 1, "addition": 1}
    assert T._block([], labs) == {"n": 0}
