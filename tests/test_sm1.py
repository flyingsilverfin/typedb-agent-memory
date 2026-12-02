from datetime import date
from tam.sm1 import tasks as T, link as L, lib


def test_last_json_and_pr1_ids():
    assert T.last_json('x {"a": 1} y {"ids": [2, 1]}') == {"ids": [2, 1]}
    assert T.pr1_ids('{"ids": [3, 1, 99]}', 30) == [1, 3]
    assert T.pr1_ids("no json", 30) is None


def test_vf1_verdict():
    assert T.vf1_verdict("Covered") == "covered"
    assert T.vf1_verdict("thinking...\nnot covered") == "not covered"


def test_dg_score_and_event_day():
    msgs = [{"text": "t", "day": date(2024, 3, 10)}, {"text": "t", "day": date(2024, 3, 20)}]
    txt = '{"events":[{"event":"a","message":"M1","time_words":""},{"event":"b","message":"M2","time_words":""}],"since_now":false}'
    r = T.dg_score(txt, msgs, "q", "10 days", "day", None)
    assert r["status"] == "ok" and r["value"] == 10 and r["pm1"]
    assert T.dg_score('{"events":[{"message":"M9","time_words":""}]}', msgs, "q", "10 days", "day", None)["status"] == "badmsg"
    one = '{"events":[{"event":"a","message":"M1","time_words":""}],"since_now":true}'
    assert T.dg_score(one, msgs, "q", "20 days", "day", date(2024, 3, 30))["value"] == 20


def test_parse_label_and_ranking():
    assert L.parse_label('{"label": "Update", "reason": "x"}') == "update"
    assert L.parse_label("garbage") is None
    assert L.parse_ranking('{"ranking": [2, 2, 5, 40]}', 30) == [2, 5]


def test_pair_rank_orders_model_picks_first():
    row = {"queries": [{"q_mid": "m1", "pool": [{"is_a": False}, {"is_a": False}, {"is_a": True}]}]}
    assert L.pair_rank(row, None) == 3
    assert L.pair_rank(row, {"m1": [3]}) == 1


def test_gate_is_read_only_and_returns_pair():
    ok, why = lib.guard_status()
    assert isinstance(ok, bool) and isinstance(why, str)
