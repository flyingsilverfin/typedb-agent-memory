from datetime import date
import numpy as np
from tam.dg2.core import make_candidates, solve_pair, clean_phrase, gate_stats, pick_tau, question_period

A = date(2023, 5, 25)

def test_candidates_dated_sentences_and_fallback():
    c = make_candidates("m1", "I like tea. I went hiking yesterday. Nothing else.", A)
    kinds = [x["kind"] for x in c]
    assert kinds == ["sent", "msg"] and c[0]["day"] == date(2023, 5, 24) and c[1]["day"] == A

def _c(days):
    return [dict(mid=f"m{i}", text=f"t{i}", day=d, lo=d, hi=d, kind="sent") for i, d in enumerate(days)]

def test_order_constraint_after():
    c = _c([date(2023, 5, 1), date(2023, 5, 11), date(2023, 4, 20)])
    sA = np.array([.9, .1, .1]); sB = np.array([.1, .5, .8])     # unconstrained best B is index 2 (before A)
    s = solve_pair(c, sA, sB, "beforeafter", "day", "how many days after the trip did I move?", None)
    assert s["status"] == "ok" and (s["i"], s["j"]) == (0, 1) and s["val"] == 10

def test_size_cap_and_period_and_gate():
    c = _c([date(2020, 1, 1), date(2023, 5, 1)])
    s = solve_pair(c, np.array([1., 0.]), np.array([0., 1.]), "between", "day", "q", None)
    assert s["status"] == "nopair"                              # 1216 days exceeds the day cap
    assert question_period("in March 2023", A) == (date(2023, 3, 1), date(2023, 3, 31))
    rows = [dict(ok=True, margin=m, right=r) for m, r in [(.0, False), (.05, True), (.06, True)]]
    assert gate_stats(rows, .03)["precision"] == 1.0 and pick_tau(rows) == 0.005

def test_clean_phrase():
    assert clean_phrase("the day when I bought a laptop") == "bought a laptop"
