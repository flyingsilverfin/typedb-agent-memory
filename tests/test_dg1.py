from datetime import date, datetime
from tam.dg1.grammar import parse, evaluate, add_months
from tam.dg1.classify import classify
from tam.dg1.events import gold_numbers, compute, split_events

A = date(2023, 5, 25)

def test_relative():
    m = {x.phrase: x for x in parse("yesterday and two weeks ago and last week", A)}
    assert m["yesterday"].start == datetime(2023, 5, 24) and m["yesterday"].end == datetime(2023, 5, 25)
    assert m["two weeks ago"].expr == "anchor-P14D" and m["two weeks ago"].start == datetime(2023, 5, 11)
    assert m["last week"].start == datetime(2023, 5, 15) and m["last week"].end == datetime(2023, 5, 22)

def test_explicit_and_evaluate():
    (m,) = parse("on 7 May 2023", A)
    assert m.expr == "date(2023-05-07)" and evaluate(m.expr, A)[0] == datetime(2023, 5, 7)
    assert evaluate("anchor-P1D", A)[0] == datetime(2023, 5, 24)

def test_month_clamp_matches_typedb():
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)

def test_classify():
    assert classify("When did Sam go?") == "point"
    assert classify("How many days passed between A and B?") == "duration"
    assert classify("Which trip did I take first, A or B?") == "ordering"

def test_events_and_gold():
    assert gold_numbers("38 days. 39 days (including the last day) is also acceptable.") == [38, 39]
    assert compute(14, "week") == 2
    assert split_events("How many days passed between the A and the B?")[0] == "between"
