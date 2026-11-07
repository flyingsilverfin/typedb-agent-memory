"""DT1: the rule-based resolver of relative dates, the date extractor and the gold parser (no model, no server)."""
from datetime import date, datetime, timezone

import pytest

from tam.dt1 import dates as D
from tam.dt1 import resolver as R

WED = date(2023, 8, 9)      # a Wednesday


def labels(text, anchor=WED, kinds=None):
    return [(r.kind, r.precision, r.label) for r in R.resolve(text, anchor) if kinds is None or r.kind in kinds]


def test_day_expressions():
    assert labels("I went yesterday") == [("yesterday", "day", "8 August 2023")]
    assert labels("Last night was fun") == [("last_night", "day", "8 August 2023")]
    assert labels("the day before yesterday")[0][2] == "7 August 2023"
    assert labels("see you tomorrow")[0][2] == "10 August 2023"
    assert labels("two days ago")[0] == ("n_days_ago", "day", "7 August 2023")
    assert labels("10 days ago")[0][2] == "30 July 2023"


def test_last_weekday_is_strictly_before_and_keeps_precision():
    # Wednesday 9 Aug: last Friday is 4 Aug; last Wednesday is 2 Aug (not today)
    assert labels("last Friday")[0] == ("last_weekday", "day", "Friday 4 August 2023")
    assert labels("last Wednesday")[0][2] == "Wednesday 2 August 2023"
    # said on a Sunday, "last Friday" is two days earlier
    assert labels("last Friday", date(2023, 10, 22))[0][2] == "Friday 20 October 2023"
    # said on a Thursday, last Friday is the Friday of the previous week
    assert labels("last Friday", date(2023, 7, 27))[0][2] == "Friday 21 July 2023"


def test_week_expressions_are_monday_to_sunday():
    k, p, lab = labels("Last week I won")[0]
    assert (k, p) == ("last_week", "week")
    assert lab == "the week before 9 August 2023, 31 July 2023 to 6 August 2023"
    assert labels("two weeks ago")[0][2] == "2 weeks before 9 August 2023, the week of 24 July 2023 to 30 July 2023"
    assert labels("next week")[0][2].endswith("14 August 2023 to 20 August 2023")
    # not a week expression: "last week of July"
    assert labels("the last week of July") == []


def test_weekends():
    assert labels("last weekend", date(2023, 10, 20))[0][2].endswith("14 October 2023 to 15 October 2023")   # Friday
    assert labels("last weekend", date(2023, 7, 17))[0][2].endswith("15 July 2023 to 16 July 2023")          # Monday
    assert labels("last weekend", date(2023, 7, 22))[0][2].endswith("15 July 2023 to 16 July 2023")          # Saturday
    assert labels("last weekend", date(2023, 7, 23))[0][2].endswith("15 July 2023 to 16 July 2023")          # Sunday
    assert labels("this weekend", date(2022, 6, 3))[0][2] == "the weekend of 4 June 2022 to 5 June 2022"     # Friday
    assert labels("this weekend", date(2022, 8, 22))[0][2] == "the weekend of 27 August 2022 to 28 August 2022"


def test_months_years_seasons():
    assert labels("last month", date(2023, 4, 18))[0] == ("last_month", "month", "March 2023")
    assert labels("next month", date(2023, 8, 31))[0][2] == "September 2023"
    assert labels("last month", date(2023, 1, 5))[0][2] == "December 2022"
    assert labels("last year")[0] == ("last_year", "year", "2022")
    assert labels("three years ago", date(2022, 1, 21))[0][2] == "2019"
    assert labels("a year ago")[0][2] == "2022"
    assert labels("2 months ago")[0][2] == "June 2023"
    assert labels("last August", date(2023, 12, 8))[0][2] == "August 2023"
    assert labels("last summer", date(2023, 2, 4))[0][2] == "summer 2022"
    assert labels("last summer", date(2023, 12, 26))[0][2] == "summer 2023"
    assert labels("last summer", date(2023, 8, 11))[0][2] == "summer 2022"


def test_vague_stays_vague():
    assert labels("a few days ago")[0] == ("vague_ago", "approx", "a few days before 9 August 2023")
    assert labels("a couple of months ago")[0][2] == "a couple of months before August 2023"
    assert labels("a few years ago")[0][2] == "a few years before 2023"


def test_not_annotated_on_purpose():
    for t in ("today", "tonight", "this morning", "on Friday", "next Friday", "in two days", "recently",
              "the other day", "this week", "I may 5 times", "last sat down", "10 may need"):
        assert labels(t) == [], t


def test_completion_picks_the_year_nearest_the_anchor():
    assert labels("by May 15", date(2024, 3, 20))[0] == ("completion", "day", "15 May 2024")
    assert labels("on 5 January", date(2023, 12, 20))[0][2] == "5 January 2024"
    assert labels("May 6, 2023 stays") == []          # already has a year
    assert labels("14 March 2022 stays") == []


def test_annotate_inserts_after_the_phrase_and_is_idempotent():
    new, rs = R.annotate("I went yesterday and last week.", WED)
    assert new == ("I went yesterday [= 8 August 2023] and last week "
                   "[= the week before 9 August 2023, 31 July 2023 to 6 August 2023].")
    assert len(rs) == 2
    again, rs2 = R.annotate(new, WED)
    assert again == new and rs2 == []
    assert R.annotate("nothing here", WED) == ("nothing here", [])
    assert R.annotate("yesterday", None) == ("yesterday", [])


def test_annotate_item_follows_the_service_prefixes():
    content = ("[2023-08-09 20:06] Ann: Last night was great\nBob: yesterday too\n"
               "[2023-08-10 09:00] Ann: yesterday again")
    out, rs = R.annotate_item(content)
    lines = out.split("\n")
    assert lines[0].startswith("[2023-08-09 20:06] Ann: Last night [= 8 August 2023] was great")
    assert lines[1] == "Bob: yesterday [= 8 August 2023] too"
    assert lines[2] == "[2023-08-10 09:00] Ann: yesterday [= 9 August 2023] again"
    assert len(rs) == 3
    # text before any prefix has no anchor
    assert R.annotate_item("Ann: yesterday")[0] == "Ann: yesterday"


def test_anchor_date_and_shift_signature():
    ts = int(datetime(2023, 5, 8, 13, 56, tzinfo=timezone.utc).timestamp() * 1000)   # LoCoMo conv-26 session 1
    assert ts == 1683554160000
    assert R.anchor_date(ts) == date(2023, 5, 8)
    # BEAM-style date-only source: midnight UTC as stored; at UTC+8 the same wall-clock date would arrive at 16:00 UTC the day before
    mid = int(datetime(2024, 3, 15, tzinfo=timezone.utc).timestamp() * 1000)
    shifted = mid - 8 * 3_600_000
    assert not R.date_only_shifted([mid, mid])
    assert R.date_only_shifted([shifted, shifted - 86_400_000])
    assert R.anchor_date(shifted, shifted=True) == date(2024, 3, 15)
    assert not R.date_only_shifted([shifted, ts])              # a source with a time of day has no signature
    assert not R.date_only_shifted([])


def test_text_dates():
    t = D.text_dates("[2023-05-08 13:56] Ann: met on 7 May 2023, again May 9th, 2023 and on 12 June; March 2022; in 1999")
    assert date(2023, 5, 8) in t.days and date(2023, 5, 7) in t.days and date(2023, 5, 9) in t.days
    assert (6, 12) in t.md and (5, 7) not in t.md
    assert (2022, 3) in t.months and 1999 in t.years


@pytest.mark.parametrize("gold,kind", [
    ("7 May 2023", "day"), ("May 7, 2023", "day"), ("on 9 April, 2023", "day"), ("The week before 9 June 2023", "anchored"),
    ("The Friday before 14 August 2023", "anchored"), ("From July 31, 2023 to August 6, 2023", "range"),
    ("November 5-6, 2022", "range"), ("June 2023", "month"), ("September, 2023", "month"), ("2022", "year"),
    ("in summer 2022", "year"), ("13 August", "md"), ("4 years", "other"), ("10 years ago", "other"), ("sushi", "other"),
    ("A few days before May 24, 2023.", "anchored"), ("The 15April, 2022", "day"),
])
def test_parse_alt_kinds(gold, kind):
    assert D.parse_alt(gold).kind == kind


def test_gold_presence_and_summary():
    alts = D.parse_gold(["The week before 9 June 2023", "From May 29, 2023 to June 4, 2023"])
    assert D.gold_summary_kind(alts) == "range+anchored"
    plain = D.text_dates("[2023-06-09 19:55] Ann: last week was fun")
    ann = D.text_dates("[2023-06-09 19:55] Ann: last week [= the week before 9 June 2023, 29 May 2023 to 4 June 2023] was fun")
    assert D.gold_present(alts, plain) is False
    assert D.gold_present(alts, ann) is True
    assert D.gold_present(D.parse_gold(["sushi"]), ann) is None
    # an anchored alternative alone is never scored as an absolute date
    assert D.gold_present(D.parse_gold("The week before 9 June 2023"), plain) is None


# ---------------------------------------------------------------------------------------------- the answer-run script
def _script(name):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parent.parent / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_order_covers_strata_evenly():
    s = _script("dt1_answers")
    order = {"A": ["a%d" % i for i in range(8)], "B": ["b%d" % i for i in range(4)]}
    seq = s.merged_order({"A": 8, "B": 4}, order)
    assert len(seq) == 12 and sorted(q for _, q in seq) == sorted(order["A"] + order["B"])
    first6 = [st for st, _ in seq[:6]]
    assert first6.count("A") == 4 and first6.count("B") == 2      # any prefix keeps the 2:1 mix


def test_arm_items_on_annotates_relative_expressions_only():
    s = _script("dt1_answers")
    from tam.tier1.items import Item
    items = [Item("[2023-05-08 13:56] Ann: I went yesterday, on May 5 too", ["m1"], 0.1),
             Item("[2023-05-08 13:56] Bob: nothing to see", ["m2"], 0.1)]
    assert s.arm_items(items, "off") is items
    on = s.arm_items(items, "on")
    assert on[0].content == "[2023-05-08 13:56] Ann: I went yesterday [= 7 May 2023], on May 5 too"   # "completion" is off
    assert on[1].content == items[1].content and on[0].message_ids == ["m1"]


def test_bootstrap_and_sign_test():
    s = _script("dt1_answers")
    pairs = [("u%d" % (i // 8), 100.0 if (i % 8) < (i // 8) + 1 else 0.0) for i in range(40)]   # unequal clusters
    m, lo, hi = s.boot_diff(pairs, n_boot=500)
    assert abs(m - 100.0 * 15 / 40) < 1e-9 and lo < m < hi
    assert s.boot_diff([("u", 0.0)] * 6, n_boot=50) == (0.0, 0.0, 0.0)
    assert s.mcnemar(5, 0) == pytest.approx(0.0625) and s.mcnemar(0, 0) == 1.0
    assert s.prefill_s(1000) < s.prefill_s(1000, 4000) + s.prefill_s(4000)
