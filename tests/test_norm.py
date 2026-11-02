"""N2: the value normaliser and the relation classifier on the Stage 3 error examples (no model, no server)."""
from __future__ import annotations

import pytest

from tam.norm.relate import classify, compare_atoms
from tam.norm.values import extract_atoms, facets, numbered_mentions, split_items


def mem(value, text, key="x|attr", said="2024-04-10", upos=0, tense="current", neg=False, card="one",
        kind="fact", start=None, mid="m"):
    return {"mid": mid, "value": value, "text": text, "key": key, "slot": key.split("#")[0], "stated": [said],
            "upos": upos, "tense": tense, "neg": neg, "card": card, "kind": kind,
            "start": start or {"label": said, "precision": "message", "source": "message"}}


def rel(a, b):
    a.setdefault("upos", 0)
    b["upos"] = max(b.get("upos", 0), a["upos"] + 1)
    return classify(facets(a), facets(b))


# ------------------------------------------------------------------------------------------------ values
@pytest.mark.parametrize("value,text,key,kind,show", [
    ("250ms", "The dashboard API response time is 250ms.", "api|response_time", "quantity", "q[0.25 s (time)]"),
    ("1400", "The page load time is now 1.4 seconds.", "site|load_time_after_ms", "quantity", "q[1.4 s (time)]"),
    ("180KB", "Images are 180KB.", "site|image_size", "quantity", "q[180000 byte (data)]"),
    ("165", "The project has reached 165 commits merged into main.", "p|commit_count", "quantity",
     "q[165 commit (count:commit)]"),
    ("$8,000", "The budget is $8,000.", "u|budget", "quantity", "q[8000 usd (money:usd)]"),
    ("85%", "Wants 85% coverage.", "u|coverage", "quantity", "q[85 % (percent)]"),
    ("3.11.2", "Craig is using Python 3.11.2.", "u|python_version", "version", "v[python 3.11.2]"),
    ("v5.3.0", "Using Bootstrap v5.3.0.", "s|framework", "version", "v[bootstrap 5.3.0]"),
    ("3.19.0", "Craig is using Marshmallow 3.19.0 for JSON schema validation.", "u|validation", "version",
     "v[marshmallow 3.19.0]"),
    ("April 5, 2024", "The deadline is April 5, 2024.", "s|deadline", "date", "d[2024-04-05/day]"),
    ("2024-04-21 15:00", "A call on April 21 at 3 PM.", "u|meeting", "date", "d[2024-04-21 15:00/minute]"),
    ("3 PM", "Plans to visit at 3 PM.", "u|visit_time", "clock", "t[15:00]"),
    ("completed", "Craig has completed the code review.", "s|review_status", "status", "status[done]"),
    ("yes", "Craig wants syntax highlighting.", "u|pref", "bool", "bool[true]"),
])
def test_value_atoms(value, text, key, kind, show):
    f = facets(mem(value, text, key))
    assert f.value_kind == kind
    assert [a.show() for a in f.atoms if a.role != "from"][0] == show


def test_unit_from_text_and_key():
    # a bare number takes its unit from the sentence, else from the key
    assert facets(mem("300", "Response time is 300ms.", "api|response_time")).atoms[0].unit == "s"
    assert facets(mem("300", "It improved.", "api|response_time_ms")).atoms[0].lo == pytest.approx(0.3)
    assert facets(mem("45", "Has 45 sources in Zotero.", "z|source_count")).atoms[0].dim == "count:source"


def test_transition_in_value_and_text():
    f = facets(mem("70% to 90%", "Accuracy improved from 70% to 90%.", "g|accuracy"))
    assert [a.role for a in f.atoms] == ["from", "to"]
    f = facets(mem("180", "Reduced image sizes from 300KB to 180KB.", "s|image_size_after_kb"))
    assert [(a.role, a.lo) for a in f.atoms] == [("from", 300000.0), ("to", 180000.0)]


def test_comparators_and_ranges():
    a, _ = extract_atoms("keep images under 200KB each")
    assert a[0].cmp == "<" and a[0].lo == 200000.0
    a, _ = extract_atoms("the probate takes 5-7 months")
    assert a[0].lo < a[0].hi and a[0].dim == "time"
    a, _ = extract_atoms("around 150ms")
    assert a[0].cmp == "~"


def test_polarity():
    assert facets(mem("never", "Craig has never implemented any Bootstrap components.", tense="ever")).polarity == "never"
    assert facets(mem("Kelly", "Crystal has never met Kelly at any book club event.")).polarity == "never"
    assert facets(mem("Allbirds", "Darryl is considering Allbirds despite never having worn them.")).polarity == "pos"
    assert facets(mem("tennis", "The user no longer plays tennis.", card="many", neg=True)).polarity == "neg"


def test_items_and_sequence_nouns():
    assert set(split_items("Flask, Jinja2, and Bootstrap 5.3")) == {"flask", "jinja2", "5.3 bootstrap"}
    assert split_items("1,200 calls") == ("1200 call",)
    assert numbered_mentions("Craig's first sprint ends; sprint 2 targets analytics") == {"sprint": {1, 2}}


# ------------------------------------------------------------------------------------------------ relations
def test_value_changed():
    assert rel(mem("2024-04-01", "Sprint 1 deadline is 2024-04-01.", "s|sprint_1_deadline"),
               mem("2024-04-05", "The new sprint deadline is April 5, 2024.", "s|sprint_1_deadline")).label == "update"
    assert rel(mem("150", "The repo has 150 commits and 12 branches merged.", "p|commit_count"),
               mem("165", "The repo has reached 165 commits merged.", "p|commit_count")).label == "update"
    assert rel(mem("Chicago", "Rachel moved to Chicago.", "rachel|city"),
               mem("suburbs", "Rachel moved back to the suburbs.", "rachel|city")).label == "update"
    assert rel(mem("GitHub Pages", "Craig deploys his site to GitHub Pages.", "s|host"),
               mem("Netlify", "Craig deploys with Netlify instead of GitHub Pages.", "s|host")).label == "update"
    assert rel(mem("5.3.0", "Using Bootstrap 5.3.0.", "s|bootstrap_version"),
               mem("5.3.1", "Upgrading Bootstrap from version 5.3.0 to 5.3.1.", "s|bootstrap_version")).label == "update"


def test_restated_or_refined():
    assert rel(mem("3.11", "Using Python 3.11.", "p|python_version"),
               mem("3.11.2", "Using Python 3.11.2.", "p|python_version")).label == "refinement"
    assert rel(mem("3.11.2", "Using Python 3.11.2.", "p|python_version"),
               mem("3.11", "Using Python 3.11.", "p|python_version")).label == "generalisation"
    assert rel(mem("1400", "Load time is now 1.4 seconds.", "s|load_time_ms"),
               mem("1400", "Load time is now 1400ms.", "s|load_time_ms")).label in ("identical", "equivalent")
    assert rel(mem("1.4s", "Load time is now 1.4 seconds.", "s|load_time"),
               mem("1400ms", "Load time is 1400ms.", "s|load_time")).label == "equivalent"
    assert rel(mem("180KB", "Images are 180KB.", "s|img"), mem("180KB", "Images are now 180KB.", "s|img")).label \
        == "identical"
    assert rel(mem("Marshmallow", "Craig wants to use Marshmallow for validation.", "p|validation"),
               mem("3.19.0", "Craig uses Marshmallow 3.19.0 for validation.", "p|validation")).label == "refinement"
    assert rel(mem("3.19.0", "Craig uses Marshmallow 3.19.0 for validation.", "p|validation"),
               mem("Marshmallow", "Craig wants to use Marshmallow for validation.", "p|validation")).label \
        == "generalisation"
    assert rel(mem("Jinja2, Bootstrap 5.3", "Uses Jinja2 and Bootstrap 5.3.", "p|stack"),
               mem("Flask, Jinja2, Bootstrap 5.3", "Uses Flask, Jinja2 and Bootstrap 5.3.", "p|stack")).label \
        == "refinement"
    # "semantic HTML5" then "WCAG 2.1 AA": nothing typed says it changed
    assert rel(mem("accessible and follows semantic HTML5 tag usage", "Craig wants the site accessible.", "s|a11y"),
               mem("WCAG 2.1 AA", "Craig wants to meet WCAG 2.1 AA for modals.", "s|a11y")).label != "update"
    assert rel(mem("Black", "Craig uses Black for formatting.", "u|fmt"),
               mem("flake8", "Craig uses flake8 6.0.0 for PEP8.", "u|fmt")).label == "unknown"


def test_unrelated_by_type():
    assert rel(mem("1.0", "Craig uses version 1.0 of the database schema.", "u|database_version"),
               mem("3.39", "Craig uses SQLite 3.39.", "u|database_version")).label == "unrelated"
    assert rel(mem("2024-03-31", "The first sprint targets completion by 2024-03-31.", "p|sprint_deadline"),
               mem("2024-04-19", "Sprint 2 targets analytics by April 19, 2024.", "p|sprint_deadline")).label \
        == "unrelated"
    assert rel(mem("200", "Keep image sizes under 200KB each.", "s|image_size_kb"),
               mem("45", "The profile image should be 150px by 150px and 45KB.", "s|image_size_kb")).label \
        == "unrelated"
    assert rel(mem("150ms", "The homepage response time is around 150ms.", "u|response_time"),
               mem("120ms", "DB query time was reduced from 450ms to 120ms.", "u|response_time")).label == "unrelated"
    assert rel(mem("Flask 2.3.1", "Uses Flask 2.3.1.", "p|framework"),
               mem("0.6.2", "Integrating Flask-Login v0.6.2.", "p|framework")).label == "unrelated"


def test_stale_restatement():
    a = mem("5.3.1", "Craig is upgrading Bootstrap from version 5.3.0 to 5.3.1.", "s|bootstrap_version")
    b = mem("5.3.0", "Craig is using Bootstrap 5.3.0.", "s|bootstrap_version")
    assert rel(a, b).label == "unknown" and rel(a, b).rule == "D-stale"


def test_polarity_order():
    pos = mem("Bootstrap v5.3.0", "Craig builds the site with Bootstrap v5.3.0.", "s|framework", upos=1)
    nev = mem("never", "Craig has never implemented any Bootstrap components.", "s|bootstrap", tense="ever", upos=5)
    assert classify(facets(pos), facets(nev)).label == "contradiction"          # never-claim after a positive
    nev2 = dict(nev, upos=0)
    assert classify(facets(nev2), facets(pos)).label == "update"                # positive after a never-claim
    dated = mem("2018-01-01", "Darryl met Kyle at a sneaker expo in 2018.", "kyle|meeting", upos=9, kind="event",
                start={"label": "2018", "precision": "year", "source": "explicit"})
    nev3 = mem("never", "Darryl has never met Kyle.", "kyle|meeting", tense="ever", upos=2)
    assert classify(facets(nev3), facets(dated)).label == "contradiction"        # the positive is dated earlier
    tennis = mem("tennis", "The user plays tennis.", "u|hobby=tennis", card="many")
    quit = mem("tennis", "The user no longer plays tennis.", "u|hobby=tennis", card="many", neg=True)
    assert rel(tennis, quit).label == "update"


def test_many_valued_and_events():
    assert rel(mem("tennis", "The user plays tennis.", "u|hobby", card="many"),
               mem("chess", "The user plays chess.", "u|hobby", card="many")).label == "addition"
    assert rel(mem("2024-05-03", "Attended a workshop on May 3.", "u|workshop", kind="event", card="many"),
               mem("2024-05-10", "Attended a workshop on May 10.", "u|workshop", kind="event", card="many")).label \
        == "addition"


def test_atom_comparison():
    (a,), _ = extract_atoms("1.4s")
    (b,), _ = extract_atoms("1.43s")
    assert compare_atoms(a, b) == "FINER"
    (a,), _ = extract_atoms("around 250ms")
    (b,), _ = extract_atoms("250ms")
    assert compare_atoms(a, b) == "FINER"


# ------------------------------------------------------------------------------------------------ v2
def test_v2_dates_are_occurrences_unless_moved():
    a = mem("2024-04-15", "Crystal is meeting Erica for dinner on 2024-04-15.", "u|meeting")
    b = mem("2024-05-23", "Crystal has scheduled a meeting with Erica on May 23, 2024.", "u|meeting", upos=1)
    assert classify(facets(a), facets(b), "v1").label == "update"
    assert classify(facets(a), facets(b), "v2").label == "addition"
    moved = mem("2024-04-22", "Darryl is moving the Zoom call to April 22.", "u|meeting", upos=1)
    assert classify(facets(a), facets(moved), "v2").label == "update"


def test_v2_target_vs_measured():
    a = mem("10:30 PM", "The user is trying to establish a consistent bedtime of 10:30 PM.", "u|bedtime")
    b = mem("30", "The user has reduced screen time by 30%.", "u|x")
    goal = mem("30%", "Crystal is trying to reduce passive constructions by 30%.", "u|passive")
    done = mem("35", "Crystal reduced passive voice by 35% using the Hemingway Editor.", "u|passive", upos=1)
    assert classify(facets(goal), facets(done), "v1").label == "update"
    assert classify(facets(goal), facets(done), "v2").label == "unrelated"


def test_v2_strings_need_a_strong_change_word():
    a = mem("coilovers", "The user is considering coilovers for the suspension.", "u|suspension")
    b = mem("track-focused", "The user is now looking at a new track-focused suspension.", "u|suspension", upos=1)
    assert classify(facets(a), facets(b), "v1").label == "update"
    assert classify(facets(a), facets(b), "v2").label != "update"
    rachel_a = mem("Chicago", "Rachel moved to Chicago.", "rachel|city")
    rachel_b = mem("suburbs", "Rachel moved back to the suburbs.", "rachel|city", upos=1)
    assert classify(facets(rachel_a), facets(rachel_b), "v2").label == "update"
