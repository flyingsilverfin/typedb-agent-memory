"""The typed layer's resolver on hand-built cases (no model, no TypeDB). Run: .venv/bin/python -m pytest
tests/test_typed_resolve.py -q"""
from __future__ import annotations

import datetime as dt

from tam.typed.resolve import (MessageRef, Statement, TypedStore, explicit_span, norm_slot, norm_value,
                               utterance_span)


class Conv:
    """A user's message stream: say(date) -> one Add with one message; returns (msgs, add_index)."""

    def __init__(self, user_names=()):
        self.store = TypedStore("u1", user_names)
        self.upos = 0
        self.adds = 0

    def add(self, date: str, statements: list[Statement], n_msgs: int = 1):
        t = dt.datetime.fromisoformat(date).replace(tzinfo=dt.timezone.utc)
        msgs = []
        for _ in range(n_msgs):
            msgs.append(MessageRef(f"m{self.upos}", t, self.upos))
            self.upos += 1
        log = self.store.apply(statements, msgs, add_index=self.adds)
        self.adds += 1
        return log

    def current(self, key=None):
        return [m for m in self.store.current() if key is None or m.key == key]

    def values(self, key):
        return sorted(m.value for m in self.current(key))


def st(key, value, **kw) -> Statement:
    kw.setdefault("kind", "fact")
    kw.setdefault("text", f"{key} is {value}")
    kw.setdefault("evidence", [0])
    return Statement(key=key, value=value, **kw)


# ------------------------------------------------------------------------------------------------ basics
def test_normalisers():
    assert norm_slot("Craig Baker|Home City", ["Craig Baker"]) == "user|home_city"
    assert norm_slot("home_city") == "user|home_city"
    assert norm_slot("my|hobby=tennis") == "user|hobby"
    assert norm_slot("Rachel's|home") == "rachel|home"
    assert norm_value("250 ms") == norm_value("250ms")
    assert norm_value("April 5, 2024") == norm_value("2024-04-05")
    assert norm_value("The Suburbs") == norm_value("suburbs")
    assert norm_value("1,200") == norm_value("1200")


def test_spans_order_by_message_position_and_precision():
    t = dt.datetime(2024, 3, 15, tzinfo=dt.timezone.utc)
    a, b = utterance_span(t, 3), utterance_span(t, 9)
    assert a.hi < b.lo                                   # same session timestamp, later message
    year = explicit_span("2024", "year", b)
    assert not (a.hi < year.lo) and not (year.hi < a.lo)  # "in 2024" cannot be ordered against March 15
    week = explicit_span("2026-06-01", "week")
    assert week.label == "week of 2026-06-01"
    assert explicit_span("2026-06", "day").precision == "month"   # the string's format is coarser


# ------------------------------------------------------------------------------------------------ the rule
def test_berlin_to_munich_supersession():
    c = Conv()
    c.add("2026-03-03", [st("user|home_city", "Berlin")])
    log = c.add("2026-06-09", [st("user|home_city", "Munich", time_expr="last week", start="2026-06-01",
                                  precision="week")])
    assert [e["action"] for e in log] == ["supersede"]
    (cur,) = c.current("user|home_city")
    assert cur.value == "Munich" and cur.start.label == "week of 2026-06-01"
    (old,) = c.store.superseded_chain(cur.mid)
    assert old.value == "Berlin" and old.valid_to == "week of 2026-06-01" and old.valid_to_kind == "successor"
    assert not c.store.is_current(old, dt.date(2026, 6, 9))


def test_restatement_adds_evidence_not_a_memory():
    c = Conv()
    c.add("2024-04-05", [st("project|api_response_time", "250 ms")])
    log = c.add("2024-04-20", [st("project|api_response_time", "250ms")])
    assert [e["action"] for e in log] == ["restate"]
    assert len(c.store.memories) == 1
    (m,) = c.current()
    assert m.evidence == ["m0", "m1"] and m.stated == ["2024-04-05", "2024-04-20"]


def test_update_inside_one_session_is_ordered_by_message_position():
    # BEAM gives every message of a batch the same timestamp; a later message is a later statement.
    c = Conv()
    c.add("2024-03-15", [st("user|sprint_1_deadline", "2024-04-01")])
    log = c.add("2024-03-15", [st("user|sprint_1_deadline", "2024-04-05")])
    assert [e["action"] for e in log] == ["supersede"]
    assert c.values("user|sprint_1_deadline") == ["2024-04-05"]


def test_unordered_starts_conflict_and_both_stay_current():
    c = Conv()
    c.add("2024-03-15", [st("user|flask_routes_written", "yes", text="The user implemented a homepage route.")])
    log = c.add("2024-03-15", [st("user|flask_routes_written", "never", tense="ever",
                                  text="The user has never written Flask routes.")])
    assert [e["action"] for e in log] == ["conflict"]
    assert c.values("user|flask_routes_written") == ["never", "yes"]
    a, b = c.current("user|flask_routes_written")
    assert [m.mid for m in c.store.conflict_partners(a.mid)] == [b.mid]


def test_explicit_spans_that_overlap_conflict():
    c = Conv()
    c.add("2024-09-01", [st("user|employer", "Acme", time_expr="in 2024", start="2024", precision="year")])
    log = c.add("2024-10-01", [st("user|employer", "Globex", time_expr="this year", start="2024",
                                  precision="year")])
    assert [e["action"] for e in log] == ["conflict"]


def test_late_arriving_older_value_becomes_history():
    # LongMemEval haystacks are not always chronological: an older session can arrive after a newer one.
    c = Conv()
    c.add("2023-05-27", [st("rachel|home", "the suburbs")])
    log = c.add("2023-05-24", [st("rachel|home", "Chicago")])
    assert [e["action"] for e in log] == ["history-late"]
    assert c.values("rachel|home") == ["the suburbs"]
    (cur,) = c.current("rachel|home")
    (old,) = c.store.superseded_chain(cur.mid)
    assert old.value == "Chicago" and old.valid_to == "2023-05-27"


def test_late_arriving_value_is_spliced_between_two_known_values():
    c = Conv()
    c.add("2026-01-10", [st("user|home_city", "Berlin")])
    c.add("2026-06-09", [st("user|home_city", "Munich")])
    c.add("2026-03-01", [st("user|home_city", "Potsdam")])
    (cur,) = c.current("user|home_city")
    assert [m.value for m in c.store.superseded_chain(cur.mid)] == ["Potsdam", "Berlin"]
    berlin = next(m for m in c.store.memories.values() if m.value == "Berlin")
    assert berlin.valid_to == "2026-03-01"


# ------------------------------------------------------------------------------------------------ the gaps
def test_statement_about_the_past_is_history_never_current():
    c = Conv()
    c.add("2026-03-03", [st("user|home_city", "Berlin")])
    log = c.add("2026-03-10", [st("user|home_city", "Hamburg", tense="past",
                                  text="The user lived in Hamburg before Berlin.")])
    assert [e["action"] for e in log] == ["history"]
    assert c.values("user|home_city") == ["Berlin"]
    hamburg = next(m for m in c.store.memories.values() if m.value == "Hamburg")
    assert not c.store.is_current(hamburg, dt.date(2026, 3, 10))
    assert hamburg.valid_to == "2026-03-03" and hamburg.valid_to_kind == "successor"
    (berlin,) = c.current("user|home_city")
    assert [m.value for m in c.store.superseded_chain(berlin.mid)] == ["Hamburg"]


def test_past_statement_first_then_current_value_links_it():
    c = Conv()
    c.add("2026-03-03", [st("user|home_city", "Hamburg", tense="past")])
    assert c.current("user|home_city") == []
    log = c.add("2026-03-10", [st("user|home_city", "Berlin")])
    assert log[0]["action"] == "insert" and len(log[0]["linked_history"]) == 1


def test_past_statement_of_the_current_value_closes_it():
    c = Conv()
    c.add("2026-01-01", [st("user|employer", "Acme")])
    log = c.add("2026-05-01", [st("user|employer", "Acme", tense="past", text="The user used to work at Acme.")])
    assert [e["action"] for e in log] == ["close"]
    assert c.current("user|employer") == []


def test_many_valued_values_coexist_and_only_a_negation_supersedes():
    c = Conv()
    c.add("2026-01-01", [st("user|hobby", "tennis", card="many"), st("user|hobby", "chess", card="many")])
    log = c.add("2026-02-01", [st("user|hobby", "bouldering", card="many")])
    assert [e["action"] for e in log] == ["insert"]
    assert c.values("user|hobby=tennis") == ["tennis"]
    assert len([m for m in c.current() if m.slot == "user|hobby"]) == 3
    log = c.add("2026-06-01", [st("user|hobby", "tennis", card="many", neg=True,
                                  text="The user no longer plays tennis.")])
    assert [e["action"] for e in log] == ["supersede"]
    live = {(m.value, m.neg) for m in c.current() if m.slot == "user|hobby"}
    assert live == {("chess", False), ("bouldering", False), ("tennis", True)}
    c.add("2026-07-01", [st("user|hobby", "Tennis", card="many", neg=True)])     # restated negation
    assert len(c.store.memories) == 4


def test_retraction_removes_history_and_suppresses_evidence():
    c = Conv()
    c.add("2026-03-03", [st("sam|employer", "Siemens")])
    c.add("2026-05-03", [st("sam|employer", "BMW")])
    c.add("2026-05-04", [st("user|home_city", "Munich")])
    log = c.add("2026-06-20", [Statement(kind="retraction", text="Forget Sam's job.", key="sam|employer",
                                         value="", targets=["Sam|employer"], evidence=[0])])
    assert [e["action"] for e in log] == ["retract"]
    assert c.current("sam|employer") == []
    assert len(log[0]["memories"]) == 2                          # history included
    assert c.store.suppressed_messages() == {"m0", "m1"}         # their evidence, not the request (m3)
    assert c.values("user|home_city") == ["Munich"]


def test_retraction_of_a_whole_subject_and_of_one_many_value():
    c = Conv()
    c.add("2026-01-01", [st("sam|employer", "Siemens"), st("sam|age", "41"),
                         st("user|allergy", "peanuts", card="many"), st("user|allergy", "pollen", card="many")])
    c.add("2026-02-01", [Statement(kind="retraction", text="forget Sam", key="sam", value="", targets=["sam|*"],
                                   evidence=[0]),
                         Statement(kind="retraction", text="forget the peanut allergy", key="user|allergy",
                                   value="", targets=["user|allergy=peanuts"], evidence=[0])])
    assert sorted(m.key for m in c.current()) == ["user|allergy=pollen"]


def test_correction_retracts_the_wrong_value_and_reopens_the_old_one():
    c = Conv()
    c.add("2026-03-03", [st("user|home_city", "Berlin")])
    c.add("2026-06-09", [st("user|home_city", "Munich")])
    log = c.add("2026-06-20", [st("user|home_city", "Berlin", correction=True,
                                  text="The user never moved; they still live in Berlin.")])
    assert [e["action"] for e in log] == ["correct", "restate"]
    (cur,) = c.current("user|home_city")
    assert cur.value == "Berlin" and cur.valid_to is None and cur.evidence == ["m0", "m2"]
    munich = next(m for m in c.store.memories.values() if m.value == "Munich")
    assert munich.mid in c.store.retracted_ids()
    assert c.store.suppressed_messages() == set()               # a correction does not hide messages
    assert c.store.superseded_chain(cur.mid) == []


def test_correction_of_a_count_with_no_history():
    c = Conv()
    c.add("2026-06-01", [st("user|cupcake_order_count", "30")])
    log = c.add("2026-06-02", [st("user|cupcake_order_count", "40", correction=True)])
    assert [e["action"] for e in log] == ["correct", "insert"]
    assert c.values("user|cupcake_order_count") == ["40"]
    (cur,) = c.current("user|cupcake_order_count")
    assert c.store.superseded_chain(cur.mid) == []               # 30 was wrong, not an earlier value


def test_many_valued_correction_uses_targets():
    c = Conv()
    c.add("2026-01-01", [st("user|allergy", "peanuts", card="many")])
    c.add("2026-01-05", [st("user|allergy", "shellfish", card="many", correction=True,
                            targets=["user|allergy=peanuts"])])
    assert sorted(m.value for m in c.current()) == ["shellfish"]


def test_statements_in_one_add_resolve_in_message_order():
    c = Conv()
    # the model lists the newer statement first; evidence order decides
    log = c.add("2024-03-15", [st("portfolio|card_count", "10", evidence=[2]),
                               st("portfolio|card_count", "8", evidence=[0])], n_msgs=3)
    assert [e["action"] for e in log] == ["insert", "supersede"]
    assert c.values("portfolio|card_count") == ["10"]


def test_key_list_for_the_extractor():
    c = Conv(["Dana Lee"])
    c.add("2024-03-15", [st("Dana Lee|home_city", "Lisbon"), st("user|hobby", "tennis", card="many"),
                         st("user|hobby", "chess", card="many")])
    assert c.store.key_list() == ["user|hobby (many) = tennis; chess", "user|home_city = Lisbon"]


def test_now_is_the_latest_message_and_expired_facts_drop():
    c = Conv()
    c.add("2026-01-01", [st("user|lease", "Flat 3", tense="past", end="2026-03", time_expr="until March",
                            precision="month")])
    c.add("2026-06-01", [st("user|car", "Golf")])
    assert c.store.latest.date() == dt.date(2026, 6, 1)
    assert [m.value for m in c.current()] == ["Golf"]


# ------------------------------------------------------------------------------------------------ review cases
def test_forget_after_a_correction_also_hides_the_corrected_value():
    c = Conv()
    c.add("2026-03-03", [st("user|home_city", "Berlin")])
    c.add("2026-06-09", [st("user|home_city", "Munich")])
    c.add("2026-06-20", [st("user|home_city", "Berlin", correction=True)])
    c.add("2026-07-01", [Statement(kind="retraction", text="forget where I live", key="user|home_city", value="",
                                   targets=["user|home_city"], evidence=[0])])
    assert c.store.suppressed_messages() == {"m0", "m1", "m2"}
    assert c.current("user|home_city") == []


def test_correction_is_shown_on_the_reopened_value():
    from tam.typed.render import StoreView, render_memory
    c = Conv()
    c.add("2026-03-03", [st("user|home_city", "Berlin", text="The user lives in Berlin.")])
    c.add("2026-06-09", [st("user|home_city", "Munich", text="The user lives in Munich.")])
    c.add("2026-06-20", [st("user|home_city", "Berlin", correction=True, text="The user never moved.")])
    view = StoreView(c.store.dump())
    (cur,) = view.current()
    assert 'Corrected: the earlier statement "The user lives in Munich" (stated 2026-06-09) was wrong.' \
        in render_memory(view, cur)


def test_late_value_older_than_the_whole_chain_goes_to_its_front():
    c = Conv()
    c.add("2026-03-01", [st("user|home_city", "Berlin")])
    c.add("2026-06-09", [st("user|home_city", "Munich")])
    c.add("2026-01-10", [st("user|home_city", "Potsdam")])
    (cur,) = c.current("user|home_city")
    assert [m.value for m in c.store.superseded_chain(cur.mid)] == ["Berlin", "Potsdam"]
    potsdam = next(m for m in c.store.memories.values() if m.value == "Potsdam")
    assert potsdam.valid_to == "2026-03-01"
    assert [m.value for m in map(c.store.memories.get, c.store.successors(potsdam.mid))] == ["Berlin"]


def test_a_later_restatement_resolves_a_conflict():
    c = Conv()
    c.add("2024-09-01", [st("user|employer", "Acme", time_expr="in 2024", start="2024", precision="year")])
    c.add("2024-10-01", [st("user|employer", "Globex", time_expr="this year", start="2024", precision="year")])
    assert c.values("user|employer") == ["Acme", "Globex"]
    log = c.add("2025-02-01", [st("user|employer", "Globex")])
    assert [e["action"] for e in log] == ["restate", "supersede"]
    assert c.values("user|employer") == ["Globex"]


def test_used_to_closes_the_current_stint_not_an_old_one():
    c = Conv()
    c.add("2026-01-01", [st("user|home_city", "Berlin")])
    c.add("2026-03-01", [st("user|home_city", "Munich")])
    c.add("2026-05-01", [st("user|home_city", "Berlin")])
    log = c.add("2026-08-01", [st("user|home_city", "Berlin", tense="past")])
    assert [e["action"] for e in log] == ["close"]
    assert c.current("user|home_city") == []


def test_current_fact_with_a_stated_end_expires_at_now():
    c = Conv()
    c.add("2026-01-01", [st("user|lease", "Flat 3", end="2026-03", time_expr="until March", precision="month")])
    assert c.values("user|lease") == ["Flat 3"]
    c.add("2026-06-01", [st("user|car", "Golf")])
    assert c.values("user|lease") == []


def test_key_value_targets_hit_one_valued_memories():
    c = Conv()
    c.add("2026-06-01", [st("user|home_city", "Munich")])
    c.add("2026-06-02", [Statement(kind="retraction", text="forget Munich", key="user|home_city", value="",
                                   targets=["user|home_city=Munich"], evidence=[0])])
    assert c.current() == []


def test_a_slot_keeps_the_cardinality_of_its_first_statement():
    c = Conv()
    c.add("2023-05-24", [st("rachel|home", "Chicago")])
    log = c.add("2023-05-27", [st("rachel|home", "the suburbs", card="many")])
    assert [e["action"] for e in log] == ["card-fixed", "supersede"]
    assert c.values("rachel|home") == ["the suburbs"]


# ------------------------------------------------------------------------------------------------ B0: same thing?
import numpy as np  # noqa: E402


def _v(*xs):
    v = np.array(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


class VConv(Conv):
    def __init__(self, threshold=0.8, **kw):
        super().__init__()
        self.store = TypedStore("u1", same_thing=threshold, **kw)

    def addv(self, date, pairs, n_msgs=1):
        """pairs: [(statement, vector)]"""
        t = dt.datetime.fromisoformat(date).replace(tzinfo=dt.timezone.utc)
        msgs = []
        for _ in range(n_msgs):
            msgs.append(MessageRef(f"m{self.upos}", t, self.upos))
            self.upos += 1
        log = self.store.apply([p[0] for p in pairs], msgs, add_index=self.adds, vectors=[p[1] for p in pairs])
        self.adds += 1
        return log


def test_different_things_under_one_key_open_a_new_variant():
    c = VConv()
    c.addv("2024-03-15", [(st("user|response_time", "150ms", text="The homepage responds in 150ms."), _v(1, 0, 0))])
    log = c.addv("2024-04-05", [(st("user|response_time", "120ms", text="The DB query takes 120ms."), _v(0, 1, 0))])
    assert [e["action"] for e in log] == ["new-variant", "insert"]
    assert sorted(m.value for m in c.current()) == ["120ms", "150ms"]
    log = c.addv("2024-04-06", [(st("user|response_time", "90ms", text="The DB query now takes 90ms."),
                                 _v(0.1, 1, 0))])
    assert [e["action"] for e in log] == ["supersede"]
    assert sorted(m.value for m in c.current()) == ["150ms", "90ms"]


def test_same_value_restates_without_the_check():
    c = VConv()
    c.addv("2024-03-15", [(st("user|response_time", "150ms"), _v(1, 0, 0))])
    log = c.addv("2024-03-20", [(st("user|response_time", "150 ms"), _v(0, 1, 0))])
    assert [e["action"] for e in log] == ["restate"]


def test_never_claim_conflicts_with_a_similar_memory_or_event_of_another_slot():
    c = VConv()
    c.addv("2024-03-15", [(Statement("event", "The user integrated Flask-Login 0.6.2.", "flask_login|integration",
                                     "0.6.2", card="many", evidence=[0]), _v(1, 0.2, 0)),
                          (st("user|editor", "VS Code"), _v(0, 0, 1))])
    log = c.addv("2024-04-05", [(st("flask_login|integrated", "never", tense="ever",
                                    text="The user has never integrated Flask-Login."), _v(1, 0, 0))])
    assert [e["action"] for e in log] == ["insert", "conflict-never"]
    (pair,) = c.store.conflicts
    assert {c.store.memories[pair.a].value, c.store.memories[pair.b].value} == {"0.6.2", "never"}


def test_never_claim_does_not_conflict_with_an_unrelated_memory():
    c = VConv()
    c.addv("2024-03-15", [(st("user|editor", "VS Code"), _v(0, 0, 1))])
    log = c.addv("2024-04-05", [(st("project|unit_tests", "never", tense="ever"), _v(1, 0, 0))])
    assert [e["action"] for e in log] == ["insert"]


def test_a_more_detailed_value_extends_instead_of_superseding():
    c = VConv(extend_on_superset=True)
    c.addv("2024-04-10", [(st("contact_form|validation", "HTML5 validation"), _v(1, 0, 0))])
    log = c.addv("2024-04-12", [(st("contact_form|validation", "HTML5 validation and JS fallback"), _v(1, 0.1, 0))])
    assert [e["action"] for e in log] == ["extend"]
    assert len(c.current()) == 2 and len(c.store.extensions) == 1


def test_known_pairs_and_described_key_list_see_variants_by_slot():
    c = VConv()
    c.addv("2024-03-15", [(st("user|response_time", "150ms", text="The homepage responds in 150ms."), _v(1, 0, 0))])
    c.addv("2024-04-05", [(st("user|response_time", "120ms", text="The DB query takes 120ms."), _v(0, 1, 0))])
    assert ("user|response_time", "120ms") in c.store.known_pairs()
    assert c.store.key_list(describe=True) == ["user|response_time = 150ms  (The homepage responds in 150ms.)",
                                               "user|response_time = 120ms  (The DB query takes 120ms.)"]


def test_a_less_detailed_value_is_a_restatement():
    c = VConv(extend_on_superset=True)
    c.addv("2024-03-15", [(st("portfolio_site|framework", "Bootstrap v5.3.0"), _v(1, 0, 0))])
    log = c.addv("2024-05-05", [(st("portfolio_site|framework", "5.3.0"), _v(1, 0.1, 0))])
    assert [e["action"] for e in log] == ["restate"] and len(c.store.memories) == 1
    log = c.addv("2024-05-06", [(st("portfolio_site|framework", "not Bootstrap v5.3.0"), _v(1, 0.1, 0))])
    assert [e["action"] for e in log] == ["supersede"]


def test_never_claims_are_matched_in_their_positive_form():
    from tam.typed.resolve import looks_never, positive_form
    s = st("portfolio_site|bootstrap_experience", "never", tense="ever",
           text="The user has never implemented any Bootstrap components.")
    assert looks_never(s) and positive_form(s.text) == "The user has implemented Bootstrap components."
    c = VConv()
    c.addv("2024-03-15", [(st("portfolio_site|framework", "Bootstrap 5.3.0"), _v(1, 0, 0))])
    t = dt.datetime(2024, 3, 16, tzinfo=dt.timezone.utc)
    log = c.store.apply([s], [MessageRef("m9", t, 9)], add_index=1, vectors=[_v(1, 1, 0)],   # cosine 0.71
                        pos_vectors=[_v(1, 0.2, 0)])                                       # positive form 0.98
    assert [e["action"] for e in log] == ["insert", "conflict-never"]


def test_a_past_tense_never_claim_is_a_whole_past_claim():
    c = Conv()
    c.add("2024-05-01", [st("project|code_reviews", "never", tense="past")])
    (m,) = c.current()
    assert m.tense == "ever"


# ------------------------------------------------------------------------------------------------ B0.2
def test_never_claim_after_a_positive_statement_conflicts_before_it_is_superseded():
    c = VConv(ordered_never=True)
    c.addv("2024-03-15", [(st("portfolio|framework", "Bootstrap 5.3.0", text="The user uses Bootstrap."),
                           _v(1, 0, 0))])
    log = c.addv("2024-03-16", [(st("portfolio|bootstrap_used", "never", tense="ever",
                                    text="The user has never used Bootstrap."), _v(1, 0.1, 0))])
    assert [e["action"] for e in log] == ["insert", "conflict-never"]
    c2 = VConv(ordered_never=True)
    c2.addv("2024-03-15", [(st("portfolio|bootstrap_used", "never", tense="ever"), _v(1, 0.1, 0))])
    log = c2.addv("2024-04-10", [(st("portfolio|framework", "Bootstrap 5.3.0"), _v(1, 0, 0))])
    assert [e["action"] for e in log] == ["insert", "supersede"] and log[1]["via"] == "after-never"
    assert [m.value for m in c2.current()] == ["Bootstrap 5.3.0"]


def test_update_flag_gates_forward_supersession():
    c = VConv(require_update_flag=True)
    c.addv("2024-03-15", [(st("sprint_1|deadline", "2024-04-01"), _v(1, 0, 0))])
    log = c.addv("2024-03-16", [(st("sprint_1|deadline", "2024-04-03"), _v(1, 0, 0))])
    assert [e["action"] for e in log] == ["coexist"] and len(c.current()) == 2
    log = c.addv("2024-03-17", [(st("sprint_1|deadline", "2024-04-05", updates="sprint_1|deadline"), _v(1, 0, 0))])
    assert [e["action"] for e in log] == ["supersede", "supersede"]
    assert [m.value for m in c.current()] == ["2024-04-05"]
    log = c.addv("2024-03-18", [(st("sprint_1|deadline", "2024-04-09", updates="sprint_2|deadline"), _v(1, 0, 0))])
    assert [e["action"] for e in log] == ["coexist"]          # the flag names another slot: keys disagree


def test_a_known_value_with_a_text_that_reports_a_change_supersedes():
    c = VConv(ordered_never=True)
    c.addv("2023-05-24", [(st("rachel|home", "Chicago", text="Rachel moved to Chicago."), _v(1, 0, 0))])
    s = st("rachel|home", "Chicago", text="Rachel moved back to the suburbs.")
    s.change_text = True
    log = c.addv("2023-05-27", [(s, _v(1, 0.1, 0))])
    assert [e["action"] for e in log] == ["supersede"] and log[0]["via"] == "changed-text"
    assert [m.text for m in c.current()] == ["Rachel moved back to the suburbs."]


def test_echo_guard_keeps_a_statement_whose_text_reports_a_change():
    from tam.typed.extract import ChunkMessage, drop_echoes
    from tam.typed.resolve import statement_key
    msgs = [ChunkMessage("User: My friend Rachel actually just moved back to the suburbs again.", "user", "2023-05-27")]
    s = st("rachel|home", "Chicago", text="Rachel moved back to the suburbs.", evidence=[0])
    echo = st("user|meeting_timezone", "CET", text="The user's meetings are in CET.", evidence=[0])
    known = {statement_key(s)[1:], statement_key(echo)[1:]}
    stmts = [s, echo]
    drop_echoes(stmts, msgs, known, keep_changes=True)
    assert stmts == [s] and s.change_text
    stmts = [st("rachel|home", "Chicago", text="Rachel moved back to the suburbs.", evidence=[0])]
    drop_echoes(stmts, msgs, known)                           # B0 behaviour: dropped
    assert stmts == []
