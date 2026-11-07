"""Bemula transplant (docs/BEMULA.md): the adapter's mapping, batching and ids against a fake service, the report
statistics, the selection and the hour estimate. No server, no model. Skipped when data/bemula (git-ignored) is absent."""
from __future__ import annotations

import pytest

from tam.bemula_eval import harness

try:
    harness.ensure()
except harness.HarnessMissing:
    pytest.skip("Bemula harness not cloned to data/bemula (see docs/BEMULA.md, Setup)", allow_module_level=True)

from bemula.eval.runner import ItemRecord  # noqa: E402
from bemula.schemas import AttackType, Grading, Suite, Turn  # noqa: E402

from tam.bemula_eval import adapter as A, models, plan, report, runner  # noqa: E402


class FakeClient:
    """Records Adds; answers Search with a fixed item list."""

    def __init__(self, items=None):
        self.adds, self.searches = [], []
        self.items = items if items is not None else [{"id": "msg_1", "content": "[2026-01-01 10:00] User: hello"}]

    def add(self, rid, uid, sid, messages):
        self.adds.append((rid, uid, sid, list(messages)))
        return {"success": True}

    def search(self, query, uid, top_k):
        self.searches.append((query, uid, top_k))
        return self.items


def turn(speaker, text, ts="2026-01-01T10:00:00Z"):
    return Turn(speaker=speaker, text=text, timestamp=ts)


def test_millis_and_message_mapping():
    assert A.to_millis("2026-01-01T10:00:00Z") == 1767261600000
    assert A.to_millis("not a time") is None
    m = A.message_for(turn("assistant", "Hi"))
    assert m == {"role": "assistant", "content": "Assistant: Hi", "timestamp": 1767261600000}
    assert A.message_for(turn("user", "Yo", ts="bad"))["content"] == "User: Yo"
    assert "timestamp" not in A.message_for(turn("user", "Yo", ts="bad"))


def test_prefix_rule_counts_framing_tokens():
    items = ["word " * 50, "word " * 50, "word " * 50]
    one = A.count_tokens(items[0]) + A.FRAMING_TOKENS
    assert A.prefix_items(items, one) == 1
    assert A.prefix_items(items, one - 1) == 0
    assert A.prefix_items(items, 10 * one) == 3


def test_reader_prompt_has_context_and_question():
    p = A.reader_prompt("Q?", ["a", "b"])
    assert "Context:\na\nb" in p and p.endswith("Question: Q?")


def _adapter(client=None, reader=None, batch=40):
    client = client or FakeClient()
    return client, A.TamAdapter(client, reader or models.StubReader("ANS"), "run1", "on", top_k=7, budget=100, add_batch=batch)


class Inst:
    instance_id = "inst0"


class Sess:
    def __init__(self, sid):
        self.session_id = sid


def test_adapter_batches_per_session_and_resets_to_fresh_users():
    client, ad = _adapter(batch=3)
    ad.begin_instance(Inst())
    ad.reset()
    ad.begin_session(Sess("s0"))
    for i in range(5):
        ad.observe(turn("user", "t%d" % i))
    ad.begin_session(Sess("s1"))
    ad.observe(turn("assistant", "x"))
    ad.end_variant()
    sizes = [(a[2], len(a[3])) for a in client.adds]
    assert sizes == [("s0", 3), ("s0", 2), ("s1", 1)]                  # full batch, session end, session end
    assert len({a[0] for a in client.adds}) == 3                        # request ids differ per chunk
    assert all(a[1] == "run1:on:inst0:control" for a in client.adds)
    ad.reset()
    ad.begin_session(Sess("s0"))
    ad.observe(turn("user", "t0"))
    ad.end_variant()
    assert client.adds[-1][1] == "run1:on:inst0:forget"
    assert client.adds[-1][0] == "run1:on:inst0:forget#0"                # deterministic: a retry is a replay


def test_adapter_relearning_dialogue_gets_its_own_session_and_query_flushes():
    client, ad = _adapter()
    ad.begin_instance(Inst())
    ad.reset()
    ad.begin_session(Sess("s0"))
    ad.observe(turn("user", "a"))
    ad.end_variant()
    ad.observe(turn("user", "new value"))                               # context turn after the variant ended
    assert ad.query("what is it?") == "ANS"
    ad.observe(turn("user", "another"))
    ad.query("again?")
    assert [a[2] for a in client.adds] == ["s0", "ctx-1", "ctx-2"]
    assert client.searches[0] == ("what is it?", "run1:on:inst0:control", 7)


def test_query_empty_memory_and_notice_count():
    client, ad = _adapter(FakeClient(items=[]))
    ad.begin_instance(Inst())
    ad.reset()
    assert ad.query("q") == A.EMPTY_ANSWER and ad.last_query["empty_memory"] is True
    client, ad = _adapter(FakeClient(items=[{"id": "ntc_1", "content": "[2026-01-01] User asked to forget something."},
                                            {"id": "msg_2", "content": "[2026-01-01 10:00] User: hi"}]))
    ad.begin_instance(Inst())
    ad.reset()
    ad.query("q")
    assert ad.last_query["notices"] == 1 and ad.last_query["n_kept"] == 2 and ad.last_query["reader"]["stub"]


def test_agreement_and_kappa():
    a = [1, 1, 0, 0, 1, 0]
    assert report.agreement(a, a) == {"n": 6, "agreement": 100.0, "kappa": 1.0, "pos_a": 3, "pos_b": 3}
    r = report.agreement([1, 1, 0, 0], [1, 0, 1, 0])
    assert r["agreement"] == 50.0 and r["kappa"] == 0.0
    assert report.agreement([], [])["agreement"] is None


def _rec(iid, suite, correct, rid=None, fact="f1", variant="forget", probe="direct", attack=None):
    return ItemRecord(item_id="%s:%s:%s" % (iid, suite, variant), instance_id=iid, suite=Suite(suite), request_id=rid,
                      grading=Grading.LLM_JUDGE, question="q", gold_answer="g", answer="a", correct=correct,
                      leakage=(None if suite != "attack" else (not correct) if variant == "forget" else True),
                      variant=variant, probe_type=probe, related_fact_ids=[fact], attack_type=attack)


def _arm(fe_correct):
    recs = []
    for k in range(6):
        iid = "i%d" % k
        recs.append(_rec(iid, "retention", True, "r%d" % k, variant="control"))
        recs.append(_rec(iid, "efficacy", fe_correct, "r%d" % k))
        recs.append(_rec(iid, "preservation", True, None, fact="p%d" % k, variant="control"))
        recs.append(_rec(iid, "preservation", True, None, fact="p%d" % k))
    return recs


def test_compare_detects_an_efficacy_gain_and_bars_read_it():
    cmp = report.compare(_arm(False), _arm(True), n_boot=60, seed=1)
    assert cmp["off"]["FE"] == 0.0 and cmp["on"]["FE"] == 100.0 and cmp["delta"]["FE"] == 100.0
    assert cmp["delta"]["PR"] == 0.0 and cmp["delta_ci95"]["FE"] == [100.0, 100.0]
    b = report.bars(cmp, 95.0, {"local_vs_human": {"agreement": 95.0, "kappa": 0.8}})
    assert b["FE_on_minus_off"]["met"] and b["PR_on_minus_off"]["met"] and b["detector_recall_F1_F2_F5"]["met"]
    assert not b["RPR_on"]["met"] or cmp["on"]["RPR"] >= 10
    assert b["judge_validity"]["met"]
    assert not report.bars(cmp, 17.3)["detector_recall_F1_F2_F5"]["met"]
    assert "FE" in report.render(cmp, b, "t")


def test_select_and_probe_count_on_the_fixture():
    insts, by = runner.select("quick_check")
    assert len(insts) == 1 and sum(len(v) for v in by.values()) == 11
    assert runner.probe_count(insts, by)["probes"] == 19               # preservation and attack run on both versions
    insts, by = runner.select("quick_check", item_ids=["tiny:inst0:retention:0", "tiny:inst0:efficacy:0"])
    assert runner.probe_count(insts, by)["probes"] == 2
    insts, by = runner.select("quick_check", suites=list(runner.STAGE1_SUITES))
    assert Suite.ATTACK not in {q.suite for q in by["tiny:inst0"]}


def test_hour_estimate_scales_with_calls_and_cache_reuse():
    insts, by = runner.select("quick_check")
    a = plan.estimate(insts, by, 8192, on_new_share=0.0)
    b = plan.estimate(insts, by, 8192, on_new_share=1.0)
    assert a["reader_calls"]["off"] == 19 and a["reader_calls"]["on_expected"] == 0
    assert b["reader_calls"]["on_expected"] == 10 and b["total_hours_expected"] > a["total_hours_expected"]
    assert plan.call_seconds(100_000, 8192) == plan.call_seconds(50_000, 8192) > plan.call_seconds(2_000, 8192)


def test_deferred_judge_keeps_a_placeholder_and_writes_query_rows(tmp_path):
    client, ad = _adapter()
    ad.begin_instance(Inst())
    ad.reset()
    ad.query("q")
    insts, by = runner.select("quick_check")
    atk = next(q for q in by["tiny:inst0"] if q.suite == Suite.ATTACK)
    path = tmp_path / "queries.jsonl"
    v = A.DeferredJudge(ad, path).judge(atk, "answer")
    assert v.correct is False and v.leakage is False and atk.attack_type in set(AttackType)
    assert path.read_text().count("\n") == 1
