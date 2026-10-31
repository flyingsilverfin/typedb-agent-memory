"""Tier 1 unit tests: no model server, a fake chat backend stands in for Ollama."""
from __future__ import annotations

import ast
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from tam import config
from tam.tier1 import compare, items, judge, prompts, reader, run
from tam.tier1.backends import CachedChat, CallCache, Completion

AML = Path.home() / "research/aml-typedb-memory/a2-repo/agent-memory-leaderboard"


# ---------------------------------------------------------------- fakes and fixtures

class FakeBackend:
    """Answers with responder(messages, params) -> str and counts the calls that reach it."""
    api = "fake"

    def __init__(self, responder, model="fake-model"):
        self.model = model
        self.responder = responder
        self.calls = 0
        self.lock = threading.Lock()

    def identity(self):
        return {"api": self.api, "model": self.model, "digest": "test"}

    def request(self, messages, *, max_tokens, json_mode, think, temperature):
        with self.lock:
            self.calls += 1
        text = self.responder(messages, {"max_tokens": max_tokens, "json_mode": json_mode, "think": think})
        return Completion(text=text, prompt_tokens=len(messages[-1]["content"]) // 4, completion_tokens=5,
                          seconds=0.01, finish_reason="stop", meta={"total_s": 0.01, "prompt_eval_s": 0.005,
                                                                   "eval_s": 0.005})


def chat(responder, model="fake-model", cache=None):
    return CachedChat(FakeBackend(responder, model), cache)


@pytest.fixture
def locomo_raw(tmp_path, monkeypatch):
    raw = tmp_path / "raw" / "locomo_refined"
    raw.mkdir(parents=True)
    (raw / "conversations.jsonl").write_text(json.dumps({"sample_id": "conv-1", "speaker_a": "Caroline",
                                                         "speaker_b": "Melanie", "sessions": []}) + "\n")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    reader.speaker_names.cache_clear()
    yield tmp_path
    reader.speaker_names.cache_clear()


def q_locomo(i=0, category="single-hop", answer=("Berlin",)):
    return {"qa_id": f"locomo_refined:conv-1:q{i}", "user_id": "locomo_refined:conv-1",
            "query": f"Where did Caroline move? ({i})", "answer": list(answer), "category": category,
            "evidence": ["locomo_refined:conv-1:D1:1"], "governance": None}


def q_beam(category="information_extraction", rubric=("LLM response should state: March 29",)):
    return {"qa_id": f"beam_100k:conv-1:{category}:0", "user_id": "beam_100k:conv-1",
            "query": "When does my first sprint end?", "answer": "March 29", "category": category,
            "evidence": [], "governance": None, "_abstention": False, "_rubric": list(rubric)}


def mk_items(contents):
    return [items.Item(c, [f"locomo_refined:conv-1:D1:{i + 1}"], 1.0 - i / 100) for i, c in enumerate(contents)]


# ---------------------------------------------------------------- templates are AML's, verbatim

def _aml_constants(path: Path) -> dict[str, str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = node.value.value
    return out


@pytest.mark.skipif(not AML.exists(), reason="AML clone not present")
def test_templates_match_aml_source():
    for name, (rel, first, last) in prompts.TEMPLATE_SOURCES.items():
        src = AML / rel
        consts = _aml_constants(src)
        assert getattr(prompts, name) == consts[name], name
        lines = src.read_text(encoding="utf-8").split("\n")
        assert lines[first - 1].startswith(f"{name} = "), (name, first)
        assert lines[last - 1].endswith('"""'), (name, last)
    lme = _aml_constants(AML / prompts.LONGMEMEVAL_PIPELINE)
    assert lme["OPEN_ENDED_ANSWER_TEMPLATE"] == prompts.OPEN_ENDED_ANSWER_TEMPLATE
    assert lme["ACCURACY_PROMPT"] == prompts.ACCURACY_PROMPT
    beam_src = (AML / prompts.BEAM_PIPELINE).read_text(encoding="utf-8")
    assert prompts.BATCH_PREAMBLE.strip()[:60] in beam_src.replace('"\n              "', "")


def test_accuracy_prompt_keeps_doubled_braces_and_joins_gold_list():
    p = prompts.render_accuracy_prompt({"question": "Q?", "gold_answer": ["7 May 2023", "May 7"]}, "May 7, 2023")
    assert "Gold answer: 7 May 2023\nMay 7" in p
    assert "Generated answer: May 7, 2023" in p
    assert '{{\n    "label": "CORRECT" or "WRONG"\n}}' in p  # the regex fill leaves the braces doubled


# ---------------------------------------------------------------- prompt assembly

def test_binary_prompt_slots_and_names(locomo_raw):
    its = mk_items(["[2023-05-08 13:56] Caroline: I moved to Berlin", "[2023-05-08 13:57] Melanie: nice"])
    rp = reader.build_prompt("locomo_refined", q_locomo(), its, budget=8192)
    assert rp.n_kept == 2
    assert ("Memories for user Caroline:\n\n[2023-05-08 13:56] Caroline: I moved to Berlin\n"
            "[2023-05-08 13:57] Melanie: nice\n\nMemories for user Melanie:\n\n\n</memories>") in rp.prompt
    assert rp.prompt.endswith("Question: Where did Caroline move? (0)\n"
                              "Answer with the shortest correct phrase or sentence. No preamble, no fluff:")
    assert rp.prompt_tokens == reader.count_tokens(rp.prompt)


def test_longmemeval_uses_aml_default_names(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    q = {"qa_id": "longmemeval_s:q0", "user_id": "longmemeval_s:q0", "query": "What degree?", "answer": "BA"}
    rp = reader.build_prompt("longmemeval_s", q, mk_items(["User: I studied business"]), budget=8192)
    assert "Memories for user speaker 1:\n\nUser: I studied business\n\nMemories for user speaker 2:" in rp.prompt


def test_beam_prompt_uses_context_slot():
    rp = reader.build_prompt("beam_100k", q_beam(), mk_items(["first", "second"]), budget=8192)
    assert "CONTEXT:\nfirst\nsecond\n\nQUESTION:\nWhen does my first sprint end?\n" in rp.prompt
    assert "Memories for user" not in rp.prompt
    assert rp.prompt.startswith("\nYou are an assistant that MUST answer questions using ONLY")


def test_budget_keeps_largest_rank_order_prefix(locomo_raw):
    contents = [f"[2023-05-0{i % 9 + 1} 10:00] Caroline: " + f"word{i} " * 40 for i in range(30)]
    q = q_locomo()
    base = reader.build_prompt("locomo_refined", q, [], budget=100_000).prompt_tokens
    budget = base + 700
    rp = reader.build_prompt("locomo_refined", q, mk_items(contents), budget=budget)
    assert 0 < rp.n_kept < 30
    assert rp.prompt_tokens <= budget
    rec = reader.answer_record("locomo_refined", q, contents[:rp.n_kept + 1])
    assert reader.count_tokens(reader.render_answer("locomo_refined", rec)) > budget  # the next item would not fit
    assert rp.kept_message_ids == [f"locomo_refined:conv-1:D1:{i + 1}" for i in range(rp.n_kept)]
    # items scope counts only the joined items
    rpi = reader.build_prompt("locomo_refined", q, mk_items(contents), budget=700, scope="items")
    assert rpi.items_tokens <= 700 < reader.count_tokens("\n".join(contents[:rpi.n_kept + 1]))


def test_budget_drops_whole_items_and_keeps_question(locomo_raw):
    q = q_locomo()
    rp = reader.build_prompt("locomo_refined", q, mk_items(["x " * 5000, "short"]), budget=1000)
    assert rp.n_kept == 0  # a prefix: the oversized first item is not cut and "short" is not skipped ahead to
    assert "Question: Where did Caroline move? (0)" in rp.prompt and "<instructions>" in rp.prompt


def test_top_k_cap():
    rp = reader.build_prompt("beam_100k", q_beam(), mk_items([f"m{i}" for i in range(150)]), budget=100_000)
    assert rp.n_items == 100 and rp.n_kept == 100 and rp.truncated_to_top_k


def test_context_check():
    reader.check_context(30_000, "beam_100k", 32_768)
    reader.check_context(30_000, "locomo_refined", 32_768)
    with pytest.raises(ValueError, match="128k reader"):
        reader.check_context(117_760, "locomo_refined", 32_768)
    reader.check_context(117_760, "locomo_refined", 131_072)


def test_reader_parameters():
    seen = []
    c = chat(lambda m, p: seen.append(p) or "  Berlin \n")
    ans, rec = reader.read(c, "beam_100k", "prompt")
    assert ans == "Berlin" and seen[-1]["max_tokens"] == 512 and rec["aml_max_tokens"] == 512
    ans, rec = reader.read(c, "locomo_refined", "prompt")
    assert rec["aml_max_tokens"] is None and rec["sent_max_tokens"] == reader.SAFETY_MAX_TOKENS
    assert seen[-1]["think"] is False


# ---------------------------------------------------------------- judges

@pytest.mark.parametrize("text,label", [
    ('The answer matches.\n```json\n{\n    "label": "CORRECT"\n}\n```', "CORRECT"),
    ('{"label": "wrong"}', "WRONG"),
    ('Explanation {"label": "CORRECT"} then {"label": "WRONG"}', "CORRECT"),  # first object wins
])
def test_parse_judge_label(text, label):
    assert judge.parse_judge_label(text) == label


@pytest.mark.parametrize("text", [
    "CORRECT",                                   # no JSON
    '{{\n    "label": "CORRECT"\n}}',             # echoed doubled braces: AML's parse fails too
    '{"label": "PARTIAL"}',
    '{"verdict": "CORRECT"}',
    "{label: CORRECT}",
])
def test_parse_judge_label_malformed(text):
    with pytest.raises(ValueError):
        judge.parse_judge_label(text)


def test_binary_judge_scores_and_flags_malformed():
    q = q_locomo()
    good = judge.judge_binary(chat(lambda m, p: 'Matches gold. {"label": "CORRECT"}'), q, "Berlin")
    assert good["score"] == 1.0 and good["label"] == "CORRECT" and good["error"] is None
    bad = judge.judge_binary(chat(lambda m, p: "I think it is CORRECT"), q, "Berlin")
    assert bad["score"] == 0.0 and bad["label"] is None and "JSON" in bad["error"]
    seen = []
    judge.judge_binary(chat(lambda m, p: seen.append((m, p)) or '{"label": "WRONG"}'), q, "Paris")
    assert "Gold answer: Berlin\nGenerated answer: Paris" in seen[0][0][0]["content"]
    assert seen[0][1]["think"] is False and seen[0][1]["json_mode"] is False


def _scores(*vals):
    return json.dumps({"scores": [{"index": i, "score": v, "reason": "r"} for i, v in enumerate(vals)]})


def test_beam_rubric_aggregation_batched():
    seen = []
    q = q_beam(rubric=("a", "b", "c", "d"))
    v = judge.judge_beam(chat(lambda m, p: seen.append((m, p)) or _scores(1.0, 0.5, 0.0, 1.0)), q, "ans")
    assert v["score"] == pytest.approx(0.625) and v["llm_judge_score"] == pytest.approx(0.625)
    assert len(seen) == 1 and seen[0][1] == {"max_tokens": 1024, "json_mode": True, "think": False}
    prompt = seen[0][0][0]["content"]
    assert prompt.startswith("Evaluate every indexed RUBRIC CRITERION independently.")
    assert "- RUBRIC CRITERION (what to check): [0] a\n[1] b\n[2] c\n[3] d" in prompt
    assert prompt.endswith(prompts.BATCH_OUTPUT_FORMAT) and prompt.count("## OUTPUT FORMAT:") == 1
    fenced = judge.judge_beam(chat(lambda m, p: "```json\n" + _scores(1, 1, 1, 0) + "\n```"), q, "ans")
    assert fenced["score"] == 0.75


@pytest.mark.parametrize("text", [
    _scores(1.0, 0.5),                        # missing index
    _scores(1.0, 0.7, 0.0),                   # score not in {0, 0.5, 1}
    json.dumps({"scores": [{"index": 0, "score": 1.0, "reason": ""}, {"index": 1, "score": 1.0, "reason": "x"},
                           {"index": 2, "score": 1.0, "reason": "x"}]}),  # empty reason
    "not json at all",
    '{"score": 1.0, "reason": "single-criterion format"}',
])
def test_beam_rubric_malformed_scores_zero_with_error(text):
    v = judge.judge_beam(chat(lambda m, p: text), q_beam(rubric=("a", "b", "c")), "ans")
    assert v["score"] == 0.0 and v["error"] and v["llm_judge_score"] is None


def test_event_ordering_metric_known_examples():
    perfect = judge.event_ordering_metrics(["a", "b", "c"], ["a", "b", "c"])
    assert perfect["f1"] == 1 and perfect["tau_norm"] == 1 and perfect["final_score"] == 1
    reversed_ = judge.event_ordering_metrics(["a", "b", "c"], ["c", "b", "a"])
    assert reversed_["f1"] == 1 and reversed_["tau_norm"] == 0 and reversed_["final_score"] == 0
    partial = judge.event_ordering_metrics(["a", "b", "c"], ["a", "x", "c"])
    # TP {a, c}, FP {x}, FN {b}; union ranks ref (1,2,3,5) vs sys (1,5,3,2): 3 concordant, 3 discordant pairs
    assert partial["f1"] == pytest.approx(2 / 3) and partial["tau_norm"] == pytest.approx(0.5)
    assert partial["final_score"] == pytest.approx(1 / 3)
    empty = judge.event_ordering_metrics(["a", "b"], [""])
    assert empty["f1"] == 0 and empty["final_score"] == 0
    swap = judge.event_ordering_metrics(["a", "b", "c", "d"], ["a", "c", "b", "d"])  # one discordant of 6
    assert swap["tau_norm"] == pytest.approx((4 / 6 + 1) / 2)


def test_kendall_tau_b_with_ties():
    # x = (1,2,3,3), y = (1,3,2,3): C=3, D=1, tie only in x: 1, tie only in y: 1 -> (3-1)/sqrt(5*5) = 0.4
    assert judge.kendall_tau_b([1, 2, 3, 3], [1, 3, 2, 3]) == pytest.approx(0.4)
    assert judge.kendall_tau_b([1, 1], [2, 2]) == 0.0


def test_event_ordering_alignment_and_score_choice():
    rubric = ("Core functionality", "Transaction error handling", "Security and deployment")
    keywords = {"Core functionality": "core", "Transaction error handling": "error",
                "Security and deployment": "security"}

    def responder(m, p):
        if m[0]["role"] == "system":
            ref = m[1]["content"].split("First snippet: ")[1].split("\n\nSecond snippet: ")[0]
            cand = m[1]["content"].split("\n\nSecond snippet: ")[1]
            assert p["max_tokens"] == 8
            return "YES" if keywords[ref] in cand.lower() else "NO"
        return _scores(1.0, 0.5, 0.0)

    q = q_beam("event_ordering", rubric)
    answer = "1) Security hardening\n2) Core setup\n3) Error handling for transactions"
    v = judge.judge_beam(chat(responder), q, answer)
    eo = v["event_ordering"]
    assert [d["matched"] for d in v["alignment"]] == [2, 0, 1]
    assert eo["f1"] == 1.0 and v["score_field"] == "final_score" and v["score"] == eo["final_score"]
    assert v["llm_judge_score"] == 0.5
    # ref order (core, error, security) vs answer (security, core, error): C=1, D=2 -> tau -1/3
    assert eo["tau_norm"] == pytest.approx((1 - 1 / 3) / 2)
    v2 = judge.judge_beam(chat(responder), q, answer, eo_field="llm_judge_score")
    assert v2["score"] == 0.5
    v3 = judge.judge_beam(chat(responder), q, answer, eo_field="tau_norm")
    assert v3["score"] == pytest.approx(1 / 3)


# ---------------------------------------------------------------- caching and resume

def test_cache_hits_and_keys(tmp_path):
    cache = CallCache(tmp_path / "c.sqlite")
    be = FakeBackend(lambda m, p: "out")
    c = CachedChat(be, cache)
    msgs = [{"role": "user", "content": "hi"}]
    a = c.complete(msgs, max_tokens=8)
    b = c.complete(msgs, max_tokens=8)
    assert be.calls == 1 and not a.cached and b.cached and b.text == "out"
    c.complete(msgs, max_tokens=9)
    c.complete(msgs, max_tokens=8, think=False)
    CachedChat(FakeBackend(lambda m, p: "out", model="other"), cache).complete(msgs, max_tokens=8)
    assert be.calls == 3 and len(cache) == 4
    # a second process (new CachedChat over the same file) is served from disk
    be2 = FakeBackend(lambda m, p: "different")
    assert CachedChat(be2, CallCache(tmp_path / "c.sqlite")).complete(msgs, max_tokens=8).text == "out"
    assert be2.calls == 0


def test_errors_are_not_cached(tmp_path):
    cache = CallCache(tmp_path / "c.sqlite")
    state = {"fail": True}

    def responder(m, p):
        if state["fail"]:
            raise RuntimeError("server down")
        return "ok"
    be = FakeBackend(responder)
    c = CachedChat(be, cache)
    with pytest.raises(RuntimeError):
        c.complete([{"role": "user", "content": "x"}])
    state["fail"] = False
    assert c.complete([{"role": "user", "content": "x"}]).text == "ok" and len(cache) == 1


def _run_fixture(tmp_path, reader_responder, judge_responder):
    cache = CallCache(tmp_path / "cache.sqlite")
    rb, jb = FakeBackend(reader_responder, "reader"), FakeBackend(judge_responder, "judge")
    runner = run.Tier1Runner(CachedChat(rb, cache), CachedChat(jb, cache), tmp_path / "out", progress=False)
    return runner, rb, jb


def test_run_resume_and_cache(tmp_path, locomo_raw):
    qs = [q_locomo(i, category=c) for i, c in enumerate(["single-hop", "temporal", "multi-hop"])]
    its = {q["qa_id"]: mk_items([f"Caroline: fact {q['qa_id']}"]) for q in qs}
    fail = {"q1": True}

    def reader_resp(m, p):
        if "(1)" in m[0]["content"] and fail["q1"]:
            raise RuntimeError("timeout")
        return "Berlin"
    runner, rb, jb = _run_fixture(tmp_path, reader_resp, lambda m, p: '{"label": "CORRECT"}')
    spec = run.RunSpec(dataset="locomo_refined", arm="t", budget=8192, concurrency=2)
    s1 = runner.run(spec, qs, its)
    assert s1["errors"]["reader"] == 1 and s1["overall"]["n"] == 3
    assert rb.calls == 3 and jb.calls == 2  # q1's reader failed, so it was never judged
    fail["q1"] = False
    s2 = runner.run(spec, qs, its)  # resume: only the failed question runs again
    assert rb.calls == 4 and s2["errors"]["reader"] == 0 and s2["overall"]["score"] == 1.0
    rows = [json.loads(x) for x in (tmp_path / "out" / "locomo_refined_t_8192.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and {r["qa_id"] for r in rows} == {q["qa_id"] for q in qs}
    assert rows[0]["n_kept"] == 1 and rows[0]["evidence_in_context"] == 1.0
    assert set(s2["by_category"]) == {"single-hop", "temporal", "multi-hop"}
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["locomo_refined_t_8192"]["overall"]["n"] == 3
    # a fresh directory with the same cache costs no model calls at all
    runner2 = run.Tier1Runner(runner.reader_chat, runner.judge_chat, tmp_path / "out2", progress=False)
    before = (rb.calls, jb.calls)
    s3 = runner2.run(spec, qs, its)
    assert (rb.calls, jb.calls) == before and s3["overall"]["score"] == 1.0
    assert s3["timing"]["reader"]["cached"] == 3
    # changing the configuration of an existing directory is refused
    with pytest.raises(ValueError, match="different configuration"):
        runner.run(run.RunSpec(dataset="locomo_refined", arm="t", budget=8192, scope="items"), qs, its)


def test_run_beam_summary_alternatives(tmp_path):
    qa = q_beam("event_ordering", ("A", "B"))
    qb = q_beam("information_extraction", ("x",))

    def judge_resp(m, p):
        if m[0]["role"] == "system":
            return "NO"
        n = m[0]["content"].count("\n[") + 1
        return _scores(*([1.0] * n))
    runner, _, _ = _run_fixture(tmp_path, lambda m, p: "first\nsecond", judge_resp)
    s = runner.run(run.RunSpec(dataset="beam_100k", arm="t", budget=8192), [qa, qb],
                   {qa["qa_id"]: mk_items(["c1"]), qb["qa_id"]: mk_items(["c2"])})
    alt = s["beam_alternatives"]
    assert alt["event_ordering_scored_by_llm_judge_score"] == 1.0
    assert alt["event_ordering_scored_by_final_score"] == 0.5  # no line aligned: F1 0 for the EO question
    assert s["overall"]["score"] == 0.5


# ---------------------------------------------------------------- items adapter, selection, comparison

def test_load_items_formats(tmp_path):
    arm = tmp_path / "arm.jsonl"
    arm.write_text(json.dumps({"qa_id": "q1", "items": [{"content": "a", "message_ids": ["m1", "m2"], "score": 0.5},
                                                        {"content": "b", "message_ids": "m3"}]}) + "\n")
    got = items.load_items(arm)["q1"]
    assert [i.content for i in got] == ["a", "b"] and got[0].message_ids == ["m1", "m2"] and got[1].score is None
    svc = tmp_path / "svc.jsonl"
    svc.write_text(json.dumps({"qa_id": "q1", "response": {"data": [{"id": "x", "content": "c", "score": 1}]}})
                   + "\n" + json.dumps({"qa_id": "q2", "data": [{"id": "y", "content": {"k": 1}}]}) + "\n")
    got = items.load_items(svc)
    assert got["q1"][0].message_ids == ["x"] and got["q2"][0].content == '{"k": 1}'
    mapping = tmp_path / "m.json"
    mapping.write_text(json.dumps({"q9": {"data": [{"id": "z", "content": "zz"}]}}))
    assert items.load_items(mapping)["q9"][0].content == "zz"
    dup = tmp_path / "dup.jsonl"
    dup.write_text((json.dumps({"qa_id": "q", "items": []}) + "\n") * 2)
    with pytest.raises(ValueError, match="duplicate"):
        items.load_items(dup)


def test_select_questions_stratified():
    qs = [{"qa_id": f"q{i}", "category": c} for i, c in enumerate("aaaabbbbccccdddd")]
    sel = run.select_questions(qs, 4, seed=1)
    assert sorted(q["category"] for q in sel) == ["a", "b", "c", "d"]
    assert sel == sorted(sel, key=lambda q: int(q["qa_id"][1:]))
    assert run.select_questions(qs, 4, seed=1) == sel
    assert [q["qa_id"] for q in run.select_questions(qs, qa_ids=["q3", "q1"])] == ["q1", "q3"]


def test_mcnemar_and_bootstrap(tmp_path):
    assert compare.mcnemar(10, 2)["p_exact"] == pytest.approx(2 * (1 + 12 + 66) / 4096)
    assert compare.mcnemar(0, 0)["p_exact"] == 1.0
    lo, hi = compare.bootstrap_ci(np.array([0.1] * 50), 2000)
    assert lo == pytest.approx(0.1) and hi == pytest.approx(0.1)

    def write(path, scores, arm):
        path.write_text("".join(json.dumps({"qa_id": f"q{i}", "dataset": "locomo_refined", "budget": 8192,
                                            "arm": arm, "category": "c", "score": s}) + "\n"
                                for i, s in enumerate(scores)))
    x, y = tmp_path / "x.jsonl", tmp_path / "y.jsonl"
    write(x, [1] * 60 + [0] * 40, "X")
    write(y, [1] * 50 + [0] * 50, "Y")
    r = compare.compare(x, y, n_boot=2000)
    assert r["diff"] == pytest.approx(0.1) and r["mcnemar"]["b"] == 10 and r["mcnemar"]["c"] == 0
    assert r["ci_excludes_zero"] and r["ci95"][0] > 0
    assert "McNemar" in compare.format_report(r)


def test_context_overflow_shrinks_rank_order_prefix(tmp_path, locomo_raw):
    class OverflowBackend(FakeBackend):
        def request(self, messages, *, max_tokens, json_mode, think, temperature):
            self.calls += 1
            model_tokens = int(reader.count_tokens(messages[-1]["content"]) * 1.2)
            if model_tokens > 2000:  # what Ollama answers with truncate=false
                return Completion("", seconds=0.01, finish_reason="context_overflow",
                                  meta={"model_prompt_tokens": model_tokens, "ctx": 2000})
            return Completion("Berlin", prompt_tokens=model_tokens, completion_tokens=2, finish_reason="stop")

    be = OverflowBackend(None)
    c = CachedChat(be, CallCache(tmp_path / "c.sqlite"))
    contents = [f"Caroline: fact number {i} " + "blah " * 30 for i in range(80)]
    rp, ans, _rec, fb = reader.read_within_context(c, "locomo_refined", q_locomo(), mk_items(contents), 2500)
    assert ans == "Berlin" and fb is not None and fb["budget"] == 2500 and fb["reader_ctx"] == 2000
    assert rp.n_kept < fb["n_kept_at_budget"] and rp.prompt_tokens <= fb["effective_budget"]
    assert int(rp.prompt_tokens * 1.2) <= 2000  # the shrunk prompt fits the fake reader's context
    assert rp.kept_message_ids == [f"locomo_refined:conv-1:D1:{i + 1}" for i in range(rp.n_kept)]
    calls = be.calls
    reader.read_within_context(c, "locomo_refined", q_locomo(), mk_items(contents), 2500)
    # the overflow is asked again (it depends on the server's context size, not in the cache key) and the
    # shrunk call is served from the cache
    assert be.calls == calls + len(fb["tries"])
    assert reader.check_context(30_000, "locomo_refined", 32_768) is not None
    assert reader.check_context(8_192, "locomo_refined", 32_768) is None


def test_unmatched_line_identical_to_reference_counts(locomo_raw):
    """AML quirk kept: an answer line the judge does not call equivalent is still a true positive when it is
    textually identical to a reference event (data/beam/pipeline.py:336-341, 368)."""
    q = q_beam("event_ordering", ("A", "B"))
    v = judge.judge_beam(chat(lambda m, p: "NO" if m[0]["role"] == "system" else _scores(1.0, 1.0)), q, "A\nB")
    assert v["event_ordering"]["f1"] == 1.0 and all(d["matched"] is None for d in v["alignment"])


def test_phased_and_interleaved_give_the_same_rows(tmp_path, locomo_raw):
    qs = [q_locomo(i) for i in range(4)]
    its = {q["qa_id"]: mk_items([f"Caroline: fact {q['qa_id']}"]) for q in qs}
    order = []

    def reader_resp(m, p):
        order.append("r")
        return "Berlin"

    def judge_resp(m, p):
        order.append("j")
        return '{"label": "CORRECT"}' if "move? (1)" not in m[0]["content"] else '{"label": "WRONG"}'
    spec = run.RunSpec(dataset="locomo_refined", arm="t", budget=8192, concurrency=1)
    out = {}
    for phased in (True, False):
        order.clear()
        r = run.Tier1Runner(chat(reader_resp, "reader"), chat(judge_resp, "judge"), tmp_path / str(phased),
                            progress=False, phased=phased)
        s = r.run(spec, qs, its)
        out[phased] = {k: v["score"] for k, v in run._read_rows(r.out_dir / "locomo_refined_t_8192.jsonl").items()}
        assert s["overall"]["score"] == 0.75
        assert "".join(order) == ("rrrrjjjj" if phased else "rjrjrjrj")
    assert out[True] == out[False]


def test_resume_reruns_questions_whose_items_changed(tmp_path, locomo_raw):
    qs = [q_locomo(i) for i in range(3)]
    its = {q["qa_id"]: mk_items([f"Caroline: fact {q['qa_id']}"]) for q in qs}
    runner, rb, _ = _run_fixture(tmp_path, lambda m, p: "Berlin", lambda m, p: '{"label": "CORRECT"}')
    spec = run.RunSpec(dataset="locomo_refined", arm="t", budget=8192)
    runner.run(spec, qs, its)
    assert rb.calls == 3
    its[qs[1]["qa_id"]] = mk_items(["Caroline: a different retrieval result"])
    s = runner.run(spec, qs, its)
    assert rb.calls == 4 and s["overall"]["n"] == 3
    rows = run._read_rows(tmp_path / "out" / "locomo_refined_t_8192.jsonl")
    assert rows[qs[1]["qa_id"]]["items_sha256"] == run.items_sha256(its[qs[1]["qa_id"]])


def test_judge_agreement_sampling_and_keys():
    import importlib.util
    spec = importlib.util.spec_from_file_location("judge_agreement",
                                                  Path(__file__).parent.parent / "scripts" / "judge_agreement.py")
    ja = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ja)
    pairs = {"beam_100k": [{"qa_id": f"b{i}"} for i in range(50)],
             "locomo_refined": [{"qa_id": f"l{i}"} for i in range(500)],
             "longmemeval_s": [{"qa_id": f"m{i}"} for i in range(500)]}
    sample = ja.stratified_sample(pairs, 300, seed=0)
    counts = {d: sum(1 for r in sample if r in pairs[d]) for d in pairs}
    assert len(sample) == 300 and counts["beam_100k"] == 50 and counts["locomo_refined"] + counts["longmemeval_s"] == 250
    assert abs(counts["locomo_refined"] - counts["longmemeval_s"]) <= 1
    assert ja.stratified_sample(pairs, 300, seed=0) == sample
    a = {"score": 0.5, "rubric_scores": [{"score": 1.0}, {"score": 0.0}]}
    b = {"score": 0.5, "rubric_scores": [{"score": 0.0}, {"score": 1.0}]}
    assert ja.verdict_key("beam", a) != ja.verdict_key("beam", b)  # same mean, different nuggets: disagree
    assert ja.verdict_key("binary", {"label": None}) == "UNPARSEABLE"
    assert ja.cohen_kappa([("CORRECT", "CORRECT"), ("WRONG", "WRONG")]) == 1.0
