"""Stage 2 arms and item-level Tier 0 on a tiny synthetic prepared dataset, with a stub embedder (no model server)."""
import hashlib
import json

import numpy as np
import pytest

from tam import config, tier0, tier0v2
from tam.arms import data as arms_data
from tam.arms.backbone import A0Arm, A2Arm, A3Arm, BackboneIndex, parse_variant, render_block
from tam.arms.parity import check_parity
from tam.arms.router import is_temporal, router_report
from tam.service.core import message_key
from tam.tier0v2 import Item, IsolationError, TokenCounter, assert_isolated, mcnemar, paired_diff, score_items


class StubEmbedder:
    """Bag-of-words hashing embedder: deterministic, and similar texts get similar vectors."""
    model = "stub"

    def _vec(self, text):
        v = np.zeros(64, dtype=np.float32)
        for w in text.lower().replace(":", " ").replace("?", " ").split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
        return v / max(np.linalg.norm(v), 1e-9)

    def embed(self, texts, progress=False):
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, 64), np.float32)

    def embed_queries(self, qs):
        return self.embed(qs)


DAY1 = 1709456460000           # 2024-03-03 09:01 UTC
DAY2 = DAY1 + 86_400_000       # 2024-03-04 09:01 UTC
LONG = "Bob: tell me about bread " + "sourdough crumb and crust " * 120


def _m(content, ts, role="user"):
    return {"role": role, "content": content, "timestamp": ts}


ADDS = [
    {"request_id": "toy:u1:chunk-0", "user_id": "toy:u1", "session_id": "toy:u1:s1",
     "messages": [_m("Ann: I moved to Berlin last year", DAY1), _m("Bob: how is the weather there", DAY1),
                  _m("Ann: rainy but I love the museums", DAY1), _m("Bob: did you get a dog", DAY1),
                  _m("Ann: yes his name is Rex", DAY1)],
     "_message_ids": ["toy:u1:D1:1", "toy:u1:D1:2", "toy:u1:D1:3", "toy:u1:D1:4", "toy:u1:D1:5"]},
    {"request_id": "toy:u1:chunk-1", "user_id": "toy:u1", "session_id": "toy:u1:s2",
     "messages": [_m("Ann: I started a new job at a bakery", DAY2), _m(LONG[:400], DAY2), _m(LONG[400:], DAY2),
                  _m("Ann: I bake every morning", DAY2)],
     "_message_ids": ["toy:u1:D2:1", "toy:u1:D2:2#p1", "toy:u1:D2:2#p2", "toy:u1:D2:3"]},
    {"request_id": "toy:u2:chunk-0", "user_id": "toy:u2", "session_id": "toy:u2:s1",
     "messages": [_m("Cat: I moved to Berlin too", DAY1), _m("Dan: nice", DAY1), _m("Cat: my cat is called Rex", DAY1)],
     "_message_ids": ["toy:u2:D1:1", "toy:u2:D1:2", "toy:u2:D1:3"]},
]
QUESTIONS = [
    {"qa_id": "q1", "user_id": "toy:u1", "query": "Where did Ann move?", "options": None, "answer": "Berlin",
     "category": "single-hop", "evidence": ["toy:u1:D1:1"], "governance": None},
    {"qa_id": "q2", "user_id": "toy:u1", "query": "What is the name of the dog?", "options": None, "answer": "Rex",
     "category": "single-hop", "evidence": ["toy:u1:D1:5"], "governance": None},
    {"qa_id": "q3", "user_id": "toy:u1", "query": "When did Ann start the bakery job?", "options": None,
     "answer": "4 March 2024", "category": "temporal", "evidence": ["toy:u1:D2:1"], "governance": "temporal"},
    {"qa_id": "q4", "user_id": "toy:u2", "query": "What is the cat called?", "options": None, "answer": "Rex",
     "category": "single-hop", "evidence": ["toy:u2:D1:3"], "governance": None},
    {"qa_id": "q5", "user_id": "toy:u1", "query": "unlabelled", "options": None, "answer": "x",
     "category": "other", "evidence": [], "governance": None},
]


@pytest.fixture
def toy(tmp_path, monkeypatch):
    root = tmp_path / "prepared" / "toy"
    root.mkdir(parents=True)
    (root / "adds.jsonl").write_text("".join(json.dumps(a) + "\n" for a in ADDS))
    (root / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in QUESTIONS))
    (root / "manifest.json").write_text(json.dumps({"dataset": "toy", "revision": "test"}))
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    return arms_data.load("toy")


@pytest.fixture
def index(toy, tmp_path):
    emb = StubEmbedder()
    vecs = emb.embed([m.content for m in toy.msgs])
    ix = BackboneIndex(toy, vecs, lambda t: emb.embed_queries([t])[0], tmp_dir=tmp_path / "tmp")
    yield ix
    ix.close()


def _ids(items):
    return [sorted(it.message_ids) for it in items]


# ------------------------------------------------------------------------------------------------ data
def test_load_folds_split_parts_and_keeps_user_scope(toy):
    assert len(toy.msgs) == 12 and len(toy.by_user) == 2
    assert toy.owner["toy:u1:D2:2"] == "toy:u1"
    s2 = toy.sessions["toy:u1"]["toy:u1:s2"]
    assert [m.spos for m in s2] == [0, 1, 2, 3] and s2[0].sidx == 1
    assert len(toy.scored_questions) == 4
    m = toy.msgs[0]
    assert m.rendered == "[2024-03-03 09:01] Ann: I moved to Berlin last year"
    assert m.service_id == "msg_" + message_key("toy:u1", "toy:u1:chunk-0", 0)


# ------------------------------------------------------------------------------------------------ Tier 0 v2
def test_budget_prefix_with_multi_message_items():
    tok = TokenCounter()
    window = Item("[2024-03-03 09:01] Ann: alpha beta gamma\nBob: delta epsilon\nAnn: zeta eta theta",
                  frozenset({"e1", "x", "e2"}), 1.0,
                  (("e1", 38), ("x", 57), ("e2", 79)))
    single = Item.single("[2024-03-03 09:01] Ann: the third piece of evidence", "e3", 0.5)
    q = {"qa_id": "q", "evidence": ["e1", "e2#p1", "e3"]}
    tw, ts = tok(window.content) + 4, tok(single.content) + 4
    row = score_items(q, [window, single], budgets=(tw, tw + ts), tok=tok)
    assert row[f"budget{tw}"] == pytest.approx(2 / 3) and row[f"budget{tw}_all"] == 0.0
    assert row[f"budget{tw + ts}"] == 1.0 and row[f"budget{tw + ts}_all"] == 1.0
    assert row["recall@10"] == 1.0 and row["first_evidence_rank"] == 1
    assert row["items_before_first_evidence"] == 0 and row["tokens_before_first_evidence"] == 0
    assert row["tokens_total"] == tw + ts and row[f"read{tw}"] == tw and row[f"nitems{tw}"] == 1
    # a budget that cuts the window: whole-item rule credits nothing, the cut prefix credits e1 (it ends early)
    b = tok(window.content[:38]) + 4 + 1
    row = score_items(q, [window, single], budgets=(b,), tok=tok)
    assert row[f"budget{b}"] == 0.0 and row[f"cut{b}"] == pytest.approx(1 / 3)
    # evidence ranked after a larger item: tokens and items before the first evidence
    row = score_items({"qa_id": "q", "evidence": ["e3"]}, [window, single], budgets=(tw,), tok=tok)
    assert row["items_before_first_evidence"] == 1 and row["tokens_before_first_evidence"] == tw
    assert row[f"budget{tw}"] == 0.0


def test_single_message_items_match_tier0(toy):
    """With one message per item, tier0v2 scores exactly as tam/tier0.py does."""
    msgs, _, _ = tier0.load_prepared("toy")
    by = {m.mid: m for m in msgs}
    ranked = [(by[i], 0.0) for i in ["toy:u1:D2:2#p1", "toy:u1:D1:2", "toy:u1:D1:1", "toy:u1:D2:2#p2"]]
    q = {"qa_id": "x", "category": None, "governance": None, "evidence": ["toy:u1:D1:1", "toy:u1:D2:2"]}
    old = tier0.score_question(q, ranked, {})
    new = score_items(q, [Item.single(tier0.render(m), m.mid) for m, _ in ranked])
    for k in ["recall@10", "budget8192", "budget8192_all", "budget117760", "tokens_to_first_evidence"]:
        assert new[k] == old[k], k
    assert new["tokens_total"] == old["tokens_top_k"]


def test_isolation_assertion(toy):
    mine = Item.single("x", "toy:u1:D1:1")
    theirs = Item.single("y", "toy:u2:D1:1")
    assert_isolated([mine], "toy:u1", toy.owner)
    with pytest.raises(IsolationError):
        assert_isolated([mine, theirs], "toy:u1", toy.owner)
    with pytest.raises(IsolationError):
        tier0v2.evaluate(lambda u, q, o, k: [theirs], toy.scored_questions[:1], toy.owner)


def test_paired_bootstrap_and_mcnemar_on_known_examples():
    a = [{"qa_id": i, "v": 1.0} for i in range(40)]
    b = [{"qa_id": i, "v": 0.0} for i in range(40)]
    c = paired_diff(a, b, "v", n_boot=2000, seed=1)
    assert c["diff"] == 100.0 and c["lo"] == 100.0 and c["hi"] == 100.0
    # d = 1 for 10 of 40 questions: mean 25 points; the 95% interval of the mean of a 0/1 vector with p = .25
    # and n = 40 is about +-13.4 points (normal approximation [11.6, 38.4]; the bootstrap moves in 2.5-point steps)
    a2 = [{"qa_id": i, "v": 1.0 if i < 10 else 0.0} for i in range(40)]
    c = paired_diff(a2, b, "v", n_boot=10_000, seed=0)
    assert c["diff"] == 25.0 and 10.0 <= c["lo"] <= 15.0 and 35.0 <= c["hi"] <= 40.0
    assert paired_diff(a2, b, "v", n_boot=10_000, seed=0) == c  # seeded: reproducible
    m = mcnemar(b, a2, "v")
    assert (m["a_only"], m["b_only"]) == (0, 10) and m["p"] == pytest.approx(2 / 2 ** 10)
    five = [{"qa_id": i, "v": 1.0 if i < 5 else 0.0} for i in range(40)]
    assert mcnemar(b, five, "v")["p"] == pytest.approx(0.0625)
    assert mcnemar(a, a, "v")["p"] == 1.0
    with pytest.raises(ValueError):
        paired_diff(a[:5], b, "v")


# ------------------------------------------------------------------------------------------------ A0 / A2 / A3
def test_a0_is_bm25_only_and_in_user(index):
    items = A0Arm(index).search("toy:u1", "Berlin", None, 100)
    assert _ids(items) == [["toy:u1:D1:1"]]
    assert items[0].content.startswith("[2024-03-03 09:01] Ann:")


def test_service_mode_is_the_fused_ranking(index):
    arm = A2Arm(index, **parse_variant("msg0"))
    items = arm.search("toy:u1", "Where did Ann move to Berlin?", None, 100)
    fused = index.fused("toy:u1", "Where did Ann move to Berlin?")
    assert [it.item_id for it in items] == [m.service_id for m, _ in fused][:100]
    assert all(len(it.message_ids) == 1 for it in items)
    assert len(items) == 9  # every u1 message is a vector candidate (split parts are separate), nothing of u2's


def test_neighbour_expansion_stays_in_session_and_user(index, toy):
    arm = A2Arm(index, gran="msg", seeds=20, radius=1)
    for q in ["bakery job", "Rex", "Berlin", "sourdough bread"]:
        items = arm.search("toy:u1", q, None, 100)
        assert_isolated(items, "toy:u1", toy.owner)
        seen = [b for it in items for b in it.message_ids]
        assert len(seen) == len(set(seen)) or "toy:u1:D2:2" in seen  # only the two split parts share a base id
        assert len(items) == len({it.item_id for it in items})        # no message twice
    # the window of the first message of session 2 holds no message of session 1
    m = toy.sessions["toy:u1"]["toy:u1:s2"][0]
    assert [n.session_id for n in index.window(m, 1)] == ["toy:u1:s2", "toy:u1:s2"]
    last_s1 = toy.sessions["toy:u1"]["toy:u1:s1"][-1]
    assert [n.base for n in index.window(last_s1, 1)] == ["toy:u1:D1:4", "toy:u1:D1:5"]
    # with seeds, each seed's window comes in session order: previous, seed, next
    fused = index.fused("toy:u1", "museums")
    first = fused[0][0]
    out = A2Arm(index, gran="msg", seeds=1).search("toy:u1", "museums", None, 100)
    assert [it.item_id for it in out[:3]] == [n.service_id for n in index.window(first, 1)]


def test_windows_merge_and_dedupe(index, toy):
    arm = A2Arm(index, gran="win", seeds=100, radius=1)
    items = arm.search("toy:u1", "Ann Bob", None, 100)
    seen = [m for it in items for m in it.message_ids]
    assert len(seen) == len(set(seen)) or seen.count("toy:u1:D2:2") == 1
    # with every message a seed, the windows cover whole sessions and merge into one item per session
    assert sorted(len(it.message_ids) for it in items) == [3, 5]
    s1 = next(it for it in items if "toy:u1:D1:1" in it.message_ids)
    assert s1.content.startswith("[2024-03-03 09:01] Ann: I moved to Berlin")
    assert s1.content.count("[2024-03-03 09:01]") == 1          # the date once, as it does not change
    assert [b for b, _ in s1.spans] == ["toy:u1:D1:%d" % i for i in range(1, 6)]
    assert s1.spans[-1][1] == len(s1.content)
    assert all(s1.content[:end].endswith(m.content) for (b, end), m in
               zip(s1.spans, toy.sessions["toy:u1"]["toy:u1:s1"]))
    one = A2Arm(index, gran="win", seeds=1).search("toy:u1", "museums", None, 100)
    assert len(one[0].message_ids) == 3 and all(len(it.message_ids) == 1 for it in one[1:])


def test_whole_session_items(index, toy):
    items = A2Arm(index, gran="sess").search("toy:u1", "bakery job", None, 100)
    assert len(items) == 2
    assert items[0].message_ids == {"toy:u1:D2:1", "toy:u1:D2:2", "toy:u1:D2:3"}  # split parts folded
    assert items[0].content.startswith("[2024-03-04 09:01] Ann: I started a new job")
    content, spans = render_block(toy.sessions["toy:u1"]["toy:u1:s2"])
    assert items[0].content == content and len(spans) == 4
    assert items[1].message_ids == {"toy:u1:D1:%d" % i for i in range(1, 6)}
    mixed = render_block(toy.sessions["toy:u1"]["toy:u1:s1"][-1:] + toy.sessions["toy:u1"]["toy:u1:s2"][:1])[0]
    assert mixed.count("[2024-03-0") == 2                            # a new date line when the date changes


def test_fit_widens_windows_only_when_the_budget_allows(index):
    tok = TokenCounter()
    arm = A2Arm(index, gran="fit", tok=tok)
    big = arm.search("toy:u1", "museums", None, 100, budget=100_000)
    small = arm.search("toy:u1", "museums", None, 100, budget=50)
    assert len(big) == 2 and len(small) == 9          # windows merged to sessions vs single messages
    assert arm.budget_aware and parse_variant("fitw0.5")["bm25_weight"] == 0.5


def test_router_regexes():
    yes = ["When did Caroline go to the LGBTQ support group?", "What date was the concert?",
           "How long has Ann lived in Berlin?", "Did she move before or after the wedding?",
           "What was the first car I bought?", "Which happened last?", "What did Nate do in October 2023?",
           "How many days did the trip take?", "What did I buy in May?", "What happened yesterday?",
           "In what order did I visit the three cities?"]
    no = ["Where did Ann move?", "What is the name of the dog?", "What may Caroline paint?",
          "Who is Caroline's best friend?", "What does Melanie like to eat?"]
    assert all(is_temporal(q) for q in yes), [q for q in yes if not is_temporal(q)]
    assert not any(is_temporal(q) for q in no), [q for q in no if is_temporal(q)]
    rep = router_report(QUESTIONS[:4])
    assert rep["tp"] == 1 and rep["fn"] == 0


def test_a3_whole_history_when_it_fits_and_time_order(index, toy):
    tok = TokenCounter()
    a3 = A3Arm(A2Arm(index, gran="msg", seeds=0, tok=tok), tok)
    hist, total = a3.history_items("toy:u1", 100)
    assert [sorted(it.message_ids)[0] for it in hist] == ["toy:u1:D1:1", "toy:u1:D2:1"]  # chronological sessions
    assert a3.search("toy:u1", "Where did Ann move?", None, 100, budget=total) == hist
    # below the history's size: A2's items; for a temporal question the prefix that fits is in time order
    small = a3.search("toy:u1", "When did Ann start the bakery job?", None, 100, budget=total - 1)
    base = A2Arm(index, gran="msg", seeds=0).search("toy:u1", "When did Ann start the bakery job?", None, 100)
    k = a3.fit_count(base, total - 1)
    assert sorted(small[:k], key=lambda it: it.item_id) == sorted(base[:k], key=lambda it: it.item_id)
    assert [it.time for it in small[:k]] == sorted(it.time for it in small[:k])
    assert small[:k] != base[:k]                              # the order changed
    plain = a3.search("toy:u1", "Where did Ann move?", None, 100, budget=total - 1)
    assert plain == A2Arm(index, gran="msg", seeds=0).search("toy:u1", "Where did Ann move?", None, 100)
    rows = tier0v2.evaluate(a3.search, toy.scored_questions, toy.owner, budget_aware=True,
                            budgets=(total - 1, total), tok=tok)
    assert all(r[f"budget{total}_all"] == 1.0 for r in rows if r["user_id"] == "toy:u1")


# ------------------------------------------------------------------------------------------------ parity hook
def _service_reply(items):
    return {"data": [{"id": it.item_id, "content": it.content, "score": round(it.score, 6)} for it in items]}


def test_parity_check_on_synthetic_replies(index):
    arm = A2Arm(index, gran="msg", seeds=0)
    cases = [("toy:u1", "Where did Ann move?"), ("toy:u2", "What is the cat called?")]
    replies = [_service_reply(arm.search(u, q, None, 100)) for u, q in cases]
    rep = check_parity(cases, replies, arm)
    assert rep["summary"]["identical"] == 2 and rep["summary"]["different"] == 0
    # two items with equal score swapped: same up to ties
    tied = json.loads(json.dumps(replies[0]))
    tied["data"][2]["score"] = tied["data"][3]["score"]
    tied["data"][2], tied["data"][3] = tied["data"][3], tied["data"][2]
    arm_tied = _TiedArm(arm, tied)
    rep = check_parity(cases[:1], [tied], arm_tied)
    assert rep["summary"]["ties"] == 1, rep["cases"]
    # untied swap, changed content, dropped item: different
    swapped = json.loads(json.dumps(replies[0]))
    swapped["data"][0], swapped["data"][1] = swapped["data"][1], swapped["data"][0]
    edited = json.loads(json.dumps(replies[0]))
    edited["data"][1]["content"] += " (edited)"
    short = {"data": replies[0]["data"][:-1]}
    rep = check_parity(cases[:1] * 3, [swapped, edited, short], arm)
    assert rep["summary"]["different"] == 3 and rep["cases"][0]["first_diff"] == 0
    assert rep["cases"][1]["content_mismatch"] == 1
    with pytest.raises(ValueError):
        check_parity(cases, replies, A2Arm(index, gran="win", seeds=20))
    with pytest.raises(ValueError):
        check_parity(cases, replies, A2Arm(index, gran="msg", seeds=0, bm25_weight=0.5))


def test_parity_tolerates_ties_in_the_input_lists(tmp_path):
    """Two identical messages tie in cosine and in BM25; the service may return them in either order, which gives
    different fused scores (1/61 + 1/61 vs 1/62 + 1/62), so only the input-tie check accepts the swap."""
    adds = [{"request_id": "d:u3:chunk-0", "user_id": "d:u3", "session_id": "d:u3:s1",
             "messages": [_m("Eve: I love green tea", DAY1), _m("Eve: I love green tea", DAY1),
                          _m("Eve: coffee is fine too", DAY1)],
             "_message_ids": ["d:u3:1", "d:u3:2", "d:u3:3"]}]
    data = arms_data.build("dup", adds, [], {})
    emb = StubEmbedder()
    ix = BackboneIndex(data, emb.embed([m.content for m in data.msgs]), lambda t: emb.embed_queries([t])[0],
                       tmp_dir=tmp_path)
    try:
        arm = A2Arm(ix, gran="msg", seeds=0)
        items = arm.search("d:u3", "green tea", None, 100)
        assert items[0].score != items[1].score and items[0].content == items[1].content
        reply = _service_reply(items)
        swapped = json.loads(json.dumps(reply))
        swapped["data"][0]["id"], swapped["data"][1]["id"] = reply["data"][1]["id"], reply["data"][0]["id"]
        rep = check_parity([("d:u3", "green tea")] * 2, [reply, swapped], arm)
        assert [c["status"] for c in rep["cases"]] == ["identical", "input-ties"]
    finally:
        ix.close()


class _TiedArm:
    """A2 whose scores for the swapped pair are equal, as a service reply with a genuine tie would show."""
    gran, seeds, bm25_weight = "msg", 0, 1.0

    def __init__(self, arm, reply):
        self.arm, self.ix, self.scores = arm, arm.ix, {d["id"]: d["score"] for d in reply["data"]}

    def search(self, u, q, o, k):
        return [Item(it.content, it.message_ids, self.scores.get(it.item_id, it.score), it.spans, it.time,
                     it.item_id) for it in self.arm.search(u, q, o, k)]


# ------------------------------------------------------------------------------------------------ A1 (InvMem)
@pytest.fixture
def invmem():
    from tam.arms import invmem
    if not (invmem.INVMEM_SRC / "vanilla_rag" / "memory_store.py").exists():
        pytest.skip("InvMem source not present at %s" % invmem.INVMEM_SRC)
    return invmem


def test_a1_runs_invmem_own_code_and_maps_rows_back(toy, tmp_path, invmem):
    emb = StubEmbedder()
    doc_vecs = {m.content: v for m, v in zip(toy.msgs, emb.embed([m.content for m in toy.msgs]))}
    qs = toy.scored_questions
    query_vecs = dict(zip([q["query"] for q in qs], emb.embed_queries([q["query"] for q in qs])))
    a1 = invmem.A1Arm(toy, emb, doc_vecs, query_vecs, tmp_dir=tmp_path)
    try:
        assert a1.ms.__file__.startswith(str(invmem.INVMEM_SRC))        # their module, not a copy
        assert a1.store.lexical_weight == 0.5 and a1.store.result_window == 1
        assert a1.store.result_window_seed_k == 20 and a1.store.retrieval_mode == "hybrid"
        # every stored row maps to one prepared message; the long split part is several InvMem chunks
        long_rows = [r for r, m in a1.row_msg.items() if m.base == "toy:u1:D2:2"]
        assert a1.chunks == len(a1.row_msg) > len(toy.msgs) and len(long_rows) >= 3
        expected = sum(1 for m in toy.msgs for c in a1.ms.split_memory_text(m.content, 320, 40) if c not in doc_vecs)
        assert a1.emb.fallbacks == expected >= 1
        items = a1.search("toy:u1", "What is the name of the dog?", None, 100)
        assert_isolated(items, "toy:u1", toy.owner)
        assert len(items) == len([m for m in a1.row_msg.values() if m.user_id == "toy:u1"])
        assert items[0].content.startswith("[user | 2024-03-0")
        assert "toy:u1:D1:5" in {b for it in items[:5] for b in it.message_ids}
        # InvMem's own window order: the seed, then its previous and next rows (memory_store.py:570-579)
        first = a1.row_msg[items[0].item_id]
        assert {b for it in items[1:3] for b in it.message_ids} <= {n.base for n in
                                                                   toy.sessions["toy:u1"][first.session_id]}
        rows = tier0v2.evaluate(a1.search, qs, toy.owner)
        assert {r["qa_id"] for r in rows} == {"q1", "q2", "q3", "q4"}
        assert a1.search("toy:u2", "What is the cat called?", None, 2)[0].message_ids == {"toy:u2:D1:3"}
    finally:
        a1.close()
    assert not a1.dir.exists()


def test_a1_parent_fallback_for_uncached_chunks(toy, tmp_path, invmem):
    """Chunk texts missing from the cache take their source message's vector (policy "parent")."""
    big = "Ann: " + " ".join("word%d" % i for i in range(700))
    adds = [dict(ADDS[0], messages=ADDS[0]["messages"][:1] + [_m(big, DAY1)],
                 _message_ids=["toy:u1:D1:1", "toy:u1:D1:9"])]
    data = arms_data.build("toy2", adds, [], {})
    emb = StubEmbedder()
    doc_vecs = {m.content: v for m, v in zip(data.msgs, emb.embed([m.content for m in data.msgs]))}
    a1 = invmem.A1Arm(data, emb, doc_vecs, {}, tmp_dir=tmp_path)
    try:
        chunks = a1.ms.split_memory_text(big, 320, 40)
        assert len(chunks) == 3 and a1.chunks == 4 and a1.emb.fallbacks == 3
        assert {m.base for m in a1.row_msg.values()} == {"toy:u1:D1:1", "toy:u1:D1:9"}
        items = a1.search("toy:u1", "word5", None, 10)       # query embedded on the fly (not precomputed)
        assert a1.emb.embedded_queries == 1 and len(items) == 4
        assert sum(1 for it in items if it.message_ids == {"toy:u1:D1:9"}) == 3
    finally:
        a1.close()
    with pytest.raises(KeyError):
        invmem.A1Arm(data, emb, doc_vecs, {}, tmp_dir=tmp_path, missing="fail")


def test_item_dump_for_tier1(index, toy, tmp_path):
    """--dump-items writes what tam/tier1/items.py reads: one line per question, items in rank order."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "compare_arms", Path(__file__).resolve().parent.parent / "scripts" / "compare_arms.py")
    ca = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ca)                               # no re-exec when imported
    tok = TokenCounter()
    arm = A2Arm(index, gran="fit", tok=tok)
    sink = ca.ItemDump(tmp_path / "items", arm.label, "toy", (50, 117_760))
    tier0v2.evaluate(arm.search, toy.scored_questions, toy.owner, budgets=(50, 117_760), budget_aware=True,
                     tok=tok, on_items=sink.write)
    sink.close()
    lines = [json.loads(x) for x in open(tmp_path / "items" / "A2_fit_toy.jsonl")]
    assert [x["qa_id"] for x in lines] == ["q1", "q2", "q3", "q4"]
    assert all(set(i) == {"content", "message_ids", "score"} for x in lines for i in x["items"])
    small = [json.loads(x) for x in open(tmp_path / "items" / "A2_fit@50_toy.jsonl")]
    assert len(small[0]["items"]) > len(lines[0]["items"])      # single messages under the small budget
    try:
        from tam.tier1.items import load_items
    except ImportError:
        return
    assert set(load_items(tmp_path / "items" / "A2_fit_toy.jsonl")) == {"q1", "q2", "q3", "q4"}


# ------------------------------------------------------------------------------------------------ A2 chunk variants
def _synthetic_texts():
    import random
    rng = random.Random(7)
    words = ["sourdough", "crumb", "crust", "Berlin", "rex_2", "42", "x", "naïve", "café", "über", "日本", "語",
             "API", "v1.2", "e-mail", "(", ")", "!", "?", "--", "...", "“quoted”", " ", "→", "#", "`code`"]
    seps = [" ", " ", " ", "  ", "\n", "\n\n", "\t", ""]
    out = ["", "   ", "\n\t", "Ann: hi", "  Ann: padded  ", "é", "café", "日本語のテキスト", "!!!",
           "Bob: " + " ".join("w%d" % i for i in range(320)),    # exactly 322 tokens ("Bob", ":", 320 words)
           " ".join("w%d" % i for i in range(320)),              # exactly 320: one chunk
           " ".join("w%d" % i for i in range(321)),              # 321: two chunks
           " ".join("w%d" % i for i in range(600)) + " trailing é"]
    for n in (5, 50, 319, 320, 321, 559, 560, 561, 1000, 2500):
        out.append("".join(rng.choice(words) + rng.choice(seps) for _ in range(n)))
    return out


def test_chunker_matches_invmem_on_synthetic_text(invmem):
    """tam.arms.chunked's spans give exactly InvMem's split_memory_text chunks, and the same token windows as its
    chunking.py (chunk_document joins the tokens with spaces; same boundaries)."""
    from tam.arms.chunked import TOKEN_PATTERN, chunk_spans, split_text
    ms = invmem.import_invmem()
    from vanilla_rag import chunking
    from vanilla_rag.schema import Document
    assert TOKEN_PATTERN.pattern == chunking.TOKEN_PATTERN.pattern
    for text in _synthetic_texts():
        for size, overlap in ((320, 40), (5, 2), (7, 0), (2, 1), (1, 0)):
            ours = split_text(text, size, overlap)
            assert ours == ms.split_memory_text(text, size, overlap), (text[:40], size, overlap)
            assert [text[s:e] for s, e in chunk_spans(text, size, overlap)] == ours
            if ours:
                docs = chunking.chunk_document(Document(id="d", text=text, title="t", metadata={}), size, overlap)
                assert [" ".join(TOKEN_PATTERN.findall(c)) for c in ours] == [d.text for d in docs]
    for size, overlap in ((0, 0), (5, 5), (5, -1)):
        with pytest.raises(ValueError):
            split_text("a b c", size, overlap)
        with pytest.raises(ValueError):
            ms.split_memory_text("a b c", size, overlap)


def _chunk_index(toy, chunk_tokens, overlap=40, calls=None):
    from tam.arms.chunked import ChunkIndex
    emb = StubEmbedder()
    vecs = emb.embed([m.content for m in toy.msgs])

    def embed_docs(texts):
        if calls is not None:
            calls.append(list(texts))
        return emb.embed(list(texts))
    return ChunkIndex(toy, vecs, embed_docs, lambda t: emb.embed_queries([t])[0], chunk_tokens=chunk_tokens,
                      overlap_tokens=overlap)


def test_chunk_variant_without_long_messages_is_a2(index, toy):
    """When no message is longer than a chunk, the chunk variant returns exactly A2 w0's items (LoCoMo case)."""
    from tam.arms.chunked import ChunkArm, parse_chunk_variant
    calls = []
    cix = _chunk_index(toy, 5000, calls=calls)
    assert cix.split_messages == 0 and cix.unit_count == len(toy.msgs) and calls == []
    tok = TokenCounter()
    for v in ("fitw0", "msg0w0", "msg20w0"):
        a2 = A2Arm(index, **parse_variant(v), tok=tok)
        ch = ChunkArm(cix, **parse_chunk_variant(v + "c5000"), tok=tok)
        assert ch.label == "A2:%sc5000" % v and ch.budget_aware == a2.budget_aware
        for q in toy.scored_questions:
            for b in (50, 300, 117_760):
                kw = {"budget": b} if a2.budget_aware else {}
                assert ch.search(q["user_id"], q["query"], None, 100, **kw) == \
                    a2.search(q["user_id"], q["query"], None, 100, **kw)


def test_chunk_variant_splits_long_messages_like_invmem(toy):
    from tam.arms.chunked import ChunkArm, parse_chunk_variant, split_text
    calls = []
    cix = _chunk_index(toy, 6, 2, calls=calls)
    long_msgs = [m for m in toy.msgs if len(split_text(m.content, 6, 2)) > 1]
    assert cix.split_messages == len(long_msgs) >= 3
    # only the chunks are embedded, each exactly as InvMem would store it
    assert calls == [[c for m in toy.msgs if m in long_msgs for c in split_text(m.content, 6, 2)]]
    units = [u for (uid, _), sl in cix.sessions.items() for u in sl]
    assert all(u.text == split_text(u.msg.content, 6, 2)[u.k] for u in units if not u.whole)
    assert all([u.spos for u in sl] == list(range(len(sl))) for sl in cix.sessions.values())
    tok = TokenCounter()
    single = ChunkArm(cix, **parse_chunk_variant("msg0w0c6"), tok=tok)
    items = single.search("toy:u1", "Where did Ann move?", None, 400)
    assert_isolated(items, "toy:u1", toy.owner)
    assert len(items) == len(cix.users["toy:u1"][0]) == 135     # one item per unit, every unit once
    assert len({it.item_id for it in items}) == len(items)
    # every snippet is dated and says who spoke, also when it starts inside a message
    berlin = [it for it in items if it.message_ids == {"toy:u1:D1:1"}]
    assert len(berlin) == 2
    assert {it.content for it in berlin} == {"[2024-03-03 09:01] Ann: I moved to Berlin",      # tokens 0-5
                                             "[2024-03-03 09:01] Ann: to Berlin last year"}    # 4-7 + speaker
    assert all(it.content.startswith("[2024-03-0") for it in items)
    # windows: consecutive chunks of one message print once, as the span they cover; dates as A2
    fit = ChunkArm(cix, **parse_chunk_variant("fitw0c6"), tok=tok)
    wide = fit.search("toy:u1", "Where did Ann move?", None, 100, budget=100_000)
    assert_isolated(wide, "toy:u1", toy.owner)
    s1 = next(it for it in wide if "toy:u1:D1:1" in it.message_ids)
    assert s1.content.splitlines()[0] == "[2024-03-03 09:01] Ann: I moved to Berlin last year"
    assert s1.content.count("Berlin") == 1 and s1.content.count("[2024") == 1
    assert [b for b, _ in s1.spans] == sorted(s1.message_ids, key=lambda b: int(b.rsplit(":", 1)[1]))
    narrow = fit.search("toy:u1", "Where did Ann move?", None, 100, budget=60)
    assert len(narrow) > len(wide)
    assert sum(tok(it.content) + 4 for it in wide) <= 100_000
    rows = tier0v2.evaluate(fit.search, toy.scored_questions, toy.owner, budgets=(60, 117_760), budget_aware=True,
                            tok=tok)
    assert {r["qa_id"] for r in rows} == {"q1", "q2", "q3", "q4"}


def test_chunk_variant_names():
    from tam.arms.chunked import parse_chunk_variant
    assert parse_chunk_variant("fitw0c320") == {"gran": "fit", "seeds": 20, "radius": 1, "bm25_weight": 0.0,
                                                "chunk_tokens": 320}
    assert parse_chunk_variant("msg0w0c320")["seeds"] == 0
    for bad in ("fitc320", "fitw0.5c320", "sessw0c320", "win20w0c320", "fitw0"):
        with pytest.raises(ValueError):
            parse_chunk_variant(bad)
