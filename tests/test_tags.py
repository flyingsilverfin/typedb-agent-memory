"""T1 tags: derivation, weights, scores and ranking (no model, no server)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from tam.tags import derive as D, evaluate as EV, score as S


def mem(slot, text="", subjects=None, mid="m"):
    return {"mid": mid, "slot": slot, "text": text, "subjects": subjects or [], "key": slot, "card": "one"}


# ------------------------------------------------------------------------------------------------ derive
def test_lemma():
    assert D.lemma("deadlines") == "deadline"
    assert D.lemma("stories") == "story"
    assert D.lemma("boxes") == "box"
    assert D.lemma("matches") == "match"
    for w in ("status", "analysis", "class", "physics", "bus"):
        assert D.lemma(w) == w
    assert D.lemma("people") == "person"
    assert D.lemma("commits") == "commit" and D.lemma("limits") == "limit" and D.lemma("metrics") == "metric"


def test_split_words_camel_only_in_keys():
    assert D.split_words("dashboard_api|responseTimeMs") == ["dashboard", "api", "response", "Time", "Ms"]
    assert D.split_words("GitHub Pages", camel=False) == ["GitHub", "Pages"]


def test_key_tags_drop_stopwords_and_numbers():
    ut = D.user_tokens("Craig Baker")
    m = mem("sprint_1|deadline_of_the_project", subjects=["Craig Baker", "Sprint 1"])
    assert D.tag_set(m, "key", ut) == ["sprint", "deadline", "project"]


def test_phrase_keeps_numbers():
    ut = D.user_tokens("Craig Baker")
    a = D.tag_set(mem("sprint_1|deadline"), "phrase", ut)
    b = D.tag_set(mem("sprint_2|deadline"), "phrase", ut)
    assert "sprint 1" in a and "sprint 2" in b
    assert set(a) & set(b) == {"sprint", "deadline"}


def test_user_name_maps_to_user():
    ut = D.user_tokens("Craig Baker")
    assert D.words("craig_baker_portfolio", ut) == ["user", "portfolio"]


def test_text_nouns():
    ut = D.user_tokens("Craig Baker")
    vocab = {"deployment", "platform", "contact", "form"}
    got = D.text_nouns("Craig Baker has never deployed to Render.com and wants a contact form.", vocab, ut)
    assert "render" in got and "contact" in got and "form" in got
    assert "craig" not in got and "baker" not in got and "never" not in got and "want" not in got


def test_user_tag_sets_leaves_out_retracted():
    dump = {"user_name": "Craig Baker", "retractions": [{"memories": ["m2"]}],
            "memories": [mem("user|hobby", mid="m1"), mem("user|job", mid="m2")]}
    assert list(D.user_tag_sets(dump, "key")) == ["m1"]


# ------------------------------------------------------------------------------------------------ weights, scores
def test_idf_generic_tag_weighs_zero():
    w = S.idf([["proj", "a"], ["proj", "b"], ["proj", "b"]])
    assert w["proj"] == 0.0
    assert w["a"] == pytest.approx(math.log(3))
    assert w["b"] == pytest.approx(math.log(1.5))


def _ut(tags, weights=None):
    mids = [f"m{i}" for i in range(len(tags))]
    return S.UserTags("u", mids, tags, weights or S.idf(tags))


def test_exact_is_weighted_dice():
    u = _ut([["x", "y"], ["x", "z"], ["w"]], {"x": 1.0, "y": 2.0, "z": 3.0, "w": 1.0})
    E = S.exact(u)
    assert E[0, 1] == pytest.approx(2 * 1.0 / (3.0 + 4.0))
    assert E[0, 2] == 0.0
    assert E[0, 0] == pytest.approx(1.0)
    assert np.allclose(E, E.T)


def test_soft_reduces_to_exact_and_adds_near_synonyms():
    tags = [["deadline", "sprint"], ["due date", "sprint"], ["latency"]]
    w = {"deadline": 1.0, "due date": 1.0, "sprint": 0.5, "latency": 1.0}
    u = _ut(tags, w)
    vecs = {"deadline": np.array([1.0, 0.0, 0.0]), "due date": np.array([0.8, 0.6, 0.0]),
            "sprint": np.array([0.0, 0.0, 1.0]), "latency": np.array([0.0, 1.0, 0.0])}
    G = S.tag_similarity(u, vecs)
    E = S.exact(u)
    assert np.allclose(S.soft(u, G, 1.0001), E)          # no soft match above 1: S = E
    S8 = S.soft(u, G, 0.8)
    # deadline ~ due date at 0.8: (1*0.8 + 0.5*1) both ways / (1.5 + 1.5)
    assert S8[0, 1] == pytest.approx((2 * (0.8 + 0.5)) / 3.0)
    assert S8[0, 1] > E[0, 1]
    assert np.all(S8 >= E - 1e-12)
    assert S8[0, 2] == 0.0
    C = S.combined(E, S8, 0.5)
    assert C[0, 1] == pytest.approx(0.5 * E[0, 1] + 0.5 * S8[0, 1])


# ------------------------------------------------------------------------------------------------ ranking
def test_ranks_and_pair_rank():
    M = np.array([[1.0, 0.9, 0.5, 0.0],
                  [0.9, 1.0, 0.2, 0.0],
                  [0.5, 0.2, 1.0, 0.3],
                  [0.0, 0.0, 0.3, 1.0]])
    tb = np.arange(4)
    rk = EV.ranks(M, 0, tb)
    assert rk[0] == np.inf and rk[1] == 1 and rk[2] == 2 and rk[3] == np.inf     # self and zero excluded
    assert EV.pair_rank(M, [0], [2], tb) == 1          # from 2's list, 0 is first
    assert EV.side_rank(M, [0], [2], tb) == 2
    assert EV.pair_rank(M, [0], [3], tb) == math.inf   # score 0 both ways: not neighbours
    assert EV.pair_rank(M, [2], [3], tb) == 1          # 3 is 2nd in 2's list, 2 is 1st in 3's


def test_ties_broken_by_order():
    M = np.array([[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]])
    assert EV.ranks(M, 0, np.array([0, 2, 1]))[2] == 1
    assert EV.ranks(M, 0, np.array([0, 1, 2]))[2] == 2


def test_summarise_and_auc():
    s = EV.summarise([1, 3, math.inf, 12])
    assert s["r@1"] == 0.25 and s["r@5"] == 0.5 and s["r@10"] == 0.5
    assert s["mrr"] == pytest.approx(round((1 + 1 / 3 + 0 + 1 / 12) / 4, 3))
    assert EV.auc([0.9, 0.8], [0.1, 0.8]) == pytest.approx((1 + 1 + 1 + 0.5) / 4)
