"""RD1 Part A: parsing, exact links, wrong links at a chosen precision, the three renderings, scoring. No model."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tam.rd1 import fc

DATA = Path(__file__).resolve().parent.parent / "data" / "rd1_mab" / "Conflict_Resolution.jsonl"

CONTEXT = """Here is a list of facts:
0. Alta IF is associated with the sport of association football.
1. The capital of Germany is Berlin.
2. Roy Rogers is married to Dale Evans.
3. Bo Diddley is associated with the sport of golf.
4. Zed is associated with the sport of chess.
5. Alta IF is associated with the sport of baseball.
6. Roy Rogers is married to John McVie.
7. Pedro Pierluisi worked in the city of Washington, D.C..
8. Kim is associated with the sport of polo.
"""


def facts():
    return fc.parse_facts(CONTEXT)


def test_parse_and_chains():
    fs = facts()
    assert [f.serial for f in fs] == list(range(9))
    assert fs[0].subject == "Alta IF" and fs[0].rel == "sport" and fs[0].value == "association football"
    assert fs[7].value == "Washington, D.C."           # the sentence's own final dot stays out, the value's stays in
    ch = fc.chains(fs)
    assert [f.serial for f in ch[("Alta IF", "sport")]] == [0, 5]
    assert fc.true_links(fs) == [(0, 5), (2, 6)]


def test_parse_rejects_unknown_sentence():
    with pytest.raises(ValueError):
        fc.parse_facts("0. Something unusual happened to nobody.")


def test_wrong_links_properties_and_nesting():
    fs = facts()
    tl = fc.true_links(fs)
    cand = fc.wrong_link_candidates(fs, tl, "t")
    by = {f.serial: f for f in fs}
    heads = {f.serial for f in fs} - {a for a, _ in tl}
    seen = set()
    for a, b in cand:
        assert a in heads and a < b and by[a].rel == by[b].rel and by[a].key != by[b].key
        assert a not in seen
        seen.add(a)
    assert cand == fc.wrong_link_candidates(fs, tl, "t")                 # fixed seed
    assert fc.wrong_count(100, 0.5) == 100 and fc.wrong_count(100, 0.72) == 39 and fc.wrong_count(100, 1.0) == 0
    assert fc.wrong_count(161, 0.52) == 149


def test_graph_head_component():
    g = fc.LinkGraph([(0, 5), (3, 5), (5, 9)])
    assert g.head(0) == 9 and g.head(3) == 9 and g.head(9) == 9
    assert g.component(3) == [0, 3, 5, 9]
    assert fc.LinkGraph([]).component(4) == [4]


def test_renderings():
    fs = facts()
    by = {f.serial: f for f in fs}
    g = fc.LinkGraph(fc.true_links(fs))
    ret = [fs[5], fs[0], fs[3], fs[6]]                    # the newer version of Alta first, and one without its older
    a = fc.render_a(ret)
    assert a[0] == fc.HEADER_A and a[1] == "[#5] Alta IF is associated with the sport of baseball." and len(a) == 5
    b = fc.render_b(ret, g, by)
    assert b[1].startswith("Versions of one fact, oldest first: [#0] ") and b[1].endswith("baseball. (newest)")
    assert b[2] == "[#3] Bo Diddley is associated with the sport of golf."
    assert b[3].startswith("Versions of one fact, oldest first: [#2]") and "(newest)" in b[3] and len(b) == 4
    c = fc.render_c(ret, g, by)
    assert c[1:] == ["[#5] Alta IF is associated with the sport of baseball.",
                     "[#3] Bo Diddley is associated with the sport of golf.",
                     "[#6] Roy Rogers is married to John McVie."]
    # a wrong link hides a still-true fact in (c) and joins two subjects in (b)
    gw = fc.LinkGraph(fc.true_links(fs) + [(3, 8)])
    assert [l for l in fc.render_c([fs[3]], gw, by)[1:]] == ["[#8] Kim is associated with the sport of polo."]
    assert "Bo Diddley" in fc.render_b([fs[8]], gw, by)[1] and "Kim" in fc.render_b([fs[3]], gw, by)[1]


def test_render_b_cap():
    fs = facts()
    by = {f.serial: f for f in fs}
    g = fc.LinkGraph([(i, i + 1) for i in range(8)])
    out = fc.render_b([fs[0]], g, by)[1]
    assert "(4 older versions not shown)" in out and out.count("[#") == 5


def test_scoring():
    assert fc.normalize_answer("The Washington, D.C.!") == "washington dc"
    s = fc.score_answer("Baseball.", ["baseball"], ["association football"])
    assert s == {"lenient": True, "strict": True, "clash": False}
    s = fc.score_answer("It was association football, now baseball", ["baseball"], ["association football"])
    assert s["lenient"] and not s["strict"] and s["clash"]
    assert not fc.score_answer("rocky", ["rock"], [])["lenient"]          # whole tokens only
    assert fc.score_answer("Washington", ["Washington, D.C."], ["Washington"])["strict"] is False
    # a value contained in the gold is not another value
    assert fc.score_answer("Washington D.C.", ["Washington, D.C."], ["Washington"])["strict"]
    assert fc.score_answer("", ["x"], [])["strict"] is False


def test_questions_and_cloze():
    fs = facts()
    ch = fc.chains(fs)
    assert fc.map_question("Which sport is Alta IF associated with?", ["baseball"], ch) == ("Alta IF", "sport")
    assert fc.map_question("Which sport is Alta IF associated with?", ["association football"], ch) is None   # not the newest
    assert fc.cloze(fs[5]) == "Alta IF is associated with the sport of ___."
    assert fc.historical_question(fs[5]).startswith('What was the value before the most recent update of this fact: "Alta IF')


@pytest.mark.skipif(not DATA.exists(), reason="MemoryAgentBench Conflict_Resolution not downloaded")
def test_real_contexts_parse_and_have_pair_chains():
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    for idx, n_facts, n_links in ((4, 455, 161), (5, 2310, 837)):
        fs = fc.parse_facts(rows[idx]["context"])
        assert len(fs) == n_facts and [f.serial for f in fs] == list(range(n_facts))
        ch = fc.chains(fs)
        assert max(len(v) for v in ch.values()) == 2
        assert len(fc.true_links(fs)) == n_links
