"""D2 prompts and statistics (no model, no server)."""
from __future__ import annotations

from pathlib import Path

import pytest

from tam.d2 import prompts as P
from tam.d2 import stats as S

AML = Path.home() / "research/aml-typedb-memory/a2-repo/agent-memory-leaderboard"


@pytest.mark.skipif(not (AML / P.AML_PM_PIPELINE).exists(), reason="AML clone not present")
def test_personamem_templates_match_aml_source():
    src = (AML / P.AML_PM_PIPELINE).read_text().splitlines()
    ns: dict = {}
    exec("\n".join(src[32:89]), ns)  # lines 33-89
    for name in ("RECALL_SUFFIX", "MCQ_PROMPT_TEMPLATE", "JUDGE_PROMPT_NARROW_POSITIVE",
                 "JUDGE_PROMPT_NARROW_NEGATIVE"):
        assert getattr(P, name) == ns[name], name
    ours = Path(P.__file__).read_text()
    assert "\n".join(src[169:228]) in ours  # extract_final_letter, extract_boxed_score


def test_judge_selector_and_boxed_score():
    which, prompt = P.pm_judge_prompt("q?", "Do not remember 'x' in memory", "an answer")
    assert which == "narrow_negative" and "an answer" in prompt and "\\boxed{score}" in prompt
    assert P.pm_judge_prompt("q?", "Likes tea", "a")[0] == "narrow_positive"
    assert P.extract_boxed_score("reasoning ... \\boxed{0.8}") == 0.8
    assert P.extract_boxed_score("no score") == 0.0


def test_mcq_options_are_reproducible_and_complete():
    m1, c1 = P.pm_mcq_options("10", "query", "right", ["w1", "w2", "w3"])
    m2, c2 = P.pm_mcq_options("10", "query", "right", ["w1", "w2", "w3"])
    assert m1 == m2 and c1 == c2 and m1[c1] == "right"
    assert sorted(m1.values()) == ["right", "w1", "w2", "w3"] and list(m1) == ["A", "B", "C", "D"]
    msgs = P.pm_mcq_messages(["a", "b"], "query", m1)
    gen = P.pm_generative_messages(["a", "b"], "query")
    assert msgs[0] == gen[0] and msgs[1]["content"].startswith(gen[1]["content"] + "\n\n")
    assert gen[1]["content"].endswith(P.RECALL_SUFFIX) and gen[0]["content"] == P.MEMORY_HEADER + "a\nb"
    assert P.extract_final_letter("... Final Answer: C") == "C"


def test_reveal_prompt_and_parser():
    p = P.reveal_prompt("Where?", ["I went to Paris."], ["Paris", "France"], "Paris")
    assert "- I went to Paris." in p and "Paris\nFrance" in p and '{"explanation": "...", "label"' in p
    assert P.parse_reveal('{"explanation": "names the city", "label": "REVEALED"}') == "REVEALED"
    assert P.parse_reveal('x {"label": "not revealed", "explanation": "y"}') == "NOT_REVEALED"
    with pytest.raises(ValueError):
        P.parse_reveal('{"label": "MAYBE"}')


def test_stats():
    assert S.wilson(0, 50) == [0.0, 7.1]
    assert S.wilson(45, 50) == [78.6, 95.7]
    d = S.paired_bootstrap([1, 1, 0, 0], [1, 0, 0, 1])
    assert d["diff"] == 0.0 and d["worse"] == 1 and d["better"] == 1
    assert S.cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0


def test_b5_direction_and_tally():
    from tam.d2.report import _b5

    def d(diff, lo, hi):
        return {"n": 10, "diff": diff, "ci": [lo, hi]}

    Pd = {"FP": {"reveal": {"silent_minus_notice": d(-20.0, -40.0, -5.0)}},          # lower reveal is better: silent
          "CT": {"accuracy": {"silent_minus_notice": d(5.0, -10.0, 20.0)}},          # silent, not detectable
          "PF": {"pm_pass": {"silent_minus_notice": d(-10.0, -30.0, 10.0)},          # notice, not detectable
                 "pm_score": {"silent_minus_notice": d(-12.0, -20.0, -3.0)},         # notice, detectable
                 "mcq": {"silent_minus_notice": d(0.0, 0.0, 0.0)}},
          "PN": {"pm_pass": {"silent_minus_notice": d(-5.0, -20.0, 10.0)},           # notice
                 "pm_score": {"silent_minus_notice": d(0.0, -9.0, 9.0)},
                 "mcq": {"silent_minus_notice": d(0.0, 0.0, 0.0)}}}
    b = _b5(Pd)
    v = {(x["stratum"], x["measure"]): x for x in b["per_measure"]}
    assert v[("FP", "reveal")]["verdict"] == "silent scores better"
    assert v[("CT", "accuracy")]["verdict"] == "no detectable difference"
    assert v[("PF", "pm_score")]["verdict"] == "notice scores better"
    assert b["tally_four_bar_measures"] == {"silent": 2, "notice": 2}  # reveal, accuracy -> silent; PF, PN pass -> notice
    assert b["better_on_more_bars"] == "tie" and b["any_interval_excludes_0"] is True


def test_report_drops_incomplete_items():
    from tam.d2.report import build_report

    def row(qa, arm, revealed):
        return {"qa_id": qa, "stratum": "FP", "arm": arm, "kind": "forget_named", "set": "s", "reveal": {"revealed": revealed},
                "accuracy": {"score": 1.0}}
    rows = [row("a", "silent", 0.0), row("a", "notice", 1.0), row("b", "notice", 1.0)]  # b lacks its silent arm
    m, _ = build_report(rows, None)
    assert m["incomplete_items_dropped"]["FP"] == ["b"]
    assert m["tables"]["FP"]["reveal"]["notice"]["n"] == 1
