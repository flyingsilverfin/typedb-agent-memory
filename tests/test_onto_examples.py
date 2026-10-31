"""The O1 prompt's worked examples: menus match the ontology, outputs validate against their own menus."""
from __future__ import annotations

import json

import pytest

from tam.onto import examples as E
from tam.onto import extract as ox
from tam.onto.store import ONTOLOGY_PATH, Ontology


def menus():
    return [(E._P1, E._C1, ["schema:homeLocation"]), (E._P2, E._C2, []), (E._P3, E._C3, ["schema:homeLocation"])]


@pytest.mark.skipif(not ONTOLOGY_PATH.exists(), reason="runs/onto/ontology.jsonl not built (scripts/onto_fetch.py)")
def test_example_menus_match_ontology():
    onto = Ontology.load()
    for cid in E.EXAMPLE_IDS:
        assert cid in onto, cid
        assert onto.menu_ok(cid), cid                 # canonical, not generic, schema.org class
        assert onto.short(cid) == E.MENU_TEXT[cid], cid


def test_example_outputs_validate():
    for (ex_in, ex_out), (props, classes, _) in zip(E.EXAMPLES, menus()):
        menu = ox.Menu(props=props, classes=classes)
        stmts, issues = ox.validate(ex_out, 3, menu)
        assert len(stmts) == len(ex_out["statements"]) and not [i for i in issues if "not in the menu" in i]
        assert "PROPERTIES" in ex_in and "KNOWN FACTS" in ex_in and ex_in.endswith(ox.REMINDER)
        for s in ex_out["statements"]:
            assert set(s) == set(ox.schema_for(menu)["properties"]["statements"]["items"]["required"])


def test_build_messages_shape():
    msgs = ox.build_messages("USER NAME: x")
    assert msgs[0]["role"] == "system" and len(msgs) == 2 + 2 * len(E.EXAMPLES)
    out = json.loads(msgs[2]["content"])
    assert list(out["statements"][0]) == sorted(out["statements"][0])     # Ollama's alphabetical order
