"""O1 unit tests: ontology index, menu retrieval and validation, subject resolution, keys, metrics. No model, no
server (stub embedder: tam.models.HashEmbedder)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from tam.models import HashEmbedder
from tam.onto import extract as ox
from tam.onto import metrics as M
from tam.onto.store import Ontology, concept_text
from tam.onto.subjects import USER_ID, SubjectRegistry, loose_name, norm_name
from tam.typed.extract import ChunkMessage


def C(cid, kind, label, desc="", parents=(), domain=(), equivalent=(), aliases=(), source=None, generic=False):
    return {"id": cid, "kind": kind, "label": label, "aliases": list(aliases), "description": desc,
            "source": source or ("wikidata" if cid.startswith("wd:") else "schema.org"), "parents": list(parents),
            "domain": list(domain), "range": [], "equivalent": list(equivalent), "inverse": [], "related": [],
            "datatype": None, "pending": False, "generic": generic}


ROWS = [
    C("schema:Thing", "class", "Thing", "The most generic type of item."),
    C("schema:Person", "class", "Person", "A person (alive, dead, undead, or fictional).", ["schema:Thing"]),
    C("schema:Patient", "class", "Patient", "A person receiving health care.", ["schema:Person"]),
    C("schema:CreativeWork", "class", "creative work", "The most generic kind of creative work.", ["schema:Thing"]),
    C("schema:SoftwareApplication", "class", "software application", "A software application.",
      ["schema:CreativeWork"]),
    C("schema:Event", "class", "Event", "An event happening at a certain time and location.", ["schema:Thing"]),
    C("schema:birthDate", "property", "birth date", "Date of birth.", domain=["schema:Person"]),
    C("wd:P569", "property", "date of birth", "date on which the subject was born", domain=["schema:Person"],
      equivalent=["schema:birthDate"], aliases=["born on", "DOB"]),
    C("schema:name", "property", "name", "The name of the item.", domain=["schema:Thing"], generic=True),
    C("schema:endDate", "property", "end date", "The end date and time of the item.", domain=["schema:Event"]),
    C("schema:softwareVersion", "property", "software version", "Version of the software instance.",
      domain=["schema:SoftwareApplication"]),
    C("wd:P551", "property", "residence", "the place where the person is or has been resident",
      domain=["schema:Person"]),
]


@pytest.fixture(scope="module")
def onto():
    return Ontology.from_rows(ROWS)


@pytest.fixture(scope="module")
def emb():
    return HashEmbedder()


# ------------------------------------------------------------------------------------------------ ontology
def test_closures_and_compatibility(onto):
    assert onto.ancestors("schema:Patient") == {"schema:Person", "schema:Thing"}
    assert onto.descendants("schema:Thing") >= {"schema:Person", "schema:Patient", "schema:SoftwareApplication"}
    assert onto.compatible_classes("schema:Patient", "schema:Person")
    assert onto.compatible_classes(None, "schema:Event")
    assert not onto.compatible_classes("schema:Event", "schema:Person")


def test_canonical_prefers_schema_and_menu_drops_generic(onto):
    assert onto.canonical("wd:P569") == "schema:birthDate"
    assert onto.canonical("schema:birthDate") == "schema:birthDate"
    assert not onto.menu_ok("wd:P569")                  # its group is shown once, as schema:birthDate
    assert not onto.menu_ok("schema:name")              # generic (domain Thing)
    assert onto.menu_ok("wd:P551")


def test_concept_text_and_short(onto):
    assert concept_text(onto.get("wd:P569")) == "date of birth: date on which the subject was born (also: born on, DOB)"
    assert onto.short("schema:Person", max_desc=20) == "Person — A person (alive..."


# ------------------------------------------------------------------------------------------------ menu
def test_segments_skip_assistant_code_and_label():
    msgs = [ChunkMessage("Dana Lee: I moved to Lisbon. My app runs Flask 2.3.\n```py\nprint('x')\n``` Done now ->-> 1,2",
                         "user", "2024-03-01"),
            ChunkMessage("Assistant: Great! Lisbon is lovely.", "assistant", "2024-03-01"),
            ChunkMessage("Dana Lee: " + " ".join(f"Sentence number {i} is here." for i in range(60)), "user",
                         "2024-03-01")]
    segs = ox.segments(msgs)
    assert all(i != 1 for i, _ in segs)
    first = [s for i, s in segs if i == 0]
    assert first and "Dana Lee" not in first[0] and "print" not in first[0] and "->->" not in first[0]
    assert len([s for i, s in segs if i == 2]) <= ox.SEGMENTS_PER_MESSAGE


def test_fuse_round_robin_and_cap():
    a = [("p1", 0.9), ("p2", 0.8), ("p3", 0.7)]
    b = [("q1", 0.6), ("p1", 0.5), ("q2", 0.4)]
    ids, scores = ox.fuse([a, b], cap=4)
    assert ids == ["p1", "q1", "p2", "p3"]                # every list's first hit before any second hit
    assert scores["p1"] == 0.9


def test_retriever_local_canonical(onto, emb):
    ids = onto.ids()
    vecs = dict(zip(ids, emb.embed(onto.texts(ids))))
    idx = ox.LocalIndex(onto, vecs)
    r = ox.Retriever(lambda v, kind, k: idx.search(v, kind, k), emb.embed_queries, onto, max_props=5, max_classes=3)
    menu = r.menu([ChunkMessage("User: My date of birth is 1990-01-02, I was born on a Monday.", "user", "2024-01-01")])
    assert "wd:P569" not in menu.props and "schema:birthDate" in menu.props
    assert "schema:name" not in menu.props
    assert len(menu.props) <= 5 and len(menu.classes) <= 3
    assert menu.n_segments >= 1


def test_menu_tags_and_validation():
    menu = ox.Menu(props=["schema:birthDate", "wd:P551"], classes=["schema:Person"], known_props=["schema:endDate"])
    assert menu.prop_tags() == {"p1": "schema:birthDate", "p2": "wd:P551", "p3": "schema:endDate"}
    assert menu.rank("wd:P551") == 2 and menu.rank("schema:endDate") is None
    doc = {"statements": [
        {"kind": "fact", "text": "The user lives in Lisbon.", "key": "user|home_city", "value": "Lisbon", "card": "one",
         "neg": False, "tense": "current", "time": None, "correction": False, "targets": [], "ev": [0],
         "subjects": ["Lisbon"], "updates": True, "subject": "user", "subject_class": None, "property": "p2"},
        {"kind": "fact", "text": "Sprint 1 ends on 2024-04-05.", "key": "sprint_1|deadline", "value": "2024-04-05",
         "card": "one", "neg": False, "tense": "current", "time": None, "correction": False, "targets": [], "ev": [0],
         "subjects": [], "updates": False, "subject": "sprint 1", "subject_class": "c9", "property": "p3"},
        {"kind": "fact", "text": "The API answers in 250 ms.", "key": "api|response_time_ms", "value": "250",
         "card": "one", "neg": False, "tense": "current", "time": None, "correction": False, "targets": [], "ev": [0],
         "subjects": [], "updates": False, "subject": "", "subject_class": "c1", "property": "p77"},
    ]}
    st, issues = ox.validate(doc, 1, menu)
    assert [s.o1.property for s in st] == ["wd:P551", "schema:endDate", None]
    assert st[0].o1.flag is True and st[0].updates is None
    assert st[1].o1.subject_class is None and any("c9" in i for i in issues)
    assert any("p77" in i for i in issues)
    assert st[2].o1.subject == "api" and st[2].o1.subject_class == "schema:Person"


def test_schema_enums_follow_menu():
    menu = ox.Menu(props=["a", "b"], classes=["c"])
    sch = ox.schema_for(menu)["properties"]["statements"]["items"]
    assert sch["properties"]["property"]["anyOf"][1]["enum"] == ["p1", "p2"]
    assert sch["properties"]["subject_class"]["anyOf"][1]["enum"] == ["c1"]
    assert {"subject", "subject_class", "property", "key"} <= set(sch["required"])
    assert ox.schema_for(ox.Menu())["properties"]["statements"]["items"]["properties"]["property"] == {"type": "null"}


def test_render_chunk_has_menu_and_known(onto):
    menu = ox.Menu(props=["schema:birthDate"], classes=["schema:Person"])
    text = ox.render_chunk([ChunkMessage("User: hi", "user", "2024-01-01")], menu,
                           ["user | p2 residence = Lisbon  (The user lives in Lisbon.)"], None, onto.short)
    assert "p1 birth date — Date of birth." in text and "c1 Person" in text
    assert text.index("PROPERTIES") < text.index("KNOWN FACTS") < text.index(ox.REMINDER)


# ------------------------------------------------------------------------------------------------ subjects
def test_norm_name():
    assert norm_name("The Dashboard-API's", ["Craig Baker"]) == "dashboard api"
    assert norm_name("Craig", ["Craig Baker"]) == USER_ID
    assert norm_name("Craig Baker's portfolio site", ["Craig Baker"]) == "portfolio site"
    assert norm_name("Python 3.11") == "python 3.11"
    assert loose_name("api endpoints") == loose_name(norm_name("API-endpoint")) == "apiendpoint"


def test_registry_resolution_steps(onto, emb):
    reg = SubjectRegistry(["Dana Lee"], onto, emb, threshold=0.5)
    s1, how = reg.resolve("the dashboard API", "schema:SoftwareApplication")
    assert how == "new"
    assert reg.resolve("Dashboard api", None) == (s1, "exact")
    assert reg.resolve("dashboard APIs", None) == (s1, "normalised")
    assert reg.resolve("Dana", None) == (USER_ID, "user")
    sp1, _ = reg.resolve("sprint 1", "schema:Event")
    sp2, how2 = reg.resolve("sprint 2", "schema:Event")              # numbers differ: never joined
    assert sp2 != sp1 and how2 == "new"
    p, how3 = reg.resolve("dashboard API", "schema:Event")           # incompatible class, but an exact name wins
    assert p == s1 and how3 == "exact"


def test_registry_soft_class_gate(onto):
    class Fixed:
        """Embeds every name containing "budget" or "rachel" identically, so only the gates keep them apart."""
        def embed(self, texts):
            out = []
            for t in texts:
                v = np.zeros(4, dtype=np.float32)
                v[0 if ("budget" in t or "rachel" in t) else 1] = 1.0
                out.append(v)
            return np.stack(out)
    reg = SubjectRegistry([], onto, Fixed(), threshold=0.9)
    a, _ = reg.resolve("budget tracker", "schema:SoftwareApplication")
    assert reg.resolve("budget app", "schema:Event") == (a, "embedding")      # the class tag is noise: no block
    p, how = reg.resolve("Rachel", "schema:Person")
    assert p != a and how == "new"                                          # person vs thing: blocked
    assert reg.lookup("Budget Tracker") == a and reg.lookup("nothing here") is None
    n = len(reg.subjects)
    reg.lookup("another new name")
    assert len(reg.subjects) == n                                           # lookup never creates


# ------------------------------------------------------------------------------------------------ metrics
def _mem(mid, slot, ev, text="t", card="one", key=None):
    return {"mid": mid, "slot": slot, "key": key or slot, "card": card, "text": text, "evidence": ev, "value": "v"}


def _dump(mems, retracted=()):
    return {"memories": mems, "retractions": [{"memories": list(retracted), "reason": "forget", "messages": []}]}


def test_pair_recall_rules():
    p = M.Pair("q", "u", "knowledge_update", ["u:b1:m1"], ["u:b2:m9"], "?")
    linked = M.memories(_dump([_mem("a", "x|deadline", ["u:b1:m1"]), _mem("b", "x|deadline", ["u:b2:m9#p1"])]))
    split = M.memories(_dump([_mem("a", "x|deadline", ["u:b1:m1"]), _mem("b", "y|deadline", ["u:b2:m9"])]))
    one = M.memories(_dump([_mem("a", "x|deadline", ["u:b1:m1", "u:b2:m9"])]))
    assert M.pair_linked(p, linked)["any"] and not M.pair_linked(p, split)["any"]
    r = M.pair_linked(p, one)
    assert not r["any"] and r["merged"]                              # one memory citing both sides is a merge
    same = M.Pair("q2", "u", "contradiction", ["u:b1:m1"], ["u:b1:m1"], "?")
    assert not M.pair_linked(same, one)["any"] and not M.pair_linked(same, one)["merged"]
    two = M.memories(_dump([_mem("a", "x|p", ["u:b1:m1"]), _mem("b", "x|p", ["u:b1:m1"])]))
    assert M.pair_linked(same, two)["any"]
    gone = M.memories(_dump([_mem("a", "x|deadline", ["u:b1:m1"]), _mem("b", "x|deadline", ["u:b2:m9"])], ["b"]))
    assert not M.pair_linked(p, gone)["any"]                         # retracted memories do not count
    res = M.pair_recall([p, same], {"u": linked})
    assert res["all"]["any"] == 1 and res["knowledge_update"]["recall_any"] == 1.0
    assert res["contradiction"]["covered"] == 1 and res["contradiction"]["any"] == 0


def test_pair_recall_top_near_and_variant_keying():
    p = M.Pair("q", "u", "knowledge_update", ["m1"], ["m2"], "?")
    d = _dump([_mem("a", "x|p", ["m1"], key="x|p"), _mem("b", "x|p", ["m2"], key="x|p#2"),
               _mem("c", "z|q", ["m2"]), _mem("e", "z|q", ["m1"])])
    vecs = {"a": np.array([1.0, 0]), "b": np.array([0.9, 0.1]), "c": np.array([0.0, 1.0]),
            "e": np.array([0.0, 0.5])}
    q = np.array([1.0, 0.0])
    r = M.pair_linked(p, M.memories(d), q, vecs)
    assert r["top"] and r["near"] and r["any"]
    assert not M.pair_linked(p, M.memories(d, "variant"), q, vecs)["top"]   # the "same thing?" split
    q2 = np.array([0.0, 1.0])                         # B's nearest is c (z|q), A's nearest is e (z|q): still linked
    assert M.pair_linked(p, M.memories(d), q2, vecs)["top"]
    d2 = _dump([_mem("a", "x|p", ["m1"]), _mem("b", "y|p", ["m2"]), _mem("c", "z|q", ["m2"]),
                _mem("e", "z|q", ["m1"])])
    r2 = M.pair_linked(p, M.memories(d2), q, vecs)   # the nearest memories (a, b) differ; z|q is shared elsewhere
    assert r2["any"] and not r2["near"] and not r2["top"]


def test_purity_proxy_and_slot_stats():
    ms = [M.Mem("a", "s", "t", set()), M.Mem("b", "s", "t", set()), M.Mem("c", "s", "t", set()),
          M.Mem("d", "r", "t", set())]
    v = {"a": np.array([1.0, 0.0]), "b": np.array([1.0, 0.0]), "c": np.array([0.0, 1.0]), "d": np.array([1.0, 0])}
    p = M.purity_proxy(ms, v)
    assert p["pairs"] == 3 and p["same"] == 1 and p["micro"] == round(1 / 3, 3) and p["slots"] == 1
    st = M.slot_stats(ms)
    assert st == {"memories": 4, "slots": 2, "multi_slots": 1, "memories_in_multi": 3, "share_in_multi": 0.75,
                  "largest_slot": 3, "pairs_in_slots": 3}


def test_extraction_stats_and_tokens():
    st = [{"property": "z", "prop_rank": 1, "prop_from_known": False, "subject_class": "c", "how": "new",
           "dropped_in": ["o1a", "o1b"]},                                      # an echo: not counted
          {"property": "a", "prop_rank": 1, "prop_from_known": False, "subject_class": "c", "how": "new"},
          {"property": "b", "prop_rank": 12, "prop_from_known": False, "subject_class": None, "how": "exact"},
          {"property": "c", "prop_rank": None, "prop_from_known": True, "subject_class": None, "how": "user"},
          {"property": None, "prop_rank": None, "prop_from_known": False, "subject_class": None, "how": "user"}]
    e = M.extraction_stats(st)
    assert e["coverage"] == 0.75 and e["hit_top5"] == round(1 / 3, 3) and e["hit_top30"] == round(2 / 3, 3)
    assert e["from_known_fact"] == round(1 / 3, 3) and e["subject_resolution"]["user"] == 2
    t = M.token_overhead([{"add_index": 0, "prompt_tokens": 7000, "completion_tokens": 800, "seconds": 30,
                           "o200k_menu": 900, "o200k_user_turn": 3000}],
                         [{"add_index": 0, "prompt_tokens": 5000, "completion_tokens": 700, "seconds": 20},
                          {"add_index": 1, "prompt_tokens": 5100, "completion_tokens": 700, "seconds": 20}])
    assert t["adds_both"] == 1 and t["delta_mean"] == 2000 and t["o200k_menu_mean"] == 900


def test_blind_sample_roundtrip():
    variants = {"v3": [M.Mem(f"a{i}", f"s{i // 2}", f"text {i}", set()) for i in range(8)],
                "o1b": [M.Mem(f"b{i}", f"s{i // 3}", f"other {i}", set()) for i in range(9)]}
    items, key = M.make_blind(variants, n_per_variant=2, seed=1)
    assert len(items) == 4 and all(set(it) == {"id", "a", "b"} for it in items)
    labels = {it["id"]: "same" for it in items}
    labels[items[0]["id"]] = "unclear"
    s = M.score_blind(labels, key)
    assert sum(v["n"] for v in s.values()) == 4
    assert M.wilson(3, 3)[1] == 1.0


def test_message_index_handles_split_parts():
    adds = [{"_message_ids": ["beam_100k:conv-1:b1:m0", "beam_100k:conv-1:b1:m1#p1", "beam_100k:conv-1:b1:m1#p2"]}]
    idx = M.message_index("beam_100k:conv-1", adds)
    assert idx[1] == ["beam_100k:conv-1:b1:m1#p1", "beam_100k:conv-1:b1:m1#p2"] and idx[0] == ["beam_100k:conv-1:b1:m0"]


def test_fit_sample(onto):
    st = [{"text": "t1", "value": "v", "subject": "user", "property": "wd:P551", "prop_rank": 2, "add_index": 0},
          {"text": "t2", "value": "v", "subject": "x", "property": None}]
    items, key = M.make_fit_sample(st, onto, n=5)
    assert len(items) == 1 and items[0]["property"] == "residence" and key[items[0]["id"]]["prop_rank"] == 2
    s = M.score_fit({"F001": "fit", "F002": "loose", "F003": "wrong", "F004": "fit"})
    assert s["fit_share"] == 0.5 and s["fit_or_loose_share"] == 0.75
