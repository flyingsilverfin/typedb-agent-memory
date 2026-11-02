"""N1 unit tests: WordNet parsing and morphy, normalisers, acronym tags, relation and gloss matchers, sense
canonicalisation. No model and no server; needs data/lexicon/english-wordnet-2025-plus.xml.gz (skipped otherwise)."""
from __future__ import annotations

import numpy as np
import pytest

from tam.lex import wordnet as W

pytestmark = pytest.mark.skipif(not W.XML.exists(), reason="OEWN not downloaded (data/lexicon)")


@pytest.fixture(scope="module")
def lex():
    return W.Lexicon.load()


def test_lexicon_counts(lex):
    st = lex.stats()
    assert st["synsets"] > 100_000 and st["lemmas"] > 140_000
    assert lex.source["license"] == "CC BY 4.0"


def test_morphy_and_lemmatise(lex):
    assert lex.morphy("deploying", "v") == ["deploy"]
    assert lex.lemmatise("mentees") == ("mentee", "n")
    assert lex.morphy("due dates", "n") == ["due date"]
    # irregular forms come from the exception lists, in a fixed order (not a set's iteration order)
    assert lex.morphy("enrolled", "v")[0] == "enrol"                 # "enrol" and "enroll": sorted, not set order


def test_synonyms_and_relations(lex):
    from tam.lex.match import RelSpec, SenseIndex, relation_G
    si = SenseIndex(lex, None)
    vocab = ["latency", "response time", "deadline", "due date", "car", "accelerator", "allow", "open"]
    G = relation_G(lex, vocab, si.senses, RelSpec(hyp_k=2, mero=0.5))
    ix = {t: i for i, t in enumerate(vocab)}
    assert G[ix["latency"], ix["response time"]] == 1.0             # one shared synset
    assert G[ix["deadline"], ix["due date"]] == 0.0                 # different synsets, not within 2 hypernym steps
    assert G[ix["car"], ix["accelerator"]] == 0.5                   # accelerator is a part of a car
    assert G[ix["allow"], ix["open"]] == 0.0
    assert np.allclose(G, G.T)


def test_meronymy_direction(lex):
    car = lex.synsets_of("car", ["n"])[0]
    parts = {l for s in lex.related(car, ("mero_part",)) for l in lex.synsets[s].lemmas}
    assert "accelerator" in parts


def test_gloss_G_matches_brute_force():
    from tam.lex.match import gloss_G
    rng = np.random.default_rng(0)
    senses = {"a": ["s1", "s2"], "b": ["s3"], "c": [], "d": ["s2", "s4", "s5"]}
    gvec = {}
    for s in ("s1", "s2", "s3", "s4", "s5"):
        v = rng.standard_normal(16)
        gvec[s] = (v / np.linalg.norm(v)).astype(np.float32)
    vocab = ["a", "b", "c", "d"]
    G = gloss_G(vocab, lambda t: senses[t], gvec)
    for i, x in enumerate(vocab):
        for j, y in enumerate(vocab):
            if i == j:
                assert G[i, j] == 1.0
            elif not senses[x] or not senses[y]:
                assert G[i, j] == 0.0
            else:
                want = max(float(gvec[p] @ gvec[q]) for p in senses[x] for q in senses[y])
                assert abs(G[i, j] - want) < 1e-6


def test_normalisers(lex):
    from tam.lex.normalize import Normaliser, fold
    n = Normaliser(lex)
    assert fold("home page") == fold("home-page") == fold("homepage")
    assert n("deploying", "lemma") == "deploy"
    assert n("deployment", "porter") == n("deploying", "porter") == "deploy"
    assert n("due dates", "lemma") == "due date"


def test_acronym_tags():
    from tam.lex.normalize import Acronyms
    acr = Acronyms({"2fa": ["two-factor authentication"], "it": ["information technology"]})
    assert acr.canon([], "Darryl implemented two-factor authentication on April 20.") == ["acr:2fa"]
    assert acr.canon(["2fa"], "") == ["acr:2fa"]
    assert acr.canon([], "He will enable 2FA for all accounts.") == ["acr:2fa"]
    # an acronym in the text counts only when written in capitals ("it" the pronoun is not IT)
    assert acr.canon([], "it works") == []
    assert acr.canon([], "the IT team") == ["acr:it"]


def test_wordnet_acronym_table(lex):
    from tam.lex.normalize import acronyms_from_wordnet
    t = acronyms_from_wordnet(lex, lex.upper)
    assert "central processing unit" in t["cpu"]
    assert "2fa" not in t


def test_sense_canon_wsd_and_user_sense(lex):
    from tam.lex import variants as VR
    rng = np.random.default_rng(1)
    s_day, s_fruit = lex.synsets_of("date", ["n"])[0], None
    for s in lex.synsets_of("date", ["n"]):
        if "fruit" in lex.synsets[s].gloss:
            s_fruit = s
    assert s_fruit is not None
    gvec = {}
    for s in lex.synsets_of("date")[:3] + [s_fruit]:
        v = rng.standard_normal(8)
        gvec[s] = (v / np.linalg.norm(v)).astype(np.float32)
    tday, tfruit = gvec[s_day], gvec.get(s_fruit)
    u = VR.UserData("u", ["m1", "m2"], ["deadline date", "a date palm fruit"], {"m1": ["date"], "m2": ["date"]},
                    {"m1": tday, "m2": tfruit if tfruit is not None else tday})
    kit = VR.Kit(lex, gvec)
    out = VR.sense_canon(u, kit, {"m1": ["date"], "m2": ["date"]}, "wsd")
    assert out["m1"] == ["syn:" + s_day]
    assert all(x.startswith("syn:") for x in out["m2"])
