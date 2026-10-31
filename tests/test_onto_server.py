"""O1 meta-schema against the pinned TypeDB (pytest -m server): the recursive functions, the loader, and the global
two-stage HNSW lookup, on a toy ontology (hash embedder) and, when it has been loaded by scripts/onto_load.py, on the
real ontology database with its real concept embeddings."""
from __future__ import annotations

import json
import random

import numpy as np
import pytest

from tam import config
from tam.models import HashEmbedder
from tam.onto.extract import LocalIndex
from tam.onto.store import ONTOLOGY_PATH, SEARCH, Ontology, OntoDB
from tests.test_onto import ROWS

pytestmark = pytest.mark.server


@pytest.fixture(scope="module")
def toy(tdb, db_factory):
    onto = Ontology.from_rows(ROWS)
    emb = HashEmbedder()
    ids = onto.ids()
    vecs = dict(zip(ids, emb.embed(onto.texts(ids))))
    db = OntoDB(tdb, db_factory("onto"))
    counts = db.create(onto, vecs, recreate=False)
    return onto, vecs, db, counts, emb


def test_loader_counts(toy):
    onto, vecs, db, counts, _ = toy
    assert counts["class_concept"] == len(onto.ids("class")) and counts["property_concept"] == len(onto.ids("property"))
    assert counts["equivalence"] == 1 and counts["generic"] == 1 and counts["embedding"] == len(onto)
    assert db.count("concept") == len(onto)


def test_functions_match_local_closure(toy):
    onto, _, db, _, _ = toy
    for c in onto.ids("class"):
        assert set(db.ancestors(c)) == onto.ancestors(c)
        assert set(db.descendants(c)) == onto.descendants(c)
    assert set(db.applicable_properties("schema:Patient")) == {"schema:birthDate", "wd:P569", "schema:name",
                                                               "wd:P551"}
    assert set(db.applicable_properties("schema:SoftwareApplication")) == {"schema:softwareVersion", "schema:name"}


def test_global_lookup_matches_brute_force(toy):
    onto, vecs, db, _, emb = toy
    local = LocalIndex(onto, vecs)
    for q in ["date of birth born on", "software version of an application", "end date of an event"]:
        v = emb.embed_queries([q])[0]
        for kind in ("property", "class", "concept"):
            got = db.search(v, kind, k=3, threshold=-1.0)
            want = local.search(v, kind, 3)
            assert [c for c, _ in got] == [c for c, _ in want]
            assert max(abs(a - b) for (_, a), (_, b) in zip(got, want)) < 1e-4
        got = db.search(v, "property", k=5, threshold=-1.0, source="wikidata")
        assert got and all(c.startswith("wd:") for c, _ in got)


def test_search_query_is_two_stage():
    """Stage 1 is the search alone (nothing binds concept_embedding first), so the planner takes the HNSW path."""
    q = SEARCH.format(thr="0.2", fetch=400, k=10, kind="property_concept", src="")
    first, second = q.split("match ")[1], q.split("match ")[2]
    assert "cosine_similarity_search(concept_embedding" in first and "isa" not in first and " has " not in first
    assert "has concept_embedding $e" in second


@pytest.fixture(scope="module")
def real(tdb):
    db = OntoDB(tdb, "onto")
    vec_path = config.RUNS_DIR / "onto" / "concept_vectors.npy"
    if not db.exists() or not ONTOLOGY_PATH.exists() or not vec_path.exists():
        pytest.skip("the ontology database is not loaded (scripts/onto_load.py)")
    onto = Ontology.load()
    ids = json.loads((config.RUNS_DIR / "onto" / "concept_ids.json").read_text())
    vecs = dict(zip(ids, np.load(vec_path)))
    if db.count() != len(onto):
        pytest.skip("the ontology database is out of date")
    return onto, vecs, db


def test_real_functions(real):
    onto, _, db = real
    rng = random.Random(0)
    deep = [c for c in onto.ids("class") if len(onto.ancestors(c)) >= 2]
    for c in rng.sample(deep, 5):
        assert set(db.ancestors(c)) == onto.ancestors(c)
    assert set(db.descendants("schema:Event")) == onto.descendants("schema:Event")
    assert "schema:Person" in db.ancestors("schema:Patient")


def test_real_hnsw_recall(real):
    """The global lookup over the real index agrees with brute force on concept vectors used as queries."""
    onto, vecs, db = real
    local = LocalIndex(onto, vecs)
    rng = random.Random(3)
    rec = []
    for c in rng.sample(onto.ids(), 40):
        for kind in ("property", "class"):
            got = {x for x, _ in db.search(vecs[c], kind, k=10, threshold=0.35, fetch=300)}
            want = {x for x, _ in local.search(vecs[c], kind, 10)}
            rec.append(len(got & want) / len(want))
    assert np.mean(rec) >= 0.9
