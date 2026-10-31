"""O1: embed the ontology's concepts and load them into TypeDB as data; then check the functions and the lookup.

    export TAM_VAR_DIR=$PWD/var/onto TAM_TYPEDB_HTTP=http://127.0.0.1:39129 TAM_TYPEDB_GRPC=127.0.0.1:32129
    .venv/bin/python -m server.ctl start
    .venv/bin/python scripts/onto_load.py [--db onto] [--skip-load] [--queries 200]

1. Embed every concept of runs/onto/ontology.jsonl as a document, "label: description (also: aliases)", with the
   cached Embedder (a few thousand short texts; cached in var/cache/embeddings.sqlite, so a rerun is free).
2. Recreate database --db with tam/onto/meta.tql, the concepts, their relations and embeddings (OntoDB.create).
3. Checks, written to runs/onto/load_report.json:
   * ancestors / descendants / applicable_properties for sample concepts against the local closure of the file;
   * the global two-stage HNSW lookup (OntoDB.search) against exact brute force (numpy) on concept-text queries
     (the concepts' own vectors, so no extra embedding calls) and on the synthetic probe sentences below embedded as
     queries: recall@k, latency, and the cosine of the k-th hit (to set the stage-1 threshold).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam import config  # noqa: E402
from tam.onto.extract import LocalIndex  # noqa: E402
from tam.onto.store import ONTOLOGY_PATH, QUERY_TASK, Ontology, OntoDB  # noqa: E402
from tam.typedb import TypeDB  # noqa: E402

OUT = config.RUNS_DIR / "onto"
# Synthetic probe sentences (written for this check, not taken from any dataset).
PROBES = [
    "We moved to Lisbon last spring because my wife got a job at a hospital there.",
    "My daughter was born on 12 March 2019.",
    "The checkout service now answers in about 180 milliseconds after we added a cache.",
    "I'm allergic to penicillin and I take ibuprofen for my back pain.",
    "Our team switched the backend from Django to FastAPI and we deploy on Kubernetes.",
    "The second release is due on June 30 and has 42 open issues.",
    "I studied mechanical engineering at the University of Porto and graduated in 2012.",
    "I've been playing the cello for ten years and I sing in a choir on Thursdays.",
    "The novel I'm writing is a thriller set in Oslo; the first draft has 80,000 words.",
    "We booked a hotel in Kyoto for the conference, from 3 to 7 October.",
    "My manager promoted me to senior data analyst last month.",
    "The mobile app has 12,000 monthly active users and a 4.6 rating.",
]


def embed_concepts(onto: Ontology, embedder) -> dict[str, np.ndarray]:
    ids = onto.ids()
    t0 = time.time()
    vecs = embedder.embed(onto.texts(ids), progress=True)
    print(f"embedded {len(ids)} concepts in {time.time() - t0:.0f} s", flush=True)
    return dict(zip(ids, vecs))


def check_functions(db: OntoDB, onto: Ontology, n: int = 12, seed: int = 0) -> dict:
    rng = random.Random(seed)
    deep = [c for c in onto.ids("class") if len(onto.ancestors(c)) >= 2]
    tops = [c for c in onto.ids("class") if len(onto.descendants(c)) >= 3]
    props_with_parent = [c for c in onto.ids("property") if onto.parents.get(c)]
    out = {"ancestors": [], "descendants": [], "applicable_properties": []}
    for c in rng.sample(deep, min(n, len(deep))) + rng.sample(props_with_parent, min(4, len(props_with_parent))):
        got, want = set(db.ancestors(c)), onto.ancestors(c)
        out["ancestors"].append({"id": c, "n": len(want), "match": got == want})
    for c in rng.sample(tops, min(n, len(tops))):
        t0 = time.time()
        got, want = set(db.descendants(c)), onto.descendants(c)
        out["descendants"].append({"id": c, "n": len(want), "match": got == want,
                                   "ms": round(1000 * (time.time() - t0), 1)})
    for c in ["schema:Person", "schema:SoftwareApplication", "schema:Event"] + rng.sample(deep, 3):
        if c not in onto:
            continue
        want = set()
        for k in {c} | onto.ancestors(c):
            want |= {p for p in onto.ids("property") if k in (onto.get(p).get("domain") or [])}
        got = set(db.applicable_properties(c))
        out["applicable_properties"].append({"id": c, "n": len(want), "match": got == want})
    out["all_match"] = all(r["match"] for v in out.values() if isinstance(v, list) for r in v)
    return out


def check_lookup(db: OntoDB, onto: Ontology, vectors: dict, queries: dict[str, np.ndarray], k: int = 10,
                 threshold: float = 0.2, fetch: int = 400) -> dict:
    local = LocalIndex(onto, vectors)
    out = {}
    for kind in ("property", "class"):
        rec, lat, kth = [], [], []
        for name, q in queries.items():
            t0 = time.time()
            got = [c for c, _ in db.search(q, kind, k, threshold, fetch)]
            lat.append(1000 * (time.time() - t0))
            exact = local.search(q, kind, k)
            want = [c for c, _ in exact]
            kth.append(exact[-1][1] if exact else None)
            rec.append(len(set(got) & set(want)) / max(len(want), 1))
        out[kind] = {"queries": len(queries), "k": k, "threshold": threshold, "fetch": fetch,
                     "recall_at_k_mean": round(statistics.mean(rec), 4), "recall_min": round(min(rec), 3),
                     "ms_median": round(statistics.median(lat), 1), "ms_p95": round(sorted(lat)[int(.95 * len(lat))], 1),
                     "kth_cosine_median": round(statistics.median([x for x in kth if x is not None]), 3)}
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="onto")
    ap.add_argument("--ontology", default=str(ONTOLOGY_PATH))
    ap.add_argument("--skip-load", action="store_true", help="only the checks, on an existing database")
    ap.add_argument("--queries", type=int, default=200, help="concept-text queries for the lookup check")
    ap.add_argument("--threshold", type=float, default=0.35)
    ap.add_argument("--fetch", type=int, default=300)
    a = ap.parse_args(argv)
    from tam.models import Embedder
    onto = Ontology.load(Path(a.ontology))
    emb = Embedder()
    vectors = embed_concepts(onto, emb)
    np.save(OUT / "concept_vectors.npy", np.stack([vectors[i] for i in onto.ids()]))
    (OUT / "concept_ids.json").write_text(json.dumps(onto.ids()), encoding="utf-8")
    db = OntoDB(TypeDB(), a.db)
    report = {"ontology": a.ontology, "concepts": len(onto), "classes": len(onto.ids("class")),
              "properties": len(onto.ids("property")), "embed_model": emb.model, "query_task": QUERY_TASK,
              "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if not a.skip_load:
        report["load"] = db.create(onto, vectors, progress=True)
    report["counts_in_db"] = {k: db.count(k) for k in ("concept", "class_concept", "property_concept")}
    report["functions"] = check_functions(db, onto)
    rng = random.Random(1)
    sample = rng.sample(onto.ids(), min(a.queries, len(onto)))
    report["lookup_self"] = check_lookup(db, onto, vectors, {c: vectors[c] for c in sample},
                                         threshold=a.threshold, fetch=a.fetch)
    qemb = Embedder(query_task=QUERY_TASK)
    pv = qemb.embed_queries(PROBES)
    report["lookup_probes"] = check_lookup(db, onto, vectors, dict(zip(PROBES, pv)), threshold=a.threshold,
                                           fetch=a.fetch)
    from tam.onto.extract import Retriever
    from tam.typed.extract import ChunkMessage
    retr = Retriever(lambda v, kind, k: db.search(v, kind, k, a.threshold, a.fetch, menu_only=True),
                     qemb.embed_queries, onto, max_props=8, max_classes=4)
    menus = {}
    for s in PROBES:
        m = retr.menu([ChunkMessage("User: " + s, "user", "2026-01-01")])
        menus[s] = {"property": [(c, onto.get(c)["label"], round(m.scores[c], 3)) for c in m.props],
                    "class": [(c, onto.get(c)["label"], round(m.scores[c], 3)) for c in m.classes]}
    report["probe_menus"] = menus
    (OUT / "load_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "probe_menus"}, indent=1))
    return 0 if report["functions"]["all_match"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
