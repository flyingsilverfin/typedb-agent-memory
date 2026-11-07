"""E2b: replay E1's cached v5 replies with a link policy (tam/typed/links.py, docs/E2B.md). No chat-model call: the
runner never builds an extractor and a missing reply is skipped; the embedder is the cached local one and the run
stops if more than MAX_UNCACHED texts would need embedding.

    export TAM_VAR_DIR=$PWD/var/e2b TAM_TYPEDB_HTTP=http://127.0.0.1:43629 TAM_TYPEDB_GRPC=127.0.0.1:36629
    .venv/bin/python -m server.ctl start
    .venv/bin/python scripts/typed_e2b.py run --policy e1 --users <ids> --out runs/e2b/stores/e1 --db e2b_e1 \
        --replay-from runs/e1/v5b [--threads 3]
    .venv/bin/python scripts/typed_e2b.py run --setting '{"form":"specific","kmax":2,"user_ok":"no"}' ...
    .venv/bin/python scripts/typed_e2b.py check --stores runs/e2b/stores/e1 --against runs/e1/v5_final_all

`--policy e1` (no setting) is E1's link rule through PolicyMemStore and must reproduce E1's stores (`check`). Each
user's store.json gets, besides E1's fields: `successions` (the timeline links, read back from TypeDB), `link_log`
(for every new memory with update candidates: the candidates' features and the decision), `link_policy`.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import typed_e1 as E1  # noqa: E402
from tam import config  # noqa: E402
from tam.models import Embedder  # noqa: E402
from tam.schema import schema_text  # noqa: E402
from tam.typed import links as LK  # noqa: E402
from tam.typedb import TypeDB  # noqa: E402

LINKS_TQL = ROOT / "schema/links.tql"
MAX_UNCACHED = 500
_CONF: dict = {}


class CountingEmbedder(Embedder):
    """The cached embedder; counts the texts that missed the cache and stops the run past MAX_UNCACHED."""
    misses = 0
    lock = threading.Lock()

    def _call(self, texts):
        with CountingEmbedder.lock:
            CountingEmbedder.misses += len(texts)
            if CountingEmbedder.misses > MAX_UNCACHED:
                raise RuntimeError(f"more than {MAX_UNCACHED} texts missed the embedding cache: stopping (E2b rule)")
        return super()._call(texts)


def setup_db(db: TypeDB, name: str) -> None:
    db.recreate_database(name)
    db.query(name, schema_text(), tx="schema")
    db.query(name, E1.REGISTRY_TQL.read_text(), tx="schema")
    db.query(name, LINKS_TQL.read_text(), tx="schema")


class RunStore(LK.PolicyMemStore):
    def __init__(self, db, database, **kw):
        super().__init__(db, database, setting=_CONF["setting"], **kw)
        _CONF.setdefault("stores", []).append(self)


_write_store_e1 = E1.write_store


def write_store(udir: Path, user_id, name, dump, subs, user_sid, requests, documents, reg, store, stats) -> None:
    """E1's store.json, then the timeline links read back from TypeDB, the link log and the policy."""
    _write_store_e1(udir, user_id, name, dump, subs, user_sid, requests, documents, reg, store, stats)
    p = udir / "store.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    short = lambda m: m.rsplit(":", 1)[1]  # noqa: E731
    d["successions"] = [{"predecessor": short(r["predecessor"]), "follower": short(r["follower"]), "rule": r["rule"]}
                        for r in store.successions(user_id)]
    log = []
    for r in store.link_log:
        if r["user"] != user_id:
            continue
        log.append(dict(r, new=short(r["new"]), conflict=short(r["conflict"]) if r["conflict"] else None,
                        links=[[k, short(o), rule] for k, o, rule in r["links"]],
                        cands=[dict(c, mid=short(c["mid"])) for c in r["cands"]]))
    d["link_log"] = log
    d["link_policy"] = {"label": LK.label(store.setting), "setting": store.setting}
    d["check"]["successions_mirror"] = sum(1 for r in log for k, _, _ in r["links"] if k == "succession")
    d["check"]["successions_typedb"] = len(d["successions"])
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def run(a) -> int:
    out = Path(a.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    setting = json.loads(a.setting) if a.setting else None
    if a.policy == "e1" and setting is not None:
        raise SystemExit("--policy e1 takes no --setting")
    if a.policy != "e1" and setting is None:
        raise SystemExit("a policy other than e1 needs --setting")
    users = [u.strip() for u in a.users.split(",") if u.strip()]
    db = TypeDB()
    setup_db(db, a.db)
    _CONF["setting"] = setting
    emb = CountingEmbedder()
    E1.MemStore = RunStore                       # E1's run_user builds its store from this module-level name
    E1.write_store = write_store
    ns = argparse.Namespace(ablate=None, max_adds=a.max_adds, db=a.db, adopt=None)
    budget = E1.Budget(0)
    replay = Path(a.replay_from)
    replay = str(replay if replay.is_absolute() else ROOT / replay)
    results, errors = {}, {}
    t0 = time.time()

    def work(u):
        try:
            results[u] = E1.run_user(u, ns, out, None, budget, db, emb, replay)
        except Exception as e:  # noqa: BLE001
            import traceback
            errors[u] = traceback.format_exc()
            print(f"{u}: FAILED {e!r}\n{errors[u]}", flush=True)

    pending = list(users)
    running: list[threading.Thread] = []
    while pending or any(t.is_alive() for t in running):
        running = [t for t in running if t.is_alive()]
        while pending and len(running) < a.threads:
            t = threading.Thread(target=work, args=(pending.pop(0),))
            t.start()
            running.append(t)
        time.sleep(0.5)
    summary = {"policy": LK.label(setting), "setting": setting, "users": results, "errors": errors, "db": a.db,
               "replay_from": a.replay_from, "seconds": round(time.time() - t0, 1), "model": config.CHAT_MODEL,
               "prompt": "v5", "chat_model_calls": 0, "uncached_embeddings": CountingEmbedder.misses,
               "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / (f"summary_{a.tag}.json" if a.tag else "summary.json")).write_text(json.dumps(summary, indent=1))
    print(json.dumps({"policy": summary["policy"], "users": len(results), "errors": list(errors),
                      "seconds": summary["seconds"], "uncached_embeddings": CountingEmbedder.misses}), flush=True)
    return 1 if errors else 0


def check(a) -> int:
    """Policy e1 against E1's stores: same memories (id, text, evidence, slot, kind, value, subject), same links, no
    succession."""
    import typed_e2 as E2
    rc = E2.check(argparse.Namespace(stores=a.stores, against=a.against))
    src = Path(a.stores)
    src = src if src.is_absolute() else ROOT / src
    n = sum(len(json.loads(p.read_text())["successions"]) for p in src.glob("*/store.json"))
    print(json.dumps({"successions": n}))
    return rc if n == 0 else 1


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "check"])
    ap.add_argument("--policy", default="custom")
    ap.add_argument("--setting", help="JSON setting of one form (tam/typed/links.py)")
    ap.add_argument("--users")
    ap.add_argument("--out")
    ap.add_argument("--db")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--max-adds", type=int)
    ap.add_argument("--replay-from", default="runs/e1/v5b")
    ap.add_argument("--tag")
    ap.add_argument("--adds-select", help="JSON file naming the Adds to process per user (E2c); default: every Add")
    ap.add_argument("--stores")
    ap.add_argument("--against")
    a = ap.parse_args(argv)
    if a.step == "check":
        return check(a)
    if not (a.users and a.out and a.db):
        ap.error("run needs --users, --out and --db")
    if a.adds_select:
        E1.ADDS_SELECT = E1.select_adds(a.adds_select)
    return run(a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
