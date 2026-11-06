"""E2: replay E1's cached v5 replies with a middle identity level (a "family" between subject and fine slot) built
in code after the model and held in TypeDB (schema/family.tql, tam/typed/family.py). No chat-model call.

    export TAM_VAR_DIR=$PWD/var/e2 TAM_TYPEDB_HTTP=http://127.0.0.1:40629 TAM_TYPEDB_GRPC=127.0.0.1:33629
    .venv/bin/python -m server.ctl start
    .venv/bin/python scripts/typed_e2.py run --variant name80 --users <ids> --out runs/e2/stores/name80 \
        --db e2_name80 --replay-from runs/e1/v5b [--threads 3]
    .venv/bin/python scripts/typed_e2.py check --stores runs/e2/stores/slot --against runs/e1/v5_final_all

E1's pipeline (scripts/typed_e1.py: gate, evidence, registry, typed insert) runs unchanged; this script swaps in a
MemStore that, after each inserted memory, assigns the memory's fine slot to a family (tam/typed/family.py), and a
store writer that adds the family to E0's store contract: `slot` = "<subject>|<family label>" (what the scorer reads
as identity), `fine_slot` = E1's slot, `family`, `family_label`, and the family label as one more tag. The `slot`
variant (no middle level) must reproduce E1's stores exactly (`check`).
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
from tam.schema import schema_text  # noqa: E402
from tam.typed.family import VARIANTS, FamilyIndex  # noqa: E402
from tam.typed.memstore import MemStore, slug  # noqa: E402
from tam.typedb import TypeDB  # noqa: E402

FAMILY_TQL = ROOT / "schema/family.tql"
_CONF: dict = {}


def setup_db(db: TypeDB, name: str) -> None:
    db.recreate_database(name)
    db.query(name, schema_text(), tx="schema")
    db.query(name, E1.REGISTRY_TQL.read_text(), tx="schema")
    db.query(name, FAMILY_TQL.read_text(), tx="schema")


class FamilyMemStore(MemStore):
    """E1's MemStore; every inserted memory then joins its fine slot's family (a new slot finds or founds one)."""

    def __init__(self, db, database, **kw):
        super().__init__(db, database, **kw)
        self.families = FamilyIndex(db, database, _CONF["emb"], _CONF["variant"])
        _CONF.setdefault("stores", []).append(self)

    def add(self, user_key, udir, st, sid, attribute, evidence, vec, said_at, upos, add_index, recorded_at,
            element=None, subject_name="", user_name=None):
        out = super().add(user_key, udir, st, sid, attribute, evidence, vec, said_at, upos, add_index, recorded_at,
                          element=element, subject_name=subject_name, user_name=user_name)
        if out.action == "inserted":
            m = self.mems[user_key][out.mid]
            el = m.fact_key.split("|", 1)[1].split("=", 1)[1] if "=" in m.fact_key.split("|", 1)[1] else None
            fid = self.families.assign(user_key, udir, m.mid, m.sid, m.fact_key, m.attribute, m.vec, element=el)
            if fid is None:
                self.rejects.append({"user": user_key, "what": "family", "code": "FAMILY", "codes": ["FAMILY"],
                                     "message": f"no family for {m.mid}"})
        return out


_write_store_e1 = E1.write_store


def write_store(udir: Path, user_id, name, dump, subs, user_sid, requests, documents, reg, store, stats) -> None:
    """E1's store.json, then the family fields read back from TypeDB."""
    _write_store_e1(udir, user_id, name, dump, subs, user_sid, requests, documents, reg, store, stats)
    p = udir / "store.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    fam = store.families.dump(user_id)
    variant = store.families.v
    taken: dict = {}
    missing = scope_bad = 0
    for m in d["memories"]:
        full = f"{udir.name}:{m['mid']}"
        f = fam.get(full)
        m["fine_slot"] = m["slot"]
        if f is None:                                   # no family (a rejected write): the fine slot stands alone
            missing += 1
            continue
        scope_bad += f["scope"] != m["subject_id"]
        m["family"] = f["family"]
        m["family_label"] = f["label"]
        if variant.basis != "slot":
            s = f"{m['subject']}|{slug(f['label'])}"
            if taken.setdefault(s, f["family"]) != f["family"]:      # two labels with one slug: keep them apart
                s = f"{s}_f{f['family'].rsplit(':f', 1)[1]}"
            m["slot"] = s
            if f["label"] != m["attribute"] and f["label"] not in m["tags"]:
                m["tags"] = m["tags"] + [f["label"]]
    fams = {m.get("family") for m in d["memories"] if m.get("family")}
    d["family_variant"] = {"name": variant.name, "basis": variant.basis, "name_tau": variant.name_tau,
                           "claim_tau": variant.claim_tau, "head": variant.head}
    d["family_log"] = [x for x in store.families.log if x["user"] == user_id]
    d["check"]["families"] = len(fams)
    d["check"]["fine_slots"] = len({m["fine_slot"] for m in d["memories"]})
    d["check"]["memories_without_family"] = missing
    d["check"]["family_scope_differs_from_subject"] = scope_bad
    d["check"]["family_rejects"] = [r for r in store.families.rejects if r["user"] == user_id]
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def run(a) -> int:
    out = Path(a.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    users = [u.strip() for u in a.users.split(",") if u.strip()]
    db = TypeDB()
    setup_db(db, a.db)
    from tam.models import Embedder
    _CONF["emb"] = emb = Embedder()
    _CONF["variant"] = VARIANTS[a.variant]
    E1.MemStore = FamilyMemStore                 # E1's run_user builds its store from this module-level name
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
    summary = {"variant": a.variant, "users": results, "errors": errors, "db": a.db, "replay_from": a.replay_from,
               "seconds": round(time.time() - t0, 1), "model": config.CHAT_MODEL, "prompt": "v5",
               "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / (f"summary_{a.tag}.json" if a.tag else "summary.json")).write_text(json.dumps(summary, indent=1))
    print(json.dumps({"variant": a.variant, "users": len(results), "errors": list(errors),
                      "seconds": summary["seconds"]}), flush=True)
    return 1 if errors else 0


def check(a) -> int:
    """The `slot` variant against E1's stores: same memories (id, text, evidence, slot, kind, value), same links."""
    src, ref = Path(a.stores), Path(a.against)
    src = src if src.is_absolute() else ROOT / src
    ref = ref if ref.is_absolute() else ROOT / ref
    out = {}
    for p in sorted(src.glob("*/store.json")):
        q = ref / p.parent.name / "store.json"
        if not q.exists():
            out[p.parent.name] = "no reference"
            continue
        x, y = json.loads(p.read_text()), json.loads(q.read_text())
        f = lambda m: (m["mid"], m["text"], tuple(m["evidence"]), m.get("fine_slot", m["slot"]), m["kind"],  # noqa
                       m["value"], m["subject_id"])
        same_m = [f(m) for m in x["memories"]] == [f(m) for m in y["memories"]]
        same_s = x["supersessions"] == y["supersessions"] and x["conflicts"] == y["conflicts"]
        same_slot = [m["slot"] for m in x["memories"]] == [m["slot"] for m in y["memories"]]
        out[p.parent.name] = {"memories": same_m, "links": same_s, "slot_field": same_slot,
                              "n": [len(x["memories"]), len(y["memories"])]}
    ok = all(isinstance(v, dict) and v["memories"] and v["links"] for v in out.values())
    print(json.dumps({"all_equal": ok, "users": out}, indent=1))
    return 0 if ok else 1


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "check"])
    ap.add_argument("--variant", choices=sorted(VARIANTS))
    ap.add_argument("--users")
    ap.add_argument("--out")
    ap.add_argument("--db")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--max-adds", type=int)
    ap.add_argument("--replay-from", default="runs/e1/v5b")
    ap.add_argument("--tag")
    ap.add_argument("--stores")
    ap.add_argument("--against")
    a = ap.parse_args(argv)
    if a.step == "check":
        return check(a)
    if not (a.variant and a.users and a.out and a.db):
        ap.error("run needs --variant, --users, --out and --db")
    return run(a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
