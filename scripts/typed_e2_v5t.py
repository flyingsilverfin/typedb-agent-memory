"""E2 re-extraction diagnostic (docs/E2.md): prompt v5t asks the model for the thing inside the subject that each
attribute belongs to (tam/typed/extract_v6.py). The fine slot becomes (subject, thing + attribute), the family
(subject, thing) (tam/typed/family.py, `thing` basis), and the SUBJECTS menu lists each subject's known things.
Everything else is E1's pipeline (scripts/typed_e1.py) and E2's store writer (scripts/typed_e2.py). Local models
only; at most three users.

    export TAM_VAR_DIR=$PWD/var/e2 TAM_TYPEDB_HTTP=http://127.0.0.1:40629 TAM_TYPEDB_GRPC=127.0.0.1:33629
    .venv/bin/python scripts/typed_e2_v5t.py --users beam_100k:conv-1,beam_100k:conv-3,beam_100k:conv-16 \
        --out runs/e2/v5t --db e2_v5t --threads 2                  # model calls, cached per Add
    .venv/bin/python scripts/typed_e2_v5t.py ... --replay-from runs/e2/v5t                     # replay, no call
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
import typed_e2 as E2  # noqa: E402
from tam import config  # noqa: E402
from tam.typed import extract_v6 as V6  # noqa: E402
from tam.typed.family import VARIANTS  # noqa: E402
from tam.typed.registry import norm_name  # noqa: E402
from tam.typedb import TypeDB  # noqa: E402

MENU_THINGS = 6


def replay(raw: str):
    """v5t replies -> statements whose attribute carries the thing ("test suite" + "test runner"), so that the fine
    slot is (subject, thing + attribute); the thing itself is kept for the family."""
    stmts, issues = V6.replay(raw)
    for st in stmts:
        _combine(st)
    return stmts, issues


def _combine(st):
    if st.thing:
        t = norm_name(st.thing)
        st.thing = t or None
        if t and not (st.attribute or "").lower().startswith(t):
            st.attribute = f"{t} {st.attribute}".strip()
    return st


class ThingExtractor(V6.Extractor):
    def call(self, prompt):
        ex = super().call(prompt)
        ex.statements = [_combine(s) for s in ex.statements]
        return ex


class ThingMemStore(E2.FamilyMemStore):
    """E2's family store; the family of a new fine slot is the thing the model named (else the attribute)."""

    def __init__(self, db, database, **kw):
        super().__init__(db, database, **kw)
        self.named: dict = {}                       # (user, subject id) -> model-named thing labels, newest last

    def add(self, user_key, udir, st, sid, attribute, evidence, vec, said_at, upos, add_index, recorded_at,
            element=None, subject_name="", user_name=None):
        out = E2.MemStore.add(self, user_key, udir, st, sid, attribute, evidence, vec, said_at, upos, add_index,
                              recorded_at, element=element, subject_name=subject_name, user_name=user_name)
        thing = getattr(st, "thing", None)
        if out.action in ("inserted", "merged", "refined") and thing:
            lst = self.named.setdefault((user_key, sid), [])
            if thing in lst:
                lst.remove(thing)
            lst.append(thing)
        if out.action == "inserted":
            m = self.mems[user_key][out.mid]
            el = m.fact_key.split("|", 1)[1].split("=", 1)[1] if "=" in m.fact_key.split("|", 1)[1] else None
            fid = self.families.assign(user_key, udir, m.mid, m.sid, m.fact_key, m.attribute, m.vec, element=el,
                                       thing=thing)
            if fid is None:
                self.rejects.append({"user": user_key, "what": "family", "code": "FAMILY", "codes": ["FAMILY"],
                                     "message": f"no family for {m.mid}"})
        return out


_menu_lines_e1 = E1.menu_lines


def menu_lines(menu, subs, store=None, user_id=None, qvecs=()):
    """E1's menu lines, each subject followed by its known things (the model reuses a thing only if it sees it)."""
    lines, mapping = _menu_lines_e1(menu, subs, store, user_id, qvecs)
    if store is not None and hasattr(store, "named"):
        out = []
        for s, line in zip(menu, lines):
            th = list(reversed(store.named.get((user_id, s.sid), [])))[:MENU_THINGS]
            out.append(line + (f"; things: {'; '.join(th)}" if th else ""))
        lines = out
    return lines, mapping


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--users", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-calls", type=int, default=400)
    ap.add_argument("--replay-from")
    a = ap.parse_args(argv)
    users = [u.strip() for u in a.users.split(",") if u.strip()]
    if len(users) > 3:
        raise SystemExit("the v5t diagnostic runs on at most three users")
    out = Path(a.out)
    out = out if out.is_absolute() else ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    db = TypeDB()
    E2.setup_db(db, a.db)
    from tam.models import Embedder
    E2._CONF["emb"] = emb = Embedder()
    E2._CONF["variant"] = VARIANTS["thing"]
    E1.MemStore = ThingMemStore
    E1.write_store = E2.write_store
    E1.replay = replay
    E1.menu_lines = menu_lines
    extractor = ThingExtractor() if not a.replay_from else None
    replay_dir = None
    if a.replay_from:
        rp = Path(a.replay_from)
        replay_dir = str(rp if rp.is_absolute() else ROOT / rp)
    budget = E1.Budget(a.max_calls if not a.replay_from else 0)
    ns = argparse.Namespace(ablate=None, max_adds=None, db=a.db, adopt=None)
    results, errors = {}, {}
    t0 = time.time()

    def work(u):
        try:
            results[u] = E1.run_user(u, ns, out, extractor, budget, db, emb, replay_dir)
        except Exception as e:  # noqa: BLE001
            import traceback
            errors[u] = traceback.format_exc()
            print(f"{u}: FAILED {e!r}\n{errors[u]}", flush=True)

    pending, running = list(users), []
    while pending or any(t.is_alive() for t in running):
        running = [t for t in running if t.is_alive()]
        while pending and len(running) < a.threads:
            t = threading.Thread(target=work, args=(pending.pop(0),))
            t.start()
            running.append(t)
        time.sleep(0.5)
    summary = {"prompt": V6.PROMPT_VERSION, "users": results, "errors": errors, "db": a.db,
               "replay_from": a.replay_from, "seconds": round(time.time() - t0, 1), "model": config.CHAT_MODEL,
               "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / ("summary_replay.json" if a.replay_from else "summary.json")).write_text(json.dumps(summary, indent=1))
    print(json.dumps({"users": len(results), "errors": list(errors), "seconds": summary["seconds"]}), flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
