"""E1: extractor v5 (speech-act gate, evidence by code, subject registry in TypeDB, typed insert) over every Add of
some users; one TypeDB database per run; the store is dumped from TypeDB in E0's store contract.

    export TAM_VAR_DIR=$PWD/var/e1 TAM_TYPEDB_HTTP=http://127.0.0.1:39629 TAM_TYPEDB_GRPC=127.0.0.1:32629
    .venv/bin/python -m server.ctl start
    .venv/bin/python scripts/typed_e1.py run --users beam_100k:conv-1,beam_100k:conv-3,longmemeval_s:q368 \
        --out runs/e1/v5 --db e1_v5 [--threads 2] [--max-calls N]
    .venv/bin/python scripts/typed_e1.py run ... --replay-from runs/e1/v5 --ablate gate   # no model call

Per user, Adds are processed in platform order: gate the messages, insert them into TypeDB, build the subject menu
from the registry, call the model (cached per Add in <out>/<user>/extractions.jsonl with the menu it saw, so a rerun
or an ablation replays the reply), resolve subjects, keep numbers in names, pick evidence, insert typed memories.
<out>/<user>/store.json is read back from TypeDB at the end; <out>/<user>/process.jsonl logs every statement's fate.

Ablations (replays of the same replies, each in its own database): gate (every user message citable, pasted text
too), tokens (no assistant-token check), registry (no vector matching of names: exact aliases only), numbers (no
number guard), classify (no typed comparison: every statement a new memory), elements (a many-valued
attribute is one slot, not one slot per element), thing (no same-thing guard on update and contradiction links), adopt (no slot adoption).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam import config  # noqa: E402
from tam.schema import schema_text  # noqa: E402
from tam.typed import evidence as EV  # noqa: E402
from tam.typed import gate as G  # noqa: E402
from tam.typed.extract_v5 import Extractor, Msg, render_chunk, replay  # noqa: E402
from tam.typed.memstore import ADOPT, MemStore, norm_attribute, single_item, slot_element, slug  # noqa: E402
from tam.typed.registry import Registry, norm_name  # noqa: E402
from tam.typed.resolve import ms_to_datetime  # noqa: E402
from tam.typedb import TypeDB  # noqa: E402

REGISTRY_TQL = ROOT / "schema/registry.tql"
ABLATIONS = ("gate", "tokens", "registry", "numbers", "classify", "elements", "thing", "adopt")


def dataset_of(user_id: str) -> str:
    return user_id.split(":", 1)[0]


# E2c: {user_id: [request_id, ...]} = the Adds of a user to process, in processing (time) order. None (E1's runs, every
# earlier phase) = every Add of the user in platform order. Set by `--adds-select` (a JSON file, see select_adds).
ADDS_SELECT: dict | None = None


# E2c: while this file exists no model call starts (a watcher writes it when another job needs the model). Unset in
# every earlier phase.
PAUSE_FILE = os.environ.get("TAM_PAUSE_FILE")


def wait_unpaused() -> None:
    while PAUSE_FILE and os.path.exists(PAUSE_FILE):
        time.sleep(10)


def select_adds(path) -> dict:
    """Read a selection file: {"users": {user_id: {"adds": [request_id, ...]}}} (or {user_id: [request_id, ...]})."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    d = d.get("users", d)
    return {u: (v["adds"] if isinstance(v, dict) else v) for u, v in d.items()}


def load_adds(user_id: str) -> list[dict]:
    path = config.DATA_DIR / "prepared" / dataset_of(user_id) / "adds.jsonl"
    tag = '"user_id": "%s"' % user_id
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if tag in line:
                a = json.loads(line)
                if a["user_id"] == user_id:
                    out.append(a)
    if ADDS_SELECT is not None and user_id in ADDS_SELECT:
        by = {a["request_id"]: a for a in out}
        missing = [r for r in ADDS_SELECT[user_id] if r not in by]
        if missing:
            raise ValueError(f"{user_id}: {len(missing)} selected Adds are not in the prepared data: {missing[:3]}")
        out = [by[r] for r in ADDS_SELECT[user_id]]
    return out


def user_name(adds: list[dict]):
    for a in adds:
        for m in a["messages"]:
            if m.get("role") == "user":
                label = m["content"].split(": ", 1)[0].strip()
                return None if label.lower() in ("user", "") or len(label) > 40 else label
    return None


class Budget:
    def __init__(self, n: int):
        self.left = n
        self.lock = threading.Lock()

    def take(self) -> bool:
        with self.lock:
            if self.left <= 0:
                return False
            self.left -= 1
            return True


def setup_db(db: TypeDB, name: str, recreate: bool) -> None:
    if recreate or not db.database_exists(name):
        db.recreate_database(name)
        db.query(name, schema_text(), tx="schema")
        db.query(name, REGISTRY_TQL.read_text(), tx="schema")


KNOWN_TOP, KNOWN_REST, TOP_SUBJECTS = 12, 4, 5


def menu_lines(menu, subs, store=None, user_id=None, qvecs=()) -> tuple[list[str], dict]:
    """The SUBJECTS lines: with a store, each subject shows its known attributes and latest values, most relevant to
    the chunk first (12 for the first five subjects of the menu, 4 for the others)."""
    local = {s.sid: f"S{i}" for i, s in enumerate(menu)}
    lines = []
    for i, s in enumerate(menu):
        p = subs.get(s.parent) if s.parent else None
        known = store.known(user_id, s.sid, list(qvecs), KNOWN_TOP if i < TOP_SUBJECTS else KNOWN_REST) \
            if store is not None else None
        lines.append(s.line(local[s.sid], local.get(s.parent), p.name if p else None, known))
    mapping = {local[s.sid]: {"sid": s.sid, "name": s.name, "cls": s.cls} for s in menu}
    return lines, mapping


def run_user(user_id: str, a, out: Path, extractor, budget: Budget, db: TypeDB, emb, replay_dir) -> dict:
    ab = set(a.ablate or [])
    udir_name = user_id.replace(":", "_")
    udir = out / udir_name
    udir.mkdir(parents=True, exist_ok=True)
    path = udir / "extractions.jsonl"
    src = (Path(replay_dir) / udir_name / "extractions.jsonl") if replay_dir else path
    cached = {}
    if src.exists():
        for line in src.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:                 # a line cut by a killed run: that Add is redone
                    continue
                if r.get("error"):
                    cached.pop(r["add_index"], None)
                    continue
                cached[r["add_index"]] = r
    if replay_dir and not src.exists():
        print(f"{user_id}: no replies to replay in {src.parent}", flush=True)
    if replay_dir:
        path.write_text("".join(json.dumps(cached[k], ensure_ascii=False) + "\n" for k in sorted(cached)))
    adds = load_adds(user_id)
    if a.max_adds:
        adds = adds[:a.max_adds]
    name = user_name(adds)
    names = [name] if name else []
    reg = Registry(db, a.db, emb, use_vectors="registry" not in ab)
    store = MemStore(db, a.db, classify_on="classify" not in ab, thing_guard="thing" not in ab,
                     adopt=None if "adopt" in ab else (a.adopt if a.adopt is not None else ADOPT))
    reg.ensure_space(user_id)
    reg.load(user_id)
    existing = store.dump(user_id)["memories"]
    if existing:                                          # --keep-db with this user already loaded: no id reuse
        print(f"{user_id}: {len(existing)} memories already in {a.db}; new ids continue after them", flush=True)
    store.counter[user_id] = max([int(m["mid"].rsplit("mem", 1)[1]) for m in existing] + [0])
    me = reg.user_subject(user_id, udir_name, name)
    ignore = set(" ".join(names).lower().split())
    plog = (udir / "process.jsonl").open("w", encoding="utf-8")
    stats = Counter()
    requests, documents = [], []
    upos = 0
    fout = path.open("a", encoding="utf-8") if not replay_dir else None
    for ai, add in enumerate(adds):
        contents, roles, ids, ats = [], [], [], []
        for m, mid in zip(add["messages"], add["_message_ids"]):
            contents.append(m.get("content") or "")
            roles.append(m.get("role", "user"))
            ids.append(mid)
            ats.append(ms_to_datetime(m.get("timestamp")).replace(tzinfo=None))
        gates = [G.gate_message(c, r) for c, r in zip(contents, roles)]
        positions = list(range(upos, upos + len(contents)))
        upos += len(contents)
        store.insert_messages(user_id, [{"id": i, "role": r, "content": c, "seq": p, "at": t,
                                         "act": g.act if r != "assistant" else None}
                                        for i, r, c, p, t, g in zip(ids, roles, contents, positions, ats, gates)])
        for i, g in enumerate(gates):
            if g.act == "pasted":
                documents.append({"message": ids[i], "reason": g.reason, "add_index": ai})
            if roles[i] != "assistant":
                stats["user_msgs"] += 1
                stats["act_" + g.act] += 1
        if not any(r != "assistant" for r in roles):
            stats["adds_no_user"] += 1
            if fout and ai not in cached:
                fout.write(json.dumps({"add_index": ai, "request_id": add["request_id"], "skipped": "no user message",
                                       "raw": json.dumps({"statements": []})}) + "\n")
                fout.flush()
            continue
        ev_gates = gates if "gate" not in ab else [
            G.Gate("assertion", G._FENCE.sub(" ", G.clean(c))) if r != "assistant" else g
            for c, r, g in zip(contents, roles, gates)]
        def make_cv(claims, contents=contents, roles=roles, ev_gates=ev_gates):
            return EV.prepare(contents, roles, ev_gates, emb, claims)
        msgs = [Msg(c, r, t.date().isoformat(), g.act) for c, r, t, g in zip(contents, roles, ats, gates)]
        if ai in cached:
            rec = cached[ai]
            mapping = rec.get("menu") or {}
            stmts, issues = replay(rec.get("raw") or "{}")
            stats["replayed"] += 1
        elif replay_dir:
            stats["replay_missing"] += 1                  # no cached reply (an error row): skip, as the base run did
            continue
        else:
            wholes = [gates[i].prose[:EV.WHOLE_CAP].strip() for i in range(len(contents))
                      if roles[i] != "assistant" and gates[i].act != "pasted" and gates[i].prose.strip()]
            qvecs = list(emb.embed(wholes)) if wholes else []
            chunk_user = " ".join(gates[i].prose for i in range(len(contents)) if roles[i] != "assistant")
            menu = reg.menu(user_id, me.sid, chunk_user, qvecs)
            lines, mapping = menu_lines(menu, reg.subjects[user_id], store, user_id, qvecs)
            prompt = render_chunk(msgs, lines, name)
            wait_unpaused()
            if not budget.take():
                stats["stopped_at"] = ai
                break
            try:
                ex = extractor.call(prompt)
            except Exception as e:  # recorded, retried on the next run
                print(f"{user_id} add {ai}: model error {e!r}", flush=True)
                fout.write(json.dumps({"add_index": ai, "request_id": add["request_id"], "error": repr(e)}) + "\n")
                fout.flush()
                continue
            stmts, issues = ex.statements, ex.issues
            rec = {"add_index": ai, "request_id": add["request_id"], "n_msgs": len(contents),
                   "menu": mapping, "acts": [g.act for g in gates], "prompt_tokens": ex.prompt_tokens,
                   "completion_tokens": ex.completion_tokens, "seconds": round(ex.seconds, 2), "raw": ex.raw,
                   "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            stats["calls"] += 1
            print(f"{time.strftime('%H:%M:%S')} {user_id} add {ai + 1}/{len(adds)}: {len(stmts)} statements, "
                  f"{ex.prompt_tokens}+{ex.completion_tokens} tokens, {ex.seconds:.0f} s, menu {len(mapping)}",
                  flush=True)
        process_add(user_id, udir_name, ai, add, stmts, issues, mapping, make_cv, ids, ats, positions, reg, store, me,
                    names, ignore, emb, ab, stats, requests, plog)
    plog.close()
    if fout:
        fout.close()
    dump = store.dump(user_id)
    subs = reg.load(user_id)
    write_store(udir, user_id, name, dump, subs, me.sid, requests, documents, reg, store, stats)
    stats_out = dict(stats)
    recs = []
    for x in path.read_text(encoding="utf-8").splitlines():
        try:
            recs.append(json.loads(x))
        except json.JSONDecodeError:
            continue
    ok = [r for r in recs if r.get("prompt_tokens")]
    if ok:
        stats_out["prompt_tokens_median"] = statistics.median(r["prompt_tokens"] for r in ok)
        stats_out["completion_tokens_median"] = statistics.median(r["completion_tokens"] for r in ok)
        stats_out["seconds_median"] = statistics.median(r["seconds"] for r in ok)
    stats_out["memories"] = len(dump["memories"])
    stats_out["subjects"] = len(subs)
    stats_out["schema_rejects"] = len([r for r in store.rejects + reg.rejects if r["code"] not in ("EMPTY", "STC2")])
    stats_out["write_conflicts_lost"] = len([r for r in store.rejects + reg.rejects if r["code"] == "STC2"])
    print(f"{user_id}: done {json.dumps(stats_out)}", flush=True)
    return stats_out


def resolve_subject(user_id, udir_name, st, mapping, reg, me, names, pos):
    """-> (Subject or None, how)."""
    subs = reg.subjects[user_id]
    ref = st.subject.strip()
    if ref in mapping:
        m = mapping[ref]
        s = subs.get(m["sid"])
        if s is not None and s.name == m["name"]:
            return s, "menu"
        # a replay whose subjects were created in another order (an ablation): the name the model saw decides
        return reg.resolve_name(user_id, udir_name, m["name"], m.get("cls"), names, me.sid, pos=pos)
    if re.fullmatch(r"[Ss]\d{1,3}", ref):
        return None, "id not in menu"                     # never a subject named "S13"
    parent = None
    if st.subject_parent:
        pref = st.subject_parent.strip()
        if re.fullmatch(r"[Ss]\d{1,3}", pref) and pref not in mapping:
            pref = ""
        if pref in mapping:
            parent = subs.get(mapping[pref]["sid"])
            if parent is None:
                parent, _ = reg.resolve_name(user_id, udir_name, mapping[pref]["name"], mapping[pref].get("cls"),
                                             names, me.sid, pos=pos)
        elif pref and norm_name(pref, names) and norm_name(pref, names) != norm_name(ref, names):
            parent, _ = reg.resolve_name(user_id, udir_name, pref, "project" if st.subject_kind == "component"
                                         else "thing", names, me.sid, pos=pos)
        if parent is not None and parent.sid == me.sid:
            parent = None
    s, how = reg.resolve_name(user_id, udir_name, ref, st.subject_kind, names, me.sid, parent=parent, pos=pos)
    if s is not None and parent is not None and s.parent is None and s.sid != me.sid and how != "new":
        reg.set_parent(user_id, s, parent)
    return s, how


def process_add(user_id, udir_name, ai, add, stmts, issues, mapping, make_cv, ids, ats, positions, reg, store, me, names,
                ignore, emb, ab, stats, requests, plog):
    stats["statements"] += len(stmts)
    if not stmts:
        plog.write(json.dumps({"add_index": ai, "issues": issues}) + "\n")
        return
    cv = make_cv([s.claim for s in stmts])
    vecs = emb.embed([s.claim for s in stmts])                         # stored as the memory's embedding
    fvecs = emb.embed([EV.first_person(s.claim, names) for s in stmts])  # scored against the user's messages
    rows = []
    for k, (st, vec, fvec) in enumerate(zip(stmts, vecs, fvecs)):
        row = {"add_index": ai, "k": k, "claim": st.claim, "kind": st.kind, "subject": st.subject,
               "attribute": st.attribute, "value": st.value}
        kind_for_ev = st.kind if st.kind in ("fact", "preference", "event", "intent", "retraction_request") \
            else "fact"                                    # an unknown kind needs a fact's support (and the schema
        #                                                    rejects it at insert)
        p = EV.pick(cv, fvec, kind_for_ev, st.claim, ignore=ignore, gate_on="gate" not in ab,
                    token_check="tokens" not in ab)
        row.update({"ev_score": round(p.score, 3), "best_user_any": round(p.best_user_any, 3),
                    "best_assistant": round(p.best_assistant, 3)})
        if p.dropped:
            row["dropped"] = p.dropped
            if p.tokens:
                row["tokens"] = p.tokens
            stats["drop_" + p.dropped] += 1
            rows.append(row)
            continue
        ev = [(ids[i], float(sc)) for i, sc in zip(p.evidence, p.scores)]
        first = p.evidence[0]
        row["evidence"] = [ids[i] for i in p.evidence]
        if st.kind == "retraction_request":
            requests.append({"claim": st.claim, "subject": st.subject, "attribute": st.attribute,
                             "evidence": row["evidence"], "add_index": ai})
            stats["retraction_requests"] += 1
            row["outcome"] = "request"
            rows.append(row)
            continue
        s, how = resolve_subject(user_id, udir_name, st, mapping, reg, me, names, positions[first])
        row["subject_how"] = how
        stats["subject_" + how] += 1
        if s is None:
            row["dropped"] = f"subject {how}"
            stats["drop_subject"] += 1
            rows.append(row)
            continue
        att = norm_attribute(st.attribute, s.name) or "unspecified"
        if "numbers" not in ab:
            s2, att2, note = reg.attach_number(user_id, udir_name, s, st.claim, att, names, positions[first],
                                               value=st.value)
            if note:
                row["number"] = note
                stats["number_moved"] += 1
                s, att = s2, norm_attribute(att2, s2.name) or att
        row.update({"sid": s.sid, "subject_name": s.name, "slot_attribute": att})
        element = slot_element(st.value) if (st.card == "many" and single_item(st.value)
                                             and "elements" not in ab) else None
        if element:
            row["slot_element"] = element
        out = store.add(user_id, udir_name, st, s.sid, att, ev, vec, ats[first], positions[first], ai,
                        max(ats), element=element, subject_name=s.name, user_name=names[0] if names else None)
        row["outcome"] = out.action
        row["mid"] = out.mid
        if out.adopted:
            row["adopted"] = out.adopted
            stats["slot_adopted"] += 1
            att = out.attribute or att
        if out.links:
            row["links"] = out.links
        if out.reason:
            row["reason"] = out.reason
        stats["outcome_" + out.action] += 1
        for kind, _, _ in out.links:
            stats["link_" + kind] += 1
        if out.action != "rejected":
            reg.touch(user_id, s, positions[first])
            if att not in s.attributes:
                s.attributes.append(att)
            else:
                s.attributes.remove(att)
                s.attributes.append(att)
        rows.append(row)
    for r in rows:
        plog.write(json.dumps(r, ensure_ascii=False) + "\n")
    if issues:
        plog.write(json.dumps({"add_index": ai, "issues": issues}) + "\n")
    plog.flush()


def write_store(udir: Path, user_id, name, dump, subs, user_sid, requests, documents, reg, store, stats) -> None:
    names: dict = {}
    taken: dict = {}
    for sid in sorted(subs):                       # one slot name per subject: a clash gets the id's number
        s = subs[sid]
        n = "user" if sid == user_sid else norm_name(s.name) or slug(s.name)
        if slug(n) in taken and taken[slug(n)] != sid:
            n = f"{n} s{sid.rsplit(':s', 1)[-1]}"
        taken.setdefault(slug(n), sid)
        names[sid] = n

    def sname(sid):
        return names.get(sid, "unknown")
    mems = []
    for m in dump["memories"]:
        s = subs.get(m["subject_id"])
        parent = subs.get(s.parent) if s and s.parent else None
        subj = sname(m["subject_id"])
        el = m["fact_key"].split("=", 1)[1] if "=" in m["fact_key"] else None
        x = {"mid": m["mid"].rsplit(":", 1)[1], "text": m["text"], "evidence": m["evidence"],
             "slot": f"{slug(subj)}|{slug(m['attribute'])}" + (f"={slug(el)}" if el else ""),
             "subject": slug(subj), "subject_id": m["subject_id"],
             "attribute": m["attribute"], "kind": m["kind"], "value": m["value"], "card": m["card"],
             "tense": m["tense"], "neg": m["neg"], "polarity": m["polarity"],
             "subjects": [n for n in ([s.name] if s and m["subject_id"] != user_sid else [])
                          + ([parent.name] if parent and parent.sid != user_sid else [])],
             "tags": [t for t in [subj if subj != "user" else None, m["attribute"],
                                  sname(parent.sid) if parent else None] if t],
             "fact_key": m["fact_key"], "recorded_at": m["recorded_at"]}
        if m.get("time_granularity") and m["time_granularity"] != "instant":
            x["start"] = {"label": (m.get("valid_from") or "")[:10], "precision": m["time_granularity"]}
        if m.get("time_expression"):
            x["time_expression"] = m["time_expression"]
        mems.append(x)
    sup = [{"superseded": r["superseded"].rsplit(":", 1)[1], "successor": r["successor"].rsplit(":", 1)[1],
            "rule": r["rule"]} for r in dump["supersessions"]]
    con = [{"a": r["a"].rsplit(":", 1)[1], "b": r["b"].rsplit(":", 1)[1], "rule": r["rule"]} for r in dump["conflicts"]]
    subjects = [{"sid": s.sid, "name": s.name, "class": s.cls, "aliases": sorted(s.aliases), "parent": s.parent}
                for s in sorted(subs.values(), key=lambda x: x.sid)]
    mirror = len(store.mems.get(user_id, {}))
    out = {"user_id": user_id, "user_name": name, "extractor": "v5", "memories": mems, "supersessions": sup,
           "conflicts": con, "subjects": subjects, "requests": requests, "documents": documents,
           "schema_rejects": reg.rejects + store.rejects, "registry_log": reg.log.get(user_id, []),
           "decisions": [d for d in store.decisions if d["user"] == user_id],
           "guarded_links": [g for g in store.guarded if g["user"] == user_id],
           "check": {"mirror_memories": mirror, "typedb_memories": len(mems), "agree": mirror == len(mems)},
           "stats": dict(stats)}
    (udir / "store.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run"])
    ap.add_argument("--users", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-calls", type=int, default=2000)
    ap.add_argument("--max-adds", type=int)
    ap.add_argument("--keep-db", action="store_true", help="do not recreate the database")
    ap.add_argument("--replay-from", help="replay the replies of another run (no model call)")
    ap.add_argument("--ablate", action="append", choices=ABLATIONS)
    ap.add_argument("--adopt", type=float, help=f"slot adoption cosine (default {ADOPT})")
    ap.add_argument("--claim", action="store_true", help="skip users another process has claimed (shared out dir)")
    ap.add_argument("--tag", help="summary_<tag>.json instead of summary.json")
    ap.add_argument("--adds-select", help="JSON file naming the Adds to process per user (E2c); default: every Add")
    a = ap.parse_args(argv)
    if a.adds_select:
        global ADDS_SELECT
        ADDS_SELECT = select_adds(a.adds_select)
    out = Path(a.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    users = [u.strip() for u in a.users.split(",") if u.strip()]
    db = TypeDB()
    setup_db(db, a.db, recreate=not a.keep_db)
    from tam.models import Embedder
    emb = Embedder()
    extractor = Extractor() if not a.replay_from else None
    budget = Budget(a.max_calls if not a.replay_from else 0)
    results: dict = {}
    errors: dict = {}

    def claim(u) -> bool:
        """--claim: several processes share one user list (and one database, --keep-db); a user is done by the first
        process that creates its claim file."""
        if not a.claim:
            return True
        d = out / u.replace(":", "_")
        d.mkdir(parents=True, exist_ok=True)
        try:
            os.close(os.open(d / ".claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return True
        except FileExistsError:
            return False

    def work(u):
        try:
            if not claim(u):
                return
            results[u] = run_user(u, a, out, extractor, budget, db, emb, a.replay_from)
            if a.claim:
                (out / u.replace(":", "_") / ".done").touch()
        except Exception as e:  # noqa: BLE001
            import traceback
            errors[u] = traceback.format_exc()
            print(f"{u}: FAILED {e!r}\n{errors[u]}", flush=True)
            if a.claim:                                    # a failed user can be claimed again by a rerun
                (out / u.replace(":", "_") / ".claim").unlink(missing_ok=True)

    pending = list(users)
    running: list[threading.Thread] = []
    while pending or any(t.is_alive() for t in running):
        running = [t for t in running if t.is_alive()]
        while pending and len(running) < a.threads:
            t = threading.Thread(target=work, args=(pending.pop(0),))
            t.start()
            running.append(t)
        time.sleep(0.5)
    summary = {"users": results, "errors": errors, "db": a.db, "ablate": a.ablate, "replay_from": a.replay_from,
               "model": config.CHAT_MODEL, "prompt": "v5", "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / (f"summary_{a.tag}.json" if a.tag else "summary.json")).write_text(json.dumps(summary, indent=1))
    print(json.dumps({u: {k: v for k, v in r.items() if not k.startswith(("act_",))} for u, r in results.items()},
                     indent=1))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
