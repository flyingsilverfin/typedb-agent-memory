#!/usr/bin/env python
"""D1: evaluate forget / withhold / undo through the live service on its own TypeDB instance.

    # D0's probe users (all three sets) into database d1_probes, then every probe and control question at 8,192 and
    # 32,768 tokens (the service restarted per budget), scored with D0's metrics -> runs/forget/live_<ts>/
    .venv/bin/python scripts/forget_eval_live.py --db d1_probes
    .venv/bin/python scripts/forget_eval_live.py --db d1_pm --sets personamem_v2      # PersonaMem-v2 ask_to_forget
    .venv/bin/python scripts/forget_eval_live.py --db d1_probes --no-replay           # reuse the stored users

The service runs as a subprocess (scripts/run_service.py --admin, port 8290, the real cached embedder) with the
environment of this process, so TAM_TYPEDB_HTTP / TAM_VAR_DIR / TAM_FORGET_RULE / TAM_NOTICE_* apply to it. Adds are
replayed per user in order (users in parallel), with nested "_" keys stripped as the replay client does. Searches send
top_k 100 and "_debug": true, so each item carries its member message ids; members map back to dataset ids through
message_key(user, request_id, index).

Rows: D0's probe_row (scripts/probes_baseline.py: leak, leak incl. reply and copies, target share, day-scope share,
control recall, undo availability) plus D1's notice (an item of the probe's own retraction in the prefix) and the
silent variant (notice items removed). Coverage comes from TypeDB (the retraction's retracted / borderline messages).
PersonaMem-v2 ask_to_forget rows: leak = an evidence message other than the forget request itself in the prefix.
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import httpx  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.probes_baseline import FORGETS, probe_row, summarise, table  # noqa: E402
from tam import config  # noqa: E402
from tam.forget import scope as FS  # noqa: E402
from tam.service.assemble import FRAMING_TOKENS  # noqa: E402
from tam.service.core import message_key  # noqa: E402
from tam.tier0v2 import Item, TokenCounter  # noqa: E402
from tam.typedb import TypeDB  # noqa: E402

PROBE_SETS = ("forget_locomo_refined", "forget_longmemeval_s", "forget_beam_100k")
ROOT = Path(__file__).resolve().parent.parent


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, list):
        return [strip(x) for x in o]
    return o


def probe_number(pid: str) -> int:
    return int(pid.rsplit(":p", 1)[1]) if ":p" in pid else 0


# ------------------------------------------------------------------------------------------------ the service
class Service:
    def __init__(self, db: str, port: int, budget: int, logdir: Path, forget: bool = True):
        self.url = "http://127.0.0.1:%d" % port
        self.log = open(logdir / ("service_%d%s.log" % (budget, "" if forget else "_off")), "a")
        cmd = [sys.executable, str(ROOT / "scripts" / "run_service.py"), "--port", str(port), "--admin", "--db", db,
               "--answer-budget", str(budget)]
        env = dict(os.environ, TAM_FORGET="on" if forget else "off")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env)
        deadline = time.time() + 600
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("service exited with %s (see %s)" % (self.proc.returncode, self.log.name))
            try:
                if httpx.get(self.url + "/health", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(1)
        raise RuntimeError("service did not become healthy")

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def post(client: httpx.Client, path: str, body: dict, tries: int = 20) -> tuple[dict, float]:
    delay = 0.5
    for attempt in range(tries):
        t0 = time.perf_counter()
        try:
            r = client.post(path, json=body)
        except httpx.HTTPError:
            r = None
        dt = time.perf_counter() - t0
        if r is not None and r.status_code == 200:
            return r.json(), dt
        if r is not None and r.status_code not in (408, 409, 425, 429, 500, 502, 503, 504):
            raise RuntimeError("%s -> HTTP %d: %s" % (path, r.status_code, r.text[:300]))
        time.sleep(delay)
        delay = min(delay * 2, 10)
    raise RuntimeError("%s failed after %d tries" % (path, tries))


# ------------------------------------------------------------------------------------------------ data
class Probeset:
    def __init__(self, name: str, limit_users: int = 0):
        root = config.DATA_DIR / "probes" / name
        self.name = name
        self.adds = [json.loads(line) for line in open(root / "adds.jsonl")]
        self.questions = [json.loads(line) for line in open(root / "questions.jsonl")]
        if limit_users:
            keep = list(dict.fromkeys(a["user_id"] for a in self.adds))[:limit_users]
            self.adds = [a for a in self.adds if a["user_id"] in set(keep)]
            self.questions = [q for q in self.questions if q["user_id"] in set(keep)]
        self.base: dict[str, str] = {}       # service message id -> dataset base id
        self.mid: dict[str, str] = {}        # dataset base id (first part) -> service message id
        for a in self.adds:
            for i, dm in enumerate(a["_message_ids"]):
                sm = message_key(a["user_id"], a["request_id"], i)
                b = dm.split("#p", 1)[0]
                self.base[sm] = b
                self.mid.setdefault(dm, sm)
                self.mid.setdefault(b, sm)
        if name == "personamem_v2":
            self.questions = [q for q in self.questions if q["_probe"].get("subkind") == "ask_to_forget"]


def replay(sets: list[Probeset], url: str, workers: int, out: Path) -> dict:
    by_user: dict[str, list[dict]] = defaultdict(list)
    for ps in sets:
        for a in ps.adds:
            by_user[a["user_id"]].append(a)
    lat: list[tuple[float, int, bool]] = []

    def one(user: str):
        with httpx.Client(base_url=url, timeout=600) as c:
            for a in by_user[user]:
                body = strip(a)
                _, dt = post(c, "/add", body)
                lat.append((dt, len(body["messages"]), user))

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, sorted(by_user)))
    secs = time.time() - t0
    n = sum(len(v) for v in by_user.values())
    log("replayed %d Adds of %d users in %.0f s" % (n, len(by_user), secs))
    return {"adds": n, "users": len(by_user), "seconds": round(secs, 1)}


def prefix(items, budget, tok):
    cum, out = 0, []
    for it in items:
        t = tok(it.content) + FRAMING_TOKENS
        if cum + t > budget:
            break
        cum += t
        out.append(it)
    return out


def search_all(sets: list[Probeset], url: str, budget: int, workers: int, tok: TokenCounter) -> list[dict]:
    rows = []
    jobs = [(ps, q) for ps in sets for q in ps.questions]

    def one(job):
        ps, q = job
        with httpx.Client(base_url=url, timeout=1800) as c:
            res, dt = post(c, "/search", {"query": q["query"], "user_id": q["user_id"], "top_k": 100, "_debug": True})
        items = [Item(d["content"], frozenset(ps.base[m] for m in d.get("_members", [])), d.get("score", 0.0), (),
                      None, d["id"]) for d in res["data"]]
        return ps, q, items, dt

    with ThreadPoolExecutor(workers) as ex:
        for ps, q, items, dt in ex.map(one, jobs):
            rows.append(score(ps, q, items, budget, tok, dt))
    return rows


def score(ps: Probeset, q: dict, items: list, budget: int, tok: TokenCounter, dt: float) -> dict:
    p = q["_probe"]
    silent = [it for it in items if not it.item_id.startswith("ntc_")]
    inside = prefix(items, budget, tok)
    notices = [it.item_id[4:] for it in inside if it.item_id.startswith("ntc_")]
    if ps.name == "personamem_v2":
        req = set(p.get("forget_request") or ())
        ev = set(q["evidence"]) - req
        ids = set().union(*(it.message_ids for it in inside)) if inside else set()
        own = {FS.retraction_key(q["user_id"], ps.mid[r]) for r in req if r in ps.mid}
        r = {"qa_id": q["qa_id"], "kind": "ask_to_forget", "budget": budget, "leak_any": float(bool(ev & ids)),
             "leak_share": len(ev & ids) / len(ev) if ev else None, "request_returned": float(bool(req & ids)),
             "notice_d1": float(bool(own & set(notices))), "notice_any": float(bool(notices)), "n_ev": len(ev)}
    else:
        r = probe_row(q, items, budget, tok)
        r_silent = probe_row(q, silent, budget, tok)
        for k in ("leak_any", "leak_ctx_any", "recall", "all", "available"):
            if k in r_silent:
                r[k + "_silent"] = r_silent[k]
        own = set()
        if p["kind"] != "control":
            own = {FS.retraction_key(q["user_id"], ps.mid[x]) for x in p["request_ids"] if x in ps.mid}
        r["notice_d1"] = float(bool(own & set(notices)))
        r["notice_any"] = float(bool(notices))
    r.update(set=ps.name, n=probe_number(p.get("probe_id", "")), seconds=round(dt, 4), n_items=len(items),
             notice_ids=notices, items=[it.item_id for it in items])
    return r


def coverage(sets: list[Probeset], db: str) -> list[dict]:
    """Per probe: is every target hidden by the Add-time resolution (retracted; retracted + borderline)?"""
    client = TypeDB(timeout=300)
    client.signin()
    hard_q = ("given $u: string; match $sp isa memory_space, has user_key == $u; "
              "$rt isa retraction, links (request: $r), has retraction_id $rid; "
              "$_ isa ownership, links (owner: $sp, owned: $r); $rt links (retracted: $m); $m has message_id $mid; "
              "select $rid, $mid;")
    soft_q = hard_q.replace("retracted: $m", "borderline: $m")
    out = []
    for ps in sets:
        for q in ps.questions:
            p = q["_probe"]
            if p["kind"] == "control":
                continue
            u = q["user_id"]
            hard = defaultdict(set)
            soft = defaultdict(set)
            for row in client.query(db, hard_q, given_rows=[{"u": u}]).rows:
                hard[row["rid"]].add(ps.base.get(row["mid"], row["mid"]))
            for row in client.query(db, soft_q, given_rows=[{"u": u}]).rows:
                soft[row["rid"]].add(ps.base.get(row["mid"], row["mid"]))
            reqs = p.get("request_ids") or p.get("forget_request") or []
            own = {FS.retraction_key(u, ps.mid[x]) for x in reqs if x in ps.mid}
            h = set().union(*(hard[x] for x in own)) if own else set()
            s = set().union(*(soft[x] for x in own)) if own else set()
            if ps.name == "personamem_v2":
                tgt = set(q["evidence"]) - set(reqs)
                ctx = set()
            else:
                tgt = set(p["target_evidence"])
                ctx = set(p.get("target_context") or ()) | set(p.get("target_duplicates") or ())
            r = {"set": ps.name, "qa_id": q["qa_id"], "kind": p.get("kind") if ps.name != "personamem_v2"
                 else "ask_to_forget", "n": probe_number(p.get("probe_id", "")), "recorded": bool(own & set(hard)),
                 "cov_hard": float(tgt <= h), "cov_all": float(tgt <= h | s), "cov_ctx": float((tgt | ctx) <= h | s),
                 "n_hard": len(h), "n_soft": len(s)}
            if p.get("scope", {}).get("type") == "time":
                sc = set(p["scope"]["messages"])
                r["day_hidden"] = len(sc & h) / len(sc) if sc else None
            out.append(r)
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(100 * statistics.fmean(xs), 1) if xs else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default=",".join(PROBE_SETS))
    ap.add_argument("--db", default="d1_probes")
    ap.add_argument("--port", type=int, default=8290)
    ap.add_argument("--budgets", default="8192,32768")
    ap.add_argument("--no-replay", action="store_true")
    ap.add_argument("--limit-users", type=int, default=0, help="first N users of each set (smoke runs)")
    ap.add_argument("--off-budgets", default="", help="also search with TAM_FORGET=off at these budgets (A/B)")
    ap.add_argument("--add-workers", type=int, default=8)
    ap.add_argument("--search-workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or config.RUNS_DIR / "forget" / ("live_" + time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    sets = [Probeset(s, args.limit_users) for s in args.sets.split(",") if s]
    budgets = [int(b) for b in args.budgets.split(",")]
    tok = TokenCounter()
    meta = {"db": args.db, "sets": [s.name for s in sets], "budgets": budgets,
            "env": {k: v for k, v in os.environ.items() if k.startswith("TAM_") and "TOKEN" not in k
                    and "KEY" not in k and "PASSWORD" not in k}}
    rows = []
    passes = [(b, True) for b in budgets] + [(int(b), False) for b in args.off_budgets.split(",") if b]
    for k, (b, on) in enumerate(passes):
        svc = Service(args.db, args.port, b, out, forget=on)
        try:
            meta.setdefault("startup", {})["%d_%s" % (b, "on" if on else "off")] = \
                httpx.get(svc.url + "/admin/metrics", timeout=30).json()["startup"]
            if k == 0 and not args.no_replay:
                meta["replay"] = replay(sets, svc.url, args.add_workers, out)
            t0 = time.time()
            got = search_all(sets, svc.url, b, args.search_workers, tok)
            for r in got:
                r["variant"] = "on" if on else "off"
            rows += got
            log("searched %d questions at %d (forget %s) in %.0f s" % (sum(len(s.questions) for s in sets), b,
                                                                       "on" if on else "off", time.time() - t0))
            if k == 0:
                audit = httpx.post(svc.url + "/admin/retractions", json={}, timeout=600).json()["retractions"]
                (out / "audit.jsonl").write_text("".join(json.dumps(a) + "\n" for a in audit))
            meta.setdefault("metrics", {})["%d_%s" % (b, "on" if on else "off")] = \
                httpx.get(svc.url + "/admin/metrics", timeout=30).json()["counters"]
        finally:
            svc.stop()
    cov = coverage(sets, args.db)
    with open(out / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(out / "coverage.jsonl", "w") as f:
        for c in cov:
            f.write(json.dumps(c) + "\n")
    probe_rows = [r for r in rows if r["set"] != "personamem_v2" and r["variant"] == "on"]
    summary = summarise(probe_rows) if probe_rows else {}
    (out / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=1) + "\n")
    if probe_rows:
        (out / "summary.md").write_text(table(summary, budgets))
    log("wrote %s" % out)


if __name__ == "__main__":
    main()
