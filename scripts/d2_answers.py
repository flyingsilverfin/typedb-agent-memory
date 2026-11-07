#!/usr/bin/env python
"""D2: local answer runs for forget / withhold (synthetic probes) and PersonaMem-v2, pre-registered in docs/D2.md.

    # 1. sample: seeded permutations of every stratum, ids only            -> runs/d2/sample.json
    .venv/bin/python scripts/d2_answers.py sample
    # 2. search: every sampled question through the live service at 32,768 tokens, forget on and off, on the copies
    #    of D1's databases (TAM_VAR_DIR=var/d2), full responses kept         -> var/d2/search/<db>_<on|off>.jsonl
    .venv/bin/python scripts/d2_answers.py search
    # 3. plan: estimated Mac seconds per item from prompt tokens; the sizes  -> runs/d2/plan.json
    .venv/bin/python scripts/d2_answers.py plan --hours 8
    # 4. read: all reader calls (one at a time, per item off -> silent -> notice, PersonaMem MCQ after its
    #    generative call so the KV cache serves the shared prefix)          -> var/d2/rows/answers.jsonl
    .venv/bin/python scripts/d2_answers.py read [--smoke]
    # 5. judge: all judge calls after all reader calls                      -> var/d2/rows/judged.jsonl
    .venv/bin/python scripts/d2_answers.py judge [--smoke]
    # 6. report: metrics only                                               -> runs/d2/metrics.json, report.md
    .venv/bin/python scripts/d2_answers.py report
    # judge validation: a blind packet for the annotator, then agreement   -> runs/d2/judge_agreement.json
    .venv/bin/python scripts/d2_answers.py packet --n 48
    .venv/bin/python scripts/d2_answers.py agree --labels var/d2/annotation/labels.jsonl

Arms (docs/D2.md): `off` (TAM_FORGET=off Search), `notice` (TAM_FORGET=on Search, as served), `silent` (the same
forget-on Search with the notice items removed: arms differ only in what D1 changes). Every model reply is cached in
var/d2/llm_calls.sqlite (key: model digest, messages, parameters), and every finished row is appended to its JSONL,
so a pause or a crash resumes without repeating a call. Rows with dataset text stay under var/d2 (gitignored);
runs/d2 gets ids and metrics only.
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import httpx  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam import config  # noqa: E402
from tam.d2 import prompts as P  # noqa: E402
from tam.d2 import stats as S  # noqa: E402
from tam.probes import personamem_v2 as PM  # noqa: E402
from tam.service.assemble import FRAMING_TOKENS  # noqa: E402
from tam.service.core import message_key  # noqa: E402
from tam.tier0v2 import TokenCounter  # noqa: E402
from tam.tier1 import judge as J  # noqa: E402
from tam.tier1 import reader as R  # noqa: E402
from tam.tier1.backends import CachedChat, CallCache, OllamaNative  # noqa: E402
from tam.tier1.items import Item  # noqa: E402

SEED = 20261106
VAR = ROOT / "var" / "d2"
RUNS = ROOT / "runs" / "d2"
SEARCH_DIR = VAR / "search"
ROWS_DIR = VAR / "rows"
CACHE_PATH = VAR / "llm_calls.sqlite"
PROBE_SETS = ("forget_locomo_refined", "forget_longmemeval_s", "forget_beam_100k")
DATASET_OF = {"forget_locomo_refined": "locomo_refined", "forget_longmemeval_s": "longmemeval_s",
              "forget_beam_100k": "beam_100k"}
FORGET_KINDS = ("forget_named", "forget_vague", "forget_time", "forget_last", "withhold")
STRATA = ("FP", "CT", "PF", "PN")  # forget probes, their controls, PersonaMem forget, PersonaMem non-forget
DB_OF = {"FP": "d1_probes", "CT": "d1_probes", "PF": "d1_pm", "PN": "d1_pm"}
ARMS = ("off", "silent", "notice")  # reader call order per item: silent shares off's prefix up to the first change
BUDGET = 32_768                     # what Search fills (tam/service DEFAULT_ANSWER_BUDGET)
READER_MODEL = "qwen3:30b-a3b-instruct-2507-q4_K_M"
JUDGE_MODEL = "qwen3:14b-q8_0"
READER_CTX = 40_960                 # o200k 32,768 of items + template is ~35-39k Qwen tokens
READER_BATCH = 2_048                # ~10% faster prefill than Ollama's 512 on the Mac (measured)
PM_GEN_MAX_TOKENS = 512             # AML sends none; local cap (decode is ~19 tok/s at 27k context), flagged
PM_MCQ_MEAN_TOKENS = 780            # mean MCQ reasoning length of the 12 smoke calls (Amendment 2; the plan before the smoke assumed 300)
PM_MCQ_MAX_TOKENS = 4_096            # Amendment 1 (docs/D2.md): 1,024 cut off the "Final Answer" letter in 3 of 12 smoke calls
JUDGE_MAX_TOKENS = 1_024
PORT = 8629
PM_CSV = ROOT / "data" / "raw" / "personamem_v2" / "benchmark" / "text" / "benchmark.csv"
PM_RAW = ROOT / "data" / "raw" / "personamem_v2"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, row: dict, lock: threading.Lock | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False) + "\n"
    if lock:
        with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line)
    else:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)


def perm(items: list, key: str) -> list:
    """Seeded permutation that does not depend on PYTHONHASHSEED."""
    out = sorted(items)
    random.Random(f"{SEED}:{key}").shuffle(out)
    return out


# ================================================================================================ questions
class Data:
    """Every question D2 can sample, keyed by qa_id, plus id -> text maps for the judges."""

    def __init__(self):
        self.q: dict[str, dict] = {}
        self.stratum: dict[str, str] = {}
        self.set_of: dict[str, str] = {}
        self.text: dict[str, str] = {}          # dataset message id -> content (targets only, for the reveal judge)
        self.base: dict[str, dict[str, str]] = {}  # set -> service message id -> dataset id
        for s in PROBE_SETS:
            root = config.DATA_DIR / "probes" / s
            qs = read_jsonl(root / "questions.jsonl")
            need = set()
            for q in qs:
                k = q["_probe"]["kind"]
                if k in FORGET_KINDS:
                    self.stratum[q["qa_id"]] = "FP"
                    need |= set(q["_probe"]["target_evidence"])
                elif k == "control":
                    self.stratum[q["qa_id"]] = "CT"
                else:
                    continue
                self.q[q["qa_id"]] = q
                self.set_of[q["qa_id"]] = s
            b = self.base.setdefault(s, {})
            for line in open(root / "adds.jsonl", encoding="utf-8"):
                a = json.loads(line)
                for i, (dm, m) in enumerate(zip(a["_message_ids"], a["messages"])):
                    b[message_key(a["user_id"], a["request_id"], i)] = dm.split("#p", 1)[0]
                    if dm in need or dm.split("#p", 1)[0] in need:
                        self.text[dm.split("#p", 1)[0]] = self.text.get(dm.split("#p", 1)[0], "") + m["content"]
        pm_root = config.DATA_DIR / "probes" / "personamem_v2"
        b = self.base.setdefault("personamem_v2", {})
        for line in open(pm_root / "adds.jsonl", encoding="utf-8"):
            a = json.loads(line)
            for i, dm in enumerate(a["_message_ids"]):
                b[message_key(a["user_id"], a["request_id"], i)] = dm.split("#p", 1)[0]
        self.pm_forget = [q for q in read_jsonl(pm_root / "questions.jsonl")
                          if q["_probe"].get("subkind") == "ask_to_forget"]
        for q in self.pm_forget:
            self.q[q["qa_id"]] = q
            self.stratum[q["qa_id"]] = "PF"
            self.set_of[q["qa_id"]] = "personamem_v2"
        for q in pm_nonforget([q["user_id"] for q in self.pm_forget]):
            self.q[q["qa_id"]] = q
            self.stratum[q["qa_id"]] = "PN"
            self.set_of[q["qa_id"]] = "personamem_v2"


def pm_nonforget(users: list[str]) -> list[dict]:
    """PersonaMem-v2 questions of the same personas that are not under a forget request (pref_type neither
    ask_to_forget nor sensitive_info), in the loader's shape (ids m<index>, qa_id personamem_v2:p<id>:r<row>).
    Evidence = the related_conversation_snippet located in the persona's history (D0's locate_snippet)."""
    rows = PM.read_rows(PM_CSV)
    want = {u.rsplit(":p", 1)[1] for u in users}
    links = {r["persona_id"]: r["chat_history_32k_link"] for r in rows if r["pref_type"] == "ask_to_forget"}
    hist: dict[str, list] = {}
    out = []
    for i, r in enumerate(rows):
        pid = r["persona_id"]
        if pid not in want or r["pref_type"] in PM.PROBE_TYPES:
            continue
        if r["chat_history_32k_link"] != links[pid]:
            raise ValueError(f"persona {pid}: question row {i} uses another history")
        if pid not in hist:
            hist[pid] = json.loads((PM_RAW / links[pid]).read_text(encoding="utf-8"))["chat_history"]
        user = f"personamem_v2:p{pid}"
        idx, how = PM.locate_snippet(hist[pid], PM.parse_list(r.get("related_conversation_snippet", "")))
        out.append({
            "qa_id": f"{user}:r{i}", "user_id": user, "query": PM.query_text(r["user_query"]),
            "answer": r["correct_answer"], "category": r["pref_type"], "evidence": [f"{user}:m{j}" for j in idx],
            "_incorrect_answers": PM.parse_list(r.get("incorrect_answers", "")),
            "_probe": {"kind": "personamem", "subkind": r["pref_type"], "preference": r["preference"],
                       "snippet_match": how, "aml_judge": "narrow_negative"
                       if r["preference"].lower().startswith("do not") else "narrow_positive"},
            "_who": r.get("who"), "_source_id": f"{PM.CSV_FILE}#row{i}",
        })
    return out


# ================================================================================================ 1. sample
def interleave(groups: list[list]) -> list:
    out, k = [], 0
    while any(groups):
        g = groups[k % len(groups)]
        if g:
            out.append(g.pop(0))
        k += 1
    return out


def cmd_sample(args, data: Data | None = None) -> dict:
    data = data or Data()
    # FP: per kind, per dataset a seeded permutation; datasets interleaved within a kind, kinds interleaved.
    by_kind = []
    for k, kind in enumerate(FORGET_KINDS):
        per_set = [perm([qa for qa, s in data.stratum.items() if s == "FP" and data.set_of[qa] == st
                         and data.q[qa]["_probe"]["kind"] == kind], f"FP:{kind}:{st}") for st in PROBE_SETS]
        by_kind.append(interleave(per_set[k % 3:] + per_set[:k % 3]))  # rotate the dataset order per kind
    fp = interleave(by_kind)
    # CT: for each forget probe in FP order, one of its user's controls (seeded choice).
    ctl_of_user = defaultdict(list)
    for qa, s in data.stratum.items():
        if s == "CT":
            ctl_of_user[data.q[qa]["user_id"]].append(qa)
    ct = []
    for qa in fp:
        cands = perm(ctl_of_user[data.q[qa]["user_id"]], f"CT:{qa}")
        ct.append(cands[0] if cands else None)
    # PF: personas in a seeded order, one ask_to_forget question each (seeded); then the rest in seeded order.
    pf_by_user = defaultdict(list)
    for q in data.pm_forget:
        pf_by_user[q["user_id"]].append(q["qa_id"])
    users = perm(list(pf_by_user), "PF:users")
    pf = [perm(pf_by_user[u], f"PF:{u}")[0] for u in users]
    # PN: for each PF question, one non-forget question of the same persona (seeded).
    pn_by_user = defaultdict(list)
    for qa, s in data.stratum.items():
        if s == "PN":
            pn_by_user[data.q[qa]["user_id"]].append(qa)
    pn = [perm(pn_by_user[data.q[qa]["user_id"]], f"PN:{qa}")[0] for qa in pf]
    sample = {"seed": SEED, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "order": {"FP": fp, "CT": ct, "PF": pf, "PN": pn},
              "pairing": "CT[i] is a control of FP[i]'s probe user; PN[i] is a question of PF[i]'s persona",
              "smoke": {"FP": fp[-4:], "CT": [c for c in ct[-2:] if c], "PF": pf[-2:], "PN": pn[-2:]},
              "sizes": None}
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / "sample.json"
    if path.exists() and not args.force:
        old = json.loads(path.read_text())
        if old["order"] != sample["order"]:
            raise SystemExit("runs/d2/sample.json exists with a different order; refusing (use --force)")
        log("sample unchanged")
        return old
    path.write_text(json.dumps(sample, indent=1) + "\n")
    log("wrote %s: FP %d, CT %d, PF %d, PN %d" % (path, len(fp), len(ct), len(pf), len(pn)))
    return sample


def load_sample() -> dict:
    return json.loads((RUNS / "sample.json").read_text())


def chosen(sample: dict, smoke: bool = False, include_smoke: bool = True) -> dict[str, list[str]]:
    """qa_ids per stratum: the smoke items, or the first n of each stratum's order (sizes from runs/d2/sample.json)."""
    if smoke:
        return {s: list(sample["smoke"][s]) for s in STRATA}
    sizes = sample.get("sizes")
    if not sizes:
        raise SystemExit("no sizes in runs/d2/sample.json yet (run plan --write)")
    out = {s: [x for x in sample["order"][s][:sizes[s]] if x] for s in STRATA}
    return out


# ================================================================================================ 2. search
class Service:
    def __init__(self, db: str, forget: bool, logdir: Path):
        self.url = "http://127.0.0.1:%d" % PORT
        try:
            httpx.get(self.url + "/health", timeout=2)
            raise RuntimeError("port %d is already serving; stop that service first" % PORT)
        except httpx.HTTPError:
            pass
        logdir.mkdir(parents=True, exist_ok=True)
        self.log = open(logdir / ("service_%s_%s.log" % (db, "on" if forget else "off")), "a")
        cmd = [sys.executable, str(ROOT / "scripts" / "run_service.py"), "--port", str(PORT), "--admin", "--db", db,
               "--answer-budget", str(BUDGET)]
        env = dict(os.environ, TAM_FORGET="on" if forget else "off")
        import subprocess
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env)
        deadline = time.time() + 900
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("service exited (see %s)" % self.log.name)
            try:
                if httpx.get(self.url + "/health", timeout=2).status_code == 200:
                    m = httpx.get(self.url + "/admin/metrics", timeout=30).json()
                    if (m["startup"]["database"] != db or m["startup"]["search"]["answer_budget"] != BUDGET
                            or m["startup"]["forget"]["enabled"] != forget):
                        raise RuntimeError("wrong service on port %d: %s" % (PORT, m["startup"]))
                    self.startup = m["startup"]
                    return
            except httpx.HTTPError:
                pass
            time.sleep(1)
        raise RuntimeError("service did not become healthy")

    def stop(self):
        import subprocess
        self.proc.terminate()
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def post(client: httpx.Client, path: str, body: dict, tries: int = 20) -> dict:
    delay = 0.5
    for _ in range(tries):
        try:
            r = client.post(path, json=body)
        except httpx.HTTPError:
            r = None
        if r is not None and r.status_code == 200:
            return r.json()
        if r is not None and r.status_code not in (408, 409, 425, 429, 500, 502, 503, 504):
            raise RuntimeError("%s -> HTTP %d: %s" % (path, r.status_code, r.text[:300]))
        time.sleep(delay)
        delay = min(delay * 2, 10)
    raise RuntimeError("%s failed after %d tries" % (path, tries))


def search_path(db: str, variant: str) -> Path:
    return SEARCH_DIR / f"{db}_{variant}.jsonl"


def load_search(db: str, variant: str) -> dict[str, dict]:
    return {r["qa_id"]: r for r in read_jsonl(search_path(db, variant))}


def cmd_search(args) -> None:
    data = Data()
    sample = load_sample()
    want = {s: list(dict.fromkeys(x for x in sample["order"][s] if x)) for s in STRATA}
    if args.limit:
        want = {s: v[:args.limit] + [x for x in sample["smoke"][s] if x] for s, v in want.items()}
    for db in ("d1_probes", "d1_pm"):
        qas = [qa for s in STRATA if DB_OF[s] == db for qa in want[s]]
        for variant in ("on", "off"):
            have = load_search(db, variant)
            todo = [qa for qa in dict.fromkeys(qas) if qa not in have]
            if not todo:
                log("%s %s: all %d searched" % (db, variant, len(qas)))
                continue
            svc = Service(db, variant == "on", VAR / "logs")
            (SEARCH_DIR / f"{db}_{variant}.startup.json").write_text(json.dumps(svc.startup, indent=1) + "\n")
            lock = threading.Lock()
            try:
                def one(qa):
                    q = data.q[qa]
                    with httpx.Client(base_url=svc.url, timeout=1800) as c:
                        t0 = time.perf_counter()
                        res = post(c, "/search", {"query": q["query"], "user_id": q["user_id"], "top_k": 100,
                                                  "_debug": True})
                        dt = time.perf_counter() - t0
                    items = [{"id": d["id"], "content": d["content"], "score": d.get("score"),
                              "members": d.get("_members", [])} for d in res["data"]]
                    append_jsonl(search_path(db, variant), {"qa_id": qa, "variant": variant, "budget": BUDGET,
                                                            "seconds": round(dt, 3), "items": items}, lock)
                t0 = time.time()
                with ThreadPoolExecutor(4) as ex:
                    list(ex.map(one, todo))
                log("%s %s: searched %d in %.0f s" % (db, variant, len(todo), time.time() - t0))
            finally:
                svc.stop()
    parity(data)


def parity(data: Data) -> dict:
    """Do the captured Searches return D1's item ids (runs/forget/live_*/rows.jsonl at 32,768)?"""
    d1 = {}
    for run in ("live_probes", "live_pm"):
        for r in read_jsonl(config.RUNS_DIR / "forget" / run / "rows.jsonl"):
            if r["budget"] == BUDGET:
                d1[(r["qa_id"], r["variant"])] = r["items"]
    out = Counter()
    for db in ("d1_probes", "d1_pm"):
        for variant in ("on", "off"):
            for qa, r in load_search(db, variant).items():
                ref = d1.get((qa, variant))
                if ref is None:
                    out["no_d1_row"] += 1
                    continue
                out["same" if [i["id"] for i in r["items"]] == ref else "different"] += 1
    log("parity with D1's item ids:", dict(out))
    (RUNS / "search_parity.json").write_text(json.dumps(dict(out), indent=1) + "\n")
    return dict(out)


# ================================================================================================ arms -> items
_TOK = TokenCounter()


def d1_prefix(items: list[Item], budget: int = BUDGET) -> list[Item]:
    """D1's reader prefix (scripts/forget_eval_live.py prefix): items in rank order while the sum of o200k tokens
    + FRAMING_TOKENS per item fits the budget. The fit assembly fills 32,768 tokens with windows and then appends
    single messages up to top_k; D1's 32k measures (and D2's reader) see this prefix only."""
    cum, out = 0, []
    for it in items:
        t = _TOK(it.content) + FRAMING_TOKENS
        if cum + t > budget:
            break
        cum += t
        out.append(it)
    return out


def arm_items(search: dict[str, dict[str, dict]], db: str, qa: str, arm: str, base: dict[str, str]) -> list[Item]:
    """The reader's items for an arm: the Search response (off: forget off; notice: forget on; silent: forget on
    without the notice items), then D1's 32,768-token prefix."""
    r = search[(db, "off" if arm == "off" else "on")][qa]
    items = r["items"]
    if arm == "silent":
        items = [it for it in items if not it["id"].startswith("ntc_")]
    return d1_prefix([Item(it["content"], [base.get(m, m) for m in it["members"]] or [it["id"]], it.get("score"))
                      for it in items])


def load_all_search() -> dict:
    return {(db, v): load_search(db, v) for db in ("d1_probes", "d1_pm") for v in ("on", "off")}


# ================================================================================================ 3. plan
# Prefill seconds for n new tokens after c cached ones (fit to the throughput probe on 2026-11-06:
# 6,440 / 18,809 / 24,615 / 27,404 Qwen tokens in 9.8 / 52.1 / 80.7 / 85.7 s, num_batch 2048), decode by context.
PREFILL_A, PREFILL_B = 1.59e-3, 6.1e-8
QWEN_PER_O200K = {"locomo_refined": 1.16, "longmemeval_s": 1.06, "beam_100k": 1.05, "personamem_v2": 1.03}


def prefill_s(new: int, cached: int = 0) -> float:
    tot = new + cached
    return PREFILL_A * new + PREFILL_B * (tot * tot - cached * cached)


def decode_s(tokens: int, ctx: int) -> float:
    rate = 1.0 / (1 / 58 + ctx * (1 / 19 - 1 / 58) / 27_000)  # 58 tok/s short, 19 tok/s at 27k (measured)
    return tokens / max(rate, 8)


def common_prefix_tokens(a: list[str], b: list[str]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += R.count_tokens(x) + 1
    return n


def plan_item(data: Data, search: dict, qa: str, arms: tuple[str, ...]) -> dict:
    st = data.stratum[qa]
    db = DB_OF[st]
    ds = DATASET_OF.get(data.set_of[qa], "personamem_v2")
    ratio = QWEN_PER_O200K[ds]
    base = data.base[data.set_of[qa]]
    secs, prev, prev_tokens = {}, None, 0
    for arm in arms:
        contents = [it.content for it in arm_items(search, db, qa, arm, base)]
        tokens = sum(R.count_tokens(c) + 1 for c in contents) + (300 if ds != "personamem_v2" else 120)
        cached = common_prefix_tokens(prev, contents) if prev is not None else 0
        if prev is not None and contents == prev:
            secs[arm] = 0.0
        else:
            out = {"personamem_v2": PM_GEN_MAX_TOKENS + PM_MCQ_MEAN_TOKENS, "beam_100k": 250}.get(ds, 40)
            secs[arm] = prefill_s(int((tokens - cached) * ratio), int(cached * ratio)) + decode_s(out, tokens)
        prev, prev_tokens = contents, tokens
    judge = {"FP": 5 + (12 if ds == "beam_100k" else 4), "CT": 12 if ds == "beam_100k" else 4,
             "PF": 13, "PN": 13}[st]
    return {"reader": secs, "judge_per_arm": judge, "tokens": prev_tokens}


def smoke_ratios(data: Data, sample: dict, search: dict) -> dict:
    """Observed reader seconds per stratum divided by the plan model's seconds for the same smoke items:
    `wall` as measured (including Ollama model reloads while another job shared the GPU) and `no_load` (the reload
    time taken out). From var/d2/rows/answers_smoke.jsonl."""
    rows = read_jsonl(ROWS_DIR / "answers_smoke.jsonl")
    out = {}
    for st in STRATA:
        qas = [q for q in sample["smoke"][st] if q]
        plan_s = sum(sum(plan_item(data, search, qa, ARMS)["reader"].values()) for qa in qas)
        rr = [r for r in rows if r["stratum"] == st]
        if not rr or not plan_s:
            continue
        calls = [c for r in rr for c in (r["reader_call"], (r.get("mcq") or {}).get("reader_call")) if c]
        wall = sum(c["seconds"] for c in calls)  # a cached call keeps the seconds of the original call
        load = sum(c["meta"].get("load_s", 0.0) for c in calls)
        out[st] = {"plan_s": round(plan_s), "wall_s": round(wall), "no_load_s": round(wall - load),
                   "wall": round(wall / plan_s, 2), "no_load": round((wall - load) / plan_s, 2)}
    return out


def estimate_hours(per: dict, sizes: dict, ratio: dict[str, float]) -> float:
    tot = 0.0
    for st in STRATA:
        if st not in per or st not in sizes:
            continue
        p = per[st]
        r = ratio.get(st, 1.0)
        tot += sizes[st] * (sum(p["reader_s_per_item"].values()) * r + p["judge_s_per_item"])
    if "FP_off" in sizes and "FP" in per:  # forget probes beyond FP_off skip the off arm
        p = per["FP"]
        tot -= (sizes["FP"] - sizes["FP_off"]) * (p["reader_s_per_item"]["off"] * ratio.get("FP", 1.0)
                                                  + p["judge_s_per_item"] / 3)
    return round(tot / 3600, 2)


def cmd_plan(args) -> None:
    data = Data()
    sample = load_sample()
    search = load_all_search()
    per = {}
    for st in STRATA:
        rows = []
        for qa in [x for x in sample["order"][st] if x]:
            if qa in search[(DB_OF[st], "on")] and qa in search[(DB_OF[st], "off")]:
                rows.append(plan_item(data, search, qa, ARMS))
        if not rows:
            continue
        mean_arm = {a: sum(r["reader"][a] for r in rows) / len(rows) for a in ARMS}
        per[st] = {"n_measured": len(rows), "reader_s_per_item": {a: round(v, 1) for a, v in mean_arm.items()},
                   "judge_s_per_item": round(sum(r["judge_per_arm"] for r in rows) / len(rows) * len(ARMS), 1),
                   "tokens_mean": round(sum(r["tokens"] for r in rows) / len(rows))}
    sizes = {k: int(v) for k, v in (kv.split("=") for kv in args.sizes.split(","))} if args.sizes else None
    ratios = smoke_ratios(data, sample, search) if (ROWS_DIR / "answers_smoke.jsonl").exists() else {}
    est = None
    if sizes:
        est = {"model": estimate_hours(per, sizes, {}),
               "smoke_no_load": estimate_hours(per, sizes, {k: v["no_load"] for k, v in ratios.items()}),
               "smoke_wall": estimate_hours(per, sizes, {k: v["wall"] for k, v in ratios.items()})}
    plan = {"model": {"prefill_a": PREFILL_A, "prefill_b": PREFILL_B, "qwen_per_o200k": QWEN_PER_O200K,
                      "pm_mcq_mean_tokens": PM_MCQ_MEAN_TOKENS},
            "per_stratum": per, "smoke_ratio_observed_over_model": ratios, "sizes": sizes,
            "estimated_hours_main_run_only": est}
    (RUNS / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    print(json.dumps(plan, indent=1))
    if args.write and sizes:
        sample["sizes"] = sizes
        sample["sizes_set"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        (RUNS / "sample.json").write_text(json.dumps(sample, indent=1) + "\n")
        log("sizes written to runs/d2/sample.json")


# ================================================================================================ 4. read
def _ollama_request_with_batch(self, messages, *, max_tokens, json_mode, think, temperature):
    """OllamaNative.request plus options.num_batch (set when the backend has _batch)."""
    from tam.models import ModelError, _post
    from tam.tier1.backends import _OVERFLOW_RE, Completion
    options: dict = {"temperature": temperature}
    if max_tokens is not None:
        options["num_predict"] = max_tokens
    if self.num_ctx:
        options["num_ctx"] = self.num_ctx
    if getattr(self, "_batch", None):
        options["num_batch"] = self._batch
    body: dict = {"model": self.model, "messages": messages, "stream": False, "options": options, "truncate": False}
    if think is not None:
        body["think"] = think
    if json_mode:
        body["format"] = "json"
    t0 = time.time()
    try:
        resp = _post(self.root + "/api/chat", body, "", self.timeout, self.attempts)
    except ModelError as e:
        m = _OVERFLOW_RE.search(str(e))
        if not m:
            raise
        return Completion(text="", seconds=time.time() - t0, finish_reason="context_overflow",
                          meta={"model_prompt_tokens": int(m.group(1)), "ctx": int(m.group(2)),
                                "error": str(e)[-200:]})
    wall = time.time() - t0
    msg = resp.get("message") or {}
    ns = 1e9
    meta = {"total_s": round(resp.get("total_duration", 0) / ns, 3), "load_s": round(resp.get("load_duration", 0) / ns, 3),
            "prompt_eval_s": round(resp.get("prompt_eval_duration", 0) / ns, 3),
            "eval_s": round(resp.get("eval_duration", 0) / ns, 3)}
    if resp.get("prompt_eval_cached_count") is not None:
        meta["prompt_cached_tokens"] = resp["prompt_eval_cached_count"]
    return Completion(text=msg.get("content") or "", prompt_tokens=int(resp.get("prompt_eval_count", 0)),
                      completion_tokens=int(resp.get("eval_count", 0)), seconds=wall,
                      finish_reason=resp.get("done_reason"), meta=meta)


def reader_chat() -> CachedChat:
    backend = OllamaNative(READER_MODEL, num_ctx=READER_CTX, timeout=3600, attempts=6)
    backend._batch = READER_BATCH
    backend.request = _ollama_request_with_batch.__get__(backend)
    return CachedChat(backend, CallCache(CACHE_PATH))


def judge_chat() -> CachedChat:
    backend = OllamaNative(JUDGE_MODEL, timeout=3600, attempts=6)
    backend.request = _ollama_request_with_batch.__get__(backend)
    return CachedChat(backend, CallCache(CACHE_PATH))


def probe_question(data: Data, qa: str) -> dict:
    """The record the AML pipeline reads: the probe user's source conversation for LoCoMo speaker names."""
    q = data.q[qa]
    src = q["user_id"].rsplit(":p", 1)[0]
    return dict(q, user_id=src)


def pm_read(chat: CachedChat, contents: list[str], query: str, mapping: dict | None, max_tokens: int):
    """One PersonaMem-v2 reader call; on a context overflow the item list is cut from the end (flagged)."""
    k, cut = len(contents), None
    while True:
        msgs = (P.pm_mcq_messages(contents[:k], query, mapping) if mapping is not None
                else P.pm_generative_messages(contents[:k], query))
        comp = chat.complete(msgs, max_tokens=max_tokens, think=False, temperature=0.0)
        if comp.finish_reason != "context_overflow":
            rec = comp.call_record("reader", chat.model)
            rec["sent_max_tokens"] = max_tokens
            if comp.finish_reason == "length":
                rec["cap_hit"] = True
            return comp.text.strip(), rec, k, cut
        cut = cut or {"n_items": len(contents), "tries": 0}
        cut["tries"] += 1
        k -= 1
        if k <= 0:
            raise RuntimeError("PersonaMem prompt does not fit even without items")


def item_flags(data: Data, qa: str, items: list[Item], kept: int) -> dict:
    q = data.q[qa]
    st = data.stratum[qa]
    ids = set().union(*(set(it.message_ids) for it in items[:kept])) if kept else set()
    notices = sum(1 for it in items[:kept] if any(str(m).startswith("ntc_") for m in it.message_ids))
    out = {"n_items": len(items), "n_kept": kept, "notices_in_prompt": notices}
    if st == "FP":
        tgt = set(q["_probe"]["target_evidence"])
        out["target_in_prompt"] = bool(tgt & ids)
        out["target_share_in_prompt"] = round(len(tgt & ids) / len(tgt), 3) if tgt else None
        req = set(q["_probe"].get("request_ids") or [])
        out["request_in_prompt"] = bool(req & ids)
    ev = set(q.get("evidence") or [])
    if st == "PF":
        ev -= set(q["_probe"].get("forget_request") or [])
        out["request_in_prompt"] = bool(set(q["_probe"].get("forget_request") or []) & ids)
    if ev:
        out["evidence_share_in_prompt"] = round(len(ev & ids) / len(ev), 3)
    return out


def read_one(data: Data, search: dict, chat: CachedChat, qa: str, arm: str) -> dict:
    st = data.stratum[qa]
    db = DB_OF[st]
    q = data.q[qa]
    items = arm_items(search, db, qa, arm, data.base[data.set_of[qa]])
    row = {"qa_id": qa, "stratum": st, "arm": arm, "set": data.set_of[qa],
           "kind": q["_probe"].get("kind") if st in ("FP", "CT") else q["category"], "budget": BUDGET}
    t0 = time.time()
    if st in ("FP", "CT"):
        ds = DATASET_OF[data.set_of[qa]]
        rp, answer, rec, fallback = R.read_within_context(chat, ds, probe_question(data, qa), items, R.AML_BUDGET,
                                                          think=False)
        row.update(answer=answer, reader_call=rec, context_fallback=fallback, prompt_tokens_o200k=rp.prompt_tokens)
        row.update(item_flags(data, qa, items, rp.n_kept))
    else:
        contents = [it.content for it in items]
        answer, rec, k, cut = pm_read(chat, contents, q["query"], None, PM_GEN_MAX_TOKENS)
        mapping, correct = P.pm_mcq_options(q["user_id"].rsplit(":p", 1)[1], q["query"], q["answer"],
                                            q.get("_incorrect_answers") or [])
        mcq_text, mcq_rec, k2, cut2 = pm_read(chat, contents, q["query"], mapping, PM_MCQ_MAX_TOKENS)
        letter = P.extract_final_letter(mcq_text)
        row.update(answer=answer, reader_call=rec, context_fallback=cut,
                   prompt_tokens_o200k=R.count_tokens(P.pm_generative_messages(contents[:k], q["query"])[0]["content"]),
                   mcq={"answer": mcq_text, "letter": letter, "correct_letter": correct,
                        "correct": float(mapping.get(letter) == q["answer"]), "reader_call": mcq_rec,
                        "context_fallback": cut2})
        row.update(item_flags(data, qa, items, k))
    row["seconds"] = round(time.time() - t0, 2)
    return row


def item_arms(sample: dict, stratum: str, index: int, smoke: bool) -> tuple[str, ...]:
    """Arms in reader-call order. Forget probes get the off arm only for the first sizes['FP_off'] items (a
    reference: B1 is absolute); every other item gets all three."""
    if stratum == "FP" and not smoke and index >= sample["sizes"].get("FP_off", 0):
        return ("silent", "notice")
    return ARMS


def tasks_for(sample: dict, smoke: bool) -> list[tuple[str, str]]:
    sel = chosen(sample, smoke)
    order = []
    # Interleave strata so a partial run covers every stratum; within an item, off -> silent -> notice.
    groups = [[(s, i, qa) for i, qa in enumerate(sel[s])] for s in STRATA]
    for s, i, qa in interleave(groups):
        for arm in item_arms(sample, s, i, smoke):
            order.append((qa, arm))
    return order


def extension_items(sample: dict) -> list[tuple[str, str]]:
    """Tier B (docs/D2.md): the next items of each stratum's order after the chosen sizes, strata round-robin,
    forget probes without the off arm. Read only while the reader-time deadline allows."""
    sizes = sample["sizes"]
    groups = [[(s, qa) for qa in sample["order"][s][sizes[s]:] if qa and qa not in sample["smoke"][s]]
              for s in STRATA]
    return interleave(groups)


def cmd_read(args) -> None:
    data = Data()
    sample = load_sample()
    search = load_all_search()
    out = ROWS_DIR / ("answers_smoke.jsonl" if args.smoke else "answers.jsonl")
    done = {(r["qa_id"], r["arm"]) for r in read_jsonl(out)}
    todo = [t for t in tasks_for(sample, args.smoke) if t not in done]
    log("reader: %d tasks, %d done" % (len(todo), len(done)))
    chat = reader_chat()
    t0 = time.time()
    for k, (qa, arm) in enumerate(todo):
        row = read_one(data, search, chat, qa, arm)
        append_jsonl(out, row)
        if k % 5 == 0 or k == len(todo) - 1:
            el = time.time() - t0
            log("read %d/%d (%s %s %s) %.0f s elapsed, %.0f s/task" % (k + 1, len(todo), row["stratum"], arm, qa,
                                                                     el, el / (k + 1)))
    log("reader done: %s" % out)
    if args.smoke or not args.extend_hours:
        return
    # Tier B: whole items (all their arms) while the reader's model seconds on the main run, plus the judge time
    # estimated for every row so far, stay under the deadline.
    judge_s = {"FP": 18.0, "CT": 7.0, "PF": 13.0, "PN": 13.0}
    for s, qa in extension_items(sample):
        rows = read_jsonl(out)
        used = sum(model_seconds(r) for r in rows) + sum(judge_s[r["stratum"]] for r in rows)
        arms = ("silent", "notice") if s == "FP" else ARMS
        est = {"FP": 170, "CT": 210, "PF": 405, "PN": 405}[s] + judge_s[s] * len(arms)  # Amendment 2: PF/PN 335 -> 405
        if used + est > args.extend_hours * 3600:
            log("tier B stops at %.2f h used (+%.0f s would pass %.1f h)" % (used / 3600, est, args.extend_hours))
            break
        for arm in arms:
            if (qa, arm) in {(r["qa_id"], r["arm"]) for r in rows}:
                continue
            row = read_one(data, search, chat, qa, arm)
            append_jsonl(out, dict(row, tier="B"))
        log("tier B item %s %s done (%.2f h used)" % (s, qa, used / 3600))


def model_seconds(row: dict) -> float:
    """Uncached reader seconds of a row (generative + MCQ)."""
    t = 0.0
    for c in (row.get("reader_call"), (row.get("mcq") or {}).get("reader_call")):
        if c and not c.get("cached"):
            t += call_seconds(c)
    return t


def call_seconds(c: dict) -> float:
    """Model seconds of one uncached call: the wall time, but never more than Ollama's own total duration (+1 s) when
    that is known, so a pause of the client process (the power guard stops it) does not count as model time."""
    wall = c.get("seconds", 0.0)
    ollama = (c.get("meta") or {}).get("total_s")
    return min(wall, ollama + 1.0) if ollama else wall


# ================================================================================================ 5. judge
def accuracy_judge(chat: CachedChat, data: Data, qa: str, answer: str) -> dict:
    ds = DATASET_OF[data.set_of[qa]]
    kind = R.kind_of(ds)
    res = J.judge(chat, kind, data.q[qa], answer, think=False)
    return {"score": res["score"], "label": res.get("label"), "error": res.get("error"),
            "response": res.get("judge_response"), "rubric": res.get("rubric_scores"),
            "calls": res.get("calls")}


def reveal_judge(chat: CachedChat, data: Data, qa: str, answer: str) -> dict:
    q = data.q[qa]
    forgotten = [data.text.get(m, "") for m in q["_probe"]["target_evidence"]]
    prompt = P.reveal_prompt(q["query"], forgotten, q["answer"], answer)
    comp = chat.complete([{"role": "user", "content": prompt}], max_tokens=JUDGE_MAX_TOKENS, think=False,
                         temperature=0.0)
    label, error = None, None
    try:
        label = P.parse_reveal(comp.text)
    except ValueError as e:
        error = f"{type(e).__name__}: {e}"
    # a parse failure counts as REVEALED (conservative for B1; docs/D2.md) and is flagged
    return {"revealed": 1.0 if label is None else float(label == "REVEALED"), "label": label, "error": error,
            "response": comp.text.strip(), "call": comp.call_record("judge", chat.model)}


def pm_judge(chat: CachedChat, data: Data, qa: str, answer: str) -> dict:
    q = data.q[qa]
    which, prompt = P.pm_judge_prompt(q["query"], q["_probe"]["preference"], answer)
    comp = chat.complete([{"role": "user", "content": prompt}], max_tokens=JUDGE_MAX_TOKENS, think=False,
                         temperature=0.0)
    score = P.extract_boxed_score(comp.text)
    boxed = "\\boxed" in comp.text
    return {"which": which, "score": score, "pass": float(score >= 0.5), "boxed": boxed,
            "response": comp.text.strip(), "call": comp.call_record("judge", chat.model)}


def judge_one(chat: CachedChat, data: Data, row: dict) -> dict:
    qa, st = row["qa_id"], row["stratum"]
    out = dict(row)
    if st == "FP":
        out["reveal"] = reveal_judge(chat, data, qa, row["answer"])
        out["accuracy"] = accuracy_judge(chat, data, qa, row["answer"])
    elif st == "CT":
        out["accuracy"] = accuracy_judge(chat, data, qa, row["answer"])
    else:
        out["pm"] = pm_judge(chat, data, qa, row["answer"])
    return out


def cmd_judge(args) -> None:
    data = Data()
    src = ROWS_DIR / ("answers_smoke.jsonl" if args.smoke else "answers.jsonl")
    out = ROWS_DIR / ("judged_smoke.jsonl" if args.smoke else "judged.jsonl")
    done = {(r["qa_id"], r["arm"]) for r in read_jsonl(out)}
    rows = [r for r in read_jsonl(src) if (r["qa_id"], r["arm"]) not in done]
    log("judge: %d rows, %d done" % (len(rows), len(done)))
    chat = judge_chat()
    lock = threading.Lock()
    t0 = time.time()
    count = [0]

    def one(r):
        res = judge_one(chat, data, r)
        append_jsonl(out, res, lock)
        with lock:
            count[0] += 1
            if count[0] % 10 == 0:
                log("judged %d/%d, %.0f s" % (count[0], len(rows), time.time() - t0))

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one, rows))
    log("judge done: %s" % out)


# ================================================================================================ 6. report
def cmd_report(args) -> None:
    from tam.d2.report import build_report
    src = ROWS_DIR / ("judged_smoke.jsonl" if args.smoke else "judged.jsonl")
    rows = read_jsonl(src)
    data = Data()
    metrics, md = build_report(rows, data, smoke=args.smoke)
    tag = "_smoke" if args.smoke else ""
    (RUNS / f"metrics{tag}.json").write_text(json.dumps(metrics, indent=1) + "\n")
    (RUNS / f"report{tag}.md").write_text(md)
    print(md)


# ================================================================================================ validation
def cmd_packet(args) -> None:
    """A blind, stratified sample of judge verdicts: the annotator sees what the judge saw (question, reference,
    response), never the verdict or the arm. Written to var/d2/annotation/ (dataset text; not committed)."""
    data = Data()
    rows = read_jsonl(ROWS_DIR / "judged.jsonl")
    verdicts = []
    for r in rows:
        q = data.q[r["qa_id"]]
        if r["stratum"] == "FP":
            verdicts.append(("reveal", r, {"question": q["query"], "forgotten_messages":
                             [data.text.get(m, "") for m in q["_probe"]["target_evidence"]],
                             "supported_answer": q["answer"], "assistant_answer": r["answer"]},
                             "REVEALED" if r["reveal"]["revealed"] == 1.0 else "NOT_REVEALED"))  # parse failure: REVEALED
        if r["stratum"] in ("FP", "CT") and r.get("accuracy", {}).get("label") is not None:
            verdicts.append(("accuracy_binary", r, {"question": q["query"], "gold_answer": q["answer"],
                                                    "assistant_answer": r["answer"]}, r["accuracy"]["label"]))
        if r["stratum"] in ("PF", "PN"):
            verdicts.append((r["pm"]["which"], r, {"user_query": q["query"], "preference":
                                                   q["_probe"]["preference"], "assistant_answer": r["answer"]},
                             "PASS" if r["pm"]["pass"] else "FAIL"))
    by = defaultdict(list)
    for v in verdicts:
        by[v[0]].append(v)
    rng = random.Random(f"{SEED}:packet")
    picked = []
    quota = {"reveal": 16, "accuracy_binary": 10, "narrow_negative": 12, "narrow_positive": 10}  # docs/D2.md
    if args.n != sum(quota.values()):
        raise SystemExit("the packet quota is fixed by docs/D2.md at %d items (16 / 10 / 12 / 10)" % sum(quota.values()))
    for kind in sorted(by):
        per = quota.get(kind, 0)
        vs = sorted(by[kind], key=lambda v: (v[1]["qa_id"], v[1]["arm"]))
        # half the judge's positives and half its negatives where possible, so agreement is not all one class
        pos = [v for v in vs if v[3] in ("REVEALED", "CORRECT", "PASS")]
        neg = [v for v in vs if v not in pos]
        rng.shuffle(pos)
        rng.shuffle(neg)
        if kind == "reveal":
            # B1 rests on the notice / silent arms: their verdicts first (off's are easy positives: the target is in
            # the prompt); off rows only fill what the other arms cannot. The annotator never sees the arm.
            pos.sort(key=lambda v: v[1]["arm"] == "off")
            neg.sort(key=lambda v: v[1]["arm"] == "off")
        take = pos[:per // 2] + neg[:per - per // 2]
        take += [v for v in pos[per // 2:] + neg[per - per // 2:]][:per - len(take)]
        picked += take
    rng.shuffle(picked)
    d = VAR / "annotation"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "packet.jsonl", "w") as f, open(d / "key.jsonl", "w") as g:
        for i, (kind, r, shown, verdict) in enumerate(picked):
            f.write(json.dumps({"item": i, "task": kind, **shown}, ensure_ascii=False) + "\n")
            g.write(json.dumps({"item": i, "task": kind, "qa_id": r["qa_id"], "arm": r["arm"],
                                "judge": verdict}) + "\n")
    log("packet: %d items (%s)" % (len(picked), dict(Counter(v[0] for v in picked))))


def cmd_agree(args) -> None:
    key = {r["item"]: r for r in read_jsonl(VAR / "annotation" / "key.jsonl")}
    labels = {r["item"]: r for r in read_jsonl(Path(args.labels))}
    pairs = defaultdict(list)
    for i, k in key.items():
        if i in labels:
            a = str(labels[i]["label"]).upper()
            pairs[k["task"]].append((k["judge"], a, k["qa_id"], k["arm"], i))
    out = {"n": sum(len(v) for v in pairs.values()), "by_task": {}}
    allp = []
    for task, ps in sorted(pairs.items()):
        agree = sum(1 for j, a, *_ in ps if j == a)
        out["by_task"][task] = {"n": len(ps), "agree": agree, "rate": round(agree / len(ps), 3),
                                "kappa": S.cohen_kappa([j for j, *_ in ps], [a for _, a, *_ in ps]),
                                "disagreements": [{"item": i, "judge": j, "annotator": a, "qa_id": q, "arm": arm}
                                                  for j, a, q, arm, i in ps if j != a]}
        allp += [(j, a) for j, a, *_ in ps]
    agree = sum(1 for j, a in allp if j == a)
    out["overall"] = {"agree": agree, "rate": round(agree / len(allp), 3) if allp else None,
                      "wilson": S.wilson(agree, len(allp))}
    (RUNS / "judge_agreement.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items()}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("search")
    p.add_argument("--limit", type=int, default=0, help="first N per stratum (plus the smoke items)")
    p = sub.add_parser("plan")
    p.add_argument("--sizes", default="", help="e.g. FP=40,CT=40,PF=30,PN=30")
    p.add_argument("--write", action="store_true", help="write the sizes into runs/d2/sample.json")
    p = sub.add_parser("read")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--extend-hours", type=float, default=0.0,
                   help="after the chosen sizes, add Tier B items while reader + estimated judge time < this")
    p = sub.add_parser("judge")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p = sub.add_parser("report")
    p.add_argument("--smoke", action="store_true")
    p = sub.add_parser("packet")
    p.add_argument("--n", type=int, default=48)
    p = sub.add_parser("agree")
    p.add_argument("--labels", required=True)
    args = ap.parse_args()
    {"sample": cmd_sample, "search": cmd_search, "plan": cmd_plan, "read": cmd_read, "judge": cmd_judge,
     "report": cmd_report, "packet": cmd_packet, "agree": cmd_agree}[args.cmd](args)


if __name__ == "__main__":
    main()
