"""Stage 3 P2: the typed layer with AML's real model (gpt-4o-mini) for extraction and reading, at AML's budget.

Run with the OpenAI key in the environment only (never printed, logged or written anywhere):

    TAM_OPENAI_API_KEY="$(cat var/secrets/openai_api_key)" .venv/bin/python scripts/typed_p2.py pilot
    TAM_OPENAI_API_KEY="$(cat var/secrets/openai_api_key)" nohup .venv/bin/python scripts/typed_p2.py extract \
        > runs/typed/p2/extract.log 2>&1 &
    .venv/bin/python scripts/typed_p2.py status        # spend and progress, no calls

Steps (each resumable: replies are cached per Add, so a rerun continues where the last one stopped):

pilot     prompt v4 (v3 + tags) on gpt-4o-mini over 2 BEAM 100K users (conv-1, conv-3), validity and cost per Add.
extract   the same over all 20 BEAM 100K users and the LongMemEval-S users (the 78 knowledge-update users and the
          seeded no-harm sample), 8 users in flight, the embedder ("same thing?" check) at 2 requests in flight.
          Adds without a user message get no call (as B1). Stops before P2's spend passes the step limit.

Paid calls go through tam.models._post, so tam.spend logs every one (tag p2-extract) and refuses calls past
TAM_SPEND_CAP_USD; on top, this script refuses to start a step whose estimate would take P2 past its own budget.
"""
from __future__ import annotations

import os

if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":   # the arm code's BM25 order (Stage 2)
    import sys as _sys
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(_sys.executable, [_sys.executable] + _sys.argv)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam import config, spend  # noqa: E402

OUT = ROOT / "runs/typed/p2"
STORES = OUT / "stores"
P2_BUDGET_USD = 20.0
LME_NOHARM_SEED = 0
PILOT_USERS = ("beam_100k:conv-1", "beam_100k:conv-3")
# Prices of gpt-4o-mini, USD per 1M tokens (tam/spend.py); the Batch API halves them.
P_IN, P_CACHED, P_OUT = spend.PRICES["gpt-4o-mini"]


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg, flush=True)


def p2_spent() -> dict:
    """P2's spend so far by tag, from the shared log (tags starting with p2-)."""
    out: dict = {}
    if spend.LOG.exists():
        for line in open(spend.LOG):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            t = r.get("tag") or ""
            if t.startswith("p2"):
                out[t] = out.get(t, 0.0) + float(r.get("usd", 0.0))
    out["total"] = sum(v for k, v in out.items())
    return out


def questions(ds: str) -> list[dict]:
    return [json.loads(l) for l in open(config.DATA_DIR / "prepared" / ds / "questions.jsonl", encoding="utf-8")]


def beam_users() -> list[str]:
    seen = []
    for q in questions("beam_100k"):
        if q["user_id"] not in seen:
            seen.append(q["user_id"])
    return seen


def lme_ku_users() -> list[str]:
    return [q["user_id"] for q in questions("longmemeval_s") if q["category"] == "knowledge-update"]


def lme_noharm_qids(n: int) -> list[str]:
    """A seeded sample of n LongMemEval-S questions that are not knowledge-update ones (the no-harm set), in
    dataset order. The draw is a fixed shuffle, so a smaller n is a prefix of a larger one's draw."""
    other = [q["qa_id"] for q in questions("longmemeval_s") if q["category"] != "knowledge-update"]
    rng = random.Random(LME_NOHARM_SEED)
    order = other[:]
    rng.shuffle(order)
    pick = set(order[:n])
    return [q for q in other if q in pick]


# ------------------------------------------------------------------------------------------------ extraction
class SemEmbedder:
    """The cached local embedder with at most `n` requests in flight to Ollama (shared with other jobs)."""

    def __init__(self, n: int = 2):
        from tam.models import Embedder
        self.inner = Embedder()
        self.sem = threading.Semaphore(n)
        self.model = self.inner.model

    def embed(self, texts, progress=False):
        with self.sem:
            return self.inner.embed(texts, progress)

    def embed_queries(self, qs):
        with self.sem:
            return self.inner.embed_queries(qs)


class LimitedChat:
    """gpt-4o-mini behind a running cost tally: refuses a call once P2's spend (as at the start of the step, plus
    this process's calls at full input price) reaches `limit_usd`. tam.spend still logs and caps every call."""

    def __init__(self, chat, limit_usd: float):
        self.chat_model = chat
        self.model = chat.model
        self.limit = limit_usd
        self.start = p2_spent()["total"]
        self.used = 0.0
        self.lock = threading.Lock()

    def chat(self, *a, **kw):
        with self.lock:
            if self.start + self.used >= self.limit:
                raise spend.SpendCapReached(f"P2 step limit ${self.limit:.2f} reached "
                                            f"(start ${self.start:.2f} + this step ${self.used:.2f})")
        res = self.chat_model.chat(*a, **kw)
        with self.lock:
            self.used += (res.prompt_tokens * P_IN + res.completion_tokens * P_OUT) / 1e6
        return res


def adds_to_call(u: str) -> int:
    from scripts.typed_sample import load_adds
    return sum(1 for a in load_adds(u) if any(m.get("role") != "assistant" for m in a["messages"]))


def extraction_done(u: str) -> bool:
    from scripts.typed_sample import load_adds
    d = STORES / u.replace(":", "_")
    p = d / "extractions.jsonl"
    if not p.exists() or not (d / "store.json").exists():
        return False
    done = {r["add_index"] for r in (json.loads(l) for l in p.read_text().splitlines() if l.strip())
            if not r.get("error")}
    return len(done) >= len(load_adds(u))


def run_extraction(users: list[str], limit_usd: float, threads: int = 8) -> None:
    from scripts.typed_sample import CONFIGS, Budget, run_user
    from tam.typed.extract import Extractor, openai_chat
    os.environ["TAM_SPEND_TAG"] = "p2-extract"
    cfg = CONFIGS["v4"]
    chat = LimitedChat(openai_chat(), limit_usd)
    extractor = Extractor(chat=chat, prompt="v4", user_only=cfg["user_only"], keep_changes=cfg["keep_changes"])
    emb = SemEmbedder(2)
    STORES.mkdir(parents=True, exist_ok=True)
    todo = [u for u in users if not extraction_done(u)]
    log(f"extract: {len(todo)} of {len(users)} users to do, step limit ${limit_usd:.2f}, "
        f"P2 spent ${chat.start:.4f}")
    results, errors = {}, {}

    def work(u):
        try:
            results[u] = run_user(u, STORES, extractor, Budget(10_000), None, cfg, emb, skip_no_user=True)
        except Exception as e:  # noqa: BLE001 - one user's failure must not stop the others; rerun resumes
            errors[u] = repr(e)
            log(f"extract: {u} stopped: {e!r}")

    running: list[threading.Thread] = []
    for u in todo:
        while len([t for t in running if t.is_alive()]) >= threads:
            time.sleep(0.5)
        t = threading.Thread(target=work, args=(u,), daemon=True)
        t.start()
        running.append(t)
    for t in running:
        t.join()
    log(f"extract: finished {len(results)} users, {len(errors)} stopped; this step ${chat.used:.4f} "
        f"(at full input price); P2 spent ${p2_spent()['total']:.4f}")
    if errors:
        (OUT / "extract_errors.json").write_text(json.dumps(errors, indent=1))


def extraction_stats(users: list[str]) -> dict:
    """Calls, tokens, cost estimate, failures and tag statistics over the users' extraction logs."""
    rows, stores = [], {}
    for u in users:
        d = STORES / u.replace(":", "_")
        p = d / "extractions.jsonl"
        if p.exists():
            for l in p.read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    r["user"] = u
                    rows.append(r)
        if (d / "store.json").exists():
            stores[u] = json.loads((d / "store.json").read_text())
    calls = [r for r in rows if "prompt_tokens" in r]
    out = {"users": len(users), "users_with_store": len(stores), "calls": len(calls),
           "skipped_no_user": sum(1 for r in rows if r.get("skipped")),
           "errors": sum(1 for r in rows if r.get("error"))}
    if calls:
        pt = [r["prompt_tokens"] for r in calls]
        ct = [r["completion_tokens"] for r in calls]
        out.update(prompt_mean=round(statistics.fmean(pt)), completion_mean=round(statistics.fmean(ct)),
                   seconds_median=round(statistics.median(r["seconds"] for r in calls), 1),
                   usd_full_price=round((sum(pt) * P_IN + sum(ct) * P_OUT) / 1e6, 4),
                   usd_per_call_full_price=round((statistics.fmean(pt) * P_IN + statistics.fmean(ct) * P_OUT) / 1e6, 6),
                   at_cap=sum(1 for c in ct if c >= 3000))
        bad = 0
        for r in calls:
            try:
                json.loads(r["raw"])
            except (ValueError, TypeError):
                bad += 1
        out["invalid_json"] = bad
    mems = [m for s in stores.values() for m in s["memories"]]
    if mems:
        nt = [len(m.get("tags") or []) for m in mems]
        out.update(memories=len(mems), current=sum(1 for m in mems if m.get("current")),
                   tags_mean=round(statistics.fmean(nt), 2), tags_none=nt.count(0),
                   tags_hist={k: nt.count(k) for k in sorted(set(nt))},
                   variants_opened=sum(1 for m in mems if "#" in m["key"]))
    return out


# ------------------------------------------------------------------------------------------------ items
BUDGET = 117_760                      # AML's reader budget (o200k tokens)
ITEMS = OUT / "items"
DUMPS = {"beam_100k": ROOT / "runs/arms/t1items/items/A2_fitw0_beam_100k.jsonl",
         "longmemeval_s": ROOT / "runs/arms/longmemeval_s_full/items/A2_fitw0_longmemeval_s.jsonl"}
ARMS = ("A2fitw0", "A2fitw0v3c", "A2fitw0v4t", "A2fitw0v4t1")   # v4t1: exploratory, after the results
MAX_NOHARM = 100                      # items are built for the whole draw; --noharm picks its prefix


def write_items(path, items_by_qa: dict, arm: str, dataset: str) -> None:
    """tam.tier1.items.write_items with ASCII escapes: load_items splits the file with str.splitlines, which also
    breaks at U+2028, U+0085 and similar characters that LongMemEval texts contain and json.dumps leaves raw."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"qa_id": k, "arm": arm, "dataset": dataset,
                                        "items": [i.as_dict() for i in v]}, ensure_ascii=True) + "\n"
                            for k, v in items_by_qa.items()), encoding="utf-8")


def selected_qids(ds: str, n_noharm: int) -> list[str]:
    if ds == "beam_100k":
        return [q["qa_id"] for q in questions(ds)]
    want = {q["qa_id"] for q in questions(ds) if q["category"] == "knowledge-update"} | set(lme_noharm_qids(n_noharm))
    return [q["qa_id"] for q in questions(ds) if q["qa_id"] in want]


def load_prepared_users(ds: str, users: set):
    """tam.arms.data.load for a subset of users (the arms index each user on its own, so the items are the same;
    checked by rebuilding dumped questions)."""
    from tam.arms.data import build
    root = config.DATA_DIR / "prepared" / ds

    def adds():
        with open(root / "adds.jsonl") as f:
            for line in f:
                a = json.loads(line)
                if a["user_id"] in users:
                    yield a
    data = build(ds, adds(), [], None)
    data.questions = [q for q in questions(ds) if q["user_id"] in users]
    data.manifest = json.loads((root / "manifest.json").read_text())
    return data


def step_items() -> None:
    from tam.tier1.items import Item, normalise_items
    for ds in ("beam_100k", "longmemeval_s"):
        path = ITEMS / f"A2fitw0_{ds}.jsonl"
        if path.exists():
            log(f"items: {path.name} exists")
            continue
        want = selected_qids(ds, MAX_NOHARM)
        wset = set(want)
        dumped = {}
        with open(DUMPS[ds], encoding="utf-8") as f:
            for line in f:
                head = line[:200]
                if not any(q in head for q in wset) and ds != "beam_100k":
                    continue
                rec = json.loads(line)
                if rec["qa_id"] in wset:
                    dumped[rec["qa_id"]] = normalise_items(rec)
        qs = {q["qa_id"]: q for q in questions(ds)}
        missing = [qs[k] for k in want if k not in dumped]
        check = [qs[k] for k in want if k in dumped][::17][:10]
        log(f"items {ds}: {len(dumped)} from the Stage 2 dump at {BUDGET}, {len(missing)} to build, "
            f"{len(check)} rebuilt as a check")
        from tam.arms.backbone import A2Arm, BackboneIndex, parse_variant
        from tam.arms.embed import GuardedEmbedder
        from tam.models import Embedder
        from tam.tier0v2 import FRAMING_TOKENS, TokenCounter
        users = {q["user_id"] for q in missing + check}
        data = load_prepared_users(ds, users)
        emb = GuardedEmbedder(Embedder(), max_uncached=200)
        vecs = emb.embed([m.content for m in data.msgs])
        qtexts = list(dict.fromkeys(q["query"] for q in missing + check))
        qvecs = dict(zip(qtexts, emb.embed_queries(qtexts)))
        ix = BackboneIndex(data, vecs, lambda t: qvecs[t], tmp_dir=OUT / "tmp", recall_n=200, bm25_n=200)
        try:
            arm = A2Arm(ix, **parse_variant("fitw0"), tok=TokenCounter(), framing=FRAMING_TOKENS)
            built = {q["qa_id"]: arm.search(q["user_id"], q["query"], None, top_k=100, budget=BUDGET)
                     for q in missing + check}
        finally:
            ix.close()
        same = sum(1 for q in check
                   if [i.content for i in built[q["qa_id"]]] == [i.content for i in dumped[q["qa_id"]]])
        log(f"items {ds}: rebuilt {same} of {len(check)} dumped questions identically")
        if same != len(check):
            raise SystemExit(f"items {ds}: the rebuilt arm differs from the Stage 2 dump; not mixing them")
        out = {}
        for k in want:
            its = dumped.get(k)
            if its is None:
                its = [Item(i.content, sorted(i.message_ids), i.score) for i in built[k]]
            out[k] = its
        write_items(path, out, "A2fitw0", ds)
        log(f"items {ds}: wrote {len(out)} questions to {path}")


# ------------------------------------------------------------------------------------------------ lines
def v4t_settings() -> dict:
    r = json.loads((OUT / "pairs" / "results.json").read_text())
    return {"variant": r["v4t"]["variant"], "floor": r["v4t"]["floor"], "k": r["v4t"]["k"]}


def step_lines(datasets=("beam_100k", "longmemeval_s"), n_noharm: int = MAX_NOHARM) -> None:
    from scripts.typed_smoke import positions
    from tam.models import Embedder
    from tam.tier1.items import load_items
    from tam.typed.render import StoreView, is_ordering, prepend, tag_group_lines, timeline_lines
    from tam.typed.tagged import Neighbourhood
    cfg = v4t_settings()
    log(f"lines: v4t settings {cfg} (from the odd BEAM users)")
    emb = Embedder()
    for ds in datasets:
        if all((ITEMS / f"{arm}_{ds}.jsonl").exists() for arm in ARMS[1:3]):
            log(f"lines {ds}: exist")
            continue
        want = set(selected_qids(ds, n_noharm))
        base = {k: v for k, v in load_items(ITEMS / f"A2fitw0_{ds}.jsonl").items() if k in want}
        qs = [q for q in questions(ds) if q["qa_id"] in base]
        qvecs = dict(zip([q["qa_id"] for q in qs], emb.embed_queries([q["query"] for q in qs])))
        out = {arm: {} for arm in ARMS[1:3]}
        rows = []
        for u in dict.fromkeys(q["user_id"] for q in qs):
            sp = STORES / u.replace(":", "_") / "store.json"
            if not sp.exists() or not extraction_done(u):
                raise SystemExit(f"lines: no complete store for {u} (rerun extract)")
            dump = json.loads(sp.read_text())
            view = StoreView(dump)
            ms = [m for m in dump["memories"] if m["mid"] not in view.retracted]
            mv = emb.embed([m["text"] for m in ms])
            vecs = {m["mid"]: mv[i] for i, m in enumerate(ms)}
            text_vecs = {m["text"]: mv[i] for i, m in enumerate(ms)}
            nbh = Neighbourhood(dump, text_vecs, cfg["variant"])
            pos = positions(u)
            for q in (q for q in qs if q["user_id"] == u):
                order = "date" if is_ordering(q["query"]) else "score"
                l3 = timeline_lines(view, qvecs[q["qa_id"]], vecs, n=10, order=order, pos=pos)
                l4 = tag_group_lines(view, qvecs[q["qa_id"]], vecs, nbh, n=10, k=cfg["k"], floor=cfg["floor"],
                                     order=order, pos=pos)
                b = base[q["qa_id"]]
                out["A2fitw0v3c"][q["qa_id"]] = prepend(l3, b, budget=BUDGET, suppressed=view.suppressed())
                out["A2fitw0v4t"][q["qa_id"]] = prepend(l4, b, budget=BUDGET, suppressed=view.suppressed())
                rows.append({"qa_id": q["qa_id"], "order": order, "v3c": [l.content for l in l3],
                             "v4t": [l.content for l in l4], "base_items": len(b),
                             "v3c_items": len(out["A2fitw0v3c"][q["qa_id"]]),
                             "v4t_items": len(out["A2fitw0v4t"][q["qa_id"]])})
        for arm in ARMS[1:3]:
            write_items(ITEMS / f"{arm}_{ds}.jsonl", {k: out[arm][k] for k in base}, arm, ds)
        (OUT / f"lines_{ds}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        log(f"lines {ds}: wrote {len(rows)} questions")


def step_lines1(ds: str = "longmemeval_s", n_noharm: int = MAX_NOHARM) -> None:
    """Exploratory (decided after the pre-registered results): v4t's lines joined into ONE item, so they take one of
    AML's 100 item slots instead of ten (on LongMemEval-S the 100-item cap, not the budget, binds, and the ten
    lines pushed labelled evidence out of the list). Same lines, same budget rule."""
    from tam.tier1.items import load_items
    from tam.typed.render import Line, prepend
    want = set(selected_qids(ds, n_noharm))
    base = {k: v for k, v in load_items(ITEMS / f"A2fitw0_{ds}.jsonl").items() if k in want}
    rows = {json.loads(l)["qa_id"]: json.loads(l) for l in (OUT / f"lines_{ds}.jsonl").read_text().splitlines()}
    out = {}
    for k, its in base.items():
        ls = rows[k]["v4t"]
        head = [Line("group", 0.0, "\n".join(ls))] if ls else []
        out[k] = prepend(head, its, budget=BUDGET)
    write_items(ITEMS / f"A2fitw0v4t1_{ds}.jsonl", out, "A2fitw0v4t1", ds)
    log(f"lines1 {ds}: {len(out)} questions, items {statistics.fmean(len(v) for v in out.values()):.1f}")


# ------------------------------------------------------------------------------------------------ reader (Batch)
READER_MODEL = "gpt-4o-mini-2024-07-18"
READER_URL = "https://api.openai.com/v1"
BATCHES = OUT / "batches.jsonl"
BATCH_MAX_TOKENS = 9_000_000          # input tokens per batch file (under the enqueued-token limit)
BATCH_MAX_BYTES = 150_000_000
BATCH_DISCOUNT = 0.5                  # OpenAI Batch API: half the synchronous price


def reader_identity() -> dict:
    from tam.tier1.backends import OpenAICompat
    return OpenAICompat(READER_MODEL, READER_URL, api_key="").identity()


def reader_requests(ds: str, arm: str, qids: list[str]) -> list[dict]:
    """The exact reader calls Tier 1 makes for these questions (tam/tier1/reader.read_within_context ->
    CachedChat.complete -> OpenAICompat.request), with their call-cache keys."""
    from tam.tier1 import reader as R
    from tam.tier1.backends import CallCache
    from tam.tier1.items import load_items
    items = load_items(ITEMS / f"{arm}_{ds}.jsonl")
    qs = {q["qa_id"]: q for q in questions(ds)}
    ident = reader_identity()
    sent = R.aml_answer_max_tokens(ds) or R.SAFETY_MAX_TOKENS
    tok: dict = {}
    out = []
    for k in qids:
        rp = R.build_prompt(ds, qs[k], items[k], BUDGET, scope="prompt", top_k=100, tok_cache=tok)
        messages = [{"role": "user", "content": rp.prompt}]
        params = {"temperature": 0.0, "max_tokens": sent, "json_mode": False, "think": False}
        out.append({"key": CallCache.key(ident, messages, params), "qa_id": k, "arm": arm, "dataset": ds,
                    "prompt_tokens": rp.prompt_tokens, "params": params,
                    "body": {"model": READER_MODEL, "messages": messages, "temperature": 0.0, "max_tokens": sent}})
    return out


def _api_key() -> str:
    key = os.environ.get("TAM_OPENAI_API_KEY", "")
    if not key:
        raise SystemExit("TAM_OPENAI_API_KEY is not set")
    return key


def _http(method: str, path: str, body: bytes | None = None, ctype: str = "application/json",
          timeout: float = 600.0) -> bytes:
    import urllib.error
    import urllib.request
    for attempt in range(6):
        req = urllib.request.Request(READER_URL + path, data=body, method=method)
        req.add_header("Authorization", "Bearer " + _api_key())
        if body is not None:
            req.add_header("Content-Type", ctype)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")[:300]
            if e.code not in (408, 409, 429, 500, 502, 503, 504) or attempt == 5:
                raise RuntimeError(f"HTTP {e.code} {method} {path}: {text}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == 5:
                raise RuntimeError(f"cannot reach the API: {e!r}") from None
        time.sleep(min(60, 2 ** (attempt + 1)))
    raise AssertionError


def _upload(lines: list[str]) -> str:
    boundary = "----p2batch" + str(int(time.time() * 1000))
    data = "".join(lines).encode("utf-8")
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"p2.jsonl\"\r\n"
            f"Content-Type: application/jsonl\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
    return json.loads(_http("POST", "/files", body, f"multipart/form-data; boundary={boundary}", 1800))["id"]


def _record_batch_usage(model: str, usage: dict, batch_id: str) -> float:
    """One spend row per batch response, in tam.spend's format, at the Batch API price (half the sync price)."""
    import fcntl
    usd = spend.cost_of(model, usage) * BATCH_DISCOUNT
    row = {"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "url": READER_URL + "/batches",
           "model": model, "prompt_tokens": usage.get("prompt_tokens", 0),
           "completion_tokens": usage.get("completion_tokens", 0),
           "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
           "usd": round(usd, 6), "tag": "p2-read", "batch": batch_id}
    spend.LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(spend.LOG, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(row) + "\n")
    return usd


def _batches() -> list[dict]:
    out: dict = {}
    if BATCHES.exists():
        for l in BATCHES.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                out[r["id"]] = {**out.get(r["id"], {}), **r}
    return list(out.values())


def _note_batch(rec: dict) -> None:
    with open(BATCHES, "a") as f:
        f.write(json.dumps(rec) + "\n")


def batch_estimate(reqs: list[dict]) -> float:
    """Upper bound at the Batch price: every prompt token uncached (+8 per message for the chat framing) and every
    answer at its max_tokens."""
    return sum((r["prompt_tokens"] + 8) * P_IN + r["body"]["max_tokens"] * P_OUT for r in reqs) / 1e6 * BATCH_DISCOUNT


def ingest(b: dict, cache) -> int:
    """Download a finished batch's output into the Tier 1 call cache (as the synchronous reader would have stored
    it) and log its spend; failed requests are left for a later batch."""
    from tam.tier1.backends import Completion
    info = json.loads(_http("GET", f"/batches/{b['id']}"))
    keys = json.loads(Path(b["keys_file"]).read_text())
    n = usd = 0
    if info.get("output_file_id"):
        text = _http("GET", f"/files/{info['output_file_id']}/content", timeout=1800).decode("utf-8")
        for line in text.splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            resp = r.get("response") or {}
            if resp.get("status_code") != 200:
                continue
            body = resp["body"]
            usd += _record_batch_usage(body.get("model", READER_MODEL), body.get("usage") or {}, b["id"])
            choice = body["choices"][0]
            u = body.get("usage") or {}
            comp = Completion(text=(choice.get("message") or {}).get("content") or "",
                              prompt_tokens=int(u.get("prompt_tokens", 0)),
                              completion_tokens=int(u.get("completion_tokens", 0)), seconds=0.0,
                              finish_reason=choice.get("finish_reason"),
                              meta={"batch_id": b["id"], "model": body.get("model")})
            k = keys[r["custom_id"]]
            cache.put(k["key"], {"identity": reader_identity(), "params": k["params"]}, comp)
            n += 1
    _note_batch({"id": b["id"], "status": "ingested", "ingested": n, "usd": round(usd, 6),
                 "request_counts": info.get("request_counts"), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ")})
    for fid in (b.get("input_file_id"), info.get("output_file_id"), info.get("error_file_id")):
        if fid:
            try:
                _http("DELETE", f"/files/{fid}")
            except RuntimeError as e:
                log(f"read: could not delete file {fid}: {e}")
    return n


def step_read(plan: list[tuple[str, str]], n_noharm: int, reserve_usd: float, max_inflight: int = 2,
              limit_q: int | None = None) -> None:
    """Every reader call of the plan through the Batch API into the Tier 1 cache, then nothing is left for the
    synchronous reader. Resumable: batches.jsonl remembers submitted batches; cached calls are never resent."""
    from tam.tier1.backends import CallCache
    from tam.tier1.run import CACHE_PATH
    cache = CallCache(CACHE_PATH)
    os.environ["TAM_SPEND_TAG"] = "p2-read"
    (OUT / "batch_keys").mkdir(parents=True, exist_ok=True)
    reqs_by_arm = {}
    for ds, arm in plan:                      # built once: tokenising ~1,700 long prompts takes minutes
        reqs_by_arm[(ds, arm)] = reader_requests(ds, arm, selected_qids(ds, n_noharm)[:limit_q])
        log(f"read: {ds} {arm}: {len(reqs_by_arm[(ds, arm)])} reader calls, "
            f"{sum(r['prompt_tokens'] for r in reqs_by_arm[(ds, arm)])} prompt tokens")
    while True:
        # ingest finished batches
        live = [b for b in _batches() if b.get("status") not in ("ingested", "abandoned")]
        for b in live:
            info = json.loads(_http("GET", f"/batches/{b['id']}"))
            st = info.get("status")
            if st in ("completed", "expired", "cancelled", "failed"):
                n = ingest(b, cache)
                log(f"read: batch {b['id']} {st}: {n} answers cached, counts {info.get('request_counts')}")
            elif st != b.get("last_status"):
                _note_batch({"id": b["id"], "last_status": st})
                log(f"read: batch {b['id']} {st} {info.get('request_counts')}")
        live = [b for b in _batches() if b.get("status") not in ("ingested", "abandoned")]
        inflight_keys = set()
        for b in live:
            inflight_keys |= {v["key"] for v in json.loads(Path(b["keys_file"]).read_text()).values()}
        todo = []
        for ds, arm in plan:
            todo += [r for r in reqs_by_arm[(ds, arm)] if r["key"] not in inflight_keys and cache.get(r["key"]) is None]
        if not todo and not live:
            log("read: every reader call of the plan is cached")
            return
        if todo and len(live) < max_inflight:
            chunk, toks, size = [], 0, 0
            for r in todo:
                line = json.dumps({"custom_id": f"r{len(chunk)}", "method": "POST", "url": "/v1/chat/completions",
                                   "body": r["body"]}, ensure_ascii=False) + "\n"
                if chunk and (toks + r["prompt_tokens"] > BATCH_MAX_TOKENS or size + len(line) > BATCH_MAX_BYTES):
                    break
                chunk.append((r, line))
                toks += r["prompt_tokens"]
                size += len(line.encode("utf-8"))
            est = batch_estimate([r for r, _ in chunk])
            spent = p2_spent()["total"]
            pending = sum(b.get("estimate", 0.0) for b in live)
            spend.check(READER_MODEL)
            if spent + pending + est > P2_BUDGET_USD - reserve_usd or spend.total_usd() + pending + est > spend.cap_usd():
                raise SystemExit(f"read: next batch (${est:.2f}) would pass the budget: P2 spent ${spent:.2f}, "
                                 f"in flight ${pending:.2f}, P2 budget ${P2_BUDGET_USD} - reserve ${reserve_usd}")
            fid = _upload([l for _, l in chunk])
            info = json.loads(_http("POST", "/batches", json.dumps(
                {"input_file_id": fid, "endpoint": "/v1/chat/completions", "completion_window": "24h",
                 "metadata": {"project": "tam-p2-read"}}).encode()))
            kf = OUT / "batch_keys" / f"{info['id']}.json"
            kf.write_text(json.dumps({f"r{i}": {"key": r["key"], "params": r["params"], "qa_id": r["qa_id"],
                                                 "arm": r["arm"], "dataset": r["dataset"]}
                                      for i, (r, _) in enumerate(chunk)}))
            _note_batch({"id": info["id"], "input_file_id": fid, "keys_file": str(kf), "n": len(chunk),
                         "prompt_tokens": toks, "estimate": round(est, 4), "status": "submitted",
                         "arms": sorted({(r["dataset"], r["arm"]) for r, _ in chunk}),
                         "at": time.strftime("%Y-%m-%dT%H:%M:%SZ")})
            log(f"read: submitted {info['id']}: {len(chunk)} calls, {toks} prompt tokens, estimate ${est:.3f}; "
                f"P2 spent ${spent:.3f}")
            continue
        time.sleep(60)


# ------------------------------------------------------------------------------------------------ judge (local)
class CacheOnlyReader:
    """The reader's identity (gpt-4o-mini through OpenAICompat) without a network path: every reader call must be
    a cache hit filled by step_read, so the judge phase can never spend."""
    api = "openai"

    def __init__(self):
        self.model = READER_MODEL

    def identity(self) -> dict:
        return reader_identity()

    def request(self, *a, **kw):
        raise RuntimeError("reader call not in the cache (run the read step first)")


def step_judge(plan: list[tuple[str, str]], n_noharm: int, concurrency: int = 2, limit_q: int | None = None,
               out_name: str = "t1", wait: bool = False) -> None:
    from tam.tier1.backends import CachedChat, CallCache, make_backend
    from tam.tier1.items import load_items
    from tam.tier1.run import CACHE_PATH, RunSpec, Tier1Runner
    cache = CallCache(CACHE_PATH)
    inflight = threading.Semaphore(concurrency)
    reader = CachedChat(CacheOnlyReader(), cache, inflight)
    judge = CachedChat(make_backend("ollama", "qwen3:14b", config.MODEL_URL), cache, inflight)
    for ds, arm in plan:
        out = OUT / f"{out_name}_{ds}"
        runner = Tier1Runner(reader, judge, out, phased=True)
        spec = RunSpec(dataset=ds, arm=arm, budget=BUDGET, scope="prompt", eo_field="final_score",
                       reader_think=False, judge_think=False, concurrency=concurrency)
        want = set(selected_qids(ds, n_noharm)[:limit_q])
        qs = [q for q in questions(ds) if q["qa_id"] in want]
        if wait:
            keys = [r["key"] for r in reader_requests(ds, arm, [q["qa_id"] for q in qs])]
            while True:
                missing = sum(1 for k in keys if cache.get(k) is None)
                if not missing:
                    break
                log(f"judge: {ds} {arm} waits for {missing} reader answers")
                time.sleep(300)
        items = load_items(ITEMS / f"{arm}_{ds}.jsonl")
        log(f"judge: {ds} {arm}, {len(qs)} questions")
        s = runner.run(spec, qs, items, str(ITEMS / f"{arm}_{ds}.jsonl"))
        log(f"judge: {ds} {arm} score {s['overall']['score_0_100']} errors {s['errors']}")


def step_xcompare() -> dict:
    """Extraction quality, gpt-4o-mini (P2, prompt v4) against the local extractor (B1, qwen3-30b, prompt v3) on
    the same 20 BEAM 100K users: calls, statements kept, memories, links, issue counts, key reuse."""
    import re as _re
    from collections import Counter
    sides = {"p2_gpt4omini_v4": STORES, "b1_local_v3": ROOT / "runs/typed/b1/sample"}
    res = {}
    for name, d in sides.items():
        agg = Counter()
        iss = Counter()
        slots_per_user, mems_per_user = [], []
        tok_p, tok_c, n_calls = 0, 0, 0
        for u in beam_users():
            ud = d / u.replace(":", "_")
            dump = json.loads((ud / "store.json").read_text())
            mems = dump["memories"]
            acts = Counter(e["action"] for e in dump["log"])
            agg["memories"] += len(mems)
            agg["current"] += sum(1 for m in mems if m.get("current"))
            agg["supersessions"] += len(dump["supersessions"])
            agg["conflicts"] += len(dump["conflicts"])
            agg["extensions"] += len(dump.get("extensions", []))
            agg["restatements"] += acts.get("restate", 0) + acts.get("restate-history", 0)
            agg["variants_opened"] += sum(1 for m in mems if "#" in m["key"])
            agg["flagged"] += sum(1 for m in mems if m.get("flagged"))
            agg["events"] += sum(1 for m in mems if m["kind"] == "event")
            agg["preferences"] += sum(1 for m in mems if m["kind"] == "preference")
            agg["never_claims"] += sum(1 for m in mems if m["tense"] == "ever")
            agg["past"] += sum(1 for m in mems if m["tense"] == "past")
            agg["explicit_time"] += sum(1 for m in mems if (m.get("start") or {}).get("source") == "explicit")
            agg["user_subject_slots"] += sum(1 for m in mems if m["slot"].startswith("user|"))
            slots_per_user.append(len({m["slot"] for m in mems}))
            mems_per_user.append(len(mems))
            for l in (ud / "extractions.jsonl").read_text().splitlines():
                if not l.strip():
                    continue
                r = json.loads(l)
                if "prompt_tokens" in r:
                    n_calls += 1
                    tok_p += r["prompt_tokens"]
                    tok_c += r["completion_tokens"]
                    try:
                        agg["statements_raw"] += len(json.loads(r["raw"]).get("statements", []))
                    except (ValueError, TypeError, AttributeError):
                        agg["unparsed_replies"] += 1
            ip = ud / "issues.jsonl"
            if ip.exists():
                for l in ip.read_text().splitlines():
                    for x in json.loads(l)["issues"]:
                        x = _re.sub(r"^\d+: ", "", x)
                        k = ("request dropped" if x.startswith("request or question") else
                             "assistant-only, dropped" if x.startswith("only assistant evidence") else
                             "assistant evidence re-attached" if x.startswith("assistant evidence ->") else
                             "echo dropped" if x.startswith("echo of known key") else
                             "change kept (echo guard)" if x.startswith("known value but") else
                             "evidence by word overlap" if x.startswith("evidence by word overlap") else
                             "truncated reply" if x.startswith("truncated") else
                             "date without phrase dropped" if x.startswith("date without") else
                             "no valid evidence index" if x.startswith("no valid evidence") else "other")
                        iss[k] += 1
        res[name] = {"calls": n_calls, "prompt_mean": round(tok_p / max(n_calls, 1)),
                     "completion_mean": round(tok_c / max(n_calls, 1)),
                     "statements_raw_per_call": round(agg["statements_raw"] / max(n_calls, 1), 2),
                     **dict(agg), "slots_mean_per_user": round(statistics.fmean(slots_per_user), 1),
                     "memories_mean_per_user": round(statistics.fmean(mems_per_user), 1), "issues": dict(iss)}
    (OUT / "extract_compare.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------------------------------------ steps
def step_pilot() -> None:
    est = sum(adds_to_call(u) for u in PILOT_USERS) * (5500 * P_IN + 900 * P_OUT) / 1e6
    spent = p2_spent()["total"]
    log(f"pilot: {PILOT_USERS}, estimate ${est:.3f} at full input price; P2 spent ${spent:.4f}")
    if spent + est > P2_BUDGET_USD:
        raise SystemExit("pilot would pass the P2 budget")
    run_extraction(list(PILOT_USERS), limit_usd=spent + 2 * est + 0.05, threads=2)
    st = extraction_stats(list(PILOT_USERS))
    (OUT / "pilot_stats.json").write_text(json.dumps(st, indent=1))
    log("pilot: " + json.dumps(st))


def all_users(n_noharm: int) -> list[str]:
    lme_q = {q["qa_id"]: q for q in questions("longmemeval_s")}
    noharm = [lme_q[k]["user_id"] for k in lme_noharm_qids(n_noharm)]
    return beam_users() + lme_ku_users() + noharm


def step_extract(n_noharm: int, limit_usd: float) -> None:
    users = all_users(n_noharm)
    run_extraction(users, limit_usd=limit_usd, threads=8)
    st = {"beam_100k": extraction_stats(beam_users()), "lme_ku": extraction_stats(lme_ku_users()),
          "lme_noharm": extraction_stats(all_users(n_noharm)[20 + 78:])}
    (OUT / "extract_stats.json").write_text(json.dumps(st, indent=1))
    log("extract: " + json.dumps(st))


def step_status(n_noharm: int) -> None:
    print(json.dumps({"p2_spent": p2_spent(), "spend": spend.summary()}, indent=1))
    users = all_users(n_noharm)
    done = sum(1 for u in users if extraction_done(u))
    print(f"extraction: {done} of {len(users)} users complete")


# ------------------------------------------------------------------------------------------------ report
BEAM_GOV = ("knowledge_update", "contradiction", "temporal")


def _block(x: dict, y: dict, ids: list[str]) -> dict | None:
    import numpy as np
    from tam.tier1.compare import bootstrap_ci
    if not ids:
        return None
    sx = np.array([x[k]["score"] for k in ids], dtype=float)
    sy = np.array([y[k]["score"] for k in ids], dtype=float)
    d = sx - sy
    lo, hi = bootstrap_ci(d, 10_000, 0)
    return {"n": len(ids), "base": round(100 * sy.mean(), 2), "arm": round(100 * sx.mean(), 2),
            "diff": round(100 * d.mean(), 2), "ci95": [round(100 * lo, 2), round(100 * hi, 2)],
            "better": int((d > 0).sum()), "worse": int((d < 0).sum()), "same": int((d == 0).sum())}


def step_report(plan: list[tuple[str, str]], n_noharm: int) -> dict:
    from tam.tier1.compare import load_run
    runs = {}
    for ds, arm in plan:
        f = OUT / f"t1_{ds}" / f"{ds}_{arm}_{BUDGET}.jsonl"
        if f.exists():
            want = set(selected_qids(ds, n_noharm))
            runs[(ds, arm)] = {k: v for k, v in load_run(f).items() if k in want}
    qmeta = {q["qa_id"]: q for ds in ("beam_100k", "longmemeval_s") for q in questions(ds)}

    def target(k):
        q = qmeta[k]
        return q.get("governance") in BEAM_GOV if k.startswith("beam") else q["category"] == "knowledge-update"

    res: dict = {"budget": BUDGET, "reader": READER_MODEL, "judge": "qwen3:14b (Ollama, local)",
                 "n_noharm_lme": n_noharm, "arms": {}}
    for arm in ARMS[1:]:
        x_all, y_all, used = {}, {}, []
        for ds in ("beam_100k", "longmemeval_s"):
            if (ds, arm) in runs and (ds, "A2fitw0") in runs:
                x, y = runs[(ds, arm)], runs[(ds, "A2fitw0")]
                for k in set(x) & set(y):
                    x_all[k], y_all[k] = x[k], y[k]
                used.append(ds)
        if not used:
            continue
        common = sorted(x_all)
        r: dict = {"datasets": used, "n": len(common),
                   "errors": {"arm": sum(1 for k in common if x_all[k].get("error")),
                              "base": sum(1 for k in common if y_all[k].get("error"))}}
        r["target"] = _block(x_all, y_all, [k for k in common if target(k)])
        r["no_harm"] = _block(x_all, y_all, [k for k in common if not target(k)])
        r["all"] = _block(x_all, y_all, common)
        r["abstention"] = _block(x_all, y_all, [k for k in common if x_all[k].get("abstention")])
        for ds in used:
            ids = [k for k in common if k.startswith(ds)]
            d = {"all": _block(x_all, y_all, ids),
                 "target": _block(x_all, y_all, [k for k in ids if target(k)]),
                 "no_harm": _block(x_all, y_all, [k for k in ids if not target(k)]),
                 "abstention": _block(x_all, y_all, [k for k in ids if x_all[k].get("abstention")]),
                 "by_category": {c: _block(x_all, y_all, [k for k in ids if qmeta[k]["category"] == c])
                                 for c in sorted({qmeta[k]["category"] for k in ids})}}
            if ds == "beam_100k":
                d["by_governance"] = {g: _block(x_all, y_all, [k for k in ids if qmeta[k].get("governance") == g])
                                      for g in BEAM_GOV}
            d["context"] = {"arm_kept": round(statistics.fmean(x_all[k]["n_kept"] for k in ids), 1),
                            "base_kept": round(statistics.fmean(y_all[k]["n_kept"] for k in ids), 1),
                            "arm_prompt_tokens": round(statistics.fmean(x_all[k]["prompt_tokens_o200k"] for k in ids)),
                            "base_prompt_tokens": round(statistics.fmean(y_all[k]["prompt_tokens_o200k"] for k in ids)),
                            "arm_evidence": _mean_ev(x_all, ids), "base_evidence": _mean_ev(y_all, ids)}
            r[ds] = d
        # sensitivity (not pre-registered): drop questions with a reader or judge error in either arm (Tier 1
        # scores a judge-parse error 0, so an error on one side alone moves the difference by a whole s_i)
        bad = {k for k in common if x_all[k].get("error") or y_all[k].get("error")}
        r["errors"]["either_arm"] = len(bad)
        r["errors"]["reader"] = sum(1 for k in common for z in (x_all, y_all) if (z[k].get("error") or "").startswith("reader"))
        r["sensitivity_without_errors"] = {
            "target": _block(x_all, y_all, [k for k in common if target(k) and k not in bad]),
            "no_harm": _block(x_all, y_all, [k for k in common if not target(k) and k not in bad])}
        t, h = r["target"], r["no_harm"]
        r["preregistered"] = {"target_gain_ci_above_0": bool(t and t["ci95"][0] > 0),
                              "no_harm_ci_low_not_below_-2": bool(h and h["ci95"][0] >= -2)}
        r["success"] = all(r["preregistered"].values())
        res["arms"][arm] = r
    for (ds, arm), rows in runs.items():
        res.setdefault("scores", {})[f"{ds}/{arm}"] = {"n": len(rows), "score": round(
            100 * statistics.fmean(v["score"] for v in rows.values()), 2) if rows else None}
    (OUT / "report.json").write_text(json.dumps(res, indent=1))
    (OUT / "report.md").write_text(report_md(res))
    print(json.dumps({a: {k: v for k, v in r.items() if k in ("datasets", "n", "target", "no_harm", "abstention",
                                                             "preregistered", "success")}
                      for a, r in res["arms"].items()}, indent=1))
    return res


def _row(name: str, b: dict | None) -> str:
    if not b:
        return f"| {name} | 0 | | | | |"
    return (f"| {name} | {b['n']} | {b['base']:.1f} | {b['arm']:.1f} | {b['diff']:+.1f} [{b['ci95'][0]:+.1f}, "
            f"{b['ci95'][1]:+.1f}] | {b['better']} / {b['worse']} / {b['same']} |")


def report_md(res: dict) -> str:
    out = []
    head = "| Set | n | A2 fitw0 | + arm | Difference [95% CI], points | better / worse / same |\n| --- | ---: | ---: | ---: | ---: | --- |"
    for arm, r in res["arms"].items():
        out += [f"### {arm} vs A2fitw0 ({', '.join(r['datasets'])}; success: {r['success']}, {r['preregistered']})",
                "", f"errors: {r['errors']}", "", head, _row("**target**", r["target"]), _row("**no harm**", r["no_harm"]),
                _row("all", r["all"]), _row("abstention", r["abstention"]),
                _row("target, no error in either arm", r["sensitivity_without_errors"]["target"]),
                _row("no harm, no error in either arm", r["sensitivity_without_errors"]["no_harm"])]
        for ds in r["datasets"]:
            d = r[ds]
            out += [_row(f"{ds}: all", d["all"]), _row(f"{ds}: target", d["target"]),
                    _row(f"{ds}: no harm", d["no_harm"]), _row(f"{ds}: abstention", d["abstention"])]
            for g, b in (d.get("by_governance") or {}).items():
                out.append(_row(f"{ds}: governance {g}", b))
            for c, b in d["by_category"].items():
                out.append(_row(f"{ds}: {c}", b))
            out.append(f"| {ds} context | items kept {d['context']['base_kept']} / {d['context']['arm_kept']}, "
                       f"prompt tokens {d['context']['base_prompt_tokens']} / {d['context']['arm_prompt_tokens']}, "
                       f"evidence {d['context']['base_evidence']} / {d['context']['arm_evidence']} | | | | |")
        out.append("")
    return "\n".join(out) + "\n"


def _mean_ev(rows: dict, ids: list[str]):
    v = [rows[k]["evidence_in_context"] for k in ids if rows[k].get("evidence_in_context") is not None]
    return round(statistics.fmean(v), 3) if v else None


def step_moved(plan: list[tuple[str, str]], n_noharm: int) -> None:
    """Per-question changes of each typed arm against A2 fitw0 (|difference| >= 0.25), with the gold, both answers
    and the arm's first lines: runs/typed/p2/moved_<arm>.md."""
    from tam.tier1.compare import load_run
    lines = {}
    for ds in ("beam_100k", "longmemeval_s"):
        f = OUT / f"lines_{ds}.jsonl"
        if f.exists():
            for l in f.read_text().splitlines():
                r = json.loads(l)
                lines[r["qa_id"]] = r
    for arm in ARMS[1:]:
        out = [f"# {arm} vs A2fitw0: questions whose score moved by 0.25 or more", ""]
        for ds in ("beam_100k", "longmemeval_s"):
            fx = OUT / f"t1_{ds}" / f"{ds}_{arm}_{BUDGET}.jsonl"
            fy = OUT / f"t1_{ds}" / f"{ds}_A2fitw0_{BUDGET}.jsonl"
            if not (fx.exists() and fy.exists()):
                continue
            want = set(selected_qids(ds, n_noharm))
            x, y = load_run(fx), load_run(fy)
            for k in sorted(set(x) & set(y) & want):
                d = x[k]["score"] - y[k]["score"]
                if abs(d) < 0.25:
                    continue
                key = "v4t" if "v4t" in arm else "v3c"
                ls = (lines.get(k) or {}).get(key, [])[:3]
                out += [f"## {k} ({x[k]['category']}) {y[k]['score']:.2f} -> {x[k]['score']:.2f}",
                        f"* Q: {x[k]['question']}", f"* gold: {str(x[k]['gold'])[:300]}",
                        f"* A2: {str(y[k]['answer'])[:400]}", f"* {arm}: {str(x[k]['answer'])[:400]}"]
                out += [f"  * line: {l[:400]}" for l in ls]
                out.append("")
        (OUT / f"moved_{arm}.md").write_text("\n".join(out))
    log("moved: wrote " + ", ".join(f"moved_{a}.md" for a in ARMS[1:]))


def parse_plan(text: str) -> list[tuple[str, str]]:
    out = []
    for part in text.split(";"):
        ds, _, arms = part.partition(":")
        out += [(ds.strip(), a.strip()) for a in arms.split(",") if a.strip()]
    for ds, arm in out:
        if ds not in DUMPS or arm not in ARMS:
            raise SystemExit(f"bad plan entry {ds}:{arm}")
    return out


DEFAULT_PLAN = ("beam_100k:A2fitw0,A2fitw0v4t,A2fitw0v3c;"
                "longmemeval_s:A2fitw0,A2fitw0v4t,A2fitw0v3c")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["pilot", "extract", "status", "items", "lines", "read", "judge", "report",
                                    "xcompare", "moved", "lines1"])
    ap.add_argument("--noharm", type=int, default=50, help="LongMemEval-S no-harm sample size (seeded; P2: 50)")
    ap.add_argument("--limit", type=float, default=10.0, help="extract: stop when P2's spend reaches this (USD)")
    ap.add_argument("--plan", default=DEFAULT_PLAN, help="read/judge/report: dataset:arm,arm;dataset:arm,...")
    ap.add_argument("--reserve", type=float, default=0.5, help="read: keep this much of P2's budget unspent")
    ap.add_argument("--concurrency", type=int, default=2, help="judge: calls in flight to the local judge")
    ap.add_argument("--datasets", default="beam_100k,longmemeval_s", help="lines: which datasets")
    ap.add_argument("--wait", action="store_true", help="judge: wait until an arm's reader answers are all cached")
    ap.add_argument("--limit-q", type=int, help="read/judge: only the first N questions per arm (a plumbing test)")
    ap.add_argument("--out-name", default="t1", help="judge: run directory prefix (runs/typed/p2/<name>_<ds>)")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    if a.step == "pilot":
        step_pilot()
    elif a.step == "extract":
        step_extract(a.noharm, a.limit)
    elif a.step == "status":
        step_status(a.noharm)
    elif a.step == "items":
        step_items()
    elif a.step == "xcompare":
        step_xcompare()
    elif a.step == "lines":
        step_lines(tuple(a.datasets.split(",")), a.noharm)
    elif a.step == "read":
        step_read(parse_plan(a.plan), a.noharm, a.reserve, limit_q=a.limit_q)
    elif a.step == "judge":
        step_judge(parse_plan(a.plan), a.noharm, a.concurrency, a.limit_q, a.out_name, a.wait)
    elif a.step == "lines1":
        step_lines1("longmemeval_s", a.noharm)
    elif a.step == "moved":
        step_moved(parse_plan(a.plan), a.noharm)
    else:
        step_report(parse_plan(a.plan), a.noharm)
    log(f"== {a.step} done in {(time.time() - t) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
