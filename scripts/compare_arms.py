#!/usr/bin/env python
"""Stage 2: compare retrieval arms A0-A3 with item-level Tier 0 at the reader's budgets, paired against A1 (InvMem).

    .venv/bin/python scripts/compare_arms.py locomo_refined beam_100k --arms A0,A1,A2,A3
    .venv/bin/python scripts/compare_arms.py longmemeval_s --limit-users 20 --variants msg0,win20
    .venv/bin/python scripts/compare_arms.py locomo_refined --parity runs/parity/search_replies.jsonl  # msg0
    .venv/bin/python scripts/compare_arms.py locomo_refined --arms A2 --variants fitw0 --parity replies.jsonl
    .venv/bin/python scripts/compare_arms.py beam_100k --arms A1,A2 --variants fitw0 --chunk-variants fitw0c320 \
        --max-uncached 20000                                  # A2 over InvMem-sized chunks (tam/arms/chunked.py)

Writes runs/arms/<ts>/<dataset>_<arm>.json (config, summary, per-question rows), compare_<dataset>.json/.md, and
prints, per budget, each arm's evidence recall and all-evidence rate with the paired difference against A1 (95%
paired-bootstrap interval over questions, 10,000 resamples, seeded) and an exact McNemar test on the all-evidence
indicator. Gate (Stage 2): A2 is within 2 points of A1 when the interval's lower end is above -2.

Embeddings come from the shared cache; a run refuses to embed more than --max-uncached texts (default 50).
Single-threaded BLAS by default, to stay light next to other jobs.
"""
from __future__ import annotations

import os
import sys

# InvMem's bm25_scores (memory_store.py:128-154) adds float32 term scores in `set` iteration order, which depends on
# the string hash seed, so near-tied rows can swap between processes. Pin the seed so every run is reproducible.
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam import config  # noqa: E402
from tam.arms.backbone import A0Arm, A2Arm, A3Arm, BackboneIndex, parse_variant  # noqa: E402
from tam.arms.data import load  # noqa: E402
from tam.arms.embed import GuardedEmbedder  # noqa: E402
from tam.arms.router import router_report  # noqa: E402
from tam.tier0v2 import (BUDGETS, FRAMING_TOKENS, TokenCounter, evaluate, mcnemar, paired_diff,  # noqa: E402
                         score_items, summarise)

TMP = config.RUNS_DIR / "arms" / "tmp"
DEFAULT_VARIANTS = "msg0,msg20,win20,win100,sess"


def log(*a) -> None:
    print(*a, file=sys.stderr, flush=True)


def make_embedder(kind: str):
    if kind == "hash":
        from tam.models import HashEmbedder
        return HashEmbedder()
    from tam.models import Embedder
    return Embedder()


def build_arms(names, data, emb, vecs, query_vec, qvecs, tok, args):
    arms = []
    ix = None
    if {"A0", "A2", "A3"} & set(names):
        t = time.time()
        ix = BackboneIndex(data, vecs, query_vec, tmp_dir=TMP, recall_n=args.recall_n, bm25_n=args.bm25_n)
        log("  backbone index (vectors + FTS5 sidecar): %.1f s" % (time.time() - t))
    for n in names:
        if n == "A0":
            arms.append(A0Arm(ix))
        elif n == "A1":
            from tam.arms.invmem import A1Arm
            t = time.time()
            doc_vecs = {}
            for m, v in zip(data.msgs, vecs):
                doc_vecs.setdefault(m.content, v)
            base_vecs = dict(doc_vecs)  # A1 "embed" writes chunk vectors into the dict it gets
            a1 = A1Arm(data, emb, doc_vecs, qvecs, tmp_dir=TMP, missing=args.a1_missing, keep=args.keep_tmp)
            log("  A1 InvMem store: %d rows, %d parent-vector fallbacks, %.1f s"
                % (a1.chunks, a1.emb.fallbacks, time.time() - t))
            arms.append(a1)
            if getattr(args, "a1_also", None):  # a second A1 with another policy for uncached chunks, paired
                t = time.time()
                a1x = A1Arm(data, emb, base_vecs, qvecs, tmp_dir=TMP, missing=args.a1_also, keep=args.keep_tmp)
                a1x.label = "A1:missing=%s" % args.a1_also
                log("  %s InvMem store: %d rows, %d fallbacks, %d chunks embedded, %.1f s"
                    % (a1x.label, a1x.chunks, a1x.emb.fallbacks, a1x.emb.embedded_docs, time.time() - t))
                arms.append(a1x)
        elif n == "A2":
            for v in args.variants.split(","):
                arms.append(A2Arm(ix, **parse_variant(v.strip()), tok=tok, framing=args.framing))
        elif n == "A3":
            for v in args.a3_base.split(","):
                base = A2Arm(ix, **parse_variant(v.strip()), tok=tok, framing=args.framing)
                arms.append(A3Arm(base, tok, args.framing, args.a3_history))
        else:
            raise SystemExit("unknown arm %r" % n)
    if getattr(args, "chunk_variants", None):  # A2 over InvMem-sized chunks of long messages, vectors only
        from tam.arms.chunked import ChunkArm, ChunkIndex, parse_chunk_variant
        cix: dict = {}
        for v in args.chunk_variants.split(","):
            kw = parse_chunk_variant(v.strip())
            n = kw.pop("chunk_tokens")
            if n not in cix:
                t = time.time()
                cix[n] = ChunkIndex(data, vecs, emb.embed, query_vec, chunk_tokens=n,
                                    overlap_tokens=args.chunk_overlap, recall_n=args.recall_n)
                log("  chunk index %d/%d: %d of %d messages split into %d chunks (%d units), %.1f s"
                    % (n, args.chunk_overlap, cix[n].split_messages, len(data.msgs), cix[n].chunk_count,
                       cix[n].unit_count, time.time() - t))
            arms.append(ChunkArm(cix[n], **kw, tok=tok, framing=args.framing))
    return arms, ix


def fmt_ci(c: dict) -> str:
    return "%+.1f [%+.1f, %+.1f]" % (c["diff"], c["lo"], c["hi"])


def gate_mark(c: dict) -> str:
    if c["lo"] > 0:
        return "better"
    if c["lo"] > -2:
        return "within 2"
    return "FAIL"


class ItemDump:
    """--dump-items: each question's items as Tier 1 reads them (tam/tier1/items.py), one JSONL file per arm:
    items/<arm>_<dataset>.jsonl = the list Search returns at AML's budget (117,760); budget-aware arms (fit, A3)
    also write items/<arm>@<B>_<dataset>.jsonl, the list they return for a reader budget of B."""

    def __init__(self, root: Path, label: str, ds: str, budgets):
        root.mkdir(parents=True, exist_ok=True)
        self.name = re.sub(r"[^A-Za-z0-9_.+-]", "_", label)
        self.root, self.ds, self.budgets = root, ds, budgets
        self.files: dict = {}

    def _f(self, budget):
        if budget not in self.files:
            tag = self.name if budget is None else "%s@%d" % (self.name, budget)
            self.files[budget] = open(self.root / ("%s_%s.jsonl" % (tag, self.ds)), "w")
        return self.files[budget]

    @staticmethod
    def _line(q, items) -> str:
        return json.dumps({"qa_id": q["qa_id"], "items": [
            {"content": it.content, "message_ids": sorted(it.message_ids), "score": it.score} for it in items]},
            ensure_ascii=False) + "\n"

    def write(self, q, items, per) -> None:
        self._f(None).write(self._line(q, items))
        for b, lst in (per or {}).items():
            if b != self.budgets[-1] or lst is not items:
                self._f(b).write(self._line(q, lst))

    def close(self) -> None:
        for f in self.files.values():
            f.close()


def compare(results: dict, budgets, ref: str, n_boot: int, seed: int) -> dict:
    """Per budget and arm: means, paired differences vs ref, McNemar on the all-evidence indicator."""
    out = {}
    ref_rows = results.get(ref, {}).get("rows")
    for b in budgets:
        per = {}
        for label, res in results.items():
            rows = res["rows"]
            s = res["summary"]["all"]
            d = {"recall": s[f"budget{b}"], "all": s[f"budget{b}_all"], "cut_recall": s[f"cut{b}"],
                 "cut_all": s[f"cut{b}_all"], "median_tokens": s[f"median_read{b}"],
                 "median_items": s[f"median_nitems{b}"]}
            if ref_rows is not None and label != ref:
                d["vs_ref_recall"] = paired_diff(rows, ref_rows, f"budget{b}", n_boot, seed)
                d["vs_ref_all"] = paired_diff(rows, ref_rows, f"budget{b}_all", n_boot, seed)
                d["mcnemar_all"] = mcnemar(rows, ref_rows, f"budget{b}_all")
            per[label] = d
        best_r = max(per, key=lambda k: per[k]["recall"])
        best_a = max(per, key=lambda k: per[k]["all"])
        out[str(b)] = {"arms": per, "best_recall": best_r, "best_all": best_a}
    return out


def table_text(ds: str, n: int, cmp: dict, ref: str, md: bool = False) -> str:
    lines = []
    for b, blk in cmp.items():
        hdr = ["arm", "recall", "vs %s [95%% CI]" % ref, "gate (A2/A3)", "all-ev", "vs %s [95%% CI]" % ref,
               "McNemar +/- p", "cut recall", "items read", "tokens read"]
        rows = []
        for label, d in blk["arms"].items():
            star_r = " *" if label == blk["best_recall"] else ""
            star_a = " *" if label == blk["best_all"] else ""
            if "vs_ref_recall" in d:
                r, a, m = d["vs_ref_recall"], d["vs_ref_all"], d["mcnemar_all"]
                rows.append([label, "%.1f%s" % (d["recall"], star_r), fmt_ci(r),
                             gate_mark(r) if label.startswith(("A2", "A3")) else "-",
                             "%.1f%s" % (d["all"], star_a), fmt_ci(a), "%d/%d p=%.3g" % (m["a_only"], m["b_only"],
                                                                                          m["p"]),
                             "%.1f" % d["cut_recall"], "%g" % d["median_items"], str(d["median_tokens"])])
            else:
                rows.append([label, "%.1f%s" % (d["recall"], star_r), "-", "-", "%.1f%s" % (d["all"], star_a), "-",
                             "-", "%.1f" % d["cut_recall"], "%g" % d["median_items"], str(d["median_tokens"])])
        title = "%s, budget %s tokens (n = %d questions with evidence; * = best)" % (ds, format(int(b), ","), n)
        if md:
            lines.append("**" + title + "**\n")
            lines.append("| " + " | ".join(hdr) + " |")
            lines.append("|" + "|".join(["---"] + ["---:"] * (len(hdr) - 1)) + "|")
            lines += ["| " + " | ".join(r) + " |" for r in rows]
            lines.append("")
        else:
            w = [max(len(str(x[i])) for x in [hdr] + rows) for i in range(len(hdr))]
            lines.append("\n" + title)
            lines.append("  " + "  ".join(str(h).ljust(w[i]) for i, h in enumerate(hdr)))
            for r in rows:
                lines.append("  " + "  ".join(str(x).ljust(w[i]) for i, x in enumerate(r)))
    return "\n".join(lines)


def rank_table(ds: str, results: dict, md: bool = False) -> str:
    hdr = ["arm", "recall@10", "@25", "@50", "@100", "no evidence", "items before 1st ev (median)",
           "tokens before 1st ev (median)", "tokens total (median)", "seconds"]
    rows = []
    for label, res in results.items():
        s = res["summary"]["all"]
        if res.get("budget_aware"):
            label += " (list at 117,760)"
        rows.append([label, s["recall@10"], s["recall@25"], s["recall@50"], s["recall@100"], s["no_evidence_returned"],
                     s.get("median_items_before_first_evidence"), s.get("median_tokens_before_first_evidence"),
                     s["median_tokens_total"], res["seconds"]])
    if md:
        out = ["**%s, rank metrics**\n" % ds, "| " + " | ".join(hdr) + " |",
               "|" + "|".join(["---"] + ["---:"] * (len(hdr) - 1)) + "|"]
        out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
        return "\n".join(out) + "\n"
    w = [max(len(str(x[i])) for x in [hdr] + rows) for i in range(len(hdr))]
    out = ["\n%s, rank metrics" % ds, "  " + "  ".join(str(h).ljust(w[i]) for i, h in enumerate(hdr))]
    out += ["  " + "  ".join(str(x).ljust(w[i]) for i, x in enumerate(r)) for r in rows]
    return "\n".join(out)


def run_dataset(ds: str, args, out_dir: Path) -> dict:
    t0 = time.time()
    data = load(ds, args.limit_users)
    qs = data.scored_questions
    log("%s: %d users, %d messages, %d questions with evidence (%d without)"
        % (ds, len(data.by_user), len(data.msgs), len(qs), len(data.questions) - len(qs)))
    emb = GuardedEmbedder(make_embedder(args.embedder), args.max_uncached)
    vecs = emb.embed([m.content for m in data.msgs])
    uq = list(dict.fromkeys(q["query"] for q in qs))
    qvecs = dict(zip(uq, emb.embed_queries(uq)))
    log("  embeddings from cache: %.1f s (%d uncached texts embedded)" % (time.time() - t0, emb.uncached_used))

    def query_vec(text: str):
        v = qvecs.get(text)
        if v is None:
            v = qvecs[text] = emb.embed_queries([text])[0]
        return v

    tok = TokenCounter()
    names = [a.strip() for a in args.arms.split(",") if a.strip()]
    arms, ix = build_arms(names, data, emb, vecs, query_vec, qvecs, tok, args)
    labels = [a.label for a in arms]
    if len(labels) != len(set(labels)):
        raise SystemExit("two arms share a label: %s" % sorted({x for x in labels if labels.count(x) > 1}))
    budgets = tuple(int(b) for b in args.budgets.split(","))
    results = {}
    safe_ds = re.sub(r"[^A-Za-z0-9_.-]", "_", ds)
    try:
        for arm in arms:
            t = time.time()
            sink = ItemDump(out_dir / "items", arm.label, safe_ds, budgets) if args.dump_items else None
            try:
                rows = evaluate(arm.search, qs, data.owner, top_k=args.top_k, budgets=budgets, framing=args.framing,
                                budget_aware=getattr(arm, "budget_aware", False), tok=tok,
                                on_items=sink.write if sink else None)
            finally:
                if sink:
                    sink.close()
            secs = round(time.time() - t, 1)
            res = {"dataset": ds, "arm": arm.name, "label": arm.label, "seconds": secs, "limit_users": args.limit_users,
                   "budget_aware": bool(getattr(arm, "budget_aware", False)),
                   "embed_model": emb.model, "budgets": budgets, "framing_tokens": args.framing,
                   "manifest_revision": data.manifest.get("revision"), "questions_scored": len(rows),
                   "summary": summarise(rows, budgets), "rows": rows}
            if arm.name == "A1":
                res["invmem"] = arm.stats()
            if arm.name in ("A2", "A3"):
                a2 = arm if arm.name == "A2" else arm.base
                res["config"] = {"variant": a2.variant, "gran": a2.gran, "seeds": a2.seeds, "radius": a2.radius,
                                 "bm25_weight": a2.bm25_weight, "recall_n": a2.ix.recall_n, "bm25_n": a2.ix.bm25_n,
                                 "rrf_k": a2.ix.rrf_k}
                if hasattr(a2.ix, "chunk_tokens"):
                    res["config"]["chunks"] = a2.ix.stats()
                if arm.name == "A3":
                    res["config"]["history"] = arm.history
            path = out_dir / ("%s_%s.json" % (safe_ds, re.sub(r"[^A-Za-z0-9_.+-]", "_", arm.label)))
            path.write_text(json.dumps(res, indent=1))
            s = res["summary"]["all"]
            log("  %-16s %6.1f s  recall@8k %.1f  @32k %.1f  @117k %.1f  all@8k %.1f  -> %s"
                % (arm.label, secs, s["budget%d" % budgets[0]], s["budget%d" % budgets[1 % len(budgets)]],
                   s["budget%d" % budgets[-1]], s["budget%d_all" % budgets[0]], path.name))
            results[arm.label] = res
    finally:
        for arm in arms:
            if hasattr(arm, "close"):
                arm.close()
        if ix is not None:
            ix.close()
    ref = args.ref if args.ref in results else None
    cmp = compare(results, budgets, ref or "", args.boot, args.seed)
    rr = router_report(qs)
    report = {"dataset": ds, "n": len(qs), "ref": ref, "budgets": budgets, "comparison": cmp, "router": rr,
              "uncached_embedded": emb.uncached_used, "seconds": round(time.time() - t0, 1),
              "arms": {k: {"summary": v["summary"], "seconds": v["seconds"], **({"invmem": v["invmem"]}
                                                                               if "invmem" in v else {})}
                       for k, v in results.items()}}
    (out_dir / ("compare_%s.json" % safe_ds)).write_text(json.dumps(report, indent=1))
    md = table_text(ds, len(qs), cmp, ref or "-", md=True) + "\n" + rank_table(ds, results, md=True)
    (out_dir / ("compare_%s.md" % safe_ds)).write_text(md)
    print(table_text(ds, len(qs), cmp, ref or "-"))
    print(rank_table(ds, results))
    print("\n  router vs temporal labels:", rr)
    return report


def run_parity(ds: str, path: Path, args, out_dir: Path) -> dict:
    """--parity FILE: JSONL lines {"qa_id", "user_id", "query", "response": {"data": [...]}} captured from the live
    service (scripts/capture_search.py; qa_id optional). The arm is the one A2 variant of --variants: msg0 for the
    service's msg assembly, fit<w> for its fit assembly. FILE.meta.json, when present, holds the service's Search
    configuration (startup["search"]), which the arm must match. With qa_ids, Tier 0 v2 is also computed from the
    service's own replies (served recall) next to the arm's list for the same questions."""
    from tam.arms.parity import check_parity, reply_items
    lines = [json.loads(x) for x in open(path) if x.strip()]
    failed = [x for x in lines if not isinstance(x.get("response"), dict)]
    if failed:  # a Search the capture could not complete has no reply to compare: report it, check the rest
        log("  %d captured Searches have no reply (failed); they are left out of the parity check" % len(failed))
        lines = [x for x in lines if isinstance(x.get("response"), dict)]
    meta_path = Path(str(path) + ".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    service_cfg = meta.get("search")
    if not service_cfg:
        log("  WARNING: %s has no Search configuration; assuming the service defaults" % meta_path)
    if meta.get("top_k") not in (None, args.top_k):
        raise SystemExit("the capture used top_k %s, this check --top-k %d" % (meta["top_k"], args.top_k))
    variants = [v.strip() for v in (args.variants or "msg0").split(",") if v.strip()]
    if len(variants) != 1:
        raise SystemExit("--parity checks one A2 variant (msg0 or fit<w>), got %s" % variants)
    budget = args.parity_budget or int((service_cfg or {}).get("answer_budget", BUDGETS[-1]))
    data = load(ds, args.limit_users)
    emb = GuardedEmbedder(make_embedder(args.embedder), args.max_uncached)
    vecs = emb.embed([m.content for m in data.msgs])
    uq = list(dict.fromkeys(x["query"] for x in lines))
    qvecs = dict(zip(uq, emb.embed_queries(uq)))
    ix = BackboneIndex(data, vecs, lambda t: qvecs[t] if t in qvecs else emb.embed_queries([t])[0], tmp_dir=TMP,
                       recall_n=args.recall_n, bm25_n=args.bm25_n)
    tok = TokenCounter()
    arm = A2Arm(ix, **parse_variant(variants[0]), tok=tok, framing=args.framing)
    budgets = tuple(int(b) for b in args.budgets.split(","))
    try:
        rep = check_parity([(x["user_id"], x["query"]) for x in lines], [x["response"] for x in lines], arm,
                           top_k=args.top_k, key=args.parity_key, budget=budget, service_config=service_cfg)
        served = None
        qs = {q["qa_id"]: q for q in data.questions}
        scored = [x for x in lines if x.get("qa_id") in qs and qs[x["qa_id"]]["evidence"]]
        if scored:
            rows_s, rows_a = [], []
            for x in scored:
                q = qs[x["qa_id"]]
                rows_s.append(score_items(q, reply_items(ix, x["response"].get("data", [])), budgets=budgets,
                                          framing=args.framing, tok=tok))
                own = (arm.search(q["user_id"], q["query"], None, args.top_k, budget=budget) if arm.gran == "fit"
                       else arm.search(q["user_id"], q["query"], None, args.top_k))
                rows_a.append(score_items(q, own, budgets=budgets, framing=args.framing, tok=tok))
            ss, sa = summarise(rows_s, budgets)["all"], summarise(rows_a, budgets)["all"]
            keys = ["budget%d" % b for b in budgets] + ["budget%d_all" % b for b in budgets] + ["recall@10",
                                                                                              "recall@100"]
            served = {"n": len(rows_s), "service_budget": budget, "served": {k: ss[k] for k in keys},
                      "arm": {k: sa[k] for k in keys},
                      "questions_differing": sum(1 for a, b in zip(rows_s, rows_a)
                                                 if any(a[k] != b[k] for k in ("budget%d" % b_ for b_ in budgets)))}
            rep["tier0_served"] = served
    finally:
        ix.close()
    rep["config"] = {"dataset": ds, "arm": arm.label, "budget": budget, "service": service_cfg,
                     "responses": str(path), "recall_n": ix.recall_n, "bm25_n": ix.bm25_n,
                     "failed_captures": len(failed)}
    tag = re.sub(r"[^A-Za-z0-9_.+-]", "_", "%s_%s@%d" % (ds, arm.label, budget))
    (out_dir / ("parity_%s.json" % tag)).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["summary"], indent=1))
    if served:
        print("Tier 0 v2 from the service's replies (n = %d questions with evidence; list made for a %s-token reader)"
              % (served["n"], format(budget, ",")))
        for k in served["served"]:
            print("  %-16s served %5.1f   arm %5.1f" % (k, served["served"][k], served["arm"][k]))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--arms", default="A0,A1,A2,A3")
    ap.add_argument("--variants", default=None,
                    help="A2 variants: msg<N>, win<N>[r<R>], sess, fit, each with w<weight> (default %s; with "
                         "--parity msg0)" % DEFAULT_VARIANTS)
    ap.add_argument("--a3-base", default="fitw0.5", help="the A2 variant(s) A3 builds on (comma-separated)")
    ap.add_argument("--a3-history", default="all", choices=["all", "temporal", "off"])
    ap.add_argument("--a1-missing", default="parent", choices=["parent", "embed", "fail"],
                    help="InvMem chunk texts missing from the embedding cache: parent message vector, embed, fail")
    ap.add_argument("--a1-also", default=None, choices=["parent", "embed", "fail"],
                    help="also run A1 with this policy for uncached chunks, labelled A1:missing=<policy>")
    ap.add_argument("--chunk-variants", default=None,
                    help="A2 over InvMem-sized chunks of long messages, vectors only: <A2 fit or msg variant with "
                         "w0>c<chunk tokens>, e.g. fitw0c320,msg0w0c320 (tam/arms/chunked.py); chunk texts not in "
                         "the cache count against --max-uncached")
    ap.add_argument("--chunk-overlap", type=int, default=40, help="chunk overlap in InvMem tokens (InvMem: 40)")
    ap.add_argument("--recall-n", type=int, default=200, help="A0/A2/A3 vector candidates (service: 200)")
    ap.add_argument("--bm25-n", type=int, default=200, help="A0/A2/A3 BM25 candidates (service: 200)")
    ap.add_argument("--ref", default="A1", help="reference arm label for paired differences")
    ap.add_argument("--limit-users", type=int)
    ap.add_argument("--budgets", default=",".join(str(b) for b in BUDGETS))
    ap.add_argument("--framing", type=int, default=FRAMING_TOKENS)
    ap.add_argument("--top-k", type=int, default=100, help="AML searches with 100")
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-uncached", type=int, default=50, help="refuse to embed more texts than this")
    ap.add_argument("--embedder", default="ollama", choices=["ollama", "hash"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--keep-tmp", action="store_true")
    ap.add_argument("--dump-items", action="store_true",
                    help="also write every question's items as JSONL for Tier 1 (<out>/items/<arm>_<dataset>.jsonl)")
    ap.add_argument("--parity", type=Path,
                    help="check A2 (--variants msg0 or fit<w>) against captured live-service replies (JSONL)")
    ap.add_argument("--parity-budget", type=int, default=None,
                    help="the service's answer budget for fit (default: FILE.meta.json, else 117760)")
    ap.add_argument("--parity-key", default="id", choices=["id", "content"])
    args = ap.parse_args()
    out_dir = args.out or config.RUNS_DIR / "arms" / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    if args.parity:
        for ds in args.datasets:
            run_parity(ds, args.parity, args, out_dir)
        log("wrote", out_dir)
        return
    args.variants = args.variants or DEFAULT_VARIANTS
    (out_dir / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))
    for ds in args.datasets:
        run_dataset(ds, args, out_dir)
    log("wrote", out_dir)


if __name__ == "__main__":
    main()
