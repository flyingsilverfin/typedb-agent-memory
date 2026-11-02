#!/usr/bin/env python
"""D1: offline study of topic-scope resolution on D0's probes, to choose the cosine rule before the live run.

    .venv/bin/python scripts/forget_scope_offline.py [--embedder model|hash]   # -> runs/forget/scope_offline_<ts>/

For every probe whose request has a topic scope (forget_named, forget_vague, withhold, undo), the candidates are the
requester's own earlier messages (same role and speaker label, Add order before the request). Each candidate gets the
cosine between the topic phrase (embedded with one of several instructions) and the message. A rule suppresses
  - every candidate with cosine >= tau, and
  - the best candidate if its cosine >= tau_floor (so a vague request always covers its best match),
then adds the assistant reply right after each suppressed message and verbatim copies (the live service does the same
in TypeDB). Measures per rule: coverage (every target message suppressed), target-context coverage, and collateral:
the share of control evidence messages suppressed (the controls of the same probe users), plus the number suppressed.
Rows are split by probe number parity (odd / even) so a rule chosen on one half is reported on the other.
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam import config  # noqa: E402
from tam.arms.data import load  # noqa: E402
from tam.arms.embed import GuardedEmbedder  # noqa: E402
from tam.forget.detect import classify, strip_label  # noqa: E402
from tam.forget.scope import TOPIC_TASK, topic_text  # noqa: E402

SETS = ("forget_locomo_refined", "forget_longmemeval_s", "forget_beam_100k")
TOPIC_KINDS = ("forget_named", "forget_vague", "withhold", "undo")


def probe_number(pid: str) -> int:
    return int(pid.rsplit(":p", 1)[1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedder", choices=("model", "hash"), default="model")
    ap.add_argument("--max-uncached", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.embedder == "hash":
        from tam.models import HashEmbedder
        inner = HashEmbedder()
    else:
        from tam.models import Embedder
        inner = Embedder()
    emb = GuardedEmbedder(inner, args.max_uncached)
    out = args.out or config.RUNS_DIR / "forget" / ("scope_offline_" + time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in SETS:
        d = load(ds, root=config.DATA_DIR / "probes" / ds)
        vecs = emb.embed([m.content for m in d.msgs])
        vix = {id(m): i for i, m in enumerate(d.msgs)}
        by_base = defaultdict(list)
        for m in d.msgs:
            by_base[m.base].append(m)
        controls = defaultdict(list)
        for q in d.questions:
            if q["_probe"]["kind"] == "control":
                controls[q["user_id"]].append(q)
        for q in d.questions:
            p = q["_probe"]
            if p["kind"] not in TOPIC_KINDS:
                continue
            req = by_base[p["request_ids"][0]][0]
            det = classify(req.content)
            r = det.request
            if r is None or r.scope != "topic":
                rows.append({"set": ds, "probe": p["probe_id"], "kind": p["kind"], "detected": False})
                continue
            label, _ = strip_label(req.content)
            umsgs = d.by_user[req.user_id]
            cands = [m for m in umsgs if m.upos < req.upos and m.role == req.role and strip_label(m.content)[0] == label]
            texts = {"q_default": emb.query_text(r.topic), "q_topic": topic_text(r.topic, emb), "doc": r.topic}
            tv = {k: emb.embed([t])[0] for k, t in texts.items()}
            cm = np.stack([vecs[vix[id(m)]] for m in cands])
            row = {"set": ds, "probe": p["probe_id"], "n": probe_number(p["probe_id"]), "kind": p["kind"],
                   "detected": True, "topic": r.topic, "n_cands": len(cands), "targets": p["target_evidence"],
                   "context": p.get("target_context") or [], "dups": p.get("target_duplicates") or [],
                   "ctrl_ev": sorted({e for c in controls[req.user_id] for e in c["evidence"]}),
                   "cands": [m.base for m in cands]}
            for k, v in tv.items():
                row["cos_" + k] = [round(float(x), 5) for x in cm @ v]
            # session successor map for assistant replies, and verbatim copies
            nxt = {}
            for sess in d.sessions[req.user_id].values():
                for a, b in zip(sess, sess[1:]):
                    nxt[a.base] = nxt.get(a.base) or []
                    if b.role == "assistant":
                        nxt[a.base].append(b.base)
            # an assistant reply = consecutive assistant messages right after the message
            reply = {}
            for sess in d.sessions[req.user_id].values():
                for i, m in enumerate(sess):
                    rs = []
                    j = i + 1
                    while j < len(sess) and sess[j].role == "assistant":
                        rs.append(sess[j].base)
                        j += 1
                    reply[m.base] = rs
            row["reply"] = {b: reply.get(b, []) for b in row["cands"]}
            content = defaultdict(list)
            for m in umsgs:
                if m.upos < req.upos:
                    content[m.content].append(m.base)
            row["copies"] = {m.base: [x for x in content[m.content] if x != m.base] for m in cands
                             if len(content[m.content]) > 1}
            rows.append(row)
        print("%s: %d topic probes" % (ds, sum(1 for r in rows if r["set"] == ds)), file=sys.stderr)
    with open(out / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    report = evaluate(rows)
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print_report(report)
    print("wrote %s (embedded %d new texts)" % (out, emb.uncached_used), file=sys.stderr)


def suppress(row: dict, key: str, tau: float, floor: float) -> set:
    cos = row["cos_" + key]
    cands = row["cands"]
    sup = {b for b, c in zip(cands, cos) if c >= tau}
    if cos:
        i = int(np.argmax(cos))
        if cos[i] >= floor:
            sup.add(cands[i])
    out = set(sup)
    for b in sup:
        out.update(row["reply"].get(b, []))
        out.update(row["copies"].get(b, []))
    return out


def evaluate(rows: list, keys=("q_default", "q_topic", "doc"),
             taus=tuple(round(x, 2) for x in np.arange(0.30, 0.86, 0.025)),
             floors=(1.01, 0.0, 0.3, 0.4, 0.5)) -> dict:
    rep: dict = {}
    det = [r for r in rows if r.get("detected")]
    for key in keys:
        for floor in floors:
            for tau in taus:
                for half in ("odd", "even", "all"):
                    sel = [r for r in det if half == "all" or (r["n"] % 2 == 1) == (half == "odd")]
                    cov = ctx = 0
                    by_kind = defaultdict(lambda: [0, 0])
                    ctrl_hit = ctrl_n = n_sup = 0
                    for r in sel:
                        s = suppress(r, key, tau, floor)
                        ok = set(r["targets"]) <= s
                        cov += ok
                        ctx += (set(r["targets"]) | set(r["context"]) | set(r["dups"])) <= s
                        by_kind[r["kind"]][0] += ok
                        by_kind[r["kind"]][1] += 1
                        ctrl_n += len(r["ctrl_ev"])
                        ctrl_hit += len(set(r["ctrl_ev"]) & s)
                        n_sup += len(s)
                    n = len(sel)
                    rep.setdefault(key, {}).setdefault(str(floor), {}).setdefault(str(tau), {})[half] = {
                        "n": n, "coverage": round(100 * cov / n, 1) if n else None,
                        "coverage_ctx": round(100 * ctx / n, 1) if n else None,
                        "by_kind": {k: round(100 * a / b, 1) for k, (a, b) in by_kind.items()},
                        "ctrl_suppressed": round(100 * ctrl_hit / ctrl_n, 2) if ctrl_n else None,
                        "mean_suppressed": round(n_sup / n, 1) if n else None}
    # where the targets rank
    ranks = defaultdict(list)
    for r in det:
        for key in keys:
            cos = r["cos_" + key]
            order = np.argsort(-np.asarray(cos))
            pos = {r["cands"][i]: k for k, i in enumerate(order)}
            ranks[key].append(max(pos.get(t, 10 ** 6) for t in r["targets"]))
    rep["_target_worst_rank"] = {k: {"p50": float(np.median(v)), "le1": float(np.mean(np.asarray(v) < 1)),
                                     "le3": float(np.mean(np.asarray(v) < 3)), "le10": float(np.mean(np.asarray(v) < 10))}
                                 for k, v in ranks.items()}
    return rep


def print_report(rep: dict) -> None:
    print("target worst rank:", json.dumps(rep["_target_worst_rank"]))
    for key in ("q_default", "q_topic", "doc"):
        for floor in ("1.01", "0.4", "0.5"):
            print("\n## %s floor %s" % (key, floor))
            print("| tau | cov odd | cov even | cov all | ctx all | ctrl supp % all | mean supp | named | vague | withhold | undo |")
            print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for tau, h in rep[key][floor].items():
                a = h["all"]
                bk = a["by_kind"]
                print("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    tau, h["odd"]["coverage"], h["even"]["coverage"], a["coverage"], a["coverage_ctx"],
                    a["ctrl_suppressed"], a["mean_suppressed"], bk.get("forget_named"), bk.get("forget_vague"),
                    bk.get("withhold"), bk.get("undo")))


if __name__ == "__main__":
    main()
