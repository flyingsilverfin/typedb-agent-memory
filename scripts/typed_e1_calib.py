"""E1: calibrate evidence-by-code (tam/typed/evidence.py) on earlier extractions of users outside every E1 evaluation
set (not conv-1 / conv-3 / q368, not the 12 frozen blind-protocol users), then run E0's labelled anchors through it
as a regression check (never used to choose a threshold).

    .venv/bin/python scripts/typed_e1_calib.py            # -> runs/e1/calib/{evidence.json, evidence_rows.json, e0.json}

(A) Calibration. For every memory of the P2 (gpt-4o-mini) and B1 (local qwen3, prompt v3) stores of the calibration
users that cites exactly one user message, the chunk it came from is rebuilt (all messages of that message's Add),
gated and segmented as E1 does, and the memory text is scored against every message. The model's own citation is
the reference (it is right most of the time: the blind rounds found 13-17% of these memories wrong): how often
code's best citable message is the cited one, the score the cited message gets (where tau must sit to keep it),
and how often the assistant rule or the token check would drop it.

(B) E0 regression (bench/extraction): speech_acts.json's anchors (correct memories on assertion messages must be
kept with the labelled message as evidence; request-as-fact memories on non-assertion messages must be dropped or
cite another message) and attribution.json's assistant-attributed anchors (must be dropped).
No chat-model call; embeddings are cached.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.bench import labels as L  # noqa: E402
from tam.bench import stores as ST  # noqa: E402
from tam.typed import evidence as EV  # noqa: E402
from tam.typed import gate as G  # noqa: E402

OUT = ROOT / "runs/e1/calib"
EVAL = {"beam_100k:conv-1", "beam_100k:conv-3", "longmemeval_s:q368"}
TAUS = (0.50, 0.55, 0.58, 0.60, 0.62, 0.65, 0.68, 0.70)


def calib_users() -> list[str]:
    P = json.loads((ROOT / "bench/extraction/protocol.json").read_text())
    excl = EVAL | set(P["users"])
    beam = [f"beam_100k:conv-{i}" for i in (5, 11, 15, 17, 19)]
    lme = sorted(ST.user_of_dir(p.parent.name) for p in (ROOT / "runs/typed/p2/stores").glob("longmemeval_s_*/store.json"))
    lme = [u for u in lme if u not in excl]
    rng = random.Random(0)
    return [u for u in beam if u not in excl] + sorted(rng.sample(lme, 6))


class Chunks:
    """Rebuild an Add's messages (base ids only, dataset order) and their ChunkVectors, cached."""

    def __init__(self, msgs: dict, emb):
        self.msgs, self.emb = msgs, emb
        self.by_add: dict = {}
        self.cache: dict = {}
        for u, mm in msgs.items():
            by = defaultdict(list)
            for k, (mid, m) in enumerate(mm.items()):
                if mid != ST.base_id(mid) and ST.base_id(mid) in mm:
                    continue
                by[m["add"]].append((k, mid))
            self.by_add[u] = {a: [mid for _, mid in sorted(v)] for a, v in by.items()}

    def add_of(self, u: str, mid: str):
        row = self.msgs[u].get(mid) or self.msgs[u].get(ST.base_id(mid))
        return row["add"]

    def of_message(self, u: str, mid: str, claims: list[str]):
        return self.of_add(u, self.add_of(u, mid), claims)

    def of_add(self, u: str, add, claims: list[str]):
        """The Add's ids and ChunkVectors; the assistant sentences embedded are those `claims` can echo (as E1)."""
        key = (u, add, tuple(sorted(set(claims))))
        if key not in self.cache:
            ids = self.by_add[u][add]
            contents = [self.msgs[u][i]["content"] for i in ids]
            roles = [self.msgs[u][i]["role"] for i in ids]
            gates = [G.gate_message(c, r) for c, r in zip(contents, roles)]
            self.cache[key] = (ids, EV.prepare(contents, roles, gates, self.emb, list(claims)))
        return self.cache[key]


def score_claim(cv, vec, kind: str) -> dict:
    stand = cv.standing or [False] * len(cv.roles)
    facts = [kind in EV.FACT_KINDS or (kind == "intent" and not stand[i]) for i in range(len(cv.roles))]
    sc = EV.message_scores(cv, vec, facts_only=facts)
    sc_all = EV.message_scores(cv, vec)
    user = [i for i, r in enumerate(cv.roles) if r != "assistant"]
    cit = [i for i in user if EV.citable(cv.acts[i], kind, cv.standing[i] if cv.standing else False)]
    asst = [i for i, r in enumerate(cv.roles) if r == "assistant"]
    best = max(cit, key=lambda i: sc[i]) if cit else None
    return {"sc": sc, "sc_all": sc_all, "best": best, "best_score": sc[best] if best is not None else -1.0,
            "best_user_any": max((sc_all[i] for i in user), default=-1.0),
            "best_assistant": max((sc_all[i] for i in asst), default=-1.0)}


def user_names(dump: dict) -> list[str]:
    n = dump.get("user_name")
    return [n] if n else []


def calibrate(emb, chunks: Chunks, users: list[str]) -> list[dict]:
    rows = []
    for store_name in ("p2", "b1"):
        dumps = ST.load_store_dir(ST.ROOT / ST.STORE_SETS[store_name], users=users)
        for u, dump in dumps.items():
            msgs = chunks.msgs[u]
            mems = [m for m in ST.live(dump) if len(ST.user_evidence(m, msgs)) == 1]
            rng = random.Random(1)
            mems = rng.sample(mems, min(60, len(mems)))
            names = user_names(dump)
            by_add = defaultdict(list)
            for m in mems:
                by_add[chunks.add_of(u, ST.base_id(ST.user_evidence(m, msgs)[0]))].append(m["text"])
            for m in mems:
                cited = ST.base_id(ST.user_evidence(m, msgs)[0])
                ids, cv = chunks.of_message(u, cited, by_add[chunks.add_of(u, cited)])
                if cited not in ids:
                    continue
                ci = ids.index(cited)
                kind = m.get("kind") or "fact"
                kind = kind if kind in ("fact", "preference", "event", "intent") else "fact"
                texts = {"asis": m["text"], "fp": EV.first_person(m["text"], names)}
                V = emb.embed(list(texts.values()))
                row = {"store": store_name, "user": u, "mid": m["mid"], "kind": kind,
                       "n_user": sum(1 for r in cv.roles if r != "assistant"), "cited_act": cv.acts[ci]}
                for (variant, text), v in zip(texts.items(), V):
                    s = score_claim(cv, v, kind)
                    row[variant] = {"pos": s["sc"][ci], "pos_all": s["sc_all"][ci], "best_score": s["best_score"],
                                    "top1": s["best"] == ci, "best_user_any": s["best_user_any"],
                                    "best_assistant": s["best_assistant"]}
                user_idx = [i for i, r in enumerate(cv.roles) if r != "assistant"]
                asst_idx = [i for i, r in enumerate(cv.roles) if r == "assistant"]
                row["tokens"] = EV.assistant_only_tokens(m["text"], [cv.texts[i] for i in user_idx],
                                                         [cv.texts[i] for i in asst_idx],
                                                         set(" ".join(names).lower().split()))
                rows.append(row)
    return rows


def dropped(r: dict, tau: float, strong: float, margin: float, tokens: bool = True) -> str | None:
    """The drop rule of EV.pick, on a stored row."""
    s, a = r["best_score"], r["best_assistant"]
    if s < tau:
        if a >= tau and a >= max(s, r["best_user_any"]) + margin:
            return "assistant-sourced (cosine)"
        return "gated source" if r["best_user_any"] >= tau else "no supporting user message"
    if s < strong and a >= s + margin:
        return "assistant-sourced (cosine)"
    if tokens and r.get("tokens"):
        return "assistant-sourced (tokens)"
    return None


def summarise(rows: list[dict]) -> dict:
    out = {"users": sorted({r["user"] for r in rows}), "n": len(rows)}
    for st in ("p2", "b1", "all"):
        R = [r for r in rows if st == "all" or r["store"] == st]
        if not R:
            continue
        d = {"n": len(R), "cited_act": dict(Counter(r["cited_act"] for r in R)),
             "token_check_fires": round(float(np.mean([bool(r["tokens"]) for r in R])), 3)}
        for variant in ("asis", "fp"):
            pos = np.array([r[variant]["pos"] for r in R])
            multi = [r for r in R if r["n_user"] >= 2]
            v = {"pos_percentiles": {p: round(float(np.percentile(pos, p)), 3) for p in (2, 5, 10, 25, 50)},
                 "top1_multi": round(float(np.mean([r[variant]["top1"] for r in multi])), 3) if multi else None,
                 "multi_n": len(multi)}
            for tau in TAUS:
                v[f"kept_at_{tau}"] = round(float(np.mean([dropped(dict(r[variant], tokens=r["tokens"]), tau, 0.80,
                                                                   0.08, False) is None for r in R])), 3)
            grid = {}
            for tau in (0.58, 0.62, 0.65):
                for strong in (0.75, 0.80, 0.85):
                    for margin in (0.05, 0.08, 0.12):
                        c = Counter(dropped(dict(r[variant], tokens=r["tokens"]), tau, strong, margin) or "kept"
                                    for r in R)
                        grid[f"tau{tau}_strong{strong}_margin{margin}"] = {k: round(n / len(R), 3)
                                                                             for k, n in c.most_common()}
            v["drop_grid"] = grid
            d[variant] = v
        out[st] = d
    return out


# ------------------------------------------------------------------------------------------------ E0 regression
def e0_regression(emb, chunks: Chunks, tau: float, strong: float, margin: float) -> dict:
    speech = L.load("speech_acts")["messages"]
    attrib = L.load("attribution")["items"]
    res = {"params": {"tau": tau, "strong": strong, "margin": margin}, "assertion": [], "non_assertion": [],
           "attribution": []}

    def run(u: str, anchor: dict, labelled_msgs: list[str], kind_default: str = "fact") -> dict:
        m = ST.named_memory(anchor["store"], u, anchor["mid"])
        if m is None:
            return {"missing": True}
        ev_msg = ST.base_id(labelled_msgs[0])
        ids, cv = chunks.of_message(u, ev_msg, [m["text"]])
        kind = m.get("kind") or kind_default
        kind = kind if kind in ("fact", "preference", "event", "intent") else "fact"
        dump = ST._named_store(anchor["store"], u) or {}
        names = user_names(dump)
        text = EV.first_person(m["text"], names)
        v = emb.embed([text])[0]
        p = EV.pick(cv, v, kind, m["text"], ignore=set(" ".join(names).lower().split()), tau=tau, strong=strong,
                    margin=margin)
        cited = [ids[i] for i in p.evidence]
        return {"anchor": f"{anchor['store']}:{anchor['mid']}", "kind": kind, "dropped": p.dropped,
                "cites_labelled": any(ST.base_id(x) in {ST.base_id(y) for y in labelled_msgs} for x in cited),
                "score": round(p.score, 3), "best_assistant": round(p.best_assistant, 3), "tokens": p.tokens,
                "act": cv.acts[ids.index(ev_msg)] if ev_msg in ids else None}

    for r in speech:
        if r["label"] == "assertion":
            for a in r["anchors_assertion"]:
                res["assertion"].append({"id": r["id"], "user": r["user"], **run(r["user"], a, [r["message"]])})
        elif r["label"] == "non-assertion":
            for a in r["anchors_non_assertion"]:
                res["non_assertion"].append({"id": r["id"], "user": r["user"], "subtype": r["subtype"],
                                             **run(r["user"], a, [r["message"]])})
    for it in attrib:
        res["attribution"].append({"user": it["user"], **run(it["user"], it["anchor"], it["user_evidence"]
                                                             or it["evidence"])})

    def rate(xs, ok):
        xs = [x for x in xs if not x.get("missing")]
        return {"n": len(xs), "ok": sum(1 for x in xs if ok(x))}
    res["summary"] = {
        "assertion_kept_citing_labelled": rate(res["assertion"], lambda x: not x["dropped"] and x["cites_labelled"]),
        "assertion_kept": rate(res["assertion"], lambda x: not x["dropped"]),
        "non_assertion_not_reproduced": rate(res["non_assertion"],
                                             lambda x: x["dropped"] or not x["cites_labelled"]),
        "attribution_dropped": rate(res["attribution"], lambda x: bool(x["dropped"])),
        "drop_reasons": dict(Counter(x.get("dropped") or "kept" for k in ("assertion", "non_assertion", "attribution")
                                     for x in res[k] if not x.get("missing")))}
    return res


# ------------------------------------------------------------------------------------------------ same thing
def thing_calibration(users: list[str]) -> dict:
    """The in-slot "same thing?" check (tam/typed/thing.py) on E0's same-thing labels of the calibration users only
    (anchors: the labelled memories of the store each judgment was made on), and on their knowledge-update /
    contradiction pairs (P2 memories citing side A and side B in one slot: the check must call them the same)."""
    from tam.typed import thing as TH
    same = [p for p in L.load("same_thing")["pairs"] if p["user"] in set(users) and p["label"] != "disputed"]
    rows = []
    for p in same:
        j = p["judgments"][0]
        a, b = ST.named_memory(j["store"], p["user"], j["a_mid"]), ST.named_memory(j["store"], p["user"], j["b_mid"])
        if a is None or b is None:
            continue
        name = (ST._named_store(j["store"], p["user"]) or {}).get("user_name")
        res = []
        for m in (a, b):
            slot = ST.slot_of(m)
            subj, _, att = slot.partition("|")
            res.append(TH.residual(m["text"], subj.replace("_", " "), att.split("=")[0].replace("_", " "),
                                   str(m.get("value") or ""), name))
        rows.append({"id": p["id"], "label": p["label"], "same_slot": ST.slot_of(a) == ST.slot_of(b),
                     "j": round(TH.jaccard(*res), 3), "empty": not res[0] or not res[1]})
    rel = [p for p in L.load("relation_pairs")["pairs"] if p["user"] in set(users)]
    p2 = ST.load_store_dir(ST.ROOT / ST.STORE_SETS["p2"], users=users)
    msgs = ST.load_messages(users)
    krows = []
    for p in rel:
        d = p2.get(p["user"])
        if not d:
            continue
        mems = ST.live(d)
        A = [m for m in mems if {ST.base_id(e) for e in m["evidence"]} & {ST.base_id(x) for x in p["side_a"]}]
        B = [m for m in mems if {ST.base_id(e) for e in m["evidence"]} & {ST.base_id(x) for x in p["side_b"]}]
        pairs = [(x, y) for x in A for y in B if ST.slot_of(x) == ST.slot_of(y) and x["mid"] != y["mid"]]
        if not pairs:
            continue
        best = 0.0
        for x, y in pairs:
            subj, _, att = ST.slot_of(x).partition("|")
            rx = TH.residual(x["text"], subj.replace("_", " "), att.replace("_", " "), str(x.get("value") or ""),
                             d.get("user_name"))
            ry = TH.residual(y["text"], subj.replace("_", " "), att.replace("_", " "), str(y.get("value") or ""),
                             d.get("user_name"))
            best = max(best, 1.0 if (not rx or not ry) else TH.jaccard(rx, ry))
        krows.append({"id": p["id"], "kind": p["kind"], "best_j": round(best, 3)})
    out = {"users": users, "n_labels": len(rows), "n_relation_pairs_in_one_p2_slot": len(krows), "thresholds": {}}
    for th in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
        sm = [r for r in rows if r["label"] == "same"]
        ns = [r for r in rows if r["label"] != "same"]
        call = lambda r: r["empty"] or r["j"] >= th  # noqa: E731
        out["thresholds"][th] = {
            "same_called_same": f"{sum(call(r) for r in sm)}/{len(sm)}",
            "not_same_called_different": f"{sum(not call(r) for r in ns)}/{len(ns)}",
            "in_one_slot: same_called_same": f"{sum(call(r) for r in sm if r['same_slot'])}/"
                                             f"{sum(1 for r in sm if r['same_slot'])}",
            "in_one_slot: not_same_called_different": f"{sum(not call(r) for r in ns if r['same_slot'])}/"
                                                      f"{sum(1 for r in ns if r['same_slot'])}",
            "relation_pairs_called_same": f"{sum(1 for r in krows if r['best_j'] >= th)}/{len(krows)}"}
    out["rows"] = rows
    out["relation_rows"] = krows
    return out


def main(argv) -> int:
    if "--thing" in argv:
        res = thing_calibration(calib_users())
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "thing.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "relation_rows")}, indent=1))
        return 0
    from tam.models import Embedder
    emb = Embedder()
    users = calib_users()
    speech_users = {r["user"] for r in L.load("speech_acts")["messages"]}
    attrib_users = {it["user"] for it in L.load("attribution")["items"]}
    msgs = ST.load_messages(set(users) | speech_users | attrib_users)
    chunks = Chunks(msgs, emb)
    OUT.mkdir(parents=True, exist_ok=True)
    if "--e0-only" not in argv:
        rows = calibrate(emb, chunks, users)
        (OUT / "evidence_rows.json").write_text(json.dumps(rows, indent=0))
        summary = summarise(rows)
        (OUT / "evidence.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps({k: (v if k in ("users", "n") else {kk: vv for kk, vv in v.items() if kk not in ("asis", "fp")}
                              | {var: {kk: vv for kk, vv in v[var].items() if kk != "drop_grid"}
                                 for var in ("asis", "fp")})
                          for k, v in summary.items()}, indent=1))
    res = e0_regression(emb, chunks, EV.TAU, EV.STRONG, EV.MARGIN)
    (OUT / "e0.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
