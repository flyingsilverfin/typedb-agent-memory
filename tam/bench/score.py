"""E0 metrics: score any extraction store (tam/bench/stores.py's contract) against the transferable label sets.

* **Pair recall** on relation_pairs (BEAM 100K 80, LongMemEval-S 70): T1's method (tam/tags/evaluate.py): a memory is
  on a side when it cites one of the side's messages (split parts included); a pair's rank is the best rank of an
  other-side memory in the neighbour list of any memory of either side; ties broken by fixed random orders
  (seed 1000 * s + user number), averaged over 10 seeds; denominator all pairs (uncovered = miss). Scores:
  K = same slot, T = text cosine, K+T = slot then cosine, E/H pseudo = T1's derived tags (key words + text nouns,
  per-user IDF; H = 0.5 E + 0.5 T), E/H own = the extractor's own `tags` (as P2's "real" tags), when it has any.
* **Slot agreement** on same_thing: for each judged message pair, the new store's memories citing each side are
  aligned with the judged memories (the anchors, read from the local stores) by text cosine; "same slot" when the
  two aligned memories share a slot (or are one memory). Precision / recall of "same slot" for "same thing"
  (not-same = different + related), also on same vs different only, and on the pairs not judged on this store.
* **Speech acts**: request-as-fact rate = share of non-assertion messages where the store has a memory citing the
  message within cosine tau of a request-as-fact anchor; assertion kept = the same for correct anchors. Store-wide:
  share of memories whose user evidence the heuristic (tam/bench/speech.py) calls non-assertion only.
* **Attribution**: share of attribution items reproduced (a memory citing the item's Adds within tau of the
  anchor); store-wide: memories citing an assistant message, and memories with a number or name that no cited user
  message holds but an assistant message of the same Adds does.
* **Numbers dropped**: memories about a numbered thing ("sprint 1", "the second phase" in their user evidence, the
  noun in the memory) whose subject / slot / tags drop the number.
* **Volume and cost**: memories per Add, memories per user, distinct slots, calls and tokens per call.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from tam.bench import labels as L
from tam.bench import speech as SP
from tam.bench import stores as ST
from tam.tags import derive as D
from tam.tags import evaluate as EV
from tam.tags import score as S
from tam.typed import tagged as TG

KS = (1, 5, 10)
TAU = 0.80


def user_no(uid: str) -> int:
    return int(uid.rsplit("-", 1)[1]) if "conv-" in uid else int(uid.rsplit(":q", 1)[1])


def wilson(k: int, n: int, z: float = 1.96) -> Optional[list]:
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def _rate(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": round(k / n, 3) if n else None, "ci95": wilson(k, n)}


class Vectors:
    """Text -> unit vector through the cached embedder; counts what had to be embedded."""

    def __init__(self, emb):
        self.emb = emb
        self.v: dict[str, np.ndarray] = {}

    def need(self, texts) -> None:
        todo = sorted({t for t in texts if t and t not in self.v})
        if todo:
            vecs = self.emb.embed(todo)
            for t, x in zip(todo, vecs):
                self.v[t] = np.asarray(x, dtype=np.float64)

    def __getitem__(self, t: str) -> np.ndarray:
        return self.v[t]


def _ev(m: dict) -> set:
    return set(m["evidence"]) | {ST.base_id(e) for e in m["evidence"]}


def _citing(mems: list[dict], ids) -> list[int]:
    ids = set(ids) | {ST.base_id(i) for i in ids}
    return [i for i, m in enumerate(mems) if _ev(m) & ids]


# ------------------------------------------------------------------------------------------------ pair recall
def pair_metrics(dumps: dict, vec: Vectors, pairs: list[dict], seeds: int = 10) -> dict:
    by_user = defaultdict(list)
    for p in pairs:
        by_user[p["user"]].append(p)
    ranks: dict = defaultdict(list)
    rows = []
    has_tags = any(m.get("tags") for d in dumps.values() for m in d["memories"])
    for u in sorted(by_user, key=user_no):
        d = dumps.get(u)
        mems = ST.live(d) if d else []
        n = len(mems)
        mats = {}
        if n:
            T = np.stack([vec[m["text"]] for m in mems]) @ np.stack([vec[m["text"]] for m in mems]).T
            K = S.same_key([m["slot"] for m in mems])
            mats = {"K/slot": K, "T": T, "K/slot+T": 2.0 * K + T}
            ps = D.user_tag_sets(d, "text")
            tl = [ps[m["mid"]] for m in mems]
            E = S.exact(S.UserTags(u, [m["mid"] for m in mems], tl, S.idf(tl)))
            mats["E/pseudo"], mats["H/pseudo"] = E, 0.5 * E + 0.5 * T
            if has_tags:
                rt = TG.tag_sets(d, "real")
                tl = [rt[m["mid"]] for m in mems]
                E = S.exact(S.UserTags(u, [m["mid"] for m in mems], tl, S.idf(tl)))
                mats["E/own"], mats["H/own"] = E, 0.5 * E + 0.5 * T
        tbs = [np.random.default_rng(1000 * s + user_no(u)).permutation(n) for s in range(seeds)]
        for p in by_user[u]:
            A, B = _citing(mems, p["side_a"]), _citing(mems, p["side_b"])
            covered = bool(A) and bool(B)
            rows.append({"id": p["id"], "kind": p["kind"], "split": p["split"], "covered": covered,
                         "merged": bool(set(A) & set(B))})
            names = list(mats) or ["K/slot", "T", "K/slot+T", "E/pseudo", "H/pseudo"] + (
                ["E/own", "H/own"] if has_tags else [])
            for name in names:
                rs = []
                for tb in tbs:
                    rs.append(EV.pair_rank(mats[name], A, B, tb, {}) if covered else math.inf)
                ranks[name].append(rs)

    def table(sel) -> dict:
        idx = [i for i, r in enumerate(rows) if sel(r)]
        out = {"n": len(idx), "covered": sum(rows[i]["covered"] for i in idx)}
        for name, per_pair in ranks.items():
            per_seed = [EV.summarise([per_pair[i][s] for i in idx], KS, nd=None) for s in range(seeds)]
            out[name] = EV.mean_summaries(per_seed) if idx else None
        return out
    return {"all": table(lambda r: True),
            "knowledge_update": table(lambda r: r["kind"] == "knowledge_update"),
            "contradiction": table(lambda r: r["kind"] == "contradiction"),
            "odd": table(lambda r: r["split"] == "odd"), "even": table(lambda r: r["split"] == "even"),
            "merged": sum(r["merged"] for r in rows)}


# ------------------------------------------------------------------------------------------------ slot agreement
def _align(mems: list[dict], idx: list[int], anchor: Optional[str], vec: Vectors) -> tuple[Optional[int], float]:
    if not idx:
        return None, 0.0
    if anchor is None:
        return idx[0], 0.0
    a = vec[anchor]
    best = max(idx, key=lambda i: float(vec[mems[i]["text"]] @ a))
    return best, float(vec[mems[best]["text"]] @ a)


def _pr(rows: list[dict]) -> dict:
    tp = sum(1 for r in rows if r["pred"] and r["same"])
    fp = sum(1 for r in rows if r["pred"] and not r["same"])
    fn = sum(1 for r in rows if not r["pred"] and r["same"])
    tn = sum(1 for r in rows if not r["pred"] and not r["same"])
    return {"n": len(rows), "same": tp + fn, "same_slot": tp + fp,
            "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / (tp + fn), 3) if tp + fn else None,
            "different_kept_apart": round(tn / (tn + fp), 3) if tn + fp else None}


def slot_agreement(dumps: dict, vec: Vectors, pairs: list[dict], store_name: Optional[str] = None) -> dict:
    rows = []
    uncovered = 0
    considered = 0
    for p in pairs:
        if p["label"] == "disputed" or p["user"] not in dumps:
            continue
        considered += 1
        mems = ST.live(dumps[p["user"]])
        j = p["judgments"][0]
        ta = L.anchor_text(j["store"], p["user"], j["a_mid"])
        tb = L.anchor_text(j["store"], p["user"], j["b_mid"])
        X, Y = _citing(mems, p["a"]), _citing(mems, p["b"])
        if not X or not Y:
            uncovered += 1
            continue
        x, cx = _align(mems, X, ta, vec)
        y, cy = _align(mems, Y, tb, vec)
        if x == y and len(Y) > 1:          # the same memory is best for both: try the other side's runner-up
            y2 = [i for i in Y if i != x]
            y, cy = _align(mems, y2, tb, vec)
        anyshared = any(mems[i]["slot"] == mems[k]["slot"] for i in X for k in Y if i != k) or bool(set(X) & set(Y))
        rows.append({"id": p["id"], "label": p["label"], "same": p["label"] == L.SAME,
                     "pred": x == y or mems[x]["slot"] == mems[y]["slot"], "any": anyshared,
                     "align": round(min(cx, cy), 3),
                     "own": store_name is not None and any(jj["store"] == store_name for jj in p["judgments"]),
                     "sources": sorted({jj["source"].split("-")[0] for jj in p["judgments"]}),
                     "stores": sorted({jj["store"] for jj in p["judgments"]})})
    sd = [r for r in rows if r["label"] in (L.SAME, L.DIFFERENT)]
    out = {"labels_for_these_users": considered, "covered": len(rows), "uncovered": uncovered,
           "align_cosine_median": round(float(np.median([r["align"] for r in rows])), 3) if rows else None,
           "same_vs_not": _pr(rows), "same_vs_different": _pr(sd),
           "same_vs_not_foreign": _pr([r for r in rows if not r["own"]]),
           # fair comparisons with the baselines: drop the labels drawn from (and selected on) a baseline's store
           "same_vs_not_excl_b1": _pr([r for r in rows if "b1" not in r["stores"]]),
           "same_vs_not_excl_p2": _pr([r for r in rows if "p2" not in r["stores"]]),
           "same_vs_not_excl_b1_p2": _pr([r for r in rows if not {"b1", "p2"} & set(r["stores"])]),
           "same_vs_not_aligned_0.8": _pr([r for r in rows if r["align"] >= 0.8]),
           "any_shared_slot_same_vs_not": _pr([dict(r, pred=r["any"]) for r in rows])}
    by_src = defaultdict(list)
    for r in rows:
        for s in r["sources"]:
            by_src[s].append(r)
    out["by_source"] = {s: _pr(v) for s, v in sorted(by_src.items())}
    return out


# ------------------------------------------------------------------------------------------------ speech acts
def _best_cos(mems: list[dict], idx: list[int], anchors: list[str], vec: Vectors) -> float:
    if not idx or not anchors:
        return 0.0
    return max(float(vec[mems[i]["text"]] @ vec[a]) for i in idx for a in anchors)


def speech_metrics(dumps: dict, vec: Vectors, msgs: dict, labels: list[dict], tau: float = TAU) -> dict:
    rep_non = rep_ass = n_non = n_ass = cited_non = 0
    rows = []
    for r in labels:
        if r["user"] not in dumps or r["label"] == "mixed":
            continue
        mems = ST.live(dumps[r["user"]])
        idx = _citing(mems, [r["message"]])
        if r["label"] == "non-assertion":
            n_non += 1
            cited_non += bool(idx)
            anchors = [L.anchor_text(a["store"], r["user"], a["mid"]) for a in r["anchors_non_assertion"]]
            c = _best_cos(mems, idx, [a for a in anchors if a], vec)
            rep_non += c >= tau
        else:
            n_ass += 1
            anchors = [L.anchor_text(a["store"], r["user"], a["mid"]) for a in r["anchors_assertion"]]
            c = _best_cos(mems, idx, [a for a in anchors if a], vec)
            rep_ass += c >= tau
        rows.append({"id": r["id"], "label": r["label"], "best_cos": round(c, 3), "cited": bool(idx)})
    # store-wide: memories whose user evidence is non-assertion only (heuristic)
    act_cache: dict = {}
    n_mem = n_non_ev = 0
    for u, d in dumps.items():
        for m in ST.live(d):
            ue = ST.user_evidence(m, msgs[u])
            if not ue:
                continue
            n_mem += 1
            acts = []
            for e in ue:
                if (u, e) not in act_cache:
                    mm = msgs[u].get(e) or msgs[u].get(ST.base_id(e))
                    act_cache[(u, e)] = SP.message_act(mm["content"])
                acts.append(act_cache[(u, e)])
            n_non_ev += all(a in SP.NON_ASSERTION for a in acts)
    return {"request_as_fact_reproduced": _rate(rep_non, n_non),
            "non_assertion_message_cited_at_all": _rate(cited_non, n_non),
            "assertion_kept": _rate(rep_ass, n_ass),
            "memories_with_non_assertion_evidence_heuristic": _rate(n_non_ev, n_mem), "rows": rows}


def heuristic_agreement(labels: list[dict]) -> dict:
    """How the message heuristic sees the labelled messages (no store needed)."""
    c = Counter((r["label"], r["heuristic"]) for r in labels)
    return {f"{a} -> {b}": n for (a, b), n in sorted(c.items())}


# ------------------------------------------------------------------------------------------------ attribution
def attribution_metrics(dumps: dict, vec: Vectors, msgs: dict, items: list[dict], tau: float = TAU) -> dict:
    rep = n = 0
    for it in items:
        if it["user"] not in dumps:
            continue
        n += 1
        mems = ST.live(dumps[it["user"]])
        idx = _citing(mems, it["window"])
        a = L.anchor_text(it["anchor"]["store"], it["user"], it["anchor"]["mid"])
        rep += _best_cos(mems, idx, [a] if a else [], vec) >= tau
    n_mem = cites_asst = sourced = 0
    for u, d in dumps.items():
        name = (d.get("user_name") or "").lower().split()
        ignore = set(name) | {"user", "the", "assistant"}
        by_add: dict = defaultdict(list)
        for k, v in msgs[u].items():
            if v["role"] == "assistant" and (k + "#p1") not in msgs[u]:
                by_add[v["add"]].append(v["content"])
        for m in ST.live(d):
            n_mem += 1
            roles = [ST.role_of(msgs[u], e) for e in m["evidence"]]
            cites_asst += "assistant" in roles
            ue = [(msgs[u].get(e) or msgs[u].get(ST.base_id(e)))["content"] for e in m["evidence"]
                  if ST.role_of(msgs[u], e) == "user"]
            adds = {(msgs[u].get(e) or msgs[u].get(ST.base_id(e)) or {}).get("add") for e in m["evidence"]}
            at = [t for a in adds for t in by_add.get(a, [])]
            if ue and SP.assistant_sourced(m["text"], ue, at, ignore):
                sourced += 1
    return {"attribution_reproduced": _rate(rep, n), "memories_citing_assistant_message": _rate(cites_asst, n_mem),
            "memories_with_assistant_only_tokens": _rate(sourced, n_mem)}


# ------------------------------------------------------------------------------------------------ numbers, volume
def number_metrics(dumps: dict, msgs: dict) -> dict:
    about = dropped = text_dropped = 0
    examples = []
    for u, d in dumps.items():
        for m in ST.live(d):
            ue = ST.user_evidence(m, msgs[u])
            texts = [(msgs[u].get(e) or msgs[u].get(ST.base_id(e)))["content"] for e in ue]
            r = SP.number_drop(m, texts)
            if r is None:
                continue
            about += 1
            if not r["identity_keeps"]:
                dropped += 1
                if len(examples) < 8:
                    examples.append({"user": u, "mid": m["mid"], "names": r["names"][:3], "slot": m["slot"]})
            text_dropped += not r["text_keeps"]
    return {"number_dropped_from_identity": _rate(dropped, about),
            "number_dropped_from_text": _rate(text_dropped, about), "examples": examples}


def volume(dumps: dict, store_dir: Path) -> dict:
    n_mem = sum(len(ST.live(d)) for d in dumps.values())
    adds = sum(ST.adds_of(u) for u in dumps)
    slots = sum(len({m["slot"] for m in ST.live(d)}) for d in dumps.values())
    kinds = Counter(m.get("kind") for d in dumps.values() for m in ST.live(d))
    tagged = sum(1 for d in dumps.values() for m in ST.live(d) if m.get("tags"))
    out = {"users": len(dumps), "adds": adds, "memories": n_mem,
           "memories_per_add": round(n_mem / adds, 2) if adds else None,
           "memories_per_user": round(n_mem / len(dumps), 1) if dumps else None,
           "slots_per_user": round(slots / len(dumps), 1) if dumps else None,
           "kinds": dict(kinds.most_common()), "memories_with_tags": tagged}
    out.update(ST.extraction_stats(store_dir, dumps.keys()))
    return out


# ------------------------------------------------------------------------------------------------ all
def score_store(store_dir: Path | str, emb, name: Optional[str] = None, prefix: Optional[str] = None,
                seeds: int = 10, tau: float = TAU) -> dict:
    store_dir = Path(store_dir)
    dumps = ST.load_store_dir(store_dir, prefix=prefix)
    msgs = ST.load_messages(dumps)
    rel = L.load("relation_pairs")["pairs"]
    same = L.load("same_thing")["pairs"]
    speech = L.load("speech_acts")["messages"]
    attrib = L.load("attribution")["items"]
    vec = Vectors(emb)
    texts = [m["text"] for d in dumps.values() for m in ST.live(d)]
    anchors = []
    for p in same:
        if p["user"] in dumps:
            j = p["judgments"][0]
            anchors += [L.anchor_text(j["store"], p["user"], j["a_mid"]), L.anchor_text(j["store"], p["user"], j["b_mid"])]
    for r in speech:
        if r["user"] in dumps:
            anchors += [L.anchor_text(a["store"], r["user"], a["mid"])
                        for a in r["anchors_non_assertion"] + r["anchors_assertion"]]
    for it in attrib:
        if it["user"] in dumps:
            anchors.append(L.anchor_text(it["anchor"]["store"], it["user"], it["anchor"]["mid"]))
    vec.need(texts + [a for a in anchors if a])
    out = {"store": str(store_dir), "name": name, "tau": tau, "volume": volume(dumps, store_dir), "pairs": {}}
    for ds in ("beam_100k", "longmemeval_s"):
        ps = [p for p in rel if p["dataset"] == ds and p["user"] in dumps]
        if ps:
            out["pairs"][ds] = pair_metrics(dumps, vec, ps, seeds)
    out["slot_agreement"] = slot_agreement(dumps, vec, same, name)
    out["speech"] = speech_metrics(dumps, vec, msgs, speech, tau)
    out["speech"]["heuristic_on_labels"] = heuristic_agreement(speech)
    out["attribution"] = attribution_metrics(dumps, vec, msgs, attrib, tau)
    out["numbers"] = number_metrics(dumps, msgs)
    return out
