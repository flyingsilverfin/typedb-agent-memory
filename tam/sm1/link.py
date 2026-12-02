"""SM1 candidate 1: the strong model as link judge. (a) LINK-J: label the blind-reviewed E2 pairs with E2's rubric;
(b) LINK-R: for each labelled BEAM update/contradiction pair, rank earlier memories for the later statement."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from tam.bench import stores as ST
from tam.sm1.lib import ROOT

E2B = ROOT / "runs/e2/blind"
E1_STORES = ROOT / "runs/e1/v5_final_all"
POOL_N = 30
MAX_QUERY_MEMS = 3
RANK_KEEP = 5
LABELS = ("update", "restatement", "addition", "contradiction", "different", "unclear")


def parse_pairs_md(path: Path) -> dict:
    """item id -> the review block exactly as the annotators saw it (two statements with excerpts)."""
    txt = path.read_text()
    parts = re.split(r"^## (E\d+)\s*$", txt, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


def blind_truth() -> dict:
    """item -> dict(stratum, kind, A, B, strict_right). strict_right: both annotators gave the link's own right label
    (update for a supersession, contradiction for a conflict) - E2's 'stricter of two'."""
    key = json.loads((E2B / "key.json").read_text())["items"]
    la = json.loads((E2B / "labels_A.json").read_text())
    lb = json.loads((E2B / "labels_B.json").read_text())
    out = {}
    for k, v in key.items():
        a, b = la[k][0], lb[k][0]
        want = {"supersession": "update", "conflict": "contradiction"}.get(v["kind"])
        out[k] = {"stratum": v["stratum"], "kind": v["kind"], "A": a, "B": b, "user": v.get("user"),
                  "known_label": v.get("known_label"),
                  "strict_right": bool(want and a == want and b == want)}
    return out


JUDGE_SYSTEM_TAIL = ("\n\nReply with a JSON object only: {\"label\": \"<one of update, restatement, addition, contradiction, "
                     "different, unclear>\", \"reason\": \"<one short sentence>\"}")


def judge_messages(block: str) -> list:
    rub = (E2B / "rubric.md").read_text()
    rub = rub.split("Write a JSON object", 1)[0].rstrip()
    return [{"role": "system", "content": rub + JUDGE_SYSTEM_TAIL}, {"role": "user", "content": block}]


def parse_label(text: str):
    try:
        d = json.loads(text)
        lab = str(d.get("label", "")).strip().lower()
    except Exception:  # noqa: BLE001
        m = re.search(r"\b(update|restatement|addition|contradiction|different|unclear)\b", text.lower())
        lab = m.group(1) if m else ""
    return lab if lab in LABELS else None


# ------------------------------------------------------------------------------------------------ LINK-R
def _ev(m: dict) -> set:
    return set(m["evidence"]) | {ST.base_id(e) for e in m["evidence"]}


def citing(mems: list, ids) -> list:
    ids = set(ids) | {ST.base_id(i) for i in ids}
    return [i for i, m in enumerate(mems) if _ev(m) & ids]


def beam_pairs(dataset: str = "beam_100k") -> list:
    d = json.loads((ROOT / "bench/extraction/relation_pairs.json").read_text())["pairs"]
    return [p for p in d if p["dataset"] == dataset]


def build_pools(emb, dataset: str = "beam_100k") -> list:
    """For every BEAM pair with memories on both sides: query memories (<= 3 citing side B), pool = top POOL_N earlier
    memories by cosine (not citing side B, recorded no later than the query), flag of which pool memories cite side A.
    Rows hold dataset text (memory texts): var/sm1 only."""
    pairs = beam_pairs(dataset)
    dumps = ST.load_store_dir(E1_STORES, users={p["user"] for p in pairs})
    out = []
    texts = sorted({m["text"] for d in dumps.values() for m in ST.live(d)})
    vec = dict(zip(texts, emb.embed(texts)))
    for p in pairs:
        d = dumps.get(p["user"])
        row = {"id": p["id"], "user": p["user"], "kind": p["kind"], "split": p["split"], "covered": False, "queries": []}
        if d:
            mems = ST.live(d)
            A, B = citing(mems, p["side_a"]), citing(mems, p["side_b"])
            row["covered"] = bool(A) and bool(B)
            row["n_a"], row["n_b"] = len(A), len(B)
            if row["covered"]:
                bset = set(B)
                for bi in sorted(B, key=lambda i: mems[i]["mid"])[:MAX_QUERY_MEMS]:
                    q = mems[bi]
                    qv = vec[q["text"]]
                    cand = [(float(vec[m["text"]] @ qv), i) for i, m in enumerate(mems)
                            if i not in bset and i != bi and (m.get("recorded_at") or "") <= (q.get("recorded_at") or "~")]
                    cand.sort(key=lambda x: -x[0])
                    top = cand[:POOL_N]
                    row["queries"].append({
                        "q_mid": q["mid"], "q_text": q["text"], "q_date": (q.get("recorded_at") or "")[:10],
                        "pool": [{"mid": mems[i]["mid"], "text": mems[i]["text"], "date": (mems[i].get("recorded_at") or "")[:10],
                                  "cos": round(c, 4), "is_a": i in set(A)} for c, i in top],
                        "a_in_pool": any(i in set(A) for _, i in top),
                        "cos_rank_of_a": next((r for r, (_, i) in enumerate(cand, 1) if i in set(A)), None)})
        out.append(row)
    return out


RANK_SYSTEM = ("You link a later statement about a person to the earlier statement it updates or contradicts. You get one LATER "
               "statement and a numbered list of EARLIER statements about the same person. The earlier statement you want is about "
               "exactly the same thing and the same property as the later one (the same budget, deadline, count, plan, preference), "
               "and the later one changes its value, replaces it, or cannot be true together with it. Related statements about a "
               "different thing or an additional instance do not count. Rank up to 5 earlier statements, best first. If none "
               "qualifies, return an empty list. Reply with JSON only: {\"ranking\": [numbers]}")


def rank_messages(q: dict) -> list:
    lines = ["[%d] (%s) %s" % (i, c["date"], c["text"]) for i, c in enumerate(q["pool"], 1)]
    user = "LATER statement (%s): %s\n\nEARLIER statements:\n%s\n\nJSON:" % (q["q_date"], q["q_text"], "\n".join(lines))
    return [{"role": "system", "content": RANK_SYSTEM}, {"role": "user", "content": user}]


def parse_ranking(text: str, n: int) -> list:
    try:
        d = json.loads(text)
        ids = d.get("ranking", []) if isinstance(d, dict) else d
    except Exception:  # noqa: BLE001
        ids = [int(x) for x in re.findall(r"\d+", text)]
    out = []
    for x in ids:
        try:
            k = int(x)
        except Exception:  # noqa: BLE001
            continue
        if 1 <= k <= n and k not in out:
            out.append(k)
    return out[:RANK_KEEP]


def pair_rank(row: dict, model_rankings: dict | None) -> float:
    """Best rank of an A-citing memory over the pair's query memories; ranking = model's picks then cosine order.
    model_rankings None = pure cosine. Not covered = inf; A outside the pool = inf."""
    best = float("inf")
    for q in row["queries"]:
        pool = q["pool"]
        order = list(range(1, len(pool) + 1))
        if model_rankings is not None:
            picks = model_rankings.get(q["q_mid"], [])
            order = picks + [i for i in order if i not in picks]
        for r, i in enumerate(order, 1):
            if pool[i - 1]["is_a"]:
                best = min(best, r)
                break
    return best


def summarise(ranks: list) -> dict:
    r = np.array(ranks, float)
    return {"n": len(r), "r_at_1": float((r <= 1).mean()), "r_at_5": float((r <= 5).mean()),
            "mrr": float(np.where(np.isfinite(r), 1.0 / r, 0.0).mean())}
