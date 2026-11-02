"""N1 data: the three store sets and their labelled pairs (read-only inputs).

* **b1**: B1's local Qwen extraction of the 20 BEAM 100K users (runs/typed/b1/sample), T1's pseudo-tags ("text":
  key words + content nouns of the text). Pairs: BEAM's 80 labelled knowledge-update / contradiction pairs.
* **p2**: P2's gpt-4o-mini extraction of the same 20 users (runs/typed/p2/stores/beam_100k_*), the model's real tags
  (tam/typed/tagged.py "real": each tag as a phrase plus its words). Pairs: the same 80.
* **lme**: P2's extraction of the 78 LongMemEval-S knowledge-update users (real tags). Pairs: one per question
  with has_answer evidence in two sessions (side A = the evidence turns of the earlier session, side B = the later
  one, by session timestamp); a question whose evidence sits in one session with two or more turns gives the
  earlier turn vs the later turns; questions without evidence (abstention) are left out.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from tam import config
from tam.onto import metrics as OM
from tam.tags import derive as D
from tam.typed import tagged as TG

ROOT = Path(__file__).resolve().parents[2]
B1 = ROOT / "runs/typed/b1/sample"
P2 = ROOT / "runs/typed/p2/stores"
SETS = ("b1", "p2", "lme")


def conv_no(uid: str) -> int:
    """Split key for the honest dev / test split: BEAM conv number, LongMemEval question number."""
    return int(uid.rsplit("-", 1)[1]) if "conv-" in uid else int(uid.rsplit(":q", 1)[1])


def live(dump: dict) -> list[dict]:
    dead = {x for r in dump.get("retractions", []) for x in r["memories"]}
    return [m for m in dump["memories"] if m["mid"] not in dead]


def load_dumps(which: str) -> dict[str, dict]:
    if which == "b1":
        root, prefix = B1, "beam_100k_"
    elif which == "p2":
        root, prefix = P2, "beam_100k_"
    elif which == "lme":
        root, prefix = P2, "longmemeval_s_"
        ku = set(lme_ku_users())
    else:
        raise ValueError(which)
    out = {}
    for p in sorted(root.iterdir()):
        if not (p.is_dir() and p.name.startswith(prefix) and (p / "store.json").exists()):
            continue
        uid = p.name.replace(prefix, prefix[:-1] + ":", 1)
        if which == "lme" and uid not in ku:
            continue
        out[uid] = json.loads((p / "store.json").read_text())
    return dict(sorted(out.items(), key=lambda kv: conv_no(kv[0])))


def base_tags(which: str, dump: dict, variant: Optional[str] = None) -> dict[str, list[str]]:
    """mid -> the store set's own tags (b1: T1 pseudo 'text'; p2 / lme: the model's 'real' tags)."""
    if which == "b1":
        return D.user_tag_sets(dump, variant or "text")
    return TG.tag_sets(dump, variant or "real")


# ------------------------------------------------------------------------------------------------ pairs
def _questions_lme() -> list[dict]:
    p = config.DATA_DIR / "prepared/longmemeval_s/questions.jsonl"
    return [json.loads(line) for line in p.open(encoding="utf-8")]


def lme_ku_users() -> list[str]:
    return sorted({q["user_id"] for q in _questions_lme() if q["category"] == "knowledge-update"}, key=conv_no)


def _session_times(users: set[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    p = config.DATA_DIR / "prepared/longmemeval_s/adds.jsonl"
    with p.open(encoding="utf-8") as f:
        for line in f:
            i = line.find('"user_id": "')
            uid = line[i + 12: line.find('"', i + 12)]
            if uid not in users:
                continue
            a = json.loads(line)
            ts = [m.get("timestamp") for m in a["messages"] if m.get("timestamp") is not None]
            if ts:
                out[a["session_id"]] = min(out.get(a["session_id"], ts[0]), min(ts))
    return out


def lme_pairs(users: list[str]) -> list[OM.Pair]:
    qs = [q for q in _questions_lme() if q["category"] == "knowledge-update" and q["user_id"] in set(users)]
    stime = _session_times(set(users))
    out = []
    for q in qs:
        ev = q["evidence"]
        if not ev:
            continue
        by_s = defaultdict(list)
        for e in ev:
            by_s[e.rsplit(":", 1)[0]].append(e)
        sess = sorted(by_s, key=lambda s: (stime.get(s, 0), int(s.rsplit(":s", 1)[1])))
        if len(sess) >= 2:
            a, b = by_s[sess[0]], [e for s in sess[1:] for e in by_s[s]]
        else:
            turns = sorted(by_s[sess[0]], key=lambda e: int(e.rsplit(":t", 1)[1]))
            if len(turns) < 2:
                continue
            a, b = turns[:1], turns[1:]
        out.append(OM.Pair(q["qa_id"], q["user_id"], "knowledge_update", a, b, q["query"],
                           {"sessions": sess, "answer": q["answer"]}))
    return out


def pairs_for(which: str, users: list[str]) -> list[OM.Pair]:
    if which in ("b1", "p2"):
        return OM.beam_pairs("beam_100k", users)
    return lme_pairs(users)


# ------------------------------------------------------------------------------------------------ embeddings
def uncached(emb, texts: list[str]) -> int:
    """How many distinct texts the cached Embedder would have to embed."""
    if not emb._cache:
        return len(set(texts))
    from tam.models import EmbeddingCache
    keys = list({EmbeddingCache.key(emb.model, emb.dims, t) for t in set(texts)})
    return len(keys) - len(emb._cache.get_many(keys))


def embed_map(emb, texts, progress: bool = False) -> dict[str, np.ndarray]:
    texts = sorted(set(texts))
    v = emb.embed(texts, progress=progress)
    return {t: v[i] for i, t in enumerate(texts)}


def reachable_synsets(lex, sets: list[str], max_senses: int = 3) -> tuple[set[str], set[str]]:
    """Synsets reachable from the store sets' tags: the first `max_senses` synsets (all parts of speech) of every
    tag's WordNet lemma and of every WordNet noun collocation in the memory texts; and the tags themselves."""
    from tam.lex.match import NounSenseIndex, SenseIndex
    from tam.lex.normalize import Collocations, Normaliser
    N, C = Normaliser(lex), Collocations(lex)
    si = SenseIndex(lex, max_senses)
    sin = NounSenseIndex(lex, max_senses)
    syn, tags = set(), set()
    for w in sets:
        for x in load_dumps(w).values():
            bt = base_tags(w, x)
            for m in live(x):
                for t in bt[m["mid"]]:
                    tags.add(t)
                    lt = N(t, "lemma")
                    syn.update(si.senses(lt))
                    syn.update(sin.senses(lt))
                for c in C.find(m["text"]):
                    syn.update(si.senses(c))
    return syn, tags
