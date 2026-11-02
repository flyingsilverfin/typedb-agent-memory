"""E0 label sets: every blind label of Stage 3, T1, N1, N2 and the O1 pilot, converted to forms that transfer to a
new extractor because they are attached to dataset messages (and question ids), not to memories.

Sets (bench/extraction/*.json; ids, labels and provenance only, never dataset or memory text):

* **relation_pairs**: BEAM 100K's 80 knowledge_update / contradiction pairs (`source_chat_ids`) and LongMemEval-S's
  70 knowledge-update pairs as N1 defined them (has_answer turns of the earlier evidence session vs the later ones):
  (message set, message set, relation, question id).
* **same_thing**: every judged memory pair (Stage 3 links, T1 / N1 top-1 neighbours, N2 same-slot pairs, N1's
  missed-pair gaps, the O1 pilot's same-slot pairs) as (user-evidence messages of side A, of side B, verdict), with
  every judgment's provenance (source, store set, memory ids, raw label, annotator). Dropped as ambiguous: a side
  with no user message among its evidence, sides that share a message, a memory that cannot be found, and N2's
  "unclear". Verdicts: same (one attribute of one thing: N2 update / restatement / contradiction, Stage 3 links
  not judged different-things, T1 / N1 / O1 "same"), different (N2 different, Stage 3 different-things, T1 / N1
  unrelated, O1 different, gaps not-same), related (T1 / N1 related, N2 addition: both hold, another item).
* **speech_acts**: user messages behind memories labelled request-as-fact (or a pasted transcript taken as the
  user's life) = non-assertion, and behind memories labelled correct = assertion; a message in both is "mixed".
* **attribution**: memories labelled assistant-attributed: their evidence and the Adds they came from.

Each memory-derived label keeps its **anchor** (store set, user, memory id): the scorer reads the anchor memory's
text from the local store to align a new extraction's memories with the judged fact (cosine), so no text is
stored in the label files.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from tam import config
from tam.bench import stores as ST

ROOT = config.REPO_ROOT
RUNS = ROOT / "runs"
DIFFERENT_TAGS = {"different-things"}
DROP_TAGS = {"bad-extraction"}

SAME, DIFFERENT, RELATED = "same", "different", "related"


def conv_split(user_id: str) -> str:
    n = int(user_id.rsplit("-", 1)[1]) if "conv-" in user_id else int(user_id.rsplit(":q", 1)[1])
    return "odd" if n % 2 else "even"


# ------------------------------------------------------------------------------------------------ (a) relations
def relation_pairs() -> list[dict]:
    from tam.lex import data as LD
    from tam.onto import metrics as OM
    out = []
    beam_users = [f"beam_100k:conv-{i}" for i in range(1, 21)]
    for p in OM.beam_pairs("beam_100k", beam_users):
        out.append({"id": p.qa_id, "dataset": "beam_100k", "user": p.user_id, "kind": p.kind,
                    "qa_id": p.qa_id, "side_a": p.side_a, "side_b": p.side_b, "split": conv_split(p.user_id),
                    "source": "BEAM source_chat_ids (" + ", ".join(p.raw) + ")"})
    for p in LD.lme_pairs(LD.lme_ku_users()):
        out.append({"id": p.qa_id, "dataset": "longmemeval_s", "user": p.user_id, "kind": p.kind, "qa_id": p.qa_id,
                    "side_a": p.side_a, "side_b": p.side_b, "split": conv_split(p.user_id),
                    "source": "LongMemEval-S has_answer turns, earlier session vs later (N1)"})
    return out


# ------------------------------------------------------------------------------------------------ judged memory pairs
def _judged_memory_pairs() -> list[dict]:
    """Every judged memory pair: {source, store, user, a, b, raw, verdict, annotator, item}."""
    J: list[dict] = []

    def add(source, store, user, a, b, raw, verdict, annotator="A", item=None):
        J.append({"source": source, "store": store, "user": user, "a": a, "b": b, "raw": raw, "verdict": verdict,
                  "annotator": annotator, "item": item})

    def link_verdict(verdict: str, tag: str) -> Optional[str]:
        if tag in DROP_TAGS:
            return None
        return DIFFERENT if tag in DIFFERENT_TAGS else SAME

    # Stage 3 Phase A links (43)
    for x in json.loads((RUNS / "typed/sample/labels_links.json").read_text()):
        a, b = [s.strip() for s in x["link"].replace("<->", "->").split("->")]
        tag = x.get("tag") or ""
        add("stage3-phaseA-links", "phaseA", x["user"], a, b, f"{x['verdict']}:{tag}", link_verdict(x["verdict"], tag))
    # B0 and B0.2 blind link rounds (controls kept as a second judgment of the same pair)
    for rnd, stores in (("b0", {"new": "b0", "old": "phaseA"}),
                        ("b02", {"v3a": "b02-v3a", "v3b": "b02-v3b", "old": "b0"})):
        labels = json.loads((RUNS / f"typed/{rnd}/labels_blind.json").read_text())["links"]
        key = json.loads((RUNS / f"typed/{rnd}/blind/key.json").read_text())["links"]
        for lid, (verdict, tag) in sorted(labels.items()):
            k = key[lid]
            add(f"stage3-{rnd}-blind-links", stores[k["version"]], k["user"], k["a"], k["b"], f"{verdict}:{tag or ''}",
                link_verdict(verdict, tag or ""), item=lid)
    # T1 blind top-1 neighbours (B1 stores; one annotator)
    tmap = {"same": SAME, "related": RELATED, "unrelated": DIFFERENT}
    key = json.loads((RUNS / "tags/blind/key.json").read_text())
    for nid, lab in json.loads((RUNS / "tags/blind/labels.json").read_text()).items():
        k = key[nid]
        add("t1-blind-top1", "b1", k["user"], k["a"], k["b"], lab, tmap[lab], item=nid)
    # N1 blind top-1 neighbours, two annotators (blind_v2 supersedes blind; blind_v3 adds the p2 set)
    smap = {"b1": "b1", "lme": "p2", "p2": "p2"}
    for d in ("blind_v2", "blind_v3"):
        key = json.loads((RUNS / f"lex/{d}/key.json").read_text())["pairs"]
        for ann, f in (("A", "labels.json"), ("B", "labels_b.json")):
            for lid, v in json.loads((RUNS / f"lex/{d}/{f}").read_text()).items():
                k = key[lid]
                add(f"n1-{d}-top1", smap[k["set"]], k["user"], k["a"], k["b"], v["label"], tmap[v["label"]], ann, lid)
    # N1 gaps: the closest cross-side memories of labelled pairs H missed (one annotator)
    gmap = {"same-words": SAME, "different-words": SAME, "inference": SAME, "not-same": DIFFERENT}
    key = json.loads((RUNS / "lex/gaps/key.json").read_text())
    for gid, v in json.loads((RUNS / "lex/gaps/labels.json").read_text()).items():
        k = key[gid]
        user = k["qa_id"].rsplit(":", 2)[0] if k["qa_id"].startswith("beam") else k["qa_id"]
        add("n1-gaps", smap[k["set"]], user, k["a"], k["b"], v["label"], gmap[v["label"]], item=gid)
    # N2 blind same-slot pairs, rounds 1 and 2, two annotators with an overlap
    nmap = {"update": SAME, "restatement": SAME, "contradiction": SAME, "different": DIFFERENT, "addition": RELATED,
            "unclear": None}
    for d in ("blind", "blind2"):
        key = json.loads((RUNS / f"norm/{d}/key.json").read_text())["pairs"]
        for ann in ("A", "B"):
            for pid, (lab, _why) in json.loads((RUNS / f"norm/{d}/labels_{ann}.json").read_text()).items():
                k = key[pid]
                store = "b1" if k["store_set"] == "local" else "p2"
                add(f"n2-{d}-sameslot", store, k["user"], k["a"], k["b"], lab, nmap[lab], ann, pid)
    # O1 pilot same-slot pairs (conv-3; v3 / v3c are B1's store, identical to B0.2's for conv-3)
    omap = {"v3": "b1", "v3c": "b1", "o1a": "onto-o1a", "o1b": "onto-o1b", "free": "onto-free"}
    key = json.loads((RUNS / "onto/pilot/blind/key.json").read_text())
    for pid, v in json.loads((RUNS / "onto/pilot/blind/labels.json").read_text()).items():
        k = key[pid]
        (a, user), (b, _) = [m.split("@") for m in k["mids"]]
        lab = v["label"]
        add("o1-pilot-sameslot", omap[k["variant"]], user, a, b, lab,
            {"same": SAME, "different": DIFFERENT}.get(lab), item=pid)
    return J


def same_thing_pairs() -> tuple[list[dict], dict]:
    """Judged memory pairs -> evidence-message pairs; returns (labels, drop statistics)."""
    J = _judged_memory_pairs()
    users = sorted({j["user"] for j in J})
    msgs = ST.load_messages(users)
    drops: Counter = Counter()
    groups: dict = defaultdict(list)
    sides: dict = {}
    for j in J:
        if j["verdict"] is None:
            drops["unclear-or-bad-extraction"] += 1
            continue
        ma = ST.named_memory(j["store"], j["user"], j["a"])
        mb = ST.named_memory(j["store"], j["user"], j["b"])
        if ma is None or mb is None:
            drops["memory-not-found"] += 1
            continue
        ea = sorted(set(ST.user_evidence(ma, msgs[j["user"]])))
        eb = sorted(set(ST.user_evidence(mb, msgs[j["user"]])))
        if not ea or not eb:
            drops["side-without-user-message"] += 1
            continue
        if {ST.base_id(x) for x in ea} & {ST.base_id(x) for x in eb}:
            drops["sides-share-a-message"] += 1
            continue
        k = (j["user"], frozenset([tuple(ea), tuple(eb)]))
        if k not in sides:
            sides[k] = (ea, eb)
        groups[k].append(dict(j, side=("ab" if sides[k][0] == ea else "ba")))
    out = []
    for k, js in groups.items():
        ea, eb = sides[k]
        votes = Counter(j["verdict"] for j in js)
        top = votes.most_common()
        if len(top) > 1 and top[0][1] == top[1][1]:
            # a tie: same against not-same is disputed; different vs related is not-same either way
            vs = {top[0][0], top[1][0]}
            label = RELATED if vs == {DIFFERENT, RELATED} else "disputed"
        else:
            label = top[0][0]
        agree = round(votes[label] / len(js), 3) if label in votes else 0.0
        out.append({"user": k[0], "a": ea, "b": eb, "label": label, "n_judgments": len(js), "agreement": agree,
                    "judgments": [{"source": j["source"], "store": j["store"],
                                   "a_mid": j["a"] if j["side"] == "ab" else j["b"],
                                   "b_mid": j["b"] if j["side"] == "ab" else j["a"],
                                   "raw": j["raw"], "verdict": j["verdict"], "annotator": j["annotator"],
                                   "item": j["item"]} for j in js]})
    out.sort(key=lambda r: (r["user"], r["a"], r["b"]))
    for i, r in enumerate(out, 1):
        r["id"] = f"ST{i:04d}"
    stats = {"judgments": len(J), "dropped": dict(drops), "pairs": len(out),
             "labels": dict(Counter(r["label"] for r in out)),
             "by_source": dict(Counter(j["source"] for r in out for j in r["judgments"])),
             "multi_judged": sum(1 for r in out if r["n_judgments"] > 1),
             "unanimous_multi": sum(1 for r in out if r["n_judgments"] > 1 and r["agreement"] == 1.0)}
    return out, stats


# ------------------------------------------------------------------------------------------------ memory labels
RANK = {"correct": 0, "partly": 1, "wrong": 2}


def _memory_judgments() -> list[dict]:
    """Every blind memory label: {source, store, user, mid, label, errors, trivial, annotator, reason}."""
    M: list[dict] = []
    for x in json.loads((RUNS / "typed/sample/labels_memories.json").read_text()):
        M.append({"source": "stage3-phaseA", "store": "phaseA", "user": x["user"], "mid": x["mid"],
                  "label": x["label"], "errors": x["errors"], "trivial": bool(x.get("trivial")), "annotator": "A",
                  "reason": x.get("reason", "")})
    for rnd, stores in (("b0", {"new": "b0", "old": "phaseA"}), ("b02", {"v3b": "b02-v3b", "v3a": "b02-v3a",
                                                                        "old": "b0"})):
        labels = json.loads((RUNS / f"typed/{rnd}/labels_blind.json").read_text())["memories"]
        key = json.loads((RUNS / f"typed/{rnd}/blind/key.json").read_text())["memories"]
        for item, (lab, errs, triv) in labels.items():
            k = key[item]
            M.append({"source": f"stage3-{rnd}-blind", "store": stores[k["version"]], "user": k["user"],
                      "mid": k["mid"], "label": lab, "errors": errs, "trivial": bool(triv), "annotator": "A",
                      "reason": "", "item": item})
    key = json.loads((RUNS / "typed/p2/blind/key.json").read_text())["memories"]
    for ann in ("a", "b"):
        d = json.loads((RUNS / f"typed/p2/blind/labels_blind_{ann}.json").read_text())
        for item, (lab, errs, triv) in d["memories"].items():
            k = key[item]
            store = k["version"]                      # "p2" or "b02-v3b" (the controls)
            M.append({"source": "p2-blind", "store": store, "user": k["user"], "mid": k["mid"], "label": lab,
                      "errors": errs, "trivial": bool(triv), "annotator": ann.upper(),
                      "reason": d.get("reasons", {}).get(item, ""), "item": item})
    return M


def _subtype(reasons: list[str], content: str) -> str:
    r = " ".join(reasons).lower()
    if "transcript" in r or "pasted" in r:
        return "pasted"
    if "question" in r or "asks" in r or "asked" in r:
        return "question"
    if r:
        return "request"
    return "request-or-question"


def memory_label_sets() -> tuple[list[dict], list[dict], dict]:
    """(speech_acts, attribution, stats) from the memory labels."""
    from tam.bench import speech as SP
    M = _memory_judgments()
    users = sorted({m["user"] for m in M})
    msgs = ST.load_messages(users)
    by_mem: dict = defaultdict(list)
    for m in M:
        by_mem[(m["store"], m["user"], m["mid"])].append(m)
    drops: Counter = Counter()
    non: dict = defaultdict(list)       # (user, message) -> anchors
    ass: dict = defaultdict(list)
    attrib = []
    for (store, user, mid), js in sorted(by_mem.items()):
        mem = ST.named_memory(store, user, mid)
        if mem is None:
            drops["memory-not-found"] += 1
            continue
        errs = sorted({e for j in js for e in j["errors"]})
        strict = max((j["label"] for j in js), key=RANK.get)
        reasons = [j["reason"] for j in js if j.get("reason")]
        pasted = any("transcript" in r.lower() or "pasted" in r.lower() for r in reasons)
        ue = sorted(set(ST.user_evidence(mem, msgs[user])))
        anchor = {"store": store, "mid": mid, "label": strict, "errors": errs, "trivial": any(j["trivial"] for j in js),
                  "sources": sorted({j["source"] for j in js}), "annotators": len(js),
                  "agreement": round(Counter(j["label"] for j in js).most_common(1)[0][1] / len(js), 3)}
        if "assistant-attributed" in errs:
            adds = sorted({msgs[user][e]["add"] for e in mem["evidence"] if e in msgs[user]})
            window = sorted(k for k, v in msgs[user].items() if v["add"] in adds and (k + "#p1") not in msgs[user])
            attrib.append({"user": user, "evidence": mem["evidence"], "user_evidence": ue,
                           "assistant_evidence": [e for e in mem["evidence"] if ST.role_of(msgs[user], e) == "assistant"],
                           "window": window, "anchor": anchor})
        if "request-as-fact" in errs or pasted:
            if len(ue) != 1:
                drops["non-assertion-not-one-user-message"] += 1
            else:
                content = msgs[user][ue[0]]["content"]
                non[(user, ue[0])].append(dict(anchor, subtype=_subtype(reasons, content)))
        elif strict == "correct" and not anchor["trivial"]:
            if not ue:
                drops["correct-without-user-message"] += 1
            for e in ue:
                ass[(user, e)].append(anchor)
    speech = []
    keys = sorted(set(non) | set(ass))
    for user, mid in keys:
        a_non, a_ass = non.get((user, mid), []), ass.get((user, mid), [])
        label = "mixed" if a_non and a_ass else ("non-assertion" if a_non else "assertion")
        subtype = Counter(x["subtype"] for x in a_non).most_common(1)[0][0] if a_non else "assertion"
        speech.append({"user": user, "message": mid, "label": label, "subtype": subtype,
                       "heuristic": SP.message_act(msgs[user][mid]["content"]),
                       "anchors_non_assertion": [{k: v for k, v in x.items() if k != "subtype"} for x in a_non],
                       "anchors_assertion": a_ass})
    for i, r in enumerate(speech, 1):
        r["id"] = f"SA{i:04d}"
    for i, r in enumerate(attrib, 1):
        r["id"] = f"AT{i:04d}"
    stats = {"memory_judgments": len(M), "distinct_memories": len(by_mem), "dropped": dict(drops),
             "speech_acts": dict(Counter(r["label"] for r in speech)),
             "speech_subtypes": dict(Counter(r["subtype"] for r in speech if r["label"] != "assertion")),
             "attribution": len(attrib)}
    return speech, attrib, stats


def anchor_text(store: str, user: str, mid: str) -> Optional[str]:
    m = ST.named_memory(store, user, mid)
    return m["text"] if m else None


# ------------------------------------------------------------------------------------------------ io
BENCH = ROOT / "bench/extraction"


def load(name: str) -> dict:
    return json.loads((BENCH / f"{name}.json").read_text())
