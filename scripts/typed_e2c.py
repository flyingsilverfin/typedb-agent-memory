"""E2c: confirm the frozen `change` link rule (docs/E2C.md) on BEAM 1M users no earlier phase extracted.

    .venv/bin/python scripts/typed_e2c.py select  [--out runs/e2c/sample.json]     # the sample: ids only, seeded
    .venv/bin/python scripts/typed_e2c.py yield   [--out runs/e2c/yield_calibration.json]
    ... (later steps: replay, blind, score, report: see docs/E2C.md section 3)

`select` builds the Adds to extract per user from BEAM's own labels of knowledge updates (probing_questions.json:
`source_chat_ids` = {original_info, updated_info}) plus fixed, seeded distractor Adds, in time order. `yield` re-reads
E2b's spent stores (no label, no new data) to give the retirement rates the sample size is computed from.
No dataset text is written.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

DS = "beam_1m"
SEED_ORDER = "e2c:order"
SEED_DIST = "e2c:distractors:"
N_DISTRACT = 8
FROZEN = {"form": "change", "base": "cue", "excl": "yes"}      # E2b's fit on all labels (docs/E2B.md section 4)
_MID = re.compile(r":m(\d+)(?:#p\d+)?$")


def wilson(k: int, n: int, z: float = 1.959964) -> list:
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def poisson_ci(k: int, z: float = 1.959964) -> list:
    """Approximate 95% interval of a Poisson count (Wilson-Hilferty)."""
    lo = 0.0 if k == 0 else k * (1 - 1 / (9 * k) - z / (3 * math.sqrt(k))) ** 3
    k1 = k + 1
    hi = k1 * (1 - 1 / (9 * k1) + z / (3 * math.sqrt(k1))) ** 3
    return [round(lo, 1), round(hi, 1)]


def _ids(v) -> dict:
    if isinstance(v, str):
        v = ast.literal_eval(v)
    return v if isinstance(v, dict) else {}


# ------------------------------------------------------------------------------------------------ select
def load_adds_beam1m() -> dict:
    out = defaultdict(list)
    with open(ROOT / "data/prepared" / DS / "adds.jsonl", encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            out[a["user_id"]].append(a)
    return out


def select(a) -> int:
    adds = load_adds_beam1m()
    raw = ROOT / "data/raw" / DS
    order_all = list(range(1, 36))
    random.Random(SEED_ORDER).shuffle(order_all)
    users, pairs, skipped = {}, [], []
    for conv in order_all:
        uid = f"{DS}:conv-{conv}"
        al = adds[uid]
        loc = defaultdict(set)                            # BEAM message id -> indexes of the Adds that hold it
        mids = defaultdict(list)                          # BEAM message id -> prepared message ids
        for i, ad in enumerate(al):
            for mid in ad["_message_ids"]:
                m = _MID.search(mid)
                if m:
                    loc[int(m.group(1))].add(i)
                    mids[int(m.group(1))].append(mid)
        probing = json.loads((raw / str(conv) / "probing_questions.json").read_text(encoding="utf-8"))
        ku_adds = set()
        for qi, q in enumerate(probing.get("knowledge_update") or []):
            sc = _ids(q.get("source_chat_ids"))
            o, u = list(sc.get("original_info") or []), list(sc.get("updated_info") or [])
            qa = f"{uid}:knowledge_update:{qi}"
            if not o or not u:
                skipped.append({"qa_id": qa, "why": "no original_info" if not o else "no updated_info"})
                continue
            if any(len(loc.get(i, ())) != 1 for i in o + u):
                skipped.append({"qa_id": qa, "why": "a source id is missing or names two messages"})
                continue
            idx = sorted({next(iter(loc[i])) for i in o + u})
            ku_adds |= set(idx)
            pairs.append({"qa_id": qa, "user": uid, "orig": [m for i in o for m in mids[i]],
                          "upd": [m for i in u for m in mids[i]], "adds": idx})
        has_user = [i for i, ad in enumerate(al) if any(m.get("role") == "user" for m in ad["messages"])]
        pool = sorted(set(has_user) - ku_adds)
        dist = sorted(random.Random(SEED_DIST + str(conv)).sample(pool, min(N_DISTRACT, len(pool))))
        sel = sorted(ku_adds | set(dist))
        users[uid] = {"adds": [al[i]["request_id"] for i in sel], "ku_adds": [al[i]["request_id"] for i in sorted(ku_adds)],
                      "distractors": [al[i]["request_id"] for i in dist], "n_adds_in_conversation": len(al),
                      "ku_questions_used": sum(1 for p in pairs if p["user"] == uid)}
    out = {"design": f"{DS}: every Add holding a message of a knowledge-update question's original_info or updated_info "
                     f"(questions with both sides and unambiguous ids), plus {N_DISTRACT} seeded distractor Adds per "
                     "user, in platform (time) order; users in a seeded order; ids only",
           "seeds": {"order": SEED_ORDER, "distractors": SEED_DIST + "<conv number>"},
           "n_distractors_per_user": N_DISTRACT, "order": [f"{DS}:conv-{c}" for c in order_all], "users": users,
           "pairs": pairs, "skipped_questions": skipped,
           "totals": {"users": len(users), "adds": sum(len(v["adds"]) for v in users.values()),
                      "ku_adds": sum(len(v["ku_adds"]) for v in users.values()),
                      "distractor_adds": sum(len(v["distractors"]) for v in users.values()),
                      "ku_questions": len(pairs), "ku_questions_skipped": len(skipped)}}
    p = Path(a.out)
    p = p if p.is_absolute() else ROOT / p
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["totals"]))
    return 0


# ------------------------------------------------------------------------------------------------ yield
def yield_calibration(a) -> int:
    """Retirement rates of the frozen rule on E2b's spent BEAM 100K stores (the policy-e1 replay's candidate table):
    per knowledge-update-evidence Add and per knowledge-update question, against all other Adds. Label-free."""
    from tam.typed import links as LK
    e2b = ROOT / "runs/e2b/stores/e1"
    users = sorted(u.name for u in e2b.iterdir() if u.name.startswith("beam_100k_"))
    questions = [json.loads(line) for line in open(ROOT / "data/prepared/beam_100k/questions.jsonl", encoding="utf-8")]
    adds = defaultdict(list)
    ids = {u.replace("beam_100k_", "beam_100k:") for u in users}
    with open(ROOT / "data/prepared/beam_100k/adds.jsonl", encoding="utf-8") as f:
        for line in f:
            ad = json.loads(line)
            if ad["user_id"] in ids:
                adds[ad["user_id"]].append(ad)
    tot = Counter()
    for u in users:
        uid = u.replace("beam_100k_", "beam_100k:")
        al = adds[uid]
        m2a = {mid: i for i, ad in enumerate(al) for mid in ad["_message_ids"]}
        ku = set()
        nq = 0
        for q in questions:
            if q["user_id"] == uid and q["category"] == "knowledge_update":
                nq += 1
                ku |= {m2a[e] for e in q["evidence"] if e in m2a}
        st = json.loads((e2b / u / "store.json").read_text(encoding="utf-8"))
        mid2add = {}
        for line in (e2b / u / "process.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("mid"):
                mid2add[r["mid"].rsplit(":", 1)[1]] = r["add_index"]
        tot["ku_questions"] += nq
        tot["adds_ku"] += len(ku)
        tot["adds_other"] += len(al) - len(ku)
        for r in st["link_log"]:
            flag = "ku" if mid2add.get(r["new"]) in ku else "other"
            feats = [{k: c[k] for k in ("rule", "cos", "jac", "cue", "strong", "names_old", "shared_ev", "slot_n",
                                        "user_subj")} for c in r["cands"]]
            tot["cand_" + flag] += 1
            if LK.choose(None, feats)["R"] is not None:
                tot["e1_" + flag] += 1
            if LK.choose(FROZEN, feats)["R"] is not None:
                tot["frozen_" + flag] += 1
    rates = {
        "frozen_per_ku_add": round(tot["frozen_ku"] / tot["adds_ku"], 4),
        "frozen_per_ku_question": round(tot["frozen_ku"] / tot["ku_questions"], 4),
        "frozen_per_other_add": round(tot["frozen_other"] / tot["adds_other"], 4),
        "e1_candidates_per_ku_add": round(tot["cand_ku"] / tot["adds_ku"], 4),
        "frozen_share_of_candidates_ku": round(tot["frozen_ku"] / tot["cand_ku"], 3),
    }
    sample = json.loads((ROOT / "runs/e2c/sample.json").read_text()) if (ROOT / "runs/e2c/sample.json").exists() else None
    proj = None
    if sample:
        t = sample["totals"]
        add_based = rates["frozen_per_ku_add"] * t["ku_adds"] + rates["frozen_per_other_add"] * t["distractor_adds"]
        q_based = rates["frozen_per_ku_question"] * t["ku_questions"] + rates["frozen_per_other_add"] * t["distractor_adds"]
        need_ku_adds = 30 / rates["frozen_per_ku_add"]
        proj = {"sample": t, "expected_retired_add_based": round(add_based, 1),
                "expected_retired_question_based": round(q_based, 1),
                "expected_retired_mid": round((add_based + q_based) / 2, 1),
                "poisson95_of_mid_rounded": poisson_ci(round((add_based + q_based) / 2)),
                "ku_adds_needed_for_30": round(need_ku_adds),
                "natural_stream_adds_needed_for_30": round(30 / rates["frozen_per_other_add"])}
    out = {"source": "runs/e2b/stores/e1 (policy-e1 replay of E1's 20 BEAM 100K users; spent), frozen rule "
                     + json.dumps(FROZEN), "counts": dict(tot), "rates": rates, "projection": proj}
    p = Path(a.out)
    p = p if p.is_absolute() else ROOT / p
    p.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------ exclusions
# Where each earlier use of a conversation is recorded (directories scanned for its id; ids only, no text).
USED_BY = {
    "E0 benchmark labels": ["bench"], "E0 baselines (B1, P2 scores)": ["runs/bench"], "E1": ["runs/e1"],
    "E2": ["runs/e2"], "E2b": ["runs/e2b"], "D0 probes": ["runs/forget", "runs/probes", "data/probes/forget_longmemeval_s"],
    "N1 lexicon rounds": ["runs/lex"], "N2 normalisation rounds": ["runs/norm"], "Stage 3 / B1 / P2 stores": ["runs/typed"],
    "D2": ["runs/d2"], "tag rounds": ["runs/tags"], "ontology": ["runs/onto"],
}
RETRIEVAL_ONLY = ["runs/arms", "runs/graph", "runs/tier0", "runs/tier1", "runs/soak", "runs/forget"]


def exclusions(a) -> int:
    """Which LongMemEval-S and BEAM 1M conversations earlier phases touched (docs/E2C.md 1.2)."""
    import subprocess

    def ids(pattern: str, dirs: list) -> set:
        r = subprocess.run(["grep", "-rhoE", pattern] + [str(ROOT / d) for d in dirs], capture_output=True, text=True)
        return set(r.stdout.split())
    lme = re.compile(r"longmemeval_s[:_]q(\d{3})")
    per = {}
    for name, dirs in USED_BY.items():
        found = {m.group(1) for m in map(lme.search, ids(r"longmemeval_s[:_]q[0-9]{3}", dirs)) if m}
        per[name] = sorted(found)
    ku = {f"{n:03d}" for n in range(366, 444)}
    strict_keys = ["E0 benchmark labels", "E1", "E2", "E2b", "D0 probes"]
    strict = set().union(*[set(per[k]) for k in strict_keys])
    every = set().union(*[set(v) for v in per.values()])
    beam1m = {}
    for name, dirs in USED_BY.items():
        r = subprocess.run(["grep", "-rlE", "beam_1m", *[str(ROOT / d) for d in dirs]], capture_output=True, text=True)
        beam1m[name] = len(r.stdout.split())
    retrieval = {}
    for d in RETRIEVAL_ONLY:
        r = subprocess.run(["grep", "-rlE", "beam_1m", str(ROOT / d)], capture_output=True, text=True)
        retrieval[d] = len(r.stdout.split())
    out = {"longmemeval_s": {"knowledge_update_questions": sorted(ku),
                             "used_by": {k: len(v) for k, v in per.items()},
                             "ku_used_by": {k: len(set(v) & ku) for k, v in per.items()},
                             "ku_unused_after_the_requested_exclusions": sorted(ku - strict),
                             "ku_unused_after_every_earlier_use": sorted(ku - every),
                             "requested_exclusions": strict_keys},
           "beam_1m": {"files_mentioning_beam_1m_by_phase": beam1m, "retrieval_or_detection_only_dirs": retrieval,
                       "note": "no E0, E1, E2, E2b, D0-probe, N1, N2, Stage 3, P2 or D2 file names a BEAM 1M conversation; "
                               "the other mentions are retrieval, graph, soak and forget-request-detection runs that "
                               "extract no memory and write no link"},
           "beam_100k": "all 20 conversations: E1, E2, E2b (27 users with 7 LongMemEval-S), E0 labels, D0 probes",
           "locomo_refined": "all 10 conversations: D0 probes"}
    p = Path(a.out)
    p = p if p.is_absolute() else ROOT / p
    p.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out["longmemeval_s"].items() if k != "knowledge_update_questions"}, indent=1))
    print(json.dumps(out["beam_1m"], indent=1))
    return 0


# ------------------------------------------------------------------------------------------------ harness check
def replay_check(a) -> int:
    """Policy-e1 replay against the extraction run's own stores (memories, evidence, slots, links), and the frozen
    store's memories against policy e1's (a link rule demotes links; it must not change what is stored)."""
    users = json.loads((ROOT / "runs/e2c/prefix.json").read_text())["users"]
    f = lambda m: (m["mid"], m["text"], tuple(m["evidence"]), m["slot"], m["kind"], m["value"], m["subject_id"])  # noqa: E731
    out = {"e1_replay_vs_extraction_run": {}, "frozen_vs_e1_memories": {}}
    for u in users:
        d = u.replace(":", "_")
        run = json.loads((ROOT / "runs/e2c/v5" / d / "store.json").read_text())
        e1 = json.loads((_store_dir("e1") / d / "store.json").read_text())
        ch = json.loads((_store_dir("change") / d / "store.json").read_text())
        out["e1_replay_vs_extraction_run"][u] = {
            "memories": [f(m) for m in run["memories"]] == [f(m) for m in e1["memories"]],
            "links": run["supersessions"] == e1["supersessions"] and run["conflicts"] == e1["conflicts"]}
        out["frozen_vs_e1_memories"][u] = {
            "memories": [f(m) for m in e1["memories"]] == [f(m) for m in ch["memories"]],
            "conflicts": e1["conflicts"] == ch["conflicts"],
            "supersessions": [len(e1["supersessions"]), len(ch["supersessions"])],
            "successions": len(ch.get("successions", []))}
    out["all_equal_e1"] = all(v["memories"] and v["links"] for v in out["e1_replay_vs_extraction_run"].values())
    out["all_memories_equal_frozen"] = all(v["memories"] for v in out["frozen_vs_e1_memories"].values())
    (ROOT / "runs/e2c/harness_check.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k.startswith(("all_", ))}))
    return 0


# ------------------------------------------------------------------------------------------------ truth and report
def _base(m: str) -> str:
    return m.split("#")[0]


def truth(users: list) -> dict:
    """True-update recall on BEAM's ground truth (docs/E2C.md 1.6 item 3): for each qualifying knowledge-update question
    of the analysed users, does the rule's store hold a supersession path from a memory citing an `original_info` message to
    one citing an `updated_info` message (retired), or a path of supersessions and successions (linked)?"""
    sample = json.loads((ROOT / "runs/e2c/sample.json").read_text())
    qs = [q for q in sample["pairs"] if q["user"] in users]
    out = {"questions": len(qs)}
    for name in ("e1", "change"):
        st = _load_stores(name, users)
        cnt = Counter()
        for q in qs:
            d = st[q["user"]]
            O, U = {_base(m) for m in q["orig"]}, {_base(m) for m in q["upd"]}
            mo = {m["mid"] for m in d["memories"] if {_base(e) for e in m["evidence"]} & O}
            mu = {m["mid"] for m in d["memories"] if {_base(e) for e in m["evidence"]} & U}
            sup = defaultdict(set)
            lnk = defaultdict(set)
            for x in d["supersessions"]:
                sup[x["superseded"]].add(x["successor"])
                lnk[x["superseded"]].add(x["successor"])
            for x in d.get("successions", []):
                lnk[x["predecessor"]].add(x["follower"])

            def reach(graph):
                seen, todo = set(), list(mo)
                while todo:
                    n = todo.pop()
                    for m in graph.get(n, ()):
                        if m not in seen:
                            seen.add(m)
                            todo.append(m)
                return bool(seen & mu)
            covered = bool(mo) and bool(mu)
            cnt["covered"] += covered
            cnt["one_memory_holds_both"] += bool(mo & mu)
            r, l = reach(sup), reach(lnk)
            cnt["retired"] += r
            cnt["linked"] += l
            cnt["retired_and_covered"] += r and covered
        out[name] = dict(cnt)
    return out


def report(a) -> int:
    sc = json.loads((BLIND / "scores.json").read_text())
    pre = json.loads((ROOT / "runs/e2c/prefix.json").read_text())
    tr = truth(pre["users"])
    f, e = sc["frozen_FR"], sc["e1_E1R"]
    metrics = {"frozen_rule": FROZEN, "sample": {k: pre[k] for k in ("n_users", "adds", "model_calls_cached", "prompt_tokens",
                                                                   "completion_tokens", "mac_model_minutes_busy_union",
                                                                   "first_call", "last_call")},
               "blind": {k: v for k, v in sc.items() if k != "items"}, "true_updates": tr,
               "context_e2b_cross_fitted": {"right": 13, "n": 18, "wilson95": wilson(13, 18)}}
    if f["n"]:
        metrics["context_pooled_with_e2b_not_independent"] = {
            "right": 13 + f["right_stricter"], "n": 18 + f["n"], "wilson95": wilson(13 + f["right_stricter"], 18 + f["n"])}
    (ROOT / "runs/e2c/metrics.json").write_text(json.dumps(metrics, indent=1, default=str) + "\n", encoding="utf-8")
    q = tr["questions"]

    def rec(k):
        return f"{tr[k]['retired']} of {q} ({tr[k]['retired_and_covered']} of {tr[k]['covered']} covered)"
    rows = ["| Rule | retired links | right | precision [Wilson 95%] | lower bound > 50% | true updates retired (of qualifying; of covered) |",
            "| --- | ---: | ---: | --- | --- | --- |",
            f"| E1 (retire every candidate) | {e['n']} | {e.get('right_stricter')} | {e.get('precision_stricter')} {e.get('wilson95')} | "
            f"{(e['wilson95'][0] > 0.5) if e['n'] else '-'} | {rec('e1')} |",
            f"| frozen `change:cue,excl=yes` | {f['n']} | {f.get('right_stricter')} | {f.get('precision_stricter')} {f.get('wilson95')} | "
            f"{f.get('lower_bound_above_50')} | {rec('change')} |"]
    md = ["# E2c: frozen `change` rule against E1's rule on new users", "",
          f"Analysed sample: {pre['n_users']} users, {pre['adds']} Adds. Primary verdict: **{f.get('primary_verdict')}**.", ""] + rows
    (ROOT / "runs/e2c/e2c_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


# ------------------------------------------------------------------------------------------------ prereg
FROZEN_FILES = (["runs/e2c/sample.json", "runs/e2c/exclusions.json", "runs/e2c/yield_calibration.json",
                 "runs/e2b/blind/rubric.md", "scripts/typed_e1.py", "scripts/typed_e2b.py", "scripts/typed_e2c.py",
                 "scripts/typed_e2_blind.py", "scripts/typed_e2b_blind.py"]
                + [f"tam/typed/{n}.py" for n in ("extract_v5", "gate", "evidence", "registry", "memstore", "thing",
                                                 "links", "resolve")])


def prereg(a) -> int:
    """Freeze docs/E2C.md section 1: sha256 of the text from the "## 1." heading to the line before "## 2." (exactly one
    trailing newline), the time, and the sha256 of the files that matter (docs/E2B.md's runs/e2b/prereg.json way)."""
    import hashlib
    import time
    doc = ROOT / "docs/E2C.md"
    lines = doc.read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("## 1. Pre-registration"))
    end = next((i for i, l in enumerate(lines) if i > start and l.startswith("## 2.")), len(lines))
    text = "\n".join(lines[start:end]).rstrip("\n") + "\n"
    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    files = {}
    for rel in FROZEN_FILES + sorted(str(p.relative_to(ROOT)) for p in (ROOT / "tam/norm").glob("*.py")) \
            + sorted(str(p.relative_to(ROOT)) for p in (ROOT / "schema").glob("*.tql")):
        files[rel] = sha((ROOT / rel).read_bytes())
    out = {"frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "section": "## 1. Pre-registration (docs/E2C.md, 1.0 to 1.9)",
           "how": "text from the line '## 1. Pre-registration' up to the line before '## 2.' (or the end of the file), "
                  "with exactly one trailing newline; utf-8; sha256",
           "sha256": sha(text.encode("utf-8")), "chars": len(text),
           "frozen_rule": FROZEN, "files_sha256": files,
           "note": "scripts/typed_e2c.py is hashed as it is at the freeze (select, yield, exclusions, guard, prereg); "
                   "the replay, blind-round, scoring and report subcommands are added after the freeze"}
    (ROOT / "runs/e2c/prereg.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    (ROOT / "runs/e2c/prereg_E2C_section1.md").write_text("\n".join(lines[:end]).rstrip("\n") + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("frozen_at_utc", "sha256", "chars")}))
    return 0


# ------------------------------------------------------------------------------------------------ prefix
def _rows(path: Path) -> list:
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def prefix(a) -> int:
    """docs/E2C.md 1.4: the analysed sample is the longest prefix of the user order in which every user is complete
    (a reply cached for every selected Add). Also the Mac model time: the union of the intervals [at - seconds, at] of
    every cached call."""
    import time
    sample = json.loads((ROOT / "runs/e2c/sample.json").read_text())
    v5 = ROOT / "runs/e2c/v5"
    done, calls, tok_p, tok_c, spans = {}, 0, 0, 0, []
    for u, info in sample["users"].items():
        rows = [r for r in _rows(v5 / u.replace(":", "_") / "extractions.jsonl") if not r.get("error")]
        have = {r["add_index"] for r in rows}
        done[u] = {"adds": len(info["adds"]), "cached": len(have), "complete": have == set(range(len(info["adds"])))}
        for r in rows:
            if r.get("prompt_tokens"):
                calls += 1
                tok_p += r["prompt_tokens"]
                tok_c += r["completion_tokens"]
                t1 = time.mktime(time.strptime(r["at"], "%Y-%m-%dT%H:%M:%S"))
                spans.append((t1 - r["seconds"], t1))
    users = []
    for u in sample["order"]:
        if not done[u]["complete"]:
            break
        users.append(u)
    spans.sort()
    busy, cur = 0.0, None
    for t0, t1 in spans:
        if cur is None or t0 > cur[1]:
            busy += (cur[1] - cur[0]) if cur else 0.0
            cur = [t0, t1]
        else:
            cur[1] = max(cur[1], t1)
    busy += (cur[1] - cur[0]) if cur else 0.0
    out = {"users": users, "n_users": len(users), "adds": sum(done[u]["adds"] for u in users),
           "users_complete_anywhere": [u for u in sample["order"] if done[u]["complete"]],
           "adds_cached": sum(d["cached"] for d in done.values()), "adds_selected": sum(d["adds"] for d in done.values()),
           "model_calls_cached": calls, "prompt_tokens": tok_p, "completion_tokens": tok_c,
           "mac_model_minutes_busy_union": round(busy / 60, 1),
           "first_call": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(spans[0][0])) if spans else None,
           "last_call": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(spans[-1][1])) if spans else None,
           "per_user": done}
    p = ROOT / "runs/e2c/prefix.json"
    p.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_user", "users", "users_complete_anywhere")}))
    return 0


# ------------------------------------------------------------------------------------------------ blind round
BLIND = ROOT / "runs/e2c/blind"
CAP_ITEMS, RESERVE_REST = 120, 15
PROMPT = """You are an annotator in a blind review. Read the rubric in {rubric} and then label every item in {pairs}.
Each item is two statements a memory system wrote about one user, with the dates they were said and an excerpt of
the user's own message each was taken from. Judge only from what is shown. Use exactly one of the six labels of the
rubric for every item and write a JSON object to {labels}: {{"E001": ["update", "short reason"], ...}}, one entry
per item, every item labelled. Do not look at any other file in the repository, do not look for the source of the
items, and do not try to guess which system or rule produced them.
"""


def _store_dir(name: str) -> Path:
    return ROOT / "runs/e2c/stores" / name


def _load_stores(name: str, users: list) -> dict:
    out = {}
    for u in users:
        p = _store_dir(name) / u.replace(":", "_") / "store.json"
        out[u] = json.loads(p.read_text(encoding="utf-8"))
    return out


def pair_sets(users: list) -> dict:
    """The pairs of docs/E2C.md 1.5, keyed (user, text of the older, text of the newer): E1R (supersessions of the
    policy-e1 store), FR (supersessions of the frozen store), REST (second and later update candidates of the policy-e1
    candidate log that neither rule retires). Each value carries the two memory dicts and flags."""
    e1, fr = _load_stores("e1", users), _load_stores("change", users)
    pairs: dict = {}

    def put(kind, u, a, b, rule, st):
        k = (u, a["text"], b["text"])
        d = pairs.setdefault(k, {"user": u, "a": a, "b": b, "rule": rule, "in_e1": False, "in_fr": False, "rest": False,
                                 "succession": False})
        d[kind] = True
        return d
    for u in users:
        by = {m["mid"]: m for m in e1[u]["memories"]}
        for s in e1[u]["supersessions"]:
            put("in_e1", u, by[s["superseded"]], by[s["successor"]], s["rule"], e1[u])
        byf = {m["mid"]: m for m in fr[u]["memories"]}
        for s in fr[u]["supersessions"]:
            put("in_fr", u, byf[s["superseded"]], byf[s["successor"]], s["rule"], fr[u])
        for s in fr[u].get("successions", []):
            k = (u, byf[s["predecessor"]]["text"], byf[s["follower"]]["text"])
            if k in pairs:
                pairs[k]["succession"] = True
            else:
                put("succession", u, byf[s["predecessor"]], byf[s["follower"]], s["rule"], fr[u])
        for row in e1[u]["link_log"]:
            for c in row["cands"][1:]:
                put("rest", u, by[c["mid"]], by[row["new"]], c["rule"], e1[u])
    for d in pairs.values():
        if d["succession"] and not d["in_e1"]:
            d["succession"] = False
    return pairs


def blind_make(a) -> int:
    from norm_blind import excerpt
    import typed_e2_blind as B2
    from tam.bench import stores as ST
    pre = json.loads((ROOT / "runs/e2c/prefix.json").read_text())
    users = pre["users"]
    pairs = pair_sets(users)
    sample = json.loads((ROOT / "runs/e2c/sample.json").read_text())
    ku_adds = {u: set(v["ku_adds"]) for u, v in sample["users"].items()}
    msgs = ST.load_messages(users)

    def stratum(d):
        ev = (d["b"].get("evidence") or [None])[0]
        add = msgs[d["user"]].get(ev, {}).get("add") if ev else None
        return "ku" if add in ku_adds[d["user"]] else "distractor"
    for d in pairs.values():
        d["stratum"] = stratum(d)
    order = lambda k: (k[0], k[1], k[2])  # noqa: E731
    fr = sorted((k for k, d in pairs.items() if d["in_fr"]), key=order)
    e1only = sorted((k for k, d in pairs.items() if d["in_e1"] and not d["in_fr"]), key=order)
    rest = sorted((k for k, d in pairs.items() if d["rest"] and not d["in_e1"] and not d["in_fr"]), key=order)
    rng = random.Random(0)
    chosen = list(fr)
    room_e1 = max(0, CAP_ITEMS - len(fr) - min(len(rest), RESERVE_REST))
    sampled_e1 = len(e1only) > room_e1
    if not sampled_e1:
        chosen += e1only
    else:                                                  # stratified by the classifier rule, seeded
        strata = defaultdict(list)
        for k in e1only:
            strata[pairs[k]["rule"]].append(k)
        pick = []
        for r, v in sorted(strata.items()):
            v = v[:]
            random.Random(f"0:{r}").shuffle(v)
            pick += v[:max(1, round(room_e1 * len(v) / len(e1only)))]
        random.Random(1).shuffle(pick)
        chosen += sorted(pick[:room_e1], key=order)
    room_rest = max(0, CAP_ITEMS - len(chosen))
    sampled_rest = len(rest) > room_rest
    if sampled_rest:
        r2 = rest[:]
        random.Random(2).shuffle(r2)
        rest = sorted(r2[:room_rest], key=order)
    chosen += rest
    controls = B2.control_items()
    items = [("pair",) + (k,) for k in chosen]
    rng.shuffle(items)
    key, blocks = {}, {}
    for n, (_, k) in enumerate(items, 1):
        d = pairs[k]
        iid = f"E{n:03d}"
        key[iid] = {"stratum": "pair", "user": d["user"], "a": d["a"]["mid"], "b": d["b"]["mid"], "rule": d["rule"],
                    "in_e1": d["in_e1"], "in_fr": d["in_fr"], "rest": d["rest"] and not d["in_e1"] and not d["in_fr"],
                    "succession": d["succession"], "ku": d["stratum"] == "ku"}
        blocks[iid] = B2._render(iid, d["user"], d["a"], d["b"], msgs[d["user"]], excerpt)
    for k, (cid, label, lines) in enumerate(controls, len(items) + 1):
        iid = f"E{k:03d}"
        key[iid] = {"stratum": "control", "known_label": label, "source": cid}
        blocks[iid] = [f"## {iid}"] + lines + [""]
    ids = list(key)
    rng.shuffle(ids)
    remap = {old: f"E{i:03d}" for i, old in enumerate(ids, 1)}
    key = {remap[k]: v for k, v in key.items()}
    blocks = {remap[k]: [f"## {remap[k]}"] + v[1:] for k, v in blocks.items()}
    BLIND.mkdir(parents=True, exist_ok=True)
    (BLIND / "rubric.md").write_text(B2.RUBRIC, encoding="utf-8")
    for ann, sd in (("A", 1), ("B", 2)):
        lst = sorted(key)
        random.Random(sd).shuffle(lst)
        lines = [f"# Blind pair review, annotator {ann}: {len(lst)} pairs", ""]
        for iid in lst:
            lines += blocks[iid]
        (BLIND / f"pairs_{ann}.md").write_text("\n".join(lines), encoding="utf-8")
        (BLIND / f"annotator_prompt_{ann}.md").write_text(PROMPT.format(
            rubric=str(BLIND / "rubric.md"), pairs=str(BLIND / f"pairs_{ann}.md"),
            labels=str(BLIND / f"labels_{ann}.json")), encoding="utf-8")
    pop = {"users": len(users), "E1R": sum(d["in_e1"] for d in pairs.values()), "FR": len(fr),
           "FR_and_E1R": sum(d["in_e1"] and d["in_fr"] for d in pairs.values()), "E1R_minus_FR": len(e1only),
           "REST": sum(1 for d in pairs.values() if d["rest"] and not d["in_e1"] and not d["in_fr"]),
           "sampled_e1_only": sampled_e1, "sampled_rest": sampled_rest, "items": len(items), "controls": len(controls)}
    (BLIND / "key.json").write_text(json.dumps({"seed": 0, "population": pop, "items": dict(sorted(key.items()))},
                                               indent=1), encoding="utf-8")
    print(json.dumps(pop))
    return 0


def _kappa(a, b):
    import typed_e2_blind as B2
    return B2.kappa(a, b)


def _block(ks, labs) -> dict:
    """n, right (both annotators say update), precision, Wilson, per-annotator precision, stricter labels."""
    if not ks:
        return {"n": 0}
    both = sum(labs["A"][k] == "update" and labs["B"][k] == "update" for k in ks)
    out = {"n": len(ks), "right_stricter": both, "precision_stricter": round(both / len(ks), 3),
           "wilson95": wilson(both, len(ks))}
    for ann in ("A", "B"):
        out[f"precision_{ann}"] = round(sum(labs[ann][k] == "update" for k in ks) / len(ks), 3)
    out["classes_stricter"] = dict(Counter(labs["A"][k] if labs["A"][k] != "update" else labs["B"][k] for k in ks))
    return out


def blind_score(a) -> int:
    import typed_e2_blind as B2
    kd = json.loads((BLIND / "key.json").read_text())
    key = kd["items"]
    labs = {}
    for ann in ("A", "B"):
        raw = json.loads((BLIND / f"labels_{ann}.json").read_text())
        labs[ann] = {k: (v if isinstance(v, str) else v[0]).strip().lower() for k, v in raw.items()}
        missing = [k for k in key if k not in labs[ann] or labs[ann][k] not in B2.LABELS]
        if missing:
            raise SystemExit(f"annotator {ann}: {len(missing)} items missing or with an unknown label: {missing[:5]}")
    ids = sorted(key)
    pop = kd["population"]
    pr = lambda k: key[k]["stratum"] == "pair"  # noqa: E731
    fr = [k for k in ids if pr(k) and key[k]["in_fr"]]
    e1 = [k for k in ids if pr(k) and key[k]["in_e1"]]
    e1only = [k for k in e1 if not key[k]["in_fr"]]
    rest = [k for k in ids if pr(k) and key[k]["rest"]]
    ctrl = [k for k in ids if key[k]["stratum"] == "control"]
    res = {"population": pop, "n_items": len(ids),
           "agreement": {"same_label": sum(labs["A"][k] == labs["B"][k] for k in ids),
                         "kappa": _kappa([labs["A"][k] for k in ids], [labs["B"][k] for k in ids]),
                         "same_right_wrong_decision_on_pairs": sum((labs["A"][k] == "update") == (labs["B"][k] == "update")
                                                                    for k in ids if pr(k)),
                         "pairs": sum(pr(k) for k in ids)},
           "controls": {"n": len(ctrl), "matched": {ann: sum(labs[ann][k] == key[k]["known_label"] for k in ctrl)
                                                      for ann in labs},
                        "both_annotators_same_label": sum(labs["A"][k] == labs["B"][k] for k in ctrl)}}
    res["frozen_FR"] = _block(fr, labs)
    f = res["frozen_FR"]
    if f["n"]:
        p, lo = f["precision_stricter"], f["wilson95"][0]
        n = f["n"]
        f["primary_verdict"] = ("no verdict" if n < 10 else
                                ("met" if n >= 30 else "met, thin") if p >= 0.60 else "not met")
        f["lower_bound_above_50"] = bool(lo > 0.50)
    res["e1_E1R"] = _block(e1, labs)
    res["e1_only_E1R_minus_FR"] = _block(e1only, labs)
    res["both_E1R_and_FR"] = _block([k for k in e1 if key[k]["in_fr"]], labs)
    res["rest_update_share"] = _block(rest, labs)
    res["succession_demoted_E1_picks"] = _block([k for k in e1 if key[k]["succession"]], labs)
    res["strata_FR"] = {"ku_adds": _block([k for k in fr if key[k]["ku"]], labs),
                        "distractor_adds": _block([k for k in fr if not key[k]["ku"]], labs)}
    res["strata_E1R"] = {"ku_adds": _block([k for k in e1 if key[k]["ku"]], labs),
                         "distractor_adds": _block([k for k in e1 if not key[k]["ku"]], labs)}
    e1_right = [k for k in e1 if labs["A"][k] == "update" and labs["B"][k] == "update"]
    res["share_of_E1_right_kept_by_frozen"] = {
        "right_E1R": len(e1_right), "kept": sum(1 for k in e1_right if key[k]["in_fr"]),
        "note": "exact when E1R was fully labelled" if not pop["sampled_e1_only"] else "E1R was sampled: not exact"}
    if pop["sampled_e1_only"]:                             # weighted estimate of E1's precision
        w = pop["E1R_minus_FR"] / max(1, len(e1only))
        r_both = res["both_E1R_and_FR"].get("right_stricter", 0)
        r_only = res["e1_only_E1R_minus_FR"].get("right_stricter", 0)
        res["e1_E1R"]["weighted_precision"] = round((r_both + w * r_only) / pop["E1R"], 3)
    res["items"] = {k: dict(key[k], A=labs["A"][k], B=labs["B"][k]) for k in ids}
    (BLIND / "scores.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "items"}, indent=1, default=str))
    return 0


# ------------------------------------------------------------------------------------------------ guard
D2_LOG = ROOT / "var/d2/logs/judge_main.log"


def d2_busy() -> str:
    """Why the model belongs to phase D2 right now ("" = it does not): D2's judge has not logged "judge done", or a
    `scripts/d2_answers.py read|judge|search` process is alive. Read-only: /proc, never signals."""
    try:
        if "judge done" not in D2_LOG.read_text(encoding="utf-8", errors="replace"):
            return "D2 judge has not logged 'judge done'"
    except FileNotFoundError:
        return "D2 judge log missing"
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            argv = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if any(x.endswith(b"d2_answers.py") for x in argv[:3]) and any(x in (b"read", b"judge", b"search") for x in argv[1:]):
            sub = next(x for x in argv[1:] if x in (b"read", b"judge", b"search")).decode()
            return f"d2_answers.py {sub} is running (pid {d.name})"
    return ""


def guard(a) -> int:
    """Keep TAM_PAUSE_FILE while D2 needs the model (see typed_e1.wait_unpaused): extraction workers then wait between
    Adds. Logs every change to runs/e2c/logs/guard.log. Ends when runs/e2c/logs/extraction.done exists."""
    import time
    pause = Path(a.pause_file)
    log = ROOT / "runs/e2c/logs/guard.log"
    done = ROOT / "runs/e2c/logs/extraction.done"
    log.parent.mkdir(parents=True, exist_ok=True)
    pause.parent.mkdir(parents=True, exist_ok=True)

    def note(msg):
        with log.open("a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + msg + "\n")
    note("guard started")
    last = None
    while not done.exists():
        why = d2_busy()
        if bool(why) != last:
            if why:
                pause.write_text(why + "\n")
                note("PAUSE: " + why)
            else:
                pause.unlink(missing_ok=True)
                note("RESUME: D2 does not hold the model")
            last = bool(why)
        time.sleep(a.every)
    pause.unlink(missing_ok=True)
    note("guard ended")
    return 0


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    s = sub.add_parser("select")
    s.add_argument("--out", default="runs/e2c/sample.json")
    y = sub.add_parser("yield")
    y.add_argument("--out", default="runs/e2c/yield_calibration.json")
    e = sub.add_parser("exclusions")
    e.add_argument("--out", default="runs/e2c/exclusions.json")
    sub.add_parser("prereg")
    sub.add_parser("prefix")
    sub.add_parser("blind-make")
    sub.add_parser("blind-score")
    sub.add_parser("report")
    sub.add_parser("replay-check")
    g = sub.add_parser("guard")
    g.add_argument("--pause-file", default=str(ROOT / "var/e2c/pause"))
    g.add_argument("--every", type=float, default=15.0)
    a = ap.parse_args(argv)
    return {"select": select, "yield": yield_calibration, "guard": guard,
            "exclusions": exclusions, "prereg": prereg,
            "prefix": prefix, "blind-make": blind_make, "blind-score": blind_score, "report": report,
            "replay-check": replay_check}[a.step](a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
