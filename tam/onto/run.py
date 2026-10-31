"""O1 per-user pipeline: one extraction pass, three keyings of the same statements.

For each Add in platform order: retrieve the menu (TypeDB), show the O1b store's current facts as KNOWN FACTS, call
the model once (or replay its cached reply), then resolve the same statements three times, each into its own
TypedStore (the v3c resolver configuration: the 0.80 "same thing?" check, ordered never-claims, the echo-guard
fix):

* **o1a**: key = (normalised subject name, property id); no property -> the model's free key (coverage gap).
* **o1b**: key = (subject instance, property id), instances resolved by tam/onto/subjects.py; no property -> the
  free key.
* **free**: the model's free `key` for every statement (a same-pass control for v3's keys).

Outputs per user under <out>/<user>/: extractions.jsonl (every reply with its menu, resumable), statements.jsonl
(per statement: free key, subject, class, property, menu rank, the three keys), store_<variant>.json
(TypedStore.dump(), plus `slot_labels` mapping each slot to a readable "subject: property" label), subjects.json.
"""
from __future__ import annotations

import json
import re
import statistics
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


from tam import config
from tam.onto import extract as ox
from tam.onto.subjects import USER_ID, SubjectRegistry, norm_name, subject_slot
from tam.typed import extract as v3
from tam.typed.extract import ChunkMessage
from tam.typed.resolve import MessageRef, TypedStore, looks_never, ms_to_datetime, norm_slot, positive_form

VARIANTS = ("o1a", "o1b", "free")
STORE_CFG = dict(same_thing=0.80, extend_on_superset=True, ordered_never=True, require_update_flag=False)


def load_adds(user_id: str) -> list[dict]:
    path = config.DATA_DIR / "prepared" / user_id.split(":", 1)[0] / "adds.jsonl"
    tag = '"user_id": "%s"' % user_id
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if tag in line:
                a = json.loads(line)
                if a["user_id"] == user_id:
                    out.append(a)
    return out


def user_name(adds: list[dict]) -> Optional[str]:
    for a in adds:
        for m in a["messages"]:
            if m.get("role") == "user":
                label = m["content"].split(": ", 1)[0]
                return None if label.lower() in ("user", "") or len(label) > 40 else label
    return None


_enc = None


def o200k(text: str) -> int:
    global _enc
    if _enc is None:
        import tiktoken
        _enc = tiktoken.get_encoding("o200k_base")
    return len(_enc.encode(text))


@dataclass
class Budget:
    left: int
    lock: threading.Lock = field(default_factory=threading.Lock)

    def take(self) -> bool:
        with self.lock:
            if self.left <= 0:
                return False
            self.left -= 1
            return True


class UserRun:
    def __init__(self, user_id: str, onto, out: Path, embedder, retriever=None, extractor=None,
                 subject_threshold: Optional[float] = 0.90, max_adds: Optional[int] = None,
                 skip_no_user: bool = True):
        self.user_id = user_id
        self.onto = onto
        self.udir = out / user_id.replace(":", "_")
        self.embedder = embedder
        self.retriever = retriever
        self.extractor = extractor
        self.adds = load_adds(user_id)
        if max_adds:
            self.adds = self.adds[:max_adds]
        self.name = user_name(self.adds)
        names = [self.name] if self.name else []
        self.registry = SubjectRegistry(names, onto, embedder, subject_threshold)
        self.stores = {v: TypedStore(user_id, names, **STORE_CFG) for v in VARIANTS}
        self.slot_info: dict[str, dict[str, tuple]] = {v: {} for v in VARIANTS}   # slot -> (subject, property)
        self.skip_no_user = skip_no_user
        self.upos = 0

    # ------------------------------------------------------------------------------------------ keys
    def keys_for(self, s, add_index: int) -> dict[str, str]:
        o = s.o1
        sid, how = self.registry.resolve(o.subject, o.subject_class, add_index)
        s.sid, s.how = sid, how
        snorm = norm_name(o.subject, self.registry.user_names)
        out = {"free": s.key}
        if o.property:
            out["o1a"] = f"{subject_slot(snorm)}|{o.property}"
            out["o1b"] = f"{sid}|{o.property}"
            self.slot_info["o1a"][norm_slot(out["o1a"])] = (o.subject if snorm != USER_ID else "user", o.property)
            self.slot_info["o1b"][norm_slot(out["o1b"])] = (sid, o.property)
        else:
            out["o1a"] = out["o1b"] = s.key
        return out

    def _targets(self, s, variant: str, menu: ox.Menu) -> list[str]:
        """Retraction / correction targets "subject | property label [= value]" -> the variant's keys."""
        labels = {self.onto.get(c)["label"].lower(): c for c in menu.prop_tags().values() if self.onto.get(c)}
        out = []
        for t in s.targets:
            val = ""
            if "=" in t:
                t, val = t.split("=", 1)
            if "|" in t and variant != "free":
                subj, prop = (x.strip() for x in t.split("|", 1))
                pid = labels.get(prop.lower())
                if prop == "*" or pid:
                    if variant == "o1b":       # a lookup: a retraction never creates a subject
                        head = self.registry.lookup(subj) or subject_slot(norm_name(subj, self.registry.user_names))
                    else:
                        head = subject_slot(norm_name(subj, self.registry.user_names))
                    t = f"{head}|{pid or '*'}"
            out.append(t + ("=" + val.strip() if val else ""))
        return out

    # ------------------------------------------------------------------------------------------ prompt context
    def known_lines(self, chunk_text: str, menu: ox.Menu, max_lines: int = ox.MAX_KNOWN) -> list[str]:
        """The O1b store's current memories as KNOWN FACTS lines (one per slot variant, as v3's described keys);
        a property not on the retrieved menu gets an inline tag (p31, ...) and is added to menu.known_props."""
        store = self.stores["o1b"]
        groups: dict[str, list] = {}
        for m in store.current():
            groups.setdefault(m.key if m.card == "one" else m.slot, []).append(m)
        rows = []
        for g, ms in groups.items():
            ms.sort(key=lambda m: m.add_index)
            vals = []
            for m in ms:
                v = "not " + m.value if m.neg else m.value
                if v not in vals:
                    vals.append(v)
            many = any(m.card == "many" for m in ms)
            desc = ms[-1].text if len(ms[-1].text) <= 90 else ms[-1].text[:87].rstrip() + "..."
            rows.append((g, ms[0].slot, max(m.add_index for m in ms), many, vals, desc))
        if len(rows) > max_lines:
            words = set(re.findall(r"[a-z0-9]{3,}", chunk_text.lower()))

            def overlap(r):
                info = self.slot_info["o1b"].get(r[1])
                head = r[1]
                if info:
                    head = self.registry.display(info[0]) + " " + (self.onto.get(info[1]) or {}).get("label", "")
                return len(set(re.findall(r"[a-z0-9]{3,}", (head + " " + r[5]).lower().replace("_", " "))) & words)
            keep = {r[0] for r in sorted(rows, key=lambda r: (-overlap(r), -r[2]))[: max_lines - 20]}
            keep |= {r[0] for r in sorted(rows, key=lambda r: -r[2])[:20]}
            rows = [r for r in rows if r[0] in keep]
        out = []
        for g, slot, _, many, vals, desc in rows:
            info = self.slot_info["o1b"].get(slot)
            mark = " (many)" if many else (" (conflicting)" if len(vals) > 1 else "")
            value = "; ".join(vals)[:160]
            if info:
                sid, pid = info
                if pid not in menu.props and pid not in menu.known_props:
                    menu.known_props.append(pid)
                tag = menu.tag_of(pid)
                subj = self.registry.subjects.get(sid)
                cls = ""
                if subj and subj.class_id and self.onto.get(subj.class_id):
                    if subj.class_id not in menu.classes and subj.class_id not in menu.known_classes:
                        menu.known_classes.append(subj.class_id)       # tagged inline, so the model can reuse it
                    cls = f" [{menu.tag_of(subj.class_id, 'class')} {self.onto.get(subj.class_id)['label']}]"
                name = "user" if sid == USER_ID else self.registry.display(sid)
                line = f"{name}{cls} | {tag} {self.onto.get(pid)['label']}{mark} = {value}  ({desc})"
                sort_key = (name.lower(), self.onto.get(pid)["label"])
            else:
                line = f"{slot}{mark} = {value}  ({desc})"
                sort_key = (slot.split("|")[0].replace("_", " "), slot)
            out.append((sort_key, line))
        return [l for _, l in sorted(out)]

    # ------------------------------------------------------------------------------------------ one Add
    def _apply(self, ai: int, stmts: list, refs: list, msgs: list, menu: ox.Menu, rec_out: list) -> None:
        keys = [self.keys_for(s, ai) for s in stmts]
        vectors = pos_vectors = None
        if stmts:
            vectors = list(self.embedder.embed([s.text for s in stmts]))
            nev = [k for k, s in enumerate(stmts) if looks_never(s)]
            pos_vectors = [None] * len(stmts)
            if nev:
                for k, v in zip(nev, self.embedder.embed([positive_form(stmts[k].text) for k in nev])):
                    pos_vectors[k] = v
        dropped: dict[int, list[str]] = {}
        for v in VARIANTS:
            store = self.stores[v]
            vs = []
            for s, k in zip(stmts, keys):
                c = ox.copy_statement(s, key=k[v], updates=k[v] if s.o1.flag else None,
                                      targets=self._targets(s, v, menu) if s.targets else [])
                c._idx = len(vs)
                vs.append(c)
            n_before = len(vs)
            notes = v3.drop_echoes(vs, msgs, store.known_pairs(), store.user_names, keep_changes=True)
            idx = [c._idx for c in vs]
            for i in set(range(n_before)) - set(idx):
                dropped.setdefault(i, []).append(v)
            store.apply(vs, refs, add_index=ai, vectors=[vectors[i] for i in idx] if vectors else None,
                        pos_vectors=[pos_vectors[i] for i in idx] if pos_vectors else None)
            if v == "o1b" and notes:
                rec_out.append({"echo": notes})
        for i, (s, k) in enumerate(zip(stmts, keys)):
            o = s.o1
            rec_out.append({
                "dropped_in": dropped.get(i, []),
                "add_index": ai, "text": s.text, "kind": s.kind, "value": s.value, "card": s.card,
                "evidence": [refs[i].message_id for i in s.evidence if 0 <= i < len(refs)],
                "free_key": s.key, "subject": o.subject, "subject_class": o.subject_class, "property": o.property,
                "prop_tag": o.prop_tag, "class_tag": o.class_tag, "flag": o.flag,
                "prop_rank": menu.rank(o.property) if o.property else None,
                "prop_from_known": bool(o.property and o.property in menu.known_props),
                "class_rank": menu.rank(o.subject_class) if o.subject_class else None,
                "sid": s.sid, "how": s.how, "keys": k})

    def run(self, budget: Optional[Budget] = None, log=print) -> dict:
        self.udir.mkdir(parents=True, exist_ok=True)
        path = self.udir / "extractions.jsonl"
        cached = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("error"):
                        cached.pop(r["add_index"], None)
                        continue
                    cached[r["add_index"]] = r
        stats = {"user_id": self.user_id, "adds": len(self.adds), "calls": 0, "replayed": 0, "skipped": 0,
                 "stopped_at": None, "errors": 0}
        statements: list[dict] = []
        issues_all: list[dict] = []
        with open(path, "a", encoding="utf-8") as fout:
            for ai, a in enumerate(self.adds):
                msgs, refs = [], []
                for m, mid in zip(a["messages"], a["_message_ids"]):
                    t = ms_to_datetime(m.get("timestamp"))
                    msgs.append(ChunkMessage(m["content"], m.get("role", "user"), t.date().isoformat()))
                    refs.append(MessageRef(mid, t, self.upos, m.get("role", "user")))
                    self.upos += 1
                if ai in cached:
                    rec = cached[ai]
                    menu = ox.Menu.from_dict(rec.get("menu") or {})
                    stmts, issues = ox.postprocess(rec.get("raw") or '{"statements": []}', msgs, menu) \
                        if not rec.get("skipped") else ([], [])
                    stats["replayed"] += 1
                elif self.skip_no_user and not any(m.role != "assistant" for m in msgs):
                    rec = {"add_index": ai, "request_id": a["request_id"], "skipped": "no user message",
                           "raw": json.dumps({"statements": []}), "menu": ox.Menu().as_dict(),
                           "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    stmts, issues, menu = [], [], ox.Menu()
                    stats["skipped"] += 1
                else:
                    if budget is not None and not budget.take():
                        stats["stopped_at"] = ai
                        break
                    if self.retriever is None or self.extractor is None:
                        stats["stopped_at"] = ai
                        break
                    try:
                        menu = self.retriever.menu(msgs)
                        chunk_text = "\n".join(m.content for m in msgs)
                        known = self.known_lines(chunk_text, menu)
                        prompt = ox.render_chunk(msgs, menu, known, self.name, self.onto.short)
                        menu_block = "\n".join(ox.render_menu(menu, self.onto.short))
                        ex = self.extractor.extract(msgs, menu, known, self.name, self.onto.short)
                    except Exception as e:  # menu or model failure: recorded, retried on the next run
                        log(f"{self.user_id} add {ai}: model error {e!r}")
                        fout.write(json.dumps({"add_index": ai, "request_id": a["request_id"], "error": repr(e),
                                               "raw": ""}) + "\n")
                        fout.flush()
                        stats["errors"] += 1
                        continue
                    stmts, issues = ex.statements, ex.issues
                    rec = {"add_index": ai, "request_id": a["request_id"], "n_msgs": len(msgs),
                           "menu": menu.as_dict(), "n_known": len(known),
                           "prompt_tokens": ex.prompt_tokens, "completion_tokens": ex.completion_tokens,
                           "seconds": round(ex.seconds, 2), "o200k_user_turn": o200k(prompt),
                           "o200k_menu": o200k(menu_block), "o200k_known": o200k("\n".join(known)),
                           "prompt_version": ox.PROMPT_VERSION, "raw": ex.raw,
                           "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    stats["calls"] += 1
                    log(f"{time.strftime('%H:%M:%S')} {self.user_id} add {ai + 1}/{len(self.adds)}: "
                        f"{len(stmts)} statements, {ex.prompt_tokens}+{ex.completion_tokens} tokens, "
                        f"{ex.seconds:.0f} s, menu {len(menu.props)}p/{len(menu.classes)}c "
                        f"(+{len(menu.known_props)} known), known {len(known)}")
                if issues:
                    issues_all.append({"add_index": ai, "issues": issues})
                out_recs: list = []
                try:
                    self._apply(ai, stmts, refs, msgs, menu, out_recs)
                except Exception as e:  # embedding failure: stop this user here (later Adds need this one's facts)
                    log(f"{self.user_id} add {ai}: resolve error {e!r}; stopping this user (rerun to resume)")
                    stats["stopped_at"] = ai
                    stats["errors"] += 1
                    break
                statements += [r for r in out_recs if "text" in r]
        self.write(statements, issues_all)
        stats.update(self.summary(path))
        return stats

    def write(self, statements: list[dict], issues: list[dict]) -> None:
        (self.udir / "statements.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in statements), encoding="utf-8")
        (self.udir / "issues.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in issues), encoding="utf-8")
        for v, store in self.stores.items():
            dump = store.dump()
            dump["user_name"] = self.name
            dump["variant"] = v
            labels = {}
            for slot, (head, pid) in self.slot_info.get(v, {}).items():
                name = self.registry.display(head) if v == "o1b" else head
                labels[slot] = f"{name}|{self.onto.get(pid)['label']}" if self.onto.get(pid) else slot
            dump["slot_labels"] = labels
            (self.udir / f"store_{v}.json").write_text(json.dumps(dump, ensure_ascii=False, indent=1),
                                                       encoding="utf-8")
        (self.udir / "subjects.json").write_text(json.dumps(self.registry.dump(), ensure_ascii=False, indent=1),
                                                 encoding="utf-8")

    def summary(self, path: Path) -> dict:
        recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        ok = [r for r in recs if "prompt_tokens" in r]
        out = {}
        if ok:
            for k in ("prompt_tokens", "completion_tokens", "seconds", "o200k_user_turn", "o200k_menu"):
                vals = [r[k] for r in ok if k in r]
                if vals:
                    out[k + "_mean"] = round(statistics.mean(vals), 1)
            out["seconds_sum"] = round(sum(r["seconds"] for r in ok), 1)
        done = {r["add_index"] for r in recs if "prompt_tokens" in r or r.get("skipped")}
        out["complete"] = len(done) >= len(self.adds)
        out["memories"] = {v: len(s.memories) for v, s in self.stores.items()}
        out["subjects"] = len(self.registry.subjects)
        return out


def readable_dump(dump: dict, by_slot: bool = True) -> dict:
    """A store dump for timeline rendering: slots renamed to their readable labels ("dashboard API|duration"), and
    with by_slot one-valued memories grouped per (subject, property) slot rather than per "same thing?" variant."""
    labels = dump.get("slot_labels") or {}
    out = dict(dump)
    mems = []
    for m in dump["memories"]:
        m = dict(m)
        lab = labels.get(m["slot"])
        if lab:
            lab = lab.replace("_", " ")
            if m["card"] == "one":
                m["key"] = lab if by_slot else m["key"].replace(m["slot"], lab, 1)
            else:
                m["key"] = m["key"].replace(m["slot"], lab, 1)
            m["slot"] = lab
        elif by_slot and m["card"] == "one":
            m["key"] = m["slot"]
        mems.append(m)
    out["memories"] = mems
    return out
