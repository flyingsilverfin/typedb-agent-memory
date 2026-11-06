"""E2b: the link rules (docs/E2B.md section 1). E1 retires the older memory (a supersession) of the newest update
candidate of a new memory's slot; E2's blind round judged 36.5% of those links right. A *policy* here decides, for each
new memory, which update candidate (if any) is retired (R), and otherwise records a **succession** (T: both memories
stay current, the newer is marked as the older one's later value, `schema/links.tql`) on the candidate E1 would have
retired. Conflicts are exactly E1's. Everything is code after the model: the model's replies are untouched.

The policy `None` (setting None) is E1 itself: `PolicyMemStore` then writes what `MemStore` writes (checked on 27
users by `scripts/typed_e2b.py check`). A setting is a dict {"form": ..., <parameters>} or {"form": ..., "off": True}
(the test never holds: every E1 supersession becomes a succession). Forms (docs/E2B.md 1.2):

* ``rules``    retire when the classifier's rule is in K
* ``thing``    retire when claim cosine >= tc and residual Jaccard >= tj; the candidate order is cosine descending
* ``change``   retire when n presents itself as a change (change cue / strong cue / names the old value) [and the two
               memories do not cite a common message]
* ``specific`` retire when the slot is not crowded (slot_n <= kmax) [and the subject is not the user, unless user_ok]

A candidate's features are computed in code at insert (`features`); the fit (`scripts/typed_e2b_fit.py`) and the
replay use the same functions (`passes`, `order`), so a setting scored on the logged candidate table is the setting
the replay applies.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from tam.norm.relate import EQ, EQV, compare_atoms
from tam.norm.values import facets
from tam.typed import thing as TH
from tam.typed.memstore import MemStore, Mem, Outcome
from tam.typed.registry import sv

FORMS = ("rules", "thing", "change", "specific")
THING_TC = (0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
THING_TJ = (0.10, 0.20, 0.30, 0.50)
CHANGE_BASE = ("cue", "strong", "old")
CHANGE_EXCL = ("no", "yes")
SPECIFIC_K = (1, 2, 3, 5, 8)
SPECIFIC_USER = ("yes", "no")

# ------------------------------------------------------------------------------------------------ templates
T_SUCCEED = ('given $old: string, $new: string, $rule: string, $rec: datetime; '
             'match $a isa memory, has memory_id == $old; $b isa memory, has memory_id == $new; '
             'insert $r isa succession, links (predecessor: $a, follower: $b), has recorded_at == $rec, '
             'has relation_rule == $rule;')
Q_DUMP_SUC = ('given $u: string; '
              'match $sp isa memory_space, has user_key == $u; $o isa ownership, links (owner: $sp, owned: $a); '
              '$r isa succession, links (predecessor: $a, follower: $b), has relation_rule $rule; '
              '$a has memory_id $x; $b has memory_id $y; select $x, $y, $rule;')
Q_EARLIER = 'given $mid: string; match $m isa memory, has memory_id == $mid; let $o in earlier_values($m); $o has memory_id $id; select $id;'
Q_LATER = 'given $mid: string; match $m isa memory, has memory_id == $mid; let $o in later_values($m); $o has memory_id $id; select $id;'
TEMPLATES = {k: v for k, v in globals().items() if k.startswith(("Q_", "T_")) and isinstance(v, str)}


# ------------------------------------------------------------------------------------------------ settings
def grid(form: str) -> list[dict]:
    """The pre-registered settings of a form, in grid order (first-listed parameter is the outer loop), `off` last.
    V1 `rules` has no grid: K is fitted (scripts/typed_e2b_fit.py)."""
    if form == "thing":
        g = [{"form": "thing", "tc": tc, "tj": tj} for tc in THING_TC for tj in THING_TJ]
    elif form == "change":
        g = [{"form": "change", "base": b, "excl": e} for b in CHANGE_BASE for e in CHANGE_EXCL]
    elif form == "specific":
        g = [{"form": "specific", "kmax": k, "user_ok": u} for k in SPECIFIC_K for u in SPECIFIC_USER]
    elif form == "rules":
        g = []
    else:
        raise ValueError(form)
    return g + [{"form": form, "off": True}]


def label(s: Optional[dict]) -> str:
    if s is None:
        return "e1"
    if s.get("off"):
        return f"{s['form']}:off"
    if s["form"] == "rules":
        return "rules:" + "+".join(sorted(s["K"]))
    if s["form"] == "thing":
        return f"thing:tc={s['tc']},tj={s['tj']}"
    if s["form"] == "change":
        return f"change:{s['base']},excl={s['excl']}"
    return f"specific:k<={s['kmax']},user_ok={s['user_ok']}"


# ------------------------------------------------------------------------------------------------ features
def names_old(fa, fb, rule: str) -> bool:
    """n (facets fb) names c's (fa) value as the one it replaces: the N2 rule S-old, or an atom of n with role "from"
    equal to a value atom of c."""
    if rule == "S-old":
        return True
    for x in (a for a in fb.atoms if a.role == "from"):
        for y in (a for a in fa.atoms if a.role != "from" and a.kind == x.kind):
            try:
                if compare_atoms(y, x) in (EQ, EQV):
                    return True
            except Exception:  # noqa: BLE001 - atoms of one kind that do not pair (dimensions): not the same value
                continue
    return False


def features(c: Mem, n: Mem, rule: str, slot_n: int) -> dict:
    """The features of docs/E2B.md 1.2 for the candidate c of the new memory n (all exact, not rounded)."""
    fa, fb = facets(c.facet_input()), facets(n.facet_input())
    cos = None
    if c.vec is not None and n.vec is not None:
        cos = float(np.asarray(c.vec, dtype=np.float64) @ np.asarray(n.vec, dtype=np.float64))
    jac = 1.0 if (not c.residual or not n.residual) else float(TH.jaccard(c.residual, n.residual))
    return {"rule": rule, "cos": cos, "jac": jac, "cue": bool(fb.change_cue), "strong": bool(fb.strong_cue),
            "names_old": bool(names_old(fa, fb, rule)), "shared_ev": bool(set(c.evidence) & set(n.evidence)),
            "slot_n": int(slot_n), "user_subj": n.sid.endswith(":s0000")}


def passes(setting: dict, f: dict) -> bool:
    """The test of a setting on a candidate's features."""
    if setting.get("off"):
        return False
    form = setting["form"]
    if form == "rules":
        return f["rule"] in set(setting["K"])
    if form == "thing":
        return f["cos"] is not None and f["cos"] >= setting["tc"] and f["jac"] >= setting["tj"]
    if form == "change":
        base = {"cue": f["cue"] or f["names_old"], "strong": f["strong"] or f["names_old"],
                "old": f["names_old"]}[setting["base"]]
        return bool(base) and not (setting["excl"] == "yes" and f["shared_ev"])
    if form == "specific":
        return f["slot_n"] <= setting["kmax"] and (setting["user_ok"] == "yes" or not f["user_subj"])
    raise ValueError(form)


def order(setting: dict, feats: list[dict]) -> list[int]:
    """Indices into `feats` (newest first) in the form's candidate order."""
    idx = list(range(len(feats)))
    if setting["form"] == "thing":
        idx.sort(key=lambda i: (-(feats[i]["cos"] if feats[i]["cos"] is not None else -9.0), i))
    return idx


def choose(setting: Optional[dict], feats: list[dict]) -> dict:
    """Which update candidate (index into the newest-first list) is retired (R), which gets a succession (T).
    setting None = E1: the first candidate is retired."""
    if not feats:
        return {"R": None, "T": None}
    if setting is None:
        return {"R": 0, "T": None}
    for i in order(setting, feats):
        if passes(setting, feats[i]):
            return {"R": i, "T": None}
    return {"R": None, "T": 0}


# ------------------------------------------------------------------------------------------------ the store
class PolicyMemStore(MemStore):
    """E1's MemStore with a link policy. `setting` None = E1. Every new memory with update candidates logs its
    candidates' features and the decision (`link_log`). A retired memory leaves the comparison candidates (`comparable`)
    and `current`; the predecessor of a succession leaves the comparison candidates but stays current."""
    LINK_Q = dict(MemStore.LINK_Q, succession=T_SUCCEED)

    def __init__(self, db, database, setting: Optional[dict] = None, **kw):
        super().__init__(db, database, **kw)
        self.setting = setting
        self.link_log: list[dict] = []
        self._pending: Optional[dict] = None

    def slot_current(self, user_key: str, fact_key: str) -> list[str]:
        return [m.mid for m in self.mems.get(user_key, {}).values() if m.fact_key == fact_key and m.comparable]

    def choose_links(self, user_key: str, new: Mem, labelled: list) -> list:
        linkable = self.linkable(user_key, new, labelled)
        ups = [(c, rule) for c, lab, rule in linkable if lab == "update"]
        cons = [(c, rule) for c, lab, rule in linkable if lab == "contradiction"]
        slot_n = sum(1 for m in self.mems.get(user_key, {}).values() if m.fact_key == new.fact_key)
        feats = [features(c, new, rule, slot_n) for c, rule in ups]
        d = choose(self.setting, feats)
        links = []
        if d["R"] is not None:
            c, rule = ups[d["R"]]
            links.append(("supersession", c.mid, rule))
        elif d["T"] is not None:
            c, rule = ups[d["T"]]
            links.append(("succession", c.mid, rule))
        if cons:
            links.append(("conflict", cons[0][0].mid, cons[0][1]))
        if ups or cons:
            self._pending = {"user": user_key, "new_text": new.text, "slot": new.fact_key, "decision": d,
                             "cands": [dict(f, mid=c.mid, idx=i, old_text=c.text, pick=(i == 0))
                                       for i, ((c, _), f) in enumerate(zip(ups, feats))],
                             "conflict": cons[0][0].mid if cons else None}
        return links

    def add(self, user_key, udir, st, sid, attribute, evidence, vec, said_at, upos, add_index, recorded_at,
            element=None, subject_name="", user_name=None) -> Outcome:
        self._pending = None
        out = super().add(user_key, udir, st, sid, attribute, evidence, vec, said_at, upos, add_index, recorded_at,
                          element=element, subject_name=subject_name, user_name=user_name)
        row, self._pending = self._pending, None
        if out.action == "inserted":
            mems = self.mems[user_key]
            for kind, other, _ in out.links:
                if kind in ("supersession", "succession") and other in mems:
                    mems[other].comparable = False
            if row is not None:
                row["new"] = out.mid
                row["links"] = [(k, o, r) for k, o, r in out.links]
                self.link_log.append(row)
        return out

    def successions(self, user_key: str) -> list[dict]:
        rows = self._read(Q_DUMP_SUC, [{"u": sv(user_key)}])
        return sorted(({"predecessor": r["x"], "follower": r["y"], "rule": r["rule"]} for r in rows),
                      key=lambda x: (x["predecessor"], x["follower"]))

    def timeline(self, mid: str, later: bool = False) -> list[str]:
        """The memory's earlier (or later) values by the TypeDB functions `earlier_values` / `later_values`."""
        rows = self._read(Q_LATER if later else Q_EARLIER, [{"mid": sv(mid)}])
        return sorted(r["id"] for r in rows)
