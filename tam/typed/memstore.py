"""E1 typed insert: statements become typed memories in TypeDB through pre-registered templates, compared on insert
with the user's other memories of the same slot by the N2 typed-value classifier (tam/norm/relate.py).

* **Slot key** = (subject id, normalised attribute), stored as memory.tql's `fact_key` "<subject_id>|<attribute>", and
  for a many-valued attribute (value_card "many") also the element: "<subject_id>|<attribute>=<value key>" (hobby =
  tennis and hobby = bouldering are two facts that both hold; "no longer plays tennis" meets "plays tennis"); the
  attribute is the model's phrase normalised (`norm_attribute`: lower case, singular words, articles, the
  subject's own name and units dropped: "Sprint 1 deadlines" on "sprint 1" -> "deadline", "response time ms" ->
  "response time").
* **Slot adoption**: before comparing, a statement whose claim has cosine >= ADOPT (0.92) with a current memory of
  the same subject in another slot takes that memory's slot: the model named one fact with two attributes
  ("runtime version" and "technology stack" for Python 3.11). Calibrated on E0's same-thing labels of users outside
  every evaluation set: at 0.92 it joins 13 of 56 same-thing pairs of one subject and 1 of 81 others.
* **Schema validation**: the kind, cardinality, polarity, tense and time precision go to TypeDB exactly as the
  model wrote them; the schema (memory.tql + registry.tql) rejects any value outside its @values sets and any
  `about` without exactly one attribute and one value. A rejected statement is counted with its error code; it is
  never "fixed" by code. (Ollama's grammar already restricts the enums, so rejects should be rare.)
* **Typed comparison** (tam/norm, version v2): the new statement against every current memory of its slot, newest
  first. identical / equivalent / generalisation -> merged into that memory (its evidence grows, no new memory);
  refinement -> merged, and the memory takes the more detailed value and sentence; update -> a new memory and a
  supersession of the old one; contradiction -> a new memory and a conflict (both only when tam/typed/thing.py does
  not find the two sentences about different things: a generic attribute reused); addition / unrelated / unknown -> a
  new memory, no link. Every link records the classifier's rule.

TypeDB is the store: `dump()` reads every memory, its evidence, its slot and the links back from the database.
A Python mirror keeps what the classifier needs (facets inputs) and is checked against the dump.
"""
from __future__ import annotations

import datetime as dt
import random
import re
import time

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from tam.norm.relate import classify
from tam.norm.values import facets
from tam.tags.derive import lemma
from tam.typed import thing as TH
from tam.typed.registry import WRITE_LOCK, dv, iv, sv, tv
from tam.typedb import TypeDB, TypeDBError, vector_given

ADOPT = 0.92      # slot adoption: claim cosine within one subject (scripts/typed_e1_calib.py; docs/E1.md)
KIND_TYPE = {"fact": "user_memory", "preference": "preference_memory", "event": "event_memory",
             "intent": "intent_memory"}
NORM_VERSION = "v2"

# ------------------------------------------------------------------------------------------------ templates
T_MSG = ('given $u: string, $id: string, $spk: string, $c: string, $seq: integer, $at: datetime; '
         'match $sp isa memory_space, has user_key == $u; '
         'insert $m isa chat_source, has message_id == $id, has speaker == $spk, has content == $c, has seq == $seq, '
         'has said_at == $at; $o isa ownership, links (owner: $sp, owned: $m);')
T_MSG_ACT = ('given $id: string, $act: string; match $m isa chat_source, has message_id == $id; '
             'insert $m has speech_act == $act;')
Q_MSG = 'given $id: string; match $m isa chat_source, has message_id == $id; select $m;'


def _t_memory(type_label: str) -> str:
    return ('given $u: string, $mid: string, $c: string, $e: vector(1024, "float32"), $rec: datetime, $fk: string, '
            '$sid: string, $att: string, $val: string, $card: string, $pol: string, $ten: string, $kind: string; '
            'match $sp isa memory_space, has user_key == $u; $s isa subject, has subject_id == $sid; '
            'insert $m isa ' + type_label + ', has memory_id == $mid, has content == $c, has mem_embedding == $e, '
            'has recorded_at == $rec, has status "activated", has fact_key == $fk; '
            '$o isa ownership, links (owner: $sp, owned: $m); '
            '$a isa about, links (statement: $m, topic: $s), has slot_attribute == $att, has fact_value == $val, '
            'has value_card == $card, has claim_polarity == $pol, has claim_tense == $ten, has claim_kind == $kind;')


T_MEMORY = {k: _t_memory(t) for k, t in KIND_TYPE.items()}
T_FROM = ('given $mid: string, $vf: datetime, $g: string; match $m isa memory, has memory_id == $mid; '
          'insert $m has valid_from == $vf, has time_granularity == $g;')
T_TIMEX = ('given $mid: string, $x: string; match $m isa memory, has memory_id == $mid; '
           'insert $m has time_expression == $x;')
T_TO = ('given $mid: string, $vt: datetime; match $m isa memory, has memory_id == $mid; '
        'insert $m has valid_to == $vt;')
T_SOURCE = ('given $mid: string, $msg: string, $sc: double; '
            'match $m isa memory, has memory_id == $mid; $x isa chat_source, has message_id == $msg; '
            'insert $r isa sourcing, links (evidence: $x, sourced: $m), has evidence_score == $sc;')
T_REFINE = ('given $mid: string, $c: string, $e: vector(1024, "float32"), $val: string; '
            'match $m isa memory, has memory_id == $mid, has content $oc, has mem_embedding $oe; '
            '$a isa about, links (statement: $m), has fact_value $ov; '
            'delete has $oc of $m; has $oe of $m; has $ov of $a; '
            'insert $m has content == $c, has mem_embedding == $e; $a has fact_value == $val;')
T_SUPERSEDE = ('given $old: string, $new: string, $rule: string, $rec: datetime; '
               'match $a isa memory, has memory_id == $old; $b isa memory, has memory_id == $new; '
               'insert $r isa supersession, links (superseded: $a, successor: $b), has recorded_at == $rec, '
               'has relation_rule == $rule;')
T_CONFLICT = ('given $old: string, $new: string, $rule: string, $rec: datetime; '
              'match $a isa memory, has memory_id == $old; $b isa memory, has memory_id == $new; '
              'insert $r isa conflict, links (claim: $a, claim: $b), has recorded_at == $rec, '
              'has relation_rule == $rule;')
Q_SLOT = ('given $u: string, $fk: string; '
          'match $sp isa memory_space, has user_key == $u; $o isa ownership, links (owner: $sp, owned: $m); '
          '$m isa memory, has fact_key == $fk, has memory_id $id; '
          'not { $x isa supersession, links (superseded: $m); }; select $id;')
Q_DUMP = ('given $u: string; '
          'match $sp isa memory_space, has user_key == $u; $o isa ownership, links (owner: $sp, owned: $m); '
          '$m isa! $t, has memory_id $id, has content $c, has fact_key $fk, has recorded_at $rec; '
          '$a isa about, links (statement: $m, topic: $s), has slot_attribute $att, has fact_value $val, '
          'has value_card $card, has claim_polarity $pol, has claim_tense $ten, has claim_kind $kind; '
          '$s has subject_id $sid; '
          'select $t, $id, $c, $fk, $rec, $att, $val, $card, $pol, $ten, $kind, $sid;')
Q_DUMP_EV = ('given $u: string; '
             'match $sp isa memory_space, has user_key == $u; $o isa ownership, links (owner: $sp, owned: $m); '
             '$m isa memory, has memory_id $id; $r isa sourcing, links (sourced: $m, evidence: $x); '
             '$x has message_id $msg, has seq $seq; select $id, $msg, $seq;')
Q_DUMP_TIME = ('given $u: string; '
               'match $sp isa memory_space, has user_key == $u; $o isa ownership, links (owner: $sp, owned: $m); '
               '$m isa memory, has memory_id $id, has valid_from $vf, has time_granularity $g; select $id, $vf, $g;')
Q_DUMP_TIMEX = ('given $u: string; '
                'match $sp isa memory_space, has user_key == $u; $o isa ownership, links (owner: $sp, owned: $m); '
                '$m isa memory, has memory_id $id, has time_expression $x; select $id, $x;')
Q_DUMP_SUP = ('given $u: string; '
              'match $sp isa memory_space, has user_key == $u; $o isa ownership, links (owner: $sp, owned: $a); '
              '$r isa supersession, links (superseded: $a, successor: $b), has relation_rule $rule; '
              '$a has memory_id $x; $b has memory_id $y; select $x, $y, $rule;')
Q_DUMP_CON = ('given $u: string; '
              'match $sp isa memory_space, has user_key == $u; $o isa ownership, links (owner: $sp, owned: $a); '
              '$r isa conflict, links (claim: $a, claim: $b), has relation_rule $rule; '
              '$a has memory_id $x; $b has memory_id $y; select $x, $y, $rule;')

TEMPLATES = {k: v for k, v in globals().items() if k.startswith(("Q_", "T_")) and isinstance(v, str)}
TEMPLATES.update({f"T_MEMORY[{k}]": v for k, v in T_MEMORY.items()})

# ------------------------------------------------------------------------------------------------ attributes
_UNITS = {"ms", "millisecond", "milliseconds", "px", "kb", "mb", "gb", "tb", "usd", "eur", "gbp", "pct", "percent",
          "percentage", "km", "kg", "lb", "lbs", "mph", "fps", "sec", "secs", "second", "seconds", "min", "mins",
          "hr", "hrs", "in", "cm", "mm", "dollar", "dollars"}
_ATT_STOP = {"the", "a", "an", "of", "user", "user's", "users", "their", "his", "her", "my"}


def norm_attribute(att: str, subject_name: str = "") -> str:
    """'Sprint 1 Deadlines' on subject 'sprint 1' -> 'deadline'; 'response_time_ms' -> 'response time'."""
    s = (att or "").lower().replace("_", " ").replace("-", " ").replace("|", " ")
    s = re.sub(r"[^a-z0-9.%\s]+", " ", s)
    toks = [t for t in s.split() if t and t not in _ATT_STOP]
    name = [t for t in re.sub(r"[^a-z0-9\s]+", " ", (subject_name or "").lower()).split() if t not in _ATT_STOP]
    if name and len(toks) > len(name) and [lemma(t) for t in toks[:len(name)]] == [lemma(t) for t in name]:
        toks = toks[len(name):]
    while len(toks) > 1 and (toks[-1] in _UNITS or toks[-1] == "%"):
        toks = toks[:-1]
    toks = [lemma(t) if re.fullmatch(r"[a-z]+", t) else t for t in toks]
    return " ".join(toks).strip()


_EL_STOP = {"the", "a", "an", "of", "and", "or", "to", "for", "in", "on", "at", "with", "my", "their", "his", "her",
            "user", "user's", "no", "not", "never", "longer", "any", "some", "more", "less", "about", "using", "use"}


def kinds_compatible(a: str, b: str) -> bool:
    """Kinds that may share a slot's history: equal, or fact and preference (a preference is a fact about likes)."""
    return a == b or {a, b} <= {"fact", "preference"}


def single_item(value: str) -> bool:
    """One element, not a list: a list ("Flask, Python and SQLite") restates the set and keeps the attribute's slot."""
    return not re.search(r",|;|/|&|\+|\band\b|\bor\b", value or "", re.I)


def slot_element(value: str) -> str:
    """The key of one element of a many-valued attribute: content words of the value, singular, sorted ('Tennis' ->
    'tennis'; 'no longer plays tennis' -> 'play tennis'; 'candidate pool diversity' = 'diversity of candidate pool')."""
    toks = re.findall(r"[a-z0-9][a-z0-9.+#\-]*", (value or "").lower())
    toks = [lemma(t) if re.fullmatch(r"[a-z]+", t) else t for t in toks if t not in _EL_STOP]
    toks = sorted(set(toks))[:6]
    return " ".join(toks) or "unspecified"


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (s or "").lower()).strip("_") or "unspecified"


def iso(d: dt.datetime) -> str:
    return d.strftime("%Y-%m-%dT%H:%M:%S")


# ------------------------------------------------------------------------------------------------ mirror
@dataclass
class Mem:
    mid: str
    kind: str
    text: str
    value: str
    card: str
    polarity: str
    tense: str
    sid: str
    attribute: str
    fact_key: str
    evidence: list = field(default_factory=list)
    stated: list = field(default_factory=list)       # ISO dates said
    upos: int = 0
    add_index: int = 0
    start_label: Optional[str] = None
    start_prec: str = "message"
    start_source: str = "message"
    residual: set = field(default_factory=set)       # tam/typed/thing.py: what the sentence says besides the slot
    vec: object = None                                # the claim's embedding (slot adoption)
    current: bool = True                              # not superseded
    comparable: bool = True                           # E2b: a candidate for typed comparison (see tam/typed/links.py)

    def facet_input(self) -> dict:
        return {"mid": self.mid, "value": self.value, "text": self.text, "key": self.fact_key,
                "slot": self.fact_key, "stated": self.stated, "upos": self.upos, "add_index": self.add_index,
                "tense": self.tense, "neg": self.polarity == "negative", "card": self.card, "kind": self.kind,
                "start": {"label": self.start_label or (self.stated or [None])[0], "precision": self.start_prec,
                          "source": self.start_source}}


@dataclass
class Outcome:
    action: str                      # inserted | merged | refined | rejected
    mid: Optional[str] = None
    links: list = field(default_factory=list)       # (kind, other mid, rule)
    reason: str = ""
    attribute: Optional[str] = None  # the slot attribute used (after adoption)
    adopted: Optional[dict] = None   # {"from": fact_key, "to": fact_key, "cosine": c, "memory": mid}


class MemStore:
    LINK_Q = {"supersession": T_SUPERSEDE, "conflict": T_CONFLICT}     # E2b adds "succession" (tam/typed/links.py)

    def __init__(self, db: TypeDB, database: str, classify_on: bool = True, version: str = NORM_VERSION,
                 thing_guard: bool = True, adopt: Optional[float] = ADOPT):
        self.db = db
        self.database = database
        self.classify_on = classify_on
        self.thing_guard = thing_guard
        self.adopt = adopt
        self.guarded: list = []
        self.version = version
        self.mems: dict[str, dict[str, Mem]] = {}        # user_key -> mid -> Mem
        self.counter: dict[str, int] = {}
        self.rejects: list = []
        self.decisions: list = []
        self.seen_msgs: set = set()
        self.msg_text: dict[str, str] = {}               # message id -> content, for link policies (E2b); E1 ignores it

    def _write(self, queries: list, what: str, user_key: str) -> Optional[TypeDBError]:
        for attempt in range(10):
            with WRITE_LOCK:
                try:
                    with self.db.transaction(self.database, "write") as tx:
                        for q, rows in queries:
                            if rows:
                                tx.query(q, given_rows=rows)
                        tx.commit()
                    return None
                except TypeDBError as e:
                    if e.has("STC2") and attempt < 9:   # another process's commit (repro/I9): retry, with jitter
                        time.sleep(0.2 * (attempt + 1) + random.random() * 0.3)
                        continue
                    self.rejects.append({"user": user_key, "what": what, "code": e.code, "codes": e.codes[:4],
                                         "message": e.message[:300]})
                    return e
        return None

    def _read(self, q: str, rows: list) -> list[dict]:
        return self.db.query(self.database, q, given_rows=rows).rows

    # -------------------------------------------------------------------------------------------- messages
    def insert_messages(self, user_key: str, rows: list[dict]) -> None:
        """rows: {id, role, content, seq, at (datetime), act (gate act or None)}; idempotent per message id."""
        for r in rows:
            self.msg_text.setdefault(r["id"], r.get("content") or "")
        new = [r for r in rows if r["id"] not in self.seen_msgs]
        if not new:
            return
        fresh = []
        for r in new:
            if self._read(Q_MSG, [{"id": sv(r["id"])}]):
                self.seen_msgs.add(r["id"])
            else:
                fresh.append(r)
        if not fresh:
            return
        msg_rows = [{"u": sv(user_key), "id": sv(r["id"]), "spk": sv(r["role"] if r["role"] in ("user", "assistant")
                                                                       else "user"),
                     "c": sv(r["content"] or " "), "seq": iv(r["seq"]), "at": tv(iso(r["at"]))} for r in fresh]
        act_rows = [{"id": sv(r["id"]), "act": sv(r["act"])} for r in fresh if r.get("act") and r["role"] != "assistant"]
        if self._write([(T_MSG, msg_rows), (T_MSG_ACT, act_rows)], "messages", user_key) is None:
            self.seen_msgs.update(r["id"] for r in fresh)

    # -------------------------------------------------------------------------------------------- statements
    def new_mid(self, user_key: str, udir: str) -> str:
        self.counter[user_key] = self.counter.get(user_key, 0) + 1
        return f"{udir}:mem{self.counter[user_key]:04d}"

    def slot_current(self, user_key: str, fact_key: str) -> list[str]:
        return [r["id"] for r in self._read(Q_SLOT, [{"u": sv(user_key), "fk": sv(fact_key)}])]

    def _rel(self, old: Mem, new: Mem) -> tuple[str, str]:
        r = classify(facets(old.facet_input()), facets(new.facet_input()), self.version)
        label = r.label
        if r.swapped:
            label = {"refinement": "generalisation", "generalisation": "refinement"}.get(label, label)
        return label, r.rule

    def add(self, user_key: str, udir: str, st, sid: str, attribute: str, evidence: list[tuple[str, float]],
            vec, said_at: dt.datetime, upos: int, add_index: int, recorded_at: dt.datetime,
            element: Optional[str] = None, subject_name: str = "", user_name: Optional[str] = None) -> Outcome:
        """One statement (extract_v5.RawStatement with its subject and attribute resolved) -> TypeDB. `element`: for
        a many-valued attribute, the value's key (slot_element): each element of a set is its own slot."""
        fact_key = f"{sid}|{attribute}" + (f"={element}" if element else "")
        adopted = None
        if self.adopt is not None and vec is not None:
            # Slot adoption: the model named the same fact with another attribute ("runtime version" / "technology
            # stack" for Python 3.11): a current memory of the same subject whose claim is this close gives its slot.
            same = [m for m in self.mems.get(user_key, {}).values() if m.sid == sid and m.current and
                    m.comparable and m.vec is not None and m.fact_key != fact_key and kinds_compatible(m.kind, st.kind)
                    and ("=" in m.fact_key.split("|", 1)[-1]) == bool(element)]
            if same:
                v = np.asarray(vec, dtype=np.float64)
                sims = [float(np.asarray(m.vec, dtype=np.float64) @ v) for m in same]
                k = int(np.argmax(sims))
                if sims[k] >= self.adopt:
                    adopted = {"from": fact_key, "to": same[k].fact_key, "cosine": round(sims[k], 3),
                               "memory": same[k].mid}
                    attribute, fact_key = same[k].attribute, same[k].fact_key
        stated = said_at.date().isoformat()
        start_label = start_prec = None
        start_source = "message"
        if st.start:
            start_label, start_prec, start_source = st.start, st.precision, "explicit"
        if not st.value:
            self.rejects.append({"user": user_key, "what": "statement", "code": "EMPTY", "codes": ["EMPTY"],
                                 "message": "empty value (code)"})
            return Outcome("rejected", reason="empty value")
        mid = self.new_mid(user_key, udir)
        new = Mem(mid, st.kind, st.claim, st.value, st.card, st.polarity, st.tense, sid, attribute, fact_key,
                  [e for e, _ in evidence], [stated], upos, add_index, start_label, start_prec or "message",
                  start_source, TH.residual(st.claim, subject_name, attribute, st.value, user_name), vec)
        links: list = []
        if self.classify_on:
            cands = [self.mems[user_key][c] for c in self.slot_current(user_key, fact_key)
                     if c in self.mems.get(user_key, {})]
            cands.sort(key=lambda m: (m.upos, m.mid), reverse=True)
            labelled = [(c, *self._rel(c, new)) for c in cands]
            for c, label, rule in labelled:          # "new" is the claim; the outcome is in process.jsonl
                self.decisions.append({"user": user_key, "old": c.mid, "new_claim": new.text, "label": label,
                                       "rule": rule, "slot": fact_key, "old_value": c.value, "new_value": new.value})
            merge = next(((c, lab, rule) for c, lab, rule in labelled
                          if lab in ("identical", "equivalent", "generalisation", "refinement")), None)
            if merge is not None:
                c, lab, rule = merge
                out = self._merge(user_key, c, new, lab, rule, evidence, vec)
                out.attribute, out.adopted = attribute, adopted
                return out
            links = self.choose_links(user_key, new, labelled)
        kind_template = T_MEMORY.get(st.kind, T_MEMORY["fact"])        # an unknown kind reaches the schema's @values
        rec = iso(recorded_at)
        qs = [(kind_template, [{"u": sv(user_key), "mid": sv(mid), "c": sv(st.claim), "e": vector_given(vec),
                                "rec": tv(rec), "fk": sv(fact_key), "sid": sv(sid), "att": sv(attribute),
                                "val": sv(st.value), "card": sv(st.card), "pol": sv(st.polarity),
                                "ten": sv(st.tense), "kind": sv(st.kind)}])]
        from tam.typed.resolve import parse_date
        if st.start and parse_date(st.start):
            lo = parse_date(st.start)[0]
            qs.append((T_FROM, [{"mid": sv(mid), "vf": tv(lo.isoformat() + "T00:00:00"), "g": sv(st.precision)}]))
        else:
            qs.append((T_FROM, [{"mid": sv(mid), "vf": tv(iso(said_at)), "g": sv("instant")}]))
        if st.time_expr:
            qs.append((T_TIMEX, [{"mid": sv(mid), "x": sv(st.time_expr)}]))
        if st.end and parse_date(st.end):
            qs.append((T_TO, [{"mid": sv(mid), "vt": tv(parse_date(st.end)[1].isoformat() + "T23:59:59")}]))
        qs.append((T_SOURCE, [{"mid": sv(mid), "msg": sv(e), "sc": dv(max(-1.0, min(1.0, s)))} for e, s in evidence]))
        for kind, other, rule in links:
            q = self.LINK_Q[kind]
            qs.append((q, [{"old": sv(other), "new": sv(mid), "rule": sv(rule), "rec": tv(rec)}]))
        err = self._write(qs, f"memory {st.kind}", user_key)
        if err is not None:
            self.counter[user_key] -= 1
            return Outcome("rejected", reason=f"{err.code}: {err.message[:120]}", attribute=attribute,
                           adopted=adopted)
        self.mems.setdefault(user_key, {})[mid] = new
        for kind, other, _ in links:
            if kind == "supersession" and other in self.mems[user_key]:
                self.mems[user_key][other].current = False
        return Outcome("inserted", mid, links, attribute=attribute, adopted=adopted)

    def linkable(self, user_key: str, new: Mem, labelled: list) -> list:
        """The update / contradiction candidates (c, label, rule) that may be linked: compatible kinds, and the
        same-thing guard (tam/typed/thing.py) passes; blocked ones are logged in `guarded`. Newest first."""
        linkable = []
        for c, lab, rule in labelled:
            if lab in ("update", "contradiction") and not kinds_compatible(c.kind, new.kind):
                continue                       # a plan does not supersede a fact, nor a fact a plan
            if lab in ("update", "contradiction") and self.thing_guard and not TH.same_thing(c.residual,
                                                                                             new.residual):
                self.guarded.append({"user": user_key, "old": c.mid, "new_claim": new.text, "label": lab,
                                     "rule": rule,
                                     "jaccard": round(TH.jaccard(c.residual, new.residual), 3)})
                continue                       # different things in one slot: no link (tam/typed/thing.py)
            linkable.append((c, lab, rule))
        return linkable

    def choose_links(self, user_key: str, new: Mem, labelled: list) -> list:
        """E1's link rules: the newest update candidate supersedes, the newest contradiction candidate conflicts.
        Returns [(kind, other mid, rule)]. E2b's policies (tam/typed/links.py) override this."""
        linkable = self.linkable(user_key, new, labelled)
        links = [("supersession", c.mid, rule) for c, lab, rule in linkable if lab == "update"][:1]
        links += [("conflict", c.mid, rule) for c, lab, rule in linkable if lab == "contradiction"][:1]
        return links

    def _merge(self, user_key: str, c: Mem, new: Mem, label: str, rule: str, evidence, vec) -> Outcome:
        self.counter[user_key] -= 1                      # the new id was not used
        fresh = [(e, s) for e, s in evidence if e not in c.evidence]
        qs = [(T_SOURCE, [{"mid": sv(c.mid), "msg": sv(e), "sc": dv(max(-1.0, min(1.0, s)))} for e, s in fresh])]
        refined = label == "refinement" and new.text != c.text
        if refined:
            qs.append((T_REFINE, [{"mid": sv(c.mid), "c": sv(new.text), "e": vector_given(vec),
                                   "val": sv(new.value)}]))
        err = self._write(qs, "merge", user_key)
        if err is not None:
            return Outcome("rejected", reason=f"merge {err.code}")
        c.evidence += [e for e, _ in fresh]
        c.stated.append(new.stated[0])
        if refined:
            c.text, c.value, c.vec, c.residual = new.text, new.value, vec, new.residual
        return Outcome("refined" if refined else "merged", c.mid, [(label, c.mid, rule)])

    # -------------------------------------------------------------------------------------------- menu
    def known(self, user_key: str, sid: str, qvecs: list, k: int) -> list[str]:
        """The subject's current attributes with their latest values, most relevant to the chunk first (best cosine
        of one of the attribute's memories to a user message of the chunk), for the SUBJECTS menu: the model can
        reuse an attribute only if it sees it ("runtime version = Python 3.11" -> the user's "3.11.2" is an update
        of it, not a new "technology stack")."""
        mems = [m for m in self.mems.get(user_key, {}).values() if m.sid == sid and m.current]
        if not mems or k <= 0:
            return []
        Q = np.asarray(qvecs, dtype=np.float64) if len(qvecs) else None
        by_att: dict = {}
        for m in mems:
            sc = float((Q @ np.asarray(m.vec, dtype=np.float64)).max()) if Q is not None and m.vec is not None \
                else 0.0
            b = by_att.setdefault(m.attribute, {"score": -9.0, "mems": []})
            b["score"] = max(b["score"], sc)
            b["mems"].append(m)
        ranked = sorted(by_att.items(), key=lambda x: (-x[1]["score"], -max(m.upos for m in x[1]["mems"])))[:k]
        out = []
        for att, b in ranked:
            vals = []
            for m in sorted(b["mems"], key=lambda m: -m.upos):
                v = (m.value or "").strip()
                v = v if len(v) <= 40 else v[:37].rstrip() + "..."
                if m.polarity == "negative":
                    v = "not " + v
                if v and v not in vals:
                    vals.append(v)
            out.append(f"{att} = {' / '.join(vals[:2])}" if vals else att)
        return out

    # -------------------------------------------------------------------------------------------- dump
    def dump(self, user_key: str) -> dict:
        u = [{"u": sv(user_key)}]
        mems = {}
        for r in self._read(Q_DUMP, u):
            mems[r["id"]] = {"mid": r["id"], "type": r["t"], "kind": r["kind"], "text": r["c"],
                             "fact_key": r["fk"], "subject_id": r["sid"], "attribute": r["att"], "value": r["val"],
                             "card": r["card"], "polarity": r["pol"], "neg": r["pol"] == "negative",
                             "tense": r["ten"], "recorded_at": r["rec"], "evidence": [], "_seq": []}
        for r in self._read(Q_DUMP_EV, u):
            if r["id"] in mems:
                mems[r["id"]]["_seq"].append((int(r["seq"]), r["msg"]))
        for m in mems.values():
            m["evidence"] = [x for _, x in sorted(set(m.pop("_seq")))]
        for r in self._read(Q_DUMP_TIME, u):
            if r["id"] in mems:
                mems[r["id"]]["valid_from"] = r["vf"]
                mems[r["id"]]["time_granularity"] = r["g"]
        for r in self._read(Q_DUMP_TIMEX, u):
            if r["id"] in mems:
                mems[r["id"]]["time_expression"] = r["x"]
        sup = sorted(({"superseded": r["x"], "successor": r["y"], "rule": r["rule"]} for r in self._read(Q_DUMP_SUP, u)),
                     key=lambda x: (x["superseded"], x["successor"]))
        con, seen = [], set()
        for r in self._read(Q_DUMP_CON, u):
            k = tuple(sorted((r["x"], r["y"])))
            if k not in seen and r["x"] != r["y"]:
                seen.add(k)
                con.append({"a": k[0], "b": k[1], "rule": r["rule"]})
        con.sort(key=lambda x: (x["a"], x["b"]))
        return {"memories": sorted(mems.values(), key=lambda m: m["mid"]), "supersessions": sup, "conflicts": con}
