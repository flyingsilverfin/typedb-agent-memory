"""N2 step 5: the Stage 3 resolver with the typed-value classifier deciding every supersession.

``ClassifiedStore`` is tam.typed.resolve.TypedStore (B0.2's v3a configuration: the 0.80 "same thing?" variants,
ordered never-claims, the echo-guard fix, extensions) where each place that would link two memories of a slot asks
relate.classify(older, newer) first:

* ``update`` -> the link the base rule makes (supersession when the starts are ordered, late-arriving history, or a
  conflict when they cannot be ordered);
* ``identical`` / ``equivalent`` / ``generalisation`` -> merge: the statement becomes evidence of the earlier memory;
  ``refinement`` -> merge, and the memory takes the more specific value and sentence;
* ``contradiction`` -> a conflict link;
* ``addition`` / ``unrelated`` / ``unknown`` -> both stay current, unlinked.

Statements about the past (history placement) and retractions are unchanged. Nothing else in the resolver changes.
"""
from __future__ import annotations

from tam.norm.relate import MERGE, classify
from tam.norm.values import facets
from tam.typed.resolve import (Conflict, Memory, Statement, TypedStore, _is_never, _said_order, _superset, before)


def mem_facets(m: Memory):
    return facets({"mid": m.mid, "value": m.value, "text": m.text, "key": m.key, "slot": m.slot,
                   "stated": m.stated, "upos": m.upos, "add_index": m.add_index, "tense": m.tense, "neg": m.neg,
                   "card": m.card, "kind": m.kind, "start": m.start.as_dict()})


class ClassifiedStore(TypedStore):
    version = "v1"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.decisions: list[dict] = []

    def _rel(self, old: Memory, new: Memory, where: str) -> str:
        r = classify(mem_facets(old), mem_facets(new), self.version)
        label = r.label
        if r.swapped:
            # classify ordered the pair by when it was said: `old` is the later statement, so "B is more specific"
            # means the stored memory is the more specific one (the merge keeps its value)
            label = {"refinement": "generalisation", "generalisation": "refinement"}.get(label, label)
        self.decisions.append({"where": where, "old": old.mid, "new": new.mid, "label": label, "rule": r.rule,
                               "swapped": r.swapped, "old_value": old.value, "new_value": new.value})
        return label

    def _merge(self, m: Memory, new: Memory, label: str, i: int, add_index: int, ev) -> None:
        self._add_evidence(m, ev)
        if label == "refinement":
            m.value, m.text, m.nvalue = new.value, new.text, new.nvalue
        self._note("merge", i, add_index, memory=m.mid, key=m.key, value=m.value, relation=label,
                   new_value=new.value)

    def _resolve(self, s: Statement, i: int, ev, add_index: int, rec: str) -> None:
        from dataclasses import replace
        if s.kind != "event":
            from tam.typed.resolve import norm_slot
            slot = norm_slot(s.key, self.user_names)
            card = self.slot_card.setdefault(slot, s.card)
            if card != s.card:
                s = replace(s, card=card)
                self._note("card-fixed", i, add_index, key=slot, card=card)
        new = self._make(s, ev, add_index, rec)
        vec = getattr(self, "_vec_now", None)
        if vec is not None:
            self.vec[new.mid] = vec
        pos = getattr(self, "_pos_now", None)
        if pos is not None:
            self.pos_vec[new.mid] = pos
        if self.same_thing is not None and vec is not None and new.card == "one":
            self._choose_variant(new, i, add_index)
        same = self._same_key(new.key)
        current = [m for m in same if m.open and not self.successors(m.mid) and m.tense != "past"]
        if s.correction:
            self._correct(new, s, i, add_index, rec, current)
            same = self._same_key(new.key)
            current = [m for m in same if m.open and not self.successors(m.mid) and m.tense != "past"]

        # 1. the same normalised value: a restatement (the changed-text supersession only if the classifier agrees)
        for m in current:
            if m.nvalue == new.nvalue and new.tense != "past" and s.change_text and self._may_supersede(new) \
                    and before(m.start, new.start) and self._rel(m, new, "changed-text") == "update":
                self.memories[new.mid] = new
                m.valid_to, m.valid_to_kind = new.start.label, "successor"
                self._supersede(m, new, rec)
                self._note("supersede", i, add_index, old=m.mid, new=new.mid, key=new.key, old_value=m.value,
                           new_value=new.value, valid_to=m.valid_to, via="changed-text")
                return
            if m.nvalue == new.nvalue and new.tense != "past":
                self._add_evidence(m, ev)
                m.corrects += [x for x in new.corrects if x not in m.corrects]
                if new.start.known and m.start.known and before(new.start, m.start) and not self.predecessors(m.mid):
                    m.start = new.start
                self._note("restate", i, add_index, memory=m.mid, key=m.key, value=m.value)
                for c in current:
                    if c is not m and c.nvalue != new.nvalue and before(c.start, new.start) \
                            and self._may_supersede(new) and not (self.ordered_never and _is_never(c) != _is_never(m)):
                        if self._rel(c, new, "restatement") != "update":
                            continue
                        c.valid_to, c.valid_to_kind = new.start.label, "successor"
                        self._supersede(c, m, rec)
                        self._note("supersede", i, add_index, old=c.mid, new=m.mid, key=m.key, old_value=c.value,
                                   new_value=m.value, valid_to=c.valid_to, via="restatement")
                return
        if new.tense == "past":
            for m in sorted(same, key=lambda x: not x.open):
                if m.nvalue == new.nvalue:
                    if m.open:
                        end = self._end_span(s, None)
                        m.valid_to = end.label if end else new.valid_to
                        m.valid_to_kind = "stated" if end else "bound"
                        self._add_evidence(m, ev)
                        self._note("close", i, add_index, memory=m.mid, key=m.key, valid_to=m.valid_to)
                    else:
                        self._add_evidence(m, ev)
                        self._note("restate-history", i, add_index, memory=m.mid, key=m.key, value=m.value)
                    return
            self.memories[new.mid] = new
            succ = [c for c in current if c.nvalue != new.nvalue and (not new.start.known or before(new.start, c.start)
                                                                     or not c.start.known)]
            if succ:
                c = self._splice_before(new, succ[0], rec)
                if new.valid_to_kind == "bound" and c.start.known and c.start.label:
                    new.valid_to, new.valid_to_kind = c.start.label, "successor"
                self._note("history", i, add_index, memory=new.mid, key=new.key, value=new.value, successor=c.mid)
            else:
                self._note("history", i, add_index, memory=new.mid, key=new.key, value=new.value, successor=None)
            return

        # 3. no current value: insert; closed values without a successor are linked only on an update
        if not current:
            self.memories[new.mid] = new
            linked = []
            for h in same:
                if h.mid != new.mid and not h.open and not self.successors(h.mid) and h.nvalue != new.nvalue \
                        and (not h.start.known or not new.start.known or before(h.start, new.start)) \
                        and self._rel(h, new, "history-link") == "update":
                    self._supersede(h, new, rec)
                    linked.append(h.mid)
            self._note("insert", i, add_index, memory=new.mid, key=new.key, value=new.value, linked_history=linked)
            self._never_conflicts(new, i, add_index, rec)
            return

        # 4. a different value than the current one(s): the classifier decides
        rels = {}
        for c in current:
            if c.nvalue == new.nvalue:
                continue
            if self.ordered_never and _is_never(c) != _is_never(new):
                continue                       # never-claim vs positive: _never_conflicts (classified there)
            rels[c.mid] = self._rel(c, new, "different-value")
        for c in current:
            lab = rels.get(c.mid)
            if lab in MERGE:
                self._merge(c, new, lab, i, add_index, ev)
                self.vec.pop(new.mid, None)
                self.pos_vec.pop(new.mid, None)
                return
        self.memories[new.mid] = new
        for c in current:
            lab = rels.get(c.mid)
            if lab is None:
                continue
            if lab == "contradiction":
                self.conflicts.append(Conflict(c.mid, new.mid, rec))
                self._note("conflict", i, add_index, a=c.mid, b=new.mid, key=new.key, a_value=c.value,
                           b_value=new.value, via="classifier")
                continue
            if lab != "update":
                self._note("coexist", i, add_index, old=c.mid, new=new.mid, key=new.key, old_value=c.value,
                           new_value=new.value, reason=lab)
                continue
            if before(c.start, new.start):
                c.valid_to, c.valid_to_kind = new.start.label, "successor"
                self._supersede(c, new, rec)
                self._note("supersede", i, add_index, old=c.mid, new=new.mid, key=new.key,
                           old_value=c.value, new_value=new.value, valid_to=c.valid_to)
            elif before(new.start, c.start):
                succ = self._splice_before(new, c, rec)
                new.valid_to, new.valid_to_kind = succ.start.label, "successor"
                self._note("history-late", i, add_index, memory=new.mid, successor=succ.mid, key=new.key,
                           value=new.value, current_value=c.value)
            else:
                self.conflicts.append(Conflict(c.mid, new.mid, rec))
                self._note("conflict", i, add_index, a=c.mid, b=new.mid, key=new.key, a_value=c.value,
                           b_value=new.value)
        if new.open and not self.successors(new.mid):
            self._never_conflicts(new, i, add_index, rec)

    def _never_conflicts(self, new: Memory, i: int, add_index: int, rec: str) -> None:
        if self.same_thing is None or new.mid not in self.vec:
            return
        neg_new = _is_never(new)
        paired = {frozenset((c.a, c.b)) for c in self.conflicts}
        cands = []
        for m in self.current():
            if m.mid == new.mid or _is_never(m) == neg_new or frozenset((m.mid, new.mid)) in paired:
                continue
            never, positive = (new, m) if neg_new else (m, new)
            nv = self.pos_vec.get(never.mid, self.vec.get(never.mid))
            sim = float(nv @ self.vec[positive.mid]) if nv is not None and positive.mid in self.vec else None
            if sim is not None and sim >= self.same_thing:
                cands.append((sim, m))
        same_slot = [c for c in cands if c[1].slot == new.slot]
        other = sorted((c for c in cands if c[1].slot != new.slot), key=lambda c: -c[0])[:1]
        for sim, m in same_slot + other:
            never, positive = (new, m) if neg_new else (m, new)
            first, second = (positive, never) if _said_order(positive) <= _said_order(never) else (never, positive)
            lab = self._rel(first, second, "never")
            if lab == "update" and second is positive:
                never.valid_to, never.valid_to_kind = positive.start.label, "successor"
                self._supersede(never, positive, rec)
                self._note("supersede", i, add_index, old=never.mid, new=positive.mid, key=positive.key,
                           old_value=never.value, new_value=positive.value, valid_to=never.valid_to,
                           via="after-never", cosine=round(sim, 3))
            elif lab == "contradiction":
                self.conflicts.append(Conflict(m.mid, new.mid, rec))
                self._note("conflict-never", i, add_index, a=m.mid, b=new.mid, a_key=m.key, b_key=new.key,
                           a_value=m.value, b_value=new.value, cosine=round(sim, 3))
            else:
                self._note("coexist", i, add_index, old=first.mid, new=second.mid, key=positive.key, reason=lab,
                           cosine=round(sim, 3))


class ClassifiedStoreV2(ClassifiedStore):
    version = "v2"
