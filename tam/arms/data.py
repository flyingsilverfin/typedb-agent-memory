"""Prepared datasets as the arms see them: messages with their Add, session and user positions.

Every arm builds its index offline from the prepared Adds (data/prepared/<ds>/adds.jsonl) in platform order, one
isolation scope per user_id. Nothing here reads a harness-only (`_`) field except the message ids, which map
results back to evidence labels.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from tam import config
from tam.service.core import message_key, public_id, render_time, timestamp_to_datetime
from tam.tier0 import base_id


@dataclass
class Msg:
    mid: str                 # prepared message id (may carry #pN)
    base: str                # evidence id (split parts folded)
    user_id: str
    session_id: str
    request_id: str
    index: int               # position inside its Add
    role: str
    content: str
    timestamp: Optional[int]
    upos: int = 0            # position in the user's message list (Add order)
    spos: int = 0            # position in its session's message list
    sidx: int = 0            # the session's position among the user's sessions (first-seen order)
    _rendered: Optional[str] = None
    _service_id: Optional[str] = None

    @property
    def rendered(self) -> str:
        """Exactly what the live service returns as a Search item's content: "[YYYY-MM-DD HH:MM] <content>"."""
        if self._rendered is None:
            ts = timestamp_to_datetime(self.timestamp, "message") if self.timestamp is not None else None
            prefix, _ = render_time(ts[0] if ts else None)
            self._rendered = prefix + self.content
        return self._rendered

    @property
    def date_prefix(self) -> str:
        r = self.rendered
        return r[:len(r) - len(self.content)]

    @property
    def service_id(self) -> str:
        """The live service's Search item id for this message, when it was added with the prepared ids."""
        if self._service_id is None:
            self._service_id = public_id(message_key(self.user_id, self.request_id, self.index))
        return self._service_id


@dataclass
class Add:
    request_id: str
    user_id: str
    session_id: str
    msgs: list


@dataclass
class Prepared:
    dataset: str
    adds: list
    msgs: list
    questions: list
    manifest: dict
    by_user: dict = field(default_factory=dict)       # user -> [Msg] in Add order
    sessions: dict = field(default_factory=dict)      # user -> {session_id: [Msg] in order}
    owner: dict = field(default_factory=dict)         # base id -> user

    @property
    def scored_questions(self) -> list:
        return [q for q in self.questions if q["evidence"]]

    def users(self) -> list:
        return list(self.by_user)


def build(dataset: str, adds_raw, questions: list, manifest: Optional[dict] = None) -> Prepared:
    adds, msgs = [], []
    by_user: dict = {}
    sessions: dict = {}
    owner: dict = {}
    rids: set = set()
    for a in adds_raw:
        uid, sid, rid = a["user_id"], a["session_id"], a["request_id"]
        if rid in rids:
            raise ValueError("request_id %r appears twice" % rid)
        rids.add(rid)
        group = []
        ulist = by_user.setdefault(uid, [])
        usess = sessions.setdefault(uid, {})
        if sid not in usess:
            usess[sid] = []
        slist = usess[sid]
        sidx = slist[0].sidx if slist else len(usess) - 1
        for i, (m, mid) in enumerate(zip(a["messages"], a["_message_ids"], strict=True)):
            b = base_id(mid)
            prev = owner.setdefault(b, uid)
            if prev != uid:
                raise ValueError("message id %r appears under two users (%r, %r)" % (b, prev, uid))
            msg = Msg(mid, b, uid, sid, rid, i, m.get("role", "user"), m["content"], m.get("timestamp"),
                      upos=len(ulist), spos=len(slist), sidx=sidx)
            ulist.append(msg)
            slist.append(msg)
            group.append(msg)
            msgs.append(msg)
        adds.append(Add(rid, uid, sid, group))
    return Prepared(dataset, adds, msgs, questions, manifest or {}, by_user, sessions, owner)


def load(dataset: str, limit_users: Optional[int] = None, root: Optional[Path] = None) -> Prepared:
    """Read data/prepared/<dataset>/. limit_users keeps the first N users in Add order (as tam/tier0.py)."""
    root = root or config.DATA_DIR / "prepared" / dataset
    kept: set = set()

    def adds_iter():
        with open(root / "adds.jsonl") as f:
            for line in f:
                a = json.loads(line)
                if limit_users is not None and a["user_id"] not in kept:
                    if len(kept) >= limit_users:
                        continue
                    kept.add(a["user_id"])
                yield a

    data = build(dataset, adds_iter(), [], None)
    questions = [json.loads(line) for line in open(root / "questions.jsonl")]
    data.questions = [q for q in questions if q["user_id"] in data.by_user]
    data.manifest = json.loads((root / "manifest.json").read_text())
    return data
