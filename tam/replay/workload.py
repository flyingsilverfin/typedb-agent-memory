"""The Stage 1 soak workload, built from prepared datasets (docs/DATA_FORMAT.md) without holding them in memory.

`Dataset.load()` streams `adds.jsonl` once and keeps, per Add, only its file offset and length, ids, message count
and the sha256 of every message (for verification). Payloads are re-read from disk when they are sent. The index
is shared by every pass, so a 3-pass replay of all four datasets (≈1,700 users, ≈150k Adds) costs ≈30 MB.

Users:

* passes: every dataset user is replayed once per pass under `<run tag>:pass<n>:<user_id>` (request and session
  ids get the same prefix), until at least `min_users` users are planned;
* big users: `big_users` synthetic users of about `big_messages` messages each, made by concatenating consecutive
  conversations of `big_source` (BEAM 1M by default, ≈2,100 messages each) under one user_id; every source session
  keeps its own session_id and every source question is asked of the big user.

Order: `largest-first` sorts users by Add count, descending (AML Cycle 1 disclosed "global-largest-next-record-v1
scheduling using estimated chunk counts"); `pass` keeps big users, then pass by pass in file order; `shuffle` is
seeded. Extension passes (when the soak outlasts the base workload) are ordered the same way.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from tam.replay.verify import message_digest

ORDERS = ("largest-first", "pass", "shuffle")


def strip_harness_fields(obj: Any) -> Any:
    """Drop every key starting with `_` (harness-only labels the service must never see), recursively."""
    if isinstance(obj, dict):
        return {k: strip_harness_fields(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [strip_harness_fields(v) for v in obj]
    return obj


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False, sort_keys=True)  # content parts (multimodal); not on Textual


@dataclass(slots=True)
class SourceAdd:
    ds: int  # index into Plan.datasets
    offset: int
    length: int
    request_id: str
    session_id: str
    n_messages: int
    digests: bytes  # 32-byte sha256 per message, concatenated


@dataclass
class SourceUser:
    ds: int
    dataset: str
    user_id: str
    adds: list[SourceAdd] = field(default_factory=list)
    questions: list[dict] = field(default_factory=list)  # {"qa_id", "query", "options"}
    n_messages: int = 0


class Dataset:
    """One prepared dataset, indexed by file offset."""

    def __init__(self, name: str, directory: Path, ds: int = 0, max_users: Optional[int] = None):
        self.name = name
        self.dir = Path(directory)
        self.ds = ds
        self.max_users = max_users
        self.users: dict[str, SourceUser] = {}
        self.orphan_questions = 0
        self._fh = None

    @property
    def adds_path(self) -> Path:
        return self.dir / "adds.jsonl"

    def load(self) -> "Dataset":
        if not self.adds_path.exists():
            raise FileNotFoundError(f"{self.adds_path} not found (python scripts/prepare_datasets.py {self.name})")
        offset = 0
        with open(self.adds_path, "rb") as fh:
            for line in fh:
                length = len(line)
                if line.strip():
                    rec = json.loads(line)
                    uid = rec["user_id"]
                    user = self.users.get(uid)
                    if user is None:
                        if self.max_users is not None and len(self.users) >= self.max_users:
                            offset += length
                            continue
                        user = self.users[uid] = SourceUser(ds=self.ds, dataset=self.name, user_id=uid)
                    msgs = rec["messages"]
                    blob = b"".join(message_digest(_content_text(m["content"])) for m in msgs)
                    user.adds.append(SourceAdd(self.ds, offset, length, rec["request_id"], rec["session_id"],
                                               len(msgs), blob))
                    user.n_messages += len(msgs)
                offset += length
        qpath = self.dir / "questions.jsonl"
        if qpath.exists():
            with open(qpath, "rb") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    q = json.loads(line)
                    user = self.users.get(q["user_id"])
                    if user is None:
                        self.orphan_questions += 1
                        continue
                    user.questions.append({"qa_id": q["qa_id"], "query": q["query"], "options": q.get("options")})
        return self

    def read_add(self, sa: SourceAdd) -> dict:
        """The Add record from disk, harness fields included; checks it is still what was indexed."""
        if self._fh is None:
            self._fh = open(self.adds_path, "rb")
        self._fh.seek(sa.offset)
        rec = json.loads(self._fh.read(sa.length))
        blob = b"".join(message_digest(_content_text(m["content"])) for m in rec["messages"])
        if rec["request_id"] != sa.request_id or blob != sa.digests:
            raise RuntimeError(f"{self.adds_path} changed since it was indexed (at {sa.request_id})")
        return rec

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def _opaque(kind: str, readable: str) -> str:
    return f"{kind}_{hashlib.sha256(readable.encode('utf-8')).hexdigest()}"


@dataclass
class PlannedUser:
    label: str  # pass<n> or big<n>
    group: str  # scheduling group for the per-dataset cap: the source dataset, or "big"
    readable_uid: str
    prefix: str
    sources: list[SourceUser]
    opaque: bool = False
    order: int = 0
    adds: list[SourceAdd] = field(default_factory=list)
    questions: list[dict] = field(default_factory=list)
    n_messages: int = 0

    def __post_init__(self) -> None:
        if not self.adds:
            for s in self.sources:
                self.adds.extend(s.adds)
                self.questions.extend(s.questions)
            self.n_messages = sum(a.n_messages for a in self.adds)

    def _sent(self, kind: str, readable: str) -> str:
        return _opaque(kind, readable) if self.opaque else readable

    @property
    def uid(self) -> str:
        return self._sent("u", self.readable_uid)

    def request_id(self, i: int) -> str:
        return self._sent("r", self.prefix + self.adds[i].request_id)

    def session_id(self, i: int) -> str:
        return self._sent("s", self.prefix + self.adds[i].session_id)

    def add_payload(self, i: int, datasets: list[Dataset]) -> dict:
        sa = self.adds[i]
        rec = datasets[sa.ds].read_add(sa)
        payload = strip_harness_fields(rec)
        payload["request_id"] = self.request_id(i)
        payload["user_id"] = self.uid
        payload["session_id"] = self.session_id(i)
        return payload

    def search_payload(self, q: dict, top_k: int) -> dict:
        payload = {"query": q["query"], "user_id": self.uid, "top_k": top_k}
        if q.get("options") is not None:  # AML omits options for open questions
            payload["options"] = q["options"]
        return payload


@dataclass
class Plan:
    datasets: list[Dataset]
    users: list[PlannedUser]  # base workload, dispatch order
    passes: int
    run_tag: str
    order: str
    seed: int
    opaque: bool
    big: list[PlannedUser] = field(default_factory=list)

    def make_pass(self, n: int, label: Optional[str] = None) -> list[PlannedUser]:
        """Every dataset user once, under `<run tag>:<label>:` (label `pass<n>` unless given, e.g. `fresh<k>`)."""
        label = label or f"pass{n}"
        users = []
        for d in self.datasets:
            for su in d.users.values():
                prefix = f"{self.run_tag}:{label}:"
                users.append(PlannedUser(label=label, group=d.name, readable_uid=prefix + su.user_id,
                                         prefix=prefix, sources=[su], opaque=self.opaque))
        return _ordered(users, self.order, random.Random(f"{self.seed}:pass{n}"))

    def size(self, users: Optional[list[PlannedUser]] = None) -> dict:
        users = self.users if users is None else users
        per_ds: dict[str, dict] = {}
        for u in users:
            row = per_ds.setdefault(u.group, {"users": 0, "adds": 0, "messages": 0, "questions": 0})
            row["users"] += 1
            row["adds"] += len(u.adds)
            row["messages"] += u.n_messages
            row["questions"] += len(u.questions)
        total = {k: sum(r[k] for r in per_ds.values()) for k in ("users", "adds", "messages", "questions")}
        return {"passes": self.passes, "run_tag": self.run_tag, "order": self.order, **total,
                "by_group": per_ds,
                "big_users": [{"user_id": b.uid, "sources": [s.user_id for s in b.sources], "adds": len(b.adds),
                               "messages": b.n_messages, "sessions": len({a.session_id for a in b.adds}),
                               "questions": len(b.questions)} for b in self.big],
                "max_adds_per_user": max((len(u.adds) for u in users), default=0)}


def _ordered(users: list[PlannedUser], order: str, rng: random.Random) -> list[PlannedUser]:
    if order == "largest-first":
        users = sorted(users, key=lambda u: -len(u.adds))  # stable
    elif order == "shuffle":
        users = list(users)
        rng.shuffle(users)
    elif order != "pass":
        raise ValueError(f"unknown order {order!r}; use one of {ORDERS}")
    return users


def load_datasets(names: list[str], data_dir: Path, max_users: Optional[int] = None) -> list[Dataset]:
    out = []
    for i, name in enumerate(names):
        path = Path(name) if "/" in name else Path(data_dir) / name
        out.append(Dataset(path.name, path, ds=i, max_users=max_users).load())
    return out


def build_plan(datasets: list[Dataset], *, min_users: int = 1500, big_users: int = 2, big_messages: int = 10_000,
               big_source: str = "beam_1m", order: str = "largest-first", run_tag: str = "soak",
               opaque: bool = False, seed: int = 0, max_passes: Optional[int] = None) -> Plan:
    per_pass = sum(len(d.users) for d in datasets)
    if per_pass == 0:
        raise ValueError("the datasets have no users")
    passes = max(1, math.ceil(min_users / per_pass))
    if max_passes is not None:  # a cap on database size wins over min_users
        passes = max(1, min(passes, max_passes))
    plan = Plan(datasets=datasets, users=[], passes=passes, run_tag=run_tag, order=order, seed=seed, opaque=opaque)

    if big_users > 0:
        source = next((d for d in datasets if d.name == big_source), None)
        if source is None:  # fall back to the dataset with the most messages per user
            source = max(datasets, key=lambda d: sum(u.n_messages for u in d.users.values()) / max(1, len(d.users)))
        pool = list(source.users.values())
        cursor = 0
        for b in range(1, big_users + 1):
            group: list[SourceUser] = []
            n = 0
            while n < big_messages and len(group) < len(pool):
                su = pool[cursor % len(pool)]
                cursor += 1
                group.append(su)
                n += su.n_messages
            prefix = f"{run_tag}:big{b}:"
            plan.big.append(PlannedUser(label=f"big{b}", group="big", readable_uid=prefix + source.name,
                                        prefix=prefix, sources=group, opaque=opaque))

    users = list(plan.big)
    for n in range(1, passes + 1):
        users.extend(plan.make_pass(n))
    plan.users = _ordered(users, order, random.Random(f"{seed}:base"))
    for i, u in enumerate(plan.users):
        u.order = i
    return plan
