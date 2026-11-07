"""CO1 rendering variants of ONE retrieved set (docs/CO1.md).

The retrieved set is what the service's Search returned (fit assembly, its default 32,768-token budget), cut to the
first items that fit the reader's budget. It is a list of items; an item is a single message (`msg_<id>`) or a window
of consecutive messages of one session (`win_<first>_<last>`). The four arms differ only in how that same set of
messages is ordered and written:

* ``today``   the service's items verbatim, in Search (fused-rank) order. The control.
* ``chrono``  the same item strings, sorted by time: earliest message time, then the platform's Add order.
* ``session`` chronological, grouped by session under a session-date header; items of one session are in session
              order, touching items are joined, a gap inside a session is a blank line; the per-item date prefix
              moves into the header (a line keeps its own prefix only if its time differs from the header's).
* ``mm``      MemMachine's line format (declarative path, `DeclarativeMemory.string_from_episode_context` and
              `episode_model.episodes_to_string`): chronological, one line per message,
              `[Monday, May 08, 2023 at 01:56 PM] speaker: "text"` with the text JSON-encoded.

Pure functions; no TypeDB, no model. Message metadata (time, session, order) comes from the prepared Adds, which the
service stored verbatim; `service_content` re-creates the service's own item text so a capture can be checked against it
byte for byte.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

ARMS = ("today", "chrono", "session", "mm")


# ------------------------------------------------------------------------------------------------ messages
@dataclass(frozen=True)
class Msg:
    key: str            # the service's message id (32 hex), Search ids are msg_<key> / win_<key>_<key>
    user: str
    session: str
    seq: int            # position in the user's Add order (the platform's order)
    pos: int            # position inside its session
    ts_ms: Optional[int]
    content: str
    role: str
    src: str = ""       # the dataset's own message id (evidence labels use it)

    @property
    def prefix(self) -> str:
        return time_prefix(self.ts_ms)


def _h(*parts) -> str:
    return hashlib.sha256(json.dumps(list(parts), ensure_ascii=False).encode("utf-8")).hexdigest()


def message_key(user_id: str, request_id: str, index: int) -> str:
    """tam.service.core.message_key (copied: that module is being edited by another agent; a test pins it)."""
    return _h("msg", user_id, request_id, index)[:32]


def time_prefix(ts_ms: Optional[int]) -> str:
    """'[YYYY-MM-DD HH:MM] ' (UTC), as tam.service.assemble.render_time; '' without a timestamp."""
    if ts_ms is None:
        return ""
    d = dt.datetime.fromtimestamp(ts_ms / 1000, tz=dt.timezone.utc)
    return d.strftime("[%Y-%m-%d %H:%M] ")


def build_index(adds: Iterable[dict]) -> dict[str, dict[str, Msg]]:
    """user_id -> {message key -> Msg} from that user's Adds in platform order (prepared adds.jsonl lines)."""
    out: dict[str, dict[str, Msg]] = {}
    seqs: dict[str, int] = {}
    sess_pos: dict[tuple[str, str], int] = {}
    for a in adds:
        u = a["user_id"]
        for i, m in enumerate(a["messages"]):
            seq = seqs.get(u, 0)
            seqs[u] = seq + 1
            sk = (u, a["session_id"])
            pos = sess_pos.get(sk, 0)
            sess_pos[sk] = pos + 1
            key = message_key(u, a["request_id"], i)
            src = (a.get("_message_ids") or [""] * len(a["messages"]))[i]
            out.setdefault(u, {})[key] = Msg(key, u, a["session_id"], seq, pos, m.get("timestamp"), m["content"],
                                             m.get("role", "user"), src)
    return out


# ------------------------------------------------------------------------------------------------ items
@dataclass
class Item:
    id: str
    msgs: list[Msg]       # consecutive messages of one session, in session order
    content: str          # the service's text for this item

    @property
    def session(self) -> str:
        return self.msgs[0].session

    @property
    def t0(self) -> int:
        ts = [m.ts_ms for m in self.msgs if m.ts_ms is not None]
        return min(ts) if ts else -1

    @property
    def seq0(self) -> int:
        return self.msgs[0].seq


def service_content(msgs: Sequence[Msg]) -> str:
    """The service's item text (tam.service.assemble.render_block / single_item): prefix on the first line and again
    whenever the day changes; one message per line."""
    parts, prev = [], None
    for m in msgs:
        pre = m.prefix
        day = pre[:11]
        parts.append((pre if day != prev else "") + m.content)
        prev = day
    return "\n".join(parts)


def resolve_item(raw: dict, index: dict[str, Msg]) -> Item:
    """A Search item (`id`, `content`) -> Item with its member messages. Windows are the messages of the first
    member's session from the first to the last member's position."""
    pid = raw["id"]
    if pid.startswith("msg_"):
        msgs = [index[pid[4:]]]
    elif pid.startswith("win_"):
        a, _, b = pid[4:].partition("_")
        first, last = index[a], index[b]
        if first.session != last.session:
            raise ValueError("window across sessions: " + pid)
        by_pos = sorted((m for m in index.values() if m.session == first.session), key=lambda m: m.pos)
        msgs = by_pos[first.pos:last.pos + 1]
        assert msgs[0].key == a and msgs[-1].key == b, pid
    else:
        raise ValueError("unknown item id " + pid)
    return Item(pid, msgs, raw["content"])


def check_item(it: Item) -> bool:
    return service_content(it.msgs) == it.content


# ------------------------------------------------------------------------------------------------ renderers
# Every renderer returns a list of (text, [message keys]) "reader items"; the reader joins the texts with "\n".
def render_today(items: Sequence[Item]) -> list[tuple[str, list[str]]]:
    return [(it.content, [m.key for m in it.msgs]) for it in items]


def chrono_order(items: Sequence[Item]) -> list[Item]:
    return sorted(items, key=lambda it: (it.t0, it.seq0))


def render_chrono(items: Sequence[Item]) -> list[tuple[str, list[str]]]:
    return render_today(chrono_order(items))


def _runs(items: Sequence[Item]) -> list[list[Msg]]:
    """Items of one session -> runs of touching items (positions consecutive), each a list of messages."""
    runs: list[list[Msg]] = []
    for it in sorted(items, key=lambda i: i.msgs[0].pos):
        if runs and it.msgs[0].pos == runs[-1][-1].pos + 1:
            runs[-1].extend(it.msgs)
        else:
            runs.append(list(it.msgs))
    return runs


def render_session(items: Sequence[Item]) -> list[tuple[str, list[str]]]:
    groups: dict[str, list[Item]] = {}
    for it in items:
        groups.setdefault(it.session, []).append(it)
    ordered = sorted(groups.values(), key=lambda g: (min(i.t0 for i in g), min(i.seq0 for i in g)))
    out = []
    for g in ordered:
        runs = _runs(g)
        first = runs[0][0]
        head = first.prefix.strip()                      # '[YYYY-MM-DD HH:MM]' or ''
        title = "=== Session: %s ===" % head[1:-1] if head else "=== Session ==="
        blocks = []
        for run in runs:
            lines = [(m.prefix if m.prefix != first.prefix else "") + m.content for m in run]
            blocks.append("\n".join(lines))
        out.append((title + "\n" + "\n\n".join(blocks) + "\n", [m.key for r in runs for m in r]))
    return out


_LABEL = re.compile(r"^([^:\n]{1,60}): (.*)$", re.S)


def mm_line(m: Msg) -> str:
    """MemMachine's line: `[Monday, May 08, 2023 at 01:56 PM] speaker: "text"` (json.dumps, ensure_ascii False)."""
    if m.ts_ms is None:
        when = "[Unknown Date at Unknown Time] "
    else:
        d = dt.datetime.fromtimestamp(m.ts_ms / 1000, tz=dt.timezone.utc)
        when = "[%s at %s] " % (d.strftime("%A, %B %d, %Y"), d.strftime("%I:%M %p"))
    mt = _LABEL.match(m.content)
    speaker, text = (mt.group(1), mt.group(2)) if mt else (m.role, m.content)
    return when + "%s: %s" % (speaker, json.dumps(text, ensure_ascii=False))


def render_mm(items: Sequence[Item]) -> list[tuple[str, list[str]]]:
    out, seen = [], set()
    for it in chrono_order(items):
        for m in it.msgs:
            if m.key not in seen:
                seen.add(m.key)
                out.append((mm_line(m), [m.key]))
    return out


RENDERERS = {"today": render_today, "chrono": render_chrono, "session": render_session, "mm": render_mm}


def message_keys(rendered: Sequence[tuple[str, list[str]]]) -> list[str]:
    return [k for _, ks in rendered for k in ks]
