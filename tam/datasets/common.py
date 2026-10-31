"""Shared machinery for the Stage 0 dataset loaders.

Everything here reproduces how the Agent Memory Leaderboard (AML) platform turns a source conversation into
Add requests, as far as it is documented or observed (docs/DATASETS.md has the evidence):

* every message carries its speaker label inside ``content`` ("Caroline: ...", "User: ...");
* a dataset ``system`` message is sent as role ``user`` with the label ``user``;
* a message longer than 8,000 characters, label included, is split into consecutive same-role messages, each
  re-labelled, that concatenate back to the full text;
* within one source session a new Add starts at 20 messages or 2,000 words, whichever comes first, and Adds
  never span sessions. Words are whitespace tokens of the rendered content (the platform's "frozen Adapter"
  counter is not published).

The output contract is docs/DATA_FORMAT.md.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

MAX_MESSAGE_CHARS = 8_000
MAX_ADD_MESSAGES = 20
MAX_ADD_WORDS = 2_000
SYSTEM_LABEL = "user"
USER_AGENT = "typedb-agent-memory-dataset-prep/1"

# Every key the platform may see in an Add request. Anything else must start with "_".
ADD_KEYS = ("request_id", "user_id", "session_id", "messages")
MESSAGE_KEYS = ("role", "content", "timestamp")


# --------------------------------------------------------------------------------------------- rendering
def word_count(text: str) -> int:
    """Adapter word count, approximated by whitespace tokens (the platform's counter is unpublished)."""
    return len(text.split())


def split_labelled(label: str | None, text: str, cap: int = MAX_MESSAGE_CHARS) -> list[str]:
    """Render ``"<label>: <text>"`` and split it into pieces of at most ``cap`` characters.

    The cap counts the label, and every piece carries the label again, so a piece is ``label + ": " + slice``.
    Joining the slices gives back ``text`` exactly. Without a label the text is cut into plain ``cap`` slices.
    """
    prefix = f"{label}: " if label else ""
    if len(prefix) + len(text) <= cap:
        return [prefix + text]
    room = cap - len(prefix)
    if room < 1:
        raise ValueError(f"label {label!r} leaves no room in a {cap}-character message")
    return [prefix + text[start:start + room] for start in range(0, len(text), room)]


def render_message(role: str, label: str | None, text: str, timestamp: int | None,
                   message_id: str) -> list[tuple[dict, str]]:
    """One source turn -> one or more AML messages, each paired with its stable message id.

    ``role`` is the source role; ``system`` becomes ``user`` with the label ``user``. A split turn gets ids
    ``<id>#p1``, ``<id>#p2``, ... (evidence matches any part).
    """
    if role == "system":
        role, label = "user", SYSTEM_LABEL
    if role not in ("user", "assistant"):
        raise ValueError(f"{message_id}: unsupported role {role!r}")
    pieces = split_labelled(label, text)
    out = []
    for n, piece in enumerate(pieces, start=1):
        msg: dict[str, Any] = {"role": role, "content": piece}
        if timestamp is not None:
            msg["timestamp"] = int(timestamp)
        out.append((msg, message_id if len(pieces) == 1 else f"{message_id}#p{n}"))
    return out


def chunk_messages(items: list[tuple[dict, str]], max_messages: int = MAX_ADD_MESSAGES,
                   max_words: int = MAX_ADD_WORDS) -> list[list[tuple[dict, str]]]:
    """Split one session's rendered messages into Add chunks, in source order.

    A new chunk starts when the current one already has ``max_messages`` messages or when adding the next
    message would take it over ``max_words`` words. A single message over ``max_words`` therefore ends up alone.
    """
    chunks: list[list[tuple[dict, str]]] = []
    current: list[tuple[dict, str]] = []
    words = 0
    for item in items:
        w = word_count(item[0]["content"])
        if current and (len(current) >= max_messages or words + w > max_words):
            chunks.append(current)
            current, words = [], 0
        current.append(item)
        words += w
    if current:
        chunks.append(current)
    return chunks


def base_id(message_id: str) -> str:
    """Strip a ``#p<n>`` split suffix."""
    return message_id.split("#p", 1)[0]


# --------------------------------------------------------------------------------------------- time
def to_ms(moment: datetime) -> int:
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return int(moment.timestamp() * 1000)


def ms_to_iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_naive_utc(value: str, fmt: str) -> int:
    """Parse a source time string that has no zone. Source times are read as UTC (see docs/DATASETS.md)."""
    return to_ms(datetime.strptime(value.strip(), fmt).replace(tzinfo=timezone.utc))


_LOCOMO_TIME = re.compile(r"^(\d{1,2}):(\d{2})\s*(am|pm)\s+on\s+(\d{1,2})\s+([A-Za-z]+),\s*(\d{4})$", re.I)


def parse_locomo_time(value: str) -> int:
    """``'1:56 pm on 8 May, 2023'`` -> Unix ms, read as UTC."""
    m = _LOCOMO_TIME.match(value.strip())
    if not m:
        raise ValueError(f"unparseable LoCoMo time {value!r}")
    hour, minute, ampm, day, month, year = m.groups()
    return parse_naive_utc(f"{int(hour)}:{minute} {ampm.upper()} {int(day)} {month} {year}", "%I:%M %p %d %B %Y")


_LME_TIME = re.compile(r"^(\d{4})/(\d{2})/(\d{2})\s*\([A-Za-z]{3}\)\s*(\d{2}):(\d{2})$")


def parse_lme_time(value: str) -> int:
    """``'2023/05/20 (Sat) 02:21'`` -> Unix ms, read as UTC. The weekday is not checked."""
    m = _LME_TIME.match(value.strip())
    if not m:
        raise ValueError(f"unparseable LongMemEval time {value!r}")
    y, mo, d, h, mi = (int(g) for g in m.groups())
    return to_ms(datetime(y, mo, d, h, mi, tzinfo=timezone.utc))


def parse_beam_anchor(value: str) -> int:
    """``'March-15-2024'`` -> Unix ms of midnight UTC that day."""
    return parse_naive_utc(value, "%B-%d-%Y")


# --------------------------------------------------------------------------------------------- files
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_blob_sha(path: Path) -> str:
    """The git object id of a file (sha1 of ``"blob <size>\\0" + bytes``), to check files against a git tree."""
    size = path.stat().st_size
    h = hashlib.sha1(f"blob {size}\0".encode())
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _verified(path: Path, sha256: str | None, git_sha: str | None) -> bool:
    if not path.is_file():
        return False
    if sha256 and sha256_file(path) != sha256:
        return False
    if git_sha and git_blob_sha(path) != git_sha:
        return False
    return True


FETCH_LOG: dict[str, str] = {}  # dest path -> where the bytes came from (cache, download, local copy)


def fetch(url: str, dest: Path, *, sha256: str | None = None, git_sha: str | None = None,
          fallbacks: Iterable[Path] = (), force: bool = False) -> Path:
    """Make ``dest`` hold the pinned file: reuse it, else download ``url``, else copy a verified local copy.

    Every file must be pinned by ``sha256`` and/or ``git_sha``; a mismatch is an error. Downloads go to
    ``dest.part`` and are renamed only after verification, so an interrupted fetch leaves nothing behind. A
    local copy is used only when the download fails (offline), and only if it matches the same pin.
    """
    if not (sha256 or git_sha):
        raise ValueError(f"{url}: refusing to fetch an unpinned file")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not force and _verified(dest, sha256, git_sha):
        FETCH_LOG[str(dest)] = "cache"
        return dest
    tmp = dest.with_name(dest.name + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
    except OSError as err:  # URLError, HTTPError and timeouts are OSErrors
        tmp.unlink(missing_ok=True)
        for fb in fallbacks:
            if _verified(Path(fb), sha256, git_sha):
                shutil.copyfile(fb, dest)
                FETCH_LOG[str(dest)] = f"local copy {fb} (download failed: {err})"
                return dest
        raise
    if not _verified(tmp, sha256, git_sha):
        got = sha256_file(tmp)
        tmp.unlink()
        raise ValueError(f"{url}: downloaded file does not match its pin (sha256 {got})")
    os.replace(tmp, dest)
    FETCH_LOG[str(dest)] = f"download {url}"
    return dest


def fetch_json(url: str, dest: Path, force: bool = False) -> Any:
    """Download a small JSON document once (e.g. a git tree listing at a pinned commit) and cache it."""
    if force or not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
        json.loads(data)
        tmp = dest.with_name(dest.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
    return json.loads(dest.read_text(encoding="utf-8"))


def iter_json_array(path: Path, block: int = 1 << 24) -> Iterator[Any]:
    """Stream the items of a top-level JSON array without loading the whole document."""
    decoder = json.JSONDecoder()
    with open(path, encoding="utf-8") as f:
        buf, pos, eof = "", 0, False

        def next_token(skip: str) -> str:
            """Advance past ``skip`` characters, reading more as needed; return the next char ('' at EOF)."""
            nonlocal buf, pos, eof
            while True:
                while pos < len(buf) and buf[pos] in skip:
                    pos += 1
                if pos < len(buf) or eof:
                    return buf[pos:pos + 1]
                buf, pos = f.read(block), 0
                eof = not buf

        if next_token(" \t\r\n") != "[":
            raise ValueError(f"{path}: not a JSON array")
        pos += 1
        while True:
            ch = next_token(" \t\r\n,")
            if ch == "]":
                return
            if not ch:
                raise ValueError(f"{path}: truncated JSON array")
            while True:
                try:
                    item, end = decoder.raw_decode(buf, pos)
                    # Accept only if a delimiter follows: a number cut at the buffer edge ("3" of "3.5")
                    # decodes short.
                    j = end
                    while j < len(buf) and buf[j] in " \t\r\n":
                        j += 1
                    if eof or (j < len(buf) and buf[j] in ",]"):
                        break
                except json.JSONDecodeError:
                    if eof:
                        raise
                more = f.read(block)
                eof = not more
                buf, pos = buf[pos:] + more, 0
            yield item
            pos = end


def write_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


class JsonlWriter:
    """Line-at-a-time JSONL writer that publishes atomically on ``close()``."""

    def __init__(self, path: Path):
        self.path = path
        self.tmp = path.with_name(path.name + ".tmp")
        self.f = open(self.tmp, "w", encoding="utf-8")
        self.n = 0

    def write(self, obj: dict) -> None:
        self.f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.n += 1

    def close(self) -> None:
        self.f.close()
        os.replace(self.tmp, self.path)

    def abort(self) -> None:
        self.f.close()
        self.tmp.unlink(missing_ok=True)


# --------------------------------------------------------------------------------------------- output
@dataclass
class Question:
    qa_id: str
    query: str
    answer: Any
    category: str | None
    category_raw: Any = None
    evidence: list[str] = field(default_factory=list)  # base message ids, before resolution
    options: list[str] | None = None
    question_time: str | None = None
    after_add_index: int | None = None
    governance: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)  # harness-only fields; keys must start with "_"


class PreparedWriter:
    """Writes ``adds.jsonl``, ``questions.jsonl`` and ``manifest.json`` for one dataset, streaming per user.

    Usage: for each sample ``begin_user``; ``add_session`` per source session in order; ``add_question`` per
    question; ``end_user``. Then ``finish(manifest)``. Evidence is resolved against the current user's
    message ids; references that do not resolve are dropped from ``evidence``, kept in
    ``_evidence_unresolved`` and counted.
    """

    def __init__(self, dataset: str, out_dir: Path):
        self.dataset = dataset
        self.out_dir = out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        self.adds = JsonlWriter(out_dir / "adds.jsonl")
        self.questions = JsonlWriter(out_dir / "questions.jsonl")
        self.c: Counter = Counter()
        self.categories: Counter = Counter()
        self.governance: Counter = Counter()
        self.unresolved_examples: list[str] = []
        self.users_seen: set[str] = set()
        self.user: str | None = None
        self.user_ids: set[str] = set()
        self.user_chunks = 0
        self.max_add_words = 0
        self.max_message_chars = 0

    # samples ---------------------------------------------------------------------------------------
    def begin_user(self, user_id: str) -> None:
        if self.user is not None:
            raise RuntimeError("end_user() was not called")
        if user_id in self.users_seen:
            raise ValueError(f"duplicate user_id {user_id}")
        self.users_seen.add(user_id)
        self.user, self.user_ids, self.user_chunks = user_id, set(), 0
        self.c["samples"] += 1

    def add_session(self, session_id: str, session_index: int, rendered: list[tuple[dict, str]],
                    source_messages: int) -> None:
        """Write the Adds of one source session. ``rendered`` comes from ``render_message`` in source order."""
        assert self.user is not None
        self.c["sessions"] += 1
        self.c["source_messages"] += source_messages
        if not rendered:
            self.c["empty_sessions"] += 1
            return
        for chunk_index, chunk in enumerate(chunk_messages(rendered)):
            messages = [m for m, _ in chunk]
            ids = [i for _, i in chunk]
            words = sum(word_count(m["content"]) for m in messages)
            self.max_add_words = max(self.max_add_words, words)
            for m in messages:
                self.max_message_chars = max(self.max_message_chars, len(m["content"]))
                if "timestamp" not in m:
                    self.c["messages_without_timestamp"] += 1
            self.adds.write({
                "request_id": f"{self.user}:chunk-{self.user_chunks}",
                "user_id": self.user,
                "session_id": session_id,
                "messages": messages,
                "_message_ids": ids,
                "_session_index": session_index,
                "_chunk_index": chunk_index,
            })
            self.user_chunks += 1
            self.c["adds"] += 1
            self.c["messages"] += len(messages)
            self.c["split_parts"] += sum(1 for i in ids if "#p" in i)
            self.user_ids.update(base_id(i) for i in ids)

    def add_question(self, q: Question) -> None:
        assert self.user is not None
        resolved, unresolved = [], []
        for ref in q.evidence:
            (resolved if ref in self.user_ids else unresolved).append(ref)
        resolved = list(dict.fromkeys(resolved))
        row: dict[str, Any] = {
            "qa_id": q.qa_id, "user_id": self.user, "query": q.query, "options": q.options,
            "answer": q.answer, "category": q.category, "category_raw": q.category_raw,
            "evidence": resolved, "question_time": q.question_time, "after_add_index": q.after_add_index,
            "governance": q.governance,
        }
        for k, v in q.extra.items():
            if not k.startswith("_"):
                raise ValueError(f"extra question field {k!r} must start with '_'")
            row[k] = v
        self.c["evidence_ambiguous"] += len(q.extra.get("_evidence_ambiguous", ()))
        if unresolved:
            row["_evidence_unresolved"] = unresolved
            self.c["evidence_unresolved"] += len(unresolved)
            if len(self.unresolved_examples) < 10:
                self.unresolved_examples.extend(f"{q.qa_id}: {r}" for r in unresolved[:2])
        self.questions.write(row)
        self.c["questions"] += 1
        self.c["evidence_refs"] += len(q.evidence)
        if resolved:
            self.c["questions_with_evidence"] += 1
        self.categories[q.category] += 1
        if q.governance:
            self.governance[q.governance] += 1

    def end_user(self) -> None:
        self.user, self.user_ids = None, set()

    # publishing ------------------------------------------------------------------------------------
    def counts(self) -> dict[str, Any]:
        c = self.c
        return {
            "samples": c["samples"], "sessions": c["sessions"], "source_messages": c["source_messages"],
            "messages": c["messages"], "split_parts": c["split_parts"], "adds": c["adds"],
            "questions": c["questions"], "questions_with_evidence": c["questions_with_evidence"],
            "evidence_refs": c["evidence_refs"], "evidence_unresolved": c["evidence_unresolved"],
            "evidence_ambiguous": c["evidence_ambiguous"],
            "messages_without_timestamp": c["messages_without_timestamp"], "empty_sessions": c["empty_sessions"],
            "max_add_words": self.max_add_words, "max_message_chars": self.max_message_chars,
            "categories": dict(sorted(self.categories.items(), key=lambda kv: str(kv[0]))),
            "governance": dict(sorted(self.governance.items())),
        }

    def finish(self, manifest: dict[str, Any]) -> dict[str, Any]:
        if self.user is not None:
            raise RuntimeError("end_user() was not called")
        manifest = dict(manifest)
        manifest["counts"] = {**self.counts(), **manifest.get("counts", {})}
        notes = list(manifest.get("notes", []))
        if self.c["evidence_unresolved"]:
            notes.append(f"{self.c['evidence_unresolved']} evidence references did not resolve to a message; "
                         f"examples: {'; '.join(self.unresolved_examples[:6])}")
        manifest["notes"] = notes
        self.adds.close()
        self.questions.close()
        write_json(self.out_dir / "manifest.json", manifest)
        return manifest

    def abort(self) -> None:
        self.adds.abort()
        self.questions.abort()


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fingerprint(*parts: Any, code: Iterable[str] = ()) -> str:
    """Identity of a preparation: pinned inputs and loader version, plus the source of the loader modules, so a
    code change re-prepares on the next run even if nobody bumps ``LOADER_VERSION``."""
    sources = [Path(__file__).read_bytes()] + [Path(f).read_bytes() for f in code]
    digest = hashlib.sha256(b"".join(hashlib.sha256(s).digest() for s in sources)).hexdigest()
    return hashlib.sha256(json.dumps([parts, digest], sort_keys=True, default=str).encode()).hexdigest()


def already_prepared(out_dir: Path, input_fingerprint: str) -> bool:
    """True when ``out_dir`` holds a complete preparation made from exactly these inputs and loader."""
    manifest = out_dir / "manifest.json"
    if not (manifest.is_file() and (out_dir / "adds.jsonl").is_file() and (out_dir / "questions.jsonl").is_file()):
        return False
    try:
        return json.loads(manifest.read_text(encoding="utf-8")).get("input_fingerprint") == input_fingerprint
    except (OSError, json.JSONDecodeError):
        return False


def natural_tokens(texts: Iterable[str], pattern: str) -> dict[str, int]:
    """Count the distinct matches of ``pattern`` in source text, for leak checks that must tolerate them."""
    rx = re.compile(pattern)
    found: Counter = Counter()
    for t in texts:
        found.update(rx.findall(t))
    return dict(sorted(found.items()))
