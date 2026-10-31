"""BM25 keyword sidecar: SQLite FTS5 next to TypeDB, which has no full-text index.

Rows are (message_id, user_key, content). TypeDB is the source of truth: the service writes a row only after the
TypeDB commit, the write is idempotent (INSERT OR IGNORE by message_id), an idempotent Add replay repairs missing
rows, and `rebuild_*` rebuilds rows from TypeDB.

Isolation: every row carries an indexed per-user token (`u` + 24 hex of sha256(user_id)); a search ANDs that token
with the query terms and also filters on the verbatim user_key in SQL, so a search never sees another user's rows.
bm25() gives the token column weight 0, so it does not affect scores. IDF statistics are global across users.

Tokenizer: FTS5 unicode61 with diacritics removed. It splits on whitespace and punctuation, so a run of CJK characters
is one token and CJK keyword recall is poor; a trigram tokenizer (SQLite >= 3.34 has one) is the later fix.
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

MAX_TERMS = 64
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being below between both but by
can could did do does doing down during each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other
our ours ourselves out over own same she should so some such than that the their theirs them themselves then there these
they this those through to too under until up very was we were what when where which while who whom why will with would
you your yours yourself yourselves s t d ll m re ve don didn doesn
""".split())

_SCHEMA = """
CREATE TABLE IF NOT EXISTS msg (
    id INTEGER PRIMARY KEY,
    message_id TEXT NOT NULL UNIQUE,
    user_key TEXT NOT NULL,
    utok TEXT NOT NULL,
    content TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS msg_user ON msg(user_key);
CREATE VIRTUAL TABLE IF NOT EXISTS msg_fts USING fts5(
    utok, content, content='msg', content_rowid='id', tokenize='unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS msg_ai AFTER INSERT ON msg BEGIN
    INSERT INTO msg_fts(rowid, utok, content) VALUES (new.id, new.utok, new.content);
END;
"""
_DELETE_TRIGGER = """
CREATE TRIGGER IF NOT EXISTS msg_ad AFTER DELETE ON msg BEGIN
    INSERT INTO msg_fts(msg_fts, rowid, utok, content) VALUES ('delete', old.id, old.utok, old.content);
END;
"""


def user_token(user_id: str) -> str:
    return "u" + hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:24]


def query_terms(query: str, max_terms: int = MAX_TERMS) -> list[str]:
    """Distinct lower-cased word tokens in query order, stopwords dropped (kept if nothing else remains), capped."""
    toks = _TOKEN_RE.findall(query.lower())
    seen: dict[str, None] = {}
    for t in toks:
        if t not in seen:
            seen[t] = None
    allt = list(seen)
    kept = [t for t in allt if t not in STOPWORDS and not (len(t) == 1 and t.isascii())]
    return (kept or allt)[:max_terms]


def fts_expression(utok: str, terms: Sequence[str]) -> str:
    """FTS5 MATCH text: the user token AND (any term). Every term is a quoted string, so no FTS5 syntax survives."""
    quoted = " OR ".join('"%s"' % t.replace('"', '""') for t in terms)
    return 'utok : "%s" AND content : (%s)' % (utok, quoted)


class KeywordIndex:
    def __init__(self, path: Path, *, max_terms: int = MAX_TERMS, busy_timeout_ms: int = 30_000):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_terms = max_terms
        self._busy = busy_timeout_ms
        self._pool: list[sqlite3.Connection] = []
        self._pool_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._writer = self._connect()
        self._writer.execute("PRAGMA journal_mode=WAL")
        self._writer.execute("PRAGMA synchronous=NORMAL")
        self._writer.executescript(_SCHEMA + _DELETE_TRIGGER)

    def _connect(self) -> sqlite3.Connection:
        c = sqlite3.connect(str(self.path), timeout=self._busy / 1000, check_same_thread=False,
                            isolation_level=None)
        c.execute("PRAGMA busy_timeout=%d" % self._busy)
        return c

    @contextmanager
    def _reader(self) -> Iterator[sqlite3.Connection]:
        with self._pool_lock:
            c = self._pool.pop() if self._pool else None
        if c is None:
            c = self._connect()
        try:
            yield c
        finally:
            with self._pool_lock:
                if len(self._pool) < 64:
                    self._pool.append(c)
                    c = None
            if c is not None:
                c.close()

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            c = self._writer
            if c.in_transaction:  # self-heal: a previous failure left the writer inside a transaction
                c.execute("ROLLBACK")
            c.execute("BEGIN IMMEDIATE")
            try:
                yield c
                c.execute("COMMIT")
            except BaseException:
                if c.in_transaction:
                    try:
                        c.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
                raise

    # -------------------------------------------------------------------------------------------- writes
    def add(self, user_id: str, rows: Iterable[tuple[str, str]]) -> int:
        """Insert (message_id, content) rows for one user; rows already present are ignored. Returns rows added."""
        utok = user_token(user_id)
        data = [(mid, user_id, utok, content) for mid, content in rows]
        if not data:
            return 0
        with self._write_tx() as c:
            ids = [d[0] for d in data]
            present = set()
            for i in range(0, len(ids), 500):
                part = ids[i:i + 500]
                present.update(r[0] for r in c.execute(
                    "SELECT message_id FROM msg WHERE message_id IN (%s)" % ",".join("?" * len(part)), part))
            c.executemany("INSERT OR IGNORE INTO msg (message_id, user_key, utok, content) VALUES (?, ?, ?, ?)", data)
        return len(set(ids) - present)

    def missing(self, message_ids: Sequence[str]) -> set[str]:
        if not message_ids:
            return set()
        with self._reader() as c:
            have = set()
            for i in range(0, len(message_ids), 500):
                part = list(message_ids[i:i + 500])
                q = "SELECT message_id FROM msg WHERE message_id IN (%s)" % ",".join("?" * len(part))
                have.update(r[0] for r in c.execute(q, part))
        return set(message_ids) - have

    def replace_user(self, user_id: str, rows: Iterable[tuple[str, str]]) -> int:
        """Atomically replace one user's rows. Returns the row count written."""
        utok = user_token(user_id)
        n = 0
        with self._write_tx() as c:
            c.execute("DELETE FROM msg WHERE user_key = ?", (user_id,))
            for mid, content in rows:
                c.execute("INSERT OR IGNORE INTO msg (message_id, user_key, utok, content) VALUES (?, ?, ?, ?)",
                          (mid, user_id, utok, content))
                n += 1
        return n

    def replace_all(self, users: Iterable[tuple[str, Iterable[tuple[str, str]]]]) -> dict[str, int]:
        """Atomically replace every row: users yields (user_id, rows). Readers see the old index until the commit.
        Holds the write lock for the whole rebuild, so run it with the service stopped (or at its startup)."""
        n_users = n_rows = 0
        with self._write_tx() as c:
            c.execute("DROP TRIGGER IF EXISTS msg_ad")
            c.execute("DELETE FROM msg")
            c.execute("INSERT INTO msg_fts(msg_fts) VALUES ('delete-all')")
            c.execute(_DELETE_TRIGGER)
            for user_id, rows in users:
                utok = user_token(user_id)
                batch = [(mid, user_id, utok, content) for mid, content in rows]
                c.executemany("INSERT OR IGNORE INTO msg (message_id, user_key, utok, content) VALUES (?, ?, ?, ?)",
                              batch)
                n_users += 1
                n_rows += len(batch)
        return {"users": n_users, "rows": n_rows}

    # -------------------------------------------------------------------------------------------- reads
    def search(self, user_id: str, query: str, limit: int = 200) -> list[tuple[str, float]]:
        """Top `limit` (message_id, bm25 score, higher is better) of this user's rows for the query's terms."""
        terms = query_terms(query, self.max_terms)
        if not terms:
            return []
        expr = fts_expression(user_token(user_id), terms)
        sql = ("SELECT m.message_id, bm25(msg_fts, 0.0, 1.0) AS s FROM msg_fts JOIN msg m ON m.id = msg_fts.rowid "
               "WHERE msg_fts MATCH ? AND m.user_key = ? ORDER BY s LIMIT ?")
        with self._reader() as c:
            return [(mid, -s) for mid, s in c.execute(sql, (expr, user_id, int(limit)))]

    def count(self, user_id: Optional[str] = None) -> int:
        with self._reader() as c:
            if user_id is None:
                return c.execute("SELECT count(*) FROM msg").fetchone()[0]
            return c.execute("SELECT count(*) FROM msg WHERE user_key = ?", (user_id,)).fetchone()[0]

    def counts_by_user(self) -> dict[str, int]:
        with self._reader() as c:
            return {u: n for u, n in c.execute("SELECT user_key, count(*) FROM msg GROUP BY user_key")}

    def contents(self, user_id: str) -> dict[str, str]:
        with self._reader() as c:
            return dict(c.execute("SELECT message_id, content FROM msg WHERE user_key = ?", (user_id,)))

    def delete(self, message_ids: Sequence[str]) -> None:
        """Remove rows (tests use this to simulate a sidecar write lost after the TypeDB commit)."""
        with self._write_tx() as c:
            c.executemany("DELETE FROM msg WHERE message_id = ?", [(m,) for m in message_ids])

    def integrity_check(self) -> bool:
        with self._reader() as c:
            try:
                c.execute("INSERT INTO msg_fts(msg_fts, rank) VALUES ('integrity-check', 1)")
                return True
            except sqlite3.DatabaseError:
                return False

    def close(self) -> None:
        with self._pool_lock:
            for c in self._pool:
                c.close()
            self._pool.clear()
        with self._write_lock:
            self._writer.close()
