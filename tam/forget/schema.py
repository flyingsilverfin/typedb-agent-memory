"""The D1 schema extension (schema/retraction.tql): define it on a database that already has schema/memory.tql."""
from __future__ import annotations

from pathlib import Path

from tam.config import REPO_ROOT
from tam.typedb import TypeDB

EXTENSION_PATH = REPO_ROOT / "schema" / "retraction.tql"
EXTENSION_V2_PATH = REPO_ROOT / "schema" / "retraction_v2.tql"      # FV2: statement spans, hides, closure functions
MARKER_V2 = "span_id"
MARKER_ATTRIBUTE = "retraction_kind"   # a database defined by an earlier D1 build lacks retraction_active: recreate it


def extension_parts(path: Path = EXTENSION_PATH) -> tuple[str, str]:
    """(define query, redefine query): the file holds both; TypeDB runs them as separate schema queries."""
    text = Path(path).read_text()
    i = text.find("\nredefine")
    if i < 0:
        return text, ""
    return text[:i], text[i:]


def has_extension(client: TypeDB, database: str) -> bool:
    """True when the extension's attribute types exist (a variable-bound match: variable-free matches crash, I11)."""
    labels = client.query(database, "match attribute $t; select $t;").column("t")
    return any(str(x).split(":")[-1] == MARKER_ATTRIBUTE or str(x) == MARKER_ATTRIBUTE for x in labels)


def define_extension(client: TypeDB, database: str, path: Path = EXTENSION_PATH) -> float:
    """Define the extension (idempotent: does nothing when it is there already). Returns seconds."""
    if has_extension(client, database):
        return 0.0
    define, redefine = extension_parts(path)
    s = client.query(database, define, tx="schema").seconds
    if redefine.strip():
        s += client.query(database, redefine, tx="schema").seconds
    return s


def has_extension_v2(client: TypeDB, database: str) -> bool:
    labels = client.query(database, "match attribute $t; select $t;").column("t")
    return any(str(x).split(":")[-1] == MARKER_V2 or str(x) == MARKER_V2 for x in labels)


def define_extension_v2(client: TypeDB, database: str, path: Path = EXTENSION_V2_PATH) -> float:
    """Define schema/retraction_v2.tql (needs memory.tql and retraction.tql first). Idempotent. Returns seconds."""
    if has_extension_v2(client, database):
        return 0.0
    return client.query(database, Path(path).read_text(), tx="schema").seconds
