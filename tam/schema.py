"""The memory schema (schema/memory.tql) and how to define it on a database."""
from __future__ import annotations

from pathlib import Path

from tam.config import REPO_ROOT
from tam.typedb import TypeDB

SCHEMA_PATH = REPO_ROOT / "schema" / "memory.tql"
SCHEMA_VERSION = "0.2"

MEMORY_TYPES = ("memory", "long_term_memory", "user_memory", "preference_memory", "skill_memory",
                "tool_trajectory_memory", "summary_memory", "event_memory")
FUNCTIONS = ("current_memories", "superseded_chain", "conflict_partners", "suppressed_messages", "evidence")
VECTOR_ATTRIBUTES = ("mem_embedding", "msg_embedding")


def schema_text(path: Path = SCHEMA_PATH) -> str:
    return Path(path).read_text()


class SchemaExists(Exception):
    """The database already has a schema. Defining the file again fails on the functions ([FUN5] 'already exists'),
    so a re-define needs recreate=True (or a migration)."""


def has_schema(client: TypeDB, database: str) -> bool:
    return bool(client.query(database, "match entity $t; select $t; limit 1;").rows)


def define_schema(client: TypeDB, database: str, *, recreate: bool = False, path: Path = SCHEMA_PATH) -> float:
    """Define the schema on `database`: created if missing, dropped first when recreate=True.
    Raises SchemaExists if the database already has a schema and recreate is False. Returns seconds."""
    if recreate:
        client.recreate_database(database)
    elif client.database_exists(database):
        if has_schema(client, database):
            raise SchemaExists("database %r already has a schema; pass recreate=True (--recreate) to start over"
                               % database)
    else:
        client.create_database(database)
    return client.query(database, schema_text(path), tx="schema").seconds


def read_back(client: TypeDB, database: str) -> dict[str, list[str]]:
    """Labels of the memory types, attribute types and relation types now defined."""
    q = {"memory_types": "match $t sub memory; select $t;",
         "attribute_types": "match attribute $t; select $t;",
         "relation_types": "match relation $t; select $t;"}
    return {k: sorted(set(client.query(database, v).column("t"))) for k, v in q.items()}
