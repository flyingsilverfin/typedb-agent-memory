"""Define schema/memory.tql on a database of the running TypeDB server.

    python scripts/load_schema.py --db <name> [--recreate] [--schema PATH]

Without --recreate the database is created if missing; a database that already has a schema is left alone
(exit code 2), because defining the functions a second time fails with [FUN5] "already exists".
"""
import argparse
import sys

from tam.schema import SCHEMA_PATH, SCHEMA_VERSION, SchemaExists, define_schema, read_back
from tam.typedb import TypeDB, TypeDBError


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True, help="database name")
    ap.add_argument("--recreate", action="store_true", help="delete the database first if it exists")
    ap.add_argument("--schema", default=str(SCHEMA_PATH), help="schema file (default: schema/memory.tql)")
    a = ap.parse_args(argv)
    client = TypeDB()
    try:
        secs = define_schema(client, a.db, recreate=a.recreate, path=a.schema)
    except SchemaExists as e:
        print(e, file=sys.stderr)
        return 2
    except TypeDBError as e:
        print("define failed: %s %s\n%s" % (e.code, e.codes, e.message), file=sys.stderr)
        return 1
    types = read_back(client, a.db)
    print("defined %s (v%s) on %r in %.3fs: %d memory types, %d attribute types, %d relation types"
          % (a.schema, SCHEMA_VERSION, a.db, secs, len(types["memory_types"]), len(types["attribute_types"]),
             len(types["relation_types"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
