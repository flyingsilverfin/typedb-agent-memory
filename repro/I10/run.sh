#!/usr/bin/env bash
# I10: (a) a function called with the same argument on many rows is re-evaluated for every row (no per-argument
# caching); (b) claim: a join through a shared attribute instance is slower than through a relation.
#   bash repro/I10/run.sh alpha|release
# Starts that build via server.ctl (development mode), loads two small synthetic databases (i10_fn, i10_join; ~15 s),
# times the query variants (interleaved, median of 9), prints REPRODUCED / NOT REPRODUCED per part with the evidence,
# deletes the databases and stops the server. About 2 minutes.
set -u
ROOT=/home/user/typedb-agent-memory
BUILD=${1:-}
case "$BUILD" in
  alpha)
    export TAM_VAR_DIR=$ROOT/var/repro/I10/alpha TAM_TYPEDB_HTTP=http://127.0.0.1:40100 TAM_TYPEDB_GRPC=127.0.0.1:41100
    unset TAM_TYPEDB_DIST ;;
  release)
    export TAM_TYPEDB_DIST=$ROOT/server/dist/release-3.14.1/linux-arm64
    export TAM_VAR_DIR=$ROOT/var/repro/I10/release TAM_TYPEDB_HTTP=http://127.0.0.1:40105 TAM_TYPEDB_GRPC=127.0.0.1:41105 ;;
  *) echo "usage: bash $0 alpha|release" >&2; exit 2 ;;
esac

# The power guard SIGSTOPs TypeDB and .venv python on low battery: wait until it is running again.
while [ "$(cat "$ROOT/var/power_state" 2>/dev/null || echo running)" != "running" ]; do
  echo "power_state=$(cat "$ROOT/var/power_state"); waiting 30 s"; sleep 30
done

cd "$ROOT" || exit 2
mkdir -p "$TAM_VAR_DIR"
stop_server() { .venv/bin/python -m server.ctl stop; }
trap stop_server EXIT
.venv/bin/python -m server.ctl start || exit 1
echo "GET /v1/version: $(curl -s "$TAM_TYPEDB_HTTP/v1/version")"

.venv/bin/python "$ROOT/repro/I10/bench.py" --reps 9 --warm 2 --cleanup --json "$TAM_VAR_DIR/bench.json"
