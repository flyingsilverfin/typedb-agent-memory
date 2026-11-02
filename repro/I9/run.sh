#!/usr/bin/env bash
# I9: concurrent inserts of the same NEW string value conflict at commit ([STC2]) once the value is longer than
# 16 bytes. Usage: bash repro/I9/run.sh alpha|release
# Starts that build via server.ctl (development mode), runs `i9.py minimal`, prints REPRODUCED / NOT REPRODUCED,
# stops the server.
set -uo pipefail
ROOT=/home/user/typedb-agent-memory
case "${1:-}" in
  alpha)
    unset TAM_TYPEDB_DIST
    BIN=$ROOT/server/dist/ecb0ed89b9f8/linux-arm64/server/typedb_server_bin
    export TAM_VAR_DIR=$ROOT/var/repro/I9/alpha
    export TAM_TYPEDB_HTTP=http://127.0.0.1:40090 TAM_TYPEDB_GRPC=127.0.0.1:41090 ;;
  release)
    export TAM_TYPEDB_DIST=$ROOT/server/dist/release-3.14.1/linux-arm64
    BIN=$TAM_TYPEDB_DIST/server/typedb_server_bin
    export TAM_VAR_DIR=$ROOT/var/repro/I9/release
    export TAM_TYPEDB_HTTP=http://127.0.0.1:40095 TAM_TYPEDB_GRPC=127.0.0.1:41095 ;;
  *) echo "usage: bash repro/I9/run.sh alpha|release" >&2; exit 2 ;;
esac
PY=$ROOT/.venv/bin/python
wait_power() {
  while [ "$(cat "$ROOT/var/power_state" 2>/dev/null || echo running)" != "running" ]; do
    echo "power_state=$(cat "$ROOT/var/power_state"); waiting 30 s"; sleep 30
  done
}
wait_power
cd "$ROOT" || exit 1
"$PY" -m server.ctl start || exit 1
trap 'cd "$ROOT" && "$PY" -m server.ctl stop' EXIT
wait_power
echo "build: $1   server binary sha256: $(sha256sum "$BIN" | cut -c1-64)"
echo "GET /v1/version: $(curl -s "$TAM_TYPEDB_HTTP/v1/version")"
"$PY" "$ROOT/repro/I9/i9.py" minimal --n 4
