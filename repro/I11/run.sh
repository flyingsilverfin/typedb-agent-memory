#!/usr/bin/env bash
# I11: regression check of three older, non-vector findings (unicode-escape parser panic, variable-free schema match
# panic, long-string prefix-scan lookup). Usage: bash repro/I11/run.sh alpha|release
# Starts that build via server.ctl (development mode), runs i11.py, prints REPRODUCED / NOT REPRODUCED per check with
# the evidence, stops the server. Output is also saved to var/repro/I11/<build>/run.out.
set -uo pipefail
ROOT=/home/user/typedb-agent-memory
case "${1:-}" in
  alpha)
    unset TAM_TYPEDB_DIST
    export TAM_VAR_DIR=$ROOT/var/repro/I11/alpha TAM_TYPEDB_HTTP=http://127.0.0.1:40110 TAM_TYPEDB_GRPC=127.0.0.1:41110 ;;
  release)
    export TAM_TYPEDB_DIST=$ROOT/server/dist/release-3.14.1/linux-arm64
    export TAM_VAR_DIR=$ROOT/var/repro/I11/release TAM_TYPEDB_HTTP=http://127.0.0.1:40115 TAM_TYPEDB_GRPC=127.0.0.1:41115 ;;
  *) echo "usage: bash repro/I11/run.sh alpha|release" >&2; exit 2 ;;
esac
shift
PY=$ROOT/.venv/bin/python
wait_power() {
  while [ "$(cat "$ROOT/var/power_state" 2>/dev/null || echo running)" != "running" ]; do
    echo "power_state=$(cat "$ROOT/var/power_state"); waiting 30 s"; sleep 30
  done
}
wait_power
cd "$ROOT" || exit 1
mkdir -p "$TAM_VAR_DIR"
"$PY" -m server.ctl stop >/dev/null 2>&1   # a server left over from an earlier run of this script
"$PY" -m server.ctl start || exit 1
trap 'cd "$ROOT" && "$PY" -m server.ctl stop' EXIT
wait_power
"$PY" "$ROOT/repro/I11/i11.py" --build "${BUILD:-$(basename "$TAM_VAR_DIR")}" "$@" 2>&1 | tee "$TAM_VAR_DIR/run.out"
