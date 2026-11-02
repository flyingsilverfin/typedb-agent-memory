#!/usr/bin/env bash
# I8: TypeDB HTTP API connection behaviour (TIME_WAIT without keep-alive, idle keep-alive timeout, headers, and
# commit ambiguity after a client timeout).   Usage: bash repro/I8/run.sh alpha|release   (about 2 minutes)
set -euo pipefail
ROOT=/home/user/typedb-agent-memory
BUILD=${1:?usage: run.sh alpha|release}
case "$BUILD" in
  alpha)   unset TAM_TYPEDB_DIST
           export TAM_VAR_DIR=$ROOT/var/repro/I8/alpha TAM_TYPEDB_HTTP=http://127.0.0.1:40080 TAM_TYPEDB_GRPC=127.0.0.1:41080 ;;
  release) export TAM_TYPEDB_DIST=$ROOT/server/dist/release-3.14.1/linux-arm64
           export TAM_VAR_DIR=$ROOT/var/repro/I8/release TAM_TYPEDB_HTTP=http://127.0.0.1:40085 TAM_TYPEDB_GRPC=127.0.0.1:41085 ;;
  *) echo "usage: run.sh alpha|release" >&2; exit 2 ;;
esac
PY=$ROOT/.venv/bin/python
PROBE=$ROOT/repro/I8/probe.py

wait_power() {  # the host's power guard may pause .venv python and TypeDB; do not measure while paused
  while [ "$(cat $ROOT/var/power_state 2>/dev/null || echo running)" != "running" ]; do
    echo "power guard: $(cat $ROOT/var/power_state); waiting"; sleep 20
  done
}
ctl() { (cd "$ROOT" && "$PY" -m server.ctl "$@"); }
trap 'ctl stop >/dev/null 2>&1 || true' EXIT

wait_power
ctl start
echo "== /v1/version: $(curl -s ${TAM_TYPEDB_HTTP}/v1/version)"
echo "== HTTP/2 cleartext (prior knowledge) on the same port: $(curl -s --http2-prior-knowledge -o /dev/null \
  -w 'HTTP/%{http_version} %{http_code}' ${TAM_TYPEDB_HTTP}/v1/version)"

(cd "$ROOT" && "$PY" "$PROBE" all) | tee "$TAM_VAR_DIR/probe.out"

# (e) what an idle keep-alive connection sees when the server stops (the only server-side close we found)
(cd "$ROOT" && "$PY" "$PROBE" hold) > "$TAM_VAR_DIR/hold.out" 2>&1 &
HOLD=$!
sleep 2
ctl stop
wait $HOLD || true
grep "^(e)" "$TAM_VAR_DIR/hold.out" || cat "$TAM_VAR_DIR/hold.out"
trap - EXIT
grep "^I8 " "$TAM_VAR_DIR/probe.out"
