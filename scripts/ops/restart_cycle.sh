#!/bin/sh
# Called by the soak (--restart-cmd) at each scheduled restart, from the repo root.
# Restarts TypeDB every time; every third call also restarts the memory service, so the service's start-up
# reconciliation (TypeDB counts vs the keyword sidecar) is timed at scale. Times go to var/restart_cycle.log.
cd "$(dirname "$0")/../.." || exit 1
DB="${TAM_SOAK_DB:-soak}"
N=$(cat var/restart_count 2>/dev/null || echo 0); N=$((N + 1)); echo "$N" > var/restart_count
t0=$(date +%s)
.venv/bin/python -m server.ctl restart --timeout 900 || { echo "$(date -u +%FT%TZ) restart $N: TypeDB restart FAILED" >> var/restart_cycle.log; exit 1; }
t1=$(date +%s)
echo "$(date -u +%FT%TZ) restart $N: TypeDB ready in $((t1 - t0)) s" >> var/restart_cycle.log
if [ $((N % 3)) -eq 0 ]; then
  P=$(cat var/service.pid)
  kill "$P" 2>/dev/null
  i=0; while kill -0 "$P" 2>/dev/null && [ "$(ps -o stat= -p "$P" | cut -c1)" != "Z" ] && [ $i -lt 60 ]; do sleep 1; i=$((i + 1)); done
  sh scripts/ops/run_service_bg.sh "$DB" var/service_soak.log
  i=0; until curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:8090/health | grep -q 200; do
    sleep 1; i=$((i + 1)); [ $i -ge 900 ] && { echo "$(date -u +%FT%TZ) restart $N: service not ready after 900 s" >> var/restart_cycle.log; exit 1; }
  done
  echo "$(date -u +%FT%TZ) restart $N: service restarted, ready in $(( $(date +%s) - t1 )) s" >> var/restart_cycle.log
fi
