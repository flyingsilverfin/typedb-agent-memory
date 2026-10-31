#!/bin/sh
# Stage 1 soak: 12 hours, ~1M messages over 1,697 users, then steady load with fresh writes; TypeDB restarted
# every 20 minutes and the service every third restart (scripts/ops/restart_cycle.sh). Output in runs/soak/.
#   usage: TAM_SOAK_DB=<database> sh scripts/ops/run_soak_bg.sh
cd "$(dirname "$0")/../.." || exit 1
OUT=runs/soak/stage1_$(date -u +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
echo "$OUT" > var/current_soak
nohup .venv/bin/python scripts/soak.py --url http://127.0.0.1:8090 --token "$(cat var/secrets/service_token)" \
  --hours 12 --max-passes 3 --steady-fresh-add-rate 0.5 \
  --restart-cmd 'sh scripts/ops/restart_cycle.sh' --restart-every 20 \
  --watch-pid-file var/service.pid --watch-pid-file var/typedb/server.pid --out "$OUT" > "$OUT/soak.log" 2>&1 &
echo $! > var/soak.pid
