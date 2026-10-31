#!/bin/sh
# Start the memory service in the background for a soak: hash embedder, admin endpoints on, token from
# var/secrets/service_token (a local throwaway token, never committed). PID in var/service.pid.
#   usage: sh scripts/ops/run_service_bg.sh <database> <logfile>
cd "$(dirname "$0")/../.." || exit 1
export TAM_SERVICE_TOKEN="$(cat var/secrets/service_token)" TAM_ADMIN=1
nohup .venv/bin/python scripts/run_service.py --port 8090 --embedder hash --admin --db "$1" >> "$2" 2>&1 &
echo $! > var/service.pid
