#!/bin/bash
# DR1: start or stop the memory service on its own port for one configuration (docs/DR1.md).
#   scripts/dr1_serve.sh start <s0|pack|dates|both> <answer_budget> [port] [db]
#   scripts/dr1_serve.sh stop  [pidfile]
# Needs `. var/dr1/env.sh` (TypeDB ports, var dir, token). The service is the real one (scripts/run_service.py, the real
# embedder with the shared cache), not a cache-only variant. Stops by pid only.
set -u
ROOT=/home/user/typedb-agent-memory
cd $ROOT
PY=$ROOT/.venv/bin/python
case "${1:-}" in
  start)
    cfg=$2; budget=$3; port=${4:-8320}; db=${5:-dr1}
    pack=0; dates=0
    case $cfg in s0) ;; pack) pack=1;; dates) dates=1;; both) pack=1; dates=1;; *) echo "bad config $cfg"; exit 2;; esac
    pidfile=$ROOT/var/dr1/service.pid; [ "$port" != 8320 ] && pidfile=$ROOT/var/dr1/service_$port.pid
    TAM_TAIL_PACK=$pack TAM_DATES=$dates TAM_ANSWER_BUDGET=$budget nohup $PY scripts/run_service.py --port $port --admin --db $db \
      > $ROOT/var/dr1/logs/service_${cfg}_${budget}_${port}.out 2>&1 &
    echo $! > $pidfile
    for i in $(seq 1 180); do curl -s http://127.0.0.1:$port/health | grep -q ok && { echo "up $cfg budget=$budget port=$port pid=$(cat $pidfile)"; exit 0; }; sleep 1; done
    echo "service did not come up"; exit 1;;
  stop)
    pidfile=${2:-$ROOT/var/dr1/service.pid}
    alive() { [ -d /proc/$1 ] && [ "$(awk '{print $3}' /proc/$1/stat 2>/dev/null)" != "Z" ]; }
    if [ -f $pidfile ]; then pid=$(cat $pidfile); if [ -n "$pid" ] && alive $pid; then kill $pid; for i in $(seq 1 60); do alive $pid || break; sleep 1; done; fi; rm -f $pidfile; fi;;
  *) sed -n 2,6p $0; exit 2;;
esac
