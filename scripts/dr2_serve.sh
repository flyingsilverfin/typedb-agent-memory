#!/bin/bash
# DR2: TypeDB (var/dr2, ports 62629/63629, development mode) and service instances (docs/DR2.md). Stops by pid only.
#   scripts/dr2_serve.sh typedb-start | typedb-stop
#   scripts/dr2_serve.sh start <name> <port> <budget> <dates 0|1> <vg off|on|gated> [pack]
#   scripts/dr2_serve.sh stop <name>
set -u
ROOT=/home/user/typedb-agent-memory; cd $ROOT; . var/dr2/env.sh; PY=$ROOT/.venv/bin/python
mkdir -p var/dr2/logs var/dr2/pids
alive() { [ -d /proc/$1 ] && [ "$(awk '{print $3}' /proc/$1/stat 2>/dev/null)" != "Z" ]; }
case "${1:-}" in
  typedb-start) $PY -m server.ctl start;;
  typedb-stop) $PY -m server.ctl stop;;
  start) name=$2; port=$3
    TAM_TAIL_PACK=${7:-0} TAM_DATES=$5 TAM_VERSION_GROUPS=$6 TAM_ANSWER_BUDGET=$4 nohup $PY scripts/run_service.py --port $port --admin --db ${8:-dr1} > var/dr2/logs/service_$name.out 2>&1 &
    echo $! > var/dr2/pids/$name.pid
    for i in $(seq 1 240); do curl -s http://127.0.0.1:$port/health | grep -q ok && { echo "up $name port=$port"; exit 0; }; sleep 1; done; echo "service did not come up"; exit 1;;
  stop) f=var/dr2/pids/$2.pid
    if [ -f $f ]; then pid=$(cat $f); if [ -n "$pid" ] && alive $pid; then kill $pid; for i in $(seq 1 60); do alive $pid || break; sleep 1; done; fi; rm -f $f; fi;;
  *) sed -n 2,6p $0; exit 2;;
esac
