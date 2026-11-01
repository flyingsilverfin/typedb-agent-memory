#!/bin/bash
# Keeps the power guard alive: every CHECK_S seconds, if the guard's PID is not a live power_guard.sh process,
# restart it in the last recorded state (var/power_state; paused when unknown), so a guard that died while
# paused comes back paused and still resumes only at its RESUME_AT threshold.
#   usage: nohup bash scripts/ops/guard_keeper.sh > /dev/null 2>&1 &     (log in var/power_guard.log)
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CHECK_S="${CHECK_S:-60}"
PID_FILE="${PID_FILE:-$ROOT/var/power_guard.pid}"
STATE_FILE="${STATE_FILE:-$ROOT/var/power_state}"
LOG="${LOG:-$ROOT/var/power_guard.log}"
GUARD="${GUARD:-$ROOT/scripts/ops/power_guard.sh}"
echo "$$" > "$ROOT/var/guard_keeper.pid"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) keeper: $*" >> "$LOG"; }
alive() {  # $1 = pid; true if it is a live, non-zombie process running the guard script
  [ -n "$1" ] && [ -r "/proc/$1/cmdline" ] || return 1
  s="$(ps -o stat= -p "$1" 2>/dev/null | cut -c1)"
  [ -n "$s" ] && [ "$s" != "Z" ] || return 1
  tr '\0' '\n' < "/proc/$1/cmdline" 2>/dev/null | grep -qx "$GUARD\|scripts/ops/power_guard.sh"
}
log "started (pid $$), checking every ${CHECK_S}s"
while true; do
  if ! alive "$(cat "$PID_FILE" 2>/dev/null)"; then
    state="$(cat "$STATE_FILE" 2>/dev/null)"; [ "$state" = "running" ] || state="paused"
    INITIAL_STATE="$state" nohup bash "$GUARD" > /dev/null 2>&1 &
    sleep 2
    log "guard was not running; restarted it in state '$state' (new pid $(cat "$PID_FILE" 2>/dev/null))"
  fi
  sleep "$CHECK_S"
done
