#!/bin/bash
# Power guard: pause all job processes when the Mac's battery is low, resume when it has recharged.
#
# Reads the line the Mac writes every minute (scripts: /opt/project/battery_log.sh on the Mac), e.g.
#   2026-10-31T10:49:51Z 38% charging source=AC Power 2:23 remaining
# Every CHECK_S seconds:
#   - running and battery < PAUSE_BELOW%           -> SIGSTOP every job process, state "paused"
#   - running and the reading is older than STALE_S -> pause too (the level is unknown)
#   - paused and battery >= RESUME_AT% (fresh)      -> SIGCONT every job process, state "running"
#   - while paused, newly started job processes are stopped as well.
# Job processes: programs run as a virtualenv python (`.venv/bin/python`) or the TypeDB server (`tam_typedb_srv`).
# The Mac's CPU and GPU together can draw more than its charger supplies, so long runs can drain the battery.
#
#   usage: nohup bash scripts/ops/power_guard.sh > /dev/null 2>&1 &     (state in var/power_state, log in var/power_guard.log)
#   start running instead of paused: INITIAL_STATE=running

BATTERY_FILE="${BATTERY_FILE:-/opt/project/battery.log}"
PAUSE_BELOW="${PAUSE_BELOW:-10}"
RESUME_AT="${RESUME_AT:-80}"
CHECK_S="${CHECK_S:-30}"
STALE_S="${STALE_S:-600}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
STATE_FILE="${STATE_FILE:-$ROOT/var/power_state}"
LOG="${LOG:-$ROOT/var/power_guard.log}"
# A job process is matched by the program it runs (argv[0]), never by text elsewhere on its command line, so shells
# whose commands merely mention these paths are left alone.
PROG_RE="${PROG_RE:-(^|/)\.venv/bin/python[0-9.]*\$|(^|/)tam_typedb_srv\$}"

mkdir -p "$(dirname "$STATE_FILE")"
state="${INITIAL_STATE:-paused}"
echo "$state" > "$STATE_FILE"
echo "$$" > "$ROOT/var/power_guard.pid"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOG"; }
log "guard started (pid $$): state=$state, pause below ${PAUSE_BELOW}%, resume at ${RESUME_AT}%"

job_pids() {  # live job processes owned by this user, matched on argv[0]; zombies and this script excluded
  me="$(id -u)"
  for d in /proc/[0-9]*; do
    p="${d#/proc/}"
    [ "$p" = "$$" ] && continue
    [ "$(stat -c %u "$d" 2>/dev/null)" = "$me" ] || continue
    prog="$(tr '\0' '\n' < "$d/cmdline" 2>/dev/null | head -1)"
    [ -n "$prog" ] || continue
    printf '%s\n' "$prog" | grep -Eq "$PROG_RE" || continue
    s="$(ps -o stat= -p "$p" 2>/dev/null | cut -c1)"
    [ -n "$s" ] && [ "$s" != "Z" ] && echo "$p"
  done
}
signal_jobs() {  # $1 = STOP or CONT
  n=0
  for p in $(job_pids); do kill -"$1" "$p" 2>/dev/null && n=$((n + 1)); done
  echo "$n"
}

while true; do
  line="$(tail -1 "$BATTERY_FILE" 2>/dev/null)"
  pct="$(printf '%s' "$line" | grep -Eo '[0-9]+%' | head -1 | tr -d '%')"
  ts="$(printf '%s' "$line" | awk '{print $1}')"
  age=999999
  if [ -n "$ts" ]; then
    then_s="$(date -u -d "$ts" +%s 2>/dev/null)"
    [ -n "$then_s" ] && age=$(( $(date -u +%s) - then_s ))
  fi
  fresh=0; [ "$age" -le "$STALE_S" ] && [ -n "$pct" ] && fresh=1

  if [ "$state" = "running" ]; then
    if [ "$fresh" -eq 0 ]; then
      n="$(signal_jobs STOP)"; state=paused; echo paused > "$STATE_FILE"
      log "PAUSE: battery reading stale or missing (age ${age}s, line: '$line'); stopped $n processes"
    elif [ "$pct" -lt "$PAUSE_BELOW" ]; then
      n="$(signal_jobs STOP)"; state=paused; echo paused > "$STATE_FILE"
      log "PAUSE: battery ${pct}% < ${PAUSE_BELOW}% ($line); stopped $n processes"
    fi
  else
    if [ "$fresh" -eq 1 ] && [ "$pct" -ge "$RESUME_AT" ]; then
      n="$(signal_jobs CONT)"; state=running; echo running > "$STATE_FILE"
      log "RESUME: battery ${pct}% >= ${RESUME_AT}% ($line); continued $n processes"
    else
      for p in $(job_pids); do  # keep anything started while paused stopped too
        s="$(ps -o stat= -p "$p" 2>/dev/null | cut -c1)"
        [ "$s" != "T" ] && kill -STOP "$p" 2>/dev/null && log "stopped new job process $p while paused (battery ${pct:-?}%)"
      done
    fi
  fi
  sleep "$CHECK_S"
done
