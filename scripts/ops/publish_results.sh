#!/bin/bash
# Every INTERVAL_S seconds: refresh results/ from runs/ (metrics only) and, if it changed, commit ONLY results/
# and push. Code and docs are committed by hand at milestones; this never sweeps in work in progress.
#   usage: nohup bash scripts/ops/publish_results.sh > /dev/null 2>&1 &     (log in var/publish_results.log)
INTERVAL_S="${INTERVAL_S:-7200}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LOG="$ROOT/var/publish_results.log"
cd "$ROOT" || exit 1
echo "$$" > var/publish_results.pid
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOG"; }
log "publisher started (pid $$), every ${INTERVAL_S}s"
while true; do
  python3 scripts/collect_results.py >> "$LOG" 2>&1
  (
    flock -w 300 9 || { log "git lock busy; skipping this round"; exit 0; }
    git add -A results/ >> "$LOG" 2>&1
    if git diff --cached --quiet -- results/; then
      log "no result changes"
    else
      git commit -q -m "Results refresh $(date -u +%Y-%m-%dT%H:%MZ)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- results/ >> "$LOG" 2>&1 \
        && git push -q origin main >> "$LOG" 2>&1 && log "pushed results refresh" || log "commit or push failed"
    fi
  ) 9>"$ROOT/var/git.lock"
  sleep "$INTERVAL_S"
done
