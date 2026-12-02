#!/usr/bin/env bash
# Live session loop: scan every ~3 minutes while the NYSE session is open.
# - phone alerts go out immediately from each scan (inside `cloud run`)
# - the app is republished at most every ~7 minutes (GitHub Pages allows ~10 builds/hour)
# - state is committed every ~60 minutes and at the end (keeps the repo small; bars are re-fetched
#   from the last saved point if a job dies, so nothing is lost)
# A hosted job may run at most 6h, the session is 6.5h: we stop after MAX_MIN and the next
# scheduled `live` run continues where this one left off.
set -u
SCAN_SEC=${SCAN_SEC:-180}
PUBLISH_SEC=${PUBLISH_SEC:-420}
COMMIT_SEC=${COMMIT_SEC:-3600}
MAX_MIN=${MAX_MIN:-335}
start=$(date +%s); last_pub=0; last_commit=$start; scans=0
log() { echo "$(date -u +%H:%M:%S) $*"; }
publish() { bash .github/scripts/publish_site.sh >/dev/null 2>&1 && log "published" || log "publish failed"; last_pub=$(date +%s); }
commit() { bash .github/scripts/commit_state.sh "$1" && log "state saved" || log "state save failed"; last_commit=$(date +%s); }
while :; do
  now=$(date +%s)
  if [ $(( (now - start) / 60 )) -ge "$MAX_MIN" ]; then log "time budget reached — next live run continues"; break; fi
  state=$(python -m tradinglab cloud session 2>/dev/null || echo error)
  case "$state" in
    pre)  sleep 60; continue ;;
    open) ;;
    *)    log "session: $state — leaving loop"; break ;;
  esac
  t0=$(date +%s)
  python -m tradinglab cloud run --mode day > /tmp/run.log 2>&1 || log "scan failed: $(tail -1 /tmp/run.log)"
  scans=$((scans + 1)); log "scan #$scans $(grep -o 'opportunities' /tmp/run.log >/dev/null; tail -1 /tmp/run.log | cut -c1-120)"
  now=$(date +%s)
  [ $((now - last_pub)) -ge "$PUBLISH_SEC" ] && publish
  [ $((now - last_commit)) -ge "$COMMIT_SEC" ] && commit "live day"
  spent=$(( $(date +%s) - t0 )); [ "$spent" -lt "$SCAN_SEC" ] && sleep $((SCAN_SEC - spent))
done
# final pass after the bell (only if the session has ended), then save + publish
[ "$(python -m tradinglab cloud session 2>/dev/null)" = "post" ] && { python -m tradinglab cloud run --mode day > /tmp/run.log 2>&1 || true; }
commit "live day end"
publish
log "done: $scans scans"
