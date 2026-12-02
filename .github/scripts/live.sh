#!/usr/bin/env bash
# ALWAYS-ON scanner (one GitHub job at a time, chained back to back):
# - US session open : day-trading scan every ~3 min (alerts go out immediately from each scan)
# - outside session : swing scan + news/filings every ~60 min (incl. nights and weekends)
# - right after the close: final day pass + the main swing pass of the day
# - app republished at most every ~7 min (GitHub Pages ~10 builds/hour), state saved ~hourly
# A hosted job may run 6h at most: after MAX_MIN this run starts the next one and exits.
set -u
SCAN_SEC=${SCAN_SEC:-180}
OFF_SEC=${OFF_SEC:-3600}
PUBLISH_SEC=${PUBLISH_SEC:-420}
COMMIT_SEC=${COMMIT_SEC:-3600}
MAX_MIN=${MAX_MIN:-340}
start=$(date +%s); last_pub=0; last_commit=$start; last_off=0; scans=0; prev=""
log() { echo "$(date -u +%H:%M:%S) $*"; }
publish() { bash .github/scripts/publish_site.sh >/dev/null 2>&1 && log "published" || log "publish failed"; last_pub=$(date +%s); }
commit() { bash .github/scripts/commit_state.sh "$1" >/dev/null 2>&1 && log "state saved" || log "state save failed"; last_commit=$(date +%s); }
run() { python -m tradinglab cloud run --mode "$1" > /tmp/run.log 2>&1 || log "$1 scan failed: $(tail -1 /tmp/run.log | cut -c1-160)"; scans=$((scans + 1)); log "$1 scan #$scans: $(tail -1 /tmp/run.log | cut -c1-140)"; }
while :; do
  now=$(date +%s)
  [ $(( (now - start) / 60 )) -ge "$MAX_MIN" ] && { log "time budget reached"; break; }
  state=$(python -m tradinglab cloud session 2>/dev/null || echo error)
  if [ "$state" = "open" ]; then
    t0=$(date +%s)
    run day
    [ $(( $(date +%s) - last_pub )) -ge "$PUBLISH_SEC" ] && publish
    [ $(( $(date +%s) - last_commit )) -ge "$COMMIT_SEC" ] && commit "live day"
    spent=$(( $(date +%s) - t0 )); [ "$spent" -lt "$SCAN_SEC" ] && sleep $((SCAN_SEC - spent))
  else
    if [ "$prev" = "open" ] && [ "$state" = "post" ]; then      # the bell just rang
      run day; commit "after close"; publish
      last_off=$(( $(date +%s) - OFF_SEC + 1500 ))            # main swing pass in ~25 min (daily bar is final by then)
    elif [ $(( $(date +%s) - last_off )) -ge "$OFF_SEC" ]; then
      run swing; publish; last_off=$(date +%s)
      [ $(( $(date +%s) - last_commit )) -ge "$COMMIT_SEC" ] && commit "live off-hours"
    fi
    sleep 60
  fi
  prev=$state
done
commit "live handoff"
publish
bash .github/scripts/ensure_chain.sh force
log "done: $scans scans; next run dispatched"
