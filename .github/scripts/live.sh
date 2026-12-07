#!/usr/bin/env bash
# ALWAYS-ON scanner (one GitHub job at a time, chained back to back):
# - US session open : full day-trading scan ~20s after every 5-minute bar closes (strategies decide on
#                     closed bars), plus a 1-minute price watch in between (breakouts, stops, targets)
# - outside session : swing scan + news/filings every ~60 min (incl. nights and weekends)
# - right after the close: final day pass + the main swing pass of the day
# - app republished at most every ~7 min (GitHub Pages ~10 builds/hour), state saved ~hourly
# A hosted job may run 6h at most: after MAX_MIN this run starts the next one and exits.
set -u
BAR_SEC=${BAR_SEC:-300}
BAR_LAG=${BAR_LAG:-20}
WATCH_SEC=${WATCH_SEC:-60}
OFF_SEC=${OFF_SEC:-3600}
PUBLISH_SEC=${PUBLISH_SEC:-420}
COMMIT_SEC=${COMMIT_SEC:-3600}
MAX_MIN=${MAX_MIN:-340}
start=$(date +%s); last_pub=0; last_commit=$start; last_off=0; scans=0; prev=""; next_scan=0; last_watch=0; last_pre=0; last_post=0
log() { echo "$(date -u +%H:%M:%S) $*"; }
near_open() {   # the swing scan takes ~15 min: don't start it in the last 40 min before the bell (it delayed the open)
  python - <<'PY' 2>/dev/null
from datetime import datetime, timezone, timedelta
from tradinglab.core import calendar as cal
now = datetime.now(timezone.utc); s = cal.session(now.astimezone(cal.ET).date())
raise SystemExit(0 if s and timedelta(0) <= s[0] - now <= timedelta(minutes=40) else 1)
PY
}
alerts_n() { wc -l < lab/alerts.log 2>/dev/null || echo 0; }
last_alerts=$(alerts_n)
publish_if_alerted() {   # an alert just went to the phone: put it in the app now, not up to 7 min later
  local n; n=$(alerts_n)
  if [ "$n" != "$last_alerts" ] && [ $(( $(date +%s) - last_pub )) -ge 90 ]; then
    last_alerts=$n; log "new alert → publishing now"; publish
  fi
}
publish() { bash .github/scripts/publish_site.sh >/dev/null 2>&1 && log "published" || log "publish failed"; last_pub=$(date +%s); }
commit() { bash .github/scripts/commit_state.sh "$1" >/dev/null 2>&1 && log "state saved" || log "state save failed"; last_commit=$(date +%s); }
sync_kill() {   # kill switch is set from the phone via control.yml (a commit to main): honour it within one scan,
                # not only at the next hourly state commit. Read-only: a fetch, never a push.
  git fetch -q origin main 2>/dev/null || return 0
  if git cat-file -e FETCH_HEAD:lab/KILL_SWITCH 2>/dev/null; then
    [ -f lab/KILL_SWITCH ] || { git show FETCH_HEAD:lab/KILL_SWITCH > lab/KILL_SWITCH; log "kill switch ON (from main)"; }
  elif [ -f lab/KILL_SWITCH ]; then
    rm -f lab/KILL_SWITCH; log "kill switch OFF (from main)"
  fi
}
run() { sync_kill; python -m tradinglab cloud run --mode "$1" > /tmp/run.log 2>&1 || log "$1 scan failed: $(tail -1 /tmp/run.log | cut -c1-160)"; scans=$((scans + 1)); log "$1 scan #$scans: $(tail -1 /tmp/run.log | cut -c1-140)"; }
while :; do
  now=$(date +%s)
  [ $(( (now - start) / 60 )) -ge "$MAX_MIN" ] && { log "time budget reached"; break; }
  state=$(python -m tradinglab cloud session 2>/dev/null || echo error)
  if [ "$state" = "open" ]; then
    now=$(date +%s)
    if [ "$now" -ge "$next_scan" ]; then
      run day
      now=$(date +%s); next_scan=$(( (now / BAR_SEC + 1) * BAR_SEC + BAR_LAG ))   # right after the next bar closes
      if [ $((now - last_pub)) -ge "$PUBLISH_SEC" ]; then publish; last_alerts=$(alerts_n); else publish_if_alerted; fi
      [ $((now - last_commit)) -ge "$COMMIT_SEC" ] && commit "live day"
    elif [ $((now - last_watch)) -ge "$WATCH_SEC" ]; then
      python -m tradinglab cloud watch > /tmp/watch.log 2>&1 && log "watch: $(tail -1 /tmp/watch.log | cut -c1-120)" || log "watch failed: $(tail -1 /tmp/watch.log | cut -c1-120)"
      last_watch=$(date +%s)
      publish_if_alerted
    fi
    now=$(date +%s); wait_s=$(( next_scan - now )); [ $((WATCH_SEC - (now - last_watch))) -lt "$wait_s" ] && wait_s=$((WATCH_SEC - (now - last_watch)))
    [ "$wait_s" -gt 0 ] && sleep "$wait_s"
  else
    if [ "$prev" = "open" ] && [ "$state" = "post" ]; then      # the bell just rang
      run day; commit "after close"; publish
      last_off=$(( $(date +%s) - OFF_SEC + 1500 ))            # main swing pass in ~25 min (daily bar is final by then)
    elif [ "$state" = "post" ] && [ $(( $(date +%s) - last_post )) -ge 900 ] && \
         out=$(python -m tradinglab cloud afterhours 2>&1 | tail -1) && last_post=$(date +%s) && case "$out" in *checked*) true ;; *) false ;; esac; then
      log "afterhours: $(echo "$out" | cut -c1-120)"; publish                 # after-hours: every 15 min, 4h after close
    elif [ "$state" = "pre" ] && [ $(( $(date +%s) - last_pre )) -ge 900 ]; then   # pre-market: every 15 min
      out=$(python -m tradinglab cloud premarket 2>&1 | tail -1); last_pre=$(date +%s)
      case "$out" in *checked*) log "premarket: $(echo "$out" | cut -c1-120)"; publish ;; esac
    elif [ $(( $(date +%s) - last_off )) -ge "$OFF_SEC" ] && ! near_open; then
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
