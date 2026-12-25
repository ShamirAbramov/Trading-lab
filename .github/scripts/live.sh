#!/usr/bin/env bash
# ALWAYS-ON scanner (one GitHub job at a time, chained back to back):
# - US session open : full day-trading scan ~20s after every 5-minute bar closes (strategies decide on
#                     closed bars, in the background), plus a 20-second price watch (breakouts, stops, targets)
# - outside session : swing scan + news/filings every ~60 min (incl. nights and weekends)
# - right after the close: final day pass + the main swing pass of the day
# - app republished at most every ~7 min (GitHub Pages ~10 builds/hour), state saved ~hourly
# A hosted job may run 6h at most: after MAX_MIN this run starts the next one and exits.
set -u
BAR_SEC=${BAR_SEC:-300}
BAR_LAG=${BAR_LAG:-20}
WATCH_SEC=${WATCH_SEC:-20}
OPENING_SEC=${OPENING_SEC:-30}       # NY opening momentum: check every 30 s during the session
OFF_SEC=${OFF_SEC:-3600}
PUBLISH_SEC=${PUBLISH_SEC:-420}
COMMIT_SEC=${COMMIT_SEC:-3600}
MAX_MIN=${MAX_MIN:-340}
WATCHDOG_SEC=${WATCHDOG_SEC:-1800}
start=$(date +%s); last_pub=0; last_commit=$start; last_off=0; scans=0; prev=""; next_scan=0; last_watch=0; last_pre=0; last_post=0; last_tase=0; last_wd=0
log() { echo "$(date -u +%H:%M:%S) $*"; }
near_open() {   # the swing scan takes ~15 min: don't start it in the last 40 min before the bell (it delayed the open)
  python - <<'PY' 2>/dev/null
from datetime import datetime, timezone, timedelta
from tradinglab.core import calendar as cal
now = datetime.now(timezone.utc); s = cal.session(now.astimezone(cal.ET).date())
raise SystemExit(0 if s and timedelta(0) <= s[0] - now <= timedelta(minutes=40) else 1)
PY
}
tase_opening() {   # 15.12: a ~10-min swing scan started at 10:02 Israel blocked the Tel Aviv live step, so the entry alerts
                  # came after two of three trades had already closed. Keep 09:45-10:50 Israel (Mon-Fri) free for it.
  python - <<'PY' 2>/dev/null
from datetime import datetime
from zoneinfo import ZoneInfo
il = datetime.now(ZoneInfo("Asia/Jerusalem")); m = il.hour * 60 + il.minute
raise SystemExit(0 if il.weekday() <= 4 and 9 * 60 + 45 <= m <= 10 * 60 + 50 else 1)
PY
}
handoff_before_open() {   # $1 = minutes left in this run
  LEFT="$1" python - <<'PY' 2>/dev/null
import os
from datetime import datetime, timezone, timedelta
from tradinglab.core import calendar as cal
now = datetime.now(timezone.utc); s = cal.session(now.astimezone(cal.ET).date())
left = timedelta(minutes=int(os.environ["LEFT"]))
ok = s and timedelta(0) < s[0] - now <= timedelta(minutes=60) and now + left < s[0] + timedelta(minutes=150)
raise SystemExit(0 if ok else 1)
PY
}
day_pid=0; scan_pending=0; ag_pid=0; last_ag=0; ml_pid=0; last_ml=0
# Research only: the New York ML archive (Yahoo replay weekly + Alpaca back-fill when the owner's free data keys are
# set). Heavy, so only while both exchanges are closed (weekends, 21:00-07:00 UTC), in the background, every 30 min.
kick_ml() {
  [ "$ml_pid" -gt 0 ] && kill -0 "$ml_pid" 2>/dev/null && return 0
  [ $(( $(date +%s) - last_ml )) -ge 1800 ] || return 0
  [ $(( ($(date +%s) - start) / 60 )) -lt $(( MAX_MIN - 55 )) ] || return 0   # not when this run is about to hand off
  local dow hr; dow=$(date -u +%u); hr=$(date -u +%H); hr=$((10#$hr))
  [ "$dow" -ge 6 ] || [ "$hr" -ge 21 ] || [ "$hr" -lt 7 ] || return 0
  last_ml=$(date +%s)
  ( o=$(timeout 3000 python -m tradinglab cloud ml-train 2>&1 | tail -1); log "ml-train: $(echo "$o" | cut -c1-160)" ) &
  ml_pid=$!
}
# AI review desk (shadow mode, agents.py): in the background every ~2 min, only when the owner's Gemini key is set.
# It reads signals and writes lab/agents.json; it never touches a trade, an order or an alert.
kick_agents() {
  [ -n "${GEMINI_API_KEY:-}" ] || return 0
  [ "$ag_pid" -gt 0 ] && kill -0 "$ag_pid" 2>/dev/null && return 0
  [ $(( $(date +%s) - last_ag )) -ge 120 ] || return 0
  last_ag=$(date +%s)
  ( o=$(python -m tradinglab cloud agents 2>&1 | tail -1); case "$o" in *'"reviewed": 0'*) ;; *) log "agents: $(echo "$o" | cut -c1-120)" ;; esac ) &
  ag_pid=$!
}
# Chart data for the app (owner 22.12): candles + the robot's entries/targets, in the background every ~5 min.
ch_pid=0; last_ch=0
kick_charts() {
  [ "$ch_pid" -gt 0 ] && kill -0 "$ch_pid" 2>/dev/null && return 0
  [ $(( $(date +%s) - last_ch )) -ge 300 ] || return 0
  last_ch=$(date +%s)
  ( o=$(timeout 240 python -m tradinglab cloud charts 2>&1 | tail -1); case "$o" in *'"errors": []'*) ;; *) log "charts: $(echo "$o" | cut -c1-120)" ;; esac ) &
  ch_pid=$!
}
busy() { [ "$day_pid" -gt 0 ] && kill -0 "$day_pid" 2>/dev/null; }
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
# Scan time cap (owner 15.12): the day scan cuts its own data fetch at TRADINGLAB_SCAN_FETCH_SEC (cloud.py) and
# this outer limit is only a backstop for a hang. Day: 7 min; swing (blocks this loop, so Tel Aviv waits): 25 min.
SCAN_MAX_DAY=${SCAN_MAX_DAY:-420}
SCAN_MAX_SWING=${SCAN_MAX_SWING:-1500}
run() {
  sync_kill
  local cap=$SCAN_MAX_SWING; [ "$1" = "day" ] && cap=$SCAN_MAX_DAY
  timeout --kill-after=20 "$cap" python -m tradinglab cloud run --mode "$1" > /tmp/run.log 2>&1
  local rc=$?
  if [ "$rc" = 124 ] || [ "$rc" = 137 ]; then
    log "$1 scan cut by the time cap ($cap s)"
    grep -E "^([0-9]{2}:){2}[0-9]{2} (day|swing) phase: (paper done; scan starting|intraday fetch starting|intraday fetch done|daily context done|daily fetch starting|daily fetch done|swing screening starting|swing screening done|core scan checkpoint saved; enrichment starting)" /tmp/run.log | tail -5 | while IFS= read -r phase; do log "$phase"; done
  elif [ "$rc" != 0 ]; then log "$1 scan failed: $(tail -1 /tmp/run.log | cut -c1-160)"; fi
  scans=$((scans + 1)); log "$1 scan #$scans: $(tail -1 /tmp/run.log | cut -c1-140)"
}
# GitHub runs scheduled workflows late or skips them (the half-hourly watchdog ran ~2x a day), so while this
# chain is alive it starts the watchdog itself every 30 min. The watchdog stays a separate job: it still sees
# this run from outside, and its own cron remains the backup for when the chain is dead.
kick_watchdog() {
  [ -n "${GITHUB_TOKEN:-}" ] && [ -n "${GITHUB_REPOSITORY:-}" ] || return 0
  code=$(curl -s -o /dev/null -w "%{http_code}" -X POST -H "Authorization: Bearer ${GITHUB_TOKEN}" \
    -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/${GITHUB_REPOSITORY}/actions/workflows/watchdog.yml/dispatches" -d '{"ref":"main"}')
  log "watchdog dispatched (HTTP $code)"
}
# The weekly research (Saturday cron) can also be skipped by GitHub: on weekends, if it has not run for 6.5
# days, start it from here (it has its own queue, so it never blocks this loop).
kick_research_if_due() {
  [ -n "${GITHUB_TOKEN:-}" ] && [ -n "${GITHUB_REPOSITORY:-}" ] || return 0
  [ "$(date -u +%u)" -ge 6 ] || return 0
  API="https://api.github.com/repos/${GITHUB_REPOSITORY}/actions/workflows/research.yml"
  due=$(curl -s -H "Authorization: Bearer ${GITHUB_TOKEN}" -H "Accept: application/vnd.github+json" "$API/runs?per_page=1" | python3 -c "
import json, sys
from datetime import datetime, timezone, timedelta
try: r = json.load(sys.stdin)['workflow_runs']
except Exception: print('no'); sys.exit()
if not r: print('yes'); sys.exit()
t = datetime.fromisoformat(r[0]['created_at'].replace('Z', '+00:00'))
print('yes' if r[0]['status'] == 'completed' and datetime.now(timezone.utc) - t > timedelta(hours=156) else 'no')")
  if [ "$due" = "yes" ]; then
    code=$(curl -s -o /dev/null -w "%{http_code}" -X POST -H "Authorization: Bearer ${GITHUB_TOKEN}" \
      -H "Accept: application/vnd.github+json" "$API/dispatches" -d '{"ref":"main"}')
    log "weekly research was overdue: dispatched (HTTP $code)"
  fi
}
while :; do
  now=$(date +%s)
  [ $(( (now - start) / 60 )) -ge "$MAX_MIN" ] && { log "time budget reached"; break; }
  if [ $((now - last_wd)) -ge "$WATCHDOG_SEC" ] && [ $(( (now - start) / 60 )) -ge 10 ]; then last_wd=$now; kick_watchdog; fi
  # never hand over to the next run during the first 2.5 hours of the US session (9.12: a restart at 16:54 Israel
  # blinded the radar for ~12 min while MU ran +9%): if the open is <= 60 min away and this run would end before
  # open + 150 min, hand over NOW so a fresh run covers the whole opening.
  if [ $(( (now - start) / 60 )) -ge 30 ] && handoff_before_open $(( MAX_MIN - (now - start) / 60 )); then
    log "handing over before the open (this run would end inside the opening hours)"; break
  fi
  state=$(python -m tradinglab cloud session 2>/dev/null || echo error)
  kick_agents
  kick_ml
  kick_charts
  if [ $(( $(date +%s) - last_tase )) -ge 120 ]; then          # Tel Aviv: plan / live trades + alerts / scoring (self-gated)
    last_tase=$(date +%s)
    acts="tase-morning tase-live tase-evening missed strategy-track"   # strategy-track: once after the NY close (strategylab)
    [ "$state" = "open" ] || acts="$acts opening"               # during the NY session it runs every 30 s (below)
    for act in $acts; do
      o=$(python -m tradinglab cloud $act 2>&1 | tail -1)
      case "$o" in
        *skipped*) ;;
        *'"new_alerts": 0'*)                                       # live prices only: publish every ~10 min
          if [ $(( $(date +%s) - ${last_tase_pub:-0} )) -ge 600 ]; then last_tase_pub=$(date +%s); publish; fi ;;
        *) log "$act: $(echo "$o" | cut -c1-100)"; last_tase_pub=$(date +%s); publish ;;
      esac
    done
  fi
  if [ "$state" = "open" ] && [ $(( $(date +%s) - ${last_opening:-0} )) -ge "$OPENING_SEC" ]; then
    # opening momentum (owner, 14.12: "צריך לבדוק כל חצי דקה שלא יהיו איחורים"): every 30 s, so a candle that
    # closes with a signal is acted on within ~30 s (still closed 5-minute candles only)
    last_opening=$(date +%s)
    o=$(python -m tradinglab cloud opening 2>&1 | tail -1)
    case "$o" in
      *skipped*|*'"new_alerts": 0'*) ;;
      *) log "opening: $(echo "$o" | cut -c1-100)"; publish ;;
    esac
  fi
  if [ "$state" = "open" ]; then
    # the 5-minute strategy scan runs in the background, so the 20-second watch (breakouts, stops, targets,
    # watchlist moves, live channel) never waits for it
    now=$(date +%s)
    if [ "$now" -ge "$next_scan" ] && ! busy; then
      run day & day_pid=$!; scan_pending=1
      next_scan=$(( (now / BAR_SEC + 1) * BAR_SEC + BAR_LAG ))   # right after the next bar closes
    fi
    if [ "$scan_pending" = 1 ] && ! busy; then                 # a scan just finished
      scan_pending=0; now=$(date +%s)
      if [ $((now - last_pub)) -ge "$PUBLISH_SEC" ]; then last_pub=$now; publish & fi   # (alerts publish at once, python side)
      [ $((now - last_commit)) -ge "$COMMIT_SEC" ] && commit "live day"
    fi
    now=$(date +%s)
    if [ $((now - last_watch)) -ge "$WATCH_SEC" ]; then
      last_watch=$now
      python -m tradinglab cloud watch > /tmp/watch.log 2>&1 && log "watch: $(tail -1 /tmp/watch.log | cut -c1-120)" || log "watch failed: $(tail -1 /tmp/watch.log | cut -c1-120)"
    fi
    now=$(date +%s); wait_s=$(( WATCH_SEC - (now - last_watch) )); [ $((next_scan - now)) -lt "$wait_s" ] && wait_s=$((next_scan - now))
    busy && [ "$wait_s" -gt 5 ] && wait_s=5
    [ "$wait_s" -gt 0 ] && sleep "$wait_s"
  else
    busy && wait "$day_pid"
    if [ "$prev" = "open" ] && [ "$state" = "post" ]; then      # the bell just rang
      run day; commit "after close"; publish
      last_off=$(( $(date +%s) - OFF_SEC + 1500 ))            # main swing pass in ~25 min (daily bar is final by then)
    elif [ "$state" = "post" ] && [ $(( $(date +%s) - last_post )) -ge 900 ] && \
         out=$(python -m tradinglab cloud afterhours 2>&1 | tail -1) && last_post=$(date +%s) && case "$out" in *checked*) true ;; *) false ;; esac; then
      log "afterhours: $(echo "$out" | cut -c1-120)"; publish                 # after-hours: every 15 min, 4h after close
    elif [ "$state" = "pre" ] && [ $(( $(date +%s) - last_pre )) -ge 900 ]; then   # pre-market: every 15 min
      out=$(python -m tradinglab cloud premarket 2>&1 | tail -1); last_pre=$(date +%s)
      case "$out" in *checked*) log "premarket: $(echo "$out" | cut -c1-120)"; publish ;; esac
    elif [ $(( $(date +%s) - last_off )) -ge "$OFF_SEC" ] && ! near_open && ! tase_opening; then
      run swing; publish; last_off=$(date +%s); kick_research_if_due
      [ $(( $(date +%s) - last_commit )) -ge "$COMMIT_SEC" ] && commit "live off-hours"
    fi
    sleep 60
  fi
  prev=$state
done
busy && wait "$day_pid"; wait
commit "live handoff"
publish
bash .github/scripts/ensure_chain.sh force
log "done: $scans scans; next run dispatched"
