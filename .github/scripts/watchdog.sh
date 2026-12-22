#!/usr/bin/env bash
# Read-only health check of the always-on system (see .github/workflows/watchdog.yml).
# Never fails the job because of its own plumbing: every step degrades to "unknown".
set -u
API="https://api.github.com/repos/${GITHUB_REPOSITORY}"
AUTH="Authorization: Bearer ${GITHUB_TOKEN}"
ACC="Accept: application/vnd.github+json"
W=/tmp/wd; rm -rf "$W"; mkdir -p "$W/site"
export WD_TITLE="Trading Lab watchdog"

curl -sf -H "$AUTH" -H "$ACC" "$API/actions/workflows/live.yml/runs?per_page=10" -o "$W/runs.json" || rm -f "$W/runs.json"
if git fetch -q --depth 1 origin gh-pages 2>/dev/null; then
  for f in overview settings market_live scan_day scan_swing; do
    git show "FETCH_HEAD:data/$f.json" > "$W/site/$f.json" 2>/dev/null || rm -f "$W/site/$f.json"
  done
fi

# the open watchdog issue, if any (one issue per incident)
curl -sf -H "$AUTH" -H "$ACC" "$API/issues?state=open&per_page=50" | python3 -c "
import json, os, sys
try: iss = next((i for i in json.load(sys.stdin) if i.get('title') == os.environ['WD_TITLE'] and 'pull_request' not in i), None)
except Exception: iss = None
json.dump(iss or {}, open('$W/issue.json', 'w'))" || echo '{}' > "$W/issue.json"
num=$(python3 -c "import json; print(json.load(open('$W/issue.json')).get('number') or '')")
ISSUE=""; [ -n "$num" ] && ISSUE="--issue $W/issue.json"
RUNS=""; [ -f "$W/runs.json" ] && RUNS="--runs $W/runs.json"

python -m tradinglab.watchdog --site "$W/site" $RUNS $ISSUE --out "$W/res.json" || { echo "watchdog crashed"; exit 0; }
get() { python3 -c "import json; print(json.load(open('$W/res.json'))['$1'])"; }
action=$(get issue_action); restart=$(get restart)
python3 -c "import json; r=json.load(open('$W/res.json')); print(json.dumps({'body': r['report']}))" > "$W/body.json"
python3 -c "import json, os; r=json.load(open('$W/res.json')); print(json.dumps({'title': os.environ['WD_TITLE'], 'body': r['report']}))" > "$W/new.json"
echo "level=$(get level) action=$action restart=$restart open_issue=${num:-none}"

[ "$restart" = "True" ] && { bash .github/scripts/ensure_chain.sh || true; }

case "$action" in
  open)    curl -sf -X POST  -H "$AUTH" -H "$ACC" "$API/issues" -d @"$W/new.json" >/dev/null && echo "issue opened" || echo "issue open failed" ;;
  comment) curl -sf -X POST  -H "$AUTH" -H "$ACC" "$API/issues/$num/comments" -d @"$W/body.json" >/dev/null || true
           curl -sf -X PATCH -H "$AUTH" -H "$ACC" "$API/issues/$num" -d @"$W/body.json" >/dev/null || true ;;
  update)  curl -sf -X PATCH -H "$AUTH" -H "$ACC" "$API/issues/$num" -d @"$W/body.json" >/dev/null || true ;;
  close)   curl -sf -X POST  -H "$AUTH" -H "$ACC" "$API/issues/$num/comments" -d @"$W/body.json" >/dev/null || true
           curl -sf -X PATCH -H "$AUTH" -H "$ACC" "$API/issues/$num" -d '{"state":"closed"}' >/dev/null && echo "issue #$num closed" || true ;;
esac
exit 0
