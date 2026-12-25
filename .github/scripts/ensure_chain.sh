#!/usr/bin/env bash
# Make sure exactly one `live` run is running or queued. Called at the end of every job,
# so the always-on loop restarts itself even if GitHub's cron is late or skips a slot.
# (workflow_dispatch is one of the events GITHUB_TOKEN is allowed to trigger.)
FORCE=${1:-}
WF=${CHAIN_WORKFLOW:-live.yml}   # 23.12: crypto-paper.yml uses the same chain
API="https://api.github.com/repos/${GITHUB_REPOSITORY}/actions/workflows/${WF}"
AUTH="Authorization: Bearer ${GITHUB_TOKEN}"
if [ "$FORCE" != "force" ]; then
  n=$(curl -s -H "$AUTH" -H "Accept: application/vnd.github+json" "$API/runs?per_page=15" | python3 -c "
import json, os, sys
try: rs = json.load(sys.stdin)['workflow_runs']
except Exception: print(0); sys.exit()
me = os.environ.get('GITHUB_RUN_ID', '')
print(sum(1 for r in rs if r['status'] in ('queued', 'in_progress', 'pending', 'waiting', 'requested') and str(r['id']) != me))")
  if [ "${n:-0}" != "0" ]; then echo "${WF} chain alive ($n run(s) active/queued)"; exit 0; fi
fi
code=$(curl -s -o /dev/null -w "%{http_code}" -X POST -H "$AUTH" -H "Accept: application/vnd.github+json" "$API/dispatches" -d '{"ref":"main"}')
echo "${WF} dispatched (HTTP $code)"
