#!/usr/bin/env bash
# Build the app and force-push it as a single commit to gh-pages.
# Price snapshots of the previously published site are merged in; if gh-pages exists but can't be
# fetched right now, skip publishing rather than publish a site with missing charts.
set -e
exec 9>/tmp/publish_site.lock; flock 9      # the loop and the alert-triggered publish never build at once
mkdir -p lab/market
if git ls-remote --exit-code --heads origin gh-pages >/dev/null 2>&1; then
  git fetch -q --depth 1 origin gh-pages || { echo "gh-pages fetch failed: skipping publish this run"; exit 1; }
  git show FETCH_HEAD:data/market_daily.json > lab/market/prev_daily.json 2>/dev/null || rm -f lab/market/prev_daily.json
  git show FETCH_HEAD:data/market_intraday.json > lab/market/prev_intraday.json 2>/dev/null || rm -f lab/market/prev_intraday.json
  git show FETCH_HEAD:data/live_radar.json > lab/market/prev_live_radar.json 2>/dev/null || rm -f lab/market/prev_live_radar.json
  rm -rf lab/market/prev_bars && mkdir -p lab/market/prev_bars
  git archive FETCH_HEAD data/bars 2>/dev/null | tar -x -C lab/market/prev_bars --strip-components=2 2>/dev/null || true
  mkdir -p lab/market/charts                                      # charts: keep the published files when a new run starts
  [ -n "$(ls -A lab/market/charts 2>/dev/null)" ] || git archive FETCH_HEAD data/charts 2>/dev/null | tar -x -C lab/market/charts --strip-components=2 2>/dev/null || true
else
  rc=$?
  rm -f lab/market/prev_live_radar.json
  # --exit-code is 2 for a genuinely missing branch. Connectivity/auth failures are not a first publish.
  [ "$rc" -eq 2 ] || { echo "gh-pages branch check failed: skipping publish this run"; exit 1; }
fi
python -m tradinglab cloud site --out /tmp/site
cd /tmp/site
git init -q -b gh-pages
git config user.name "trading-lab-bot"
git config user.email "trading-lab-bot@users.noreply.github.com"
git add -A
git commit -q -m "site $(date -u +%Y-%m-%dT%H:%MZ)"
git push -q -f "https://x-access-token:${GITHUB_TOKEN}@github.com/${GITHUB_REPOSITORY}.git" gh-pages
echo "published"
