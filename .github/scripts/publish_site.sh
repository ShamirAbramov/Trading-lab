#!/usr/bin/env bash
# Build the app and force-push it as a single commit to gh-pages.
# Price snapshots of the previously published site are merged in; if gh-pages exists but can't be
# fetched right now, skip publishing rather than publish a site with missing charts.
set -e
mkdir -p lab/market
if git ls-remote --exit-code --heads origin gh-pages >/dev/null 2>&1; then
  git fetch -q --depth 1 origin gh-pages || { echo "gh-pages fetch failed: skipping publish this run"; exit 0; }
  git show FETCH_HEAD:data/market_daily.json > lab/market/prev_daily.json 2>/dev/null || rm -f lab/market/prev_daily.json
  git show FETCH_HEAD:data/market_intraday.json > lab/market/prev_intraday.json 2>/dev/null || rm -f lab/market/prev_intraday.json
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
