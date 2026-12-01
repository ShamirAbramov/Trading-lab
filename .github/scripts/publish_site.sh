#!/usr/bin/env bash
# Build the app and force-push it as a single commit to the gh-pages branch.
# Price snapshots from the previously published site are merged in (they are not stored in main).
set -e
mkdir -p lab/market
git fetch -q --depth 1 origin gh-pages 2>/dev/null && {
  git show FETCH_HEAD:data/market_daily.json > lab/market/prev_daily.json 2>/dev/null || rm -f lab/market/prev_daily.json
  git show FETCH_HEAD:data/market_intraday.json > lab/market/prev_intraday.json 2>/dev/null || rm -f lab/market/prev_intraday.json
} || true
python -m tradinglab cloud site --out /tmp/site
cd /tmp/site
git init -q -b gh-pages
git config user.name "trading-lab-bot"
git config user.email "trading-lab-bot@users.noreply.github.com"
git add -A
git commit -q -m "site $(date -u +%Y-%m-%dT%H:%MZ)"
git push -q -f "https://x-access-token:${GITHUB_TOKEN}@github.com/${GITHUB_REPOSITORY}.git" gh-pages
echo "published"
