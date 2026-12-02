#!/usr/bin/env bash
# Build the app and force-push it as a single commit to gh-pages.
# Price snapshots of the previously published site are merged in; if gh-pages exists but can't be
# fetched right now, skip publishing rather than publish a site with missing charts.
set -e
mkdir -p lab/market
# Research-owned outputs (evidence, AI models, reports) are committed to main by the weekly research job.
# The long-running live job only pulls main at its hourly state commit, so without this the app would show
# (or drop) the previous week's evidence/AI for up to an hour after each research run.
if git fetch -q --depth 1 origin main 2>/dev/null; then
  for f in lab/evidence_swing.json lab/evidence_day.json lab/ai_swing.json lab/ai_day.json lab/ai_regimes.json lab/reports; do
    git cat-file -e "FETCH_HEAD:$f" 2>/dev/null && git checkout -q FETCH_HEAD -- "$f" 2>/dev/null || true
  done
fi
if git ls-remote --exit-code --heads origin gh-pages >/dev/null 2>&1; then
  git fetch -q --depth 1 origin gh-pages || { echo "gh-pages fetch failed: skipping publish this run"; exit 0; }
  git show FETCH_HEAD:data/market_daily.json > lab/market/prev_daily.json 2>/dev/null || rm -f lab/market/prev_daily.json
  git show FETCH_HEAD:data/market_intraday.json > lab/market/prev_intraday.json 2>/dev/null || rm -f lab/market/prev_intraday.json
  rm -rf lab/market/prev_bars && mkdir -p lab/market/prev_bars
  git archive FETCH_HEAD data/bars 2>/dev/null | tar -x -C lab/market/prev_bars --strip-components=2 2>/dev/null || true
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
