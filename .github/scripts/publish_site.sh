#!/usr/bin/env bash
# Build the static dashboard and force-push it as a single commit to the gh-pages branch
# (GitHub enables Pages for gh-pages automatically; no settings needed).
set -e
python -m tradinglab cloud site --out /tmp/site
cd /tmp/site
git init -q -b gh-pages
git config user.name "trading-lab-bot"
git config user.email "trading-lab-bot@users.noreply.github.com"
git add -A
git commit -q -m "site $(date -u +%Y-%m-%dT%H:%MZ)"
git push -q -f "https://x-access-token:${GITHUB_TOKEN}@github.com/${GITHUB_REPOSITORY}.git" gh-pages
echo "published: https://$(echo ${GITHUB_REPOSITORY} | cut -d/ -f1 | tr A-Z a-z).github.io/$(echo ${GITHUB_REPOSITORY} | cut -d/ -f2)/"
