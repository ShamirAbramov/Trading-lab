#!/usr/bin/env bash
# Commit lab/ (paper books, evidence, scans, news) back to the repo, retrying on races.
set -e
git config user.name "trading-lab-bot"
git config user.email "trading-lab-bot@users.noreply.github.com"
git add -A lab
git diff --cached --quiet && { echo "no state changes"; exit 0; }
git commit -q -m "state: $1 $(date -u +%Y-%m-%dT%H:%MZ)"
for i in 1 2 3 4 5; do
  git pull -q --rebase -X theirs origin "${GITHUB_REF_NAME:-main}" && git push -q && exit 0
  sleep $((i * 3))
done
echo "push failed" && exit 1
