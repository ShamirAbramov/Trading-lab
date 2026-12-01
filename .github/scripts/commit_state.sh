#!/usr/bin/env bash
# Commit lab/ (paper books, evidence, scans, news, health) back to main.
# On a race with another commit: abort any half-done rebase, refetch, retry. Never leave the tree mid-rebase.
set -e
git config user.name "trading-lab-bot"
git config user.email "trading-lab-bot@users.noreply.github.com"
git add -A lab
git diff --cached --quiet && { echo "no state changes"; exit 0; }
git commit -q -m "state: $1 $(date -u +%Y-%m-%dT%H:%MZ)"
BR="${GITHUB_REF_NAME:-main}"
for i in 1 2 3 4 5; do
  if git pull -q --rebase -X theirs origin "$BR" && git push -q origin "HEAD:$BR"; then exit 0; fi
  git rebase --abort 2>/dev/null || true
  sleep $((i * 4))
done
echo "push failed after retries"
exit 1
