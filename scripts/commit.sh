#!/usr/bin/env bash
# Usage: scripts/commit.sh "plain-language message" [paths...]
# Stages given paths (or all tracked+new files if none), commits, pushes if a remote exists.
set -euo pipefail
msg="${1:?need a commit message}"; shift || true
if [ $# -gt 0 ]; then git add -- "$@"; else git add -A; fi
if git diff --cached --quiet; then echo "nothing to commit"; exit 0; fi
git commit -q -m "$msg"
if git remote get-url origin >/dev/null 2>&1; then git push -q origin HEAD && echo "pushed: $msg"; else echo "committed locally (no remote yet): $msg"; fi
