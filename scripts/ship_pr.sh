#!/usr/bin/env bash
# ship_pr.sh — Validate, verify, open/update, and optionally auto-merge a PR.
#
# Usage:
#   ./scripts/ship_pr.sh "<type>(<scope>): <description>" [--body-file <path>] [--no-watch] [--skip-local-gate] [--approve-merge]
#
# Env:
#   SOURCERY_WAIT_SECS  Seconds to wait for sourcery-ai[bot] review before fail-open auto-merge (default: 120).
#
# Steps:
#   1. Refuse to run on main/master or with uncommitted changes.
#   2. Validate PR title against Conventional Commits (matching .github/workflows/ci.yml).
#   3. Run scripts/verify_release.sh locally unless --skip-local-gate is set.
#   4. If title starts with feat, nudge when a pending patch Release PR is open.
#   5. Push current branch, create or update the PR, triage Sourcery review (unless --approve-merge), and arm owner-only auto-merge.
#   6. Watch required CI checks unless --no-watch is set.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONVENTIONAL_RE='^(feat|fix|refactor|perf|test|docs|chore|ci|build|revert)(\([a-z0-9,._/-]+\))?(!)?: .+'

usage() {
  echo "Usage: ./scripts/ship_pr.sh \"<type>(<scope>): <description>\" [--body-file <path>] [--no-watch] [--skip-local-gate] [--approve-merge]" >&2
  exit 1
}

if [[ $# -lt 1 ]]; then
  usage
fi

TITLE="$1"
shift

BODY_FILE=""
NO_WATCH=0
SKIP_LOCAL_GATE=0
APPROVE_MERGE=0
SOURCERY_WAIT_SECS="${SOURCERY_WAIT_SECS:-120}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --body-file)
      [[ $# -ge 2 ]] || { echo "Error: --body-file requires a path." >&2; exit 1; }
      BODY_FILE="$2"
      shift 2
      ;;
    --no-watch)
      NO_WATCH=1
      shift
      ;;
    --skip-local-gate)
      SKIP_LOCAL_GATE=1
      shift
      ;;
    --approve-merge)
      APPROVE_MERGE=1
      shift
      ;;
    -h|--help)
      usage
      ;;
    *)
      echo "Error: Unknown argument: $1" >&2
      usage
      ;;
  esac
done

BRANCH="$(git -C "$ROOT" branch --show-current)"
if [[ "$BRANCH" == "main" || "$BRANCH" == "master" ]]; then
  echo "Error: Refusing to ship directly from '$BRANCH'. Create a feature branch first." >&2
  exit 1
fi
if [[ -z "$BRANCH" ]]; then
  echo "Error: Detached HEAD is not supported. Checkout a branch first." >&2
  exit 1
fi

if [[ -n "$(git -C "$ROOT" status --porcelain)" ]]; then
  echo "Error: Uncommitted changes detected. Commit or stash them before running ship_pr.sh." >&2
  exit 1
fi

if [[ ! "$TITLE" =~ $CONVENTIONAL_RE ]]; then
  echo "Error: PR title does not match Conventional Commits regex:" >&2
  echo "  $CONVENTIONAL_RE" >&2
  echo "Got: $TITLE" >&2
  exit 1
fi

if [[ "$SKIP_LOCAL_GATE" -eq 0 ]]; then
  "$ROOT/scripts/verify_release.sh"
fi

if [[ "$TITLE" == feat* ]]; then
  PENDING_PRS="$(gh pr list --state open --label "autorelease: pending" --json number,title --jq '.[] | "\(.number) \(.title)"' 2>/dev/null || true)"
  if [[ -n "$PENDING_PRS" ]]; then
    while IFS= read -r line; do
      if [[ "$line" =~ release[[:space:]][0-9]+\.[0-9]+\.[1-9][0-9]* ]]; then
        echo "Note: Pending patch Release PR detected (#${line%% *}). You can merge that patch PR first for a bug-fix-only release,"
        echo "or continue opening this feat PR to roll those fixes into the next minor release."
        break
      fi
    done <<< "$PENDING_PRS"
  fi
fi

git -C "$ROOT" push -u origin "$BRANCH"

PR_NUM="$(gh pr view "$BRANCH" --json number --jq .number 2>/dev/null || true)"
if [[ -n "$PR_NUM" ]]; then
  gh pr edit "$PR_NUM" --title "$TITLE"
else
  if [[ -n "$BODY_FILE" ]]; then
    gh pr create --title "$TITLE" --body-file "$BODY_FILE" --head "$BRANCH"
  elif [[ -f "$ROOT/.github/pull_request_template.md" ]]; then
    gh pr create --title "$TITLE" --body-file "$ROOT/.github/pull_request_template.md" --head "$BRANCH"
  else
    gh pr create --title "$TITLE" --body "" --head "$BRANCH"
  fi
  PR_NUM="$(gh pr view "$BRANCH" --json number --jq .number)"
fi

ACTOR="$(gh api user --jq .login)"
REPO="$(gh repo view --json nameWithOwner --jq .nameWithOwner)"
HEAD_REPO="$(gh pr view "$PR_NUM" --json headRepositoryOwner,headRepository --jq '"\(.headRepositoryOwner.login)/\(.headRepository.name)"')"
AUTO_MERGE_ARMED=0

if [[ "$ACTOR" == "gl00mt1t4n" && "$HEAD_REPO" == "$REPO" ]]; then
  if [[ "$APPROVE_MERGE" -eq 0 ]]; then
    review_count="$(gh api "repos/$REPO/pulls/$PR_NUM/reviews" --jq '[.[] | select(.user.login == "sourcery-ai[bot]")] | length' 2>/dev/null || echo 0)"
    if [[ "${review_count:-0}" -eq 0 ]]; then
      PR_URL="https://github.com/${REPO}/pull/${PR_NUM}"
      gh event listen --resource "$PR_URL" --event com.github.pull_request.review.submitted.v1 --timeout "${SOURCERY_WAIT_SECS}s" >/dev/null 2>&1 || true
      review_count="$(gh api "repos/$REPO/pulls/$PR_NUM/reviews" --jq '[.[] | select(.user.login == "sourcery-ai[bot]")] | length' 2>/dev/null || echo 0)"
    fi

    if [[ "${review_count:-0}" -gt 0 ]]; then
      sourcery_comments="$(gh api "repos/$REPO/pulls/$PR_NUM/comments" --jq '.[] | select(.user.login == "sourcery-ai[bot]") | "- \(.path):\(.line // .original_line) — \(.body | split("\n")[0])"' 2>/dev/null || true)"
      if [[ -n "$sourcery_comments" ]]; then
        echo "Sourcery inline review comments on PR #$PR_NUM:"
        echo "$sourcery_comments"
        echo "Triage Sourcery comments above: fix real issues and re-run ship_pr.sh, or re-run with --approve-merge to arm auto-merge."
        exit 2
      else
        echo "ok: sourcery review clean (0 inline comments)"
      fi
    else
      echo "note: sourcery did not respond within ${SOURCERY_WAIT_SECS}s; proceeding to auto-merge (fail-open)"
    fi
  fi
  gh pr merge "$PR_NUM" --auto --squash --delete-branch
  AUTO_MERGE_ARMED=1
else
  echo "Auto-merge skipped (owner-only; actor='$ACTOR', head_repo='$HEAD_REPO', repo='$REPO')."
fi

if [[ "$NO_WATCH" -eq 0 ]]; then
  if ! gh pr checks "$PR_NUM" --required --watch --interval 5; then
    echo "Required CI checks failed for PR #$PR_NUM. Inspect logs with: gh pr checks $PR_NUM && gh run view --log-failed" >&2
    exit 1
  fi
  if [[ "$AUTO_MERGE_ARMED" -eq 1 ]]; then
    PR_STATE=""
    for _ in $(seq 1 10); do
      PR_STATE="$(gh pr view "$PR_NUM" --json state --jq .state 2>/dev/null || true)"
      if [[ "$PR_STATE" == "MERGED" ]]; then
        break
      fi
      sleep 3
    done
    if [[ "$PR_STATE" == "MERGED" ]] && command -v ovnfs >/dev/null 2>&1; then
      MAIN_REPO="$(cd "$(git rev-parse --git-common-dir)/.." && pwd)"
      if (cd "$MAIN_REPO" && git fetch origin && { ovnfs rm _sync-main >/dev/null 2>&1 || true; } && ovnfs new --name _sync-main --rev origin/main >/dev/null && ovnfs land _sync-main --rebase >/dev/null && ovnfs rm _sync-main >/dev/null); then
        echo "ok: synced local main with origin/main via ovnfs"
      else
        echo "note: skipped local main sync (run git pull --ff-only if needed)"
      fi
    fi
  fi
fi
