#!/usr/bin/env bash
# ship_pr.sh — Validate, verify, open/update, and optionally auto-merge a PR.
#
# Usage:
#   ./scripts/ship_pr.sh "<type>(<scope>): <description>" [--body-file <path>] [--no-watch] [--skip-local-gate] [--full-local-gate] [--approve-merge]
#
# Flags:
#   --full-local-gate  Run the full scripts/verify_release.sh locally (release builds, ~minutes)
#                      instead of the default `verify_release.sh --fast` preflight.
#   --skip-local-gate  Skip the local gate entirely (CI still runs the full gate).
#
# Env:
#   SOURCERY_WAIT_SECS  Seconds to wait for sourcery-ai[bot] review before failing closed (default: 300).
#
# Steps:
#   1. Refuse to run on main/master or with uncommitted changes.
#   2. Validate PR title against Conventional Commits (matching .github/workflows/ci.yml).
#   3. Run scripts/verify_release.sh --fast locally unless --skip-local-gate is set (--full-local-gate runs the full gate).
#   4. If title starts with feat, nudge when a pending patch Release PR is open.
#   5. Push current branch, create or update the PR, triage Sourcery review (unless --approve-merge), and arm owner-only auto-merge.
#   6. Watch required CI checks unless --no-watch is set.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONVENTIONAL_RE='^(feat|fix|refactor|perf|test|docs|chore|ci|build|revert)(\([a-z0-9,._/-]+\))?(!)?: .+'

usage() {
  cat <<'EOF'
Usage: ./scripts/ship_pr.sh "<type>(<scope>): <description>" [flags]

Flags:
  --body-file <path>  Use a custom PR body file instead of the GitHub template.
  --no-watch          Create/update and arm the PR without watching required checks.
  --skip-local-gate   Skip the local verification gate (CI still runs the full gate).
  --full-local-gate   Run the full release gate instead of the default fast preflight.
  --approve-merge     Arm owner-only auto-merge without waiting for a clean Sourcery review.
  -h, --help          Show this help text.

Environment:
  SOURCERY_WAIT_SECS  Seconds to wait for sourcery-ai[bot] review (default: 300).
EOF
}

usage_error() {
  usage >&2
  exit 1
}

BODY_FILE=""
NO_WATCH=0
SKIP_LOCAL_GATE=0
FULL_LOCAL_GATE=0
APPROVE_MERGE=0
TITLE=""
SOURCERY_WAIT_SECS="${SOURCERY_WAIT_SECS:-300}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --body-file)
      [[ $# -ge 2 ]] || { echo "Error: --body-file requires a path." >&2; usage_error; }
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
    --full-local-gate)
      FULL_LOCAL_GATE=1
      shift
      ;;
    --approve-merge)
      APPROVE_MERGE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --*)
      echo "Error: Unknown argument: $1" >&2
      usage_error
      ;;
    *)
      if [[ -n "$TITLE" ]]; then
        echo "Error: Unexpected extra positional argument: $1" >&2
        usage_error
      fi
      TITLE="$1"
      shift
      ;;
  esac
done

if [[ -z "$TITLE" ]]; then
  echo "Error: Missing PR title." >&2
  usage_error
fi

if [[ "$SKIP_LOCAL_GATE" -eq 1 && "$FULL_LOCAL_GATE" -eq 1 ]]; then
  echo "Error: --skip-local-gate and --full-local-gate are mutually exclusive." >&2
  exit 1
fi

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

python3 "$ROOT/scripts/check_pr_protocol.py"

if [[ "$SKIP_LOCAL_GATE" -eq 0 ]]; then
  if [[ "$FULL_LOCAL_GATE" -eq 1 ]]; then
    "$ROOT/scripts/verify_release.sh"
  else
    "$ROOT/scripts/verify_release.sh" --fast
  fi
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
      echo "Sourcery did not respond within ${SOURCERY_WAIT_SECS}s (fail-closed)." >&2
      echo "Wait for Sourcery to finish and re-run ship_pr.sh, or pass --approve-merge to arm auto-merge explicitly." >&2
      exit 2
    fi
  fi
  gh pr merge "$PR_NUM" --auto --squash --delete-branch
else
  echo "Auto-merge skipped (owner-only; actor='$ACTOR', head_repo='$HEAD_REPO', repo='$REPO')."
fi

if [[ "$NO_WATCH" -eq 0 ]]; then
  if ! gh pr checks "$PR_NUM" --required --watch --interval 5; then
    echo "Required CI checks failed for PR #$PR_NUM. Inspect logs with: gh pr checks $PR_NUM && gh run view --log-failed" >&2
    exit 1
  fi
fi
