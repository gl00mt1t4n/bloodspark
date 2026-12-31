#!/usr/bin/env python3
"""Deterministic pre-ship PR protocol check for BloodSpark.

Enforces organization rules mechanically before pushing or opening a PR:
  1. Changes under `src/`, `lib.blood`, or `formal/` MUST update
     `docs/handbook/ENGINEERING_LOG.md` by adding a new non-empty `### `
     heading or `- ` bullet line under `## Log`.
  2. Changes to load-bearing core invariant files (`src/core/storage.blood`,
     `src/core/layout.blood`, `src/autograd/tape.blood`, `src/io/`) MUST either
     add/update a numbered `docs/adr/NNNN-*.md` file (and update
     `docs/adr/README.md` when adding a new ADR) OR include an explicit
     `ADR-Exempt: <reason>` trailer in a commit message on the branch.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys

CORE_INVARIANT_FILES = (
    "src/core/storage.blood",
    "src/core/layout.blood",
    "src/autograd/tape.blood",
    "src/io/",
)

ENGINEERING_LOG_PATH = "docs/handbook/ENGINEERING_LOG.md"
ADR_README_PATH = "docs/adr/README.md"
ADR_FILE_RE = re.compile(r"docs/adr/[0-9]{4}-.+\.md")
ADR_EXEMPT_RE = re.compile(r"^ADR-Exempt:[ \t]+\S+", re.MULTILINE)
HUNK_NEW_START_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
LOG_ENTRY_RE = re.compile(r"^(?:###[ \t]+\S|[ \t]*-[ \t]+\S)")


def git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True)


def git(*args: str) -> str:
    return git_output(*args).strip()


def resolve_base(base_ref: str | None) -> str:
    refs = (base_ref,) if base_ref else ("origin/main", "main")
    for ref in refs:
        try:
            return git("merge-base", ref, "HEAD")
        except subprocess.CalledProcessError:
            continue
    if base_ref:
        print(
            f"FAIL: could not resolve base ref {base_ref!r} against HEAD.",
            file=sys.stderr,
        )
    else:
        print(
            "FAIL: could not resolve base branch: neither 'origin/main' nor 'main' exists. "
            "Fetch origin/main (e.g. `git fetch origin main`) before running this check.",
            file=sys.stderr,
        )
    raise SystemExit(1)


def get_changed_files(base: str) -> list[tuple[str, str]]:
    raw = git_output("diff", "--name-status", f"{base}...HEAD")
    changes: list[tuple[str, str]] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        status = parts[0]
        if status.startswith(("R", "C")) and len(parts) >= 3:
            path = parts[2]
        elif len(parts) >= 2:
            path = parts[1]
        else:
            continue
        changes.append((status, path))
    return changes


def has_valid_engineering_log_addition(base: str) -> bool:
    try:
        head_content = git_output("show", f"HEAD:{ENGINEERING_LOG_PATH}")
    except subprocess.CalledProcessError:
        return False

    log_line: int | None = None
    next_h2_line: int | None = None
    for idx, line in enumerate(head_content.splitlines(), start=1):
        if log_line is None:
            if line.strip() == "## Log":
                log_line = idx
        elif line.startswith("## "):
            next_h2_line = idx
            break

    if log_line is None:
        return False

    diff_text = git_output("diff", "-U0", f"{base}...HEAD", "--", ENGINEERING_LOG_PATH)
    new_line_no: int | None = None
    for line in diff_text.splitlines():
        hunk_match = HUNK_NEW_START_RE.match(line)
        if hunk_match:
            new_line_no = int(hunk_match.group(1))
            continue
        if line.startswith("+++ ") or line.startswith("--- "):
            continue
        if line.startswith("+"):
            if new_line_no is not None:
                in_log_section = new_line_no > log_line and (
                    next_h2_line is None or new_line_no < next_h2_line
                )
                if in_log_section and LOG_ENTRY_RE.match(line[1:]):
                    return True
                new_line_no += 1
        elif line.startswith(" "):
            if new_line_no is not None:
                new_line_no += 1
    return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deterministic pre-ship PR protocol check for BloodSpark."
    )
    parser.add_argument(
        "--base",
        metavar="REF",
        default=None,
        help="Explicit base git ref (e.g. origin/main) to compute merge-base against HEAD.",
    )
    return parser.parse_args(argv)


def is_version_bump_only_diff(base: str, path: str) -> bool:
    """Return True iff every added/removed diff line in `path` is a release-please version marker."""
    try:
        diff = git_output("diff", "-U0", f"{base}...HEAD", "--", path)
    except subprocess.CalledProcessError:
        return False

    changed_lines = [
        line[1:]
        for line in diff.splitlines()
        if (line.startswith("+") and not line.startswith("+++"))
        or (line.startswith("-") and not line.startswith("---"))
    ]
    return bool(changed_lines) and all(
        "x-release-please-version" in line for line in changed_lines
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base = resolve_base(args.base)
    changes = get_changed_files(base)
    if not changes:
        print("ok: no changed files vs base")
        return 0

    changed_paths = [path for _, path in changes]
    errors: list[str] = []

    touches_code = any(
        f.startswith("src/")
        or f.startswith("formal/")
        or (f == "lib.blood" and not is_version_bump_only_diff(base, f))
        for f in changed_paths
    )
    if touches_code:
        if ENGINEERING_LOG_PATH not in changed_paths:
            errors.append(
                f"PR modifies src/, lib.blood, or formal/ without updating {ENGINEERING_LOG_PATH}."
            )
        elif not has_valid_engineering_log_addition(base):
            errors.append(
                f"{ENGINEERING_LOG_PATH} was modified, but the diff does not add a new "
                "non-empty '### ' heading or '- ' bullet line under '## Log'."
            )

    touches_core = [
        f
        for f in changed_paths
        if any(f == p or f.startswith(p) for p in CORE_INVARIANT_FILES)
    ]
    if touches_core:
        adr_changes = [
            (status, path)
            for status, path in changes
            if ADR_FILE_RE.fullmatch(path) and not status.startswith("D")
        ]
        new_adr_added = any(status.startswith(("A", "C")) for status, _ in adr_changes)
        adr_readme_changed = any(
            path == ADR_README_PATH and not status.startswith("D")
            for status, path in changes
        )
        has_adr = bool(adr_changes) and (not new_adr_added or adr_readme_changed)

        commit_msgs = git_output("log", "--format=%B", f"{base}..HEAD")
        has_exempt = bool(ADR_EXEMPT_RE.search(commit_msgs))

        if not has_adr and not has_exempt:
            if adr_changes and new_adr_added and not adr_readme_changed:
                errors.append(
                    f"PR modifies core invariant file(s) ({', '.join(touches_core)}) and adds "
                    f"a new ADR file without updating {ADR_README_PATH}."
                )
            else:
                errors.append(
                    f"PR modifies core invariant file(s) ({', '.join(touches_core)}) "
                    "without adding/updating a numbered docs/adr/NNNN-*.md file "
                    f"(plus {ADR_README_PATH} when adding a new ADR) or stating "
                    "'ADR-Exempt: <reason>' in a commit message."
                )

    if errors:
        print("FAIL: PR protocol check failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("ok: PR protocol check passed (ENGINEERING_LOG + ADR policy)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
