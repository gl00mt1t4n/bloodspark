#!/usr/bin/env python3
"""Deterministic pre-ship PR protocol check for BloodSpark.

Enforces organization rules mechanically before pushing or opening a PR:
  1. Changes under `src/`, `lib.blood`, or `formal/` MUST update
     `docs/handbook/ENGINEERING_LOG.md`.
  2. Changes to load-bearing core invariant files (`src/core/storage.blood`,
     `src/core/layout.blood`, `src/autograd/tape.blood`, `src/io/`) MUST either
     add/update a numbered `docs/adr/NNNN-*.md` file OR include an explicit
     `ADR-Exempt: <reason>` trailer in a commit message on the branch.
"""

from __future__ import annotations

import re
import subprocess
import sys

CORE_INVARIANT_FILES = (
    "src/core/storage.blood",
    "src/core/layout.blood",
    "src/autograd/tape.blood",
    "src/io/",
)


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def resolve_base() -> str:
    for ref in ("origin/main", "main"):
        try:
            return git("merge-base", ref, "HEAD")
        except subprocess.CalledProcessError:
            continue
    print(
        "FAIL: could not resolve base branch: neither 'origin/main' nor 'main' exists. "
        "Fetch origin/main (e.g. `git fetch origin main`) before running this check.",
        file=sys.stderr,
    )
    raise SystemExit(1)


def main() -> int:
    base = resolve_base()
    changed = [
        line.strip()
        for line in git("diff", "--name-only", f"{base}...HEAD").splitlines()
        if line.strip()
    ]
    if not changed:
        print("ok: no changed files vs base")
        return 0

    errors: list[str] = []

    touches_code = any(
        f == "lib.blood" or f.startswith("src/") or f.startswith("formal/")
        for f in changed
    )
    if touches_code and "docs/handbook/ENGINEERING_LOG.md" not in changed:
        errors.append(
            "PR modifies src/, lib.blood, or formal/ without updating "
            "docs/handbook/ENGINEERING_LOG.md."
        )

    touches_core = [
        f
        for f in changed
        if any(f == p or f.startswith(p) for p in CORE_INVARIANT_FILES)
    ]
    if touches_core:
        has_adr = any(re.fullmatch(r"docs/adr/[0-9]{4}-.+\.md", f) for f in changed)
        commit_msgs = git("log", "--format=%B", f"{base}..HEAD")
        has_exempt = "ADR-Exempt:" in commit_msgs
        if not has_adr and not has_exempt:
            errors.append(
                f"PR modifies core invariant file(s) ({', '.join(touches_core)}) "
                "without adding/updating a numbered docs/adr/NNNN-*.md file or stating "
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
