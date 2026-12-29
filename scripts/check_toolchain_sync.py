#!/usr/bin/env python3
"""Verify the pinned Blood toolchain version stays synchronized across CI,
release workflow, and repository documentation.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

CI_WORKFLOW_PATH = ".github/workflows/ci.yml"
TARGET_FILES = (
    ".github/workflows/release.yml",
    "README.md",
    "CONTRIBUTING.md",
    "AGENTS.md",
    "SOURCERY.md",
    "benchmarks/README.md",
    "docs/handbook/ARCHITECTURE.md",
    "docs/handbook/GOVERNANCE.md",
)

CI_JOB_NAME_RE = re.compile(r"Verify \(Blood (\d+\.\d+\.\d+)\)")
DOWNLOAD_URL_RE = re.compile(
    r"releases/download/v(\d+\.\d+\.\d+)/blood-(\d+\.\d+\.\d+)-linux-x86_64\.tar\.gz"
)
BLOOD_VER_RE = re.compile(r"\bBlood[`'\"(\s-]+(\d+\.\d+\.\d+)\b")


def extract_ci_pinned_version(ci_path: Path) -> tuple[str | None, list[str]]:
    errors: list[str] = []
    if not ci_path.is_file():
        return None, [f"missing {CI_WORKFLOW_PATH}"]

    text = ci_path.read_text(encoding="utf-8")
    job_match = CI_JOB_NAME_RE.search(text)
    url_match = DOWNLOAD_URL_RE.search(text)

    if not job_match:
        errors.append(
            f"{CI_WORKFLOW_PATH}: missing 'Verify (Blood X.Y.Z)' job name"
        )
    if not url_match:
        errors.append(
            f"{CI_WORKFLOW_PATH}: missing Blood download URL "
            "'releases/download/vX.Y.Z/blood-X.Y.Z-linux-x86_64.tar.gz'"
        )
    if errors:
        return None, errors

    assert job_match is not None and url_match is not None
    job_ver = job_match.group(1)
    url_tag_ver, url_tar_ver = url_match.group(1), url_match.group(2)

    if url_tag_ver != url_tar_ver:
        errors.append(
            f"{CI_WORKFLOW_PATH}: download URL tag version v{url_tag_ver} "
            f"disagrees with archive version blood-{url_tar_ver}"
        )
    if job_ver != url_tag_ver or job_ver != url_tar_ver:
        errors.append(
            f"{CI_WORKFLOW_PATH}: job name 'Verify (Blood {job_ver})' disagrees "
            f"with download URL (v{url_tag_ver} / blood-{url_tar_ver})"
        )

    other_refs = sorted(set(BLOOD_VER_RE.findall(text)) - {job_ver})
    if other_refs:
        errors.append(
            f"{CI_WORKFLOW_PATH}: inconsistent Blood version reference(s) "
            f"{', '.join(other_refs)} (expected {job_ver})"
        )

    if errors:
        return None, errors
    return job_ver, []


def check_target_file(root: Path, rel_path: str, pinned: str) -> tuple[bool, list[str]]:
    path = root / rel_path
    if not path.is_file():
        return False, []

    text = path.read_text(encoding="utf-8")
    found_versions: list[str] = list(BLOOD_VER_RE.findall(text))

    if rel_path == ".github/workflows/release.yml":
        url_matches = DOWNLOAD_URL_RE.findall(text)
        if not url_matches:
            return True, [
                f"{rel_path}: missing Blood download URL "
                f"'releases/download/v{pinned}/blood-{pinned}-linux-x86_64.tar.gz'"
            ]
        for tag_ver, tar_ver in url_matches:
            found_versions.extend((tag_ver, tar_ver))

    if not found_versions:
        return True, [f"{rel_path}: no Blood version reference found (expected {pinned})"]

    mismatches = sorted(set(found_versions) - {pinned})
    if mismatches:
        return True, [
            f"{rel_path}: found Blood version(s) {', '.join(mismatches)}, expected {pinned}"
        ]
    return True, []


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    pinned, errors = extract_ci_pinned_version(root / CI_WORKFLOW_PATH)
    if pinned is None:
        print("FAIL: toolchain sync check failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    checked_count = 1  # .github/workflows/ci.yml
    for rel_path in TARGET_FILES:
        present, file_errors = check_target_file(root, rel_path, pinned)
        if present:
            checked_count += 1
        errors.extend(file_errors)

    if errors:
        print("FAIL: toolchain sync check failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"ok: toolchain sync (Blood {pinned} across {checked_count} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
