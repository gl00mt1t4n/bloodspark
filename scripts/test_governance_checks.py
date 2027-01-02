#!/usr/bin/env python3
"""Stdlib unittest suite for BloodSpark governance scripts."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import check_pr_protocol

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
CHECK_PR_PROTOCOL = SCRIPTS_DIR / "check_pr_protocol.py"
CHECK_TOOLCHAIN_SYNC = SCRIPTS_DIR / "check_toolchain_sync.py"
CHECK_VERSION_SYNC = SCRIPTS_DIR / "check_version_sync.py"

INITIAL_ENGINEERING_LOG = """# BloodSpark Engineering Log

---

## Log

### 2026-01-01 — Initial Baseline
- Seeded repository baseline.
"""

INITIAL_ADR_README = """# Architecture Decision Records

| ID | Title | Status |
| --- | --- | --- |
| 0001 | Initial | Accepted |
"""


def run_git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        text=True,
        capture_output=True,
        check=True,
    )


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def init_base_repo(repo: Path, default_branch: str = "main") -> None:
    run_git(repo, "init", "-b", default_branch)
    run_git(repo, "config", "user.name", "Test Runner")
    run_git(repo, "config", "user.email", "test@example.com")
    run_git(repo, "config", "commit.gpgsign", "false")

    write_text(repo / "docs/handbook/ENGINEERING_LOG.md", INITIAL_ENGINEERING_LOG)
    write_text(repo / "docs/adr/README.md", INITIAL_ADR_README)
    write_text(repo / "lib.blood", "// x-release-please-version 0.1.0\n")
    write_text(repo / "src/ops/foo.blood", "// baseline op\n")
    write_text(repo / "src/core/storage.blood", "// baseline storage\n")

    run_git(repo, "add", ".")
    run_git(repo, "commit", "-m", "chore: initial baseline")


def run_pr_protocol(
    repo: Path, *extra_args: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CHECK_PR_PROTOCOL), *extra_args],
        cwd=repo,
        text=True,
        capture_output=True,
    )


def run_script_in_fixture(repo: Path, source_script: Path) -> subprocess.CompletedProcess[str]:
    script_copy = repo / "scripts" / source_script.name
    write_text(script_copy, source_script.read_text(encoding="utf-8"))
    return subprocess.run(
        [sys.executable, str(script_copy)],
        cwd=repo,
        text=True,
        capture_output=True,
    )


def write_toolchain_fixture(
    repo: Path,
    pinned: str = "0.0.23",
    readme_version: str | None = None,
) -> None:
    readme_version = readme_version or pinned
    download_url = (
        "https://github.com/anomalyco/blood/releases/download/"
        f"v{pinned}/blood-{pinned}-linux-x86_64.tar.gz"
    )
    write_text(
        repo / ".github/workflows/ci.yml",
        f"""name: CI
jobs:
  verify:
    name: Verify (Blood {pinned})
    steps:
      - run: curl -L {download_url}
""",
    )
    write_text(
        repo / ".github/workflows/release.yml",
        f"""name: Release
jobs:
  release:
    steps:
      - run: curl -L {download_url}
""",
    )
    write_text(repo / "README.md", f"Built with Blood {readme_version}.\n")


def write_version_fixture(
    repo: Path,
    version: str = "0.2.0",
    readme_version: str | None = None,
) -> None:
    readme_version = readme_version or version
    write_text(repo / "package.blood", f'version: "{version}"\n')
    write_text(
        repo / "lib.blood",
        f"""pub fn version() -> str {{
    "{version}"
}}
""",
    )
    write_text(
        repo / "README.md",
        f"blood pkg add github:gl00mt1t4n/bloodspark@v{readme_version}\n",
    )
    write_text(repo / ".release-please-manifest.json", f'{{".": "{version}"}}\n')


def append_valid_engineering_log(repo: Path) -> None:
    log_path = repo / "docs/handbook/ENGINEERING_LOG.md"
    updated = INITIAL_ENGINEERING_LOG.replace(
        "## Log\n\n",
        "## Log\n\n### 2026-12-29 — Test Change\n- Verified governance check.\n\n",
        1,
    )
    write_text(log_path, updated)


class TestCheckPrProtocol(unittest.TestCase):
    def test_rename_and_copy_statuses_use_destination_paths(self) -> None:
        raw_status = (
            "R100\tsrc/ops/foo.blood\tsrc/io/renamed.blood\n"
            "C075\tsrc/ops/foo.blood\tsrc/core/copied.blood\n"
        )
        with patch.object(check_pr_protocol, "git_output", return_value=raw_status):
            changes = check_pr_protocol.get_changed_files("base")

        self.assertEqual(
            changes,
            [
                ("R100", "src/io/renamed.blood"),
                ("C075", "src/core/copied.blood"),
            ],
        )

    def test_clean_src_pr_with_valid_engineering_log_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            init_base_repo(repo)
            run_git(repo, "checkout", "-b", "feat/op")
            write_text(repo / "src/ops/foo.blood", "// updated op\n")
            append_valid_engineering_log(repo)
            run_git(repo, "add", ".")
            run_git(repo, "commit", "-m", "feat(ops): update foo")

            result = run_pr_protocol(repo)
            self.assertEqual(result.returncode, 0, msg=result.stderr)

            explicit = run_pr_protocol(repo, "--base", "main")
            self.assertEqual(explicit.returncode, 0, msg=explicit.stderr)

    def test_version_marker_only_lib_diff_passes_without_engineering_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            init_base_repo(repo)
            run_git(repo, "checkout", "-b", "chore/version-bump")
            write_text(repo / "lib.blood", "// x-release-please-version 0.2.0\n")
            run_git(repo, "add", ".")
            run_git(repo, "commit", "-m", "chore: bump version")

            result = run_pr_protocol(repo)
            self.assertEqual(result.returncode, 0, msg=result.stderr)

    def test_mixed_lib_diff_still_requires_engineering_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            init_base_repo(repo)
            run_git(repo, "checkout", "-b", "feat/mixed-lib-diff")
            write_text(
                repo / "lib.blood",
                "// x-release-please-version 0.2.0\npub fn added_api() {}\n",
            )
            run_git(repo, "add", ".")
            run_git(repo, "commit", "-m", "feat: add api and bump version")

            result = run_pr_protocol(repo)
            self.assertEqual(result.returncode, 1)
            self.assertIn("without updating docs/handbook/ENGINEERING_LOG.md", result.stderr)

    def test_missing_engineering_log_on_src_change_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            init_base_repo(repo)
            run_git(repo, "checkout", "-b", "feat/no-log")
            write_text(repo / "src/ops/foo.blood", "// updated op without log\n")
            run_git(repo, "add", ".")
            run_git(repo, "commit", "-m", "feat(ops): update foo")

            result = run_pr_protocol(repo)
            self.assertEqual(result.returncode, 1)
            self.assertIn("ENGINEERING_LOG.md", result.stderr)

    def test_whitespace_only_engineering_log_edit_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            init_base_repo(repo)
            run_git(repo, "checkout", "-b", "feat/whitespace-log")
            write_text(repo / "src/ops/foo.blood", "// updated op\n")
            write_text(
                repo / "docs/handbook/ENGINEERING_LOG.md",
                INITIAL_ENGINEERING_LOG + "\n   \n\t\n",
            )
            run_git(repo, "add", ".")
            run_git(repo, "commit", "-m", "feat(ops): whitespace dummy edit")

            result = run_pr_protocol(repo)
            self.assertEqual(result.returncode, 1)
            self.assertIn("ENGINEERING_LOG.md", result.stderr)

    def test_engineering_log_without_log_section_fails_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            init_base_repo(repo)
            run_git(repo, "checkout", "-b", "feat/log-without-section")
            write_text(repo / "src/ops/foo.blood", "// updated op\n")
            write_text(
                repo / "docs/handbook/ENGINEERING_LOG.md",
                "# BloodSpark Engineering Log\n\n### 2027-01-01 — Missing Section\n- Entry outside a Log section.\n",
            )
            run_git(repo, "add", ".")
            run_git(repo, "commit", "-m", "feat(ops): update foo")

            result = run_pr_protocol(repo)
            self.assertEqual(result.returncode, 1)
            self.assertIn("does not add a new", result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_core_file_with_only_adr_readme_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            init_base_repo(repo)
            run_git(repo, "checkout", "-b", "feat/core-readme-only")
            write_text(repo / "src/core/storage.blood", "// modified storage\n")
            append_valid_engineering_log(repo)
            write_text(
                repo / "docs/adr/README.md",
                INITIAL_ADR_README + "| 0006 | Missing file | Proposed |\n",
            )
            run_git(repo, "add", ".")
            run_git(repo, "commit", "-m", "refactor(core): touch storage")

            result = run_pr_protocol(repo)
            self.assertEqual(result.returncode, 1)
            self.assertIn("src/core/storage.blood", result.stderr)

    def test_core_file_with_new_adr_and_readme_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            init_base_repo(repo)
            run_git(repo, "checkout", "-b", "feat/core-with-adr")
            write_text(repo / "src/core/storage.blood", "// modified storage\n")
            append_valid_engineering_log(repo)
            write_text(repo / "docs/adr/0006-test.md", "# ADR 0006: Test\n")
            write_text(
                repo / "docs/adr/README.md",
                INITIAL_ADR_README + "| 0006 | Test | Accepted |\n",
            )
            run_git(repo, "add", ".")
            run_git(repo, "commit", "-m", "feat(core): update storage with ADR")

            result = run_pr_protocol(repo)
            self.assertEqual(result.returncode, 0, msg=result.stderr)

    def test_core_file_with_adr_exempt_trailer_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            init_base_repo(repo)
            run_git(repo, "checkout", "-b", "refactor/core-exempt")
            write_text(repo / "src/core/storage.blood", "// refactored storage\n")
            append_valid_engineering_log(repo)
            run_git(repo, "add", ".")
            run_git(
                repo,
                "commit",
                "-m",
                "refactor(core): clean up helper\n\nADR-Exempt: pure refactor",
            )

            result = run_pr_protocol(repo)
            self.assertEqual(result.returncode, 0, msg=result.stderr)

    def test_core_file_with_blank_adr_exempt_trailer_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            init_base_repo(repo)
            run_git(repo, "checkout", "-b", "refactor/core-blank-exempt")
            write_text(repo / "src/core/storage.blood", "// refactored storage\n")
            append_valid_engineering_log(repo)
            run_git(repo, "add", ".")
            run_git(
                repo,
                "commit",
                "-m",
                "refactor(core): blank exempt\n\nADR-Exempt:   \nSigned-off-by: Test",
            )

            result = run_pr_protocol(repo)
            self.assertEqual(result.returncode, 1)
            self.assertIn("src/core/storage.blood", result.stderr)

    def test_core_file_with_empty_adr_exempt_trailer_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            init_base_repo(repo)
            run_git(repo, "checkout", "-b", "refactor/core-empty-exempt")
            write_text(repo / "src/core/storage.blood", "// refactored storage\n")
            append_valid_engineering_log(repo)
            run_git(repo, "add", ".")
            run_git(
                repo,
                "commit",
                "-m",
                "refactor(core): empty exempt\n\nADR-Exempt:\nSigned-off-by: Test",
            )

            result = run_pr_protocol(repo)
            self.assertEqual(result.returncode, 1)
            self.assertIn("src/core/storage.blood", result.stderr)

    def test_missing_base_branch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            init_base_repo(repo, default_branch="feature-only")

            result = run_pr_protocol(repo)
            self.assertEqual(result.returncode, 1)
            self.assertIn("could not resolve base branch", result.stderr)


class TestCheckToolchainSync(unittest.TestCase):
    def test_real_repo_toolchain_sync_passes(self) -> None:
        result = subprocess.run(
            [sys.executable, str(CHECK_TOOLCHAIN_SYNC)],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("ok: toolchain sync", result.stdout)

    def test_matching_fixture_versions_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            write_toolchain_fixture(repo)

            result = run_script_in_fixture(repo, CHECK_TOOLCHAIN_SYNC)

            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertIn("ok: toolchain sync (Blood 0.0.23 across 3 files)", result.stdout)

    def test_mismatched_tracked_file_fails_with_clear_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            write_toolchain_fixture(repo, readme_version="0.0.22")

            result = run_script_in_fixture(repo, CHECK_TOOLCHAIN_SYNC)

            self.assertEqual(result.returncode, 1)
            self.assertIn("FAIL: toolchain sync check failed:", result.stderr)
            self.assertIn(
                "README.md: found Blood version(s) 0.0.22, expected 0.0.23",
                result.stderr,
            )
            self.assertNotIn("Traceback", result.stderr)


class TestCheckVersionSync(unittest.TestCase):
    def test_matching_fixture_versions_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            write_version_fixture(repo)

            result = run_script_in_fixture(repo, CHECK_VERSION_SYNC)

            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertIn("ok: version sync (0.2.0)", result.stdout)

    def test_drifted_version_fails_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            write_version_fixture(repo, readme_version="0.2.1")

            result = run_script_in_fixture(repo, CHECK_VERSION_SYNC)

            self.assertEqual(result.returncode, 1)
            self.assertIn("ERROR: version mismatch across files:", result.stderr)
            self.assertIn("README.md: 0.2.1", result.stderr)
            self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
