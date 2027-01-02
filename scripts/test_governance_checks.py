#!/usr/bin/env python3
"""Stdlib unittest suite for BloodSpark governance scripts."""

from __future__ import annotations

import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import check_api_golden
import check_coverage
import check_pr_protocol
import gen_api_docs

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
CHECK_PR_PROTOCOL = SCRIPTS_DIR / "check_pr_protocol.py"
CHECK_TOOLCHAIN_SYNC = SCRIPTS_DIR / "check_toolchain_sync.py"
CHECK_VERSION_SYNC = SCRIPTS_DIR / "check_version_sync.py"
SHIP_PR = SCRIPTS_DIR / "ship_pr.sh"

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


def golden_snapshot(*signatures: str) -> str:
    return check_api_golden.HEADER + "".join(
        f"lib.blood :: {signature}\n" for signature in signatures
    )


def write_api_golden_fixture(root: Path, source_text: str, golden_text: str) -> None:
    write_text(root / "lib.blood", source_text)
    write_text(root / "tests/invariants/api.golden", golden_text)


def run_api_golden_check(root: Path) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with (
        patch.object(check_api_golden, "ROOT", root),
        patch.object(
            check_api_golden,
            "GOLDEN_PATH",
            root / "tests" / "invariants" / "api.golden",
        ),
        redirect_stdout(stdout),
        redirect_stderr(stderr),
    ):
        return_code = check_api_golden.main([])
    return return_code, stdout.getvalue(), stderr.getvalue()


def coverage_markdown(api_cell: str) -> str:
    return f"""# Coverage Ledger

**Audited against:** BloodSpark `v0.1.0`

- `lib.blood` (`1` root `pub fn`s)
- `tests/invariants/api.golden` (`1` total `pub fn`s)

## Top Summary Dashboard

| # | Subsystem | SHIPPED | PARTIAL | NEEDED-V0.2 | DEFERRED | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Core | 1 | 0 | 0 | 0 | 1 |
|  | **Total** | **1** | **0** | **0** | **0** | **1** |

## Subsystem 1: Core

| PyTorch Surface | Status | BloodSpark API/Module | Parity Proof | Missing / Notes |
| :--- | :--- | :--- | :--- | :--- |
| `torch.alpha` | SHIPPED | {api_cell} | Unit tests | — |
"""


def write_coverage_fixture(root: Path, api_cell: str) -> None:
    write_text(root / "lib.blood", "pub fn alpha() -> f64 { 1.0 }\n")
    write_text(root / "src/core/alpha.blood", "// coverage fixture\n")
    write_text(root / "package.blood", 'version: "0.1.0"\n')
    write_text(
        root / "tests/invariants/api.golden",
        "# fixture golden\nlib.blood :: pub fn alpha() -> f64\n",
    )
    write_text(root / "tests/invariants/manifest.blood", 'name: "alpha"\n')
    write_text(root / "scripts/parity/diff_pytorch.py", "ALL_OPS = []\nBWD_BASE_OPS = []\n")
    write_text(root / "docs/COVERAGE.md", coverage_markdown(api_cell))


def run_coverage_check(root: Path) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with (
        patch.multiple(
            check_coverage,
            ROOT=root,
            COVERAGE_MD=root / "docs" / "COVERAGE.md",
            LIB_BLOOD=root / "lib.blood",
            PACKAGE_BLOOD=root / "package.blood",
            API_GOLDEN=root / "tests" / "invariants" / "api.golden",
            MANIFEST_BLOOD=root / "tests" / "invariants" / "manifest.blood",
            DIFF_PYTORCH=root / "scripts" / "parity" / "diff_pytorch.py",
        ),
        redirect_stdout(stdout),
        redirect_stderr(stderr),
    ):
        return_code = check_coverage.check_all()
    return return_code, stdout.getvalue(), stderr.getvalue()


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


class TestShipPrCli(unittest.TestCase):
    def run_ship_pr(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(SHIP_PR), *args],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
        )

    def test_help_as_first_argument_prints_usage_and_exits_zero(self) -> None:
        result = self.run_ship_pr("--help")

        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("Usage: ./scripts/ship_pr.sh", result.stdout)
        self.assertIn("--full-local-gate", result.stdout)
        self.assertEqual(result.stderr, "")

    def test_help_after_title_prints_usage_and_exits_zero(self) -> None:
        result = self.run_ship_pr("test(scripts): cli ergonomics", "--help")

        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("Usage: ./scripts/ship_pr.sh", result.stdout)
        self.assertEqual(result.stderr, "")

    def test_conflicting_local_gate_flags_fail_before_git_or_network_work(self) -> None:
        result = self.run_ship_pr(
            "test(scripts): cli ergonomics",
            "--skip-local-gate",
            "--full-local-gate",
        )

        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "Error: --skip-local-gate and --full-local-gate are mutually exclusive.",
            result.stderr,
        )
        self.assertNotIn("Uncommitted changes detected", result.stderr)

    def test_extra_positional_argument_fails_with_usage(self) -> None:
        result = self.run_ship_pr(
            "test(scripts): cli ergonomics",
            "unexpected extra title",
        )

        self.assertEqual(result.returncode, 1)
        self.assertIn("Error: Unexpected extra positional argument", result.stderr)
        self.assertIn("Usage: ./scripts/ship_pr.sh", result.stderr)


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


class TestCheckApiGolden(unittest.TestCase):
    def test_matching_golden_file_passes(self) -> None:
        signature = "pub fn alpha(x: f64) -> f64"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_api_golden_fixture(
                root,
                "pub fn alpha(x: f64) -> f64 { x }\n",
                golden_snapshot(signature),
            )

            return_code, stdout, stderr = run_api_golden_check(root)

        self.assertEqual(return_code, 0, msg=stderr)
        self.assertIn("ok: api.golden matches (1 pub fns)", stdout)
        self.assertEqual(stderr, "")

    def test_extra_source_symbol_fails_with_diff(self) -> None:
        alpha = "pub fn alpha(x: f64) -> f64"
        beta = "pub fn beta(x: f64) -> f64"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_api_golden_fixture(
                root,
                f"{alpha} {{ x }}\n{beta} {{ x }}\n",
                golden_snapshot(alpha),
            )

            return_code, _stdout, stderr = run_api_golden_check(root)

        self.assertEqual(return_code, 1)
        self.assertIn(f"+lib.blood :: {beta}", stderr)
        self.assertIn("ERROR: Public API golden snapshot is out of date.", stderr)
        self.assertIn("Run: python3 scripts/check_api_golden.py --update", stderr)

    def test_missing_source_symbol_fails_with_diff(self) -> None:
        alpha = "pub fn alpha(x: f64) -> f64"
        beta = "pub fn beta(x: f64) -> f64"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_api_golden_fixture(
                root,
                f"{alpha} {{ x }}\n",
                golden_snapshot(alpha, beta),
            )

            return_code, _stdout, stderr = run_api_golden_check(root)

        self.assertEqual(return_code, 1)
        self.assertIn(f"-lib.blood :: {beta}", stderr)
        self.assertIn("ERROR: Public API golden snapshot is out of date.", stderr)
        self.assertIn("Run: python3 scripts/check_api_golden.py --update", stderr)


class TestCheckCoverage(unittest.TestCase):
    def test_fully_covered_fixture_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_coverage_fixture(root, "`alpha`")

            return_code, stdout, stderr = run_coverage_check(root)

        self.assertEqual(return_code, 0, msg=stdout + stderr)
        self.assertIn("PASS: 3/3 coverage anti-drift checks green.", stdout)
        self.assertNotIn("Traceback", stdout + stderr)

    def test_uncovered_root_api_fails_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_coverage_fixture(root, "—")

            return_code, stdout, stderr = run_coverage_check(root)

        self.assertEqual(return_code, 1)
        self.assertIn("FAIL:", stdout)
        self.assertIn(
            "[1/3] 1 lib.blood pub fn(s) missing from docs/COVERAGE.md: alpha",
            stdout,
        )
        self.assertNotIn("Traceback", stdout + stderr)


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


def run_gen_api_docs(root: Path, argv: list[str] | None = None) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with (
        patch.multiple(
            gen_api_docs,
            ROOT=root,
            LIB_PATH=root / "lib.blood",
            DOC_PATH=root / "docs" / "api-reference.md",
        ),
        redirect_stdout(stdout),
        redirect_stderr(stderr),
    ):
        return_code = gen_api_docs.main([] if argv is None else argv)
    return return_code, stdout.getvalue(), stderr.getvalue()


SAMPLE_LIB_BLOOD = """namespace bloodspark

// ---------------------------------------------------------------------------
// Unified Root Public Surface (`bloodspark.*`)
//
// Multi-line top file header comment should be skipped as a section banner.
// ---------------------------------------------------------------------------

pub fn version() -> str {
    "0.2.0"
}

// ---------------------------------------------------------------------------
// StoragePool Lifecycle
// ---------------------------------------------------------------------------

pub fn pool_reset(mut pool: bloodspark.storage.StoragePool, mark: bloodspark.storage.StorageMark) {
    bloodspark.storage.pool_reset(mut pool, mark)
}

pub fn randn_f32(
    mut pool: bloodspark.storage.StoragePool,
    dims: [u64],
) -> bloodspark.tensor.Tensor needs { std.sys.Random } fails {
    bloodspark.layout.RankOverflow,
    std.os.Errno,
} {
    bloodspark.tensor.tensor_randn_f32(mut pool, dims)?
}
"""


class TestGenApiDocs(unittest.TestCase):
    def test_type_shortening_and_signature_parsing(self) -> None:
        self.assertEqual(
            gen_api_docs.shorten_types("bloodspark.ops.matmul.MatmulShapeMismatch"),
            "MatmulShapeMismatch",
        )
        self.assertEqual(gen_api_docs.shorten_types("std.sys.Random"), "Random")
        fn = gen_api_docs.parse_signature(
            "pub fn randn_f32( mut pool: bloodspark.storage.StoragePool, dims: [u64], ) "
            "-> bloodspark.tensor.Tensor needs { std.sys.Random } "
            "fails { bloodspark.layout.RankOverflow, std.os.Errno, }"
        )
        self.assertEqual(fn.name, "randn_f32")
        self.assertEqual(fn.signature, "(mut pool: StoragePool, dims: [u64]) -> Tensor")
        self.assertEqual(fn.effects, "`needs { Random }`<br>`fails { RankOverflow, Errno }`")

        pure = gen_api_docs.parse_signature("pub fn version() -> str")
        self.assertEqual(pure.effects, "—")

    def test_section_parsing_skips_file_header_and_groups_preamble(self) -> None:
        sections = gen_api_docs.parse_sections(SAMPLE_LIB_BLOOD)
        self.assertEqual([s.title for s in sections], ["Library", "StoragePool Lifecycle"])
        self.assertEqual([f.name for f in sections[0].functions], ["version"])
        self.assertEqual([f.name for f in sections[1].functions], ["pool_reset", "randn_f32"])

    def test_update_and_check_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_text(root / "lib.blood", SAMPLE_LIB_BLOOD)

            rc_update, out_update, err_update = run_gen_api_docs(root, ["--update"])
            self.assertEqual(rc_update, 0, msg=err_update)
            self.assertIn("ok: wrote docs/api-reference.md (3 pub fns, 2 sections)", out_update)

            rc_check, out_check, err_check = run_gen_api_docs(root)
            self.assertEqual(rc_check, 0, msg=err_check)
            self.assertIn("PASS: docs/api-reference.md matches lib.blood (3 pub fns, 2 sections)", out_check)
            doc = (root / "docs/api-reference.md").read_text(encoding="utf-8")
            self.assertIn("`needs { Random }`<br>`fails { RankOverflow, Errno }`", doc)
            self.assertIn("- [Library](#library) (1)", doc)
            self.assertIn("- [StoragePool Lifecycle](#storagepool-lifecycle) (2)", doc)

    def test_drift_detection_fails_with_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_text(root / "lib.blood", SAMPLE_LIB_BLOOD)
            run_gen_api_docs(root, ["--update"])
            write_text(root / "docs/api-reference.md", "# stale\n")

            rc, _out, err = run_gen_api_docs(root)
            self.assertEqual(rc, 1)
            self.assertIn("ERROR: docs/api-reference.md is out of date with lib.blood.", err)
            self.assertIn("Run: python3 scripts/gen_api_docs.py --update", err)
            self.assertIn("-# stale", err)


class TestExtractPubFnSignature(unittest.TestCase):
    def test_preserves_needs_fails_and_combined_clauses(self) -> None:
        cases = [
            (
                "pub fn with_needs(x: u64) -> u64 needs { std.sys.Random } { return x }",
                "pub fn with_needs(x: u64) -> u64 needs { std.sys.Random }",
            ),
            (
                "pub fn with_fails(x: u64) -> u64 fails { ErrA, ErrB } { return x }",
                "pub fn with_fails(x: u64) -> u64 fails { ErrA, ErrB }",
            ),
            (
                "pub fn with_both(x: u64) -> u64 needs { std.sys.Fs } fails { std.sys.IoError } { return x }",
                "pub fn with_both(x: u64) -> u64 needs { std.sys.Fs } fails { std.sys.IoError }",
            ),
        ]
        for source, expected in cases:
            with self.subTest(expected=expected):
                parsed = check_api_golden.extract_pub_fn_signature(source, 0)
                self.assertIsNotNone(parsed)
                sig, _end = parsed  # type: ignore[misc]
                self.assertEqual(sig, expected)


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
