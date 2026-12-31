# BloodSpark Engineering Governance

This document defines how work is planned, reviewed, verified, and released in BloodSpark.

---

## 1. Planning: GitHub Issues & Scope Discipline

Non-trivial work starts as a GitHub Issue using our templates:
- Bugs & parity regressions: [`.github/ISSUE_TEMPLATE/bug_report.md`](../../.github/ISSUE_TEMPLATE/bug_report.md)
- New ops, layers, or upgrades: [`.github/ISSUE_TEMPLATE/feature_request.md`](../../.github/ISSUE_TEMPLATE/feature_request.md)

Every non-trivial issue should state:
1. **Acceptance Criteria:** Exact observable outcomes (tests, parity tolerances, `1T` benchmark targets, API surface).
2. **Non-Goals:** Explicit boundaries on what is out of scope for that issue so PRs stay focused and reviewable.

Optional GitHub Projects boards can group issues into milestone tracks (`v0.3`, `v0.4` per [`docs/roadmap.md`](../roadmap.md)), while the issue itself remains the source of truth for scope.

---

## 2. Branching, PR Workflow & `main` Branch Protection

All changes land on `main` through short-lived feature branches and Pull Requests:

1. Branch from `main` using a descriptive name (e.g., `feat/fused-gelu`, `fix/reduce-nan`, `docs/handbook-update`).
2. Complete the applicable checks in [`CHANGE_PLAYBOOK.md`](./CHANGE_PLAYBOOK.md).
3. Run `./scripts/verify_release.sh` locally until all 7 steps pass.
4. Run `./scripts/ship_pr.sh "<type>(<scope>): <description>"` (or open a PR filling out [`.github/pull_request_template.md`](../../.github/pull_request_template.md) with a Conventional Commits title).

`scripts/ship_pr.sh` automates the PR lifecycle end-to-end:
- Runs the 7/7 local gate (`./scripts/verify_release.sh`).
- Opens or updates the PR on GitHub with a Conventional Commits title.
- Waits event-driven for Sourcery review triage before merging.
- Arms owner-only `--auto --squash --delete-branch` and watches required CI checks.

### `main` Branch Protection Rules
- **Required status checks (must pass before merge):**
  - `Verify (Blood 0.0.23)` (`.github/workflows/ci.yml` → `verify`)
  - `Conventional Commits` (`.github/workflows/ci.yml` → `conventional-commits`)
  - `strict: true` (branch must be up to date with `main` before merging)
- **Squash-only merges** with automatic head-branch deletion.
- **No direct pushes to `main`:** All changes go through PRs.
- **No force-pushes or branch deletion** on `main`.
- **Required external reviewers:** `0` (solo-maintainer repository; review gates remain enforced via CI, `CODEOWNERS`, and `api.golden`).

---

## 3. Code Ownership (`.github/CODEOWNERS`)

[`.github/CODEOWNERS`](../../.github/CODEOWNERS) assigns `@gl00mt1t4n` as owner of high-leverage surfaces:
- Public API & package metadata: `/lib.blood`, `/package.blood`, `/package.lock`
- Invariant gates: `/tests/invariants/manifest.blood`, `/tests/invariants/api.golden`
- Verification, CI & governance: `/scripts/verify_release.sh`, `/scripts/check_api_golden.py`, `/.github/`
- Architecture & handbook docs: `/docs/adr/`, `/docs/handbook/`

---

## 4. Conventional Commits

PR titles (and commit messages) follow Conventional Commits, enforced on every PR by the `Conventional Commits` workflow job:

```text
<type>[(<scope>)][!]: <description>
```

- **Allowed types:** `feat`, `fix`, `refactor`, `perf`, `test`, `docs`, `chore`, `ci`, `build`, `revert`
- **Scope (optional):** lowercase `[a-z0-9,._/-]+` (e.g., `ops`, `autograd`, `api`, `invariants`, `governance`, `handbook`)
- **Breaking change:** append `!` before `:` (e.g., `feat(api)!: ...`)
- **Regex enforced in CI:** `^(feat|fix|refactor|perf|test|docs|chore|ci|build|revert)(\([a-z0-9,._/-]+\))?(!)?: .+`

---

## 5. Architecture Decision Records (`docs/adr/`)

Durable architectural choices live in [`docs/adr/`](../adr/README.md).
- ADRs capture **context, decision, and consequences** so future contributors and agents do not accidentally undo core invariants.
- Accepted ADRs are **immutable**. To reverse or evolve a decision, author a new numbered ADR (`NNNN-...md`) and mark the prior one `Superseded by NNNN`.

---

## 6. CI/CD Workflows

| Workflow | File | Triggers | Behavior |
| :--- | :--- | :--- | :--- |
| **CI — Verify** | [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) | Push & PR to `main`, manual dispatch | Installs pinned Blood `0.0.23` and runs `./scripts/verify_release.sh` |
| **CI — Conventional Commits** | [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) | PR to `main` | Validates PR title against the Conventional Commits regex |
| **CI — Canary (Latest Blood)** | [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) | Weekly Monday `06:00 UTC` + manual dispatch | Fetches latest upstream Blood release and runs `./scripts/verify_release.sh` (`continue-on-error: true`) to catch compiler regressions early |
| **Release** | [`.github/workflows/release.yml`](../../.github/workflows/release.yml) | Push of `v*` git tags | Installs pinned Blood `0.0.23`, runs `./scripts/verify_release.sh`, and publishes a GitHub Release with generated release notes |
| **Release Nudge** | [`.github/workflows/release-nudge.yml`](../../.github/workflows/release-nudge.yml) | Release Please PR / push events | Keeps automated release PRs synced with version checks and maintainer nudges |

---

## 7. The 7-Step Release Gate (`./scripts/verify_release.sh`)

Every PR, CI run, Blood toolchain upgrade, and tagged release executes the same deterministic 7-step gate in [`scripts/verify_release.sh`](../../scripts/verify_release.sh):

| Step | Check | What It Guarantees |
| :--- | :--- | :--- |
| **`[1/7]`** | `python3 scripts/check_api_golden.py` & `python3 scripts/check_coverage.py` | Every `pub fn` signature across `lib.blood` and `src/**/*.blood` matches `tests/invariants/api.golden`, and the PyTorch coverage ledger is in sync |
| **`[2/7]`** | `python3 scripts/check_version_sync.py` & `python3 scripts/check_toolchain_sync.py` | Version strings stay synchronized across `package.blood`, `lib.blood`, and Release Please metadata; the pinned Blood toolchain matches |
| **`[3/7]`** | Public repo hygiene & private-leak guard | Zero local-only workflow files or private filesystem paths are tracked in git (skippable only with `--skip-hygiene`) |
| **`[4/7]`** | `blood pkg fetch && blood check && blood lint` | Clean compilation across the workspace with `0` lint findings |
| **`[5/7]`** | `blood test --release` | Full unit, PyTorch/NumPy parity, `f64` gradcheck, invariant/manifest, and integration suites pass in release mode |
| **`[6/7]`** | `blood run bloodspark_examples.regression.main --release` | Standalone example converges, replays bit-exact, and obeys `@budget(max_heap_allocs: 0)` |
| **`[7/7]`** | External `.Git` consumer smoke test | Fresh temp Blood package depending on BloodSpark via `.Git` (`caps: [.Fs, .Random]`) compiles and passes a `0`-alloc AdamW training step |

Optional flag: `./scripts/verify_release.sh --with-bench` additionally runs the parity-gated `mlp_step` micro-benchmark.

### Cutting a Release (Release Please)
Releases are automated via **Release Please** ([`release-please-config.json`](../../release-please-config.json)):
- Uses **Cargo `0.x` SemVer** semantics (`feat` bumps minor or patch per config, `fix` bumps patch; breaking changes bump minor while on `0.x`).
- Opens and maintains a release PR updating `CHANGELOG.md` and synchronized version files, accompanied by [`.github/workflows/release-nudge.yml`](../../.github/workflows/release-nudge.yml).
- Merging the release PR creates the `vX.Y.Z` tag and triggers `.github/workflows/release.yml`, which re-runs the 7-step gate and publishes the GitHub Release.
