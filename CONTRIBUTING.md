# Contributing to BloodSpark

## Prerequisites

- [Blood `0.0.23`](https://blood-lang.org) (`blood -V`) and Clang 16+
- Optional (only for running Python/Rust comparison benchmarks): Python 3 (`numpy`, `torch`) and Rust (`cargo`)

*(Start with the [Engineering Handbook](./docs/handbook/README.md), [Change Playbook](./docs/handbook/CHANGE_PLAYBOOK.md), and [Governance](./docs/handbook/GOVERNANCE.md). Using a coding agent? Point it at [`AGENTS.md`](./AGENTS.md), which covers all architectural invariants and `.Git` packaging rules.)*

## Pull Request Checklist

1. **Follow the [Change Playbook](./docs/handbook/CHANGE_PLAYBOOK.md)** and add or update tests under `tests/` (`tests/unit/**` module unit tests, `tests/api/**`, `tests/integration/**`, `tests/parity/**`, `tests/invariants/**` invariants and manifest, `tests/language/**`), never in `src/**` (never place `verify` or `std.dbg` inside `lib.blood` or `src/**/*.blood`).
2. **Run the deterministic release gate** and ensure all 7 checks pass with `0` lint findings:
   ```sh
   ./scripts/verify_release.sh
   ```
3. **Include single-threaded (`1T`) benchmark numbers** and `max_abs_diff` parity if touching compute or memory kernels under `src/ops/` or `src/autograd/`:
   ```sh
   benchmarks/.venv/bin/python benchmarks/run.py ops mlp_step
   ```
