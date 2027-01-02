# BloodSpark Engineering Log

> **Append-only rule:** Always append new entries at the **top** under `## Log`; never rewrite or delete historical entries. Keep entries concise, factual, and self-contained (what changed, why it mattered, and any verified numbers or invariants).

---

## Log

### 2027-01-02 — docs: README dividers, release links, and issue template label sync
- README gains a GitHub Release badge and `Changelog`/`Releases` links under `## Documentation`; `---` dividers separate the major `##` sections.
- Issue templates: `feature_request.md` now applies `feature` (was `enhancement`); `question_or_rfc.md` no longer applies `question`, so the deleted label is not recreated. Docs and templates only; no source changes.

### 2027-01-02 — feat(cuda): update standalone bloodspark-cuda 4x A100 package
- Updates `packages/bloodspark-cuda/` (`bloodspark_cuda`), an isolated experimental 4x A100 engine. Public API grows from `50` to `137` functions with none removed. No changes to core `lib.blood` or `src/`.
- Pipeline: `kernels/*.cu` built to `sm_80` `.ptx` (golden references checked in), driven by a pure-Blood host engine with `GpuPool` zero-alloc VRAM, cuBLAS Tensor Core GEMMs, WMMA `BF16` FlashAttention, fused `CrossEntropy`/`AdamW`, `BSPK` v1 I/O, and 4-process NCCL DDP with overlapped per-layer `AllReduce`.
- Receipts on 4x A100: `124M` `607.2k tok/s` at `97.8%` NVLink scaling; `405M` `183.8k tok/s` with `0` VRAM allocations per step; `1x` vs `4x` `FP32_strict` lockstep `max_abs_diff = 1.02e-7`.
- GPU hardware time donated by Zachary Yu (co-authored).
- Next (Arc 4): replace `.cu` kernels with pure-Blood GPU kernels and fold into the `Device` / `Storage` / `Tape` core. Package README documents the build command.

### 2027-01-02 — AVX2 `f64x4` Sigmoid & SiLU Contiguous Kernels
- `cpu_sigmoid_contig_f64` and `cpu_silu_contig_f64` (`src/ops/activation.blood`) now use 4x-unrolled `f64x4` SIMD plus a scalar tail. The shared branchless sigmoid kernel evaluates `exp(-abs(x))` with an in-register degree-13 Taylor/`expm1` squaring exp implementation, so finite inputs never overflow and `NaN` propagates; lanes below the `-40` saturation point return zero only where the exact result is already below `2e-16` (far inside the `1e-12` f64 parity contract).
- `tests/unit/ops/activation_tests.blood` adds a dense signed sweep, every length `0..40` across the 16-lane/4-lane/scalar-tail boundaries, write-boundary checks, and `NaN`/`Inf` contiguous plus strided coverage. Observed dense-sweep max error vs the prior scalar reference is `3.33e-16` for sigmoid and `1.78e-15` for SiLU.
- Paired direct-kernel microbenchmark (`512x512 f64`, 5 alternating before/after runs, median of medians): sigmoid `939.05 µs -> 338.93 µs` (`-63.9%`, `2.77x`); SiLU `982.13 µs -> 355.82 µs` (`-63.8%`, `2.76x`). The `benchmarks/run.py ops` before/after control run does not contain f64 sigmoid/SiLU rows (its rows are f32); untouched-row movement was noise in both directions (`exp_262k` `245.63 -> 251.90 µs`, `softmax_512` `204.79 -> 214.06 µs`, `matmul_512` `2062.84 -> 1973.12 µs`).
- Verified targeted `blood test tests/unit/ops/activation_tests.blood`: `22/22` passed; live `scripts/parity/diff_pytorch.py`: `934` cases, `905 PASS / 29 EXP_DIFF / 0 FAIL` (`sigmoid` `16/16`, `silu` `16/16`); `./scripts/verify_release.sh --fast`: passed with `288/288` tests and `0` lint findings.

### 2027-01-02 — Exact Reduce-Style NaN Max Helpers in Softmax
- `max_nan_f32` / `max_nan_f64` in `src/ops/activation.blood` now mirror `reduce.blood` exactly: a NaN operand is returned unchanged, and finite operands use IEEE-754-2019 `std.f32.max` / `std.f64.max` (`maximumNumber`, including signed-zero ordering) instead of synthesizing NaN with addition and using a manual finite compare. SIMD row-max helpers already used the same NaN-select contract.
- Regression coverage now exercises NaN payload/order and signed-zero helper behavior, scalar-only contiguous rows below both SIMD widths, transposed non-contiguous inner-axis views, and the flat public `bloodspark.softmax` / `bloodspark.log_softmax` wrappers. Unpoisoned rows are asserted finite in every case.
- Verified targeted `blood test tests/unit/ops/activation_tests.blood tests/api/public_surface_tests.blood` (`35/35`) and `./scripts/verify_release.sh --fast` (`288/288` tests, `0` lint findings).

### 2027-01-02 — `cat2` Empty-Output Storage Validation & Shape View Edge Tests
- `src/ops/shape.blood` now resolves both inputs before the empty-output fast path, so empty concatenations follow the same generational `StorageId` / dtype validation as non-empty concatenations. Valid empty results still return before outer/inner chunk arithmetic, and the non-empty path reuses the same resolved slab bases.
- `tests/unit/ops/shape_tests.blood` adds regression coverage for zero-non-axis-dimension outputs, stale zero-length inputs after `pool_reset` (typed `InvalidStorageId` with no arena growth), one-element non-zero-offset slices, zero-length views, valid end-boundary `unsqueeze`, `AxisOutOfBounds`, `CannotSqueezeNonUnitDim`, and descriptor-only zero-copy id/arena preservation.
- Targeted verification: `blood test tests/unit/ops/shape_tests.blood`: `8/8` passed.

### 2027-01-02 — Preserve `needs { ... }` Clauses in `api.golden`
- Updated `scripts/check_api_golden.py` to match both `needs` and `fails` effect clauses (`EFFECT_BEFORE_BRACE_RE`, retaining `FAILS_BEFORE_BRACE_RE` as an alias for `gen_api_docs.py`) so `extract_pub_fn_signature` does not truncate signatures at the `{` of `needs { ... }`.
- Regenerated `tests/invariants/api.golden` (`38` updated lines across `676` public functions) and added unit tests in `scripts/test_governance_checks.py` covering `needs`, `fails`, and combined `needs ... fails ...` signatures.

### 2027-01-02 — Auto-Generate `docs/api-reference.md` from `lib.blood`
- Added `scripts/gen_api_docs.py` (stdlib Python, reusing `check_api_golden.extract_pub_fn_signature` plus `needs { ... } fails { ... }` continuation) to generate `docs/api-reference.md` directly from `lib.blood` section banners and `pub fn` signatures (`252` functions across `13` sections), with a Table of Contents, shortened type names, and clean 3-column Markdown tables (`Function | Signature | Effects`).
- Wired `python3 scripts/gen_api_docs.py` into `scripts/verify_release.sh` step `[1/7]` so `--fast` and CI both reject API doc drift, added unit tests in `scripts/test_governance_checks.py`, and updated `CONTRIBUTING.md` Step 4 and `docs/handbook/CHANGE_PLAYBOOK.md`.

### 2027-01-02 — Balanced Doc Trim & Handbook Drift Fixes
- Docs-only: removed the hardcoded `247` public-API count and the `0001`–`0005` ADR range from the handbook and docs index so they stop drifting; the `examples/` row now lists all four examples (`regression`, `mnist`, `vit_mnist`, `tiny_gpt`); `ARCHITECTURE.md` lists the current `src/ops/` and `src/nn/` namespaces (`norm`, `embedding`, `attention`, `sdpa`, `transformer`, `mask`, `sample`, `shape`).
- `SOURCERY.md` test-placement rule now matches `AGENTS.md` invariant 2 (tests live under `tests/`). `src/README.md` is a 3-link pointer to `ARCHITECTURE.md`, `lib.blood`, and `tests/unit/` instead of a duplicate subsystem table. `CODE_OF_CONDUCT.md` trimmed from the full Contributor Covenant text to the core pledge, standards, and reporting path.

### 2027-01-02 — README Trim, Arena Lifecycle Diagram, Example Proofs Moved
- Docs-only: the README training loop drops its `git clone` / `blood run` block (the setup moved into `examples/README.md`). A colored Mermaid diagram at the top of `## How it works` shows the arena lifecycle: `pool_mark` for weights and optimizer state, forward and loss above the mark, backward onto the tape, in-place optimizer step, then `pool_reset(mark)` in `O(1)`.
- The `## Transformers (v0.2)` section is removed from the README. Its ViT MNIST (`97.31%`, `119.49 s`, `50.52 MB`, `284 KB` `BSPK`) and Tiny Char GPT (`train_loss 4.17 -> 1.888`, `val_loss=2.022`, `27.45 s`, `97.59 MB`, `312 KB` `BSPK`) proof rows and run commands already lived in `examples/README.md`; that file now carries the clone setup block for all four examples.
- No code, test, or benchmark changes.

### 2027-01-02 — Independent tensor copies & alias rename (`feat(core)`)
- `tensor_clone(mut pool, t)` now makes an independent contiguous copy in fresh storage; `tensor_alias(t)` is the zero-copy descriptor handle copy (previously named `tensor_clone`). `tensor_copy` is removed.
- The copy path reuses the strided materialization path for offset and broadcast views, while `contiguous` remains zero-copy for already contiguous inputs.

### 2027-01-02 — README Opening Leads with Library Capabilities
- Docs-only: the README lead paragraph and top bullets now describe what the library provides (tensors, autograd, neural networks, Blood-specific guarantees) instead of leading with the zero-allocation claim. The `> [!WARNING]` pre-`1.0` box is unchanged.
- The training loop gains a `git clone` line so the regression example runs from a fresh checkout. A new `## How it works` section sits between the training loop and `## Benchmark` and holds the four original technical bullets verbatim.
- No code, test, or benchmark changes. Verification is the docs/release gate set in `scripts/` (toolchain, version, coverage, PR protocol, `verify_release.sh --fast`).

### 2027-01-02 — Remove Private Leaks, Stale COVERAGE P0 & CONTRIBUTING Gap
- Docs-only cleanup: removed the machine-specific temp SSH key path from `packages/bloodspark-cuda/AGENTS.md` rule 7 (now generic key hygiene), replaced the "Tracked in the project blueprint" roadmap claim with "Tracked via GitHub Issues", and removed the stale P0 `optim.AdamW` per-param `decay_mask` row from `docs/COVERAGE.md` Bucket 2 (shipped as `adamw_add_param_no_decay`). Fixed a doubled sentence in the same Bucket 2 intro.
- `CONTRIBUTING.md` Step 4 now requires updating the matching `docs/COVERAGE.md` row, verified by `python3 scripts/check_coverage.py`, so following the five steps passes `./scripts/verify_release.sh --fast`.

### 2027-01-02 — SIMD ReLU VJP Kernels (`vjp_relu`)
- `vjp_relu_f32` / `vjp_relu_f64` (`src/autograd/reduce_act.blood`) now use 4x-unrolled `f32x8` / `f64x4` branchless `select` kernels instead of scalar per-element loops. The lane predicate remains `x <= 0.0`, so positive inputs and NaNs pass `dout` while negative and signed-zero inputs produce positive zero — bit-identical to the prior scalar contract and PyTorch ReLU backward semantics.
- `tests/unit/autograd/reduce_act_tests.blood` adds exact scalar-reference coverage at lengths `33` (`f32`, hitting the 32-lane unrolled path plus scalar tail) and `17` (`f64`, hitting the 16-lane unrolled path plus scalar tail), including positive zero, negative zero, and NaN inputs.
- Benchmarks (`benchmarks/.venv/bin/python benchmarks/run.py ops mlp_step`, strict IEEE-754, `1T`): `mlp_train_b32_h64` Blood `18.98 µs -> 17.57 µs` (`-7.4%`); `mlp_train_b64_h128` Blood `108.38 µs -> 95.80 µs` (`-11.6%`); both `max_abs_diff` values unchanged (`1.14e-10` and `2.74e-10`). An 8-round alternating paired Blood-only rerun gave median deltas of `-9.38%` and `-8.42%`, confirming the win outside one runner sample. Forward `ops` rows are unaffected by this backward-only kernel.
- Verified targeted `blood test tests/unit/autograd/reduce_act_tests.blood`: `7/7` passed; live `scripts/parity/diff_pytorch.py`: `934` cases, `905 PASS / 29 EXP_DIFF / 0 FAIL` (`relu_bwd` `8/8`); `./scripts/verify_release.sh --fast`: passed with `278/278` tests and `0` lint findings.

### 2027-01-02 — Zero-Initialize `eye` Constructor Arena Memory
- Fixed `tensor_eye_f32` / `tensor_eye_f64` (`src/core/tensor.blood`) to overwrite every reused arena element before writing the diagonal; previously off-diagonal entries could retain stale values after `pool_reset`, violating identity-matrix semantics.
- Added a permanent arena-reuse regression test in `tests/unit/core/tensor_tests.blood` covering both dtypes.

### 2027-01-02 — Contributor front door: timeless CONTRIBUTING, community health files, SSOT policy (`docs`)
- Rewrote `CONTRIBUTING.md` as a timeless guide: prerequisites, where to start (roadmap and `good first issue` / `help wanted`), maintainer boundaries, fast dev loop (`verify_release.sh --fast` and the full gate), and the 5-step op workflow. It carries no sprint status.
- Added `CODE_OF_CONDUCT.md` (Contributor Covenant v2.1) and `SECURITY.md` (private reporting via GitHub advisories; `main` and the latest minor receive fixes). Added `.github/ISSUE_TEMPLATE/config.yml` (blank issues disabled; contact links to roadmap, coverage ledger, benchmarks) and `question_or_rfc.md`.
- `CHANGE_PLAYBOOK.md` gains an SSOT row: milestone and priority changes update `docs/roadmap.md` and the README Status table, never `CONTRIBUTING.md`.
- PR template points to `./scripts/verify_release.sh --fast` for quick local iteration.

### 2027-01-02 — v0.2.0 docs sync & drift fix (PR #53)
- Synced the docs to `origin/main` after #54–#59: roadmap §1–§4 now describe the shipped `v0.2.0` surface (including the #56 FlashAttention-2 SDPA and `SdpaBackend`), COVERAGE drops the v0.2 critical-path framing, and GGUF / GPU / `torch.compile` targets are `v0.4`.
- Removed stale `N1`–`N5` roadmap refs from COVERAGE (the roadmap has no N-ids); fixed the checkpoint-helper contradiction between COVERAGE rows 325 and 332.
- API reference gains the `*_with_backend` SDPA/MHA variants and documents that `sample_logits` / `sample_greedy` take an immutable `pool`.
- CONTRIBUTING lists every `tests/` subtree; ARCHITECTURE cites `[7/7]` for the external-package rule and lists `vit_mnist` / `tiny_gpt` examples.

### 2027-01-01 — Vectorized FlashAttention-2 SDPA with `SdpaBackend` (`perf(nn)`)
- Added an L1-resident FlashAttention-2 forward (`src/nn/sdpa.blood`): `6x16` AVX2 FMA micro-kernel on `f32x8` and `4x8` on `f64x4`, `entries_delta = 1`, and zero temp slab floats. The forward saves the `O(B*H*Tq)` logsumexp `L`, and all-masked tiles are skipped.
- Added an AVX2-vectorized recomputation backward (`vjp_sdpa`) that reuses the saved `L`, so no `Tq x Tk` attention matrix is stored.
- Added `SdpaBackend` (`Auto`, `Flash`, `Eager`) with `*_with_backend` variants (`tensor_sdpa_with_backend`, `var_sdpa_with_backend`, and masked forms) and `mha_with_backend`. `.Auto` routes masked/causal calls and any `Tq * Tk > 4096` to `Flash`; small unmasked calls stay on `Eager`.
- Measured, `1T`, `[16, 4, T, 32]`, `f32`:
  - Causal forward: `1.75x–2.72x` faster than `Eager`.
  - Causal forward+backward: `1.01x–1.79x` faster.
  - `StoragePool` peak memory cut `4x–50x` (`416 MB -> 16.1 MB` at `T=512`, causal fwd+bwd).
- Verified: `scripts/parity/diff_pytorch.py` `934/934` (`0` fails); `blood test` `277/277` passed; `blood lint` `0` findings.

### 2027-01-01 — Standalone CUDA Package (`packages/bloodspark-cuda/`) — Arc 1 (`G1.1` + `G1.2`)
- Added standalone `packages/bloodspark-cuda/` package with zero `std.Unsafe`, affine GPU resource tracking in `blood-lint.json`, and a 22-line `src/c/launch.c` `cuLaunchKernel` helper.
- Verified on A100 #0: GEMM `19.02 / 135.16 / 266.83` TFLOPS, `RMSNorm` `1,277 GB/s`, `GELU` `1,320 GB/s`, and 5-op seam `93.70 µs` vs PyTorch `204.80 µs`.
- Core `bloodspark` (`lib.blood`, `src/`, `package.blood`, `tests/`) is untouched; formal `Device`/`Storage` ADR is scoped for Arc 4 Plan B.

### 2026-12-31 — In-Place Bias Epilogue for Linear Forward and Eval (`linear_forward` / `linear_eval`)
- `linear_forward` and `linear_eval` (`src/nn/linear.blood`) no longer allocate a second output slab for the bias add. When `bias_epilogue_ok` holds (contiguous rank-1 `[cols]` bias, same dtype as `mm`, length equal to the last axis of a contiguous `mm`), `add_bias_epilogue` adds the bias into the matmul slab in place (`f32x8` / `f64x4` SIMD, element-wise `out + bias`, no FMA, no reassociation). Any other case falls back to the previous `var_add` / `tensor_add` path, unchanged.
- The autograd path still records one `Add` tape node on `mm`, so graph shape is unchanged. Backward stays correct because the `Add` VJP reads only layouts, and the `MatMul` VJP reads `x`, `W` and `dout`, never its `out` (the slab that now holds the biased values). The reasoning is in the source header comment.
- Tests: `tests/unit/nn/linear_tests.blood` goes from 5 to 7 tests. Two new ones: forward/eval against a scalar reference (f32/f64, 2D and 3D, one output slab), and backward dX/dW/dB against closed-form references.
- Verified: `./scripts/verify_release.sh` (full, no `--fast`) exits `0` with `ALL RELEASE CHECKS PASSED`; 7/7 checks; `api.golden` `663` pub fns; `blood test --release` `269/269` passed; `blood lint` `0` findings; regression example converged and replayed bit-exact; external consumer smoke `1/1`. Live `scripts/parity/diff_pytorch.py`: `934` cases, `905 PASS / 29 EXP_DIFF / 0 FAIL` (unchanged; the harness has no `linear` op).
- Paired `1T` Blood bench, `benchmarks/run.py mlp_step` and `autograd`, 4 alternating rounds each, same session. Base = HEAD `cffe30a` in an ovnfs checkout. Mean µs (min–max):
  - `mlp_train_b32_h64`: base `19.28` (`19.04–19.53`) → after `18.88` (`18.80–18.94`), `-2.1%`. Every after-run is below every base run.
  - `mlp_train_b64_h128`: base `106.75` (`104.42–109.16`) → after `107.39` (`101.69–113.91`), `+0.6%`.
  - `mlp_bwd_b32_h64`: base `15.84` (`15.73–15.97`) → after `15.88` (`15.83–15.92`), `+0.3%`.
  - `mlp_bwd_b64_h128`: base `95.66` (`89.04–102.97`) → after `94.41` (`91.15–99.15`), `-1.3%`.
- Verdict: no regression beyond noise. Only `mlp_train_b32_h64` shows a consistent shift, about `2%`. The other rows sit inside a run-to-run spread of roughly `±5–15%`. Gains are small because these shapes are GEMM-dominated; the saved work is one output slab and one `[M, N]` add pass per layer.
- `benchmarks/README.md` and `benchmarks/results.jsonl` are not updated: the runner's single-sample output is inside the noise band, so it would not be an honest table entry.

### 2026-12-31 — Collapse Contiguous 3D Linear Backward `dW` to One GEMM (`vjp_matmul_b`)
- `vjp_matmul_b` (`src/autograd/matmul_view.blood`) gains case 4a for Linear backward `dW = X^T @ dout` with `a` rank >= 3 contiguous, `b` rank 2, and `dout` contiguous (`X [B, M, K]`, `W [K, N]`, `dout [B, M, N]`). The new `flatten_2d_view` helper turns `a` into a zero-copy `[B*M, K]` view and `dout` into `[B*M, N]`, keeping `StorageId` and `offset`. One `tensor_matmul(a2d^T, dout2d)` then yields `[K, N]`.
- Removed: the `B` batched GEMMs, the `[B, K, N]` temporary, and the `sum_to_shape` reduction over the batch axis. Any other case (non-contiguous, dtype or shape mismatch, `m_total == 0`) falls through to the previous path unchanged.
- Tests: `tests/unit/autograd/matmul_view_tests.blood` adds `vjp_matmul_b collapses contiguous 3D @ 2D into one zero-copy GEMM (f64 & f32)` and `var_matmul backward through 3D x @ 2D w matches explicit reference (f64 & f32)`.
- Verified: `./scripts/verify_release.sh` (full, no `--fast`) exits `0` with `ALL RELEASE CHECKS PASSED`; 7/7 checks; `api.golden` `663` pub fns; `blood test --release` `267/267` passed (HEAD baseline `265/265`); `blood lint` `0` findings; regression example converged and replayed bit-exact; external consumer smoke `1/1`. Live `scripts/parity/diff_pytorch.py`: `934` cases, `905 PASS / 29 EXP_DIFF / 0 FAIL` (same as the prior entry); `matmul` `26/26`, `matmul_nt` `4/4`, `matmul_bwd` `6/6`.
- Paired bench `benchmarks/run_transformer_ops.py` (PyTorch `2.16.0+cpu`, 1T, same session, 3 alternating rounds each; base = HEAD `f94ff66` in an ovnfs checkout). Blood 1T µs, per round:
  - `tx_block_fwd_bwd_16x64x128`: base `19,073.39 / 20,471.68 / 22,715.54` (mean `20,753.54`); after `18,762.69 / 19,714.72 / 19,958.86` (mean `19,478.76`), `-6.1%` mean.
  - `sdpa_composable_16x4x64x32` (control, no changed code path): base `632.30 / 705.78 / 763.29` (mean `700.46`); after `636.09 / 665.75 / 682.73` (mean `661.52`), `-5.6%` mean.
  - Verdict: the wall-clock delta is within session noise, since the control op moved by a similar amount. Not a demonstrated wall-clock win.
- Callgrind (worker-measured by MiniMaxU322TxBlock; not re-run in this ship): `vjp_matmul_b` Ir `-27.6%`, total bench Ir `-5.6%`.
- `tx_block` checksum abs diff vs PyTorch varies run to run on both base and after (`2.5e-2` to `2.0e-1`, same code); the cause was not investigated. Numerical parity is covered by the `diff_pytorch` rows above.

### 2026-12-31 — Zero-Copy NT/TN f64 GEMM Fast Path
- `cpu_gemm_f64` (`src/ops/matmul.blood`) now delegates to `cpu_gemm_f64_ex(a_trans, b_trans)`. Transposed-contiguous `A` (stored `[K, M]`) is read directly by the 4x8 AVX2 micro-kernel. Transposed-contiguous `B` (stored `[N, K]`) is packed one 8-column panel at a time into a 4 KB stack `packed_b` (64 kc x 8 columns). For transposed `B`, the 4x4 SIMD tail is skipped and columns fall to the scalar tail.
- `matmul_nd_ge2` `f64` branches skip `tensor_contiguous` for transposed-contiguous operands, so `NT`/`TN`/`TT` calls no longer materialize a full-matrix transpose copy.
- `tests/unit/ops/matmul_tests.blood` adds an `f64` 2D `NN`/`NT`/`TN`/`TT` parity test at odd shapes `13x135x21` (crosses `kc=64`) and a batched `[2,3,4] @ [2,4,5]` plus `3D @ 2D` collapse test. The 2D test asserts each of the four calls grows `f64_used` by exactly `m*n` (zero temp slabs).
- Verified: `./scripts/verify_release.sh` (full, no `--fast`) exits `0` with `ALL RELEASE CHECKS PASSED`; 7/7 checks; `api.golden` `663` pub fns; `blood test --release` `263/263` passed; `blood lint` `0` findings; regression example converged and replayed bit-exact; external consumer smoke `1/1`. Live `scripts/parity/diff_pytorch.py`: `934` cases, `905 PASS / 29 EXP_DIFF / 0 FAIL`; `matmul` `26/26`, `matmul_nt` `4/4`, `matmul_bwd` `6/6`.
- No `f64` GEMM benchmark exists. The existing autograd bench (`benchmarks/blood/autograd.blood`) is `f32`-only, so the `f64` NT/TN win is not timed here. It is proven by the unit tests and zero-temp-slab assertions above, not by a latency number.

### 2026-12-31 — BLIS-Blocked 6x16 f32 GEMM for Large Shapes (`cpu_gemm_f32_blocked`)
- `cpu_gemm_f32_blocked` (`src/ops/matmul.blood`) runs f32 GEMM in BLIS loop order (`jc -> pc -> ic -> j-panel -> 6-row strip -> p`) with the 6x16 AVX2 FMA micro-kernel (12 accumulators). It packs one `kc = 128` by `nc = 256` B block (128 KB, stack) per `(jc, pc)` pass and one 6-row A strip (3 KB, stack) per strip, zero-padding the row tail. No heap allocations. The p-loop is single-step; there is no 2x unroll in this change.
- Gate: `n % 16 == 0 && n >= 128 && m >= 64 && k >= 64 && m*k*n >= 4194304`. All other shapes, including `matmul_64`, stay on the previous `cpu_gemm_f32_ex` path.
- Tests: `tests/unit/ops/matmul_tests.blood` adds 2 tests. The first checks four shapes against the naive oracle (`<= 1e-3`), covering `nc = 256` block boundaries, the `kc = 128` pass boundary, and an `m % 6 != 0` row tail. The second checks NN/NT/TN/TT parity, spot-checked entries, and zero heap growth in the matmul.
- Verified: `./scripts/verify_release.sh` (full) exits `0`, `ALL RELEASE CHECKS PASSED`, 7/7 checks (`api.golden` `663` pub fns; `blood test --release` `263/263` passed; `0` lint findings; regression example bit-exact; external consumer smoke passed). Live `scripts/parity/diff_pytorch.py`: `934` cases, `905 PASS / 29 EXP_DIFF / 0 FAIL`.
- Paired `1T` before/after, same window, `ops_blood` built from `b715188` (before) and from this change (after), alternating: `matmul_256` `309.70 µs -> 269.13 µs` (`-13.1%`, 4 pairs); `matmul_512` `2,448.42 µs -> 2,081.83 µs` (`-15.0%`, 4 pairs); `matmul_64` `5.70 µs -> 5.91 µs` (`+3.7%`, 12 pairs, on a path this change does not take; cause not isolated, likely code layout).
- `benchmarks/run.py ops` (4 runs, `1T`, Blood-side medians): `matmul_64` `6.11 µs` (NumPy `5.23`, PyTorch `4.85`); `matmul_256` `288.65 µs` (NumPy `271.07`, PyTorch `270.91`); `matmul_512` `2,216.7 µs` (NumPy `2,099.5`, PyTorch `2,115.4`). Run-to-run spread on the same binary reaches about 24%; Blood was ahead of NumPy/PyTorch at `512` in run 1 and behind in runs 2-4. Treat the Blood-vs-NumPy/PyTorch ordering at `256`/`512` as not settled by these runs.
- The assignment's recorded baseline (`5.22` / `289.18` / `2,285.07` µs) does not match this window's before-binary or the logged `2026-12-28` row (`10.18` / `564.23` / `4,454.98` µs); the same-window paired numbers above are the baseline used here.
- Remaining gap: `matmul_64` still uses the old path. `matmul_256` and `matmul_512` are at roughly parity with NumPy/PyTorch `1T` in these runs, not clearly ahead.

### 2026-12-31 — Fused Last-Axis SIMD `vjp_softmax` / `vjp_log_softmax`
- `vjp_softmax` / `vjp_log_softmax` (`src/autograd/reduce_act.blood`) take a fused SIMD path for `f32` and `f64` when `out` and `dout` are same-dtype, contiguous, and reduce over the last axis; the result is written directly into the returned `dx` slab. All other cases (strided or non-contiguous `dout`, non-last axis, mixed dtype) use the unchanged composed path.
- `tests/unit/autograd/reduce_act_tests.blood` adds scalar-reference checks for `f32` and `f64` at row widths `1, 7, 8, 17` (scalar tail, exact-lane, mixed lane+tail), a composed-fallback check for non-contiguous and non-last-axis inputs, and a `@budget(max_heap_allocs: 0)` check over the fused VJPs on a warmed pool.
- Verified: `./scripts/verify_release.sh` (full) exits `0`, 7/7 checks (`api.golden` `663` pub fns; `blood test --release` `261/261` passed; `0` lint findings). Live `scripts/parity/diff_pytorch.py`: `934` cases, `905 PASS / 29 EXP_DIFF / 0 FAIL`; `softmax_bwd` `10/10`, `log_softmax_bwd` `10/10`.
- Paired `1T` bench (`benchmarks/run_transformer_ops.py`), 4 alternating runs per side, Blood-side median, before = `7a9a36d`, after = this change: `sdpa_composable_16x4x64x32` `733.66 µs -> 725.91 µs` (`-1.1%`); `tx_block_fwd_bwd_16x64x128` `23,920.86 µs -> 23,758.94 µs` (`-0.7%`). Both deltas are inside the run-to-run spread (sdpa `684–800 µs`, tx_block `22,588–24,963 µs` before). No measurable speedup from this change; `tx_block` remains behind PyTorch `1T` (about `0.6x`).

### 2026-12-31 — AdamW: 2x-Unrolled SIMD Kernels & `weight_decay == 0` Fast-Path
- `adamw_kernel_f32` / `adamw_kernel_f64` (`src/nn/optim.blood`) now process two SIMD vectors per loop iteration (`16` `f32` / `8` `f64` lanes), interleaving the independent `sqrt`/`div` chains. A `decay == 1.0` branch (`weight_decay == 0.0`) skips the `p * decay` multiply; `p * 1.0` is an exact identity, so the fast path is bit-identical to the general path.
- `tests/unit/nn/optim_tests.blood` adds a scalar-reference check at lengths `1, 4, 7, 8, 9, 15, 16, 17, 31, 33` (hitting the 16-lane, 8-lane and scalar-tail paths) at `weight_decay` `0.0` and `0.01`: `f32` `<= 1e-6`, `f64` `<= 1e-12`. It also runs the `zero_alloc_adamw_loop` helper on the `weight_decay == 0.0` path.
- Verified: `./scripts/verify_release.sh` exits `0` (`ALL RELEASE CHECKS PASSED`, 7/7; `blood test --release` `257/257`; API golden `663` pub fns). Live `scripts/parity/diff_pytorch.py`: `934` cases, `905 PASS / 29 EXP_DIFF / 0 FAIL`.
- `benchmarks/run.py mlp_step` `1T` (clean run, `2026-12-31 14:25 UTC`): `mlp_train_b32_h64` Blood `17.99 µs` (C `43.56`, Rust `39.99`, NumPy `46.43`, PyTorch `147.91`); `mlp_train_b64_h128` Blood `100.89 µs` (C `216.35`, Rust `217.18`, NumPy `118.67`, PyTorch `211.06`). No pre-change same-run baseline was recorded, so this entry claims no speedup from the kernel change itself.

### 2026-12-31 — `sample_logits` & Pure-Blood Tiny Char GPT
- Added `sample_greedy` (`src/ops/sample.blood`): pure greedy argmax (lowest index on tie) with no `std.sys.Random` effect. `sample_logits` delegates to it directly at `temperature == 0.0`.
- Added `sample_logits` (`src/ops/sample.blood`) for `f32`/`f64` logits with temperature scaling, greedy decoding at `temp=0.0`, top-k filtering, explicit `needs { std.sys.Random }`, and typed errors. Root exports are at `247` `pub fn`s; `api.golden` is at `663` fns. `docs/COVERAGE.md` moves `torch.multinomial` to `PARTIAL` (1D logit sampler only; batched `multinomial` deferred).
- Added `examples/tiny_gpt.blood`: a 2-block causal Pre-Norm `RMSNorm` Tiny Char GPT on Tiny Shakespeare (`V=65, T=64, D=64, H=4, MLP=128`) plus `examples/fetch_shakespeare.sh`. Verified run: `600` steps in `27.45 s` on 1 CPU thread (native), `train_loss 4.17 -> 1.888`, `val_loss=2.022`, `97.59 MB` 1-step auto-warmed arena, `0` heap allocs/step under `@budget(max_heap_allocs: 0)`.
- Checkpoint: `312 KB` SHA-256 `BSPK` reload verified bit-exact via full-logits 64-bit FNV-1a checksum and character-identical 200-char generation.

### 2026-12-31 — N-D `cat2` / `var_cat2` & Pure-Blood ViT on MNIST
- Added N-D `cat2` / `var_cat2` (`src/ops/shape.blood`): AVX2 SIMD contiguous copy path, strided and stride-0 operands via an odometer, and a zero-copy slice VJP for the backward pass. Live PyTorch parity is `12/12` for `cat`; total `934/934` (`905 PASS / 29 EXP_DIFF / 0 FAIL`). Root exports are at `245` `pub fn`s; `api.golden` is at `659` fns.
- Added `examples/vit_mnist.blood`: a 2-block Pre-Norm Vision Transformer on MNIST with `7x7` patches giving `16 + [CLS]` tokens, `D=64`, `H=4`, `MLP=128`. It reuses the `mnist.blood` IDX loader and trains with `AdamW` + `clip_grad_norm(1.0)`.
- Verified ViT run: `97.31%` held-out accuracy (`9731/10000`) in `119.49 s` on 1 CPU thread (native, `--release`), `50.52 MB` 1-step auto-warmed arena, `0` heap allocs/step under `@budget(max_heap_allocs: 0)`. Saved a `284 KB` SHA-256 `BSPK` checkpoint; reload into a fresh `StoragePool` gives `exact=true`.

### 2026-12-31 — CI/CD Speedup: Fail-Fast Preflight, Caching, Path-Gated Formal Proofs & Parallel Sourcery/CI
- Added fail-fast `--fast` preflight to `scripts/verify_release.sh` (`5.42s` real locally: API golden, coverage sync, version/toolchain sync, hygiene, `blood check`/`lint`, debug `blood test`) while keeping full release verification unchanged.
- Updated `.github/workflows/ci.yml` with Blood/pip/npm caching, per-event concurrency groups (canceling stale PR runs without canceling `push`/`schedule`/`workflow_dispatch` on `main`), full-history checkout + path-gated Z3/Quint formal verification, and Python-patch-keyed `~/.cache/pip` caching for live PyTorch parity.
- Updated `scripts/ship_pr.sh` to run Sourcery and CI checks in parallel and tightened `AGENTS.md` guidance accordingly.

### 2026-12-31 — Arc 3 Gate 2: Pre-Norm TransformerBlock, `clip_grad_norm`, Paired `1T` Bench
- Added Pre-Norm `TransformerBlock` (`Norm -> Attn -> Add -> Norm -> MLP -> Add`) with `NormKind.LayerNorm` or `NormKind.RmsNorm`, configurable `mlp_hidden_dim`, `has_bias`, `eps`, exact `gelu` MLP, masked and unmasked `forward`/`eval`, and `sgd`/`adamw` + checkpoint helpers. Dropout and SwiGLU deferred.
- Added `clip_grad_norm` (global L2 over `GradStore`, `f64` accumulation, `eps=1e-6`) plus `adamw_clip_grad_norm` and `sgd_clip_grad_norm`. 16 new root exports take `lib.blood` to `243` `pub fn`s; `api.golden` is at `655`.
- Live PyTorch differential suite: `922` cases, `0 FAIL`.
- Paired same-run `1T` (`benchmarks/run_transformer_ops.py`, two runs): BloodSpark wins 6/10 matched ops (`masked_fill` `4.54x`, `gelu_tanh` `3.33x`, `rmsnorm` `1.60x–1.90x`, `gelu_exact` `1.42x`, `layernorm_64x64x128` `1.09x`) and trails on 4/10 (`layernorm_512x512` `0.81x`–`0.99x`, `embedding` `0.80x`–`0.93x`, `sdpa_composable` `0.74x`–`0.96x`, `tx_block_fwd_bwd_16x64x128` `0.60x`–`0.64x`).
- Open performance gap: `tx_block_fwd_bwd_16x64x128` is `22.26 ms` BloodSpark vs `13.41 ms` PyTorch `1T` (~`8.8 ms` gap). Not a win; tracked as an optimization target. The earlier `1.16x` claim was not reproduced and is withdrawn.

### 2026-12-31 — Arc 3 Gate 1: Batched GEMM, Composable Attention & `1T` Benchmark
- `matmul` now runs zero-copy batched `f32` `NT`/`TN`/`TT` GEMM for `out_batch_rank > 0`, removing the scalar transpose copies that 4D attention and 3D `Linear` backward paid on the batched path. `f64` batched inner-contiguous operands are zero-copy; `f64` transposed operands still materialize via `tensor_contiguous`. Contiguous `ND @ 2D` collapses into one 2D GEMM instead of a per-batch loop.
- Attention masks follow the `causal_mask`/`masked_fill` contract (`!= 0.0` = masked to `-inf`, `0.0` = kept), not PyTorch's additive float or inverted-Boolean `attn_mask`. `MultiHeadAttention` is pure attention with no normalization, matching `torch.nn.MultiheadAttention`; Pre-Norm belongs in `TransformerBlock`.
- Added composable `sdpa` / `sdpa_masked` (+ `var_` autograd variants) and `MultiHeadAttention` (`mha_init_*`, `mha_from_linears`, `mha_bind`, `mha_forward`/`mha_eval`, masked variants, optimizer and checkpoint hooks). 18 new root exports take `lib.blood` to `227` `pub fn`s; `api.golden` is at `623`.
- Live PyTorch parity: `diff_pytorch.py` runs `910` cases with `0 FAIL`. `sdpa` / `sdpa_causal` are checked fwd+bwd; `mha` / `mha_causal` forward only.
- Option A speedups: `simd_exp_neg_f32x8` now squares an in-register `expm1` instead of bitcasting per step; the batched GEMM hoists `packed_b` out of the batch loop; `sdpa` pre-scales `Q` once. `softmax_512` (`512x512 f32`, `1T`) went from `627.79 µs` to `243.26 µs`.
- `1T` benchmark `sdpa_composable_16x4x64x32` (`16x4x64x32 f32`): BloodSpark `753.97 µs` (from `1,014.53 µs`) vs PyTorch `1,051.12 µs` (`1.39x`) vs NumPy `2,042.61 µs`; max diff `7.7e-08`. Same-run PyTorch `1T` measured `549.05 µs`, so the row is still not a win over same-run PyTorch; the composable score matrix is the remaining open item.

### 2026-12-30 — `f32` `tanh`: Late Saturation & Layout-Independent Results
- `simd_tanh_f32x8` returned `1` for some inputs just below `9.011`, where `std.f32.tanh` is still below `1`, so `1 - y^2` in `vjp_tanh` became `0` too early. It now returns `±1` only where `std.f32.tanh` also rounds to `±1` (checked on every `f32` from `0` to `10.5`; the error stays at most `6 ulp`).
- Scalar tails and strided `f32` views now use the same kernel through `scalar_tanh_f32`, so one value gives the same bits in every layout. A transposed `256x128` view went from `196 µs` to `91 µs` (`1T`, Apple M1 Max, Blood `0.0.24`).
- Kept `simd_tanh_f32x8` `pub fn` (non-breaking; required by `tests/unit/ops/activation_tests.blood` and matches `simd_sigmoid_f32x8`).

### 2026-12-30 — Causal Masking (`triu`, `tril`, `causal_mask`, N-D `masked_fill` + VJP) & Softmax NaN Propagation Fix
- Exported `triu`, `tril` (`diagonal: i64`), `causal_mask_f32` / `causal_mask_f64` (`[1, 1, T, T]`), `masked_fill`, and `var_masked_fill` (masked-gradient VJP) from `lib.blood`; mask ops live in `src/ops/mask.blood` and `src/autograd/tape.blood`, registered in `tests/invariants/manifest.blood`.
- Fixed Pass-1 `row_max` in all 8 `softmax` / `log_softmax` kernels (`src/ops/activation.blood`): `if v > row_max` and `f32x8.max` / `f64x4.max` swallowed `NaN`. Added private NaN-propagating helpers; regression tests cover f32 `cols` 10/16, f64 `cols` 6/8, and axis-0 strided rows.
- Coverage: `torch.triu`, `torch.tril`, `causal_mask`, `Tensor.masked_fill` moved to `SHIPPED`; Subsystem 5 now `4 / 2 / 1 / 13`, global `31 / 51 / 10 / 90` (total `182`); resolved softmax `NaN` P0 row removed.

### 2026-12-30 — AVX2 SIMD `Embedding` (`N(0, 0.02)`), Scatter-Add VJP, Tape `idx_slab` & Live PyTorch Parity
- Implemented `Embedding` (`src/nn/embedding.blood`, `f32` + `f64`) with `N(0, 0.02)` initialization, `4×`-unrolled AVX2 SIMD contiguous row gather (plus strided weight fallback), and `2×`-unrolled AVX2 SIMD scatter-add VJP (`vjp_embedding`), preserving `@budget(max_heap_allocs: 0)` on warmed loops.
- Added a flat reusable `idx_slab: Vec<u64>` + `idx_used: u64` on `Tape` (`src/autograd/tape.blood`, reset in `O(1)` by `tape_reset`) and `OpKind.Embedding` dispatch so backward stores lookup indices with zero per-step heap allocations and keeps `StoragePool` float-only.
- Added `sgd_add_embedding`, `adamw_add_embedding` (`src/nn/optim.blood`), `checkpoint_add_embedding` / `checkpoint_get_embedding` (`src/io/checkpoint.blood`), exported all 10 root functions in `lib.blood` (`203` root `pub fn`s, `575` `api.golden` `pub fn`s), wired 32 `embedding` / `embedding_bwd` cases into `scripts/parity/{runner.blood,diff_pytorch.py}` (`862` total cases, `0` failures), and recorded `embedding_b64_t64_d128` in `benchmarks/README.md` (`134.58 µs` `1T`, `1.17×` faster than Day-1 PyTorch `1T` `157.07 µs` and `1.37×` faster than Day-1 NumPy `1T` `184.24 µs`).

### 2026-12-30 — Pure-FMA Rational Minimax `simd_erf_f32x8` (`gelu_exact_262k` `3.89×` Speedup, `#1` vs PyTorch `1T`)
- Replaced `simd_erf_f32x8`'s Abramowitz & Stegun `exp(-z^2)` call in `src/ops/activation.blood` with a branchless `(5, 5)` pure-FMA rational minimax `z * P(z^2) / Q(z^2)` on `[-4.0, 4.0]` (strictly positive coefficients, zero `exp` calls, max abs error `3.6e-7` on `erf` / `1.4e-6` on `gelu`).
- `gelu_exact_262k` (`512×512 f32`) dropped from `708.85 µs` → **`182.32 µs`** (**`3.89×` faster** than before, **`1.50×` faster than PyTorch `1T` `273.93 µs`**, **`14.15×` faster than PyTorch `16T` `2,579.62 µs`**, checksum diff `5.7e-08`), closing `U1.2.1` with zero upstream `UPR3` dependency.

### 2026-12-30 — AVX2 SIMD `GELU` (Exact `erf` + `tanh` Approx), VJPs, Live PyTorch Parity & `1T` Benchmarks
- Implemented pure-Blood high-precision `erf_f64` (Cody rational Chebyshev, `< 1e-15` max error), `simd_erf_f32x8` (Abramowitz & Stegun 7.1.26, `< 1.4e-7` error), and 8-wide AVX2 SIMD `tensor_gelu` + `tensor_gelu_tanh` (reusing `simd_tanh_f32x8`) in `src/ops/activation.blood`, preserving `@budget(max_heap_allocs: 0)` on warmed pools and exact continuous limits at `±Inf`.
- Added `OpKind.Gelu` / `OpKind.GeluTanh`, `var_gelu` / `var_gelu_tanh`, and fused backward VJPs `vjp_gelu` / `vjp_gelu_tanh` (`src/autograd/reduce_act.blood`, `src/autograd/tape.blood`) verified by 25-trial `pkg/verify` `f64` finite-difference `gradcheck` tests (`src/autograd/gradcheck_tests.blood`).
- Exported `gelu`, `gelu_tanh`, `var_gelu`, and `var_gelu_tanh` from `lib.blood` (`193` root `pub fn`s, `553` `api.golden` `pub fn`s), wired all 4 forward/backward ops into `scripts/parity/{runner.blood,diff_pytorch.py}` (`830` total live PyTorch parity cases, `0` unexpected failures), and recorded `1T` benchmarks in `benchmarks/README.md` (`gelu_tanh_262k` `198.24 µs` = `4.59×` faster than PyTorch `1T` `909.52 µs` and `3.06×` faster than PyTorch `16T` `606.32 µs`).

### 2026-12-30 — Pre-`1.0` README Warning & Basic User-Facing Docs
- Updated `README.md` with a prominent top-level pre-`1.0` / non-production warning banner, a `v0.1.2` vs. `v0.2` in-progress status snapshot, and a dedicated Documentation section.
- Added user-facing docs under `docs/`: `docs/README.md` (docs hub), `docs/getting-started.md` (`StoragePool`, `Tensor`, `Tape`/`GradStore`, capabilities, `BSPK` checkpoints, and PyTorch differences), and `docs/api-reference.md` (task-grouped `bloodspark.*` reference synced to `lib.blood`).
- Reconciled stale `v0.1.0` / 6-step gate / ADR-list metadata in `docs/roadmap.md` and `docs/handbook/README.md`.

### 2026-12-30 — `AdamW` Per-Param No-Decay Mask, Norm Optim/Checkpoint Helpers & Root `lib.blood` Exports
- Added per-parameter `decay_mask: Vec<bool>` and `adamw_add_param_no_decay` to `AdamW` (`src/nn/optim.blood`) so normalization scales, biases, and embeddings skip decoupled weight decay while preserving `@budget(max_heap_allocs: 0)`.
- Added `adamw_add_rmsnorm`, `adamw_add_layernorm` (auto-registering with `no_decay`), `sgd_add_rmsnorm`, `sgd_add_layernorm`, and `BSPK` checkpoint helpers `checkpoint_add_rmsnorm`, `checkpoint_get_rmsnorm`, `checkpoint_add_layernorm`, `checkpoint_get_layernorm` (`src/io/checkpoint.blood`).
- Exported all 21 new `RMSNorm`, `LayerNorm`, optimizer, and checkpoint functions on the flat root `bloodspark.*` API (`lib.blood`), registered them in `tests/invariants/manifest.blood`, added root-API and no-decay verification tests in `tests/api/public_surface_tests.blood`, refreshed `tests/invariants/api.golden` (`530 pub fns`), and synced `docs/COVERAGE.md` (`189` root `pub fn`s, `check_coverage.py` 3/3 green).

### 2026-12-30 — Fused AVX2 SIMD `LayerNorm` (Forward + VJP) & Lightweight 3-Input Tape Edge
- Added fused 2-pass L1-hot AVX2 SIMD `LayerNorm` forward (`f32x8` `4x`-unrolled Pass 1 + centered Pass 2, `f64x4`) with cold-path `f64` centered-variance guard (catastrophic cancellation & extreme finite `f32` overflow/underflow) and fused VJP (`vjp_layernorm`) computing `dx`, `dw`, and `db` simultaneously with zero intermediate tensors in `src/nn/norm.blood`.
- Added lightweight `+16B` `in2`/`has_in2`/`in2_rg` fields (without `saved2`) and `tape_push_ternary_scalar` / `.LayerNorm` dispatch in `src/autograd/tape.blood`.
- Added unit, large-mean cancellation, `f64` central finite-difference `gradcheck` (`x`, `weight`, `bias`), `@budget(max_heap_allocs: 0)`, extreme `f32`, and malformed-VJP error tests in `src/nn/norm_tests.blood`.
- Extended `benchmarks/blood/transformer_ops.blood`: `layernorm_64x64x128` hits `311.45 µs` (`1.16x` faster than same-run PyTorch `1T` `360.16 µs`, `7.38x` faster than NumPy `1T`); `layernorm_512x512` hits `117.13 µs` (`1.36x` faster than Day-1 PyTorch `1T` `159.17 µs`, `7.95x` faster than NumPy `1T`). Refreshed `tests/invariants/api.golden`.

### 2026-12-30 — Public PyTorch Coverage Matrix & Anti-Drift CI Gate
- Added [`docs/COVERAGE.md`](../COVERAGE.md), a verified PyTorch vs. BloodSpark surface ledger covering `182` surfaces across `10` subsystems (`26 SHIPPED`, `48 PARTIAL`, `18 NEEDED-V0.2`, `90 DEFERRED`), explicitly documenting missing PyTorch kwargs, semantic divergences (Bucket 2 Fix Queue), and `v0.2` critical-path primitives.
- Added [`scripts/check_coverage.py`](../../scripts/check_coverage.py) enforcing header version/count sync (`package.blood`, `lib.blood`, `api.golden`), 100% `lib.blood` API-cell coverage (`168` `pub fn`s), Top Summary Dashboard + Total row integrity (`0` mismatches), and `tests/invariants/manifest.blood` + `scripts/parity/diff_pytorch.py` live parity proof sync in `< 1s`.
- Wired `scripts/check_coverage.py` into `scripts/verify_release.sh` step `[5/7]` and `.github/workflows/ci.yml` (`PR Protocol & Governance`), reconciled `docs/roadmap.md` milestones with `v0.2` Transformers, added `blueprints` to the `[7/7]` public hygiene guard, and linked `docs/COVERAGE.md` / `scripts/check_coverage.py` from `README.md`, `docs/handbook/README.md`, and `docs/handbook/CHANGE_PLAYBOOK.md`.

### 2026-12-30 — Fused AVX2 SIMD `RMSNorm` (Forward + VJP)
- Added `src/nn/norm.blood` and `src/nn/norm_tests.blood` implementing 2-pass L1-resident AVX2 SIMD `RMSNorm` forward (`f32x8` / `f64x4`, `2x`-unrolled `fma`, `f64` variance accumulation) and fused 2-pass VJP (`vjp_rmsnorm`) computing `dx` and `dw` simultaneously with zero intermediate tensors, wired into `src/autograd/tape.blood` (`.RmsNorm`).
- Added `benchmarks/blood/transformer_ops.blood`; `1T` strict IEEE-754 benchmarks beat PyTorch `1T` on both shapes (`rmsnorm_64x64x128`: `459.35 µs` vs PyTorch `713.27 µs`, `1.55x`; `rmsnorm_512x512`: `125.72 µs` vs PyTorch `306.56 µs`, `2.44x`, max checksum diff `<= 8.7e-10`).
- Verified `f64` central finite-difference `gradcheck` on both `x` and `weight` (SIMD + scalar tail), `@budget(max_heap_allocs: 0)` steady-state forward + backward loop, typed error paths (`InvalidNormDim`, `InvalidNormEps`, `InvalidNormShape`), and refreshed `tests/invariants/api.golden` (`492 pub fns`).

### 2026-12-30 — Live PyTorch Backward Parity Harness (168 cases) & VJP `NaN`/Tie Fixes
- Extended `scripts/parity/diff_pytorch.py` and `scripts/parity/runner.blood` with live PyTorch `.backward()` parity across all 24 differentiable core ops (`168` backward cases using deterministic weighted-sum loss, bringing the CI parity gate to `736` total cases).
- Fixed 4 real VJP divergences vs. PyTorch (`12 FAIL -> 0 FAIL`): `vjp_abs` `sign(NaN) = 0.0` (`src/autograd/tape.blood`), `vjp_relu` `NaN` passthrough via `!(x <= 0.0)`, `vjp_max` `NaN` winner routing, and `vjp_max_axis` first-winner tie & `NaN` routing (`src/autograd/reduce_act.blood`).

### 2026-12-29 — SIMD `f32` `tanh` Kernel
- Added `simd_tanh_f32x8` (`src/ops/activation.blood`), an 8-wide rational kernel `x * P(x^2) / Q(x^2)`, and used it in `cpu_tanh_contig_f32`, which called the scalar `std.f32.tanh` for each element. Non-unit-stride views, scalar tails, and `f64` still use the `std` functions (unit-inner-stride rows route through `cpu_tanh_contig_f32`).
- `tanh` on `256x128` `f32` went from `222 µs` to `18 µs` (`1T`, Apple M1 Max, Blood `0.0.24`).
- The error is at most `6 ulp` against `std.f32.tanh` over all finite `f32` inputs. The kernel is odd, keeps `|y| <= 1` so that `1 - y^2` in `vjp_tanh` stays non-negative, and preserves `NaN`, `±inf`, and `±0.0`.
- Refreshed `tests/invariants/api.golden` (`485 pub fns`).

### 2026-12-29 — BloodSpark Sourcery Review Configuration & Governance CI Hardening
- Added `.sourcery.yaml` (verified v1 schema: `ignore` list for generated/auto-managed files, `rule_settings`, and `github` config) and `SOURCERY.md` encoding BloodSpark's domain review-rule packs (core/memory invariants, external `.Git` consumer hygiene, numerical/testing, formal spec sync, governance/packaging/Release-Please changelog, and benchmarks/scripts).
- Added `scripts/check_toolchain_sync.py` and wired it into `scripts/verify_release.sh` step `[6/7]` alongside `scripts/check_version_sync.py`; tightened step `[7/7]` private-path guard to catch any `/home/<user>/` or `/Users/<user>/` paths in tracked files without flagging generic doc placeholders like `/home/...`.
- Hardened `scripts/check_pr_protocol.py` with unit tests in `scripts/test_governance_checks.py`, expanded `.github/CODEOWNERS` to cover governance/release scripts and formal specs (`/scripts/check_pr_protocol.py`, `/scripts/check_toolchain_sync.py`, `/scripts/check_version_sync.py`, `/scripts/ship_pr.sh`, `/scripts/formal/`, `/formal/`), and added `PR Protocol & Governance` and `Formal Verification (Z3 + Quint)` jobs to `.github/workflows/ci.yml`.

### 2026-12-29 — Formal Verification Suite (`pkg/verify`, Z3, Quint), Generational Fixes & PR Protocol Gate
- Added 5 deterministic `pkg/verify` op-law property suites (500 trials, `f32`/`f64`, contiguous + transposed 2D views) in `tests/invariants/op_laws_tests.blood` covering `sigmoid`, `log_softmax`, `sub`, `div`, and `add_scalar`/`mul_scalar`.
- Added Z3 `BV64` SMT proofs in `scripts/formal/verify_layout_z3.py` proving 4/4 `src/core/layout.blood` safety theorems (`compute_numel_checked`, `layout_slice`, `layout_broadcast_to`, `layout_flat_index`) `UNSAT` across ranks `0..8` in `< 1s`.
- Added Quint state-machine models in `formal/storage_pool.qnt` and `formal/tape.qnt`; fixed both Quint-surfaced generational-safety bugs by adding `epoch: u64` guards to `StorageMark`/`pool_reset` (`src/core/storage.blood`) and `Tape`/`Var`/`GradStore` (`src/autograd/tape.blood`, `src/nn/losses.blood`) with permanent 4-step regression tests and [ADR 0005](../adr/0005-epoch-guarded-storage-marks-and-tape-vars.md).
- Added mechanical pre-ship PR protocol enforcement (`scripts/check_pr_protocol.py`), raised `SOURCERY_WAIT_SECS` to `300` with fail-closed triage in `scripts/ship_pr.sh`, and verified 7/7 release checks (`0` lint findings, `151/151` release tests).

### 2026-12-29 — Fused Huber/SmoothL1/L1 Losses, Core Allocator & Odometer Cleanup
- Fused `l1_loss`, `huber_loss`, `huber_loss_elementwise`, `smooth_l1_loss`, and `smooth_l1_loss_elementwise` into 1-pass AVX2 SIMD forward + VJP kernels on same-shape inputs (`src/nn/losses.blood`, `src/autograd/tape.blood`, reusing `TapeNode.scalar_f64` with broadcast fallback intact and NaN-propagating `select` clamps), and vectorized `abs_vjp_{f32,f64}`.
- Split `pool_alloc_fill_{f32,f64}` / `pool_alloc_from_{f32,f64}` into growth-delta `.reserve(end - existing)` + branch-free prefix-overwrite / tail-push loops (`src/core/storage.blood`), added non-zero starter capacities to `pool_new`, `tape_new`, `grad_store_new`, `sgd_new`, `adamw_new`, and `checkpoint_new`, replaced heap `Vec` dims in `decode_checkpoint` with stack `[u64; 8]`, simplified `tensor_contiguous` fast path to `return t`, and deduplicated all 12 single-tensor row odometers via stack `RowIter` (`src/core/layout.blood`).
- Refreshed `tests/invariants/api.golden` (`484 pub fns`) and verified 7/7 release checks (`0` lint findings, `144/144` release tests, `0/568` live PyTorch parity failures) plus same-session neural-shader benchmarks (`SkyNet` `0.94x` vs PT `1T` up from `0.79x`, `CloudNet` `1.08x` faster than PT `1T`, `TerrainNet` `0.79x` vs PT `1T`; all `<= 7.45e-08` 10-step lockstep parity).

### 2026-12-29 — Governance Arc 1: Auto-Merge, Version Sync & Automated Releases
- Added `scripts/ship_pr.sh` for owner-only auto-merge (`--auto --squash --delete-branch`), running the 7/7 local gate, event-driven Sourcery review triage, and required CI watching.
- Added `scripts/check_version_sync.py` as step `[6/7]` of `scripts/verify_release.sh` (shifting public repo hygiene to `[7/7]`) and enabled `strict: true` squash-only branch protection on `main`.
- Wired Release Please (`release-please-config.json`, Cargo `0.x` SemVer, `.github/workflows/release-nudge.yml`) and shipped the `v0.1.1` release.

### 2026-12-28 — Company Engineering Handbook Launch (`docs/handbook/`)
- Authored BloodSpark's public Engineering Handbook under `docs/handbook/`:
  - [`README.md`](./README.md) (master navigation index, directory/registry map, canonical command sheet)
  - [`ARCHITECTURE.md`](./ARCHITECTURE.md) (subsystem map, end-to-end dataflow, and 6 hard invariants)
  - [`CHANGE_PLAYBOOK.md`](./CHANGE_PLAYBOOK.md) (exhaustive "if you change X, update Y" decision & checklist matrix)
  - [`GOVERNANCE.md`](./GOVERNANCE.md) (issues, PR workflow, `main` branch protection, `CODEOWNERS`, Conventional Commits, ADRs, CI/CD, 6-step release gate)
  - [`ENGINEERING_LOG.md`](./ENGINEERING_LOG.md) (this append-only log)
- Wired navigation pointers into `README.md`, `CONTRIBUTING.md`, `AGENTS.md`, `.github/CODEOWNERS`, and `.github/pull_request_template.md`.
- Full-codebase verification audit across `core`, `ops`, `autograd`, `nn`, `io`, `tests`, `scripts`, `benchmarks`, `examples`, `.github/`, and `docs/adr/` confirmed `0` broken links and tightened details for `4x8` `f64` GEMM, `neural_shader_bench`, pure `encode_checkpoint`/`decode_checkpoint` rollback, `Linear` bias-free sentinel, zero-`StoragePool` autograd view signatures, and CLI flags (`--with-bench`, `--skip-hygiene`, `--report-only`, `--op`, `BLOOD_BIN`).

### 2026-12-28 — Tier 1 Engineering Governance Rollout
- Added deterministic public API golden snapshot gate (`scripts/check_api_golden.py` + `tests/invariants/api.golden`, tracking `476` `pub fn`s: `168` in `lib.blood` + `308` in `src/**/*.blood`) as step `[5/6]` of `scripts/verify_release.sh`.
- Seeded Architecture Decision Records `0001`–`0004` under `docs/adr/` covering the generational `StoragePool` arena, pure-Blood zero-FFI runtime & explicit capabilities, IEEE-754 `NaN` vs. strict typed errors, and flat root API manifest/golden enforcement.
- Added `.github/CODEOWNERS`, Conventional Commits PR title validation in `.github/workflows/ci.yml`, `.github/pull_request_template.md`, and `main` branch protection (`Verify (Blood 0.0.23)` + `Conventional Commits`, no direct pushes or force-pushes).

### 2026-12-28 — Codebase Reconsolidation & Test Organization
- Grouped `tests/` into focused subfolders (`api/`, `integration/`, `invariants/`, `language/`, `parity/`), deduplicated shared test helpers, and updated all `test_file` paths in `tests/invariants/manifest.blood`.
- Consolidated shared helpers across `src/{core,ops,autograd,nn,io}/`, removed dead code, standardized module headers/banners and `src/README.md`, and restored/tested `pool_dtype`, `pool_len`, `sgd_with_capacity`, and `adamw_with_capacity` on the root `bloodspark.*` API.
- Standardized `BLOOD_BIN` lookup across scripts and benchmarks and tightened the hygiene guard in `scripts/verify_release.sh`.

### 2026-12-28 — Live PyTorch 26-Op Parity Harness & IEEE-754 `NaN` Fixes
- Added `scripts/parity/diff_pytorch.py` + `scripts/parity/runner.blood`, differentially testing all 26 core ops in both `f32` (`atol=1e-5`) and `f64` (`atol=1e-12`) against live PyTorch on identical adversarial inputs.
- Fixed `relu`, `max`, and `max_axis` SIMD and strided kernels (`src/ops/activation.blood`, `src/ops/reduce.blood`) to propagate IEEE-754 `NaN` rather than silently dropping it, with dedicated regression tests.
- Documented 20 intentional strict error-contract divergences in `EXPECTED_DIFFS` (typed `EmptyReduction` on empty `mean`/`mean_axis` and `AxisOutOfBounds` on 0-D `axis=0` reductions).

### 2026-12-28 — `v0.1.0` Public Release
- Shipped first public release of BloodSpark on Blood `0.0.23` (`100%` pure Blood, zero Python/C/FFI runtime dependencies).
- Highlights: generational flat-slab `StoragePool` with `@budget(max_heap_allocs: 0)` training steps, strided N-D zero-copy views, `6x16` AVX2 FMA GEMM with L1 `B`-panel packing, reverse-mode `Tape`/`GradStore`, `Linear`/losses/`Sgd`/`AdamW`, and atomic SHA-256 `BSPK` v1 checkpoints.
- Verified `1T` 5-epoch MNIST (`784 -> 128 -> 10` ReLU MLP, AdamW): `97.26%` held-out accuracy in `5.21 s` (`1.04x` faster than NumPy `1T`, `1.32x` faster than PyTorch `1T`, `1.67x` faster than Rust `candle` `1T`).
