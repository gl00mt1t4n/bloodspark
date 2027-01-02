# BloodSpark Architecture & Invariants

BloodSpark is a pure-Blood (`0.0.23`) N-D tensor, reverse-mode autograd, neural network, and checkpointing library with zero Python, C, or FFI runtime dependencies.

---

## 1. Codebase Map

| Path | Namespace(s) | Responsibility |
| :--- | :--- | :--- |
| [`lib.blood`](../../lib.blood) | `bloodspark` | Flat root public API (zero-overhead forwarding `pub fn`s) |
| [`src/core/`](../../src/core/) | `bloodspark.{layout,storage,tensor,rng}` | Strided N-D `Layout`, generational `StoragePool` arena, `Tensor` views, deterministic `SeededRandom` |
| [`src/ops/`](../../src/ops/) | `bloodspark.ops.{elemwise,unary,reduce,activation,matmul,mask,sample,shape}` | Pure-Blood `std.simd` AVX2 compute kernels (`f32`/`f64`) plus general strided fallbacks |
| [`src/autograd/`](../../src/autograd/) | `bloodspark.autograd`, `bloodspark.autograd.{reduce_act,matmul_view}`, `bloodspark.gradcheck` | Pre-allocated Wengert `Tape`, `GradStore`, VJPs, and `f64` central finite-difference `gradcheck` |
| [`src/nn/`](../../src/nn/) | `bloodspark.{nn,losses,optim,norm,embedding,attention,sdpa,transformer}` | `Linear`, `LayerNorm`/`RMSNorm`, `Embedding`, `sdpa`/FlashAttention-2, `MultiHeadAttention`, `TransformerBlock`, losses, `Sgd` & `AdamW` |
| [`src/io/`](../../src/io/) | `bloodspark.io` | Atomic SHA-256 verified `BSPK` v1 binary checkpoints (`needs { std.sys.Fs }`) |
| [`tests/`](../../tests/) | `bloodspark.{api,integration,invariants,language,parity}.*` | Public API surface, end-to-end integration, manifest/law invariants, language feature tests, PyTorch/NumPy parity & property stress |
| [`examples/`](../../examples/) | `bloodspark_examples.*` | Standalone `regression.blood`, `mnist.blood`, `vit_mnist.blood`, and `tiny_gpt.blood` programs consuming only `bloodspark.*` |
| [`benchmarks/`](../../benchmarks/) | `bloodspark_bench.*`, `neural_shader_bench.*` + external harnesses | `1T` strict IEEE-754 micro-benchmarks (`Blood`, `C`, `Rust`, `candle`, `NumPy`, `PyTorch`), MNIST, and neural-shader MLPs |
| [`scripts/`](../../scripts/) | — | `verify_release.sh`, `check_api_golden.py`, and `parity/` (`diff_pytorch.py` + `runner.blood`) |

Module-level unit tests live under `tests/unit/<subsys>/*_tests.blood` mirroring `src/` (e.g., `tests/unit/ops/matmul_tests.blood`).

---

## 2. End-to-End Dataflow

```text
1. Arena Setup (persistent weights live below `mark`)
   StoragePool (flat f32_slab + f64_slab + generational StorageMeta entries)
     ├── Parameters (e.g., Linear.weight, Linear.bias via SeededRandom or std.sys.Random)
     ├── Optimizer state (Sgd velocity / AdamW m, v slabs)
     └── mark = pool_mark(pool)

2. Training Step (@budget(max_heap_allocs: 0) on warmed pool, tape, grads)
   tape_reset(mut tape)
     └── Bind params & inputs -> Var handles on Wengert Tape (O(leaves) weight-tying dedup)
           └── Forward ops (src/ops/* + src/nn/linear.blood + src/nn/losses.blood)
                 └── tape_backward_into(mut pool, tape, loss, mut grads) -> GradStore
                       └── sgd_step_tape / adamw_step_tape (in-place parameter update)
                             └── pool_reset(mut pool, mark)  // O(1) reclaim, epoch++

3. Persistence (opt-in capability boundary)
   encode_checkpoint / decode_checkpoint (pure; SHA-256 verified before allocation, pool_mark rollback on parse error)
   save_checkpoint / load_checkpoint (src/io/checkpoint.blood, needs { std.sys.Fs })
     └── Atomic write + SHA-256 verified BSPK v1 binary format
```

Key design notes:
- **`Tensor` is a lightweight handle:** `{ id: StorageId, dtype: DType, layout: Layout(shape, strides, offset) }`. Cloning or creating a view never copies slab bytes.
- **Dual execution paths in `src/ops/`:** Contiguous layouts dispatch to `std.simd` AVX2 kernels (`f32x8` / `f64x4`, `6x16` `f32` / `4x8` `f64` FMA GEMM with L1 `B`-panel packing and zero-copy `NN`/`NT`/`TN`/`TT` 2D dispatch); arbitrary strided/broadcast views execute general strided loops with identical numerical semantics.
- **Tape-free inference:** `linear_eval` and eager `bloodspark.*` ops run directly on `Tensor` values without touching `Tape` or `GradStore`.
- **`Linear` layout & bias-free sentinel:** `Linear` stores `weight` as `[in_features, out_features]` (direct `x @ w + b`). Bias-free layers (`has_bias: false`) use a `StorageId { index: 0, gen: 0 }` poison sentinel for `bias` with zero slab allocation.

---

## 3. Hard Engineering Invariants

These invariants are non-negotiable and mechanically checked by `blood check`, `blood lint`, `blood test`, and `./scripts/verify_release.sh`.

### 3.1 Zero-Allocation Hot Paths (`@budget(max_heap_allocs: 0)`)
- See [ADR 0001](../adr/0001-generational-storage-pool-arena.md).
- On a warmed `StoragePool`, `Tape`, and `GradStore` inside a `pool_mark` / `pool_reset` frame, forward ops, `tape_backward_into`, and `sgd_step_tape` / `adamw_step_tape` must perform **zero** heap allocations.
- `pool_reset` increments the pool's `epoch` so stale `StorageId` handles fail deterministically with `InvalidStorageId` instead of reading reused memory.
- The tape's side store (`Tape.extra_tensors`, written by `tape_push_extra_tensor`) holds the extra tensors SDPA needs for backward (`v` and the saved logsumexp `lse`). It is reused across steps like the node array and is rewound by `tape_reset`. See [ADR 0006](../adr/0006-sdpa-tape-side-store-and-logsumexp.md).

### 3.2 Zero-Copy Views
- `transpose`, `permute`, `slice`, `broadcast_to`, `view`, `unsqueeze`, `squeeze`, and `tensor_clone` must **never** allocate or copy slab storage; they only transform `Layout` metadata while sharing `StorageId`.
- Explicit materialization happens only via `contiguous` (or `reshape` when a non-contiguous tensor cannot be viewed in place).

### 3.3 Pure Blood, Explicit Capabilities & Typed Errors
- See [ADR 0002](../adr/0002-pure-blood-zero-ffi-runtime.md).
- Runtime code in `lib.blood` and `src/` is 100% pure Blood (zero C, Python, or FFI dependencies).
- Pure tensor math, views, and autograd must declare **no** host capabilities (`std.sys.Fs`, `std.sys.Stdio`, `std.sys.Random`).
- Only RNG/initialization APIs request `std.sys.Random` (replaceable via `provide { bloodspark.rng.SeededRandom(seed) }`), and only checkpoint I/O in `src/io/` requests `std.sys.Fs`.
- All error conditions propagate via typed `fails { ... }` error structs and `?`, with zero silent catch-all arms (`blood lint` must report `0` findings, including `lint[silent_catch]`).

### 3.4 External `.Git` Consumer Rule (`dbg_in_external` & `test_deps`)
- Downstream packages depend on BloodSpark via `.Git` (`caps: [.Fs, .Random]`).
- Blood skips `test_deps` (`verify`) for external dependencies and rejects `std.dbg` inside non-test library files (`dbg_in_external`).
- **Rule:** Never place `test` blocks using `verify` or any `std.dbg` calls inside `lib.blood` or `src/`. Place all unit/property tests under `tests/` (`tests/unit/<subsys>/*_tests.blood` for module unit tests).
- Enforced by `./scripts/verify_release.sh` step `[7/7]` (external consumer smoke): it builds a temporary package that depends on BloodSpark via `.Git`, so Blood compiles the library under the external-package rules above.

### 3.5 IEEE-754 `NaN` Propagation vs. Strict Typed Errors
- See [ADR 0003](../adr/0003-strict-typed-errors-over-silent-nan.md).
- Value operations (`exp`, `relu`, `max`, `max_axis`, etc.) propagate IEEE-754 `NaN` identically across scalar, SIMD, and strided paths to match PyTorch (`<= 1e-5` for `f32`, `<= 1e-12` for `f64`).
- Structural/domain errors fail with explicit typed errors instead of returning silent `NaN`:
  - Empty `mean`, `mean_axis`, `max`, `max_axis` fail with `bloodspark.ops.reduce.EmptyReduction`.
  - Reducing a 0-D tensor along `axis = 0` fails with `bloodspark.layout.AxisOutOfBounds`.
- Differentiable kernels must pass `f64` central finite-difference gradient checks (`src/autograd/gradcheck.blood`).

### 3.6 Flat Root API, Manifest & Golden Snapshot
- See [ADR 0004](../adr/0004-flat-root-api-and-manifest-enforcement.md).
- Every `pub fn` in `lib.blood` must be registered in [`tests/invariants/manifest.blood`](../../tests/invariants/manifest.blood) and called through `bloodspark.*` in its registered test file (enforced by [`tests/invariants/api_manifest_tests.blood`](../../tests/invariants/api_manifest_tests.blood)).
- Every `diff: true` manifest entry must have a matching `var_<name>` autograd export.
- Every `pub fn` across `lib.blood` and non-test `src/**/*.blood` is locked in [`tests/invariants/api.golden`](../../tests/invariants/api.golden) (enforced by [`scripts/check_api_golden.py`](../../scripts/check_api_golden.py)).
