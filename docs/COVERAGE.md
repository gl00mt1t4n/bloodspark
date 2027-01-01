# BloodSpark — PyTorch Surface & Coverage Ledger

> **Audited against:** BloodSpark `v0.2.0` (`Blood 0.0.23`) · `lib.blood` (`252` root `pub fn`s, `100%` registered in `tests/invariants/manifest.blood`) · `tests/invariants/api.golden` (`676` total `pub fn`s across `lib.blood` + `src/`) · `scripts/parity/diff_pytorch.py` (`934` live PyTorch differential cases, `0` unexpected failures). <!-- x-release-please-version -->
> **Purpose:** Zero-illusion bookkeeping of what BloodSpark actually implements vs. PyTorch (`torch.*`, `torch.nn.*`, `torch.optim.*`), down to exact missing arguments, dtype/rank limits, and autograd gaps.

---

## Status Definitions

| Status | Meaning |
| :--- | :--- |
| `SHIPPED` | Implemented, exported in `lib.blood`, verified against PyTorch/NumPy (`f32 <= 1e-5`, `f64 <= 1e-12`), and complete for BloodSpark's core contract (`f32`/`f64`, CPU, unsigned `u64` shapes/axes). |
| `PARTIAL` | Implemented and verified, but omits notable PyTorch parameters, overloads, return fields, or autograd wrappers (every omission is listed explicitly in `Missing vs. PyTorch / Target`). |
| `NEEDED-V0.2` | Not yet implemented; required on the `v0.2` critical path (ViT on MNIST, Tiny Character GPT, multi-core CPU, `safetensors`). Targeted for the `v0.2` Attention & Transformers milestone. |
| `DEFERRED` | Intentionally out of scope for `v0.2`; parked for `v0.3+` (see [`docs/roadmap.md`](./roadmap.md)). |

### Global Cross-Cutting Differences vs. PyTorch (Apply Across All Tables)

To avoid repeating the same boilerplate on every row, these architectural constraints apply uniformly across `v0.2.0`: <!-- x-release-please-version -->

1. **DTypes:** `DType.F32` and `DType.F64` only. No `f16`, `bf16`, `int64`, `int32`, `uint8`, `bool`, or complex tensors. No mixed-dtype auto-promotion (`a.dtype != b.dtype` fails with `DtypeMismatch`). Integer indices live in raw Blood slices (`[u64]`) or `Vec<u64>`.
2. **Device & Threads:** Single-threaded CPU only (`v0.2` adds the device/multi-core seam). No `device=` argument.
3. **Shapes & Axes:** Stack-inline `Layout` with `MAX_RANK = 8` (`RankOverflow` above 8D). All `axis`, `d0`/`d1`, `new_dims`, `order`, `start`/`len`/`step` parameters are unsigned `u64` — no negative axis indexing (`-1`) and no `-1` inferred dimension in `view`/`reshape`.
4. **Arena, Effects & In-Place Ops:** Callers pass `mut pool: StoragePool` (and `mut tape: Tape` for autograd). Pure math takes zero host capabilities; RNG/FS ops declare explicit `needs { std.sys.Random | std.sys.Fs }`. No `out=` kwargs and no in-place `*_` tensor ops (only optimizer updates mutate parameter slabs in place).
5. **Strict Error Contracts (`20` `EXPECTED_DIFFS` in `diff_pytorch.py`):** Empty `mean` / `mean_axis` returns typed `EmptyReduction` instead of silent `NaN`; 0-D scalar `axis=0` reductions and `softmax`/`log_softmax` return `AxisOutOfBounds` instead of succeeding.

---

## Top Summary Dashboard

| # | Subsystem | `SHIPPED` | `PARTIAL` | `NEEDED-V0.2` | `DEFERRED` | Total |
| :-: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | Tensors, Creation, Storage & Views | 11 | 15 | 0 | 9 | 35 |
| 2 | Elementwise, Unary & Scalar Math | 5 | 6 | 1 | 12 | 24 |
| 3 | Activations | 3 | 4 | 0 | 6 | 13 |
| 4 | Reductions & Linear Algebra | 2 | 8 | 0 | 11 | 21 |
| 5 | Indexing, Shape & Masking | 4 | 3 | 0 | 13 | 20 |
| 6 | Autograd Engine | 3 | 3 | 0 | 6 | 12 |
| 7 | `nn` Layers & Modules | 0 | 7 | 0 | 11 | 18 |
| 8 | `nn` Losses | 0 | 5 | 0 | 7 | 12 |
| 9 | `optim` Optimizers & Schedulers | 1 | 2 | 0 | 7 | 10 |
| 10 | I/O, Data, Random & Hardware/DTypes | 3 | 2 | 4 | 8 | 17 |
| | **Total** | **32** | **55** | **5** | **90** | **182** |

---

## Bucket 2 — Real Semantic Traps & Divergences Fix Queue

Unlike harmless optional PyTorch kwargs (`alpha=`, `amsgrad=`, `label_smoothing=`), these `PARTIAL` rows hide real behavioral or performance traps. These `PARTIAL` rows hide real behavioral or performance traps and are queued to be fixed opportunistically as `v0.2` touches adjacent modules:

| Priority | Surface | Trap / Divergence | Target Area |
| :---: | :--- | :--- | :--- |
| **P0** | `optim.AdamW` (`weight_decay`) | Single global `weight_decay` across all params — no per-param `decay_mask` for `LayerNorm`/`RMSNorm` gammas, biases, embeddings, or `[CLS]` tokens. | Transformer Block / ViT gate |
| **P1** | `F.cross_entropy` (`cross_entropy_indices`) | Secretly allocates `batch_size` floats on `pool.f64_slab` even for pure-`f32` models (`f64_cap` surprise under `@budget(max_heap_allocs: 0)`). | Tiny GPT / ViT gate |
| **P1** | `Tensor.clone` (`tensor_clone`) | Shallow descriptor copy sharing `StorageId` — misleading name vs. `torch.Tensor.clone()` deep copy. | Core API hardening |
| **P1** | `zeros_like` / `ones_like` / `full_like` | Always forces contiguous row-major strides instead of PyTorch's `preserve_format`. | Core API hardening |
| **P2** | `Tensor.view` / `Tensor.contiguous` | Eager `Tensor` only — missing `var_view` and `var_contiguous` on `Tape` (`var_reshape` works as workaround). | Autograd / Attention gate |

---

## `v0.2` Critical Path (Minimal Primitives for ViT on MNIST & Tiny Character GPT)

Everything required to train `examples/vit_mnist.blood` (`v0.2`) and `examples/tiny_gpt.blood` (`v0.2`) end-to-end in pure Blood with `@budget(max_heap_allocs: 0)` steps, plus ``v0.2`` scale & weight interop:

| Priority | Target | Primitive | Proposed Module & Root Exports (`lib.blood`) | Needed By |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `v0.2` | `LayerNorm` & `RMSNorm` (fwd + VJP) | `src/nn/norm.blood` -> `layer_norm_*`, `rms_norm_*` | ViT, Tiny GPT, `TransformerBlock` |
| 2 | `v0.2` | `gelu` (`tanh` & exact `erf`) + VJP | `src/ops/activation.blood` + `src/autograd/reduce_act.blood` -> `gelu`, `var_gelu` | ViT MLP, Tiny GPT MLP |
| 3 | `v0.2` | `Embedding` table + scatter-add VJP | `src/nn/embedding.blood` -> `embedding_init_*`, `embedding_bind`, `embedding_forward`, `embedding_eval` | Tiny GPT tokens + pos emb, ViT pos emb |
| 4 | `v0.2` | `triu`, `tril`, `causal_mask`, `masked_fill` + VJP | `src/ops/mask.blood` + `src/autograd/` -> `triu`, `tril`, `causal_mask`, `masked_fill`, `var_masked_fill` | Causal self-attention in Tiny GPT |
| 5 | `v0.2` | `cat` (concat along axis) + VJP | `src/ops/shape.blood` (or `src/ops/mask.blood`) -> `cat`, `var_cat` | ViT `[CLS]` token prepend *(skippable only if ViT uses global mean-pool over patches)* |
| 6 | `v0.2` | `MultiHeadAttention` (`Q/K/V/O` + SDPA) | `src/nn/attention.blood` -> `mha_init_*`, `mha_bind`, `mha_forward`, `mha_eval` | ViT, Tiny GPT |
| 7 | `v0.2` | Pre-Norm `TransformerBlock` | `src/nn/transformer.blood` -> `transformer_block_init_*`, `transformer_block_bind`, `transformer_block_forward` | ViT, Tiny GPT |
| 8 | `v0.2` | `clip_grad_norm` (in-place over `GradStore`) | `src/nn/optim.blood` -> `clip_grad_norm` | Transformer training stability (ViT + GPT) |
| 9 | `v0.2` | `pow_scalar` / `rsqrt` (or `sqrt` + `div`) & `topk` / sampling | `src/ops/unary.blood` (`rsqrt` optional helper), `examples/tiny_gpt.blood` or `src/ops/reduce.blood` (`topk`) | `LayerNorm`/`RMSNorm` speed + GPT temperature/top-k decoding |
| 10 | `v0.2` | `Storage` / `DType` / `Device` seam | `src/core/storage.blood` (internal backend trait/enum seam) | Multi-core CPU (`v0.2`) & future GPU |
| 11 | `v0.2` | Multi-core CPU backend dispatch | `src/ops/` backend dispatch via Blood task pools | Parallel GEMM / attention / large batches |
| 12 | `v0.2` | Native `safetensors` reader & writer | `src/io/safetensors.blood` -> `save_safetensors`, `load_safetensors` | HF / PyTorch weight interop *(note: transpose `Linear` `[in, out]` <-> `[out, in]`)* |

### What We Consciously Leave `PARTIAL` in `v0.2`

To avoid scope creep while keeping zero illusions, `v0.2` deliberately ships focused versions of these primitives and records the exact omissions:
- **`LayerNorm` / `RMSNorm`:** Last-axis normalization only (`normalized_shape = [D]`); no arbitrary trailing-tuple normalization, no `elementwise_affine=False` toggle unless needed.
- **`Embedding`:** Contiguous `[vocab_size, embed_dim]` table + `[u64]` indices + scatter-add VJP; no `padding_idx`, `max_norm`, `norm_type`, `scale_grad_by_freq`, or `sparse=True`.
- **`masked_fill` / `causal_mask`:** Float/u8 mask tensor or specialized upper-triangular causal mask; no general `bool` `Tensor` dtype yet.
- **`MultiHeadAttention`:** Pre-norm self-attention with optional causal mask; no `key_padding_mask`, `need_weights` return tuple, `dropout`, `add_bias_kv`, `add_zero_attn`, or cross-attention K/V cache (KV-cache parked as planned optimization, Flash CPU attention parked as planned optimization).
- **`Dropout`:** Omitted from `v0.2` MVP (ViT-MNIST & Tiny Character GPT converge cleanly with AdamW weight decay; tracked as `DEFERRED`).
- **`safetensors`:** `F32` and `F64` tensors first; `F16`/`BF16`/`I64` load/cast deferred until `DType` expands.

---

## Subsystem 1: Tensors, Creation, Storage & Views

| PyTorch Surface | Status | BloodSpark API / Module | Parity & Gradcheck | Missing vs. PyTorch / Target |
| :--- | :---: | :--- | :--- | :--- |
| `torch.zeros` | `SHIPPED` | `zeros_f32`, `zeros_f64` (`lib.blood` -> `src/core/tensor.blood`) | PublicUnit, `api_manifest` | Global cross-cutting only (`dtype`/`device`/`requires_grad` kwargs) |
| `torch.ones` | `SHIPPED` | `ones_f32`, `ones_f64` (`lib.blood` -> `src/core/tensor.blood`) | PublicUnit, `api_manifest` | Global cross-cutting only |
| `torch.full` | `SHIPPED` | `full_f32`, `full_f64` (`lib.blood` -> `src/core/tensor.blood`) | PublicUnit, `api_manifest` | Global cross-cutting only |
| `torch.tensor` / `from_numpy` | `SHIPPED` | `from_slice_f32`, `from_slice_f64` (`lib.blood` -> `src/core/tensor.blood`) | PublicUnit, integration | Flat slice + explicit `dims`; no nested array inference |
| `torch.zeros_like` | `PARTIAL` | `zeros_like` (`lib.blood` -> `src/core/tensor.blood`) | PublicUnit | Delegates to `tensor_full_like` which always forces contiguous row-major strides (not PyTorch `memory_format=torch.preserve_format`); omits `dtype=`, `layout=`, `device=`, `requires_grad=`, `memory_format=` |
| `torch.ones_like` | `PARTIAL` | `ones_like` (`lib.blood` -> `src/core/tensor.blood`) | PublicUnit | Delegates to `tensor_full_like` which always forces contiguous row-major strides (not `preserve_format`); omits `dtype=`, `layout=`, `device=`, `requires_grad=`, `memory_format=` |
| `torch.full_like` | `PARTIAL` | `full_like` (`lib.blood` -> `src/core/tensor.blood`) | PublicUnit | Always forces contiguous row-major strides (not `preserve_format`); takes `val: f64` (truncating to `f32` for `F32` tensors); omits `dtype=`, `layout=`, `device=`, `requires_grad=`, `memory_format=` |
| `torch.randn` | `PARTIAL` | `randn_f32`, `randn_f64` (`lib.blood` -> `src/core/tensor.blood`) | PublicUnit, integration | Needs `std.sys.Random`; zero-fills slab before overwrite; no `randn_like` |
| `torch.rand` | `PARTIAL` | `rand_f32`, `rand_f64` (`lib.blood` -> `src/core/tensor.blood`) | PublicUnit | Needs `std.sys.Random`; no `rand_like` |
| `torch.arange` | `PARTIAL` | `arange_f32`, `arange_f64` (`lib.blood` -> `src/core/tensor.blood`) | PublicUnit, Inf-guarded | Always requires all 3 args `(start, end, step)` (no 1-arg/2-arg overloads); float-only |
| `torch.eye` | `PARTIAL` | `eye_f32`, `eye_f64` (`lib.blood` -> `src/core/tensor.blood`) | PublicUnit | Square `n x n` only — missing rectangular `m` arg (`torch.eye(n, m)`) |
| `Tensor.item` | `SHIPPED` | `item_f32`, `item_f64` (`lib.blood` -> `src/core/tensor.blood`) | PublicUnit | Exact scalar extraction (`NonScalarTensor` if `numel != 1`) |
| `Tensor[i, j]` scalar read / buffer | `PARTIAL` | `get_f32`, `get_f64`, `data_f32`, `data_f64` (`lib.blood` -> `src/core/tensor.blood`) | PublicUnit | Read-only; `tensor_data_{f32,f64}` fails `NonContiguousView` when `!t.layout.contiguous`; `get_{f32,f64}` fails `RankOverflow` even when `coords.len() < l.rank`; no `set_item` / slice assignment |
| `Tensor.clone` | `PARTIAL` | `tensor_clone`, `layout_clone` (`lib.blood` -> `src/core/tensor.blood`) | PublicUnit | **Shallow descriptor copy** (shares `StorageId`), NOT a deep data copy like `torch.Tensor.clone()` |
| `Tensor.transpose` | `SHIPPED` | `transpose`, `var_transpose` (`lib.blood` -> `src/core/tensor.blood`, `src/autograd/matmul_view.blood`) | Gradcheck (`f64`), Z3 layout | Zero-copy; unsigned `d0, d1: u64` (no `.T` / `.mT` shorthand) |
| `Tensor.permute` | `SHIPPED` | `permute`, `var_permute` (`lib.blood` -> `src/core/tensor.blood`, `src/autograd/matmul_view.blood`) | Gradcheck (`f64`), PublicUnit | Zero-copy; unsigned `order: [u64]` |
| `Tensor.broadcast_to` / `expand` | `SHIPPED` | `broadcast_to`, `var_broadcast_to` (`lib.blood` -> `src/core/tensor.blood`, `src/autograd/matmul_view.blood`) | Gradcheck (`f64`), Z3 layout | Zero-copy (`stride=0`); no `-1` keep-dim sentinel |
| `Tensor.unsqueeze` | `SHIPPED` | `unsqueeze`, `var_unsqueeze` (`lib.blood` -> `src/core/tensor.blood`, `src/autograd/matmul_view.blood`) | Gradcheck (`f64`), PublicUnit | Zero-copy; unsigned `axis: u64` |
| `Tensor.squeeze` | `PARTIAL` | `squeeze`, `var_squeeze` (`lib.blood` -> `src/core/tensor.blood`, `src/autograd/matmul_view.blood`) | Gradcheck (`f64`), PublicUnit | Requires single explicit `axis: u64` and fails (`CannotSqueezeNonUnitDim`) if `dim != 1` — PyTorch `squeeze(dim)` is a no-op when `dim != 1` and `squeeze()` with no args drops all unit dims |
| `Tensor.view` | `PARTIAL` | `view` (`lib.blood` -> `src/core/tensor.blood`) | PyTorch `computeStride` parity | **No `var_view` on autograd `Tape`** (use `var_reshape`); no `-1` inferred dim |
| `Tensor.reshape` | `PARTIAL` | `reshape`, `var_reshape` (`lib.blood` -> `src/core/tensor.blood`, `src/autograd/matmul_view.blood`) | Gradcheck (`f64`), PublicUnit | No `-1` inferred dim (`new_dims: [u64]`) |
| `Tensor.contiguous` | `PARTIAL` | `contiguous` (`lib.blood` -> `src/core/tensor.blood`) | Benchmarked | **No `var_contiguous` on autograd `Tape`**; no `memory_format` arg |
| `Tensor.slice` (1-axis strided) | `PARTIAL` | `slice`, `var_slice` (`lib.blood` -> `src/core/tensor.blood`, `src/autograd/matmul_view.blood`) | Gradcheck (`f64`), Z3 layout | Single-axis `(axis, start, len, step)` only; no multi-axis Python slicing or negative step |
| `StoragePool` arena lifecycle | `SHIPPED` | `pool_new`, `pool_with_capacity`, `pool_mark`, `pool_reset`, `pool_reset_checked`, `pool_dtype`, `pool_len` (`lib.blood` -> `src/core/storage.blood`) | Quint (`formal/storage_pool.qnt`) | BloodSpark-native O(1) epoch-guarded arena (replaces PyTorch caching allocator) |
| `torch.empty` / `empty_like` | `PARTIAL` | Internal `pool_alloc_{f32,f64}` only (`src/core/storage.blood`) | Internal | Zero-filled (`Vec.resize` zero-init); blocked on upstream Blood issue (`Vec.resize_uninit`) for true uninit |
| `torch.linspace` / `logspace` | `DEFERRED` | — | — | Not implemented (`v0.3+`) |
| `torch.randint` / `randperm` | `DEFERRED` | — | — | No integer `Tensor` dtype (`v0.3+`) |
| `torch.normal` / `bernoulli` | `DEFERRED` | — | — | Only standard `N(0, 1)` `randn` and `U[0, 1)` `rand` exist |
| `Tensor.flatten` / `unflatten` | `DEFERRED` | — | — | Emulate via `reshape` / `var_reshape` |
| `Tensor.repeat` / `tile` | `DEFERRED` | — | — | Emulate via `broadcast_to` + `contiguous` |
| `Tensor.expand_as` | `DEFERRED` | — | — | Emulate via `broadcast_to(t, other.layout.shape)` |
| `Tensor.to` / `type` / `cast` | `DEFERRED` | — | — | No `f32 <-> f64` cast op or device transfer yet (`v0.2` seam first) |
| `Tensor.detach` (eager) | `SHIPPED` | `var_detach` (`lib.blood` -> `src/autograd/tape.blood`) | PublicUnit | Lives on `Var` (eager `Tensor` has no tape attachment by design) |
| `torch.isfinite` / `isnan` / `isinf` | `DEFERRED` | — | — | Blocked on `bool` tensor dtype (`v0.3+`) |
| `torch.allclose` / `isclose` / `equal` | `DEFERRED` | — | — | Test helpers only; no public tensor comparison ops (`v0.3+`) |

---

## Subsystem 2: Elementwise, Unary & Scalar Math

| PyTorch Surface | Status | BloodSpark API / Module | Parity & Gradcheck | Missing vs. PyTorch / Target |
| :--- | :---: | :--- | :--- | :--- |
| `torch.add` | `PARTIAL` | `add`, `var_add` (`lib.blood` -> `src/ops/elemwise.blood`, `src/autograd/tape.blood`) | Live PT fwd+bwd, `f64` gradcheck | Missing `alpha=` scalar multiplier kwarg (`a + alpha * b`)|
| `torch.sub` | `PARTIAL` | `sub`, `var_sub` (`lib.blood` -> `src/ops/elemwise.blood`, `src/autograd/tape.blood`) | Live PT fwd+bwd, `f64` gradcheck, 500-trial `pkg/verify` | Missing `alpha=` scalar multiplier kwarg |
| `torch.mul` | `SHIPPED` | `mul`, `var_mul` (`lib.blood` -> `src/ops/elemwise.blood`, `src/autograd/tape.blood`) | Live PT fwd+bwd, `f64` gradcheck | Full N-D broadcasting parity |
| `torch.div` | `PARTIAL` | `div`, `var_div` (`lib.blood` -> `src/ops/elemwise.blood`, `src/autograd/tape.blood`) | Live PT fwd+bwd, `f64` gradcheck, 500-trial `pkg/verify` | Missing `rounding_mode=` (`'trunc'`, `'floor'`) |
| `torch.neg` | `SHIPPED` | `neg`, `var_neg` (`lib.blood` -> `src/ops/unary.blood`, `src/autograd/tape.blood`) | Live PT fwd+bwd, `f64` gradcheck | Complete |
| `torch.abs` | `SHIPPED` | `abs`, `var_abs` (`lib.blood` -> `src/ops/unary.blood`, `src/autograd/tape.blood`) | Live PT fwd+bwd (`sign(NaN)=0.0`), `f64` gradcheck | Complete |
| `torch.sqrt` | `SHIPPED` | `sqrt`, `var_sqrt` (`lib.blood` -> `src/ops/unary.blood`, `src/autograd/tape.blood`) | Live PT fwd+bwd, `f64` gradcheck | Complete |
| `torch.exp` | `SHIPPED` | `exp`, `var_exp` (`lib.blood` -> `src/ops/unary.blood`, `src/autograd/tape.blood`) | Live PT fwd+bwd, `f64` gradcheck | Complete semantically; `f32` perf gap `513.7 µs` vs PT `93.6 µs` |
| `torch.log` | `PARTIAL` | `log`, `var_log` (`lib.blood` -> `src/ops/unary.blood`, `src/autograd/tape.blood`) | Live PT fwd+bwd, `f64` gradcheck | Natural `ln` only; missing `log2`, `log10`, `log1p`, `expm1` |
| Scalar add (`x + s`) | `PARTIAL` | `add_scalar_f32`, `add_scalar_f64`, `var_add_scalar_f32`, `var_add_scalar_f64` (`lib.blood` -> `src/ops/unary.blood`) | Live PT fwd+bwd, `f64` gradcheck, 500-trial `pkg/verify` | Dtype-split functions (`_f32`/`_f64`); no operator overloading |
| Scalar mul (`x * s`) | `PARTIAL` | `mul_scalar_f32`, `mul_scalar_f64`, `var_mul_scalar_f32`, `var_mul_scalar_f64` (`lib.blood` -> `src/ops/unary.blood`) | Live PT fwd+bwd, `f64` gradcheck, 500-trial `pkg/verify` | Dtype-split functions (`_f32`/`_f64`); no `div_scalar` (use `mul_scalar(1/s)`) |
| `torch.rsqrt` | `NEEDED-V0.2` | — (`src/ops/unary.blood` helper for `v0.2` `LayerNorm`/`RMSNorm`) | — | Fast `1 / sqrt(x + eps)` path for `LayerNorm` & `RMSNorm` (`v0.2`) |
| `torch.pow` / `square` | `DEFERRED` | — | — | Not implemented (only `mul(x, x)` for square; upstream Blood issue tracks scalar `powi`) |
| `torch.clamp` / `clip` | `DEFERRED` | — | — | Not implemented (internal `select` clamp exists inside `losses.blood` only) |
| `torch.sin` / `cos` | `DEFERRED` | — | — | Not implemented (needed later for `RotaryEmbedding` / sinusoidal PE) |
| `torch.erf` | `DEFERRED` | — | — | Exact `erf` helper will land internally for `gelu` (`v0.2`); standalone op deferred |
| `torch.sign` | `DEFERRED` | — | — | Not implemented as standalone op |
| `torch.floor` / `ceil` / `round` | `DEFERRED` | — | — | Not implemented |
| `torch.maximum` / `minimum` | `DEFERRED` | — | — | Elementwise two-tensor max/min not implemented |
| `torch.reciprocal` / scalar `rsub` / `rdiv` | `DEFERRED` | — | — | Emulate via `div(ones, x)` or `add_scalar(neg(x), s)` |
| `torch.nan_to_num` | `DEFERRED` | — | — | Not implemented (`v0.3+`) |
| `torch.eq` / `ne` / `lt` / `le` / `gt` / `ge` | `DEFERRED` | — | — | Blocked on `bool` tensor dtype (`v0.3+`) |
| `torch.lerp` / `addcmul` / `addcdiv` | `DEFERRED` | — | — | Not implemented |
| `torch.fmod` / `remainder` | `DEFERRED` | — | — | Not implemented |

---

## Subsystem 3: Activations

| PyTorch Surface | Status | BloodSpark API / Module | Parity & Gradcheck | Missing vs. PyTorch / Target |
| :--- | :---: | :--- | :--- | :--- |
| `F.relu` | `PARTIAL` | `relu`, `var_relu` (`lib.blood` -> `src/ops/activation.blood`, `src/autograd/reduce_act.blood`) | Live PT fwd+bwd (`NaN` passthrough), `f64` gradcheck | Missing `inplace=True` kwarg |
| `torch.sigmoid` / `F.sigmoid` | `SHIPPED` | `sigmoid`, `var_sigmoid` (`lib.blood` -> `src/ops/activation.blood`, `src/autograd/reduce_act.blood`) | Live PT fwd+bwd, `f64` gradcheck, 500-trial `pkg/verify` | Complete semantically (`cpu_sigmoid_contig_f64` is a pure scalar loop, `0` `f64x4` SIMD) |
| `torch.tanh` / `F.tanh` | `SHIPPED` | `tanh`, `var_tanh` (`lib.blood` -> `src/ops/activation.blood`, `src/autograd/reduce_act.blood`) | Live PT fwd+bwd, `f64` gradcheck | Complete (PR #19 `574ffcb` vectorized contiguous `f32` via `simd_tanh_f32x8` `<= 6 ULP`; strided/`f64` use libm `std.{f32,f64}.tanh`) |
| `F.silu` (Swish) | `PARTIAL` | `silu`, `var_silu` (`lib.blood` -> `src/ops/activation.blood`, `src/autograd/reduce_act.blood`) | Live PT fwd+bwd, `f64` gradcheck | Missing `inplace=True` kwarg (`cpu_silu_contig_f64` is a pure scalar loop, `0` `f64x4` SIMD) |
| `F.softmax` | `PARTIAL` | `softmax`, `var_softmax` (`lib.blood` -> `src/ops/activation.blood`, `src/autograd/reduce_act.blood`) | Live PT fwd+bwd, `f64` gradcheck, `NaN` row propagation (`activation_tests.blood`) | Missing `dtype=` kwarg & negative `dim`; 0-D `axis=0` fails `AxisOutOfBounds` |
| `F.log_softmax` | `PARTIAL` | `log_softmax`, `var_log_softmax` (`lib.blood` -> `src/ops/activation.blood`, `src/autograd/reduce_act.blood`) | Live PT fwd+bwd, `f64` gradcheck, 500-trial `pkg/verify`, `NaN` row propagation (`activation_tests.blood`) | Missing `dtype=` kwarg & negative `dim`; 0-D `axis=0` fails `AxisOutOfBounds` |
| `F.gelu` (`approximate='none'` / `'tanh'`) | `SHIPPED` | `gelu`, `gelu_tanh`, `var_gelu`, `var_gelu_tanh` (`lib.blood` -> `src/ops/activation.blood`, `src/autograd/reduce_act.blood`) | Live PT fwd+bwd, `f64` gradcheck, `0`-alloc budget | Exact `erf` (`gelu`) and `tanh` approx (`gelu_tanh`); continuous limits at `±Inf` |
| `F.leaky_relu` | `DEFERRED` | — | — | Not implemented (`v0.3+`) |
| `F.elu` / `F.celu` / `F.selu` | `DEFERRED` | — | — | Not implemented |
| `F.softplus` | `DEFERRED` | — | — | Not implemented |
| `F.mish` | `DEFERRED` | — | — | Not implemented |
| `F.hardtanh` / `F.relu6` / `F.hardswish` | `DEFERRED` | — | — | Not implemented |
| `F.glu` / SwiGLU | `DEFERRED` | — | — | Composable from `slice` + `silu` + `mul`; fused op deferred |

---

## Subsystem 4: Reductions & Linear Algebra

| PyTorch Surface | Status | BloodSpark API / Module | Parity & Gradcheck | Missing vs. PyTorch / Target |
| :--- | :---: | :--- | :--- | :--- |
| `torch.sum` (all elements) | `PARTIAL` | `sum`, `var_sum` (`lib.blood` -> `src/ops/reduce.blood`, `src/autograd/tape.blood`) | Live PT fwd+bwd, `f64` gradcheck | Missing `dtype=` accumulator promotion |
| `torch.sum(x, dim, keepdim)` | `PARTIAL` | `sum_axis`, `var_sum_axis` (`lib.blood` -> `src/ops/reduce.blood`, `src/autograd/reduce_act.blood`) | Live PT fwd+bwd, `f64` gradcheck | Single `axis: u64` only (no tuple of dims `dim=(0, 2)`); no `dtype=`; 0-D `axis=0` fails `AxisOutOfBounds` |
| `torch.mean` (all elements) | `PARTIAL` | `mean`, `var_mean` (`lib.blood` -> `src/ops/reduce.blood`, `src/autograd/reduce_act.blood`) | Live PT fwd+bwd, `f64` gradcheck | Empty tensor fails `EmptyReduction` (PyTorch returns `NaN`); no `dtype=` |
| `torch.mean(x, dim, keepdim)` | `PARTIAL` | `mean_axis`, `var_mean_axis` (`lib.blood` -> `src/ops/reduce.blood`, `src/autograd/reduce_act.blood`) | Live PT fwd+bwd, `f64` gradcheck | Single `axis: u64` only (no tuple of dims); empty dim fails `EmptyReduction`; no `dtype=` |
| `torch.max` (all elements) | `PARTIAL` | `max`, `var_max` (`lib.blood` -> `src/ops/reduce.blood`, `src/autograd/reduce_act.blood`) | Live PT fwd+bwd (`NaN` winner parity), `f64` gradcheck | 1-arg reduction overload only (2-tensor elementwise `torch.max(a, b)` overload missing); empty tensor fails `EmptyReduction` |
| `torch.max(x, dim, keepdim)` | `PARTIAL` | `max_axis`, `var_max_axis` (`lib.blood` -> `src/ops/reduce.blood`, `src/autograd/reduce_act.blood`) | Live PT fwd+bwd (first-winner tie & `NaN` parity), `f64` gradcheck | **Returns values `Tensor` only** (not `(values, indices)` namedtuple like PyTorch); single `axis: u64` |
| `torch.argmax` (flat & axis) | `PARTIAL` | `argmax`, `argmax_axis`, `argmax_axis_into` (`lib.blood` -> `src/ops/reduce.blood`) | Live PT fwd parity (`u64` / `Vec<u64>`) | Returns `u64` / `Vec<u64>` (not integer `Tensor`); missing `keepdim=True`|
| `torch.matmul` (1D/2D/batched N-D) | `SHIPPED` | `matmul`, `var_matmul` (`lib.blood` -> `src/ops/matmul.blood`, `src/autograd/matmul_view.blood`) | Live PT fwd+bwd, `f64` gradcheck, BLIS `6x16` `f32` / `4x8` `f64`, zero-copy batched `f32` `NT`/`TN`/`TT` GEMM (`out_batch_rank > 0`), `f64` batched inner-contiguous zero-copy (`f64` transposed operands still materialize via `tensor_contiguous`), contiguous `ND @ 2D` collapse | Full 1D·1D, 1D·ND, ND·1D, 2D, batched N-D broadcast parity|
| `torch.dot` / `mv` / `mm` / `bmm` | `SHIPPED` | Subsumed by `matmul` / `var_matmul` (`src/ops/matmul.blood`) | Live PT fwd+bwd | No separate rank-restricted `mm`/`bmm`/`dot` wrappers (unified in `matmul`) |
| `torch.min` / `argmin` | `DEFERRED` | — | — | Not implemented (emulable via `-max(-x)`) |
| `torch.prod` / `cumsum` / `cumprod` | `DEFERRED` | — | — | Not implemented |
| `torch.var` / `std` | `DEFERRED` | — | — | Internal variance computed inside `LayerNorm` (`v0.2`); standalone `var`/`std` (`correction=`) deferred |
| `torch.logsumexp` | `DEFERRED` | — | — | Internal to `log_softmax` / `cross_entropy_indices`; standalone op deferred |
| `torch.topk` / `sort` / `argsort` | `DEFERRED` | — | — | Scalar/host top-k sampling helper sufficient for `tiny_gpt.blood` (`v0.2`); tensor `topk`/`sort` deferred |
| `torch.linalg.norm` / `vector_norm` | `DEFERRED` | — | — | `clip_grad_norm` (`v0.2`/`v0.2`) computes global L2 norm; general `ord` norms deferred |
| `torch.einsum` | `DEFERRED` | — | — | Parked for `v0.3+` ([`docs/roadmap.md`](./roadmap.md)) |
| `torch.addmm` / `baddbmm` | `DEFERRED` | — | — | Fused `Linear` GEMM+bias epilogue tracked as planned optimization |
| `torch.linalg.inv` / `solve` / `svd` / `qr` / `cholesky` | `DEFERRED` | — | — | Dense matrix decompositions out of scope for `v0.2` |
| `torch.all` / `any` | `DEFERRED` | — | — | Blocked on `bool` tensor dtype |
| `torch.multinomial` / categorical sampling | `PARTIAL` | `sample_logits`, `sample_greedy` (`lib.blood` -> `src/ops/sample.blood`) | Unit tests (`tests/unit/ops/sample_tests.blood`), `public_surface_tests.blood` | 1D `f32`/`f64` logit categorical sampler (`temperature`, `top_k`, `needs { std.sys.Random }`) + pure zero-effect `sample_greedy`; general batched `multinomial` tensor op deferred |
| `torch.outer` / `tensordot` / `kron` | `DEFERRED` | — | — | Not implemented (`v0.3+`) |

---

## Subsystem 5: Indexing, Shape & Masking

| PyTorch Surface | Status | BloodSpark API / Module | Parity & Gradcheck | Missing vs. PyTorch / Target |
| :--- | :---: | :--- | :--- | :--- |
| `Tensor.narrow` / single-axis slice | `PARTIAL` | `slice`, `var_slice` (`lib.blood` -> `src/core/tensor.blood`, `src/autograd/matmul_view.blood`) | Gradcheck (`f64`), Z3 layout | Single-axis `(axis, start, len, step)` only; no negative `start`/`step` or multi-axis indexing |
| `torch.triu` | `SHIPPED` | `triu` (`lib.blood` -> `src/ops/mask.blood`) | Live PT parity (`10/10`), unit tests (`tests/unit/ops/mask_tests.blood`) | Typed `InvalidTriangularRank` on rank < 2; `diagonal` is `i64` |
| `torch.tril` | `SHIPPED` | `tril` (`lib.blood` -> `src/ops/mask.blood`) | Live PT parity (`10/10`), unit tests (`tests/unit/ops/mask_tests.blood`) | Typed `InvalidTriangularRank` on rank < 2; `diagonal` is `i64` |
| `causal_mask` (attention mask helper) | `SHIPPED` | `causal_mask_f32`, `causal_mask_f64` (`lib.blood` -> `src/ops/mask.blood`) | Unit tests (`tests/unit/ops/mask_tests.blood`), `public_surface_tests.blood`, `1T` bench | Prebuilt `[1, 1, T, T]` `f32`/`f64` `0.0/1.0` upper-triangular mask |
| `Tensor.masked_fill` | `SHIPPED` | `masked_fill`, `var_masked_fill` (`lib.blood` -> `src/ops/mask.blood`, `src/autograd/tape.blood`) | Live PT fwd+bwd (`10/10`), `f64` gradcheck, `0`-alloc `@budget` | N-D broadcast `f32`/`f64` mask (`m != 0.0`, matching `x.dtype`); `f64` scalar `value`; native `bool` dtype deferred to Arc 5 |
| `torch.cat` | `PARTIAL` | `cat2`, `var_cat2` (`lib.blood` -> `src/ops/shape.blood`, `src/autograd/tape.blood`) | Live PT fwd+bwd, `f64` gradcheck, `0`-alloc `@budget` | 2-operand `cat2` along axis (including stride-0 broadcast views); variadic `N`-tensor `cat` deferred |
| `torch.index_select` / row gather (Embedding) | `PARTIAL` | `embedding_eval`, `embedding_forward` (`lib.blood` -> `src/nn/embedding.blood`) | `diff_pytorch.py` (`embedding` + `embedding_bwd`, 32 cases), `f64` gradcheck, `0`-alloc | Specialized axis-0 row lookup + scatter-add VJP for `[V, D]` embedding tables (`[u64]` indices); general N-D `index_select(dim=...)` deferred |
| `torch.stack` | `DEFERRED` | — | — | Composable from `unsqueeze` + `cat`; standalone op deferred |
| `torch.split` / `torch.chunk` / `torch.unbind` | `DEFERRED` | — | — | Emulable via `slice` / `var_slice` (e.g. splitting fused QKV); convenience wrappers deferred |
| `torch.gather` (general N-D) | `DEFERRED` | — | — | Specialized gather exists inside `cross_entropy_indices`; general N-D `gather` deferred |
| `torch.scatter` / `scatter_add` (general N-D) | `DEFERRED` | — | — | Specialized row scatter-add will live in `Embedding` VJP (`v0.2`); general N-D deferred |
| `torch.where` | `DEFERRED` | — | — | Blocked on `bool` tensor dtype (`v0.3+`) |
| `torch.nonzero` / boolean mask indexing (`x[mask]`) | `DEFERRED` | — | — | Dynamic output shape + `bool` dtype (`v0.3+`) |
| `F.pad` | `DEFERRED` | — | — | Needed for `Conv2d` (`v0.3+` / `N1`) |
| `torch.roll` / `torch.flip` | `DEFERRED` | — | — | Not implemented |
| `torch.diag` / `torch.diagonal` | `DEFERRED` | — | — | Not implemented |
| `torch.movedim` / `torch.swapaxes` | `DEFERRED` | — | — | Emulable via `permute` / `transpose` |
| `F.unfold` / `Tensor.unfold` | `DEFERRED` | — | — | ViT-MNIST patch extraction uses `reshape -> permute -> reshape`; general `unfold` deferred (`v0.3` `Conv2d`) |
| `F.one_hot` | `DEFERRED` | — | — | Internal to `cross_entropy_indices`; standalone op deferred |
| `torch.repeat_interleave` | `DEFERRED` | — | — | Needed later for `v0.3` GQA/MQA |

---

## Subsystem 6: Autograd Engine

| PyTorch Surface | Status | BloodSpark API / Module | Parity & Gradcheck | Missing vs. PyTorch / Target |
| :--- | :---: | :--- | :--- | :--- |
| Reverse-mode `Tape` & leaf registration | `SHIPPED` | `tape_new`, `tape_with_capacity`, `tape_reset`, `tape_len`, `tape_param`, `tape_const`, `var_clone` (`lib.blood` -> `src/autograd/tape.blood`) | Quint (`formal/tape.qnt`), `O(leaves)` weight-tying dedup | Epoch-guarded `Var` & `GradStore`; zero-alloc once warmed |
| `Tensor.detach` | `SHIPPED` | `var_detach` (`lib.blood` -> `src/autograd/tape.blood`) | PublicUnit | Zero-copy detached `Var` (`requires_grad: false`) |
| `Tensor.backward` | `PARTIAL` | `tape_backward`, `tape_backward_into` (`lib.blood` -> `src/autograd/tape.blood`) | Live PT bwd parity (`168` cases), `0`-alloc `tape_backward_into` | **Scalar loss only** (`NonScalarBackward` if `numel != 1`, no `gradient=` VJP seed arg); no `retain_graph` / `create_graph` / `inputs=` |
| `Tensor.grad` lookup | `PARTIAL` | `grad_store_new`, `grad_store_with_capacity`, `grad_has`, `grad_of` (`lib.blood` -> `src/autograd/tape.blood`) | PublicUnit, Quint epoch guard | External `GradStore` (not mutated onto `Tensor`); no persistent grad accumulation across multiple `.backward()` calls without explicit user loop |
| `torch.autograd.gradcheck` | `PARTIAL` | `gradcheck_default_config`, `gradcheck_fn_f64` (`lib.blood` -> `src/autograd/gradcheck.blood`) | Exhaustive `f64` central finite-diff across all ops | Single-input closure `f(pool, tape, Var) -> Var` at root (`gradcheck_binary_f64` is internal); no `check_grad_dtypes`, `fast_mode`, or `gradgradcheck` |
| Op-to-Autograd Symmetry | `SHIPPED` | All `33` `diff: true` ops in `tests/invariants/manifest.blood` have `var_<op>` | Enforced mechanically by `api_manifest_tests.blood` | Exception: `view` and `contiguous` have no `var_view` / `var_contiguous` (use `var_reshape`) |
| `torch.no_grad()` / `inference_mode()` | `DEFERRED` | — | — | Achieved structurally by calling eager `bloodspark.*` / `*_eval` without a `Tape` (no context-manager guard needed) |
| `torch.autograd.grad` (functional VJP) | `DEFERRED` | — | — | Not implemented (`tape_backward_into` populates all live tape nodes) |
| Higher-order gradients (`create_graph=True`) | `DEFERRED` | — | — | First-order reverse-mode only (no double-backward / Hessian-vector products) |
| Custom `autograd.Function` extension | `DEFERRED` | — | — | `OpKind` is a closed enum in `src/autograd/tape.blood` (user-defined VJPs deferred) |
| Gradient hooks (`register_hook`) | `DEFERRED` | — | — | Not implemented |
| Activation / gradient checkpointing | `DEFERRED` | — | — | `torch.utils.checkpoint` rematerialization not implemented (`v0.3+`) |

---

## Subsystem 7: `nn` Layers & Modules

| PyTorch Surface | Status | BloodSpark API / Module | Parity & Gradcheck | Missing vs. PyTorch / Target |
| :--- | :---: | :--- | :--- | :--- |
| `nn.Linear` | `PARTIAL` | `linear_init_f32`, `linear_init_f64`, `linear_init_no_bias_f32`, `linear_init_no_bias_f64`, `linear_from_tensors`, `linear_from_weight`, `linear_bind`, `linear_forward`, `linear_eval` (`lib.blood` -> `src/nn/linear.blood`) | Kaiming Uniform parity, MNIST + neural shaders lockstep `<= 7.45e-08` | **Weight shape is `[in_features, out_features]`** (transposed vs. PyTorch `[out_features, in_features]` for zero-transpose forward `x @ w + b`); no fused GEMM+bias epilogue |
| `nn.LayerNorm` | `PARTIAL` | `layernorm_init_f32`, `layernorm_init_f64`, `layernorm_from_params`, `layernorm_bind`, `layernorm_forward`, `layernorm_eval` (`lib.blood` -> `src/nn/norm.blood`) | `f64` gradcheck (`x`/`w`/`b`), `0`-alloc, `1T` bench | Fused 2-pass AVX2 SIMD forward + VJP exported in `lib.blood`; missing `elementwise_affine=False` constructor and multi-dim `normalized_shape` |
| `nn.RMSNorm` | `PARTIAL` | `rmsnorm_init_f32`, `rmsnorm_init_f64`, `rmsnorm_from_weight`, `rmsnorm_bind`, `rmsnorm_forward`, `rmsnorm_eval` (`lib.blood` -> `src/nn/norm.blood`) | `f64` gradcheck (`x`/`w`), `0`-alloc, `1T` bench | Fused 2-pass AVX2 SIMD forward + VJP exported in `lib.blood`; missing `elementwise_affine=False` constructor and multi-dim `normalized_shape` |
| `nn.Embedding` | `PARTIAL` | `embedding_init_f32`, `embedding_init_f64`, `embedding_from_weight`, `embedding_bind`, `embedding_eval`, `embedding_forward` (`lib.blood` -> `src/nn/embedding.blood`) | `diff_pytorch.py` (`embedding` + `embedding_bwd`, 32 cases), `f64` gradcheck, `0`-alloc, `1T` bench | Defaults to `N(0, 0.02)` init (GPT-2/ViT scale); omits `padding_idx`, `max_norm`/`norm_type`, `scale_grad_by_freq`, and `sparse=True` |
| `nn.MultiheadAttention` / `F.scaled_dot_product_attention` | `PARTIAL` | `sdpa`, `sdpa_masked`, `sdpa_with_backend`, `sdpa_masked_with_backend`, `var_sdpa`, `var_sdpa_masked`, `var_sdpa_with_backend`, `var_sdpa_masked_with_backend`, `mha_init_f32`, `mha_init_f64`, `mha_init_no_bias_f32`, `mha_init_no_bias_f64`, `mha_from_linears`, `mha_with_backend`, `mha_bind`, `mha_forward`, `mha_forward_masked`, `mha_eval`, `mha_eval_masked`, `sgd_add_mha`, `adamw_add_mha`, `checkpoint_add_mha`, `checkpoint_get_mha` (`lib.blood` -> `src/nn/sdpa.blood`, `src/nn/attention.blood`, `src/nn/optim.blood`, `src/io/checkpoint.blood`) | Live PT fwd+bwd (`sdpa`, `sdpa_causal`), live PT fwd (`mha`, `mha_causal`) | Masks follow BloodSpark's `causal_mask`/`masked_fill` contract (`!= 0.0` = masked to `-inf`, `0.0` = kept). Documented differences from PyTorch `F.scaled_dot_product_attention`: additive float `attn_mask` and inverted `True`-means-attend Boolean masks are not accepted. `MultiHeadAttention` is pure attention with no normalization (matches `torch.nn.MultiheadAttention`; Pre-Norm belongs in `TransformerBlock`). No `key_padding_mask`, `need_weights` tuple, `dropout`, `add_bias_kv`, `add_zero_attn`, or cross-attention; tiled Flash CPU parked |
| `nn.TransformerEncoderLayer` / `TransformerBlock` | `PARTIAL` | `transformer_block_init_f32`, `transformer_block_init_f64`, `transformer_block_from_parts_ln`, `transformer_block_from_parts_rms`, `transformer_block_bind`, `transformer_block_forward`, `transformer_block_forward_masked`, `transformer_block_eval`, `transformer_block_eval_masked`, `sgd_add_transformer_block`, `adamw_add_transformer_block`, `checkpoint_add_transformer_block`, `checkpoint_get_transformer_block` (`lib.blood` -> `src/nn/transformer.blood`) | `f64` gradcheck (LayerNorm & RMSNorm), eval/forward agreement, checkpoint round-trip, `0`-alloc steady-state step, `1T` bench (`tx_block_fwd_bwd_16x64x128`) | Pre-Norm `Norm -> Attn -> Add -> Norm -> MLP -> Add` with `NormKind` LayerNorm or RMSNorm, configurable `mlp_hidden_dim`, `has_bias`, `eps`, exact `gelu` MLP. Dropout and SwiGLU deferred; no decoder cross-attention |
| `nn.Conv2d` / `nn.Conv1d` | `DEFERRED` | — | — | Parked for `v0.3` (`N1`: Conv2d, Pooling & CIFAR-10 CNN) |
| `nn.MaxPool2d` / `nn.AvgPool2d` / `AdaptiveAvgPool2d` | `DEFERRED` | — | — | Parked for `v0.3` (`N1`) |
| `nn.BatchNorm1d` / `nn.BatchNorm2d` | `DEFERRED` | — | — | Needs running mean/var + train/eval mode (`v0.3` / `N1`) |
| `nn.GroupNorm` | `DEFERRED` | — | — | Deferred (`v0.3+`) |
| `nn.Dropout` | `DEFERRED` | — | — | Needs train/eval mode + RNG mask (`v0.3+`) |
| `RotaryEmbedding` (RoPE) | `DEFERRED` | — | — | Needs differentiable `sin`/`cos` (`v0.3+`; `v0.2` Tiny GPT uses learned positional `Embedding`) |
| `nn.RNN` / `nn.LSTM` / `nn.GRU` | `DEFERRED` | — | — | Deferred |
| `nn.Module` / `nn.Sequential` / `nn.ModuleList` | `DEFERRED` | — | — | Blood uses explicit structs + functions (no dynamic OOP module tree) |
| `nn.init.*` (`xavier_*`, `kaiming_normal_`, `trunc_normal_`) | `DEFERRED` | — | — | Only Kaiming Uniform inside `linear_init_*` today; general init helpers deferred |
| `nn.Flatten` / `nn.Identity` | `DEFERRED` | — | — | Trivial via `var_reshape` / identity |
| `nn.Parameter` / `ParameterList` | `DEFERRED` | — | — | Parameters are plain `Tensor`s registered via `tape_param` / `*_add_param` |
| `F.linear` | `PARTIAL` | `linear_from_tensors`, `linear_from_weight`, `linear_forward`, `linear_eval` (`lib.blood` -> `src/nn/linear.blood`) | Kaiming/MNIST/neural-shader parity | Via `Linear` struct wrapper rather than stateless `(x, weight, bias)` functional call; weight is `[in_features, out_features]` (transposed vs. PyTorch) |

---

## Subsystem 8: `nn` Losses

| PyTorch Surface | Status | BloodSpark API / Module | Parity & Gradcheck | Missing vs. PyTorch / Target |
| :--- | :---: | :--- | :--- | :--- |
| `F.mse_loss` / `nn.MSELoss` | `PARTIAL` | `mse_loss` (`lib.blood` -> `src/nn/losses.blood`) | Fused 1-pass SIMD fwd+bwd, `f64` gradcheck | Hardcoded `reduction='mean'` (missing `'none'`/`'sum'`); broadcast inputs fall back to multi-node composed autograd ops instead of 1-node fused SIMD |
| `F.l1_loss` / `nn.L1Loss` | `PARTIAL` | `l1_loss` (`lib.blood` -> `src/nn/losses.blood`) | Fused 1-pass SIMD fwd+bwd, `SkyNet` lockstep `<= 7.45e-08` | Hardcoded `reduction='mean'` (missing `'none'`/`'sum'`); broadcast inputs fall back to multi-node composed autograd ops instead of 1-node fused SIMD |
| `F.huber_loss` / `nn.HuberLoss` | `PARTIAL` | `huber_loss`, `huber_loss_elementwise` (`lib.blood` -> `src/nn/losses.blood`) | Fused 1-pass SIMD fwd+bwd, `TerrainNet` lockstep `<= 7.45e-08` | Supports `reduction='mean'` & `'none'` (missing `'sum'`); broadcast inputs fall back to 4–13 composed autograd tape nodes instead of 1-node fused SIMD |
| `F.smooth_l1_loss` / `nn.SmoothL1Loss` | `PARTIAL` | `smooth_l1_loss`, `smooth_l1_loss_elementwise` (`lib.blood` -> `src/nn/losses.blood`) | Fused 1-pass SIMD fwd+bwd, `CloudNet` lockstep `<= 7.45e-08`, `beta=0.0` L1 parity | Supports `reduction='mean'` & `'none'` (missing `'sum'`); broadcast inputs fall back to 4–13 composed autograd tape nodes instead of 1-node fused SIMD |
| `F.cross_entropy` / `nn.CrossEntropyLoss` | `PARTIAL` | `cross_entropy_loss` (soft probs), `cross_entropy_indices` (fused N-D `[..., C]` + `[u64]` targets) (`lib.blood` -> `src/nn/losses.blood`) | Fused gather-NLL (`0`-exp bwd), MNIST & sequence classifier parity | **Missing:** `weight`, `ignore_index`, `label_smoothing`, `reduction='none'`/`'sum'` (always `'mean'`); logits must be channels-last `[..., C]`; hidden `pool_alloc_f64(mut pool, batch_size)` side-effect even for pure `F32` models (stashes `targets[ti].to_f64()` in `TapeNode.saved1`, requiring `f64_cap >= B * T` or warmup for `0`-alloc) |
| `F.nll_loss` | `DEFERRED` | — | — | Subsumed by fused `cross_entropy_indices` |
| `F.binary_cross_entropy` / `binary_cross_entropy_with_logits` | `DEFERRED` | — | — | Not implemented (`v0.3+`) |
| `F.kl_div` | `DEFERRED` | — | — | Not implemented |
| `F.cosine_embedding_loss` / `triplet_margin_loss` | `DEFERRED` | — | — | Not implemented |
| `F.ctc_loss` | `DEFERRED` | — | — | Not implemented |
| `F.poisson_nll_loss` / `gaussian_nll_loss` | `DEFERRED` | — | — | Not implemented |
| `F.cosine_similarity` / `F.normalize` | `DEFERRED` | — | — | Not implemented (`v0.3+`) |

---

## Subsystem 9: `optim` Optimizers & Schedulers

| PyTorch Surface | Status | BloodSpark API / Module | Parity & Gradcheck | Missing vs. PyTorch / Target |
| :--- | :---: | :--- | :--- | :--- |
| `optim.SGD` | `PARTIAL` | `sgd_default`, `sgd_new`, `sgd_with_capacity`, `sgd_add_param`, `sgd_add_linear`, `sgd_add_rmsnorm`, `sgd_add_layernorm`, `sgd_add_embedding`, `sgd_step_tape` (`lib.blood` -> `src/nn/optim.blood`) | Exact PyTorch formula (`lr`, `momentum`, `weight_decay`), `0`-alloc SIMD | **Missing:** `dampening`, `nesterov`, `maximize`, `param_groups`; `sgd_step_tape` requires contiguous params (`NonContiguousView`) and silently skips unbound registered params (returning `stepped: u64`) |
| `optim.AdamW` | `PARTIAL` | `adamw_default` (`beta1=0.9, beta2=0.999, eps=1e-8, wd=0.01`), `adamw_new`, `adamw_with_capacity`, `adamw_add_param`, `adamw_add_param_no_decay`, `adamw_add_linear`, `adamw_add_rmsnorm`, `adamw_add_layernorm`, `adamw_add_embedding`, `adamw_step_tape` (`lib.blood` -> `src/nn/optim.blood`) | Exact decoupled PyTorch AdamW + per-param no-decay mask, `0`-alloc SIMD, MNIST & neural shaders lockstep `<= 7.45e-08` | **Missing:** `amsgrad`, `maximize`, general per-group `lr`; `adamw_step_tape` requires contiguous params (`NonContiguousView`) and silently skips unbound registered params (returning `stepped: u64`) |
| `nn.utils.clip_grad_norm_` | `SHIPPED` | `clip_grad_norm`, `adamw_clip_grad_norm`, `sgd_clip_grad_norm` (`lib.blood` -> `src/nn/optim.blood`) | `0`-alloc steady-state step test (`transformer_tests.blood`), `f64` global L2 accumulation, `eps=1e-6` | Global L2 norm over `GradStore` only (`norm_type=2`); no `norm_type` other than 2, `error_if_nonfinite`, or `foreach` |
| `optim.Adam` (coupled L2) | `DEFERRED` | — | — | `AdamW` is strictly preferred; coupled `Adam` deferred |
| `optim.RMSprop` / `Adagrad` / `Adadelta` | `DEFERRED` | — | — | Deferred |
| `optim.LBFGS` | `DEFERRED` | — | — | Deferred |
| `optim.lr_scheduler.*` (`CosineAnnealingLR`, `LinearLR`, `OneCycleLR`, `StepLR`) | `DEFERRED` | — | — | Today callers mutate `opt.cfg.lr` directly (as in neural-shader benchmarks); formal scheduler helpers deferred |
| `nn.utils.clip_grad_value_` | `DEFERRED` | — | — | Deferred |
| `optim.swa_utils.AveragedModel` (EMA) | `DEFERRED` | — | — | Deferred |
| `Optimizer.zero_grad` | `DEFERRED` | — | — | Structural via `tape_reset` + `GradStore` epoch overwrite (no explicit zeroing pass needed) |

---

## Subsystem 10: I/O, Data, Random & Hardware/DTypes

| PyTorch Surface | Status | BloodSpark API / Module | Parity & Gradcheck | Missing vs. PyTorch / Target |
| :--- | :---: | :--- | :--- | :--- |
| `torch.__version__` | `SHIPPED` | `version` (`lib.blood`) | PublicUnit, `check_version_sync.py` | Returns exact package version string matching `package.blood` |
| Native Checkpoint Save/Load (`torch.save`/`load` equiv.) | `SHIPPED` | `checkpoint_new`, `checkpoint_add_tensor`, `checkpoint_add_meta_u64`, `checkpoint_add_linear`, `checkpoint_add_rmsnorm`, `checkpoint_add_layernorm`, `checkpoint_add_embedding`, `checkpoint_add_adamw`, `checkpoint_add_sgd`, `checkpoint_get_tensor`, `checkpoint_get_meta_u64`, `checkpoint_get_linear`, `checkpoint_get_rmsnorm`, `checkpoint_get_layernorm`, `checkpoint_get_embedding`, `checkpoint_restore_adamw_param`, `checkpoint_restore_adamw_linear`, `checkpoint_restore_sgd_param`, `checkpoint_restore_sgd_linear`, `encode_checkpoint`, `decode_checkpoint`, `save_checkpoint`, `load_checkpoint` (`lib.blood` -> `src/io/checkpoint.blood`) | Atomic `Fs.write_atomic`, SHA-256 trailer, `errdefer` pool rollback, bit-exact train->save->load->resume | Native `BSPK` v1 binary format (`meta_u64` only); positional optimizer state keys (`$prefix.0`, `$prefix.1`, ...) break if registration order changes; no `MHA`/`TransformerBlock` helpers yet|
| Deterministic Seeded RNG (`torch.manual_seed` / `Generator`) | `SHIPPED` | `bloodspark.rng.SeededRandom(seed)` (`src/core/rng.blood`) | Bit-exact replay via `provide SeededRandom(seed)` + `Atomic<u64>` SplitMix64 counter (`0` heap allocs) | Effect-scoped (`needs { std.sys.Random }`) rather than mutable global state |
| Library Version | `PARTIAL` | `version()` (`lib.blood`) | PublicUnit, `check_version_sync.py` | Returns `"0.2.0"`; no `torch.cuda.is_available()` / build-info introspection | <!-- x-release-please-version -->
| `Storage` / `DType` / `Device` Abstraction | `PARTIAL` | `DType.{F32, F64}`, `StoragePool` (`src/core/storage.blood`) | Quint model (`formal/storage_pool.qnt`) | Hardcoded CPU `f32`/`f64` slabs today; backend/device seam scheduled in `v0.2` |
| Multi-Core CPU Threading (`torch.set_num_threads`) | `NEEDED-V0.2` | — (`v0.2`) | — | Single-threaded CPU only today; parallel CPU backend dispatch via Blood task pools in `v0.2` |
| `safetensors` Reader & Writer | `NEEDED-V0.2` | — (`src/io/safetensors.blood`, `v0.2`) | — | Zero-FFI native `safetensors` interop with PyTorch / HuggingFace weights |
| `Storage` / `DType` / `Device` Seam Refactor | `NEEDED-V0.2` | — (`src/core/storage.blood`, `v0.2`) | — | Clean backend seam decoupling ops from concrete `StoragePool` slabs |
| `BSPK` Checkpoint & Optimizer Helpers for `v0.2` Transformer Modules | `NEEDED-V0.2` | — (`src/io/checkpoint.blood`, `src/nn/optim.blood`, `v0.2`) | — | `checkpoint_add_*`/`get_*` and `adamw_add_*` helpers for `LayerNorm`, `RMSNorm`, `Embedding`, `MultiHeadAttention`, `TransformerBlock` |
| `torch.float16` / `torch.bfloat16` | `DEFERRED` | — | — | Parked for `v0.3+` (`N4` in [`docs/roadmap.md`](./roadmap.md)) |
| `torch.int8` / `uint8` / Quantization | `DEFERRED` | — | — | Parked for `v0.3+` (`N4` in [`docs/roadmap.md`](./roadmap.md)) |
| `torch.int64` / `torch.bool` Tensors | `DEFERRED` | — | — | Indices currently passed as `[u64]` / `Vec<u64>` (`v0.3+`) |
| GPU Backend (`CUDA` / `Vulkan` / `Metal` via `pkg/gpu`) | `DEFERRED` | — | — | Parked for `v0.4` (`N3` in [`docs/roadmap.md`](./roadmap.md)) |
| `torch.utils.data.Dataset` / `DataLoader` | `DEFERRED` | — | — | Examples implement direct IDX/text batching loops; generic `DataLoader` deferred |
| `ONNX` Export / Import | `DEFERRED` | — | — | Parked for `v0.3+` ([`docs/roadmap.md`](./roadmap.md)) |
| `GGUF` Reader | `DEFERRED` | — | — | Parked for `v0.3+` (`N5` in [`docs/roadmap.md`](./roadmap.md)) |
| `torch.compile` / Lazy Graph Fusion | `DEFERRED` | — | — | Parked for `v0.4+` (`N5` in [`docs/roadmap.md`](./roadmap.md)) |
