# Roadmap & Current Limitations

BloodSpark `v0.1.2` is a pre-`1.0` single-threaded CPU tensor and MLP library written in pure Blood. It demonstrates arena-allocated `@budget(max_heap_allocs: 0)` training loops, explicit `needs` / `fails` effects, and `std.simd` AVX2 kernels on dense workloads — not feature parity with mature deep learning frameworks. <!-- x-release-please-version -->

This document outlines what `v0.1.2` implements, what it does not support yet, where other engines outperform it today, and planned milestones. <!-- x-release-please-version -->

---

## 1. Implemented in `v0.1.2` <!-- x-release-please-version -->

| Area | Scope |
| :--- | :--- |
| **Tensors & Storage** | Unified N-D strided `Tensor` (`f32`, `f64`), generational arena `StoragePool` (`pool_mark` / `pool_reset`), zero-copy `transpose`, `permute`, `slice`, `broadcast_to`, `view`, `unsqueeze`, `squeeze`, `contiguous` |
| **Math Ops** | Binary (`add`, `sub`, `mul`, `div` with N-D broadcasting), unary (`neg`, `exp`, `log`, `abs`, `sqrt`, `tanh`, `sigmoid`, `relu`, `silu`), scalar ops, reductions (`sum`, `mean`, `max`, `argmax_axis`), `softmax`, `log_softmax`, 1D/2D/batched N-D `matmul` |
| **Autograd** | Reverse-mode `Tape` + `GradStore` with `O(leaves)` weight-tying deduplication, VJPs for all differentiable ops above, `f64` central finite-difference gradient checker |
| **Layers & Losses** | `Linear` (biased, bias-free, tape-free `linear_eval`), `mse_loss`, `l1_loss`, `huber_loss`, `smooth_l1_loss`, fused N-D `cross_entropy_indices` |
| **Optimizers & I/O** | Multi-parameter `Sgd` (with momentum) and decoupled `AdamW` (`*_step_tape`), deterministic `SeededRandom`, atomic SHA-256 `BSPK` v1 binary checkpoints |

---

## 2. Not Yet Implemented

- **Vision and sequence layers:** `Conv1d`, `Conv2d`, pooling, `BatchNorm`, `LayerNorm`, `RMSNorm`, `Embedding`, `Dropout`, `RotaryEmbedding`, and attention.
- **Indexing and concatenation:** `cat`, `stack`, `chunk`, `split`, `gather`, `scatter`, `index_select`, `where`, and boolean masking.
- **Additional math ops:** `gelu`, `pow`, `rsqrt`, differentiable `sin` / `cos`, `clamp`, `triu` / `tril`, and `einsum`.
- **Multi-threading, GPU, and low precision:** Single-threaded CPU (`f32` / `f64`) only; no multi-core thread pool, GPU backend, or `f16` / `bf16` / `int8` dtypes yet.
- **External weight formats:** Native `BSPK` v1 checkpoints only (no `safetensors`, ONNX, or GGUF reader/writer yet).

---

## 3. Remaining Single-Thread Kernel Gaps

Every micro-benchmark where BloodSpark trails C, Rust, `candle`, NumPy, or PyTorch (`1T`) is tracked with its root cause (full numbers in [`../benchmarks/README.md`](../benchmarks/README.md)):

| Op (`1T`) | BloodSpark | Fastest Baseline | Cause | Planned Fix |
| :--- | ---: | ---: | :--- | :--- |
| `exp_262k` (`512x512`) | `513.7 µs` | PyTorch `93.6 µs` | Stack-buffer `[u8; 32]` float/int lane conversion vs. SLEEF in-register bitcast | Upstream Blood `std.simd` in-register bitcast / `ldexp` |
| `softmax_512` (`512x512`) | `627.8 µs` | PyTorch `341.8 µs` | Dominated by `exp` conversion overhead above | Same `std.simd` bitcast |
| `transpose_contig_512` | `476.9 µs` | PyTorch `249.4 µs` | Strided scalar copy causes cache-line misses on `512x512` transpose | Cache-blocked `16x16` tiled 2D transpose |
| `add_contig_262k` | `101.9 µs` | C `66.5 µs` | Shared-slab mutable slice bounds/aliasing overhead in `StoragePool` | Disjoint slab borrows (`split_at_mut`) |
| `matmul_512` (`512x512`) | `4,455 µs` | `candle` `4,039 µs` | `6x16` FMA packs `B` into L1 (`8 KB`) without `A`-panel packing or prefetch | Full BLIS `A` + `B` panel packing and prefetch |
| `mlp_bwd_b64_h128` (`f64`) | `311.7 µs` | NumPy `141.5 µs` | Zero-copy transposed `NT` / `TN` GEMM is implemented for `f32` only | Port `NT` / `TN` GEMM fast path to `f64` |

---

## 4. Planned Milestones

For the full CI-verified PyTorch surface ledger (exact `SHIPPED` / `PARTIAL` / `NEEDED-V0.2` / `DEFERRED` status and missing kwargs), see [`docs/COVERAGE.md`](./COVERAGE.md).

### `v0.2` — Attention, Transformers, Multi-Core CPU & `safetensors`
- Normalization (`RMSNorm`, `LayerNorm`), `GELU`, `Embedding`, causal masking (`triu`/`tril`/`masked_fill`), `cat`, `clip_grad_norm`, composable `MultiHeadAttention`, and Pre-Norm `TransformerBlock`.
- End-to-end pure-Blood proofs: Vision Transformer (ViT) on MNIST and Tiny Character GPT.
- `Storage` / `DType` / `Device` seam, multi-core CPU backend dispatch via Blood task pools, and native `safetensors` reader/writer.

### `v0.3` — Vision (`Conv2d`), Kernel Closure & Low Precision
- `Conv1d`, `Conv2d`, `MaxPool2d`, `AvgPool2d`, `BatchNorm2d`, `Dropout`, `pad`, `RoPE` / `GQA`, and a pure-Blood CIFAR-10 CNN example.
- Full BLIS `A`-panel packing, `f64` transposed GEMM fast paths, cache-blocked 2D transpose, fused `Linear` GEMM + bias epilogue, and 1-pass `vjp_softmax`.
- Low-precision & integer dtypes (`f16` / `bf16` / `int8` / `int64` / `bool`).

### `v0.4` — GPU Backend & Graph Fusion
- Experimental GPU backend via Blood's `pkg/gpu`, `GGUF`/`ONNX` interop, and lazy operator fusion.
