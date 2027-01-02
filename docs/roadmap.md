# Roadmap & Current Limitations

BloodSpark `v0.2.0` is a pre-`1.0` single-threaded CPU tensor, autograd, and neural network library written in pure Blood. It covers MLPs and a Transformer stack (attention, normalization, embeddings, Pre-Norm blocks, sampling) and demonstrates arena-allocated `@budget(max_heap_allocs: 0)` training loops, explicit `needs` / `fails` effects, and `std.simd` AVX2 kernels on dense workloads. It is not feature parity with mature deep learning frameworks. <!-- x-release-please-version -->

This document outlines what `v0.2.0` implements, what it does not support yet, where other engines outperform it today, and planned milestones. <!-- x-release-please-version -->

---

## 1. Implemented in `v0.2.0` <!-- x-release-please-version -->

| Area | Scope |
| :--- | :--- |
| **Tensors & Storage** | Unified N-D strided `Tensor` (`f32`, `f64`), generational arena `StoragePool` (`pool_mark` / `pool_reset`, checked resets), zero-copy `transpose`, `permute`, `slice`, `broadcast_to`, `view`, `unsqueeze`, `squeeze`, materializing `contiguous` and `reshape` |
| **Math Ops** | Binary (`add`, `sub`, `mul`, `div` with N-D broadcasting), unary (`neg`, `exp`, `log`, `abs`, `sqrt`, `tanh`, `sigmoid`, `relu`, `silu`, `gelu`, `gelu_tanh`), scalar ops, reductions (`sum`, `mean`, `max`, `argmax_axis`, and their `_axis` forms), `softmax`, `log_softmax`, 1D/2D/batched N-D `matmul` |
| **Attention & Masking** | `sdpa` / `sdpa_masked`, `SdpaBackend` (`Auto` / `Flash` / `Eager`) with `*_with_backend` variants and a fused FlashAttention-2 forward + recomputation backward, composable `MultiHeadAttention` (biased and bias-free init, tape-free `mha_eval`), `causal_mask_f32` / `causal_mask_f64`, `masked_fill`, `triu` / `tril` |
| **Normalization & Embeddings** | `LayerNorm`, `RMSNorm`, `Embedding` (tape-free `*_eval` and taped `*_forward` for each) |
| **Transformer Blocks** | Pre-Norm `TransformerBlock` (`LayerNorm` or `RMSNorm`, MLP `fc1`/`fc2`) with taped `transformer_block_forward` / `_forward_masked` and tape-free `transformer_block_eval` / `_eval_masked`; `cat2` (`var_cat2` for autograd) |
| **Decoding** | `sample_logits(pool, logits, temperature, top_k)` and `sample_greedy` |
| **Autograd** | Reverse-mode `Tape` + `GradStore` with `O(leaves)` weight-tying deduplication, VJPs for all differentiable ops above, `f64` central finite-difference gradient checker |
| **Layers & Losses** | `Linear` (biased, bias-free, tape-free `linear_eval`), `mse_loss`, `l1_loss`, `huber_loss`, `smooth_l1_loss`, fused N-D `cross_entropy_indices` and soft-target `cross_entropy_loss` |
| **Optimizers & Training** | Multi-parameter `Sgd` (with momentum) and decoupled `AdamW` (`*_step_tape`) over `Linear`, norm, embedding, attention, and block parameters; `clip_grad_norm` for `Sgd` and `AdamW`; zero-allocation steps under `pool_mark` / `pool_reset` |
| **Checkpoints & Random** | Atomic SHA-256 `BSPK` v1 binary checkpoints covering tensors, `Linear`, norm, embedding, attention, and transformer-block state, plus deterministic `SeededRandom` |
| **End-to-end proofs** | Vision Transformer on MNIST (`vit_mnist.blood`, 97.31% held-out accuracy) and Tiny Character GPT on Tiny Shakespeare (`tiny_gpt.blood`), both with `BSPK` checkpoint reload; MLP regression and 5-epoch MNIST classifier |

---

## 2. Not Yet Implemented

- **Vision layers:** `Conv1d`, `Conv2d`, pooling (`MaxPool2d`, `AvgPool2d`), `BatchNorm`, `Dropout`, and `pad`.
- **Positional and attention variants:** `RotaryEmbedding` (RoPE), grouped-query attention (GQA), and SwiGLU MLPs.
- **Indexing and reshaping:** n-ary `cat` / `stack`, `chunk`, `split`, `gather`, `scatter`, `index_select`, `where`, and boolean masking. Only the two-input `cat2` ships.
- **Additional math ops:** `pow`, `rsqrt`, differentiable `sin` / `cos`, `clamp`, `min`, `argmin`, `var`, `std`, `logsumexp`, and `einsum`.
- **Autograd extensions:** higher-order gradients and user-defined custom autograd ops.
- **Multi-threading, GPU, and low precision:** Single-threaded CPU (`f32` / `f64`) only; no multi-core thread pool, GPU backend, or `f16` / `bf16` / `int8` / `int64` / `bool` dtypes.
- **External weight formats:** Native `BSPK` v1 checkpoints only (no `safetensors`, ONNX, or GGUF reader/writer).

---

## 3. Remaining Single-Thread Kernel Gaps

Operators where BloodSpark trails the fastest single-threaded (`1T`) baseline in the same run. Numbers are copied from the paired `1T` tables in [`../benchmarks/README.md`](../benchmarks/README.md) (`512x512 f32` unless the op names another shape). Ratio is `fastest baseline / BloodSpark`. Ratios within about `0.2x` of `1.0x` are run-to-run noise on the paired runs.

| Op (`1T`) | BloodSpark | Fastest baseline | Ratio | Status |
| :--- | ---: | ---: | ---: | :--- |
| `exp_262k` | `251.3 µs` | PyTorch `52.5 µs` | `0.21x` | Also behind NumPy (`150.2 µs`). Not yet profiled. |
| `mlp_bwd_b64_h128` (`64x128->128->32`) | `311.7 µs` | NumPy `141.5 µs` | `0.45x` | Measured before the zero-copy `f64` `NT` / `TN` GEMM path landed (#50); re-run pending. |
| `transpose_contig_512` | `476.9 µs` | PyTorch `249.4 µs` | `0.52x` | Strided copy; cache-blocked tiled 2D transpose is the planned fix. |
| `add_bias_512` (`512x512 + 512`) | `33.3 µs` | C `18.5 µs` | `0.55x` | Broadcast bias add; slice-aliasing overhead in shared-slab mutable slices. |
| `tx_block_fwd_bwd_16x64x128` | `22,257.7 µs` | PyTorch `13,411.4 µs` | `0.60x` | End-to-end block gap (`0.64x` in run 2); the composed attention path is the main target. |
| `mlp_bwd_b32_h64` (`32x64->64->16`) | `62.0 µs` | NumPy `41.7 µs` | `0.67x` | Small-batch forward + backward. Not yet profiled. |
| `add_contig_262k` | `33.5 µs` | C `22.8 µs` | `0.68x` | Same slice-aliasing overhead as `add_bias_512`; disjoint slab borrows are the planned fix. |
| `arena_step_50` (`50x256 f32`) | `22.7 µs` | C `16.2 µs` | `0.72x` | Arena step loop. Not yet profiled. |
| `sdpa_composable_16x4x64x32` | `685.7 µs` | PyTorch `508.0 µs` | `0.74x` | Eager composable path; materializes the score matrix. The fused FlashAttention-2 path is selected with `SdpaBackend.Flash` (see §1). |
| `softmax_512` | `212.3 µs` | PyTorch `170.5 µs` | `0.80x` | Three-pass softmax. Not yet profiled. |
| `relu_262k` | `24.9 µs` | PyTorch `20.0 µs` | `0.80x` | Not yet profiled. |
| `embedding_b64_t64_d128` | `67.5 µs` | PyTorch `54.0 µs` | `0.80x` | Gather loop; not yet profiled. |
| `layernorm_512x512` | `64.8 µs` | PyTorch `52.3 µs` | `0.81x` | Three-pass reduction; not yet profiled. |
| `matmul_64` (`64x64 f32`) | `6.1 µs` | PyTorch `5.0 µs` | `0.82x` | Small-matrix GEMM; not yet profiled. |
| `dot_f64_256` (`256 f64`) | `0.29 µs` | C `0.25 µs` | `0.85x` | Sub-microsecond; near noise. |
| `poly_gradcheck_250` (`250 f64`) | `2.43 µs` | C `2.12 µs` | `0.87x` | Sub-microsecond class; near noise. |
| `slice_contig_512` (`256x512 f32`) | `21.6 µs` | NumPy `20.4 µs` | `0.94x` | Near noise. |
| `matmul_512` | `2,248.7 µs` | NumPy `2,110.0 µs` | `0.94x` | Current `6x16` FMA kernel with B/A panel packing (#49). |
| `matmul_256` (`256x256 f32`) | `290.6 µs` | PyTorch `277.4 µs` | `0.95x` | Near noise. |
| `bcast_contig_512` | `33.6 µs` | PyTorch `32.7 µs` | `0.97x` | Near noise. |

---

## 4. Planned Milestones

For the full CI-verified PyTorch surface ledger (exact `SHIPPED` / `PARTIAL` / `DEFERRED` status and missing kwargs), see [`docs/COVERAGE.md`](./COVERAGE.md).

### `v0.2.0` — Attention, Transformers, ViT & Tiny GPT (shipped)
- Normalization (`RMSNorm`, `LayerNorm`), `GELU`, `Embedding`, causal masking, `sdpa`, `clip_grad_norm`, composable `MultiHeadAttention`, Pre-Norm `TransformerBlock`, and `sample_logits` / `sample_greedy`.
- End-to-end pure-Blood proofs: Vision Transformer (ViT) on MNIST and Tiny Character GPT.

### Post-`v0.2` Hardening & Consolidation (current)
- Release hygiene, CI and packaging hardening, docs and coverage-ledger sync, and API-surface golden checks. Tracked in the project blueprint; the first milestone is a `v0.2.1` hardening baseline.

### `v0.3` — Vision (`Conv2d`, Pooling, CIFAR-10 CNN), Kernel Closure & Low Precision
- `Conv1d`, `Conv2d`, `MaxPool2d`, `AvgPool2d`, `BatchNorm2d`, `Dropout`, `pad`, `RoPE` / `GQA`, and a pure-Blood CIFAR-10 CNN example.
- Kernel closure on the §3 gaps: cache-blocked 2D transpose, fused `Linear` GEMM + bias epilogue, 1-pass `vjp_softmax`, and remaining `f32` / `f64` GEMM tuning (re-profile first).
- Low-precision & integer dtypes (`f16` / `bf16` / `int8` / `int64` / `bool`).

### `v0.4` — Scale, Hardware & Weights
- `Storage` / `DType` / `Device` seam, multi-core CPU backend dispatch via Blood task pools.
- Experimental GPU backend via Blood's `pkg/gpu`.
- Native `safetensors` and `GGUF` reader/writer.
- Lazy operator graph fusion.
