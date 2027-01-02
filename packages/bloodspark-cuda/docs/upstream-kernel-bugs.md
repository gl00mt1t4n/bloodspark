# Kernel review checklist: bugs reported in other projects

These bugs were reported in other projects, mainly by the TensorLean authors. This is not a list of known BloodSpark bugs. We use it to choose edge cases when reviewing and testing our own kernels. An entry here says nothing about whether BloodSpark is affected.

- **Source:** [TensorLean/TensorLean](https://github.com/TensorLean/TensorLean) bug table and paper ([arXiv:2612.05654](https://arxiv.org/abs/2612.05654))
- **Collected:** 2027-01-02

## Integer overflow in offsets, strides, loop counters, and launch grids

1. **Backward accumulator sizes, batch strides, and block offsets overflow 32-bit integers.**
   - Description: Backward attention kernels computed FP32 accumulator sizes, batch strides, and tile offsets in 32-bit signed integers, wrapping negative past 2³¹ − 1 and causing illegal memory accesses on large batches or sequences.
   - Upstream: [Dao-AILab/flash-attention#3151](https://github.com/Dao-AILab/flash-attention/issues/3151) / [PR #3152](https://github.com/Dao-AILab/flash-attention/pull/3152)
   - Status: Fixed (PR #3152 merged; maintainer re-verified both SM90 and SM80 paths).
   - Kernels to review: `flash_attn_bwd_dkv_bf16_wmma`, `flash_attn_bwd_dq_bf16_wmma`, `flash_attn_bwd_dkv_bf16_wmma_qkv`, `flash_attn_bwd_dq_bf16_wmma_qkv`, `flash_attn_bwd_dkv_f32`, `flash_attn_bwd_dq_f32`.
   - Edge case to test: `BH * T * Dh` and head/row byte offsets exceeding 2³¹ − 1 elements (verify 64-bit arithmetic in pointer strides and tile indexing).

2. **Forward K/V block pointer steps and LSE offsets overflow 32-bit integers.**
   - Description: A FlashAttention-2 forward kernel negated and stepped K/V pointers using a 32-bit `int` product and used 32-bit LSE offsets, wrapping on large row strides *(reported on split-KV, but the underlying 32-bit pointer-step and LSE offset arithmetic applies to non-split attention)*.
   - Upstream: [Dao-AILab/flash-attention#3096](https://github.com/Dao-AILab/flash-attention/issues/3096)
   - Status: Closed (completed; referenced by commit `478b5b01`).
   - Kernels to review: `flash_attn_fwd_bf16_wmma`, `flash_attn_fwd_bf16_wmma_qkv`, `flash_attn_fwd_f32`.
   - Edge case to test: `head_stride = T * Dh` and negative or repeated tile steps when `BH * T * Dh >= 2³¹`.

3. **Backward `softmax_d` and `softmax_lse` row offsets overflow 32-bit integers.**
   - Description: Backward attention kernels placed their per-head `softmax_d` and `softmax_lse` tiles using 32-bit offset products, causing silent zero reads and corrupted `dK`/`dV` once batch-times-heads-times-seqlen crossed 2³¹.
   - Upstream: [Dao-AILab/flash-attention#3162](https://github.com/Dao-AILab/flash-attention/issues/3162)
   - Status: Closed (completed; referenced by commit `ff622c0f`).
   - Kernels to review: `flash_attn_bwd_prep_bf16`, `flash_attn_bwd_prep_bf16_packed`, `flash_attn_bwd_prep_f32`, `flash_attn_bwd_dkv_bf16_wmma`, `flash_attn_bwd_dq_bf16_wmma`, `flash_attn_bwd_dkv_bf16_wmma_qkv`, `flash_attn_bwd_dq_bf16_wmma_qkv`, `flash_attn_bwd_dkv_f32`, `flash_attn_bwd_dq_f32`.
   - Edge case to test: `L` and `D_buf` indexing when `BH * T` exceeds 2³¹ elements or when `bh * T` overflows `unsigned int` before widening.

4. **Backward row-stride steps and gradient accumulator strides overflow 32-bit integers.**
   - Description: Backward kernels still computed row-stride pointer steps and accumulator strides as 32-bit `int` products after earlier fixes widened only forward steps and LSE offsets.
   - Upstream: [Dao-AILab/flash-attention#3238](https://github.com/Dao-AILab/flash-attention/issues/3238)
   - Status: Reported only (open issue).
   - Kernels to review: `flash_attn_bwd_dkv_bf16_wmma`, `flash_attn_bwd_dq_bf16_wmma`, `flash_attn_bwd_dkv_bf16_wmma_qkv`, `flash_attn_bwd_dq_bf16_wmma_qkv`, `flash_attn_bwd_dkv_f32`, `flash_attn_bwd_dq_f32`.
   - Edge case to test: Packed QKV and separate Q/K/V backward strides where `row_stride * tile_rows` or `BH * T * Dh` crosses 2³¹.

5. **LSE, LSE_log2, and dPsum batch strides overflow 32-bit integers before widening.**
   - Description: Launch templates computed `h * seqlen_q` as a 32-bit `int` before assigning it to an `int64_t` stride field, producing negative batch strides when `h * seqlen_q >= 2³¹`.
   - Upstream: [Dao-AILab/flash-attention#3270](https://github.com/Dao-AILab/flash-attention/pull/3270)
   - Status: Reported only (open PR, not merged).
   - Kernels to review: `flash_attn_fwd_bf16_wmma`, `flash_attn_fwd_bf16_wmma_qkv`, `flash_attn_fwd_f32`, `flash_attn_bwd_prep_bf16`, `flash_attn_bwd_prep_bf16_packed`, `flash_attn_bwd_prep_f32`.
   - Edge case to test: Any host or device multiplication of two 32-bit dimension arguments (`BH`, `T`, `Dh`) assigned to a 64-bit stride variable without casting the first operand.

6. **Tile-count `ceil_div` overflows 32-bit integers and skips writing outputs.**
   - Description: A combine kernel computed `ceil_div(seqlen * num_heads, kBlockM)` in 32-bit `int`, wrapping `(n + kBlockM - 1)` when `n` was just below 2³¹ and returning without writing outputs *(reported on split-KV combine, but the underlying 32-bit `ceil_div` wrap applies to any grid-dimension computation)*.
   - Upstream: [Dao-AILab/flash-attention#3192](https://github.com/Dao-AILab/flash-attention/issues/3192)
   - Status: Reported only (open issue).
   - Kernels to review: `flash_attn_fwd_bf16_wmma`, `flash_attn_fwd_bf16_wmma_qkv`, `flash_attn_fwd_f32`, `flash_attn_bwd_dkv_bf16_wmma`, `flash_attn_bwd_dq_bf16_wmma`, `flash_attn_bwd_dkv_bf16_wmma_qkv`, `flash_attn_bwd_dq_bf16_wmma_qkv`, `flash_attn_bwd_dkv_f32`, `flash_attn_bwd_dq_f32`, `embedding_fwd_f32`, `embedding_fwd_bf16`, `embedding_bwd_f32`, `embedding_bwd_bf16`.
   - Edge case to test: Host-side grid size formulas `(T + TILE - 1) / TILE` and `(B * T)` products near 2³¹ and near CUDA `gridDim` limits.

7. **Row-walking loop counters wrap 32-bit signed integers just below 2³¹.**
   - Description: Kernels walking columns with a 32-bit loop counter wrapped negative when `n_cols` was within one `BLOCK_SIZE` below 2³¹, causing out-of-bounds loads and stores before the row pointer.
   - Upstream: [linkedin/Liger-Kernel#1573](https://github.com/linkedin/Liger-Kernel/issues/1573)
   - Status: Reported only (open issue).
   - Kernels to review: `cross_entropy_fwd_bwd_f32`, `cross_entropy_fwd_bwd_bf16`, `softmax_f32`, `rmsnorm_f32`, `rmsnorm_fwd_bf16`, `rmsnorm_bwd_dx_f32`, `rmsnorm_bwd_dx_bf16`.
   - Edge case to test: Column-loop indices (`c += 256`, `c4 += 256`, `c2 += 256`) when `V` or `cols` approaches 2³¹ (check unsigned/64-bit counter types and shifted counts `V >> 2`).

8. **Embedding row offsets overflow 32-bit integers past 2³¹ elements.**
   - Description: Embedding forward and backward kernels computed `row_index * embedding_dim` in 32-bit arithmetic, causing illegal memory accesses once total output elements exceeded 2³¹.
   - Upstream: [linkedin/Liger-Kernel#1570](https://github.com/linkedin/Liger-Kernel/issues/1570)
   - Status: Reported only (open issue).
   - Kernels to review: `embedding_fwd_f32`, `embedding_fwd_bf16`, `embedding_bwd_f32`, `embedding_bwd_bf16`.
   - Edge case to test: `tok * D`, `bt * D`, and `B * T` offsets when the embedding table or activation tensor exceeds 2³¹ elements.

9. **Online softmax row offsets overflow 32-bit `blockIdx.x * d`.**
   - Description: Online softmax kernels multiplied 32-bit row index and vocabulary width before adding to the base pointer, wrapping past 2³² logits.
   - Upstream: [flashinfer-ai/flashinfer#11397](https://github.com/flashinfer-ai/flashinfer/issues/11397)
   - Status: Reported only (open issue).
   - Kernels to review: `softmax_f32`, `cross_entropy_fwd_bwd_f32`, `cross_entropy_fwd_bwd_bf16`.
   - Edge case to test: `row * cols` and `n * V` when total logits exceed 2³² elements (verify both operands are widened to 64-bit before multiplying).

## Shapes, zero-sized dimensions, alignment, and launch errors

10. **Forward attention launches a zero-block grid when `seqlen_q == 0`.**
    - Description: Forward entrypoints did not guard against `seqlen_q == 0`, computing zero query-block tiles and triggering a CUDA launch error.
    - Upstream: [Dao-AILab/flash-attention#3267](https://github.com/Dao-AILab/flash-attention/issues/3267)
    - Status: Closed (completed; no closing PR or commit linked in issue events).
    - Kernels to review: `flash_attn_fwd_bf16_wmma`, `flash_attn_fwd_bf16_wmma_qkv`, `flash_attn_fwd_f32`.
    - Edge case to test: Calling forward attention with `T == 0`, `BH == 0`, or empty batches (host guard should return immediately without launching a zero-dimension grid).

11. **Backward attention launches a zero-block grid when `seqlen_k == 0`.**
    - Description: Backward entrypoints checked `seqlen_q > 0` but omitted `seqlen_k > 0`, launching zero blocks along `grid.x` and failing with a CUDA launch error.
    - Upstream: [Dao-AILab/flash-attention#3278](https://github.com/Dao-AILab/flash-attention/issues/3278)
    - Status: Closed (completed; no closing PR or commit linked in issue events).
    - Kernels to review: `flash_attn_bwd_prep_bf16`, `flash_attn_bwd_prep_bf16_packed`, `flash_attn_bwd_prep_f32`, `flash_attn_bwd_dkv_bf16_wmma`, `flash_attn_bwd_dq_bf16_wmma`, `flash_attn_bwd_dkv_bf16_wmma_qkv`, `flash_attn_bwd_dq_bf16_wmma_qkv`, `flash_attn_bwd_dkv_f32`, `flash_attn_bwd_dq_f32`.
    - Edge case to test: Backward calls with `T == 0` or `BH == 0`, verifying both host launch guards and device early returns.

12. **`head_dim == 0` passes upper-bound/alignment checks and crashes backward.**
    - Description: Forward and backward entrypoints validated `head_size <= 256` and `head_size % 8 == 0` without checking `head_size > 0`, crashing backward with an illegal memory access (or dividing by zero when computing default scale).
    - Upstream: [Dao-AILab/flash-attention#3279](https://github.com/Dao-AILab/flash-attention/issues/3279)
    - Status: Reported only (open issue).
    - Kernels to review: `flash_attn_fwd_bf16_wmma`, `flash_attn_fwd_bf16_wmma_qkv`, `flash_attn_fwd_f32`, `flash_attn_bwd_dkv_bf16_wmma`, `flash_attn_bwd_dq_bf16_wmma`, `flash_attn_bwd_dkv_bf16_wmma_qkv`, `flash_attn_bwd_dq_bf16_wmma_qkv`, `flash_attn_bwd_dkv_f32`, `flash_attn_bwd_dq_f32`.
    - Edge case to test: `Dh == 0` (and `Dh` not divisible by 16 for WMMA paths, or `Dh > 128`) on both forward and backward, plus default `1 / sqrt(Dh)` scale computation.

13. **Vectorized loads/stores crash with misaligned address on views passing shape checks.**
    - Description: A kernel validated contiguous last dimension and tensor shapes without verifying row-start pointer alignment before issuing 4-element vectorized reads and writes *(reported on split-KV combine, but the underlying alignment-check omission applies to any `float4`/`uint4`/`bf16x2` fast path)*.
    - Upstream: [Dao-AILab/flash-attention#3138](https://github.com/Dao-AILab/flash-attention/issues/3138)
    - Status: Reported only (open issue).
    - Kernels to review: `flash_attn_fwd_bf16_wmma`, `flash_attn_fwd_bf16_wmma_qkv`, `embedding_fwd_f32`, `embedding_fwd_bf16`, `cross_entropy_fwd_bwd_f32`, `cross_entropy_fwd_bwd_bf16`, `rmsnorm_f32`, `rmsnorm_fwd_bf16`, `rmsnorm_bwd_dx_f32`, `rmsnorm_bwd_dx_bf16`, `grad_norm_sq_f32`, `grad_norm_sq_bf16`, `qkv_unpack_f32`, `qkv_unpack_bf16`, `qkv_pack_f32`, `qkv_pack_bf16`.
    - Edge case to test: Non-16-byte-aligned base pointers and odd row strides (e.g., offset by 1–3 elements) to confirm every vectorized path falls back safely to scalar accesses.

14. **Unchecked kernel launch failure silently leaves outputs unwritten.**
    - Description: A launcher did not check the CUDA launch status, so exceeding grid-dimension limits (such as `batch > 65535` on `grid.y` or `grid.z`) returned success while leaving output buffers unmodified *(reported on split-KV combine, but the underlying unchecked launch error applies to all 2D-grid kernels)*.
    - Upstream: [Dao-AILab/flash-attention#3194](https://github.com/Dao-AILab/flash-attention/issues/3194)
    - Status: Reported only (open issue).
    - Kernels to review: `flash_attn_fwd_bf16_wmma`, `flash_attn_fwd_bf16_wmma_qkv`, `flash_attn_fwd_f32`, `flash_attn_bwd_prep_bf16`, `flash_attn_bwd_prep_bf16_packed`, `flash_attn_bwd_prep_f32`, `flash_attn_bwd_dkv_bf16_wmma`, `flash_attn_bwd_dq_bf16_wmma`, `flash_attn_bwd_dkv_bf16_wmma_qkv`, `flash_attn_bwd_dq_bf16_wmma_qkv`, `flash_attn_bwd_dkv_f32`, `flash_attn_bwd_dq_f32`.
    - Edge case to test: `BH > 65535` (the `gridDim.y` hardware limit on CUDA) and verifying launch errors are checked and propagated.

## Masking and tile-boundary tail guards

15. **Backward propagates NaN from padded query rows into `dK` and `dV`.**
    - Description: When `seqlen_q` was not a multiple of the M-tile size, backward masked only `kv_idx >= seqlen_k` and allowed padded query rows (`q_idx >= seqlen_q`) to contribute NaNs into `dK`/`dV` *(reported with a custom `score_mod`, but the underlying omission of the `q_idx < seqlen_q` mask in backward applies to causal tail tiles)*.
    - Upstream: [Dao-AILab/flash-attention#3434](https://github.com/Dao-AILab/flash-attention/issues/3434)
    - Status: Reported only (open issue).
    - Kernels to review: `flash_attn_bwd_dkv_bf16_wmma`, `flash_attn_bwd_dkv_bf16_wmma_qkv`, `flash_attn_bwd_dkv_f32`, `flash_attn_bwd_dq_bf16_wmma`, `flash_attn_bwd_dq_bf16_wmma_qkv`, `flash_attn_bwd_dq_f32`.
    - Edge case to test: `T` not divisible by tile size (`32` or `64`), with NaN or extreme values placed in trailing/unused slots or with `T = 1, 31, 33, 63, 65`.

16. **Backward `dK` epilogue omits upper-bound check against `seqlen_k`.**
    - Description: A backward `dK` epilogue checked only the lower bound (`>= 0`) and omitted `< seqlen_k` before issuing a scatter-reduce write *(reported on SM100 sparse MLA, but the underlying missing upper-bound tail guard applies to any tiled `dK`/`dV` store)*.
    - Upstream: [Dao-AILab/flash-attention#3433](https://github.com/Dao-AILab/flash-attention/issues/3433)
    - Status: Reported only (open issue).
    - Kernels to review: `flash_attn_bwd_dkv_bf16_wmma`, `flash_attn_bwd_dkv_bf16_wmma_qkv`, `flash_attn_bwd_dkv_f32`.
    - Edge case to test: `T` not a multiple of the KV tile size (`32`), checking canary memory immediately past the end of `dK` and `dV` buffers.

## Numerics, `-inf`, and `NaN` propagation

17. **Masked `-inf` scores multiplied by zero or subnormal scale produce `NaN` output and `inf` LSE.**
    - Description: Setting masked scores to `-inf` and then multiplying by `scale` inside `exp2f` yields `(-inf) * 0 = NaN` (or underflows positive subnormal scales to zero) and corrupts softmax output and LSE.
    - Upstream: [Dao-AILab/flash-attention#3191](https://github.com/Dao-AILab/flash-attention/issues/3191)
    - Status: Reported only (open issue).
    - Kernels to review: `flash_attn_fwd_bf16_wmma`, `flash_attn_fwd_bf16_wmma_qkv`, `flash_attn_fwd_f32`.
    - Edge case to test: `scale = 0.0`, negative `scale`, and subnormal positive `scale` (e.g., `1e-40f`) with causal masking active.

18. **Online softmax in multi-block forward returns NaN when the first block is all `-inf`.**
    - Description: A multi-block softmax initialized its running max to `-inf` and failed to guard against an all-`-inf` first block, propagating NaN into the entire row even when later blocks were finite; rows wider than 65536 also hit a dispatch `RuntimeError`.
    - Upstream: [linkedin/Liger-Kernel#1525](https://github.com/linkedin/Liger-Kernel/pull/1525)
    - Status: Reported only (open PR, not merged).
    - Kernels to review: `softmax_f32`, `flash_attn_fwd_bf16_wmma`, `flash_attn_fwd_bf16_wmma_qkv`, `flash_attn_fwd_f32`.
    - Edge case to test: Rows whose first tile/chunk is all `-inf` followed by finite values, and rows wider than 1024 / 65536 columns.

19. **Cross-entropy online softmax returns NaN when a row's first block of logits is all `-inf`.**
    - Description: Fused cross-entropy kernels initialized online softmax with `max = -inf, sumexp = 0`, producing NaN whenever every logit in a row's first block was `-inf` even though later blocks held finite values.
    - Upstream: [linkedin/Liger-Kernel#1660](https://github.com/linkedin/Liger-Kernel/issues/1660)
    - Status: Reported only (open issue).
    - Kernels to review: `cross_entropy_fwd_bwd_f32`, `cross_entropy_fwd_bwd_bf16`.
    - Edge case to test: Rows where the first 256 (or 1024) logits are `-inf` and the target/remaining logits are finite, plus rows that are all `-inf`.

20. **Online softmax silently skips chunks containing `NaN` and returns finite probabilities.**
    - Description: Pass 1 reduced chunk maxima starting from `-inf` with device `max`, which returned `-inf` when combining `-inf` with `NaN`, and then skipped any chunk where `isinf(block_max)` held—erasing `NaN` inputs and returning finite probabilities.
    - Upstream: [flashinfer-ai/flashinfer#11396](https://github.com/flashinfer-ai/flashinfer/issues/11396)
    - Status: Reported only (open issue).
    - Kernels to review: `softmax_f32`, `cross_entropy_fwd_bwd_f32`, `cross_entropy_fwd_bwd_bf16`, `flash_attn_fwd_bf16_wmma`, `flash_attn_fwd_bf16_wmma_qkv`, `flash_attn_fwd_f32`.
    - Edge case to test: A single `NaN` placed in a row/tile that otherwise contains `-inf` or finite values; output probabilities, losses, and LSE must remain `NaN`.

21. **`fminf`/`fmaxf` clamping erases `NaN` inputs and weights in RMSNorm.**
    - Description: RMSNorm clamped values with `fminf`/`fmaxf`, which return the finite operand when the other operand is `NaN`, silently replacing `NaN` inputs or weights with `±max_val` *(reported on FP8-quantizing RMSNorm, but the underlying NaN-swallowing `fminf`/`fmaxf` behavior applies to any RMSNorm or max-reduction)*.
    - Upstream: [flashinfer-ai/flashinfer#11446](https://github.com/flashinfer-ai/flashinfer/issues/11446)
    - Status: Reported only (open issue).
    - Kernels to review: `rmsnorm_f32`, `rmsnorm_fwd_bf16`, `rmsnorm_bwd_dx_f32`, `rmsnorm_bwd_dw_f32`, `rmsnorm_bwd_dx_bf16`, `rmsnorm_bwd_dw_bf16`, `grad_norm_sq_f32`, `grad_norm_sq_bf16`.
    - Edge case to test: Single `NaN` in `x`, `w`, or `dy`; verify `NaN` propagates into normalized outputs, `inv_rms`, and gradients rather than being silently dropped.
