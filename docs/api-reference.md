# API Reference (`bloodspark.*`)

> [!NOTE]
> BloodSpark exposes a flat root namespace in [`lib.blood`](../lib.blood) (`bloodspark.<fn>`). This page is a task-grouped quick reference for `v0.2.0`. For full parameter/error signatures, inspect [`lib.blood`](../lib.blood); for PyTorch parity details and missing kwargs, see [`COVERAGE.md`](./COVERAGE.md). <!-- x-release-please-version -->

---

## 1. Arena (`StoragePool`) Lifecycle

| Function | Purpose |
| :--- | :--- |
| `pool_new()` / `pool_with_capacity(entries_cap, f32_cap, f64_cap)` | Create an empty or pre-sized tensor arena |
| `pool_mark(pool)` | Snapshot the current arena watermark (`StorageMark`) |
| `pool_reset(mut pool, mark)` / `pool_reset_checked(mut pool, mark)` | Reclaim all allocations above `mark` in `O(1)` (`checked` returns `InvalidStorageMark` on stale marks) |
| `pool_dtype(pool, id)` / `pool_len(pool, id)` | Query a storage handle's dtype or element count |

---

## 2. Tensor Creation, Access & Views

| Group | Functions |
| :--- | :--- |
| **Zeros / Ones / Constant** | `zeros_f32`, `zeros_f64`, `ones_f32`, `ones_f64`, `full_f32`, `full_f64`, `zeros_like`, `ones_like`, `full_like` |
| **From Data / Ranges** | `from_slice_f32`, `from_slice_f64`, `arange_f32`, `arange_f64`, `eye_f32`, `eye_f64` |
| **Random (`needs { std.sys.Random }`)** | `randn_f32`, `randn_f64` (standard normal), `rand_f32`, `rand_f64` (uniform `[0, 1)`) |
| **Element & Slice Access** | `item_f32`, `item_f64` (0-D scalar), `get_f32`, `get_f64` (N-D coords), `data_f32`, `data_f64` (contiguous slice) |
| **Zero-Copy Views (no `pool`)** | `tensor_clone` (shallow handle copy), `transpose`, `permute`, `slice`, `broadcast_to`, `view`, `unsqueeze`, `squeeze` |
| **Materializing Layout Ops** | `contiguous(mut pool, t)`, `reshape(mut pool, t, new_dims)`, `cat2(mut pool, a, b, axis)` (concatenate two tensors along `axis`) |
| **Masks** | `causal_mask_f32(mut pool, seq_len)`, `causal_mask_f64(mut pool, seq_len)`, `triu(mut pool, x, diagonal)`, `tril(mut pool, x, diagonal)`, `masked_fill(mut pool, x, mask, value)` |
| **Layout Descriptor** | `layout_clone(l)` (copy of a `Layout` descriptor) |

---

## 3. Eager Math Ops

All eager ops take `mut pool: StoragePool` (except `argmax` / `argmax_axis*`, which read `pool` immutably) and support both `f32` and `f64`.

| Group | Functions |
| :--- | :--- |
| **Elementwise (N-D broadcast)** | `add`, `sub`, `mul`, `div` |
| **Unary & Scalar** | `neg`, `abs`, `sqrt`, `exp`, `log`, `add_scalar_f32`, `add_scalar_f64`, `mul_scalar_f32`, `mul_scalar_f64` |
| **Activations** | `relu`, `sigmoid`, `tanh`, `silu`, `gelu(mut pool, x)`, `gelu_tanh(mut pool, x)`, `softmax(mut pool, x, axis)`, `log_softmax(mut pool, x, axis)` |
| **Attention** | `sdpa(mut pool, q, k, v)`, `sdpa_masked(mut pool, q, k, v, mask)` (scaled dot-product attention), `sdpa_with_backend` / `sdpa_masked_with_backend` / `var_sdpa_with_backend` / `var_sdpa_masked_with_backend` / `mha_with_backend` taking `SdpaBackend` (`Auto`, `Flash`, `Eager`) |
| **Sampling (`needs { std.sys.Random }` for `sample_logits`)** | `sample_logits(pool, logits, temperature, top_k) -> u64` (temperature + top-k draw), `sample_greedy(pool, logits) -> u64` (argmax token id). Both take `pool` as an immutable parameter (`bloodspark.storage.StoragePool`, no `mut`) |
| **Reductions** | `sum`, `mean`, `max`, `argmax`, `sum_axis`, `mean_axis`, `max_axis`, `argmax_axis`, `argmax_axis_into` |
| **Linear Algebra** | `matmul(mut pool, a, b)` (1D, 2D, and batched N-D with broadcasting) |

---

## 4. Autograd (`Tape`, `Var`, `GradStore`)

| Group | Functions |
| :--- | :--- |
| **Tape Lifecycle** | `tape_new()`, `tape_with_capacity(cap)`, `tape_reset(mut tape)`, `tape_len(tape)` |
| **Variables** | `tape_param(mut tape, t)`, `tape_const(mut tape, t)`, `var_clone(v)`, `var_detach(v)` |
| **Backward & Gradients** | `grad_store_new()`, `grad_store_with_capacity(cap)`, `tape_backward(...)`, `tape_backward_into(...)`, `grad_has(store, v)`, `grad_of(store, v)` |
| **Differentiable Ops (`var_*`)** | Differentiable eager ops (elementwise, unary, scalar, activations, `sum`/`mean`/`max` reductions, `matmul`, and view/reshape ops except `view`/`contiguous`) have matching `var_<op>` wrappers (`var_add`, `var_matmul`, `var_relu`, `var_softmax`, `var_transpose`, `var_reshape`, etc.; non-differentiable `argmax*` ops do not — see [`lib.blood`](../lib.blood)) |
| **Gradient Checking** | `gradcheck_default_config()`, `gradcheck_fn_f64(...)` (`f64` central finite-difference verification) |
| **Attention & Masking Wrappers** | `var_sdpa`, `var_sdpa_masked`, `var_masked_fill`, `var_cat2`, `var_gelu`, `var_gelu_tanh` |

> Zero-copy view ops (`var_transpose`, `var_permute`, `var_slice`, `var_broadcast_to`, `var_unsqueeze`, `var_squeeze`) take `mut tape` without `mut pool`, enforcing zero allocation at the type level.

---

## 5. Layers, Losses & Optimizers

| Group | Functions |
| :--- | :--- |
| **`Linear` Layer** | `linear_init_f32`, `linear_init_f64`, `linear_init_no_bias_f32`, `linear_init_no_bias_f64`, `linear_from_tensors`, `linear_from_weight`, `linear_bind`, `linear_forward`, `linear_eval` (tape-free inference) |
| **Losses (scalar-reduced `Var`)** | `mse_loss`, `l1_loss`, `huber_loss`, `smooth_l1_loss`, `cross_entropy_loss` (soft targets), `cross_entropy_indices` (class indices `[u64]`) |
| **Losses (unreduced elementwise `Var`)** | `huber_loss_elementwise`, `smooth_l1_loss_elementwise` |
| **`Sgd` Optimizer** | `sgd_default(lr)`, `sgd_new`, `sgd_with_capacity`, `sgd_add_param`, `sgd_add_linear`, `sgd_step_tape` |
| **`AdamW` Optimizer** | `adamw_default(lr)`, `adamw_new`, `adamw_with_capacity`, `adamw_add_param`, `adamw_add_param_no_decay`, `adamw_add_linear`, `adamw_step_tape` |
| **Gradient Clipping** | `clip_grad_norm(mut pool, tape, grads, params, max_norm)`, `sgd_clip_grad_norm(...)`, `adamw_clip_grad_norm(mut pool, tape, grads, opt, max_norm)` (global-norm clip; returns the pre-clip norm) |
| **`LayerNorm` / `RmsNorm`** | `layernorm_init_f32/f64(mut pool, normalized_dim, eps)`, `rmsnorm_init_f32/f64(mut pool, normalized_dim, eps)`, `layernorm_from_params`, `rmsnorm_from_weight`, `layernorm_bind`, `rmsnorm_bind`, `layernorm_forward`, `rmsnorm_forward`, `layernorm_eval`, `rmsnorm_eval` |
| **`Embedding`** | `embedding_init_f32/f64(mut pool, vocab_size, embed_dim)` (`needs { std.sys.Random }`), `embedding_from_weight`, `embedding_bind`, `embedding_forward(mut pool, mut tape, ev, indices_shape, indices)`, `embedding_eval` |
| **`MultiHeadAttention`** | `mha_init_f32/f64`, `mha_init_no_bias_f32/f64` (`needs { std.sys.Random }`), `mha_from_linears`, `mha_bind`, `mha_forward`, `mha_forward_masked`, `mha_eval`, `mha_eval_masked` |
| **`TransformerBlock`** | `transformer_block_init_f32/f64(mut pool, embed_dim, num_heads, mlp_hidden_dim, norm_kind, has_bias, eps)` (`needs { std.sys.Random }`; `norm_kind` is `NormKind::LayerNorm` or `NormKind::RmsNorm`), `transformer_block_from_parts_ln`, `transformer_block_from_parts_rms`, `transformer_block_bind`, `transformer_block_forward`, `transformer_block_forward_masked`, `transformer_block_eval`, `transformer_block_eval_masked` |
| **Optimizer Registration for v0.2 Layers** | `sgd_add_{layernorm,rmsnorm,embedding,mha,transformer_block}` and `adamw_add_{layernorm,rmsnorm,embedding,mha,transformer_block}` |

---

## 6. Checkpoints (`BSPK` v1)

| Group | Functions |
| :--- | :--- |
| **Build Checkpoint** | `checkpoint_new()`, `checkpoint_add_tensor`, `checkpoint_add_meta_u64`, `checkpoint_add_linear`, `checkpoint_add_adamw`, `checkpoint_add_sgd` |
| **Read Checkpoint** | `checkpoint_get_tensor`, `checkpoint_get_meta_u64`, `checkpoint_get_linear`, `checkpoint_restore_adamw_param`, `checkpoint_restore_adamw_linear`, `checkpoint_restore_sgd_param`, `checkpoint_restore_sgd_linear` |
| **In-Memory Codec** | `encode_checkpoint(pool, ckpt) -> Vec<u8>`, `decode_checkpoint(mut pool, raw) -> Checkpoint` (pure, no `Fs`) |
| **Disk I/O (`needs { std.sys.Fs }`)** | `save_checkpoint(pool, path, ckpt)`, `load_checkpoint(mut pool, path)` (atomic write + SHA-256 verification) |
| **Layer Records (v0.2)** | `checkpoint_add_{layernorm,rmsnorm,embedding,mha,transformer_block}` and matching `checkpoint_get_{layernorm,rmsnorm,embedding,mha,transformer_block}` |
