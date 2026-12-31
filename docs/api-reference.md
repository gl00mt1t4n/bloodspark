# API Reference (`bloodspark.*`)

> [!NOTE]
> BloodSpark exposes a flat root namespace in [`lib.blood`](../lib.blood) (`bloodspark.<fn>`). This page is a task-grouped quick reference for `v0.1.2`. For full parameter/error signatures, inspect [`lib.blood`](../lib.blood); for PyTorch parity details and missing kwargs, see [`COVERAGE.md`](./COVERAGE.md). <!-- x-release-please-version -->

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
| **Materializing Layout Ops** | `contiguous(mut pool, t)`, `reshape(mut pool, t, new_dims)` |

---

## 3. Eager Math Ops

All eager ops take `mut pool: StoragePool` (except `argmax` / `argmax_axis*`, which read `pool` immutably) and support both `f32` and `f64`.

| Group | Functions |
| :--- | :--- |
| **Elementwise (N-D broadcast)** | `add`, `sub`, `mul`, `div` |
| **Unary & Scalar** | `neg`, `abs`, `sqrt`, `exp`, `log`, `add_scalar_f32`, `add_scalar_f64`, `mul_scalar_f32`, `mul_scalar_f64` |
| **Activations** | `relu`, `sigmoid`, `tanh`, `silu`, `softmax(mut pool, x, axis)`, `log_softmax(mut pool, x, axis)` |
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

> Zero-copy view ops (`var_transpose`, `var_permute`, `var_slice`, `var_broadcast_to`, `var_unsqueeze`, `var_squeeze`) take `mut tape` without `mut pool`, enforcing zero allocation at the type level.

---

## 5. Layers, Losses & Optimizers

| Group | Functions |
| :--- | :--- |
| **`Linear` Layer** | `linear_init_f32`, `linear_init_f64`, `linear_init_no_bias_f32`, `linear_init_no_bias_f64`, `linear_from_tensors`, `linear_from_weight`, `linear_bind`, `linear_forward`, `linear_eval` (tape-free inference) |
| **Losses (scalar-reduced `Var`)** | `mse_loss`, `l1_loss`, `huber_loss`, `smooth_l1_loss`, `cross_entropy_loss` (soft targets), `cross_entropy_indices` (class indices `[u64]`) |
| **Losses (unreduced elementwise `Var`)** | `huber_loss_elementwise`, `smooth_l1_loss_elementwise` |
| **`Sgd` Optimizer** | `sgd_default(lr)`, `sgd_new`, `sgd_with_capacity`, `sgd_add_param`, `sgd_add_linear`, `sgd_step_tape` |
| **`AdamW` Optimizer** | `adamw_default(lr)`, `adamw_new`, `adamw_with_capacity`, `adamw_add_param`, `adamw_add_linear`, `adamw_step_tape` |

*(Note: `RMSNorm` and `LayerNorm` — along with `adamw_add_param_no_decay`, norm optimizer helpers, and norm checkpoint helpers — are now exported in [`lib.blood`](../lib.blood) on `main` for the upcoming `v0.2` release.)*

---

## 6. Checkpoints (`BSPK` v1)

| Group | Functions |
| :--- | :--- |
| **Build Checkpoint** | `checkpoint_new()`, `checkpoint_add_tensor`, `checkpoint_add_meta_u64`, `checkpoint_add_linear`, `checkpoint_add_adamw`, `checkpoint_add_sgd` |
| **Read Checkpoint** | `checkpoint_get_tensor`, `checkpoint_get_meta_u64`, `checkpoint_get_linear`, `checkpoint_restore_adamw_param`, `checkpoint_restore_adamw_linear`, `checkpoint_restore_sgd_param`, `checkpoint_restore_sgd_linear` |
| **In-Memory Codec** | `encode_checkpoint(pool, ckpt) -> Vec<u8>`, `decode_checkpoint(mut pool, raw) -> Checkpoint` (pure, no `Fs`) |
| **Disk I/O (`needs { std.sys.Fs }`)** | `save_checkpoint(pool, path, ckpt)`, `load_checkpoint(mut pool, path)` (atomic write + SHA-256 verification) |
