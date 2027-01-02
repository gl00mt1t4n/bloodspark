# Getting Started

> [!WARNING]
> BloodSpark is **pre-`1.0` and actively changing**. Expect breaking API changes between minor releases and do not use it in production apps.

This guide covers the core concepts needed to write tensor math and training loops in BloodSpark.

---

## 1. Install

Requires [Blood `0.0.23`](https://blood-lang.org) and Clang 16+. Add BloodSpark to your Blood package:

```sh
blood pkg add github:gl00mt1t4n/bloodspark@v0.2.0 --caps Fs,Random # x-release-please-version
```

- `--caps Fs,Random` grants filesystem and RNG access for `BSPK` checkpoints (`save_checkpoint` / `load_checkpoint`) and random weight initialization (`randn_*`, `linear_init_*`).
- Pure tensor math and autograd request **no** host capabilities.

---

## 2. Core Mental Model

BloodSpark avoids garbage collection and per-tensor heap allocations by splitting tensor state into four explicit pieces:

1. **`StoragePool` (the memory arena).** Holds flat `f32` and `f64` slabs. You allocate model weights once, call `pool_mark(pool)`, run a training step, and call `pool_reset(mut pool, mark)` to reclaim all temporary activations and gradients in `O(1)` with **zero heap allocations**.
2. **`Tensor` (a lightweight view handle).** A small value holding a `StorageId`, `DType` (`F32` or `F64`), and strided `Layout` (`shape`, `strides`, `offset`, up to `MAX_RANK = 8`). View ops (`transpose`, `permute`, `slice`, `view`, `unsqueeze`, `squeeze`, `broadcast_to`) return a new `Tensor` sharing the same slab with zero copying.
3. **`Tape` & `Var` (reverse-mode autograd).** Wrap tensors into `Var` handles via `tape_param` (differentiable leaf) or `tape_const` (non-differentiable input), run `var_*` ops, then call `tape_backward_into(mut pool, tape, loss, mut grads)?`. Call `tape_reset(mut tape)` at the start of each step.
4. **`GradStore` & Optimizers (`Sgd`, `AdamW`).** `GradStore` holds the gradients produced by `tape_backward_into`. Optimizers (`sgd_step_tape`, `adamw_step_tape`) update registered parameters in place.

---

## 3. First Training Loop (Zero-Allocation Steady State)

```rust
namespace quickstart

test "train a 1-layer linear model" {
    // 1. Pre-allocate arena, tape, and gradient store once.
    let pool = bloodspark.pool_with_capacity(64, 4096, 256)
    let tape = bloodspark.tape_with_capacity(32)
    let grads = bloodspark.grad_store_with_capacity(32)

    // 2. Allocate persistent data, weights, and optimizer state below the mark.
    let x = bloodspark.from_slice_f32(mut pool, [4, 1], [0.0, 1.0, 2.0, 3.0])?
    let y = bloodspark.from_slice_f32(mut pool, [4, 1], [1.0, 3.0, 5.0, 7.0])?
    let layer = provide { bloodspark.rng.SeededRandom(42) } {
        bloodspark.linear_init_f32(mut pool, 1, 1)?
    }
    let opt = bloodspark.adamw_new(bloodspark.adamw_default(0.05))
    bloodspark.adamw_add_linear(mut pool, mut opt, layer)?

    // 3. Snapshot the arena watermark after persistent state is created.
    let mark = bloodspark.pool_mark(pool)

    for _ in 0..300 {
        bloodspark.tape_reset(mut tape)
        let l = bloodspark.linear_bind(mut tape, layer)
        let xv = bloodspark.tape_const(mut tape, x)
        let yv = bloodspark.tape_const(mut tape, y)

        let pred = bloodspark.linear_forward(mut pool, mut tape, l, xv)?
        let loss = bloodspark.mse_loss(mut pool, mut tape, pred, yv)?
        bloodspark.tape_backward_into(mut pool, tape, loss, mut grads)?
        let _ = bloodspark.adamw_step_tape(mut pool, mut opt, tape, grads)?

        // 4. Reclaim all per-step activations and gradients in O(1).
        bloodspark.pool_reset(mut pool, mark)
    }

    // 5. Tape-free inference after training.
    let eval_pred = bloodspark.linear_eval(mut pool, layer, x)?
    assert bloodspark.get_f32(pool, eval_pred, [3, 0])? > 6.9
}
```

> [!TIP]
> **Deterministic RNG:** Wrapping weight initialization in `provide { bloodspark.rng.SeededRandom(seed) } { ... }` replaces OS randomness with a deterministic ChaCha-style stream for bit-identical runs.

---

## 4. Saving & Loading Checkpoints (`BSPK` v1)

Checkpoints are written atomically with a SHA-256 integrity digest and require `std.sys.Fs`:

```rust
let ckpt = bloodspark.checkpoint_new()
bloodspark.checkpoint_add_linear(mut ckpt, "fc1", layer)
bloodspark.checkpoint_add_adamw(mut ckpt, "opt", opt)
bloodspark.checkpoint_add_meta_u64(mut ckpt, "epoch", 5)
bloodspark.save_checkpoint(pool, "model.bspk", ckpt)?

// Reload later:
let loaded = bloodspark.load_checkpoint(mut pool, "model.bspk")?
let fc1 = bloodspark.checkpoint_get_linear(loaded, "fc1")?
let epoch = bloodspark.checkpoint_get_meta_u64(loaded, "epoch")?
```

See [`examples/mnist.blood`](../examples/mnist.blood) for a full end-to-end training, evaluation, and checkpoint reload example.

---

## 5. Key Differences from PyTorch & Common Errors

If you are coming from PyTorch or NumPy, keep these contracts in mind:

- **`f32` and `f64` only:** No mixed-dtype auto-promotion (`a.dtype != b.dtype` fails with `DtypeMismatch`). Integer targets (such as class labels for `cross_entropy_indices`) are passed as Blood slices `[u64]`.
- **Unsigned axes & `MAX_RANK = 8`:** All `axis`, `d0`/`d1`, and `new_dims` parameters are `u64` — negative axis indexing (`-1`) and inferred `-1` dimensions in `view`/`reshape` are not supported.
- **No silent `NaN` on invalid reductions:** `mean` / `mean_axis` on an empty tensor returns `EmptyReduction`, and `axis=0` on a 0-D scalar returns `AxisOutOfBounds`.
- **Epoch-guarded handles:** Reusing a `StorageMark` after resetting past it (`pool_reset_checked` → `InvalidStorageMark`) or passing a `Var` created before `tape_reset` (`InvalidNodeId`) fails explicitly rather than silently aliasing memory.
- **Shallow `tensor_alias`:** `bloodspark.tensor_alias(t)` copies only the view handle (sharing the underlying `StorageId`), not the backing data. Use `bloodspark.tensor_clone(mut pool, t)?` for independent row-major storage. `contiguous` may reuse the original storage.

For the full list of API functions, see [`api-reference.md`](./api-reference.md). For exact op-by-op PyTorch parity, see [`COVERAGE.md`](./COVERAGE.md).
