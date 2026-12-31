# Source Architecture Index (`src/`)

BloodSpark's runtime library is 100% pure Blood with zero external runtime dependencies.

## Entrypoint
- [`../lib.blood`](../lib.blood) — Flat public API surface (`bloodspark.*`) re-exposing storage, tensors, ops, autograd, layers, losses, optimizers, and checkpoints.

## Subsystems

| Directory | Namespace | Responsibility | Key Files |
| :--- | :--- | :--- | :--- |
| **`src/core/`** | `bloodspark.{layout,storage,tensor,rng}` | N-D strided layout, arena memory pool, tensor views, deterministic RNG | `layout.blood`, `storage.blood`, `tensor.blood`, `rng.blood` |
| **`src/ops/`** | `bloodspark.ops.{elemwise,unary,reduce,activation,matmul}` | Pure-Blood AVX2 SIMD compute kernels (`f32`/`f64`) | `elemwise.blood`, `unary.blood`, `reduce.blood`, `activation.blood`, `matmul.blood` |
| **`src/autograd/`** | `bloodspark.autograd`, `bloodspark.autograd.{reduce_act,matmul_view}`, `bloodspark.gradcheck` | Reverse-mode Wengert tape, gradient store, VJPs, `f64` grad-checker | `tape.blood`, `reduce_act.blood`, `matmul_view.blood`, `gradcheck.blood` |
| **`src/nn/`** | `bloodspark.{nn,losses,optim}` | Neural network layers, fused losses, multi-param optimizers | `linear.blood`, `losses.blood`, `optim.blood` |
| **`src/io/`** | `bloodspark.io` | Atomic SHA-256 verified `BSPK` v1 binary checkpoints (`needs { std.sys.Fs }`) | `checkpoint.blood` |

## Dataflow & Memory Model

```text
StoragePool (flat f32/f64 arena slab)
   └── Tensor { id: StorageId, dtype, layout: Layout(shape, strides, offset) }
         └── Tape (Wengert DAG, O(leaves) param dedup) -> Var
               └── tape_backward_into -> GradStore -> adamw_step_tape / sgd_step_tape
                     └── pool_reset(mut pool, mark)  // O(1) reclaim, 0 heap allocs/step
```

## Testing Layout
Every module's unit tests live in [`../tests/unit/`](../tests/unit/) mirroring `src/` (e.g., `tests/unit/ops/matmul_tests.blood`), and cross-module integration/oracle/invariant tests live in [`../tests/`](../tests/). Blood places `*_tests.blood` files in its `.Test` batch so downstream `.Git` consumers skip them automatically.
