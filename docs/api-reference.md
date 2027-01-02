# API Reference (`bloodspark.*`)

> [!NOTE]
> Auto-generated from [`lib.blood`](../lib.blood) by `python3 scripts/gen_api_docs.py --update`. Do not edit by hand.

Flat root public API reference for `v0.2.0` (253 functions across 13 sections). For PyTorch parity status and missing kwargs, see [`COVERAGE.md`](./COVERAGE.md). <!-- x-release-please-version -->

## Table of Contents

- [Library](#library) (1)
- [StoragePool Lifecycle](#storagepool-lifecycle) (7)
- [Tensor Constructors, Accessors & Zero-Copy Views](#tensor-constructors-accessors-zero-copy-views) (37)
- [Eager Tensor Compute Ops (Elemwise, Unary, Reductions, Activations, MatMul)](#eager-tensor-compute-ops-elemwise-unary-reductions-activations-matmul) (31)
- [Autograd Tape, GradStore & Differentiable `var_*` Ops](#autograd-tape-gradstore-differentiable-var_-ops) (61)
- [Linear Layers](#linear-layers) (9)
- [Losses](#losses) (8)
- [Normalization Layers (`RMSNorm` & `LayerNorm`)](#normalization-layers-rmsnorm-layernorm) (12)
- [Optimizers](#optimizers) (17)
- [Checkpoint I/O](#checkpoint-io) (13)
- [Embedding (`bloodspark.nn.Embedding`) & its optimizer/checkpoint helpers](#embedding-bloodsparknnembedding-its-optimizercheckpoint-helpers) (18)
- [Attention (bloodspark.nn.attention, bloodspark.nn.optim, bloodspark.io.checkpoint)](#attention-bloodsparknnattention-bloodsparknnoptim-bloodsparkiocheckpoint) (23)
- [Pre-Norm TransformerBlock + gradient clipping + transformer checkpoint IO](#pre-norm-transformerblock-gradient-clipping-transformer-checkpoint-io) (16)

---

## Library

| Function | Signature | Effects |
| :--- | :--- | :--- |
| `version` | `() -> str` | — |

---

## StoragePool Lifecycle

| Function | Signature | Effects |
| :--- | :--- | :--- |
| `pool_new` | `() -> StoragePool` | — |
| `pool_with_capacity` | `(entries_cap: u64, f32_cap: u64, f64_cap: u64) -> StoragePool` | — |
| `pool_mark` | `(pool: StoragePool) -> StorageMark` | — |
| `pool_reset` | `(mut pool: StoragePool, mark: StorageMark)` | — |
| `pool_reset_checked` | `(mut pool: StoragePool, mark: StorageMark)` | `fails { InvalidStorageMark }` |
| `pool_dtype` | `(pool: StoragePool, id: StorageId) -> DType` | `fails { InvalidStorageId }` |
| `pool_len` | `(pool: StoragePool, id: StorageId) -> u64` | `fails { InvalidStorageId }` |

---

## Tensor Constructors, Accessors & Zero-Copy Views

| Function | Signature | Effects |
| :--- | :--- | :--- |
| `zeros_f32` | `(mut pool: StoragePool, dims: [u64]) -> Tensor` | `fails { RankOverflow }` |
| `zeros_f64` | `(mut pool: StoragePool, dims: [u64]) -> Tensor` | `fails { RankOverflow }` |
| `ones_f32` | `(mut pool: StoragePool, dims: [u64]) -> Tensor` | `fails { RankOverflow }` |
| `ones_f64` | `(mut pool: StoragePool, dims: [u64]) -> Tensor` | `fails { RankOverflow }` |
| `full_f32` | `(mut pool: StoragePool, dims: [u64], val: f32) -> Tensor` | `fails { RankOverflow }` |
| `full_f64` | `(mut pool: StoragePool, dims: [u64], val: f64) -> Tensor` | `fails { RankOverflow }` |
| `from_slice_f32` | `(mut pool: StoragePool, dims: [u64], data: [f32]) -> Tensor` | `fails { RankOverflow, DataLengthMismatch }` |
| `from_slice_f64` | `(mut pool: StoragePool, dims: [u64], data: [f64]) -> Tensor` | `fails { RankOverflow, DataLengthMismatch }` |
| `randn_f32` | `(mut pool: StoragePool, dims: [u64]) -> Tensor` | `needs { Random }`<br>`fails { RankOverflow, Errno }` |
| `randn_f64` | `(mut pool: StoragePool, dims: [u64]) -> Tensor` | `needs { Random }`<br>`fails { RankOverflow, Errno }` |
| `rand_f32` | `(mut pool: StoragePool, dims: [u64]) -> Tensor` | `needs { Random }`<br>`fails { RankOverflow, Errno }` |
| `rand_f64` | `(mut pool: StoragePool, dims: [u64]) -> Tensor` | `needs { Random }`<br>`fails { RankOverflow, Errno }` |
| `zeros_like` | `(mut pool: StoragePool, t: Tensor) -> Tensor` | — |
| `ones_like` | `(mut pool: StoragePool, t: Tensor) -> Tensor` | — |
| `full_like` | `(mut pool: StoragePool, t: Tensor, val: f64) -> Tensor` | — |
| `arange_f32` | `(mut pool: StoragePool, start: f32, end: f32, step: f32) -> Tensor` | `fails { InvalidRange }` |
| `arange_f64` | `(mut pool: StoragePool, start: f64, end: f64, step: f64) -> Tensor` | `fails { InvalidRange }` |
| `eye_f32` | `(mut pool: StoragePool, n: u64) -> Tensor` | — |
| `eye_f64` | `(mut pool: StoragePool, n: u64) -> Tensor` | — |
| `item_f32` | `(pool: StoragePool, t: Tensor) -> f32` | `fails { NonScalarTensor, InvalidStorageId, DtypeMismatch }` |
| `item_f64` | `(pool: StoragePool, t: Tensor) -> f64` | `fails { NonScalarTensor, InvalidStorageId, DtypeMismatch }` |
| `get_f32` | `(pool: StoragePool, t: Tensor, coords: [u64]) -> f32` | `fails { InvalidStorageId, DtypeMismatch, RankOverflow, IndexOutOfBounds }` |
| `get_f64` | `(pool: StoragePool, t: Tensor, coords: [u64]) -> f64` | `fails { InvalidStorageId, DtypeMismatch, RankOverflow, IndexOutOfBounds }` |
| `data_f32` | `(pool: StoragePool, t: Tensor) -> [f32]` | `fails { InvalidStorageId, DtypeMismatch, NonContiguousView }` |
| `data_f64` | `(pool: StoragePool, t: Tensor) -> [f64]` | `fails { InvalidStorageId, DtypeMismatch, NonContiguousView }` |
| `layout_clone` | `(l: Layout) -> Layout` | — |
| `tensor_alias` | `(t: Tensor) -> Tensor` | — |
| `transpose` | `(t: Tensor, d0: u64, d1: u64) -> Tensor` | `fails { AxisOutOfBounds }` |
| `permute` | `(t: Tensor, order: [u64]) -> Tensor` | `fails { InvalidPermute }` |
| `slice` | `(t: Tensor, axis: u64, start: u64, len: u64, step: u64) -> Tensor` | `fails { AxisOutOfBounds, SliceOutOfBounds }` |
| `broadcast_to` | `(t: Tensor, target: [u64]) -> Tensor` | `fails { RankOverflow, BroadcastIncompatible }` |
| `view` | `(t: Tensor, new_dims: [u64]) -> Tensor` | `fails { RankOverflow, ShapeMismatch, NonContiguousView }` |
| `unsqueeze` | `(t: Tensor, axis: u64) -> Tensor` | `fails { RankOverflow, AxisOutOfBounds }` |
| `squeeze` | `(t: Tensor, axis: u64) -> Tensor` | `fails { AxisOutOfBounds, CannotSqueezeNonUnitDim }` |
| `contiguous` | `(mut pool: StoragePool, t: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch }` |
| `tensor_clone` | `(mut pool: StoragePool, t: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch }` |
| `reshape` | `(mut pool: StoragePool, t: Tensor, new_dims: [u64]) -> Tensor` | `fails { RankOverflow, ShapeMismatch, InvalidStorageId, DtypeMismatch }` |

---

## Eager Tensor Compute Ops (Elemwise, Unary, Reductions, Activations, MatMul)

| Function | Signature | Effects |
| :--- | :--- | :--- |
| `add` | `(mut pool: StoragePool, a: Tensor, b: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, BroadcastIncompatible }` |
| `sub` | `(mut pool: StoragePool, a: Tensor, b: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, BroadcastIncompatible }` |
| `mul` | `(mut pool: StoragePool, a: Tensor, b: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, BroadcastIncompatible }` |
| `div` | `(mut pool: StoragePool, a: Tensor, b: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, BroadcastIncompatible }` |
| `neg` | `(mut pool: StoragePool, x: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch }` |
| `abs` | `(mut pool: StoragePool, x: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch }` |
| `sqrt` | `(mut pool: StoragePool, x: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch }` |
| `exp` | `(mut pool: StoragePool, x: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch }` |
| `log` | `(mut pool: StoragePool, x: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch }` |
| `add_scalar_f32` | `(mut pool: StoragePool, x: Tensor, s: f32) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch }` |
| `add_scalar_f64` | `(mut pool: StoragePool, x: Tensor, s: f64) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch }` |
| `mul_scalar_f32` | `(mut pool: StoragePool, x: Tensor, s: f32) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch }` |
| `mul_scalar_f64` | `(mut pool: StoragePool, x: Tensor, s: f64) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch }` |
| `sum` | `(mut pool: StoragePool, x: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch }` |
| `mean` | `(mut pool: StoragePool, x: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, EmptyReduction }` |
| `max` | `(mut pool: StoragePool, x: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, EmptyReduction }` |
| `argmax` | `(pool: StoragePool, x: Tensor) -> u64` | `fails { InvalidStorageId, DtypeMismatch, EmptyReduction }` |
| `sum_axis` | `(mut pool: StoragePool, x: Tensor, axis: u64, keepdim: bool) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, AxisOutOfBounds }` |
| `mean_axis` | `(mut pool: StoragePool, x: Tensor, axis: u64, keepdim: bool) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, AxisOutOfBounds, EmptyReduction }` |
| `max_axis` | `(mut pool: StoragePool, x: Tensor, axis: u64, keepdim: bool) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, AxisOutOfBounds, EmptyReduction }` |
| `argmax_axis` | `(pool: StoragePool, x: Tensor, axis: u64) -> Vec<u64>` | `fails { InvalidStorageId, DtypeMismatch, AxisOutOfBounds, EmptyReduction }` |
| `argmax_axis_into` | `(pool: StoragePool, x: Tensor, axis: u64, mut out: [u64])` | `fails { InvalidStorageId, DtypeMismatch, AxisOutOfBounds, ShapeMismatch, EmptyReduction }` |
| `relu` | `(mut pool: StoragePool, x: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch }` |
| `sigmoid` | `(mut pool: StoragePool, x: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch }` |
| `tanh` | `(mut pool: StoragePool, x: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch }` |
| `silu` | `(mut pool: StoragePool, x: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch }` |
| `gelu` | `(mut pool: StoragePool, x: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch }` |
| `gelu_tanh` | `(mut pool: StoragePool, x: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch }` |
| `softmax` | `(mut pool: StoragePool, x: Tensor, axis: u64) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, AxisOutOfBounds }` |
| `log_softmax` | `(mut pool: StoragePool, x: Tensor, axis: u64) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, AxisOutOfBounds }` |
| `matmul` | `(mut pool: StoragePool, a: Tensor, b: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible }` |

---

## Autograd Tape, GradStore & Differentiable `var_*` Ops

| Function | Signature | Effects |
| :--- | :--- | :--- |
| `tape_new` | `() -> Tape` | — |
| `tape_with_capacity` | `(cap: u64) -> Tape` | — |
| `tape_reset` | `(mut tape: Tape)` | — |
| `tape_len` | `(tape: Tape) -> u64` | — |
| `var_clone` | `(v: Var) -> Var` | — |
| `var_detach` | `(v: Var) -> Var` | — |
| `tape_param` | `(mut tape: Tape, t: Tensor) -> Var` | — |
| `tape_const` | `(mut tape: Tape, t: Tensor) -> Var` | — |
| `grad_store_new` | `() -> GradStore` | — |
| `grad_store_with_capacity` | `(cap: u64) -> GradStore` | — |
| `grad_has` | `(store: GradStore, v: Var) -> bool` | — |
| `grad_of` | `(store: GradStore, v: Var) -> Tensor` | `fails { MissingGrad }` |
| `tape_backward` | `(mut pool: StoragePool, tape: Tape, loss: Var) -> GradStore` | `fails { NonScalarBackward, InvalidNodeId, InvalidStorageId, DtypeMismatch, RankOverflow, AxisOutOfBounds, BroadcastIncompatible, CannotSqueezeNonUnitDim, MatmulShapeMismatch }` |
| `tape_backward_into` | `(mut pool: StoragePool, tape: Tape, loss: Var, mut store: GradStore)` | `fails { NonScalarBackward, InvalidNodeId, InvalidStorageId, DtypeMismatch, RankOverflow, AxisOutOfBounds, BroadcastIncompatible, CannotSqueezeNonUnitDim, MatmulShapeMismatch }` |
| `var_add` | `(mut pool: StoragePool, mut tape: Tape, a: Var, b: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch, BroadcastIncompatible }` |
| `var_sub` | `(mut pool: StoragePool, mut tape: Tape, a: Var, b: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch, BroadcastIncompatible }` |
| `var_mul` | `(mut pool: StoragePool, mut tape: Tape, a: Var, b: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch, BroadcastIncompatible }` |
| `var_div` | `(mut pool: StoragePool, mut tape: Tape, a: Var, b: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch, BroadcastIncompatible }` |
| `var_neg` | `(mut pool: StoragePool, mut tape: Tape, a: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch }` |
| `var_abs` | `(mut pool: StoragePool, mut tape: Tape, a: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch }` |
| `var_sqrt` | `(mut pool: StoragePool, mut tape: Tape, a: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch }` |
| `var_exp` | `(mut pool: StoragePool, mut tape: Tape, a: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch }` |
| `var_log` | `(mut pool: StoragePool, mut tape: Tape, a: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch }` |
| `var_add_scalar_f32` | `(mut pool: StoragePool, mut tape: Tape, a: Var, s: f32) -> Var` | `fails { InvalidStorageId, DtypeMismatch }` |
| `var_add_scalar_f64` | `(mut pool: StoragePool, mut tape: Tape, a: Var, s: f64) -> Var` | `fails { InvalidStorageId, DtypeMismatch }` |
| `var_mul_scalar_f32` | `(mut pool: StoragePool, mut tape: Tape, a: Var, s: f32) -> Var` | `fails { InvalidStorageId, DtypeMismatch }` |
| `var_mul_scalar_f64` | `(mut pool: StoragePool, mut tape: Tape, a: Var, s: f64) -> Var` | `fails { InvalidStorageId, DtypeMismatch }` |
| `var_sum` | `(mut pool: StoragePool, mut tape: Tape, a: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch }` |
| `var_mean` | `(mut pool: StoragePool, mut tape: Tape, a: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch, EmptyReduction }` |
| `var_max` | `(mut pool: StoragePool, mut tape: Tape, a: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch, EmptyReduction }` |
| `var_sum_axis` | `(mut pool: StoragePool, mut tape: Tape, a: Var, axis: u64, keepdim: bool) -> Var` | `fails { InvalidStorageId, DtypeMismatch, AxisOutOfBounds }` |
| `var_mean_axis` | `(mut pool: StoragePool, mut tape: Tape, a: Var, axis: u64, keepdim: bool) -> Var` | `fails { InvalidStorageId, DtypeMismatch, AxisOutOfBounds, EmptyReduction }` |
| `var_max_axis` | `(mut pool: StoragePool, mut tape: Tape, a: Var, axis: u64, keepdim: bool) -> Var` | `fails { InvalidStorageId, DtypeMismatch, AxisOutOfBounds, EmptyReduction }` |
| `var_relu` | `(mut pool: StoragePool, mut tape: Tape, a: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch }` |
| `var_sigmoid` | `(mut pool: StoragePool, mut tape: Tape, a: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch }` |
| `var_tanh` | `(mut pool: StoragePool, mut tape: Tape, a: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch }` |
| `var_silu` | `(mut pool: StoragePool, mut tape: Tape, a: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch }` |
| `var_gelu` | `(mut pool: StoragePool, mut tape: Tape, a: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch }` |
| `var_gelu_tanh` | `(mut pool: StoragePool, mut tape: Tape, a: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch }` |
| `var_softmax` | `(mut pool: StoragePool, mut tape: Tape, a: Var, axis: u64) -> Var` | `fails { InvalidStorageId, DtypeMismatch, AxisOutOfBounds }` |
| `var_log_softmax` | `(mut pool: StoragePool, mut tape: Tape, a: Var, axis: u64) -> Var` | `fails { InvalidStorageId, DtypeMismatch, AxisOutOfBounds }` |
| `triu` | `(mut pool: StoragePool, x: Tensor, diagonal: i64) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, InvalidTriangularRank }` |
| `tril` | `(mut pool: StoragePool, x: Tensor, diagonal: i64) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, InvalidTriangularRank }` |
| `causal_mask_f32` | `(mut pool: StoragePool, seq_len: u64) -> Tensor` | `fails { RankOverflow }` |
| `causal_mask_f64` | `(mut pool: StoragePool, seq_len: u64) -> Tensor` | `fails { RankOverflow }` |
| `masked_fill` | `(mut pool: StoragePool, x: Tensor, mask: Tensor, value: f64) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, BroadcastIncompatible }` |
| `var_masked_fill` | `(mut pool: StoragePool, mut tape: Tape, a: Var, mask: Tensor, value: f64) -> Var` | `fails { InvalidStorageId, DtypeMismatch, BroadcastIncompatible }` |
| `cat2` | `(mut pool: StoragePool, a: Tensor, b: Tensor, axis: u64) -> Tensor` | `fails { AxisOutOfBounds, ShapeMismatch, RankOverflow, InvalidStorageId, DtypeMismatch }` |
| `sample_greedy` | `(pool: StoragePool, logits: Tensor) -> u64` | `fails { InvalidSampleRank, EmptySampleLogits, NonFiniteLogits, InvalidStorageId }` |
| `sample_logits` | `(pool: StoragePool, logits: Tensor, temperature: f64, top_k: u64) -> u64` | `needs { Random }`<br>`fails { InvalidSampleRank, EmptySampleLogits, InvalidTemperature, NonFiniteLogits, InvalidStorageId, Errno }` |
| `var_cat2` | `(mut pool: StoragePool, mut tape: Tape, a: Var, b: Var, axis: u64) -> Var` | `fails { AxisOutOfBounds, ShapeMismatch, RankOverflow, InvalidStorageId, DtypeMismatch }` |
| `var_matmul` | `(mut pool: StoragePool, mut tape: Tape, a: Var, b: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible }` |
| `var_transpose` | `(mut tape: Tape, a: Var, d0: u64, d1: u64) -> Var` | `fails { AxisOutOfBounds }` |
| `var_permute` | `(mut tape: Tape, a: Var, order: [u64]) -> Var` | `fails { InvalidPermute }` |
| `var_slice` | `(mut tape: Tape, a: Var, axis: u64, start: u64, len: u64, step: u64) -> Var` | `fails { AxisOutOfBounds, SliceOutOfBounds }` |
| `var_reshape` | `(mut pool: StoragePool, mut tape: Tape, a: Var, new_dims: [u64]) -> Var` | `fails { RankOverflow, ShapeMismatch, InvalidStorageId, DtypeMismatch }` |
| `var_broadcast_to` | `(mut tape: Tape, a: Var, target: [u64]) -> Var` | `fails { RankOverflow, BroadcastIncompatible }` |
| `var_unsqueeze` | `(mut tape: Tape, a: Var, axis: u64) -> Var` | `fails { RankOverflow, AxisOutOfBounds }` |
| `var_squeeze` | `(mut tape: Tape, a: Var, axis: u64) -> Var` | `fails { AxisOutOfBounds, CannotSqueezeNonUnitDim }` |
| `gradcheck_default_config` | `() -> GradCheckConfig` | — |
| `gradcheck_fn_f64` | `(mut pool: StoragePool, mut tape: Tape, mut grads: GradStore, dims: [u64], x_data: [f64], cfg: GradCheckConfig, f: (mut StoragePool, mut Tape, Var) -> Var fails E) -> GradCheckReport` | `fails { E, NonScalarBackward, InvalidNodeId, MissingGrad, InvalidStorageId, DtypeMismatch, DataLengthMismatch, RankOverflow, AxisOutOfBounds, IndexOutOfBounds, BroadcastIncompatible, CannotSqueezeNonUnitDim, NonContiguousView, MatmulShapeMismatch }` |

---

## Linear Layers

| Function | Signature | Effects |
| :--- | :--- | :--- |
| `linear_init_f32` | `(mut pool: StoragePool, in_features: u64, out_features: u64) -> Linear` | `needs { Random }`<br>`fails { InvalidFeatureDim, RankOverflow, Errno }` |
| `linear_init_f64` | `(mut pool: StoragePool, in_features: u64, out_features: u64) -> Linear` | `needs { Random }`<br>`fails { InvalidFeatureDim, RankOverflow, Errno }` |
| `linear_init_no_bias_f32` | `(mut pool: StoragePool, in_features: u64, out_features: u64) -> Linear` | `needs { Random }`<br>`fails { InvalidFeatureDim, RankOverflow, Errno }` |
| `linear_init_no_bias_f64` | `(mut pool: StoragePool, in_features: u64, out_features: u64) -> Linear` | `needs { Random }`<br>`fails { InvalidFeatureDim, RankOverflow, Errno }` |
| `linear_from_tensors` | `(weight: Tensor, bias: Tensor) -> Linear` | `fails { InvalidFeatureDim, InvalidLinearShape, DtypeMismatch }` |
| `linear_from_weight` | `(weight: Tensor) -> Linear` | `fails { InvalidFeatureDim, InvalidLinearShape }` |
| `linear_bind` | `(mut tape: Tape, layer: Linear) -> LinearVars` | — |
| `linear_forward` | `(mut pool: StoragePool, mut tape: Tape, lv: LinearVars, x: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible }` |
| `linear_eval` | `(mut pool: StoragePool, layer: Linear, x: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible }` |

---

## Losses

| Function | Signature | Effects |
| :--- | :--- | :--- |
| `mse_loss` | `(mut pool: StoragePool, mut tape: Tape, pred: Var, target: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch, BroadcastIncompatible, EmptyReduction }` |
| `l1_loss` | `(mut pool: StoragePool, mut tape: Tape, pred: Var, target: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch, BroadcastIncompatible, EmptyReduction }` |
| `huber_loss_elementwise` | `(mut pool: StoragePool, mut tape: Tape, pred: Var, target: Var, delta: f64) -> Var` | `fails { InvalidLossDelta, InvalidStorageId, DtypeMismatch, BroadcastIncompatible }` |
| `huber_loss` | `(mut pool: StoragePool, mut tape: Tape, pred: Var, target: Var, delta: f64) -> Var` | `fails { InvalidLossDelta, InvalidStorageId, DtypeMismatch, BroadcastIncompatible, EmptyReduction }` |
| `smooth_l1_loss_elementwise` | `(mut pool: StoragePool, mut tape: Tape, pred: Var, target: Var, beta: f64) -> Var` | `fails { InvalidLossDelta, InvalidStorageId, DtypeMismatch, BroadcastIncompatible }` |
| `smooth_l1_loss` | `(mut pool: StoragePool, mut tape: Tape, pred: Var, target: Var, beta: f64) -> Var` | `fails { InvalidLossDelta, InvalidStorageId, DtypeMismatch, BroadcastIncompatible, EmptyReduction }` |
| `cross_entropy_loss` | `(mut pool: StoragePool, mut tape: Tape, logits: Var, target_probs: Var) -> Var` | `fails { InvalidLogitsRank, InvalidStorageId, DtypeMismatch, AxisOutOfBounds, BroadcastIncompatible, EmptyReduction }` |
| `cross_entropy_indices` | `(mut pool: StoragePool, mut tape: Tape, logits: Var, targets: [u64]) -> Var` | `fails { InvalidLogitsRank, TargetLengthMismatch, TargetIndexOutOfBounds, InvalidStorageId, DtypeMismatch, EmptyReduction }` |

---

## Normalization Layers (`RMSNorm` & `LayerNorm`)

| Function | Signature | Effects |
| :--- | :--- | :--- |
| `rmsnorm_init_f32` | `(mut pool: StoragePool, normalized_dim: u64, eps: f64) -> RmsNorm` | `fails { InvalidNormDim, InvalidNormEps, RankOverflow }` |
| `rmsnorm_init_f64` | `(mut pool: StoragePool, normalized_dim: u64, eps: f64) -> RmsNorm` | `fails { InvalidNormDim, InvalidNormEps, RankOverflow }` |
| `rmsnorm_from_weight` | `(weight: Tensor, eps: f64) -> RmsNorm` | `fails { InvalidNormDim, InvalidNormEps, InvalidNormShape }` |
| `rmsnorm_bind` | `(mut tape: Tape, layer: RmsNorm) -> RmsNormVars` | — |
| `rmsnorm_eval` | `(mut pool: StoragePool, layer: RmsNorm, x: Tensor) -> Tensor` | `fails { InvalidNormShape, InvalidStorageId, DtypeMismatch }` |
| `rmsnorm_forward` | `(mut pool: StoragePool, mut tape: Tape, rv: RmsNormVars, x: Var) -> Var` | `fails { InvalidNormShape, InvalidStorageId, DtypeMismatch }` |
| `layernorm_init_f32` | `(mut pool: StoragePool, normalized_dim: u64, eps: f64) -> LayerNorm` | `fails { InvalidNormDim, InvalidNormEps, RankOverflow }` |
| `layernorm_init_f64` | `(mut pool: StoragePool, normalized_dim: u64, eps: f64) -> LayerNorm` | `fails { InvalidNormDim, InvalidNormEps, RankOverflow }` |
| `layernorm_from_params` | `(weight: Tensor, bias: Tensor, eps: f64) -> LayerNorm` | `fails { InvalidNormDim, InvalidNormEps, InvalidNormShape, DtypeMismatch }` |
| `layernorm_bind` | `(mut tape: Tape, layer: LayerNorm) -> LayerNormVars` | — |
| `layernorm_eval` | `(mut pool: StoragePool, layer: LayerNorm, x: Tensor) -> Tensor` | `fails { InvalidNormShape, InvalidStorageId, DtypeMismatch }` |
| `layernorm_forward` | `(mut pool: StoragePool, mut tape: Tape, lv: LayerNormVars, x: Var) -> Var` | `fails { InvalidNormShape, InvalidStorageId, DtypeMismatch }` |

---

## Optimizers

| Function | Signature | Effects |
| :--- | :--- | :--- |
| `sgd_default` | `(lr: f64) -> SgdConfig` | — |
| `sgd_new` | `(cfg: SgdConfig) -> Sgd` | — |
| `sgd_with_capacity` | `(cfg: SgdConfig, cap: u64) -> Sgd` | — |
| `sgd_add_param` | `(mut pool: StoragePool, mut opt: Sgd, param: Tensor)` | `fails { RankOverflow, NonContiguousView }` |
| `sgd_add_linear` | `(mut pool: StoragePool, mut opt: Sgd, layer: Linear)` | `fails { RankOverflow, NonContiguousView }` |
| `sgd_add_rmsnorm` | `(mut pool: StoragePool, mut opt: Sgd, layer: RmsNorm)` | `fails { RankOverflow, NonContiguousView }` |
| `sgd_add_layernorm` | `(mut pool: StoragePool, mut opt: Sgd, layer: LayerNorm)` | `fails { RankOverflow, NonContiguousView }` |
| `sgd_step_tape` | `(mut pool: StoragePool, mut opt: Sgd, tape: Tape, grads: GradStore) -> u64` | `fails { InvalidStorageId, DtypeMismatch, NonContiguousView, ParamGradMismatch }` |
| `adamw_default` | `(lr: f64) -> AdamWConfig` | — |
| `adamw_new` | `(cfg: AdamWConfig) -> AdamW` | — |
| `adamw_with_capacity` | `(cfg: AdamWConfig, cap: u64) -> AdamW` | — |
| `adamw_add_param` | `(mut pool: StoragePool, mut opt: AdamW, param: Tensor)` | `fails { RankOverflow, NonContiguousView }` |
| `adamw_add_param_no_decay` | `(mut pool: StoragePool, mut opt: AdamW, param: Tensor)` | `fails { RankOverflow, NonContiguousView }` |
| `adamw_add_linear` | `(mut pool: StoragePool, mut opt: AdamW, layer: Linear)` | `fails { RankOverflow, NonContiguousView }` |
| `adamw_add_rmsnorm` | `(mut pool: StoragePool, mut opt: AdamW, layer: RmsNorm)` | `fails { RankOverflow, NonContiguousView }` |
| `adamw_add_layernorm` | `(mut pool: StoragePool, mut opt: AdamW, layer: LayerNorm)` | `fails { RankOverflow, NonContiguousView }` |
| `adamw_step_tape` | `(mut pool: StoragePool, mut opt: AdamW, tape: Tape, grads: GradStore) -> u64` | `fails { InvalidStorageId, DtypeMismatch, NonContiguousView, ParamGradMismatch }` |

---

## Checkpoint I/O

| Function | Signature | Effects |
| :--- | :--- | :--- |
| `checkpoint_new` | `() -> Checkpoint` | — |
| `checkpoint_add_tensor` | `(mut ckpt: Checkpoint, name: str, tensor: Tensor)` | — |
| `checkpoint_add_meta_u64` | `(mut ckpt: Checkpoint, key: str, value: u64)` | — |
| `checkpoint_add_linear` | `(mut ckpt: Checkpoint, prefix: str, layer: Linear)` | — |
| `checkpoint_add_rmsnorm` | `(mut ckpt: Checkpoint, prefix: str, layer: RmsNorm)` | — |
| `checkpoint_add_layernorm` | `(mut ckpt: Checkpoint, prefix: str, layer: LayerNorm)` | — |
| `checkpoint_get_rmsnorm` | `(ckpt: Checkpoint, prefix: str, eps: f64) -> RmsNorm` | `fails { MissingTensor, InvalidNormDim, InvalidNormEps, InvalidNormShape }` |
| `checkpoint_get_layernorm` | `(ckpt: Checkpoint, prefix: str, eps: f64) -> LayerNorm` | `fails { MissingTensor, InvalidNormDim, InvalidNormEps, InvalidNormShape, DtypeMismatch }` |
| `checkpoint_add_adamw` | `(mut ckpt: Checkpoint, prefix: str, opt: AdamW)` | — |
| `checkpoint_add_sgd` | `(mut ckpt: Checkpoint, prefix: str, opt: Sgd)` | — |
| `checkpoint_get_tensor` | `(ckpt: Checkpoint, name: str) -> Tensor` | `fails { MissingTensor }` |
| `checkpoint_get_meta_u64` | `(ckpt: Checkpoint, key: str) -> u64` | `fails { MissingMeta }` |
| `checkpoint_get_linear` | `(ckpt: Checkpoint, prefix: str) -> Linear` | `fails { MissingTensor, InvalidLinearCheckpoint }` |

---

## Embedding (`bloodspark.nn.Embedding`) & its optimizer/checkpoint helpers

| Function | Signature | Effects |
| :--- | :--- | :--- |
| `embedding_init_f32` | `(mut pool: StoragePool, vocab_size: u64, embed_dim: u64) -> Embedding` | `needs { Random }`<br>`fails { InvalidEmbeddingShape, RankOverflow, Errno, InvalidStorageId, DtypeMismatch }` |
| `embedding_init_f64` | `(mut pool: StoragePool, vocab_size: u64, embed_dim: u64) -> Embedding` | `needs { Random }`<br>`fails { InvalidEmbeddingShape, RankOverflow, Errno, InvalidStorageId, DtypeMismatch }` |
| `embedding_from_weight` | `(weight: Tensor) -> Embedding` | `fails { InvalidEmbeddingShape }` |
| `embedding_bind` | `(mut tape: Tape, layer: Embedding) -> EmbeddingVars` | — |
| `embedding_eval` | `(mut pool: StoragePool, layer: Embedding, indices_shape: [u64], indices: [u64]) -> Tensor` | `fails { InvalidEmbeddingShape, EmbeddingIndexOutOfBounds, EmbeddingIndicesMismatch, RankOverflow, InvalidStorageId, DtypeMismatch }` |
| `embedding_forward` | `(mut pool: StoragePool, mut tape: Tape, ev: EmbeddingVars, indices_shape: [u64], indices: [u64]) -> Var` | `fails { InvalidEmbeddingShape, EmbeddingIndexOutOfBounds, EmbeddingIndicesMismatch, RankOverflow, InvalidStorageId, DtypeMismatch }` |
| `sgd_add_embedding` | `(mut pool: StoragePool, mut opt: Sgd, layer: Embedding)` | `fails { RankOverflow, NonContiguousView }` |
| `adamw_add_embedding` | `(mut pool: StoragePool, mut opt: AdamW, layer: Embedding)` | `fails { RankOverflow, NonContiguousView }` |
| `checkpoint_add_embedding` | `(mut ckpt: Checkpoint, prefix: str, layer: Embedding)` | — |
| `checkpoint_get_embedding` | `(ckpt: Checkpoint, prefix: str) -> Embedding` | `fails { MissingTensor, InvalidEmbeddingShape }` |
| `checkpoint_restore_adamw_param` | `(ckpt: Checkpoint, prefix: str, mut opt: AdamW, param: Tensor)` | `fails { MissingTensor, MissingMeta, InvalidOptimizerCheckpoint }` |
| `checkpoint_restore_adamw_linear` | `(ckpt: Checkpoint, prefix: str, mut opt: AdamW, layer: Linear)` | `fails { MissingTensor, MissingMeta, InvalidOptimizerCheckpoint }` |
| `checkpoint_restore_sgd_param` | `(ckpt: Checkpoint, prefix: str, mut opt: Sgd, param: Tensor)` | `fails { MissingTensor, MissingMeta, InvalidOptimizerCheckpoint }` |
| `checkpoint_restore_sgd_linear` | `(ckpt: Checkpoint, prefix: str, mut opt: Sgd, layer: Linear)` | `fails { MissingTensor, MissingMeta, InvalidOptimizerCheckpoint }` |
| `encode_checkpoint` | `(pool: StoragePool, ckpt: Checkpoint) -> Vec<u8>` | `fails { DuplicateMetaKey, DuplicateTensorName, PayloadOverflow, InvalidStorageId, DtypeMismatch }` |
| `decode_checkpoint` | `(mut pool: StoragePool, raw: [u8]) -> Checkpoint` | `fails { InvalidMagic, UnsupportedVersion, TruncatedCheckpoint, ChecksumMismatch, InvalidDtypeTag, InvalidNameUtf8, DuplicateMetaKey, DuplicateTensorName, TrailingBytes, PayloadOverflow, RankOverflow }` |
| `save_checkpoint` | `(pool: StoragePool, path: str, ckpt: Checkpoint)` | `needs { Fs }`<br>`fails { IoError, DuplicateMetaKey, DuplicateTensorName, PayloadOverflow, InvalidStorageId, DtypeMismatch }` |
| `load_checkpoint` | `(mut pool: StoragePool, path: str) -> Checkpoint` | `needs { Fs }`<br>`fails { IoError, InvalidMagic, UnsupportedVersion, TruncatedCheckpoint, ChecksumMismatch, InvalidDtypeTag, InvalidNameUtf8, DuplicateMetaKey, DuplicateTensorName, TrailingBytes, PayloadOverflow, RankOverflow }` |

---

## Attention (bloodspark.nn.attention, bloodspark.nn.optim, bloodspark.io.checkpoint)

| Function | Signature | Effects |
| :--- | :--- | :--- |
| `sdpa` | `(mut pool: StoragePool, q: Tensor, k: Tensor, v: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible, AxisOutOfBounds }` |
| `sdpa_masked` | `(mut pool: StoragePool, q: Tensor, k: Tensor, v: Tensor, mask: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible, AxisOutOfBounds }` |
| `var_sdpa` | `(mut pool: StoragePool, mut tape: Tape, q: Var, k: Var, v: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible, AxisOutOfBounds }` |
| `sdpa_with_backend` | `(mut pool: StoragePool, q: Tensor, k: Tensor, v: Tensor, backend: SdpaBackend) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible, AxisOutOfBounds }` |
| `sdpa_masked_with_backend` | `(mut pool: StoragePool, q: Tensor, k: Tensor, v: Tensor, mask: Tensor, backend: SdpaBackend) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible, AxisOutOfBounds }` |
| `var_sdpa_with_backend` | `(mut pool: StoragePool, mut tape: Tape, q: Var, k: Var, v: Var, backend: SdpaBackend) -> Var` | `fails { InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible, AxisOutOfBounds }` |
| `var_sdpa_masked` | `(mut pool: StoragePool, mut tape: Tape, q: Var, k: Var, v: Var, mask: Tensor) -> Var` | `fails { InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible, AxisOutOfBounds }` |
| `var_sdpa_masked_with_backend` | `(mut pool: StoragePool, mut tape: Tape, q: Var, k: Var, v: Var, mask: Tensor, backend: SdpaBackend) -> Var` | `fails { InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible, AxisOutOfBounds }` |
| `mha_init_f32` | `(mut pool: StoragePool, embed_dim: u64, num_heads: u64) -> MultiHeadAttention` | `needs { Random }`<br>`fails { InvalidHeadDim, InvalidFeatureDim, RankOverflow, Errno }` |
| `mha_init_f64` | `(mut pool: StoragePool, embed_dim: u64, num_heads: u64) -> MultiHeadAttention` | `needs { Random }`<br>`fails { InvalidHeadDim, InvalidFeatureDim, RankOverflow, Errno }` |
| `mha_init_no_bias_f32` | `(mut pool: StoragePool, embed_dim: u64, num_heads: u64) -> MultiHeadAttention` | `needs { Random }`<br>`fails { InvalidHeadDim, InvalidFeatureDim, RankOverflow, Errno }` |
| `mha_init_no_bias_f64` | `(mut pool: StoragePool, embed_dim: u64, num_heads: u64) -> MultiHeadAttention` | `needs { Random }`<br>`fails { InvalidHeadDim, InvalidFeatureDim, RankOverflow, Errno }` |
| `mha_from_linears` | `(move q_proj: Linear, move k_proj: Linear, move v_proj: Linear, move o_proj: Linear, num_heads: u64) -> MultiHeadAttention` | `fails { InvalidHeadDim, InvalidProjectionShape }` |
| `mha_with_backend` | `(move layer: MultiHeadAttention, backend: SdpaBackend) -> MultiHeadAttention` | — |
| `mha_bind` | `(mut tape: Tape, layer: MultiHeadAttention) -> MhaVars` | — |
| `mha_forward` | `(mut pool: StoragePool, mut tape: Tape, mv: MhaVars, x: Var) -> Var` | `fails { InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible, AxisOutOfBounds, RankOverflow, ShapeMismatch, InvalidPermute }` |
| `mha_forward_masked` | `(mut pool: StoragePool, mut tape: Tape, mv: MhaVars, x: Var, mask: Tensor) -> Var` | `fails { InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible, AxisOutOfBounds, RankOverflow, ShapeMismatch, InvalidPermute }` |
| `mha_eval` | `(mut pool: StoragePool, layer: MultiHeadAttention, x: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible, AxisOutOfBounds, RankOverflow, ShapeMismatch, InvalidPermute }` |
| `mha_eval_masked` | `(mut pool: StoragePool, layer: MultiHeadAttention, x: Tensor, mask: Tensor) -> Tensor` | `fails { InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible, AxisOutOfBounds, RankOverflow, ShapeMismatch, InvalidPermute }` |
| `sgd_add_mha` | `(mut pool: StoragePool, mut opt: Sgd, layer: MultiHeadAttention)` | `fails { RankOverflow, NonContiguousView }` |
| `adamw_add_mha` | `(mut pool: StoragePool, mut opt: AdamW, layer: MultiHeadAttention)` | `fails { RankOverflow, NonContiguousView }` |
| `checkpoint_add_mha` | `(mut ckpt: Checkpoint, prefix: str, layer: MultiHeadAttention)` | — |
| `checkpoint_get_mha` | `(ckpt: Checkpoint, prefix: str) -> MultiHeadAttention` | `fails { MissingTensor, MissingMeta, InvalidLinearCheckpoint, InvalidHeadDim, InvalidProjectionShape }` |

---

## Pre-Norm TransformerBlock + gradient clipping + transformer checkpoint IO

| Function | Signature | Effects |
| :--- | :--- | :--- |
| `clip_grad_norm` | `(mut pool: StoragePool, tape: Tape, grads: GradStore, params: [Tensor], max_norm: f64) -> f64` | `fails { InvalidMaxNorm, InvalidStorageId, DtypeMismatch }` |
| `adamw_clip_grad_norm` | `(mut pool: StoragePool, tape: Tape, grads: GradStore, opt: AdamW, max_norm: f64) -> f64` | `fails { InvalidMaxNorm, InvalidStorageId, DtypeMismatch }` |
| `sgd_clip_grad_norm` | `(mut pool: StoragePool, tape: Tape, grads: GradStore, opt: Sgd, max_norm: f64) -> f64` | `fails { InvalidMaxNorm, InvalidStorageId, DtypeMismatch }` |
| `transformer_block_init_f32` | `(mut pool: StoragePool, embed_dim: u64, num_heads: u64, mlp_hidden_dim: u64, norm_kind: NormKind, has_bias: bool, eps: f64) -> TransformerBlock` | `needs { Random }`<br>`fails { InvalidTransformerConfig, InvalidNormDim, InvalidNormEps, InvalidHeadDim, InvalidFeatureDim, RankOverflow, Errno }` |
| `transformer_block_init_f64` | `(mut pool: StoragePool, embed_dim: u64, num_heads: u64, mlp_hidden_dim: u64, norm_kind: NormKind, has_bias: bool, eps: f64) -> TransformerBlock` | `needs { Random }`<br>`fails { InvalidTransformerConfig, InvalidNormDim, InvalidNormEps, InvalidHeadDim, InvalidFeatureDim, RankOverflow, Errno }` |
| `transformer_block_from_parts_ln` | `(move norm1: LayerNorm, move norm2: LayerNorm, move attn: MultiHeadAttention, move mlp_fc1: Linear, move mlp_fc2: Linear) -> TransformerBlock` | `fails { InvalidTransformerParts }` |
| `transformer_block_from_parts_rms` | `(move norm1: RmsNorm, move norm2: RmsNorm, move attn: MultiHeadAttention, move mlp_fc1: Linear, move mlp_fc2: Linear) -> TransformerBlock` | `fails { InvalidTransformerParts }` |
| `transformer_block_bind` | `(mut tape: Tape, block: TransformerBlock) -> TransformerBlockVars` | — |
| `transformer_block_forward` | `(mut pool: StoragePool, mut tape: Tape, bv: TransformerBlockVars, x: Var) -> Var` | `fails { InvalidNormShape, InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible, AxisOutOfBounds, RankOverflow, ShapeMismatch, InvalidPermute }` |
| `transformer_block_forward_masked` | `(mut pool: StoragePool, mut tape: Tape, bv: TransformerBlockVars, x: Var, mask: Tensor) -> Var` | `fails { InvalidNormShape, InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible, AxisOutOfBounds, RankOverflow, ShapeMismatch, InvalidPermute }` |
| `transformer_block_eval` | `(mut pool: StoragePool, block: TransformerBlock, x: Tensor) -> Tensor` | `fails { InvalidNormShape, InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible, AxisOutOfBounds, RankOverflow, ShapeMismatch, InvalidPermute }` |
| `transformer_block_eval_masked` | `(mut pool: StoragePool, block: TransformerBlock, x: Tensor, mask: Tensor) -> Tensor` | `fails { InvalidNormShape, InvalidStorageId, DtypeMismatch, MatmulShapeMismatch, BroadcastIncompatible, AxisOutOfBounds, RankOverflow, ShapeMismatch, InvalidPermute }` |
| `sgd_add_transformer_block` | `(mut pool: StoragePool, mut opt: Sgd, block: TransformerBlock)` | `fails { RankOverflow, NonContiguousView }` |
| `adamw_add_transformer_block` | `(mut pool: StoragePool, mut opt: AdamW, block: TransformerBlock)` | `fails { RankOverflow, NonContiguousView }` |
| `checkpoint_add_transformer_block` | `(mut ckpt: Checkpoint, prefix: str, block: TransformerBlock)` | — |
| `checkpoint_get_transformer_block` | `(ckpt: Checkpoint, prefix: str) -> TransformerBlock` | `fails { MissingTensor, MissingMeta, InvalidLinearCheckpoint, InvalidHeadDim, InvalidProjectionShape, InvalidNormDim, InvalidNormEps, InvalidNormShape, DtypeMismatch, InvalidTransformerParts }` |
