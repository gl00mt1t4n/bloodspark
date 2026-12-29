# Changelog

All notable changes to **BloodSpark** are documented in this file.
This project follows pre-`1.0` [Semantic Versioning](https://semver.org/) (`0.MINOR.PATCH`).

## [0.1.2](https://github.com/gl00mt1t4n/bloodspark/compare/v0.1.1...v0.1.2) (2026-12-29)


### Performance Improvements

* **losses:** fuse Huber, SmoothL1, and L1 losses and lean up core hot paths ([#13](https://github.com/gl00mt1t4n/bloodspark/issues/13)) ([b681e64](https://github.com/gl00mt1t4n/bloodspark/commit/b681e6432ed01ec7ea06478dd7b38d69bce3e078))

## [0.1.1](https://github.com/gl00mt1t4n/bloodspark/compare/v0.1.0...v0.1.1) (2026-12-29)


### Features

* **api:** restore and export pool_dtype, pool_len, sgd_with_capacity, and adamw_with_capacity ([5d9276e](https://github.com/gl00mt1t4n/bloodspark/commit/5d9276eed4bb218cbbc2d5fd4a07c1f186a8eb68))
* **autograd:** add closure-based fails-E generic gradcheck_fn_f64 ([3455f17](https://github.com/gl00mt1t4n/bloodspark/commit/3455f1710f2803ad9b0fd55eeceec88273168b95))
* **core:** add *_like, rand, arange, eye, item, and var_detach helpers ([bcb1707](https://github.com/gl00mt1t4n/bloodspark/commit/bcb17079a0fd1cfcd44bdab814cef8891378a6f2))
* **core:** match PyTorch computeStride zero-copy view compatibility ([ec8e757](https://github.com/gl00mt1t4n/bloodspark/commit/ec8e7572fc8213389a0b0248561930f6d5d3ee0f))


### Bug Fixes

* **core:** guard layout_slice against u64 overflow and add compute_numel_checked ([f19cdad](https://github.com/gl00mt1t4n/bloodspark/commit/f19cdad7d8a37ce65976c971d6ae294ecfe648a5))
* **core:** guard pool_reset atomically and add pool_reset_checked ([f7f8fd0](https://github.com/gl00mt1t4n/bloodspark/commit/f7f8fd06c2b63ade3e9d8361f8defa09a8123e23))
* **core:** match PyTorch empty-dim strides and reject Inf in arange ([2e5f491](https://github.com/gl00mt1t4n/bloodspark/commit/2e5f491848cc777906e42dd38ed84b6463e793e1))
* **ops:** preserve IEEE-754 NaN lanes in simd_exp_f32x8 ([9404cea](https://github.com/gl00mt1t4n/bloodspark/commit/9404ceab4a35c674c4b55bff2d6d57f8c673d10c))
* **ops:** propagate IEEE-754 NaN in relu and max/max_axis kernels ([76402a9](https://github.com/gl00mt1t4n/bloodspark/commit/76402a90f1e42831b2975bd270902b20193e2fdc))


### Performance Improvements

* **core:** write tensor_randn_f32/f64 directly into StoragePool slab ([fd38c7d](https://github.com/gl00mt1t4n/bloodspark/commit/fd38c7d3421c58657f1c3fed28f7d39c53ea305f))

## [Unreleased]

## [0.1.0] - 2026-12-28

First public release of **BloodSpark** (tested on **Blood `0.0.23`**).

### Added
- **Core N-D Tensor Engine (`src/core/`):**
  - Unified strided `Tensor` (`shape`, `strides`, `offset`, `f32`/`f64`) with zero-copy `transpose`, `permute`, `slice`, `broadcast_to`, `view`, `unsqueeze`, and `squeeze`.
  - Generational flat-slab arena `StoragePool` with `O(1)` `pool_mark`/`pool_reset` and stale-handle detection.
  - Stateful `bloodspark.rng.SeededRandom(seed)` (`std.sys.Random` effect layer) for bit-exact deterministic replay.
- **Pure-Blood AVX2 SIMD Ops (`src/ops/`):**
  - `6×16` AVX2 FMA GEMM with 8 KB L1-resident `B`-panel packing and automatic zero-copy 2D `NN`/`NT`/`TN`/`TT` dispatch, plus full 1D/batched N-D `matmul`.
  - 8-wide `f32x8` polynomial `exp`/`sigmoid`/`silu`/`softmax`/`log_softmax`, `4×` unrolled elementwise/bias/ReLU kernels, and reductions (`sum`, `mean`, `max`, `argmax_axis`).
- **Arena Reverse-Mode Autograd (`src/autograd/`):**
  - Zero-alloc `Tape` and `GradStore` with `O(leaves)` weight-tying leaf deduplication and full VJPs across elemwise, unary, reductions, activations, softmax, batched/1D matmul, and view ops (`transpose`, `permute`, `slice`, `reshape`, `unsqueeze`, `squeeze`).
  - Reusable `f64` central finite-difference grad-checker integrated with `pkg/verify`.
- **Neural Layers, Losses, Optimizers & Checkpoints (`src/nn/`, `src/io/`):**
  - Validated `Linear` (biased, bias-free, and tape-free `linear_eval`).
  - Fused 1-pass `cross_entropy_indices` (arbitrary rank `>= 1`), 1-pass SIMD `mse_loss`, plus `l1_loss`, `huber_loss`, and `smooth_l1_loss`.
  - Multi-parameter `Sgd` (with momentum) and decoupled `AdamW` with zero-alloc `*_step_tape` updates.
  - Atomic SHA-256 verified `BSPK` v1 binary checkpoints (`needs { std.sys.Fs }`) supporting full train → save → reload → bit-exact resume.
- **Flat Root API (`lib.blood`):** Single `bloodspark.*` namespace covering storage, tensors, autograd, layers, losses, optimizers, and checkpoints.
- **Runnable Pure-Blood Examples & Benchmarks (`examples/`, `benchmarks/`):**
  - [examples/regression.blood](./examples/regression.blood): linear + nonlinear sine MLP + bit-exact seeded replay.
  - [examples/mnist.blood](./examples/mnist.blood): pure-Blood IDX parser + 5-epoch `784 → 128 → 10` MNIST training (**`97.26%`** held-out accuracy in **`5.21 s`**, `#1` vs. NumPy, PyTorch CPU, and Rust `candle`).
  - [scripts/verify_release.sh](./scripts/verify_release.sh): deterministic 5-check release & toolchain verification gate (`120/120` release tests, `0` lint findings, `.Git` consumer smoke test).
