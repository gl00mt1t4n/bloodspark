# Changelog

All notable changes to **BloodSpark** are documented in this file.
This project follows pre-`1.0` [Semantic Versioning](https://semver.org/) (`0.MINOR.PATCH`).

## [0.3.0](https://github.com/gl00mt1t4n/bloodspark/compare/v0.2.0...v0.3.0) (2027-01-02)


### ⚠ BREAKING CHANGES

* **core:** make tensor_clone independent contiguous copy and rename descriptor copy to tensor_alias ([#63](https://github.com/gl00mt1t4n/bloodspark/issues/63))

### Features

* **core:** make tensor_clone independent contiguous copy and rename descriptor copy to tensor_alias ([#63](https://github.com/gl00mt1t4n/bloodspark/issues/63)) ([87aa532](https://github.com/gl00mt1t4n/bloodspark/commit/87aa532339f7c2020fb24a49f7811f7684f78791))
* **core:** rollup Devin fixes, tests, and SIMD ReLU bwd ([#60](https://github.com/gl00mt1t4n/bloodspark/issues/60)-[#65](https://github.com/gl00mt1t4n/bloodspark/issues/65)) ([#69](https://github.com/gl00mt1t4n/bloodspark/issues/69)) ([98ccd73](https://github.com/gl00mt1t4n/bloodspark/commit/98ccd734fcf9d6ca534ba18f05a3658353dad9d6))
* **cuda:** PTX kernel loader, fused RMSNorm/GELU/softmax, and Arc 1 seam (G1.2) ([#55](https://github.com/gl00mt1t4n/bloodspark/issues/55)) ([9f8e921](https://github.com/gl00mt1t4n/bloodspark/commit/9f8e921c740436f39bd3e2d04f06e70915eace6c))
* **cuda:** standalone bloodspark-cuda FFI, GpuPool VRAM arena, and cuBLAS GEMM (G1.1) ([#54](https://github.com/gl00mt1t4n/bloodspark/issues/54)) ([245c90f](https://github.com/gl00mt1t4n/bloodspark/commit/245c90ff1d96fadae073091a309f57c02f9035f2))
* **cuda:** update standalone bloodspark-cuda 4x A100 package ([#84](https://github.com/gl00mt1t4n/bloodspark/issues/84)) ([d7183c5](https://github.com/gl00mt1t4n/bloodspark/commit/d7183c5ccc24750fd392b1e2f27d617181226ee7))


### Bug Fixes

* **docs:** remove private leaks, stale COVERAGE P0, and CONTRIBUTING gap ([#70](https://github.com/gl00mt1t4n/bloodspark/issues/70)) ([941e0b2](https://github.com/gl00mt1t4n/bloodspark/commit/941e0b2a94aa1bddfd2baa9593adf06e988c536e))
* **scripts:** preserve needs clauses in api.golden signatures ([#76](https://github.com/gl00mt1t4n/bloodspark/issues/76)) ([61e3716](https://github.com/gl00mt1t4n/bloodspark/commit/61e3716fa4c8b5d06414048c33f92662afed0ac6))


### Performance Improvements

* **autograd:** collapse 3D Linear backward dW to single GEMM ([#51](https://github.com/gl00mt1t4n/bloodspark/issues/51)) ([cffe30a](https://github.com/gl00mt1t4n/bloodspark/commit/cffe30a77292b542f6c343abac251dcd52fb7952))
* **autograd:** fuse vjp_softmax and vjp_log_softmax SIMD kernels ([#48](https://github.com/gl00mt1t4n/bloodspark/issues/48)) ([b715188](https://github.com/gl00mt1t4n/bloodspark/commit/b715188c55755e038debf872d0e2c5a97f6d17e0))
* **nn:** 2x-unroll AdamW SIMD kernels and add weight_decay==0 fast-path ([#46](https://github.com/gl00mt1t4n/bloodspark/issues/46)) ([7a9a36d](https://github.com/gl00mt1t4n/bloodspark/commit/7a9a36df2e1604ff671bb685d8e1bf637fa9f405))
* **nn:** add vectorized FlashAttention-2 SDPA with SdpaBackend ([#56](https://github.com/gl00mt1t4n/bloodspark/issues/56)) ([392e4e8](https://github.com/gl00mt1t4n/bloodspark/commit/392e4e8add9a5ea5ab9168c5763a28f317d38013))
* **nn:** in-place bias epilogue for Linear forward and eval ([#52](https://github.com/gl00mt1t4n/bloodspark/issues/52)) ([1893ace](https://github.com/gl00mt1t4n/bloodspark/commit/1893aced0e3736bed0bd7a89d49bca10c5aaac5b))
* **ops:** block 6x16 GEMM kernel with B/A panel packing ([#49](https://github.com/gl00mt1t4n/bloodspark/issues/49)) ([9180b5c](https://github.com/gl00mt1t4n/bloodspark/commit/9180b5c4dea87193f99c1f6b1988e97f617226c9))
* **ops:** f64 sigmoid/silu SIMD, softmax NaN max, and empty cat2 validation ([#77](https://github.com/gl00mt1t4n/bloodspark/issues/77)) ([414612d](https://github.com/gl00mt1t4n/bloodspark/commit/414612d1f4ee44edb806ccd47ad749d0c4faddba))
* **ops:** zero-copy NT/TN f64 GEMM fast path ([#50](https://github.com/gl00mt1t4n/bloodspark/issues/50)) ([f94ff66](https://github.com/gl00mt1t4n/bloodspark/commit/f94ff661431ed935fa7a56ea847eb9fdb13f211e))

## [0.2.0](https://github.com/gl00mt1t4n/bloodspark/compare/v0.1.3...v0.2.0) (2026-12-31)


### Features

* **nn:** add MultiHeadAttention, sdpa, zero-copy batched GEMM, and in-register softmax exp ([#39](https://github.com/gl00mt1t4n/bloodspark/issues/39)) ([d6b1d26](https://github.com/gl00mt1t4n/bloodspark/commit/d6b1d26a3ff801a1081de39a7f894dfd27ca3122))
* **nn:** add Pre-Norm TransformerBlock (LN/RMSNorm), clip_grad_norm, and paired 1T bench ([#41](https://github.com/gl00mt1t4n/bloodspark/issues/41)) ([94f5850](https://github.com/gl00mt1t4n/bloodspark/commit/94f585094980e993a44a8d0f0ac2121a1b71cb2d))
* **ops:** add pure sample_greedy without std.sys.Random effect ([#44](https://github.com/gl00mt1t4n/bloodspark/issues/44)) ([791db43](https://github.com/gl00mt1t4n/bloodspark/commit/791db433f8cd85167ec1fdfcb932666f56130359))


### Bug Fixes

* **examples:** verify all reloaded ViT logits via 64-bit FNV-1a checksum ([#43](https://github.com/gl00mt1t4n/bloodspark/issues/43)) ([84c7cf8](https://github.com/gl00mt1t4n/bloodspark/commit/84c7cf883f98afa9fe2baa8d26d0b575ff79e355))


### Documentation

* **readme:** add v0.2 Transformer proofs and prepare 0.2.0 release ([#45](https://github.com/gl00mt1t4n/bloodspark/issues/45)) ([8d134f1](https://github.com/gl00mt1t4n/bloodspark/commit/8d134f1bedf76743293c91ecf9297bb3a7d86544))

## [0.1.3](https://github.com/gl00mt1t4n/bloodspark/compare/v0.1.2...v0.1.3) (2026-12-31)


### Features

* **formal:** add op-laws, Z3 layout proofs, Quint models & fix generational bugs ([#15](https://github.com/gl00mt1t4n/bloodspark/issues/15)) ([5b9b324](https://github.com/gl00mt1t4n/bloodspark/commit/5b9b3240c20dcee715500122717a4f92572374f7))
* **nn:** add AdamW no-decay mask, norm optim/checkpoint helpers, and root API exports ([#28](https://github.com/gl00mt1t4n/bloodspark/issues/28)) ([833b0d7](https://github.com/gl00mt1t4n/bloodspark/commit/833b0d74d8edd179a08116cea496df7b1a0a4e47))
* **nn:** add AVX2 SIMD Embedding, scatter-add VJP, and live PyTorch parity ([#36](https://github.com/gl00mt1t4n/bloodspark/issues/36)) ([53bfc7f](https://github.com/gl00mt1t4n/bloodspark/commit/53bfc7fca0217b29cdc0ab12eb3cf7cc1546c0ce))
* **nn:** add fused AVX2 SIMD LayerNorm forward and VJP ([#27](https://github.com/gl00mt1t4n/bloodspark/issues/27)) ([ce71f08](https://github.com/gl00mt1t4n/bloodspark/commit/ce71f08ca8dac3c8686e442ee6dc6afca8129ec5))
* **nn:** add fused AVX2 SIMD RMSNorm forward and VJP ([#25](https://github.com/gl00mt1t4n/bloodspark/issues/25)) ([77f3e95](https://github.com/gl00mt1t4n/bloodspark/commit/77f3e95ab8cde72d1c60ed04e84f5e6a17d402bf))
* **ops:** add AVX2 SIMD GELU (exact erf + tanh), VJPs, live PyTorch parity, and 1T benchmarks ([#32](https://github.com/gl00mt1t4n/bloodspark/issues/32)) ([c7848a4](https://github.com/gl00mt1t4n/bloodspark/commit/c7848a47cf79a4752eda5ff40f01d370ac80e669))
* **ops:** add causal masking, N-D masked_fill + VJP, and softmax NaN fix ([#37](https://github.com/gl00mt1t4n/bloodspark/issues/37)) ([81db11e](https://github.com/gl00mt1t4n/bloodspark/commit/81db11ec9032f34abb3283f94250e958a4f101d7))


### Bug Fixes

* **autograd:** add live PyTorch backward parity harness and fix VJP NaN/tie divergences ([#23](https://github.com/gl00mt1t4n/bloodspark/issues/23)) ([0165fec](https://github.com/gl00mt1t4n/bloodspark/commit/0165fec0ca6a4d4d888e236b6cabaa3317ab1eb4))
* **ops:** saturate f32 tanh late and give equal bits in every layout ([#21](https://github.com/gl00mt1t4n/bloodspark/issues/21)) ([dbce96f](https://github.com/gl00mt1t4n/bloodspark/commit/dbce96fc269aba3310be618fb11155d23555d67b))


### Performance Improvements

* **ops:** replace simd_erf_f32x8 with pure-FMA rational minimax (3.89x gelu speedup) ([#33](https://github.com/gl00mt1t4n/bloodspark/issues/33)) ([a7539de](https://github.com/gl00mt1t4n/bloodspark/commit/a7539de0dc5c0bd218bbbfcf16515d2b9538ce57))
* **ops:** vectorize the contiguous f32 tanh kernel ([#19](https://github.com/gl00mt1t4n/bloodspark/issues/19)) ([574ffcb](https://github.com/gl00mt1t4n/bloodspark/commit/574ffcb032ea09cacbb7881162377fd3e9cee799))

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
