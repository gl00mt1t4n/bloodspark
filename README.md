<p align="center">
  <img src="./docs/assets/banner.png" alt="BloodSpark — 0 heap allocs / step · AVX2 SIMD · pure Blood" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/gl00mt1t4n/bloodspark/actions/workflows/ci.yml"><img src="https://github.com/gl00mt1t4n/bloodspark/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/gl00mt1t4n/bloodspark/releases"><img src="https://img.shields.io/github/v/release/gl00mt1t4n/bloodspark" alt="GitHub Release" /></a>
  <a href="https://github.com/anomalyco/blood"><img src="https://img.shields.io/badge/Blood-0.0.23-9e1b32" alt="Blood 0.0.23" /></a>
  <a href="https://bloodpkg.org/pkg/gl00mt1t4n/bloodspark/"><img src="https://bloodpkg.org/badge/gl00mt1t4n/bloodspark.svg" alt="BloodPkg" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
</p>

**Build and train neural networks in pure [Blood](https://github.com/anomalyco/blood).** BloodSpark is a tensor, autograd, and neural network library, from low-level tensor math to end-to-end model training.

> [!WARNING]
> **Work in progress (pre-`1.0`). Do not use in production.** Public APIs, internal kernels, and checkpoint formats may change between minor versions.

- **Tensors:** N-dimensional `f32` and `f64`, with broadcasting and views that don't copy data.
- **Autograd:** record a forward pass, get gradients back, and reuse the same memory every step.
- **Neural networks:** linear layers, normalization, embeddings, attention, and transformer blocks, with losses and optimizers included.
- **Built for Blood:** typed errors, explicit permissions, and no Python or C underneath.

---

## Install

Requires [Blood `0.0.23`](https://blood-lang.org) and Clang 16+. From your Blood package:

```sh
blood pkg add github:gl00mt1t4n/bloodspark@v0.2.0 --caps Fs,Random # x-release-please-version
```

`--caps Fs,Random` is only needed for checkpoint I/O and random weight init; pure tensor compute and autograd require neither.

---

## The training loop

```rust
let mark = bloodspark.pool_mark(pool) // weights & optimizer state persist below this mark

for _ in 0..300 {
    bloodspark.tape_reset(mut tape)
    let l = bloodspark.linear_bind(mut tape, layer)
    let xv = bloodspark.tape_const(mut tape, x)
    let yv = bloodspark.tape_const(mut tape, y)

    let pred = bloodspark.linear_forward(mut pool, mut tape, l, xv)?
    let loss = bloodspark.mse_loss(mut pool, mut tape, pred, yv)?
    bloodspark.tape_backward_into(mut pool, tape, loss, mut grads)?
    let _ = bloodspark.adamw_step_tape(mut pool, mut opt, tape, grads)?

    bloodspark.pool_reset(mut pool, mark) // reclaim all step activations & grads in O(1)
}
```

See [Getting Started](./docs/getting-started.md) for the complete runnable program, or browse the standalone programs in [examples/](./examples/README.md).

---

## How it works

```mermaid
flowchart LR
    P["StoragePool (weights + opt below mark)"] -->|"pool_mark()"| F["Forward + Loss (activations above mark)"]
    F --> B["Backward (grads on tape)"]
    B --> O["Optimizer Step (in-place update)"]
    O -->|"pool_reset(mark) in O(1)"| P

    style P fill:#1b4332,stroke:#52b788,color:#d8f3dc,stroke-width:2px
    style F fill:#5c1a24,stroke:#e05263,color:#ffe3e6,stroke-width:2px
    style B fill:#4a2c00,stroke:#f59e0b,color:#fef3c7,stroke-width:2px
    style O fill:#1e293b,stroke:#38bdf8,color:#e0f2fe,stroke-width:2px
```

- **Arena memory:** tensors allocate from a flat `StoragePool`; weights persist below a mark while per-step activations and gradients reset in `O(1)` (`@budget(max_heap_allocs: 0)`).
- **Strided N-D tensors:** unified `shape` / `strides` / `offset` layout (`f32` and `f64`) with broadcasting and zero-copy views (`transpose`, `permute`, `slice`, `view`, `unsqueeze`, `squeeze`).
- **Reverse-mode autograd & SIMD:** pre-allocated Wengert tape and gradient store over `std.simd` AVX2 kernels (`6x16` FMA GEMM with L1 panel packing, 8-wide `exp` / `softmax`, and fused losses).
- **Explicit capabilities:** tensor math and autograd take no host permissions; random init requests `std.sys.Random` (replaceable with `SeededRandom`) and SHA-256 `BSPK` checkpoints request `std.sys.Fs`.

---

## Benchmark

Single-threaded (`1T`) 5-epoch MNIST training (`60,000` train / `10,000` test):

| Metric | [BloodSpark](./examples/mnist.blood) | [NumPy](./benchmarks/mnist/bench_pytorch_numpy.py) | [PyTorch](./benchmarks/mnist/bench_pytorch_numpy.py) | [Rust `candle`](./benchmarks/candle/src/bin/mnist.rs) |
| :--- | ---: | ---: | ---: | ---: |
| **5-epoch time** | **5.21 s** | 5.40 s | 6.89 s | 8.70 s |
| **Time / epoch** | **1,041 ms** | 1,080 ms | 1,379 ms | 1,741 ms |
| **Relative time** | **1.00x** | 1.04x | 1.32x | 1.67x |
| **Test accuracy** | 97.26% | 97.46% | 97.70% | 97.36% |

<sub>`784 -> 128 -> 10` ReLU MLP, cross-entropy, AdamW, `batch_size = 64`, strict IEEE-754 on `x86_64` Linux. NumPy uses OpenBLAS (handwritten backward); PyTorch uses MKL; `candle` uses `gemm`.</sub>

This is one workload, and BloodSpark is not fastest everywhere — see [`benchmarks/`](./benchmarks/README.md) for operator micro-benchmarks (`Blood`, `C`, `Rust`, `candle`, `NumPy`, `PyTorch`) and [`docs/roadmap.md`](./docs/roadmap.md) for remaining kernel gaps.

---

## Status

| | |
| :--- | :--- |
| **Shipped in `v0.2.0`** | Single-threaded CPU (`f32` / `f64`) tensors & autograd, `Linear`, fused losses (`mse`, `l1`, `huber`, `smooth_l1`, `cross_entropy`), `Sgd`, `AdamW`, `BSPK` checkpoints, `RMSNorm`, `LayerNorm`, `GELU`, `Embedding`, causal masking, `sdpa`, `MultiHeadAttention`, Pre-Norm `TransformerBlock`, ViT on MNIST, Tiny Char GPT | <!-- x-release-please-version -->
| **Planned (`v0.3`–`v0.4`)** | `v0.3`: `Conv2d` / CNN layers, pooling, `BatchNorm`, `Dropout`, RoPE / GQA, low-precision & integer tensors. `v0.4`: multi-core CPU dispatch, `safetensors`, GPU backends. See [Roadmap](./docs/roadmap.md) |

See the CI-verified [PyTorch Coverage Ledger](./docs/COVERAGE.md) for every op's exact status and missing PyTorch kwargs.

---

## Documentation

[**Docs Hub**](./docs/README.md) · [Getting Started](./docs/getting-started.md) · [API Reference](./docs/api-reference.md) · [PyTorch Coverage](./docs/COVERAGE.md) · [Roadmap](./docs/roadmap.md) · [Engineering Handbook](./docs/handbook/README.md) · [ADRs](./docs/adr/README.md) · [Changelog](./CHANGELOG.md) · [Releases](https://github.com/gl00mt1t4n/bloodspark/releases)

---

## Contributing

Read [CONTRIBUTING.md](./CONTRIBUTING.md) (and [AGENTS.md](./AGENTS.md) for coding agents), then run the full release gate from a clone:

```sh
./scripts/verify_release.sh
```

New here? Browse issues labeled [`good first issue`](https://github.com/gl00mt1t4n/bloodspark/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) or [`help wanted`](https://github.com/gl00mt1t4n/bloodspark/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22). Participation is governed by the [Code of Conduct](./CODE_OF_CONDUCT.md).

---

## Acknowledgments

Huge thanks to **Zachary Yu** ([GitHub](https://github.com/zach3141592) · [X](https://x.com/thezacharyyu)) for donating the 4× NVIDIA A100-SXM4-40GB compute used to train and benchmark BloodSpark's 124M and 405M GPT-2 models.

---

## License

[MIT](./LICENSE)
