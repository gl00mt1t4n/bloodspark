# Benchmarks

Reproducible benchmarks comparing **BloodSpark** against **C**, **Rust**, **Rust `candle`**, **NumPy**, and **PyTorch CPU** under matched strict-IEEE-754 compiler flags (no `-ffast-math`).

## Layout

- `run.py` & `results.jsonl` — micro-benchmark runner and recorded historical results
- `blood/`, `c/`, `rust/`, `python/`, `candle/` — per-engine micro-benchmark implementations (plus `candle` MNIST)
- `mnist/` — 5-epoch MNIST runner, PyTorch/NumPy script, and `results.json`
- `neural_shaders/` — coordinate-MLP training benchmarks and `results.json`

## Methodology

- **Compiler flags (`x86_64` Linux):**
  - Blood `0.0.23`: `BLOOD_CPU=native blood build --opt 3 --lto full`
  - C (`clang`): `clang -O3 -march=native -flto=full -ffp-contract=off`
  - Rust / `candle`: `rustc -C opt-level=3 -C target-cpu=native -C lto=fat`
- **Threads:** All micro-benchmarks run pinned to a single thread (`1T`: `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `RAYON_NUM_THREADS=1`). End-to-end workloads also report PyTorch's default multi-threaded CPU setting (`16T`) for reference.
- **Numerical parity:** Every micro-benchmark verifies weighted IEEE-754 output checksums across all engines (`max_abs_diff <= 7.3e-05`).

## Running the Suites

```bash
# 5-way micro-benchmarks (arena, views, ops, autograd, mlp_step)
benchmarks/.venv/bin/python benchmarks/run.py
benchmarks/.venv/bin/python benchmarks/run.py ops mlp_step

# Rust candle comparison (11 ops + MLP steps)
cd benchmarks/candle && RUSTFLAGS="-C target-cpu=native" cargo build --release
RAYON_NUM_THREADS=1 ./target/release/bloodspark_candle_bench

# 5-epoch MNIST benchmark
./examples/fetch_mnist.sh data/mnist
benchmarks/.venv/bin/python benchmarks/mnist/run.py 5

# Neural-shader coordinate MLP training benchmark
benchmarks/.venv/bin/python benchmarks/neural_shaders/run.py --verify-only

# Transformer op baselines (BloodSpark 1T vs NumPy 1T, PyTorch 1T, PyTorch 16T)
(cd benchmarks/blood && BLOOD_CPU=native blood build --opt 3 --lto full bloodspark_bench.transformer_ops.main -o /tmp/bs_transformer_ops && /tmp/bs_transformer_ops)
benchmarks/.venv/bin/python benchmarks/python/transformer_ops.py

# Paired same-run 1T: BloodSpark vs PyTorch 1T, back-to-back with pinned threads
python3 benchmarks/run_transformer_ops.py --python benchmarks/.venv/bin/python
```

---

## End-to-End Workloads

### 1. MNIST (`60,000` train / `10,000` test, `784 -> 128 -> 10` ReLU + CrossEntropy + AdamW, 5 epochs, `batch_size = 64`)

Source: [`../examples/mnist.blood`](../examples/mnist.blood) · [`mnist/bench_pytorch_numpy.py`](./mnist/bench_pytorch_numpy.py) · [`candle/src/bin/mnist.rs`](./candle/src/bin/mnist.rs) · Raw data: [`mnist/results.json`](./mnist/results.json)

| Engine | Threads | 5-Epoch Time | Time / Epoch | Relative Time | Test Accuracy |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **BloodSpark** (`0` heap allocs/step) | `1T` | **5.21 s** | **1,041.0 ms** | **1.00x** | 97.26% (`9,726 / 10,000`) |
| NumPy (handwritten backward + OpenBLAS) | `1T` | 5.40 s | 1,080.2 ms | 1.04x | 97.46% (`9,746 / 10,000`) |
| PyTorch CPU (MKL) | `1T` | 6.89 s | 1,378.5 ms | 1.32x | 97.70% (`9,770 / 10,000`) |
| Rust `candle` (`candle-core` + `gemm`) | `1T` | 8.70 s | 1,741.0 ms | 1.67x | 97.36% (`9,736 / 10,000`) |
| PyTorch CPU (default MKL/OpenMP pool) | `16T` | 34.61 s | 6,922.3 ms | 6.65x | 97.70% (`9,770 / 10,000`) |

*Note:* At `batch_size = 64` on a `784 -> 128 -> 10` MLP, OpenMP/MKL thread synchronization overhead makes PyTorch's default `16T` pool slower than `1T`.

### 2. Neural-Shader Coordinate MLPs (`SkyNet`, `CloudNet`, `TerrainNet`)

Three small coordinate MLPs trained with AdamW and cosine LR schedules (`0` heap allocs/step, 10-step exact-weight lockstep diff `<= 7.45e-08` vs. PyTorch). Full details: [`neural_shaders/README.md`](./neural_shaders/README.md).

| Model | Architecture | Batch x Epochs | BloodSpark (`1T`) | PyTorch (`1T`) | PyTorch (`16T`) | vs PT `1T` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `SkyNet` | `6 -> 16 -> 16 -> 3` (`L1`) | `4096 x 60` | 10.38 s | **9.79 s** | 77.49 s | 0.94x |
| `CloudNet` | `6 -> 12 -> 12 -> 3` (`SmoothL1`) | `1024 x 120` | **7.56 s** | 8.17 s | 11.87 s | **1.08x** |
| `TerrainNet` | `12 -> 24 -> 24 -> 3` (`Huber`) | `2048 x 180` | 5.34 s | **4.21 s** | 7.65 s | 0.79x |

### 3. BloodSpark vs. Rust `candle` (`1T`)

Source: [`candle/src/main.rs`](./candle/src/main.rs) (`candle-core v0.9.2` + `candle-nn v0.9.2`, `lto="fat"`, `target-cpu=native`, `RAYON_NUM_THREADS=1`).

| Op | Shape | BloodSpark (`1T`) | Rust `candle` (`1T`) | Blood vs `candle` | Max Diff |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `add_contig_262k` | `512x512 f32` | 94.17 µs | **86.07 µs** | 0.91x | `1.1e-13` |
| `add_bias_512` | `512x512 + 512 f32` | **109.51 µs** | 308.88 µs | **2.82x** | `1.2e-13` |
| `exp_262k` | `512x512 f32` | **577.91 µs** | 690.87 µs | **1.20x** | `5.6e-08` |
| `sum_axis0_512` | `512x512 -> 512 f32` | **33.33 µs** | 1,472.92 µs | **44.2x** | `7.3e-05` |
| `relu_262k` | `512x512 f32` | **62.83 µs** | 64.44 µs | **1.03x** | `1.6e-15` |
| `softmax_512` | `512x512 f32` | **669.23 µs** | 2,667.91 µs | **3.99x** | `1.2e-09` |
| `matmul_64` | `64x64 f32` | 10.27 µs | **8.89 µs** | 0.87x | `3.0e-13` |
| `matmul_256` | `256x256 f32` | 567.08 µs | **512.61 µs** | 0.90x | `3.7e-13` |
| `matmul_512` | `512x512 f32` | 4,523.52 µs | **4,039.17 µs** | 0.89x | `2.8e-13` |
| `mlp_train_b32_h64` | `32x64->64->16` | **63.45 µs** | 95.22 µs | **1.50x** | `8.0e-11` |
| `mlp_train_b64_h128` | `64x128->128->32` | **319.44 µs** | 335.51 µs | **1.05x** | `4.0e-10` |

---

## Operator Micro-Benchmarks (`1T`)

<!-- MICRO_BENCHMARKS_START -->

Bold marks the fastest single-threaded (`1T`) engine in each row. `vs C` and `vs PT` report `rival / blood` (`> 1x` means BloodSpark is faster).

### Arena & Scalar Baselines

| Op                                          | Shape        |    Blood |            C |     Rust |     NumPy |   PyTorch |  vs C |     vs PT |  Max Diff |
| :------------------------------------------ | :----------- | -------: | -----------: | -------: | --------: | --------: | ----: | --------: | --------: |
| [`arena_step_50`](./blood/arena.blood)      | `50x256 f32` | 22.67 µs | **16.22 µs** | 17.31 µs | 226.23 µs | 431.38 µs | 0.72x | **19.0x** | `1.3e-13` |
| [`dot_f64_256`](./blood/arena.blood)        | `256 f64`    |  0.29 µs |  **0.25 µs** |  0.25 µs |   0.62 µs |   1.40 µs | 0.85x | **4.85x** | `5.7e-14` |
| [`poly_gradcheck_250`](./blood/arena.blood) | `250 f64`    |  2.43 µs |  **2.12 µs** |  2.23 µs |  14.31 µs |  30.34 µs | 0.87x | **12.5x** | `0.0e+00` |

### Strided Views & Contiguous Copy

| Op                                            | Shape         |     Blood |         C |      Rust |        NumPy |       PyTorch |      vs C |     vs PT |  Max Diff |
| :-------------------------------------------- | :------------ | --------: | --------: | --------: | -----------: | ------------: | --------: | --------: | --------: |
| [`transpose_contig_512`](./blood/views.blood) | `512x512 f32` | 476.94 µs | 491.39 µs | 404.65 µs |    452.92 µs | **249.39 µs** | **1.03x** |     0.52x | `0.0e+00` |
| [`slice_contig_512`](./blood/views.blood)     | `256x512 f32` |  21.58 µs |  21.35 µs |  23.23 µs | **20.39 µs** |      22.32 µs |     0.99x | **1.03x** | `0.0e+00` |
| [`bcast_contig_512`](./blood/views.blood)     | `512x512 f32` |  33.63 µs |  42.05 µs |  42.77 µs |     38.76 µs |  **32.69 µs** | **1.25x** |     0.97x | `0.0e+00` |

### Core Tensor Ops & MatMul

| Op                                     | Shape                |        Blood |            C |         Rust |           NumPy |       PyTorch |      vs C |     vs PT |  Max Diff |
| :------------------------------------- | :------------------- | -----------: | -----------: | -----------: | --------------: | ------------: | --------: | --------: | --------: |
| [`add_contig_262k`](./blood/ops.blood) | `512x512 f32`        |    101.88 µs | **66.53 µs** |    121.96 µs |        75.03 µs |      73.46 µs |     0.65x |     0.72x | `0.0e+00` |
| [`add_bias_512`](./blood/ops.blood)    | `512x512 + 512 f32`  |     71.85 µs |     50.25 µs |     48.34 µs |        70.22 µs |  **42.14 µs** |     0.70x |     0.59x | `0.0e+00` |
| [`exp_262k`](./blood/ops.blood)        | `512x512 f32`        |    513.73 µs |    853.10 µs |  1,071.41 µs |       283.48 µs |  **93.55 µs** | **1.66x** |     0.18x | `1.3e-07` |
| [`sum_axis0_512`](./blood/ops.blood)   | `512x512 -> 512 f32` |     27.99 µs | **26.39 µs** |     39.74 µs |        50.32 µs |      34.28 µs |     0.94x | **1.22x** | `7.3e-05` |
| [`relu_262k`](./blood/ops.blood)       | `512x512 f32`        | **39.24 µs** |     53.29 µs |     41.94 µs |        82.02 µs |      42.58 µs | **1.36x** | **1.09x** | `0.0e+00` |
| [`softmax_512`](./blood/ops.blood)     | `512x512 f32`        |    627.79 µs |  1,634.35 µs |  1,639.26 µs |       641.49 µs | **341.75 µs** | **2.60x** |     0.54x | `1.9e-09` |
| [`matmul_64`](./blood/ops.blood)       | `64x64 f32`          |     10.18 µs |     53.44 µs |     40.69 µs |        10.21 µs |   **9.24 µs** | **5.25x** |     0.91x | `6.1e-08` |
| [`matmul_256`](./blood/ops.blood)      | `256x256 f32`        |    564.23 µs |  3,626.58 µs |  3,265.68 µs |   **526.01 µs** |     527.71 µs | **6.43x** |     0.94x | `6.4e-08` |
| [`matmul_512`](./blood/ops.blood)      | `512x512 f32`        |  4,454.98 µs | 33,751.70 µs | 26,632.37 µs | **4,188.45 µs** |   4,249.74 µs | **7.58x** |     0.95x | `1.0e-07` |

### Reverse-Mode Autograd (Forward + Backward)

| Op                                           | Shape             |     Blood |         C |      Rust |         NumPy |   PyTorch |      vs C |     vs PT |  Max Diff |
| :------------------------------------------- | :---------------- | --------: | --------: | --------: | ------------: | --------: | --------: | --------: | --------: |
| [`mlp_bwd_b32_h64`](./blood/autograd.blood)  | `32x64->64->16`   |  62.00 µs | 109.16 µs | 105.48 µs |  **41.69 µs** |  90.08 µs | **1.76x** | **1.45x** | `9.8e-07` |
| [`mlp_bwd_b64_h128`](./blood/autograd.blood) | `64x128->128->32` | 311.72 µs | 556.40 µs | 596.96 µs | **141.48 µs** | 175.25 µs | **1.78x** |     0.56x | `9.1e-07` |

### 2-Layer MLP Training Step (Forward + Loss + Backward + AdamW)

| Op                                             | Shape             |         Blood |         C |      Rust |     NumPy |   PyTorch |      vs C |     vs PT |  Max Diff |
| :--------------------------------------------- | :---------------- | ------------: | --------: | --------: | --------: | --------: | --------: | --------: | --------: |
| [`mlp_train_b32_h64`](./blood/mlp_step.blood)  | `32x64->64->16`   |  **17.99 µs** |  43.56 µs |  39.99 µs |  46.43 µs | 147.91 µs | **2.42x** | **8.22x** | `1.1e-10` |
| [`mlp_train_b64_h128`](./blood/mlp_step.blood) | `64x128->128->32` | **100.89 µs** | 216.35 µs | 217.18 µs | 118.67 µs | 211.06 µs | **2.14x** | **2.09x** | `2.7e-10` |

<!-- MICRO_BENCHMARKS_END -->

---

## Transformer Op Benchmarks (`v0.2`)

### Paired Same-Run `1T` (`run_transformer_ops.py`)

Run 1 measured the table below in one window. Run 2 (same command, same machine) kept the same 6 wins and 4 losses; the close ops moved by up to about `0.2x`, so treat ratios near `1.0x` as noise-level. Speedup = PyTorch `1T` / BloodSpark `1T` (`> 1.00x` means BloodSpark is faster). Checksum diff compares the two backends on the benchmark's random inputs.

| Op | Shape | BloodSpark (`1T`) | PyTorch (`1T`) | Speedup | Checksum abs diff |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `masked_fill_b8_h4_t64` | `8x4x64x64 f32, [1,1,64,64] mask` | 14.35 µs | 65.15 µs | **4.54x** | `9.5e-07` |
| `gelu_tanh_262k` | `512x512 f32` | 131.98 µs | 439.34 µs | **3.33x** | `3.3e-09` |
| `rmsnorm_64x64x128` | `64x64x128 f32` | 149.40 µs | 283.30 µs | **1.90x** | `8.7e-10` |
| `rmsnorm_512x512` | `512x512 f32` | 51.73 µs | 82.89 µs | **1.60x** | `0.0e+00` |
| `gelu_exact_262k` | `512x512 f32` | 105.43 µs | 150.20 µs | **1.42x** | `5.7e-08` |
| `layernorm_64x64x128` | `64x64x128 f32` | 159.77 µs | 173.75 µs | **1.09x** | `4.3e-08` |
| `layernorm_512x512` | `512x512 f32` | 64.81 µs | 52.33 µs | 0.81x | `3.7e-08` |
| `embedding_b64_t64_d128` | `V=256, 64x64 -> 128 f32` | 67.51 µs | 53.96 µs | 0.80x | `0.0e+00` |
| `sdpa_composable_16x4x64x32` | `16x4x64x32 f32` | 685.66 µs | 508.00 µs | 0.74x | `4.1e-09` |
| `tx_block_fwd_bwd_16x64x128` | `16x64x128 H=4 f32` | 22,257.69 µs | 13,411.38 µs | **0.60x** | `1.2e-01` |

Run 2 ratios: `tx_block_fwd_bwd` `0.64x`, `sdpa_composable` `0.96x`, `embedding` `0.93x`, `layernorm_512x512` `0.99x`; the other six ops stayed above `1.0x`.

BloodSpark wins 6/10 matched ops in this window and trails PyTorch `1T` on 4/10. The `tx_block` gap (about `8.8 ms`) is a known optimization target, not a shipped win. The `tx_block` checksum `1.2e-01` is expected: this benchmark uses random weights, so it does not compare outputs. Exact-weight parity against PyTorch lives in `scripts/parity/diff_pytorch.py`.

### Day-1 Snapshot (`v0.2` op baselines, NumPy + PyTorch `1T`/`16T`)

Earlier single-process snapshot (`transformer_ops.py`); kept for the NumPy and PyTorch `16T` columns, which the paired runner does not measure. Its `tx_block` PyTorch `1T` figure (`28,687.83 µs`) is from a different run and is not comparable to the paired window above.

Source: [`blood/transformer_ops.blood`](./blood/transformer_ops.blood) · [`python/transformer_ops.py`](./python/transformer_ops.py) (`torch 2.16.0+cpu`, `x86_64` Linux `16` vCPUs, strict IEEE-754, median of `11` samples; `1T` and `16T` run in isolated subprocesses with pinned `OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS`/`MKL_NUM_THREADS`). Remaining BloodSpark rows are populated as each `v0.2` op lands.

| Op | Shape | BloodSpark (`1T`) | NumPy (`1T`) | PyTorch (`1T`) | PyTorch (`16T`) | Blood vs PT (`1T`) | Max Diff (`BS` vs `PT`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| [`layernorm_64x64x128`](./blood/transformer_ops.blood) | `64x64x128 f32` | **311.52 µs** | 2,302.76 µs | 360.87 µs | 170.71 µs | **1.16x** | `4.3e-08` |
| [`rmsnorm_64x64x128`](./blood/transformer_ops.blood) | `64x64x128 f32` | **415.15 µs** | 1,022.70 µs | 631.46 µs | 193.11 µs | **1.52x** | `8.7e-10` |
| [`layernorm_512x512`](./blood/transformer_ops.blood) | `512x512 f32` | 121.02 µs | 939.23 µs | **114.83 µs** | 45.77 µs | 0.95x | `3.7e-08` |
| [`rmsnorm_512x512`](./blood/transformer_ops.blood) | `512x512 f32` | **135.58 µs** | 336.60 µs | 208.93 µs | 209.18 µs | **1.54x** | `<1e-10` |
| [`gelu_exact_262k`](./blood/transformer_ops.blood) | `512x512 f32` | **182.32 µs** | — | 273.93 µs | 2,579.62 µs | **1.50x** | `5.7e-08` |
| [`gelu_tanh_262k`](./blood/transformer_ops.blood) | `512x512 f32` | **198.24 µs** | 1,280.04 µs | 909.52 µs | 606.32 µs | **4.59x** | `3.3e-09` |
| [`embedding_b64_t64_d128`](./blood/transformer_ops.blood) | `V=256, 64x64 -> 128 f32` | **134.58 µs** | 184.24 µs | 157.07 µs | 54.82 µs | **1.17x** | `0.0e+00` |
| [`masked_fill_b8_h4_t64`](./blood/transformer_ops.blood) | `8x4x64x64 f32, [1,1,64,64] mask` | **26.77 µs** | 103.53 µs | 125.86 µs | 226.13 µs | **4.70x** | `<1e-15` |
| `sdpa_composable_16x4x64x32` | `16x4x64x32 f32` | **753.97 µs** | 2,042.61 µs | 1,051.12 µs | 9,714.62 µs | **1.39x** | `7.7e-08` |
| `sdpa_fused_pt_16x4x64x32` | `16x4x64x32 f32` | — | — | **1,155.19 µs** | 2,547.33 µs | — | — |
| `tx_block_fwd_bwd_16x64x128` | `16x64x128 H=4 f32` | — | — | **28,687.83 µs** | 36,080.99 µs | — | — |

`sdpa_composable_16x4x64x32` is composed from `matmul`, `softmax`, and `transpose`, so its score matrix is materialized. The `1.39x` ratio uses the Day-1 PyTorch `1T` figure (`1,051.12 µs`). In the same run, PyTorch `1T` measured `549.05 µs`, which is faster than that Day-1 reference. The remaining gap is attributed to the composable score-matrix path. The speedup from `1,014.53 µs` came from in-register `expm1` squaring in `simd_exp_neg_f32x8` (which took `softmax_512` from `627.79 µs` to `243.26 µs`), a hoisted `packed_b` in the batched GEMM, and pre-scaled `Q` in `sdpa`. Max diff `7.7e-08` is against PyTorch output on the same inputs.
