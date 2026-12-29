# Neural-Shader Coordinate MLP Benchmarks

End-to-end training benchmarks for three small coordinate MLPs used in real-time neural shader rendering (`SkyNet` atmospheric scattering, `CloudNet` volumetric cloud transmittance, and `TerrainNet` indirect terrain irradiance), comparing BloodSpark (`0` heap allocs/step) against PyTorch CPU.

Runner: `benchmarks/.venv/bin/python benchmarks/neural_shaders/run.py --tag <label>` (verifies 10-step exact-weight lockstep parity `< 1e-5` before timing).

## Workloads

| Model | Architecture | Params | Activations | Loss | Optimizer & Schedule | Batch × Epochs |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| **SkyNet** | `6 → 16 → 16 → 3` | 435 | `SiLU` + `Sigmoid` | `L1Loss` | `AdamW(lr=1.2e-2, wd=5e-3)` + Cosine | `4096 × 60` |
| **CloudNet** | `6 → 12 → 12 → 3` | 279 | `SiLU` + `Sigmoid` | Weighted `SmoothL1(β=0.015)` | `AdamW(lr=4e-3, wd=1e-5)` + Cosine | `1024 × 120` |
| **TerrainNet** | `12 → 24 → 24 → 3` | 987 | `SiLU` | `Huber(δ=0.15)` | `AdamW(lr=4e-3, wd=1e-4)` + Cosine | `2048 × 180` |

## Latest Verified Run (`perf-fused-losses` · `b4eb209+dirty` · 2026-12-29 10:36 UTC)

| Model | BloodSpark (`1T`) | PyTorch (`1T`) | PyTorch (`16T`) | vs PT `1T` | vs PT `16T` | 10-Step Weight Diff | Blood Val Metric | PT Val Metric | Allocs/Step |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SkyNet** | 10.38 s (`173.0 ms/ep`) | 9.79 s (`163.2 ms/ep`) | 77.49 s (`1291.5 ms/ep`) | 0.94× | **7.46×** | `7.45e-08` | `0.02414` / `28.52 dB` | `0.03243` / `26.33 dB` | `0` |
| **CloudNet** | 7.56 s (`63.0 ms/ep`) | 8.17 s (`68.1 ms/ep`) | 11.87 s (`98.9 ms/ep`) | **1.08×** | **1.57×** | `5.96e-08` | `0.00461` / `42.20 dB` | `0.00463` / `42.14 dB` | `0` |
| **TerrainNet** | 5.34 s (`29.6 ms/ep`) | 4.21 s (`23.4 ms/ep`) | 7.65 s (`42.5 ms/ep`) | 0.79× | **1.43×** | `4.47e-08` | `0.2538` / `0.4779 logRMSE` | `0.2538` / `0.4776 logRMSE` | `0` |

## Longitudinal Progression History

| Tag | Commit | SkyNet (`1T`) | CloudNet (`1T`) | TerrainNet (`1T`) | Avg Speedup vs Baseline |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `scalar-baseline` | `f0b9bfe+dirty` | 35.67 s | 11.05 s | 13.60 s | 1.00× (baseline) |
| `v0.1.0` | `9c9d02a` | 20.72 s (-41.9%) | 9.23 s (-16.5%) | 7.72 s (-43.2%) | **1.56×** |
| `perf-fused-losses` | `b4eb209+dirty` | 10.38 s (-49.9%) | 7.56 s (-18.1%) | 5.34 s (-30.9%) | **2.48×** |

