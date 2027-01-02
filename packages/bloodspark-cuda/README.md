# bloodspark_cuda

Standalone, experimental 4x A100 GPU package for BloodSpark. It is isolated from the core pure-Blood `bloodspark` library: no edits to `lib.blood` or `src/` in the root package.

## Architecture (Option C sprint)

- **Kernels:** `kernels/*.cu` compiled to `.ptx` for `sm_80` via `kernels/build_ptx.sh`; the `.ptx` files are checked in as golden references.
- **Host engine (100% pure Blood):** `GpuPool` zero-alloc VRAM arena, `cuBLAS` Tensor Core GEMMs, WMMA `BF16` FlashAttention, fused `CrossEntropy` and `AdamW`, `BSPK` v1 checkpoint I/O.
- **DDP:** 4-process `ncclCommInitRank` with overlapped per-layer `AllReduce`.
- **Safety:** zero `std.Unsafe` usage (enforced by grep in review).

## Verified receipts (4x A100)

- `124M` GPT: `607.2k tok/s`, `97.8%` NVLink scaling.
- `405M` GPT: `183.8k tok/s`, `0` VRAM allocations per step.
- `1x` vs `4x` `FP32_strict` lockstep: `max_abs_diff = 1.02e-7`.

## Next step (Arc 4)

Replace the `.cu` kernels with pure-Blood GPU kernels and fold these GPU ops into BloodSpark's composable `Device` / `Storage` / `Tape` core.

## Build

```sh
LIBRARY_PATH=/usr/local/cuda/lib64 blood build <entry>
```

Entry points live in `src/` (for example `src/train_gpt_ddp.blood`).
