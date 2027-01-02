# 0001: Generational `StoragePool` Arena and Zero-Allocation Hot Paths

- **Status:** Accepted
- **Date:** 2026-12-28

## Context

Tensor training loops allocate and discard many intermediate buffers on every forward and backward step. Per-tensor heap allocation or garbage collection introduces unpredictable allocator latency, reference-counting overhead, and memory churn.

BloodSpark also targets pure Blood (`0.0.23`) without external runtime dependencies, so memory management must stay simple, deterministic, and safe against stale handles without locks or atomics.

## Decision

All tensor storage lives in a flat-slab generational arena (`StoragePool` in `src/core/storage.blood`):

- **Flat typed slabs:** `StoragePool` owns `f32_slab: Vec<f32>`, `f64_slab: Vec<f64>`, and `entries: Vec<StorageMeta>`, passed explicitly as `mut pool` (for alloc/reset) or `pool` (for reads).
- **O(1) arena marks:** `pool_mark` snapshots `{ entries_used, f32_used, f64_used }` into a `StorageMark`, and `pool_reset` (or checked `pool_reset_checked`, failing with `InvalidStorageMark`) rewinds all three cursors atomically while keeping slab capacity hot in CPU cache.
- **Generational handles:** Every allocation returns a `StorageId { index, gen }` stamped with the pool's `epoch`. Rewinding increments `epoch`, so `resolve_meta` catches stale use-after-reset handles and fails with `InvalidStorageId` even after a slot is reused.
- **Zero-copy views:** View operations (`transpose`, `permute`, `slice`, `broadcast_to`, `view`, `unsqueeze`, `squeeze`) and `tensor_alias` share the same `StorageId` and never copy slab data.
- **Zero-allocation hot paths:** Once `StoragePool`, `Tape`, and `GradStore` are warmed up, forward ops, backward passes, and optimizer steps must remain `@budget(max_heap_allocs: 0)` inside a `pool_mark` / `pool_reset` frame.

## Consequences

- **Easier:** Zero OS `malloc`/`free` calls per tensor in steady-state training loops; zero mutex locks, atomics, or refcounts; direct contiguous `[f32]` / `[f64]` slice access for `std.simd` kernels.
- **Harder:** Callers must pass `pool` explicitly and manage temporary lifetimes with `pool_mark` / `pool_reset`. Long-lived parameters and temporaries must either live before the mark or use separate pools.
- **Invariant:** No hot-path op, backward step, or optimizer step may introduce heap allocations on a warmed arena.
