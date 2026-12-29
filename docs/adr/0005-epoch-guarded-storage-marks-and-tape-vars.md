# 0005: Epoch-Guarded `StorageMark` and Autograd `Var` Handles

- **Status:** Accepted
- **Date:** 2026-12-29

## Context

Quint model checking (`formal/storage_pool.qnt` and `formal/tape.qnt`) surfaced two concrete generational-safety counterexamples in BloodSpark's arena-backed memory and autograd subsystems:

1. **Stale `StorageMark` aliasing (`src/core/storage.blood`):** `StorageMark` recorded only `(entries_used, f32_used, f64_used)` with no epoch/generation anchor. A stale mark saved in an earlier epoch could pass `pool_reset`'s `<=` checks after a rewind and new allocations, rewinding `f64_used` *inside* a live entry's span (`base + len > f64_used`) so the next allocation aliased live memory.
2. **Stale `Var.node` ABA (`src/autograd/tape.blood`):** `Var` carried only `(node, requires_grad)` with no epoch tag. A stale `Var` from before `tape_reset` could pass `loss.node < tape.used` in a subsequent step and silently seed gradients on an unrelated node.

## Decision

1. **Anchor `StorageMark` with `epoch: u64`:** `pool_mark` stamps `epoch` with the generation of the top live entry (`pool.entries[pool.entries_used - 1].gen`, or `0` when `entries_used == 0`). Reusable outer `step_mark` frames remain valid across training steps, while any mark captured above a rewind point becomes invalid after reallocation and is rejected by `pool_reset` / `pool_reset_checked` (`InvalidStorageMark`).
2. **Stamp `Tape`, `Var`, and `GradStore` with `epoch: u64`:** `Tape.epoch` starts at `1` and increments on every `tape_reset`. Differentiable `Var` handles inherit `tape.epoch` (`0` for non-differentiable leaves), and `GradStore.epoch` is stamped in `tape_backward_into`. `tape_backward_into` rejects `loss.epoch != tape.epoch` with `InvalidNodeId`, and `grad_has` / `grad_of` reject `v.epoch != store.epoch`.
3. **Permanent regression + formal coverage:** Both exact 4-step Quint traces are permanently guarded in `src/core/storage_tests.blood` and `src/autograd/tape_tests.blood`, alongside `formal/storage_pool.qnt` and `formal/tape.qnt`.

## Consequences

- **Stronger memory & autograd safety at zero heap cost:** Both checks are O(1) `u64` integer comparisons and preserve `@budget(max_heap_allocs: 0)` on warmed training loops.
- **Public struct layout:** `StorageMark`, `Tape`, `Var`, and `GradStore` each gain one `u64` field (`epoch`); callers constructing them via public helper functions (`pool_mark`, `tape_new`, `var_leaf`, etc.) remain source-compatible.
