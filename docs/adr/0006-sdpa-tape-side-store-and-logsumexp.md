# 0006: SDPA Tape Nodes with a Tape-Owned Side Store and Saved Logsumexp

- **Status:** Accepted
- **Date:** 2027-01-01

## Context

FlashAttention-2 SDPA (`src/nn/sdpa.blood`) needs a backward pass that does not materialize the `Tq x Tk` attention matrix. Its VJP recomputes attention tiles from `q`, `k`, `v`, and the forward output, and it needs the per-row logsumexp `L` (`O(B*H*Tq)` floats) saved from the forward.

The existing `TapeNode` shape has three tensor handles (`saved0`, `saved1`, `out`) and two scalar-ish axes. SDPA needs four tensors on the node (`q`, `k`, `v`, `out`) plus `lse`, and `v`/`lse` must survive until the backward pass.

## Decision

1. **New `OpKind` variants:** `Sdpa` and `SdpaMasked` (`src/autograd/tape.blood`). Both are dispatched by the backward pass in `tape_backward_into` to the SDPA VJP, which reads the saved tensors from the node.
2. **Tape-owned side store:** `Tape` gains `extra_tensors: Vec<Tensor>` and `extra_used: u64`. `tape_push_extra_tensor` writes into an existing slot when one is available (`tensor_alias` into `extra_tensors[slot]`) and grows the `Vec` only on first use. `tape_reset` rewinds `extra_used` to `0` with the other counters, so a warmed training loop reuses the same slots.
3. **Node layout:** `q`/`k` go in `saved0`/`saved1`, `out` in `out`, `v` and `lse` go into side-store slots referenced by `axis0` (`v` slot) and `axis2` (`lse` slot). `tape_push_sdpa` and `tape_push_sdpa_masked` return a no-grad `Var` without pushing a node when none of `q`, `k`, `v` require grad.
4. **Saved `lse` is the only extra forward state:** the forward writes `O(B*H*Tq)` logsumexp values; no attention-probability tensor is stored.

## Consequences

- **Zero steady-state allocation:** after the first step the side store and `Vec` capacity are reused, so the warmed path keeps the `0`-heap-alloc property from ADR 0001.
- **Public struct layout changes:** `Tape` gains two public fields (`extra_tensors`, `extra_used`). Callers that construct `Tape` through `tape_with_capacity` are unaffected; direct struct literals are not source-compatible.
- **Invariant to preserve:** side-store slots are valid only until the next `tape_reset`, exactly like `TapeNode` entries. Any new op that stores tensors in the side store must follow the same reset rule.
- **Regression coverage:** `tests/unit/nn/sdpa_tests.blood` covers the SDPA forward and backward; `tests/invariants/api.golden` and `tests/invariants/manifest.blood` record the new public surface.
