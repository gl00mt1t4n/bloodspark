---
name: Feature or Op Request
about: Propose a new tensor op, layer, optimizer, backend, or performance upgrade
title: "[Feature]: "
labels: feature
---

## Summary
What op, layer, backend, or capability should BloodSpark add?

## Reference Semantics
Link or describe the exact PyTorch / NumPy behavior (shapes, broadcasting, edge cases, backward VJP if differentiable).

## Target Regime & Notes
- Expected shapes / dtypes (`f32`, `f64`, etc.)
- Any `@budget(max_heap_allocs: 0)` or `needs`/`fails` considerations
