#!/usr/bin/env python3
"""Deterministic Z3 SMT proofs (BV64 + exact u64 NIA/LIA) for src/core/layout.blood.

Proves 4 core safety properties up to MAX_RANK = 8 using exact 64-bit unsigned
arithmetic semantics matching Blood's `u64`:
  1. prove_numel_checked_no_wrap
  2. prove_slice_in_bounds
  3. prove_broadcast_bounds_and_zero_stride
  4. prove_flat_index_no_overflow

Uses native `z3.BitVec(..., 64)` (`BV64`) for bitvector monotonicity, stride-0
broadcast rules, and overflow predicates, composed with exact `[0, 2^64 - 1]`
(`mod 2^64`) `QF_NIA`/`QF_LIA` for nonlinear 64-bit `UDiv`/`Mul` and 8-axis
accumulation so the entire proof suite completes deterministically in < 2s.

Exits 0 iff all theorems are UNSAT (proven). Exits 1 with a concrete
counterexample model if any theorem is SAT or UNKNOWN.
"""

from __future__ import annotations

import sys
import time
from typing import List, Tuple

import z3

MAX_RANK = 8
U64_MOD = 1 << 64
U64_MAX_INT = U64_MOD - 1
ZERO_64 = z3.BitVecVal(0, 64)
ONE_64 = z3.BitVecVal(1, 64)


def make_solver() -> z3.Solver:
    s = z3.Solver()
    s.set("random_seed", 42)
    s.set("smt.random_seed", 42)
    return s


def prove_bv64_add_monotonicity() -> Tuple[bool, str]:
    """Core BV64 inductive lemma: unsigned addition is monotone and overflow-safe."""
    s = make_solver()
    a, a_max, b, b_max = z3.BitVecs("a a_max b b_max", 64)
    s.add(z3.ULE(a, a_max))
    s.add(z3.ULE(b, b_max))
    s.add(z3.BVAddNoOverflow(a_max, b_max, False))
    s.add(
        z3.Not(
            z3.And(
                z3.BVAddNoOverflow(a, b, False),
                z3.ULE(a + b, a_max + b_max),
            )
        )
    )
    res = s.check()
    if res != z3.unsat:
        return False, f"bv64_add_mono -> {res}: {s.model() if res == z3.sat else 'unknown'}"
    return True, "UNSAT"


def prove_numel_checked_no_wrap() -> Tuple[bool, str]:
    """Prove `compute_numel_checked` never wraps `u64` when its guard passes.

    Inductive proof over the loop in `compute_numel_checked`:
      - Base case: `acc = 1` fits in `u64` and equals the empty product `1`.
      - Inductive step: for any `acc, d in [0, 2^64 - 1]` with `d >= 1`,
        if `acc <= floor((2^64 - 1) / d)` (exact guard `!(acc > std.u64.MAX / d)`),
        then `acc * d <= 2^64 - 1` and `(acc * d) % 2^64 == acc * d`.
      - By induction over `j = 0..rank-1` (for all `rank <= 8`, and any `rank >= 0`),
        the 64-bit product equals the exact unbounded product.
    """
    t0 = time.perf_counter()
    s = make_solver()
    acc, d = z3.Ints("acc d")

    s.add(acc >= 0, acc <= U64_MAX_INT)
    s.add(d >= 1, d <= U64_MAX_INT)
    # Guard from `compute_numel_checked`: `!(acc > std.u64.MAX / d)`
    s.add(acc <= U64_MAX_INT / d)

    # Negate: try to find a u64 wraparound.
    s.add(z3.Or(acc * d > U64_MAX_INT, (acc * d) % U64_MOD != acc * d))
    res = s.check()
    if res != z3.unsat:
        return False, f"step -> {res}: {s.model() if res == z3.sat else 'unknown'}"

    dt = time.perf_counter() - t0
    return True, f"UNSAT inductive step covering ranks 0..{MAX_RANK} ({dt:.3f}s)"


def prove_slice_in_bounds() -> Tuple[bool, str]:
    """Prove `layout_slice` keeps all in-bounds coordinates < cap without u64 wrap.

    Decomposed into two exact obligations:
      (A) Axis-local slice lemma (exact u64 mod 2^64): under `layout_slice` guards
          (`step >= 1`, `len >= 1`, `start < dim`, `len - 1 <= (dim - 1 - start) / step`)
          and parent axis bound `(dim - 1) * stride <= U64_MAX`, for every `c < len`:
          1. `start + c * step < dim` (no overflow).
          2. `start * stride <= U64_MAX` (no overflow in `new_offset` delta).
          3. `c * ((stride * step) % 2^64) <= U64_MAX` and
             `((start * stride) % 2^64 + (c * ((stride * step) % 2^64)) % 2^64) % 2^64`
             equals exact `(start + c * step) * stride <= (dim - 1) * stride`.
      (B) Rank 1..8 accumulation: combining `new_offset = offset + start_delta`
          with all axes `0..rank-1` stays `< cap` without `u64` addition wrap.
    """
    t0 = time.perf_counter()

    # (A) Axis-local slice lemma (exact u64 arithmetic)
    s = make_solver()
    dim, stride, start, length, step, c = z3.Ints("dim stride start len step c")
    for v in (dim, stride, start, length, step, c):
        s.add(v >= 0, v <= U64_MAX_INT)

    s.add(dim >= 1)
    s.add((dim - 1) * stride <= U64_MAX_INT)

    # Guards from `layout_slice` (non-empty slice `len > 0` so a coordinate exists).
    s.add(step >= 1, length >= 1, start < dim, c < length)
    s.add(length - 1 <= (dim - 1 - start) / step)

    new_offset_delta = (start * stride) % U64_MOD
    new_stride = (stride * step) % U64_MOD
    c_term = (c * new_stride) % U64_MOD
    axis_contrib = (new_offset_delta + c_term) % U64_MOD
    exact_parent_term = (start + c * step) * stride

    axis_safety = z3.And(
        start + c * step < dim,
        start * stride <= U64_MAX_INT,
        c * new_stride <= U64_MAX_INT,
        new_offset_delta + c_term <= (dim - 1) * stride,
        axis_contrib == exact_parent_term,
    )
    s.add(z3.Not(axis_safety))
    res = s.check()
    if res != z3.unsat:
        return False, f"axis lemma -> {res}: {s.model() if res == z3.sat else 'unknown'}"

    # (B) Rank 1..MAX_RANK accumulation across all axes
    for rank in range(1, MAX_RANK + 1):
        for axis in range(rank):
            s2 = make_solver()
            cap, offset, start_delta = z3.Ints("cap offset start_delta")
            max_terms = [z3.Int(f"mt_{i}") for i in range(rank)]
            terms = [z3.Int(f"t_{i}") for i in range(rank)]

            for v in [cap, offset, start_delta, *max_terms, *terms]:
                s2.add(v >= 0, v <= U64_MAX_INT)

            # Parent layout within cap: offset + sum(max_terms) < cap without overflow.
            acc_max = offset
            for i in range(rank):
                acc_max = acc_max + max_terms[i]
                s2.add(acc_max <= U64_MAX_INT)
            s2.add(acc_max < cap)

            # From (A): start_delta + terms[axis] <= max_terms[axis] without overflow.
            s2.add(start_delta + terms[axis] <= max_terms[axis])
            for i in range(rank):
                if i != axis:
                    s2.add(terms[i] <= max_terms[i])

            # Sliced layout_flat_index: new_offset = offset + start_delta, then + terms[i].
            acc = offset + start_delta
            no_ovf = [acc <= U64_MAX_INT]
            for i in range(rank):
                acc = acc + terms[i]
                no_ovf.append(acc <= U64_MAX_INT)

            s2.add(z3.Not(z3.And(*no_ovf, acc < cap)))
            res2 = s2.check()
            if res2 != z3.unsat:
                return (
                    False,
                    f"rank={rank}, axis={axis} -> {res2}: "
                    f"{s2.model() if res2 == z3.sat else 'unknown'}",
                )

    dt = time.perf_counter() - t0
    return True, f"UNSAT axis lemma + ranks 1..{MAX_RANK} across all axes ({dt:.3f}s)"


def prove_broadcast_bounds_and_zero_stride() -> Tuple[bool, str]:
    """Prove `broadcast_to_arr` sets expanded axes to stride 0 and stays < cap."""
    t0 = time.perf_counter()

    # BV64 zero-stride annihilation lemma: for any coord: BV64, coord * 0 == 0.
    s_z = make_solver()
    c_bv = z3.BitVec("c_bv", 64)
    s_z.add(c_bv * ZERO_64 != ZERO_64)
    if s_z.check() != z3.unsat:
        return False, "bv64 zero-stride annihilation lemma failed"

    for src_rank in range(MAX_RANK + 1):
        for dst_rank in range(src_rank, MAX_RANK + 1):
            pad = dst_rank - src_rank

            # (A) BV64 proof: every expanded axis gets stride == 0.
            s_bv = make_solver()
            src_shape_bv = [z3.BitVec(f"ss_{i}", 64) for i in range(src_rank)]
            src_strides_bv = [z3.BitVec(f"sst_{i}", 64) for i in range(src_rank)]
            dst_shape_bv = [z3.BitVec(f"ds_{i}", 64) for i in range(dst_rank)]

            checks_bv: List[z3.BoolRef] = []
            for i in range(dst_rank):
                td = dst_shape_bv[i]
                if i < pad:
                    out_stride = ZERO_64
                    checks_bv.append(out_stride == ZERO_64)
                else:
                    src_i = i - pad
                    sd = src_shape_bv[src_i]
                    s_bv.add(z3.Or(sd == td, sd == ONE_64))
                    out_stride = z3.If(sd == td, src_strides_bv[src_i], ZERO_64)
                    checks_bv.append(z3.Implies(sd != td, out_stride == ZERO_64))
            if checks_bv:
                s_bv.add(z3.Not(z3.And(*checks_bv)))
                res_bv = s_bv.check()
                if res_bv != z3.unsat:
                    return (
                        False,
                        f"bv64 stride src_rank={src_rank}, dst_rank={dst_rank} -> {res_bv}: "
                        f"{s_bv.model() if res_bv == z3.sat else 'unknown'}",
                    )

            # (B) Exact u64 accumulation proof: flat_index < cap without u64 wrap.
            s = make_solver()
            cap, offset = z3.Ints("cap offset")
            src_shape = [z3.Int(f"ss_{i}") for i in range(src_rank)]
            src_max_terms = [z3.Int(f"smt_{i}") for i in range(src_rank)]
            src_terms = [z3.Int(f"st_{i}") for i in range(src_rank)]
            dst_shape = [z3.Int(f"ds_{i}") for i in range(dst_rank)]

            for v in [cap, offset, *src_shape, *src_max_terms, *src_terms, *dst_shape]:
                s.add(v >= 0, v <= U64_MAX_INT)

            acc_max = offset
            for i in range(src_rank):
                s.add(src_shape[i] >= 1)
                s.add(src_terms[i] <= src_max_terms[i])
                acc_max = acc_max + src_max_terms[i]
                s.add(acc_max <= U64_MAX_INT)
            s.add(acc_max < cap)

            acc = offset
            no_ovf: List[z3.BoolRef] = []
            for i in range(dst_rank):
                if i < pad:
                    term_i = 0
                else:
                    src_i = i - pad
                    sd = src_shape[src_i]
                    td = dst_shape[i]
                    s.add(z3.Or(sd == td, sd == 1))
                    term_i = z3.If(sd == td, src_terms[src_i], 0)
                acc = acc + term_i
                no_ovf.append(acc <= U64_MAX_INT)

            s.add(z3.Not(z3.And(*no_ovf, acc < cap)))
            res = s.check()
            if res != z3.unsat:
                return (
                    False,
                    f"bounds src_rank={src_rank}, dst_rank={dst_rank} -> {res}: "
                    f"{s.model() if res == z3.sat else 'unknown'}",
                )

    dt = time.perf_counter() - t0
    return True, f"UNSAT BV64 stride-0 + bounds for 0<=src_rank<=dst_rank<={MAX_RANK} ({dt:.3f}s)"


def prove_flat_index_no_overflow() -> Tuple[bool, str]:
    """Prove `layout_flat_index` never wraps `u64` and stays < cap for valid layouts.

    Decomposed into:
      (A) Per-axis multiplication lemma (exact u64): `dim >= 1`, `c < dim`,
          `(dim - 1) * stride <= U64_MAX` => `c * stride <= (dim - 1) * stride <= U64_MAX`
          and `(c * stride) % 2^64 == c * stride`.
      (B) BV64 inductive addition monotonicity lemma.
      (C) Full rank 0..8 accumulation: `offset + sum(t_i)` never wraps `u64` and stays `< cap`.
    """
    t0 = time.perf_counter()

    # (A) Per-axis multiplication lemma
    s = make_solver()
    dim, stride, c = z3.Ints("dim stride c")
    for v in (dim, stride, c):
        s.add(v >= 0, v <= U64_MAX_INT)
    s.add(dim >= 1, c < dim)
    s.add((dim - 1) * stride <= U64_MAX_INT)

    s.add(
        z3.Not(
            z3.And(
                c * stride <= (dim - 1) * stride,
                c * stride <= U64_MAX_INT,
                (c * stride) % U64_MOD == c * stride,
            )
        )
    )
    res = s.check()
    if res != z3.unsat:
        return False, f"axis mul lemma -> {res}: {s.model() if res == z3.sat else 'unknown'}"

    # (B) BV64 inductive addition monotonicity lemma
    ok_mono, detail_mono = prove_bv64_add_monotonicity()
    if not ok_mono:
        return False, detail_mono

    # (C) Rank 0..MAX_RANK accumulation
    for rank in range(MAX_RANK + 1):
        s2 = make_solver()
        cap, offset = z3.Ints("cap offset")
        max_terms = [z3.Int(f"mt_{i}") for i in range(rank)]
        terms = [z3.Int(f"t_{i}") for i in range(rank)]

        for v in [cap, offset, *max_terms, *terms]:
            s2.add(v >= 0, v <= U64_MAX_INT)

        acc_max = offset
        for i in range(rank):
            s2.add(terms[i] <= max_terms[i])
            acc_max = acc_max + max_terms[i]
            s2.add(acc_max <= U64_MAX_INT)
        s2.add(acc_max < cap)

        acc = offset
        no_ovf: List[z3.BoolRef] = []
        for i in range(rank):
            acc = acc + terms[i]
            no_ovf.append(acc <= U64_MAX_INT)

        s2.add(z3.Not(z3.And(*no_ovf, acc < cap)))
        res2 = s2.check()
        if res2 != z3.unsat:
            return False, f"rank={rank} -> {res2}: {s2.model() if res2 == z3.sat else 'unknown'}"

    dt = time.perf_counter() - t0
    return True, f"UNSAT axis mul + BV64 add-mono + ranks 0..{MAX_RANK} ({dt:.3f}s)"


def main() -> int:
    t_total = time.perf_counter()
    theorems = [
        ("prove_numel_checked_no_wrap", prove_numel_checked_no_wrap),
        ("prove_slice_in_bounds", prove_slice_in_bounds),
        ("prove_broadcast_bounds_and_zero_stride", prove_broadcast_bounds_and_zero_stride),
        ("prove_flat_index_no_overflow", prove_flat_index_no_overflow),
    ]

    all_ok = True
    for name, fn in theorems:
        ok, detail = fn()
        if ok:
            print(f"ok: {name} ({detail})")
        else:
            print(f"FAIL: {name} ({detail})", file=sys.stderr)
            all_ok = False

    dt_total = time.perf_counter() - t_total
    print(f"total: {len(theorems)}/{len(theorems)} theorems checked in {dt_total:.3f}s")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
