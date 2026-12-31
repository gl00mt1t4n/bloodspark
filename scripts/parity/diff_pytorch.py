#!/usr/bin/env python3
"""Live PyTorch differential test harness for BloodSpark.

Compiles the Blood parity runner (`scripts/parity`), generates an adversarial
test suite across all 30 core ops (plus 28 backward VJPs) in both `f32` and `f64`, executes the Blood
runner and PyTorch on the exact same inputs, and diffs shapes, values, indices,
and error conditions.

Usage:
    benchmarks/.venv/bin/python scripts/parity/diff_pytorch.py
    benchmarks/.venv/bin/python scripts/parity/diff_pytorch.py --report-only
    benchmarks/.venv/bin/python scripts/parity/diff_pytorch.py --op exp,softmax
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
PARITY_DIR = Path(__file__).resolve().parent

# Backward cases are `<base>_bwd`: forward op `base`, loss = sum(out * w) (or out if scalar),
# gradients w.r.t. every input. Deterministic w[i] = ((i % 7) + 1) * 0.5.
BWD_BASE_OPS: tuple[str, ...] = (
    "neg", "abs", "sqrt", "exp", "log",
    "add", "sub", "mul", "div",
    "add_scalar", "mul_scalar",
    "sum", "mean", "max", "sum_axis", "mean_axis", "max_axis",
    "relu", "sigmoid", "tanh", "silu", "gelu", "gelu_tanh", "softmax", "log_softmax",
    "matmul", "matmul_nt",
    "rmsnorm", "layernorm", "embedding",
    "masked_fill",
    "cat2",
    "sdpa", "sdpa_causal",
)
BWD_OPS: tuple[str, ...] = tuple(f"{op}_bwd" for op in BWD_BASE_OPS)

ALL_OPS: tuple[str, ...] = (
    # Unary (5)
    "neg",
    "abs",
    "sqrt",
    "exp",
    "log",
    # Binary (4)
    "add",
    "sub",
    "mul",
    "div",
    # Scalar (2)
    "add_scalar",
    "mul_scalar",
    # Reduce (8)
    "sum",
    "mean",
    "max",
    "argmax",
    "sum_axis",
    "mean_axis",
    "max_axis",
    "argmax_axis",
    # Activation (8)
    "relu",
    "sigmoid",
    "tanh",
    "silu",
    "gelu",
    "gelu_tanh",
    "softmax",
    "log_softmax",
    # Matmul (2)
    "matmul",
    "matmul_nt",
    # Attention (2)
    "sdpa", "sdpa_causal", "mha", "mha_causal",
    "transformer_block_ln", "transformer_block_rms",
    "clip_grad_norm",
    # Normalization (2)
    "rmsnorm",
    "layernorm",
    # Embedding (1)
    "embedding",
    # Triangular / masking (3)
    "triu",
    "tril",
    "masked_fill",
    "cat2",
) + BWD_OPS

UNARY_OPS = {"neg", "abs", "sqrt", "exp", "log"}
BINARY_OPS = {"add", "sub", "mul", "div"}
SCALAR_OPS = {"add_scalar", "mul_scalar"}
FULL_REDUCE_OPS = {"sum", "mean", "max", "argmax"}
AXIS_REDUCE_OPS = {"sum_axis", "mean_axis", "max_axis", "argmax_axis"}
SIMPLE_ACT_OPS = {"relu", "sigmoid", "tanh", "silu", "gelu", "gelu_tanh"}
AXIS_ACT_OPS = {"softmax", "log_softmax"}

TOLERANCES: dict[str, tuple[float, float]] = {
    "f32": (1e-5, 1e-4),   # (atol, rtol)
    "f64": (1e-12, 1e-10),
}

# Known, intentionally accepted divergences keyed by case id -> rationale.
EXPECTED_DIFFS: dict[str, str] = {
    # Empty mean / mean_axis: BloodSpark returns typed EmptyReduction instead of silent NaN.
    "mean__f32__empty_1d": "Strict contract: empty mean returns ERR(EmptyReduction) instead of silent NaN.",
    "mean__f32__empty_3d": "Strict contract: empty mean returns ERR(EmptyReduction) instead of silent NaN.",
    "mean__f64__empty_1d": "Strict contract: empty mean returns ERR(EmptyReduction) instead of silent NaN.",
    "mean__f64__empty_3d": "Strict contract: empty mean returns ERR(EmptyReduction) instead of silent NaN.",
    "mean_axis__f32__empty_1d_ax0": "Strict contract: empty mean_axis returns ERR(EmptyReduction) instead of silent NaN.",
    "mean_axis__f32__empty_3d_ax1_zero_dim": "Strict contract: empty mean_axis returns ERR(EmptyReduction) instead of silent NaN.",
    "mean_axis__f64__empty_1d_ax0": "Strict contract: empty mean_axis returns ERR(EmptyReduction) instead of silent NaN.",
    "mean_axis__f64__empty_3d_ax1_zero_dim": "Strict contract: empty mean_axis returns ERR(EmptyReduction) instead of silent NaN.",
    # 0-D scalar axis=0: BloodSpark strictly enforces axis < rank (AxisOutOfBounds).
    "sum_axis__f32__scalar_ax0": "Strict contract: 0-D scalar axis=0 returns ERR(AxisOutOfBounds) (requires axis < rank).",
    "sum_axis__f64__scalar_ax0": "Strict contract: 0-D scalar axis=0 returns ERR(AxisOutOfBounds) (requires axis < rank).",
    "mean_axis__f32__scalar_ax0": "Strict contract: 0-D scalar axis=0 returns ERR(AxisOutOfBounds) (requires axis < rank).",
    "mean_axis__f64__scalar_ax0": "Strict contract: 0-D scalar axis=0 returns ERR(AxisOutOfBounds) (requires axis < rank).",
    "max_axis__f32__scalar_ax0": "Strict contract: 0-D scalar axis=0 returns ERR(AxisOutOfBounds) (requires axis < rank).",
    "max_axis__f64__scalar_ax0": "Strict contract: 0-D scalar axis=0 returns ERR(AxisOutOfBounds) (requires axis < rank).",
    "argmax_axis__f32__scalar_ax0": "Strict contract: 0-D scalar axis=0 returns ERR(AxisOutOfBounds) (requires axis < rank).",
    "argmax_axis__f64__scalar_ax0": "Strict contract: 0-D scalar axis=0 returns ERR(AxisOutOfBounds) (requires axis < rank).",
    "softmax__f32__scalar_ax0": "Strict contract: 0-D scalar axis=0 returns ERR(AxisOutOfBounds) (requires axis < rank).",
    "softmax__f64__scalar_ax0": "Strict contract: 0-D scalar axis=0 returns ERR(AxisOutOfBounds) (requires axis < rank).",
    "log_softmax__f32__scalar_ax0": "Strict contract: 0-D scalar axis=0 returns ERR(AxisOutOfBounds) (requires axis < rank).",
    "log_softmax__f64__scalar_ax0": "Strict contract: 0-D scalar axis=0 returns ERR(AxisOutOfBounds) (requires axis < rank).",
    # Large-mean f32 cancellation: BloodSpark's cold-path f64 reduction computes the exact mean (1e7 + 0.25),
    # whereas PyTorch CPU f32 rounds mean to 1e7 (ULP=1.0) and collapses the first 3 centered elements to 0.
    "layernorm__f32__large_mean_cancel_1x4": "Higher precision: BloodSpark f64 cold-path avoids f32 mean-rounding cancellation (exact f64 case passes).",
    # GELU +/-Inf continuous limits: BloodSpark returns exact limits (gelu(-Inf)=0, dgelu(+Inf)=1, dgelu(-Inf)=0)
    # and avoids f32 x^3 overflow at +/-1e20, whereas PyTorch evaluates raw IEEE (+/-Inf)*0 -> NaN.
    "gelu__f32__ieee_edges": "Continuous limit: gelu(-Inf) returns 0.0 instead of PyTorch's raw IEEE (-Inf)*0 = NaN.",
    "gelu__f64__ieee_edges": "Continuous limit: gelu(-Inf) returns 0.0 instead of PyTorch's raw IEEE (-Inf)*0 = NaN.",
    "gelu_tanh__f32__ieee_edges": "Continuous limit: gelu_tanh(-Inf) returns 0.0 instead of PyTorch's raw IEEE (-Inf)*0 = NaN.",
    "gelu_tanh__f64__ieee_edges": "Continuous limit: gelu_tanh(-Inf) returns 0.0 instead of PyTorch's raw IEEE (-Inf)*0 = NaN.",
    "gelu_bwd__f32__ieee_vals": "Continuous limit: d/dx gelu(+/-Inf) returns 1.0/0.0 instead of PyTorch's raw IEEE (+/-Inf)*0 = NaN.",
    "gelu_bwd__f64__ieee_vals": "Continuous limit: d/dx gelu(+/-Inf) returns 1.0/0.0 instead of PyTorch's raw IEEE (+/-Inf)*0 = NaN.",
    "gelu_tanh_bwd__f32__ieee_vals": "Continuous limit: d/dx gelu_tanh(+/-Inf, +/-1e20) returns 1.0/0.0 instead of PyTorch's Inf*0 = NaN.",
    "gelu_tanh_bwd__f64__ieee_vals": "Continuous limit: d/dx gelu_tanh(+/-Inf) returns 1.0/0.0 instead of PyTorch's Inf*0 = NaN.",
}

NAN = float("nan")
INF = float("inf")
NINF = float("-inf")


@dataclass(frozen=True)
class TestCase:
    id: str
    op: str
    dtype: str
    shape_a: list[int]
    vals_a: list[float]
    shape_b: list[int] | None = None
    vals_b: list[float] | None = None
    param: str = "-"


@dataclass(frozen=True)
class RunResult:
    kind: str  # "OK", "OK_IDX", "ERR", "MISSING"
    shape: list[int] | None = None  # None for ERR/MISSING; [] for SCALAR; [len] for vec OK_IDX
    vals: list[float] | None = None
    indices: list[int] | None = None
    is_scalar_idx: bool = False
    error: str | None = None
    # OK_GRAD only: grad w.r.t. the second and optional third input (None for unary/binary ops).
    shape_b: list[int] | None = None
    vals_b: list[float] | None = None
    shape_c: list[int] | None = None
    vals_c: list[float] | None = None

    def summary(self) -> str:
        if self.kind == "OK":
            assert self.shape is not None and self.vals is not None
            preview = ", ".join(fmt_float(v) for v in self.vals[:8])
            if len(self.vals) > 8:
                preview += f", ... ({len(self.vals)} total)"
            return f"OK shape={self.shape} vals=[{preview}]"
        if self.kind == "OK_IDX":
            assert self.indices is not None
            if self.is_scalar_idx:
                return f"OK_IDX SCALAR val={self.indices[0]}"
            preview = ", ".join(str(i) for i in self.indices[:12])
            if len(self.indices) > 12:
                preview += f", ... ({len(self.indices)} total)"
            return f"OK_IDX len={len(self.indices)} vals=[{preview}]"
        if self.kind == "OK_GRAD":
            assert self.shape is not None and self.vals is not None
            out = f"OK_GRAD grad_a shape={self.shape} vals={len(self.vals)}"
            if self.shape_b is not None:
                out += f" grad_b shape={self.shape_b} vals={len(self.vals_b or [])}"
            if self.shape_c is not None:
                out += f" grad_c shape={self.shape_c} vals={len(self.vals_c or [])}"
            return out
        if self.kind == "ERR":
            return f"ERR({self.error})"
        return f"MISSING({self.error})"


# ---------------------------------------------------------------------------
# Protocol formatting & parsing
# ---------------------------------------------------------------------------


def fmt_float(v: float) -> str:
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "Inf" if v > 0.0 else "-Inf"
    if v == 0.0:
        return "-0.0" if math.copysign(1.0, v) < 0.0 else "0.0"
    return repr(float(v))


def fmt_shape(shape: list[int] | None) -> str:
    if shape is None:
        return "-"
    if len(shape) == 0:
        return "SCALAR"
    return ",".join(str(d) for d in shape)


def fmt_vals(vals: list[float] | None) -> str:
    if vals is None:
        return "-"
    if len(vals) == 0:
        return "EMPTY"
    return ",".join(fmt_float(v) for v in vals)


def fmt_index_vals(vals: list[float] | None) -> str:
    if vals is None or len(vals) == 0:
        return "EMPTY"
    return ",".join(str(int(v)) for v in vals)


def serialize_case(c: TestCase) -> str:
    assert "|" not in c.id, f"case id contains '|': {c.id}"
    return "|".join(
        [
            c.id,
            c.op,
            c.dtype,
            fmt_shape(c.shape_a),
            fmt_vals(c.vals_a),
            fmt_shape(c.shape_b),
            fmt_index_vals(c.vals_b) if c.op.startswith("embedding") else fmt_vals(c.vals_b),
            c.param,
        ]
    )


def parse_float_token(tok: str) -> float:
    t = tok.strip()
    low = t.lower()
    if low in ("nan", "+nan", "-nan"):
        return NAN
    if low in ("inf", "+inf", "infinity", "+infinity"):
        return INF
    if low in ("-inf", "-infinity"):
        return NINF
    return float(t)


def parse_tensor_fields(shape_str: str, vals_str: str) -> tuple[list[int], list[float]]:
    shape = [] if shape_str == "SCALAR" else [int(d) for d in shape_str.split(",")]
    vals = [] if vals_str == "EMPTY" else [parse_float_token(x) for x in vals_str.split(",")]
    return shape, vals


def parse_output_file(path: Path) -> dict[str, RunResult]:
    results: dict[str, RunResult] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split("|")
        if len(parts) < 3:
            raise ValueError(f"{path}:{lineno}: malformed output line: {raw!r}")
        cid, status = parts[0], parts[1]
        if status == "ERR":
            err_name = parts[2] if len(parts) >= 3 else "UnknownError"
            results[cid] = RunResult(kind="ERR", error=err_name)
        elif status == "OK":
            if len(parts) != 4:
                raise ValueError(f"{path}:{lineno}: expected 4 fields for OK, got {len(parts)}: {raw!r}")
            shape_str, vals_str = parts[2], parts[3]
            shape = [] if shape_str == "SCALAR" else [int(d) for d in shape_str.split(",")]
            vals = [] if vals_str == "EMPTY" else [parse_float_token(x) for x in vals_str.split(",")]
            results[cid] = RunResult(kind="OK", shape=shape, vals=vals)
        elif status == "OK_GRAD":
            if len(parts) not in (6, 8):
                raise ValueError(f"{path}:{lineno}: expected 6 or 8 fields for OK_GRAD, got {len(parts)}: {raw!r}")
            shape_a, vals_a = parse_tensor_fields(parts[2], parts[3])
            if parts[4] == "-" and parts[5] == "-":
                results[cid] = RunResult(kind="OK_GRAD", shape=shape_a, vals=vals_a)
            elif len(parts) == 6:
                shape_b, vals_b = parse_tensor_fields(parts[4], parts[5])
                results[cid] = RunResult(
                    kind="OK_GRAD", shape=shape_a, vals=vals_a, shape_b=shape_b, vals_b=vals_b
                )
            else:
                shape_b, vals_b = parse_tensor_fields(parts[4], parts[5])
                shape_c, vals_c = parse_tensor_fields(parts[6], parts[7])
                results[cid] = RunResult(
                    kind="OK_GRAD",
                    shape=shape_a,
                    vals=vals_a,
                    shape_b=shape_b,
                    vals_b=vals_b,
                    shape_c=shape_c,
                    vals_c=vals_c,
                )
        elif status == "OK_IDX":
            if len(parts) != 4:
                raise ValueError(f"{path}:{lineno}: expected 4 fields for OK_IDX, got {len(parts)}: {raw!r}")
            shape_str, vals_str = parts[2], parts[3]
            if shape_str == "SCALAR":
                idx = int(vals_str)
                results[cid] = RunResult(kind="OK_IDX", shape=[], indices=[idx], is_scalar_idx=True)
            else:
                expected_len = int(shape_str)
                indices = [] if vals_str == "EMPTY" else [int(x) for x in vals_str.split(",")]
                if len(indices) != expected_len:
                    raise ValueError(
                        f"{path}:{lineno}: OK_IDX len mismatch ({expected_len} vs {len(indices)}): {raw!r}"
                    )
                results[cid] = RunResult(kind="OK_IDX", shape=[expected_len], indices=indices, is_scalar_idx=False)
        else:
            raise ValueError(f"{path}:{lineno}: unknown status {status!r}: {raw!r}")
    return results


# ---------------------------------------------------------------------------
# Blood runner compilation & execution
# ---------------------------------------------------------------------------


def resolve_blood_bin() -> tuple[str, dict[str, str]]:
    env = os.environ.copy()
    home_blood_dir = str(Path.home() / ".blood/bin")
    path_entries = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
    if home_blood_dir not in path_entries:
        env["PATH"] = os.pathsep.join([home_blood_dir, *path_entries]) if path_entries else home_blood_dir

    explicit = env.get("BLOOD_BIN")
    if explicit and Path(explicit).is_file():
        return explicit, env
    found = shutil.which("blood", path=env["PATH"])
    if found:
        return found, env
    fallback = Path.home() / ".blood/bin/blood"
    if fallback.is_file():
        return str(fallback), env
    raise FileNotFoundError(
        "Could not locate `blood` compiler. Set BLOOD_BIN or add ~/.blood/bin to PATH."
    )


def detect_parity_entry() -> str:
    pkg_file = PARITY_DIR / "package.blood"
    pkg_name = "bloodspark_parity"
    if pkg_file.is_file():
        m = re.search(r'name\s*:\s*"([^"]+)"', pkg_file.read_text(encoding="utf-8"))
        if m:
            pkg_name = m.group(1)
    return f"{pkg_name}.main"


def build_blood_runner(out_bin: Path) -> Path:
    blood_bin, env = resolve_blood_bin()
    entry = detect_parity_entry()
    cmd = [blood_bin, "build", "--opt", "3", entry, "-o", str(out_bin)]
    proc = subprocess.run(
        cmd,
        cwd=str(PARITY_DIR),
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        msg = [f"blood build failed (exit {proc.returncode}): {' '.join(cmd)}"]
        if proc.stdout.strip():
            msg.append(f"--- stdout ---\n{proc.stdout.strip()}")
        if proc.stderr.strip():
            msg.append(f"--- stderr ---\n{proc.stderr.strip()}")
        raise RuntimeError("\n".join(msg))
    if not out_bin.is_file():
        raise FileNotFoundError(f"blood build succeeded but binary not found at {out_bin}")
    return out_bin


def run_blood_runner(runner_bin: Path, cases_path: Path, out_path: Path) -> dict[str, RunResult]:
    proc = subprocess.run(
        [str(runner_bin), str(cases_path), str(out_path)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        msg = [f"parity runner failed (exit {proc.returncode}): {runner_bin} {cases_path} {out_path}"]
        if proc.stdout.strip():
            msg.append(f"--- stdout ---\n{proc.stdout.strip()}")
        if proc.stderr.strip():
            msg.append(f"--- stderr ---\n{proc.stderr.strip()}")
        raise RuntimeError("\n".join(msg))
    if not out_path.is_file():
        raise FileNotFoundError(f"parity runner did not write output file: {out_path}")
    return parse_output_file(out_path)


# ---------------------------------------------------------------------------
# Adversarial test suite generation (all 26 ops x {f32, f64})
# ---------------------------------------------------------------------------


def emb_table(v: int, d: int) -> list[float]:
    # Exact binary fractions, so the table is identical in f32 and f64.
    return [0.125 * (((i * 7 + 3) % 13) - 6) for i in range(v * d)]


def build_test_suite(
    ops_filter: set[str] | None = None,
    dtypes: tuple[str, ...] = ("f32", "f64"),
) -> list[TestCase]:
    cases: list[TestCase] = []
    seen_ids: set[str] = set()

    def add(
        op: str,
        dtype: str,
        tag: str,
        shape_a: list[int],
        vals_a: list[float],
        shape_b: list[int] | None = None,
        vals_b: list[float] | None = None,
        param: str = "-",
    ) -> None:
        if ops_filter is not None and op not in ops_filter:
            return
        cid = f"{op}__{dtype}__{tag}"
        assert cid not in seen_ids, f"duplicate case id: {cid}"
        seen_ids.add(cid)
        cases.append(
            TestCase(
                id=cid,
                op=op,
                dtype=dtype,
                shape_a=shape_a,
                vals_a=vals_a,
                shape_b=shape_b,
                vals_b=vals_b,
                param=param,
            )
        )

    ieee_edges = [0.0, -0.0, NAN, INF, NINF, 1e20, -1e20, 1e-20]
    # 9-element vector exercises both 4/8-wide SIMD loops and scalar tail
    simd_plus_tail_pos = [0.25, 0.5, 1.0, 1.5, 2.0, 3.25, 4.5, 8.0, 16.0]
    simd_plus_tail_mix = [-4.5, -2.0, -0.5, -0.0, 0.0, 0.5, 1.25, 3.0, 6.5]

    for dt in dtypes:
        # -------------------------------------------------------------------
        # 1. Unary ops: neg, abs, sqrt, exp, log
        # -------------------------------------------------------------------
        for op in ("neg", "abs", "sqrt", "exp", "log"):
            add(op, dt, "normal_2x3", [2, 3], [0.5, 1.0, 2.0, 4.0, 9.0, 16.0])
            add(op, dt, "negative_mix", [2, 3], [-4.0, -1.5, -0.25, 0.25, 1.5, 4.0])
            add(op, dt, "simd_tail_9", [9], simd_plus_tail_pos if op in ("sqrt", "log") else simd_plus_tail_mix)
            add(op, dt, "scalar_pos", [], [2.25])
            add(op, dt, "scalar_neg", [], [-2.25])
            add(op, dt, "empty_1d", [0], [])
            add(op, dt, "empty_3d", [2, 0, 3], [])
            add(op, dt, "ieee_edges", [len(ieee_edges)], ieee_edges)

        # Extra unary domain / overflow edges
        add("sqrt", dt, "domain_neg_zero_inf", [5], [-1.0, -0.0, 0.0, INF, NINF])
        add("log", dt, "domain_zero_neg_inf", [5], [0.0, -0.0, -1.0, INF, NINF])
        add("exp", dt, "overflow_underflow", [6], [1000.0, -1000.0, 88.0, -88.0, 0.0, -0.0])

        # -------------------------------------------------------------------
        # 2. Binary ops: add, sub, mul, div
        # -------------------------------------------------------------------
        for op in ("add", "sub", "mul", "div"):
            add(
                op,
                dt,
                "normal_2x3",
                [2, 3],
                [-3.0, -1.5, 0.5, 2.0, 4.5, 8.0],
                [2, 3],
                [1.5, -2.0, 0.25, 4.0, -1.5, 2.0],
            )
            add(
                op,
                dt,
                "simd_tail_9",
                [9],
                simd_plus_tail_mix,
                [9],
                [1.0, -2.0, 0.5, 3.0, -1.5, 2.5, -4.0, 0.25, 8.0],
            )
            add(op, dt, "scalar_0d", [], [3.5], [], [-1.25])
            add(op, dt, "empty_1d", [0], [], [0], [])
            add(op, dt, "empty_3d", [2, 0, 3], [], [2, 0, 3], [])
            add(
                op,
                dt,
                "bcast_2x1_1x3",
                [2, 1],
                [2.0, -3.0],
                [1, 3],
                [1.0, 4.0, -2.0],
            )
            add(
                op,
                dt,
                "bcast_2x3_3",
                [2, 3],
                [1.0, 2.0, 3.0, -4.0, -5.0, -6.0],
                [3],
                [0.5, -2.0, 4.0],
            )
            add(
                op,
                dt,
                "bcast_2x3_scalar",
                [2, 3],
                [1.0, -2.0, 3.0, -4.0, 5.0, -6.0],
                [],
                [2.5],
            )
            add(
                op,
                dt,
                "ieee_edges",
                [8],
                [0.0, -0.0, NAN, INF, NINF, INF, 1e20, 1e-20],
                [8],
                [0.0, 0.0, 1.0, NINF, NINF, 0.0, 1e20, -1e20],
            )
            add(
                op,
                dt,
                "err_bcast_incompatible",
                [2, 3],
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                [4, 5],
                [float(i) for i in range(20)],
            )

        # Extra div domain edges: 1/0, -1/0, 0/0, Inf/Inf, 1/Inf, 1/-0.0
        add(
            "div",
            dt,
            "domain_div_zero_inf",
            [6],
            [1.0, -1.0, 0.0, INF, 1.0, 1.0],
            [6],
            [0.0, 0.0, 0.0, INF, INF, -0.0],
        )

        # -------------------------------------------------------------------
        # 3. Scalar ops: add_scalar, mul_scalar
        # -------------------------------------------------------------------
        for op in ("add_scalar", "mul_scalar"):
            add(op, dt, "normal_2x3", [2, 3], [-3.0, -1.0, 0.0, 1.5, 2.5, 4.0], param="2.5")
            add(op, dt, "neg_scalar", [2, 3], [-3.0, -1.0, 0.0, 1.5, 2.5, 4.0], param="-3.25")
            add(op, dt, "simd_tail_9", [9], simd_plus_tail_mix, param="1.75")
            add(op, dt, "scalar_0d", [], [-4.5], param="2.0")
            add(op, dt, "empty_1d", [0], [], param="2.5")
            add(op, dt, "empty_3d", [2, 0, 3], [], param="2.5")
            add(op, dt, "ieee_vals", [len(ieee_edges)], ieee_edges, param="2.0")
            add(op, dt, "scalar_zero", [4], [-2.0, 0.0, INF, NAN], param="0.0")
            add(op, dt, "scalar_neg_zero", [4], [-2.0, 0.0, 3.0, INF], param="-0.0")
            add(op, dt, "scalar_inf", [4], [-2.0, 0.0, 3.0, NINF], param="Inf")
            add(op, dt, "scalar_nan", [3], [-1.0, 0.0, 2.0], param="NaN")

        # -------------------------------------------------------------------
        # 4. Full reductions: sum, mean, max, argmax
        # -------------------------------------------------------------------
        for op in ("sum", "mean", "max", "argmax"):
            add(op, dt, "normal_2x3", [2, 3], [-3.5, 1.0, 4.25, -0.5, 2.0, 4.25])
            add(op, dt, "all_neg", [2, 3], [-10.0, -5.5, -2.25, -8.0, -1.5, -3.0])
            add(op, dt, "simd_tail_9", [9], simd_plus_tail_mix)
            add(op, dt, "scalar_0d", [], [-3.25])
            add(op, dt, "empty_1d", [0], [])
            add(op, dt, "empty_3d", [2, 0, 3], [])
            add(op, dt, "tie_break", [5], [1.0, 5.0, 5.0, 2.0, 5.0])
            add(op, dt, "ieee_nan_first", [4], [NAN, 1.0, 2.0, 3.0])
            add(op, dt, "ieee_nan_mid", [4], [1.0, NAN, 5.0, 2.0])
            add(op, dt, "ieee_inf", [5], [-1.0, INF, 2.0, NINF, 0.0])
            add(op, dt, "ieee_pos_inf_only", [4], [-10.0, 0.0, INF, 1e20])
            add(op, dt, "ieee_neg_inf_only", [3], [NINF, NINF, NINF])
            add(op, dt, "ieee_large_small", [4], [1e20, -1e20, 1e-20, -0.0])

        # -------------------------------------------------------------------
        # 5. Axis reductions: sum_axis, mean_axis, max_axis
        # -------------------------------------------------------------------
        for op in ("sum_axis", "mean_axis", "max_axis"):
            add(op, dt, "2x3_ax0_kd0", [2, 3], [-2.0, 1.5, 3.0, 4.0, -5.0, 2.5], param="0,0")
            add(op, dt, "2x3_ax0_kd1", [2, 3], [-2.0, 1.5, 3.0, 4.0, -5.0, 2.5], param="0,1")
            add(op, dt, "2x3_ax1_kd0", [2, 3], [-2.0, 1.5, 3.0, 4.0, -5.0, 2.5], param="1,0")
            add(op, dt, "2x3_ax1_kd1", [2, 3], [-2.0, 1.5, 3.0, 4.0, -5.0, 2.5], param="1,1")
            add(
                op,
                dt,
                "2x3x2_ax1_kd0",
                [2, 3, 2],
                [-1.0, 2.0, 3.0, -4.0, 5.0, 0.5, -2.5, 1.5, 0.0, -0.5, 6.0, -3.0],
                param="1,0",
            )
            add(op, dt, "1d_ax0_kd0", [4], [-1.5, 2.0, -0.5, 4.0], param="0,0")
            add(op, dt, "scalar_ax0", [], [3.5], param="0,0")
            add(op, dt, "empty_1d_ax0", [0], [], param="0,0")
            add(op, dt, "empty_3d_ax1_zero_dim", [2, 0, 3], [], param="1,0")
            add(op, dt, "empty_3d_ax0_nonzero_dim", [2, 0, 3], [], param="0,0")
            add(op, dt, "ieee_edges_ax1", [2, 4], [0.0, -0.0, NAN, 1.0, INF, NINF, 1e20, -1e20], param="1,0")
            add(op, dt, "err_axis_oob_5", [2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], param="5,0")
            add(op, dt, "err_axis_oob_2", [2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], param="2,1")

        # -------------------------------------------------------------------
        # 6. argmax_axis (param is `axis` only)
        # -------------------------------------------------------------------
        add("argmax_axis", dt, "2x3_ax0", [2, 3], [-2.0, 5.0, 3.0, 4.0, 5.0, -1.0], param="0")
        add("argmax_axis", dt, "2x3_ax1", [2, 3], [-2.0, 5.0, 5.0, 4.0, 1.0, 4.0], param="1")
        add(
            "argmax_axis",
            dt,
            "2x3x2_ax1",
            [2, 3, 2],
            [-1.0, 2.0, 3.0, -4.0, 2.5, 0.5, -2.5, 1.5, 0.0, -0.5, 6.0, -3.0],
            param="1",
        )
        add("argmax_axis", dt, "1d_ax0", [4], [-1.5, 2.0, 2.0, -0.5], param="0")
        add("argmax_axis", dt, "scalar_ax0", [], [3.5], param="0")
        add("argmax_axis", dt, "empty_1d_ax0", [0], [], param="0")
        add("argmax_axis", dt, "empty_3d_ax1_zero_dim", [2, 0, 3], [], param="1")
        add("argmax_axis", dt, "empty_3d_ax0_nonzero_dim", [2, 0, 3], [], param="0")
        add(
            "argmax_axis",
            dt,
            "ieee_nan_inf_ax1",
            [2, 4],
            [1.0, NAN, 3.0, 2.0, -1.0, INF, 2.0, NINF],
            param="1",
        )
        add("argmax_axis", dt, "err_axis_oob_5", [2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], param="5")

        # -------------------------------------------------------------------
        # 7. Pointwise activations: relu, sigmoid, tanh, silu, gelu, gelu_tanh
        # -------------------------------------------------------------------
        for op in ("relu", "sigmoid", "tanh", "silu", "gelu", "gelu_tanh"):
            add(op, dt, "normal_2x3", [2, 3], [-3.0, -1.0, -0.25, 0.0, 0.5, 2.5])
            add(op, dt, "simd_tail_9", [9], simd_plus_tail_mix)
            add(op, dt, "scalar_pos", [], [1.5])
            add(op, dt, "scalar_neg", [], [-1.5])
            add(op, dt, "empty_1d", [0], [])
            add(op, dt, "empty_3d", [2, 0, 3], [])
            add(op, dt, "ieee_edges", [len(ieee_edges)], ieee_edges)
            add(op, dt, "extreme_magnitudes", [6], [-1000.0, -50.0, -1e-10, 1e-10, 50.0, 1000.0])

        # -------------------------------------------------------------------
        # 8. Axis activations: softmax, log_softmax
        # -------------------------------------------------------------------
        for op in ("softmax", "log_softmax"):
            add(op, dt, "normal_1d", [4], [-2.0, -0.5, 0.5, 2.0], param="0")
            add(op, dt, "normal_2x3_ax0", [2, 3], [-1.0, 0.0, 1.0, 2.0, -2.0, 0.5], param="0")
            add(op, dt, "normal_2x3_ax1", [2, 3], [-1.0, 0.0, 1.0, 2.0, -2.0, 0.5], param="1")
            add(op, dt, "stability_large_pos", [3], [1000.0, 1001.0, 999.0], param="0")
            add(op, dt, "stability_large_neg", [2], [-1000.0, -999.0], param="0")
            add(
                op,
                dt,
                "stability_2x3_ax1",
                [2, 3],
                [1000.0, 1001.0, 999.0, -1000.0, -999.0, -1001.0],
                param="1",
            )
            add(op, dt, "all_zeros", [3], [0.0, 0.0, 0.0], param="0")
            add(op, dt, "scalar_ax0", [], [1.5], param="0")
            add(op, dt, "empty_1d_ax0", [0], [], param="0")
            add(op, dt, "empty_3d_ax1_zero_dim", [2, 0, 3], [], param="1")
            add(op, dt, "empty_3d_ax2_nonzero_dim", [2, 0, 3], [], param="2")
            add(op, dt, "ieee_neg_inf_mask", [3], [NINF, 0.0, 1.0], param="0")
            add(op, dt, "ieee_all_neg_inf", [2], [NINF, NINF], param="0")
            add(op, dt, "ieee_pos_inf", [3], [INF, 1.0, 2.0], param="0")
            add(op, dt, "ieee_nan", [3], [NAN, 1.0, 2.0], param="0")
            add(op, dt, "err_axis_oob_5", [2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], param="5")

        # -------------------------------------------------------------------
        # 8b. Triangular / masking: triu, tril, masked_fill
        for op in ("triu", "tril"):
            add(op, dt, "2x3_k0", [2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], param="0")
            add(op, dt, "2x3_k1", [2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], param="1")
            add(op, dt, "2x3_km1", [2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], param="-1")
            add(op, dt, "2x3_k5", [2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], param="5")
            add(op, dt, "3x3_k0_negzero", [3, 3], [-1.0, -0.0, 2.0, 0.0, -3.0, 4.0, NAN, INF, -INF], param="0")
        add("masked_fill", dt, "mixed_mask", [2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3], [1.0, 0.0, 1.0, 0.0, 0.0, 1.0], param="-7.5")
        add("masked_fill", dt, "all_false", [2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], param="-7.5")
        add("masked_fill", dt, "nan_fill", [4], [1.0, 2.0, 3.0, 4.0], [4], [0.0, 1.0, 0.0, 1.0], param="NaN")
        add("cat2", dt, "1d_ax0", [2], [1.0, 2.0], [3], [3.0, 4.0, 5.0], param="0")
        add("cat2", dt, "2d_ax1", [2, 2], [1.0, 2.0, 3.0, 4.0], [2, 1], [10.0, 20.0], param="1")
        add("cat2", dt, "cls_bcast_3x1x2_3x2x2", [1, 1, 2], [9.0, -9.0], [3, 2, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 11.0, 12.0, 13.0, 14.0], param="1;3,1,2")
        add("cat2", dt, "nan_inf_ax0", [2], [NAN, NINF], [2], [INF, 3.5], param="0")
        # -------------------------------------------------------------------
        # 9a. Attention (sdpa forward and backward; dQ, dK)
        # -------------------------------------------------------------------
        sh_attn = [1, 2, 3, 4]
        q_attn = attn_vals(24, 7, 3)
        k_attn = attn_vals(24, 5, 1)
        v_attn = fmt_csv(attn_vals(24, 3, 9))
        add("sdpa", dt, "normal_1x2x3x4", sh_attn, q_attn, sh_attn, k_attn, param=v_attn)
        add("sdpa_causal", dt, "normal_1x2x3x4", sh_attn, q_attn, sh_attn, k_attn, param=v_attn)
        add("sdpa_bwd", dt, "normal_1x2x3x4", sh_attn, q_attn, sh_attn, k_attn, param=v_attn)
        add("sdpa_causal_bwd", dt, "normal_1x2x3x4", sh_attn, q_attn, sh_attn, k_attn, param=v_attn)
        add("sdpa_causal", dt, "single_token_1x1x1x2", [1, 1, 1, 2], attn_vals(2, 7, 3), [1, 1, 1, 2], attn_vals(2, 5, 1), param=fmt_csv(attn_vals(2, 3, 9)))
        add("mha", dt, "normal_1x3x4_h2", [1, 3, 4], attn_vals(12, 7, 3), [4, 4, 4], attn_vals(64, 5, 1), param="2")
        add("mha_causal", dt, "normal_1x3x4_h2", [1, 3, 4], attn_vals(12, 7, 3), [4, 4, 4], attn_vals(64, 5, 1), param="2")
        # Pre-norm transformer block; packed weights [6, D, D] with mlp_hidden_dim = D.
        blk_w = attn_vals(96, 5, 1)
        for causal_flag, causal_tag in (("0", "bidir"), ("1", "causal")):
            add("transformer_block_ln", dt, f"{causal_tag}_1x3x4_h2", [1, 3, 4], attn_vals(12, 7, 3), [6, 4, 4], blk_w, param=f"2,{causal_flag}")
            add("transformer_block_rms", dt, f"{causal_tag}_1x3x4_h2", [1, 3, 4], attn_vals(12, 7, 3), [6, 4, 4], blk_w, param=f"2,{causal_flag}")
        # clip_grad_norm: param is max_norm; one case above and one below the threshold.
        add("clip_grad_norm", dt, "norm_gt_max", [2, 3], attn_vals(6, 7, 3), [4], attn_vals(4, 5, 1), param="0.5")
        add("clip_grad_norm", dt, "norm_le_max", [2, 3], attn_vals(6, 7, 3), [4], attn_vals(4, 5, 1), param="100")
        # -------------------------------------------------------------------
        # 9. Matmul
        # -------------------------------------------------------------------
        add(
            "matmul",
            dt,
            "normal_2x3_3x2",
            [2, 3],
            [1.0, -2.0, 3.0, -4.0, 5.0, -6.0],
            [3, 2],
            [0.5, 1.5, -1.0, 2.0, 3.0, -0.5],
        )
        add(
            "matmul",
            dt,
            "dot_1d_1d",
            [4],
            [1.5, -2.0, 3.0, 0.5],
            [4],
            [-1.0, 2.5, 0.5, 4.0],
        )
        add(
            "matmul",
            dt,
            "matvec_2x3_3",
            [2, 3],
            [1.0, 2.0, 3.0, -1.0, 0.5, 2.0],
            [3],
            [2.0, -1.0, 0.5],
        )
        add(
            "matmul",
            dt,
            "vecmat_3_3x2",
            [3],
            [2.0, -1.0, 0.5],
            [3, 2],
            [1.0, -2.0, 3.0, 4.0, -0.5, 1.5],
        )
        add(
            "matmul",
            dt,
            "batched_2x2x3_2x3x2",
            [2, 2, 3],
            [float(i - 6) * 0.5 for i in range(12)],
            [2, 3, 2],
            [float(i - 5) * 0.25 for i in range(12)],
        )
        add(
            "matmul",
            dt,
            "batched_bcast_2x1x2x3_1x2x3x2",
            [2, 1, 2, 3],
            [float(i - 5) * 0.5 for i in range(12)],
            [1, 2, 3, 2],
            [float(i - 4) * 0.25 for i in range(12)],
        )
        add("matmul", dt, "empty_k0_2x0_0x3", [2, 0], [], [0, 3], [])
        add("matmul", dt, "empty_m0_0x3_3x2", [0, 3], [], [3, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        add("matmul", dt, "empty_batch_2x0x3_2x3x2", [2, 0, 3], [], [2, 3, 2], [1.0] * 12)
        add("matmul_nt", dt, "nd_2x3x4_5x4", [2, 3, 4], attn_vals(24, 7, 3), [5, 4], attn_vals(20, 5, 1))
        add("matmul_nt", dt, "attn_2x3x4x5_2x3x4x5", [2, 3, 4, 5], attn_vals(120, 7, 3), [2, 3, 4, 5], attn_vals(120, 5, 1))
        add(
            "matmul",
            dt,
            "ieee_edges",
            [2, 2],
            [0.0, -0.0, NAN, 1e10],
            [2, 2],
            [1.0, INF, 2.0, 1e10],
        )
        add("matmul", dt, "err_scalar_0d", [], [2.0], [2, 2], [1.0, 2.0, 3.0, 4.0])
        add(
            "matmul",
            dt,
            "err_inner_mismatch_2x3_4x2",
            [2, 3],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [4, 2],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        )
        add(
            "matmul",
            dt,
            "err_batch_bcast_mismatch",
            [2, 2, 3],
            [1.0] * 12,
            [3, 3, 2],
            [1.0] * 18,
        )

        # -------------------------------------------------------------------
        # 10. Normalization: rmsnorm, layernorm
        # -------------------------------------------------------------------
        def ln_param(eps: str, bias: list[float]) -> str:
            return f"{eps};{fmt_vals(bias)}"

        norm_w4 = [1.0, 0.75, -0.5, 1.25]
        norm_b4 = [0.25, -0.5, 0.0, 1.0]
        norm_x2x4 = [-2.0, -0.5, 0.5, 1.5, 3.0, -1.25, 0.25, 2.5]
        norm_w9 = [1.0 + 0.1 * ((i % 5) - 2) for i in range(9)]
        norm_b9 = [0.25 * ((i % 4) - 1.5) for i in range(9)]
        norm_x2x3x9 = [((i * 13 + 5) % 19 - 9) * 0.25 for i in range(2 * 3 * 9)]
        norm_w17 = [0.5 + 0.1 * (i % 7) for i in range(17)]
        norm_x2x17 = [((i * 17 + 3) % 23 - 11) * 0.25 for i in range(2 * 17)]
        norm_w33 = [0.75 + 0.05 * ((i % 9) - 4) for i in range(33)]
        norm_b33 = [0.125 * ((i % 7) - 3) for i in range(33)]
        norm_x2x33 = [((i * 29 + 7) % 31 - 15) * 0.25 for i in range(2 * 33)]

        add("rmsnorm", dt, "normal_1d", [4], [-1.5, 0.5, 2.0, -0.25], [4], norm_w4, param="1e-5")
        add("rmsnorm", dt, "normal_2x4", [2, 4], norm_x2x4, [4], norm_w4, param="1e-5")
        add("rmsnorm", dt, "normal_3d_2x3x9", [2, 3, 9], norm_x2x3x9, [9], norm_w9, param="1e-6")
        add("rmsnorm", dt, "simd_wide_2x17", [2, 17], norm_x2x17, [17], norm_w17, param="1e-5")
        add("rmsnorm", dt, "all_zeros_2x4", [2, 4], [0.0] * 8, [4], norm_w4, param="1e-5")
        add("rmsnorm", dt, "err_dim_mismatch", [2, 3], [1.0] * 6, [4], norm_w4, param="1e-5")
        add("rmsnorm", dt, "err_scalar_0d", [], [1.0], [1], [1.0], param="1e-5")

        add("layernorm", dt, "normal_1d", [4], [-1.5, 0.5, 2.0, -0.25], [4], norm_w4, param=ln_param("1e-5", norm_b4))
        add("layernorm", dt, "normal_2x4", [2, 4], norm_x2x4, [4], norm_w4, param=ln_param("1e-5", norm_b4))
        add("layernorm", dt, "normal_3d_2x3x9", [2, 3, 9], norm_x2x3x9, [9], norm_w9, param=ln_param("1e-6", norm_b9))
        add("layernorm", dt, "simd_wide_2x33", [2, 33], norm_x2x33, [33], norm_w33, param=ln_param("1e-5", norm_b33))
        add(
            "layernorm",
            dt,
            "constant_row_2x4",
            [2, 4],
            [3.0, 3.0, 3.0, 3.0, -5.0, -5.0, -5.0, -5.0],
            [4],
            norm_w4,
            param=ln_param("1e-5", norm_b4),
        )
        add(
            "layernorm",
            dt,
            "large_mean_cancel_1x4",
            [1, 4],
            [1e7, 1e7, 1e7, 1e7 + 1.0],
            [4],
            norm_w4,
            param=ln_param("1e-5", norm_b4),
        )
        add("layernorm", dt, "err_dim_mismatch", [2, 3], [1.0] * 6, [4], norm_w4, param=ln_param("1e-5", norm_b4))
        add("layernorm", dt, "err_scalar_0d", [], [1.0], [1], [1.0], param=ln_param("1e-5", [0.0]))

    # -------------------------------------------------------------------
    # Embedding lookup: gather rows of a [V, D] table. Backward scatter-adds
    # the upstream gradient into the table, so repeated indices must accumulate.
    # -------------------------------------------------------------------
    for dt in dtypes:
        for op in ("embedding", "embedding_bwd"):
            add(op, dt, "unique_1d", [6, 4], emb_table(6, 4), [3], [2, 0, 5])
            add(op, dt, "duplicate_1d", [6, 4], emb_table(6, 4), [4], [1, 1, 3, 1])
            add(op, dt, "batch_2d_unused_rows", [6, 4], emb_table(6, 4), [2, 3], [4, 1, 4, 1, 0, 1])
            add(op, dt, "indices_3d_2x2x3", [6, 4], emb_table(6, 4), [2, 2, 3], [0, 5, 2, 2, 4, 0, 1, 3, 3, 5, 0, 2])
            add(op, dt, "single_index", [6, 4], emb_table(6, 4), [1], [3])
            add(op, dt, "simd_wide_d16", [5, 16], emb_table(5, 16), [4], [4, 0, 2, 4])
            add(op, dt, "scalar_tail_d19", [5, 19], emb_table(5, 19), [3], [1, 3, 3])
            add(op, dt, "err_index_oob", [6, 4], emb_table(6, 4), [2], [0, 6])

    # -------------------------------------------------------------------
    # Backward (S2.3.1): smooth interior, kinks, NaN/Inf, broadcasting.
    # -------------------------------------------------------------------
    smooth6 = [-2.0, -0.5, 0.25, 1.5, 2.0, 3.25]
    smooth8 = [-1.5, -0.75, 0.5, 1.25, 2.0, -3.0, 0.125, 4.0]
    pos6 = [0.25, 0.5, 1.0, 2.0, 3.0, 4.5]
    bvals6 = [1.5, -2.0, 0.5, 3.0, -0.75, 2.0]
    for dt in dtypes:
        for op in ("neg_bwd", "exp_bwd", "sigmoid_bwd", "tanh_bwd", "silu_bwd", "gelu_bwd", "gelu_tanh_bwd"):
            add(op, dt, "smooth_2x3", [2, 3], smooth6)
            add(op, dt, "smooth_3d_2x2x2", [2, 2, 2], smooth8)
            add(op, dt, "ieee_vals", [len(ieee_edges)], ieee_edges)
        add("neg_bwd", dt, "scalar_0d", [], [-4.5])
        add("abs_bwd", dt, "smooth_2x3", [2, 3], smooth6)
        add("abs_bwd", dt, "kink_zero", [4], [0.0, -0.0, 1.0, -2.0])
        add("abs_bwd", dt, "ieee_vals", [len(ieee_edges)], ieee_edges)
        add("sqrt_bwd", dt, "pos_2x3", [2, 3], pos6)
        add("sqrt_bwd", dt, "kink_zero", [2], [0.0, 4.0])
        add("log_bwd", dt, "pos_2x3", [2, 3], pos6)
        add("log_bwd", dt, "nan_inf_zero", [4], [NAN, INF, 0.0, 2.0])
        add("relu_bwd", dt, "smooth_2x3", [2, 3], smooth6)
        add("relu_bwd", dt, "kink_zero", [4], [0.0, -0.0, 1.0, -1.0])
        add("relu_bwd", dt, "nan_inf", [4], [NAN, INF, NINF, 1.0])
        add("tanh_bwd", dt, "nan_inf", [4], [NAN, INF, NINF, 0.0])
        add("silu_bwd", dt, "scalar_0d", [], [-4.5])
        add("gelu_bwd", dt, "scalar_0d", [], [-4.5])
        add("gelu_tanh_bwd", dt, "scalar_0d", [], [-4.5])

        for op in ("add_bwd", "sub_bwd", "mul_bwd", "div_bwd"):
            add(op, dt, "same_2x3", [2, 3], smooth6, [2, 3], bvals6)
            add(op, dt, "bcast_2x3_3", [2, 3], smooth6, [3], [1.5, -2.0, 0.5])
            add(op, dt, "bcast_2x3_21", [2, 3], smooth6, [2, 1], [1.5, -2.0])
            add(op, dt, "bcast_3d_2x2x2_2x1x2", [2, 2, 2], smooth8, [2, 1, 2], [0.5, -1.0, 2.0, 3.0])
            add(op, dt, "nan_inf_lhs", [3], [NAN, INF, -2.0], [3], [1.0, 2.0, -0.5])
        add("div_bwd", dt, "zero_denominator", [3], [1.0, -2.0, 3.0], [3], [0.0, 2.0, -0.0])
        add("mul_bwd", dt, "zero_operand", [3], [0.0, -0.0, 2.0], [3], [NAN, 3.0, INF])

        add("masked_fill_bwd", dt, "mixed_mask", [2, 3], smooth6, [2, 3], [1.0, 0.0, 1.0, 0.0, 0.0, 1.0], param="-7.5")
        add("masked_fill_bwd", dt, "all_false", [2, 3], smooth6, [2, 3], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], param="-7.5")
        add("cat2_bwd", dt, "2d_ax1", [2, 2], smooth6[:4], [2, 1], [1.5, -2.0], param="1")
        add("cat2_bwd", dt, "cls_bcast_3x1x2_3x2x2", [1, 1, 2], [0.3, -0.7], [3, 2, 2], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2], param="1;3,1,2")
        add("add_scalar_bwd", dt, "normal_2x3", [2, 3], smooth6, param="2.5")
        add("add_scalar_bwd", dt, "ieee_vals", [len(ieee_edges)], ieee_edges, param="Inf")
        add("mul_scalar_bwd", dt, "normal_2x3", [2, 3], smooth6, param="-3.25")
        add("mul_scalar_bwd", dt, "scalar_zero", [4], [-2.0, 0.0, INF, NAN], param="0.0")

        add("sum_bwd", dt, "smooth_2x3", [2, 3], smooth6)
        add("sum_bwd", dt, "ieee_vals", [len(ieee_edges)], ieee_edges)
        add("mean_bwd", dt, "smooth_3d_2x2x2", [2, 2, 2], smooth8)
        add("mean_bwd", dt, "scalar_0d", [], [-4.5])
        add("max_bwd", dt, "tie_1d", [4], [1.0, 3.0, 3.0, 2.0])
        add("max_bwd", dt, "nan_1d", [3], [1.0, NAN, 2.0])
        add("max_bwd", dt, "smooth_2x3", [2, 3], smooth6)
        for op in ("sum_axis_bwd", "mean_axis_bwd"):
            add(op, dt, "2x3_ax0_kd0", [2, 3], smooth6, param="0,0")
            add(op, dt, "2x3_ax1_kd1", [2, 3], smooth6, param="1,1")
            add(op, dt, "3d_ax1_kd0", [2, 2, 2], smooth8, param="1,0")
        add("max_axis_bwd", dt, "tie_ax1_kd0", [2, 3], [1.0, 3.0, 3.0, 2.0, 2.0, 0.0], param="1,0")
        add("max_axis_bwd", dt, "tie_ax0_kd1", [2, 2], [1.0, 2.0, 1.0, 0.0], param="0,1")
        add("max_axis_bwd", dt, "nan_ax1", [2, 2], [1.0, NAN, 2.0, 0.0], param="1,0")

        add("relu_bwd", dt, "smooth_3d_2x2x2", [2, 2, 2], smooth8)
        for op in ("softmax_bwd", "log_softmax_bwd"):
            add(op, dt, "normal_2x3_ax0", [2, 3], smooth6, param="0")
            add(op, dt, "normal_2x3_ax1", [2, 3], smooth6, param="1")
            add(op, dt, "normal_3d_ax2", [2, 2, 2], smooth8, param="2")
            add(op, dt, "stability_large_pos", [3], [1000.0, 1001.0, 999.0], param="0")
            add(op, dt, "nan_1d", [3], [1.0, NAN, 2.0], param="0")

        add("matmul_bwd", dt, "2x3_3x2", [2, 3], smooth6, [3, 2], bvals6)
        add("matmul_bwd", dt, "batched_2x2x2_2x2x2", [2, 2, 2], smooth8, [2, 2, 2], [0.5, -1.0, 2.0, 3.0, 1.5, -0.25, 0.75, 2.5])
        add("matmul_bwd", dt, "nan_lhs", [2, 2], [NAN, 1.0, 2.0, -1.0], [2, 2], [1.0, 0.5, -2.0, 3.0])

        def ln_bwd_param(eps: str, bias: list[float]) -> str:
            return f"{eps};{fmt_vals(bias)}"

        bwd_w4 = [1.0, 0.75, -0.5, 1.25]
        bwd_b4 = [0.25, -0.5, 0.0, 1.0]
        bwd_x2x4 = [-2.0, -0.5, 0.5, 1.5, 3.0, -1.25, 0.25, 2.5]
        bwd_w9 = [1.0 + 0.1 * ((i % 5) - 2) for i in range(9)]
        bwd_b9 = [0.25 * ((i % 4) - 1.5) for i in range(9)]
        bwd_x2x2x9 = [((i * 13 + 5) % 19 - 9) * 0.25 for i in range(2 * 2 * 9)]
        bwd_w17 = [0.5 + 0.1 * (i % 7) for i in range(17)]
        bwd_x2x17 = [((i * 17 + 3) % 23 - 11) * 0.25 for i in range(2 * 17)]
        bwd_w33 = [0.75 + 0.05 * ((i % 9) - 4) for i in range(33)]
        bwd_b33 = [0.125 * ((i % 7) - 3) for i in range(33)]
        bwd_x2x33 = [((i * 29 + 7) % 31 - 15) * 0.25 for i in range(2 * 33)]

        add("rmsnorm_bwd", dt, "smooth_2x4", [2, 4], bwd_x2x4, [4], bwd_w4, param="1e-5")
        add("rmsnorm_bwd", dt, "smooth_3d_2x2x9", [2, 2, 9], bwd_x2x2x9, [9], bwd_w9, param="1e-5")
        add("rmsnorm_bwd", dt, "simd_wide_2x17", [2, 17], bwd_x2x17, [17], bwd_w17, param="1e-6")
        add("rmsnorm_bwd", dt, "all_zeros_2x4", [2, 4], [0.0] * 8, [4], bwd_w4, param="1e-5")

        add("layernorm_bwd", dt, "smooth_2x4", [2, 4], bwd_x2x4, [4], bwd_w4, param=ln_bwd_param("1e-5", bwd_b4))
        add("layernorm_bwd", dt, "smooth_3d_2x2x9", [2, 2, 9], bwd_x2x2x9, [9], bwd_w9, param=ln_bwd_param("1e-5", bwd_b9))
        add("layernorm_bwd", dt, "simd_wide_2x33", [2, 33], bwd_x2x33, [33], bwd_w33, param=ln_bwd_param("1e-6", bwd_b33))
        add(
            "layernorm_bwd",
            dt,
            "constant_row_2x4",
            [2, 4],
            [3.0, 3.0, 3.0, 3.0, -5.0, -5.0, -5.0, -5.0],
            [4],
            bwd_w4,
            param=ln_bwd_param("1e-5", bwd_b4),
        )

    return cases


# ---------------------------------------------------------------------------
# PyTorch reference execution
# ---------------------------------------------------------------------------


def make_torch_tensor(shape: list[int], vals: list[float], dtype: torch.dtype) -> torch.Tensor:
    if len(vals) == 0:
        return torch.empty(shape, dtype=dtype)
    t = torch.tensor(vals, dtype=dtype)
    return t.reshape(shape) if len(shape) > 0 else t.reshape(())


def attn_vals(n: int, mul: int, add: int) -> list[float]:
    return [((i * mul + add) % 11 - 5) * 0.25 for i in range(n)]


def fmt_csv(vals: list[float]) -> str:
    return ",".join(repr(v) for v in vals)


def parse_csv_floats(s: str) -> list[float]:
    return [float(t) for t in s.split(",")]


def parse_axis_keepdim(param: str) -> tuple[int, bool]:
    axis_s, kd_s = param.split(",")
    return int(axis_s), bool(int(kd_s))


def pytorch_backward_result(out: torch.Tensor, inputs: list[torch.Tensor]) -> RunResult:
    if out.numel() == 1:
        loss = out.reshape(())
    else:
        w_vals = [((i % 7) + 1) * 0.5 for i in range(out.numel())]
        w = torch.tensor(w_vals, dtype=out.dtype).reshape(out.shape)
        loss = (out * w).sum()
    grads = torch.autograd.grad(loss, inputs)
    g_a = grads[0]
    res = RunResult(
        kind="OK_GRAD",
        shape=list(g_a.shape),
        vals=[float(x) for x in g_a.reshape(-1).tolist()],
    )
    if len(grads) >= 2:
        g_b = grads[1]
        g_c = grads[2] if len(grads) >= 3 else None
        res = RunResult(
            kind="OK_GRAD",
            shape=res.shape,
            vals=res.vals,
            shape_b=list(g_b.shape),
            vals_b=[float(x) for x in g_b.reshape(-1).tolist()],
            shape_c=list(g_c.shape) if g_c is not None else None,
            vals_c=[float(x) for x in g_c.reshape(-1).tolist()] if g_c is not None else None,
        )
    return res


def run_embedding_pytorch(c: TestCase, dt: torch.dtype) -> RunResult:
    weight = make_torch_tensor(c.shape_a, c.vals_a, dt)
    indices = torch.tensor([int(v) for v in (c.vals_b or [])], dtype=torch.long).reshape(c.shape_b or [])
    if c.op.endswith("_bwd"):
        weight.requires_grad_(True)
        out = F.embedding(indices, weight)
        return pytorch_backward_result(out, [weight])
    out = F.embedding(indices, weight)
    return RunResult(kind="OK", shape=list(out.shape), vals=[float(x) for x in out.reshape(-1).tolist()])


def mha_reference(x: torch.Tensor, w: torch.Tensor, num_heads: int, causal: bool) -> torch.Tensor:
    # BloodSpark linear weights are [in, out] and applied as x @ w (no bias).
    b, t, d = x.shape
    dh = d // num_heads

    def heads(p: torch.Tensor) -> torch.Tensor:
        return (x @ p).reshape(b, t, num_heads, dh).transpose(1, 2)

    attn = F.scaled_dot_product_attention(heads(w[0]), heads(w[1]), heads(w[2]), is_causal=causal)
    return attn.transpose(1, 2).reshape(b, t, d) @ w[3]


def transformer_block_reference(x: torch.Tensor, w: torch.Tensor, num_heads: int, causal: bool, rms: bool) -> torch.Tensor:
    # Pre-norm block: h = x + MHA(norm1(x)); out = h + fc2(gelu(fc1(norm2(h)))).
    # Norm weights are ones and biases zeros (eps=1e-5); linears are x @ W with no bias.
    d = x.shape[-1]
    eps = 1e-5

    def norm(t: torch.Tensor) -> torch.Tensor:
        if rms:
            return t * torch.rsqrt((t * t).mean(-1, keepdim=True) + eps)
        return F.layer_norm(t, (d,), eps=eps)

    h = x + mha_reference(norm(x), w[0:4], num_heads, causal)
    return h + F.gelu(norm(h) @ w[4]) @ w[5]


def clip_grad_norm_reference(c: TestCase, dt: torch.dtype) -> RunResult:
    # Real torch.nn.utils.clip_grad_norm_ over two params whose grads are a and b.
    a = make_torch_tensor(c.shape_a, c.vals_a, dt)
    b = make_torch_tensor(c.shape_b, c.vals_b, dt)
    p1 = torch.nn.Parameter(torch.zeros_like(a))
    p2 = torch.nn.Parameter(torch.zeros_like(b))
    p1.grad = a.clone()
    p2.grad = b.clone()
    torch.nn.utils.clip_grad_norm_([p1, p2], max_norm=float(c.param))
    out = p1.grad
    return RunResult(kind="OK", shape=list(out.shape), vals=[float(x) for x in out.reshape(-1).tolist()])


def run_pytorch_case(c: TestCase) -> RunResult:
    dt = torch.float32 if c.dtype == "f32" else torch.float64
    is_bwd = c.op.endswith("_bwd")
    try:
        if c.op.startswith("embedding"):
            return run_embedding_pytorch(c, dt)
        if c.op == "clip_grad_norm":
            return clip_grad_norm_reference(c, dt)
        a = make_torch_tensor(c.shape_a, c.vals_a, dt)
        b = make_torch_tensor(c.shape_b, c.vals_b, dt) if c.shape_b is not None and c.vals_b is not None else None
        if is_bwd:
            a.requires_grad_(True)
            if b is not None and c.op != "masked_fill_bwd":
                b.requires_grad_(True)

        op = c.op[:-4] if is_bwd else c.op
        if op == "neg":
            out = torch.neg(a)
        elif op == "abs":
            out = torch.abs(a)
        elif op == "sqrt":
            out = torch.sqrt(a)
        elif op == "exp":
            out = torch.exp(a)
        elif op == "log":
            out = torch.log(a)
        elif op == "add":
            assert b is not None
            out = torch.add(a, b)
        elif op == "sub":
            assert b is not None
            out = torch.sub(a, b)
        elif op == "mul":
            assert b is not None
            out = torch.mul(a, b)
        elif op == "div":
            assert b is not None
            out = torch.div(a, b)
        elif op == "add_scalar":
            s = parse_float_token(c.param)
            out = torch.add(a, torch.tensor(s, dtype=dt))
        elif op == "mul_scalar":
            s = parse_float_token(c.param)
            out = torch.mul(a, torch.tensor(s, dtype=dt))
        elif op == "sum":
            out = torch.sum(a)
        elif op == "mean":
            out = torch.mean(a)
        elif op == "max":
            out = torch.max(a)
        elif op == "argmax":
            idx = int(torch.argmax(a).item())
            return RunResult(kind="OK_IDX", shape=[], indices=[idx], is_scalar_idx=True)
        elif op == "sum_axis":
            axis, kd = parse_axis_keepdim(c.param)
            out = torch.sum(a, dim=axis, keepdim=kd)
        elif op == "mean_axis":
            axis, kd = parse_axis_keepdim(c.param)
            out = torch.mean(a, dim=axis, keepdim=kd)
        elif op == "max_axis":
            axis, kd = parse_axis_keepdim(c.param)
            out = torch.max(a, dim=axis, keepdim=kd).values
        elif op == "argmax_axis":
            axis = int(c.param)
            idx_t = torch.argmax(a, dim=axis)
            flat_idx = [int(x) for x in idx_t.reshape(-1).tolist()]
            return RunResult(kind="OK_IDX", shape=[len(flat_idx)], indices=flat_idx, is_scalar_idx=False)
        elif op == "relu":
            out = torch.relu(a)
        elif op == "sigmoid":
            out = torch.sigmoid(a)
        elif op == "tanh":
            out = torch.tanh(a)
        elif op == "silu":
            out = F.silu(a)
        elif op == "gelu":
            out = F.gelu(a, approximate="none")
        elif op == "gelu_tanh":
            out = F.gelu(a, approximate="tanh")
        elif op == "softmax":
            axis = int(c.param)
            out = torch.softmax(a, dim=axis)
        elif op == "log_softmax":
            axis = int(c.param)
            out = F.log_softmax(a, dim=axis)
        elif op == "triu":
            out = torch.triu(a, diagonal=int(c.param))
        elif op == "tril":
            out = torch.tril(a, diagonal=int(c.param))
        elif op == "masked_fill":
            assert b is not None
            out = a.masked_fill(b.bool(), parse_float_token(c.param))
            if is_bwd:
                return pytorch_backward_result(out, [a])
        elif op == "cat2":
            assert b is not None
            parts = c.param.split(";")
            axis = int(parts[0])
            a_in = a.expand(*[int(x) for x in parts[1].split(",")]) if len(parts) == 2 else a
            out = torch.cat([a_in, b], dim=axis)
        elif op == "matmul":
            assert b is not None
            out = torch.matmul(a, b)
        elif op == "matmul_nt":
            assert b is not None
            out = torch.matmul(a, b.transpose(-2, -1))
        elif op in ("mha", "mha_causal"):
            assert b is not None
            out = mha_reference(a, b, int(c.param), causal=op == "mha_causal")
        elif op in ("transformer_block_ln", "transformer_block_rms"):
            assert b is not None
            heads, causal = c.param.split(",")
            out = transformer_block_reference(a, b, int(heads), causal == "1", rms=op == "transformer_block_rms")
        elif op in ("sdpa", "sdpa_causal"):
            assert b is not None
            v = make_torch_tensor(c.shape_a, parse_csv_floats(c.param), dt)
            out = F.scaled_dot_product_attention(a, b, v, is_causal=op == "sdpa_causal")
        elif op == "rmsnorm":
            assert b is not None
            eps = parse_float_token(c.param)
            if a.ndim == 0:
                raise ValueError("rmsnorm requires rank >= 1")
            out = F.rms_norm(a, (b.shape[0],), weight=b, eps=eps)
        elif op == "layernorm":
            assert b is not None
            eps_s, bias_s = c.param.split(";", 1)
            eps = parse_float_token(eps_s)
            bias_vals = [] if bias_s == "EMPTY" else [parse_float_token(x) for x in bias_s.split(",")]
            c_t = make_torch_tensor(list(b.shape), bias_vals, dt)
            if is_bwd:
                c_t.requires_grad_(True)
            if a.ndim == 0:
                raise ValueError("layernorm requires rank >= 1")
            out = F.layer_norm(a, (b.shape[0],), weight=b, bias=c_t, eps=eps)
            if is_bwd:
                return pytorch_backward_result(out, [a, b, c_t])
        else:
            raise ValueError(f"Unsupported op: {op}")

        if is_bwd:
            return pytorch_backward_result(out, [a] if b is None else [a, b])
        shape = list(out.shape)
        vals = [float(x) for x in out.reshape(-1).tolist()]
        return RunResult(kind="OK", shape=shape, vals=vals)
    except Exception as exc:
        return RunResult(kind="ERR", error=f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def floats_match(a: float, b: float, atol: float, rtol: float) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    if math.isinf(a) and math.isinf(b):
        return (a > 0.0) == (b > 0.0)
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= atol + rtol * abs(b)


def compare_results(c: TestCase, blood: RunResult, pt: RunResult) -> tuple[bool, str]:
    if blood.kind == "MISSING":
        return False, "case missing from Blood runner output"

    if blood.kind == "ERR" and pt.kind == "ERR":
        return True, ""

    if blood.kind != pt.kind:
        return False, f"status mismatch: blood={blood.kind} ({blood.error or 'ok'}) vs pytorch={pt.kind} ({pt.error or 'ok'})"

    if blood.kind == "OK_GRAD":
        ok, reason = compare_results(
            c,
            RunResult(kind="OK", shape=blood.shape, vals=blood.vals),
            RunResult(kind="OK", shape=pt.shape, vals=pt.vals),
        )
        if not ok:
            return False, f"grad_a: {reason}"
        if (blood.shape_b is None) != (pt.shape_b is None):
            return False, "grad_b presence mismatch"
        if blood.shape_b is not None:
            ok, reason = compare_results(
                c,
                RunResult(kind="OK", shape=blood.shape_b, vals=blood.vals_b),
                RunResult(kind="OK", shape=pt.shape_b, vals=pt.vals_b),
            )
            if not ok:
                return False, f"grad_b: {reason}"
        if (blood.shape_c is None) != (pt.shape_c is None):
            return False, "grad_c presence mismatch"
        if blood.shape_c is not None:
            ok, reason = compare_results(
                c,
                RunResult(kind="OK", shape=blood.shape_c, vals=blood.vals_c),
                RunResult(kind="OK", shape=pt.shape_c, vals=pt.vals_c),
            )
            if not ok:
                return False, f"grad_c: {reason}"
        return True, ""

    if blood.kind == "OK_IDX":
        assert blood.indices is not None and pt.indices is not None
        if blood.is_scalar_idx != pt.is_scalar_idx:
            return False, f"index rank mismatch: blood scalar={blood.is_scalar_idx} vs pytorch scalar={pt.is_scalar_idx}"
        if blood.indices != pt.indices:
            return False, f"index mismatch: blood={blood.indices} vs pytorch={pt.indices}"
        return True, ""

    if blood.kind == "OK":
        assert blood.shape is not None and pt.shape is not None
        assert blood.vals is not None and pt.vals is not None
        if blood.shape != pt.shape:
            return False, f"shape mismatch: blood={blood.shape} vs pytorch={pt.shape}"
        if len(blood.vals) != len(pt.vals):
            return False, f"length mismatch: blood={len(blood.vals)} vs pytorch={len(pt.vals)}"

        atol, rtol = TOLERANCES[c.dtype]
        max_abs = 0.0
        first_bad: tuple[int, float, float] | None = None
        bad_count = 0
        for idx, (bv, pv) in enumerate(zip(blood.vals, pt.vals)):
            if not floats_match(bv, pv, atol, rtol):
                bad_count += 1
                if first_bad is None:
                    first_bad = (idx, bv, pv)
            if math.isfinite(bv) and math.isfinite(pv):
                diff = abs(bv - pv)
                if diff > max_abs:
                    max_abs = diff

        if first_bad is not None:
            idx, bv, pv = first_bad
            return (
                False,
                f"{bad_count}/{len(blood.vals)} elements differ (atol={atol:g}, rtol={rtol:g}, max_abs={max_abs:.3e}); "
                f"first at [{idx}]: blood={fmt_float(bv)} vs pytorch={fmt_float(pv)}",
            )
        return True, ""

    return False, f"unhandled result kind: {blood.kind}"


# ---------------------------------------------------------------------------
# Reporting & CLI
# ---------------------------------------------------------------------------


def print_summary_table(stats: dict[str, dict[str, int]], ops_order: list[str]) -> None:
    headers = ["OP", "CASES", "PASS", "EXP_DIFF", "FAIL"]
    rows: list[list[str]] = []
    tot_cases = tot_pass = tot_exp = tot_fail = 0
    for op in ops_order:
        s = stats.get(op)
        if not s:
            continue
        rows.append([op, str(s["cases"]), str(s["pass"]), str(s["exp_diff"]), str(s["fail"])])
        tot_cases += s["cases"]
        tot_pass += s["pass"]
        tot_exp += s["exp_diff"]
        tot_fail += s["fail"]

    total_row = ["TOTAL", str(tot_cases), str(tot_pass), str(tot_exp), str(tot_fail)]
    widths = [len(h) for h in headers]
    for r in [*rows, total_row]:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(r: list[str]) -> str:
        cells = [r[0].ljust(widths[0])] + [r[i].rjust(widths[i]) for i in range(1, len(r))]
        return " | ".join(cells)

    sep = "-+-".join("-" * w for w in widths)
    print(fmt_row(headers))
    print(sep)
    for r in rows:
        print(fmt_row(r))
    print(sep)
    print(fmt_row(total_row))


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live PyTorch differential test harness for BloodSpark.")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Always exit 0 even when FAIL rows are present (audit mode).",
    )
    parser.add_argument(
        "--op",
        action="append",
        default=[],
        help="Filter to specific op(s), comma-separated or repeatable.",
    )
    parser.add_argument(
        "--dtype",
        choices=("f32", "f64"),
        default=None,
        help="Filter to a single dtype (default: both f32 and f64).",
    )
    parser.add_argument(
        "--bin",
        type=Path,
        default=None,
        help="Use a prebuilt Blood parity runner binary instead of running `blood build`.",
    )
    parser.add_argument(
        "--keep-tmp",
        action="store_true",
        help="Keep temporary cases.txt / out.txt directory for inspection.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)

    ops_filter: set[str] | None = None
    if args.op:
        requested = [o.strip() for chunk in args.op for o in chunk.split(",") if o.strip()]
        unknown = [o for o in requested if o not in ALL_OPS]
        if unknown:
            print(f"Unknown op(s): {', '.join(unknown)}", file=sys.stderr)
            return 2
        ops_filter = set(requested)

    dtypes = (args.dtype,) if args.dtype else ("f32", "f64")
    cases = build_test_suite(ops_filter=ops_filter, dtypes=dtypes)
    if not cases:
        print("No test cases selected.", file=sys.stderr)
        return 2

    tmp_dir_obj: Any = None
    if args.keep_tmp:
        tmp_dir = Path(tempfile.mkdtemp(prefix="bloodspark_parity_"))
    else:
        tmp_dir_obj = tempfile.TemporaryDirectory(prefix="bloodspark_parity_")
        tmp_dir = Path(tmp_dir_obj.name)

    try:
        if args.bin is not None:
            runner_bin = args.bin.resolve()
            if not runner_bin.is_file():
                raise FileNotFoundError(f"Specified --bin does not exist: {runner_bin}")
        else:
            runner_bin = build_blood_runner(tmp_dir / "parity_runner")

        cases_path = tmp_dir / "cases.txt"
        out_path = tmp_dir / "out.txt"
        cases_path.write_text("\n".join(serialize_case(c) for c in cases) + "\n", encoding="utf-8")

        blood_results = run_blood_runner(runner_bin, cases_path, out_path)

        stats: dict[str, dict[str, int]] = {
            op: {"cases": 0, "pass": 0, "exp_diff": 0, "fail": 0} for op in ALL_OPS
        }
        failures: list[tuple[TestCase, RunResult, RunResult, str]] = []

        for c in cases:
            blood_res = blood_results.get(c.id, RunResult(kind="MISSING", error="not in out.txt"))
            pt_res = run_pytorch_case(c)
            ok, reason = compare_results(c, blood_res, pt_res)

            st = stats[c.op]
            st["cases"] += 1
            if ok:
                st["pass"] += 1
            elif c.id in EXPECTED_DIFFS:
                st["exp_diff"] += 1
            else:
                st["fail"] += 1
                failures.append((c, blood_res, pt_res, reason))

        ops_order = [op for op in ALL_OPS if stats[op]["cases"] > 0]
        print_summary_table(stats, ops_order)

        if failures:
            print(f"\n=== FAIL DETAILS ({len(failures)}) ===")
            for c, b_res, p_res, reason in failures:
                print(f"\n[FAIL] {c.id}")
                print(
                    f"  input  : op={c.op} dtype={c.dtype} "
                    f"a=({fmt_shape(c.shape_a)}: {fmt_vals(c.vals_a)}) "
                    f"b=({fmt_shape(c.shape_b)}: {fmt_vals(c.vals_b)}) param={c.param}"
                )
                print(f"  blood  : {b_res.summary()}")
                print(f"  pytorch: {p_res.summary()}")
                print(f"  reason : {reason}")

        if args.keep_tmp:
            print(f"\nKept temp dir: {tmp_dir}")

        total_fail = sum(s["fail"] for s in stats.values())
        return 0 if (total_fail == 0 or args.report_only) else 1
    finally:
        if tmp_dir_obj is not None:
            tmp_dir_obj.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
