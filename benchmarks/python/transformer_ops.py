#!/usr/bin/env python3
"""Transformer Op Baselines (NumPy 1T, PyTorch CPU 1T, PyTorch CPU 16T).

Establishes Day-1 strict-IEEE-754 yardsticks for BloodSpark's Transformer
primitives (`LayerNorm`, `RMSNorm`, `GELU`, `Embedding`, `SDPA`, and a
Pre-Norm `TransformerBlock` forward + backward step).

Usage:
    benchmarks/.venv/bin/python benchmarks/python/transformer_ops.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def median_us(fn, samples: int = 11, inner: int = 20) -> tuple[float, object]:
    out = fn()
    ts: list[int] = []
    for _ in range(samples):
        t0 = time.perf_counter_ns()
        for _ in range(inner):
            out = fn()
        ts.append(time.perf_counter_ns() - t0)
    ts.sort()
    return ts[len(ts) // 2] / (inner * 1000.0), out


def checksum_flat(arr: np.ndarray) -> float:
    flat = arr.ravel().astype(np.float64, copy=False)
    w = ((np.arange(flat.size, dtype=np.int64) % 17) + 1).astype(np.float64)
    return float(np.sum(flat * w) / flat.size)


def make_f32(
    shape: tuple[int, ...],
    mul: int = 31,
    add: int = 7,
    mod: int = 1024,
    shift: float = 512.0,
    scale: float = 0.001,
) -> np.ndarray:
    total = 1
    for d in shape:
        total *= d
    idx = np.arange(total, dtype=np.int64)
    arr = (((idx * mul + add) % mod).astype(np.float32) - np.float32(shift)) * np.float32(scale)
    return arr.reshape(shape)


def np_layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + np.float32(eps))) * w + b


def np_rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + np.float32(eps))) * w


def np_gelu_tanh(x: np.ndarray) -> np.ndarray:
    k = np.float32(math.sqrt(2.0 / math.pi))
    c = np.float32(0.044715)
    return np.float32(0.5) * x * (np.float32(1.0) + np.tanh(k * (x + c * x * x * x)))


def np_sdpa(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    scale = np.float32(1.0 / math.sqrt(q.shape[-1]))
    scores = np.matmul(q, np.swapaxes(k, -2, -1)) * scale
    m = np.max(scores, axis=-1, keepdims=True)
    e = np.exp(scores - m)
    probs = e / np.sum(e, axis=-1, keepdims=True)
    return np.matmul(probs, v)


def run_worker(threads: int, include_numpy: bool) -> None:
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(threads)
    results: list[dict] = []

    def record(op: str, shape: str, pt_us: float, pt_cs: float, np_us: float | None = None, np_cs: float | None = None) -> None:
        row: dict = {
            "op": op,
            "shape": shape,
            "threads": threads,
            "pt_us": round(pt_us, 3),
            "pt_checksum": pt_cs,
        }
        if np_us is not None and np_cs is not None:
            row["np_us"] = round(np_us, 3)
            row["np_checksum"] = np_cs
            row["max_diff"] = abs(pt_cs - np_cs)
        results.append(row)

    # 1. LayerNorm & RMSNorm
    for shape in [(64, 64, 128), (512, 512)]:
        x_np = make_f32(shape)
        d = shape[-1]
        w_np = np.ones((d,), dtype=np.float32)
        b_np = np.zeros((d,), dtype=np.float32)
        x_pt = torch.from_numpy(x_np.copy())
        w_pt = torch.from_numpy(w_np.copy())
        b_pt = torch.from_numpy(b_np.copy())
        tag = "x".join(map(str, shape))

        pt_ln_us, pt_ln_out = median_us(lambda: F.layer_norm(x_pt, (d,), w_pt, b_pt, 1e-5))
        np_ln_us, np_ln_cs = (None, None)
        if include_numpy:
            np_ln_us, np_ln_out = median_us(lambda: np_layernorm(x_np, w_np, b_np, 1e-5))
            np_ln_cs = checksum_flat(np_ln_out)
        record(f"layernorm_{tag}", f"{tag} f32", pt_ln_us, checksum_flat(pt_ln_out.numpy()), np_ln_us, np_ln_cs)

        pt_rms_us, pt_rms_out = median_us(lambda: F.rms_norm(x_pt, (d,), w_pt, 1e-5))
        np_rms_us, np_rms_cs = (None, None)
        if include_numpy:
            np_rms_us, np_rms_out = median_us(lambda: np_rmsnorm(x_np, w_np, 1e-5))
            np_rms_cs = checksum_flat(np_rms_out)
        record(f"rmsnorm_{tag}", f"{tag} f32", pt_rms_us, checksum_flat(pt_rms_out.numpy()), np_rms_us, np_rms_cs)

    # 2. GELU (exact & tanh)
    x512_np = make_f32((512, 512))
    x512_pt = torch.from_numpy(x512_np.copy())
    pt_ge_us, pt_ge_out = median_us(lambda: F.gelu(x512_pt, approximate="none"))
    record("gelu_exact_262k", "512x512 f32", pt_ge_us, checksum_flat(pt_ge_out.numpy()))

    pt_gt_us, pt_gt_out = median_us(lambda: F.gelu(x512_pt, approximate="tanh"))
    np_gt_us, np_gt_cs = (None, None)
    if include_numpy:
        np_gt_us, np_gt_out = median_us(lambda: np_gelu_tanh(x512_np))
        np_gt_cs = checksum_flat(np_gt_out)
    record("gelu_tanh_262k", "512x512 f32", pt_gt_us, checksum_flat(pt_gt_out.numpy()), np_gt_us, np_gt_cs)

    # 3. Embedding lookup
    emb_w_np = make_f32((256, 128), mul=17, add=11)
    emb_idx_np = ((np.arange(64 * 64, dtype=np.int64) * 37 + 5) % 256).reshape(64, 64)
    emb_w_pt = torch.from_numpy(emb_w_np.copy())
    emb_idx_pt = torch.from_numpy(emb_idx_np.copy())
    pt_emb_us, pt_emb_out = median_us(lambda: F.embedding(emb_idx_pt, emb_w_pt))
    np_emb_us, np_emb_cs = (None, None)
    if include_numpy:
        np_emb_us, np_emb_out = median_us(lambda: emb_w_np[emb_idx_np])
        np_emb_cs = checksum_flat(np_emb_out)
    record("embedding_b64_t64_d128", "V=256, 64x64 -> 128 f32", pt_emb_us, checksum_flat(pt_emb_out.numpy()), np_emb_us, np_emb_cs)

    # 3b. masked_fill (causal [1, 1, 64, 64] bool mask broadcast over [8, 4, 64, 64] scores)
    mf_scores_np = make_f32((8, 4, 64, 64))
    mf_mask_np = np.triu(np.ones((1, 1, 64, 64), dtype=np.bool_), k=1)
    mf_scores_pt = torch.from_numpy(mf_scores_np.copy())
    mf_mask_pt = torch.from_numpy(mf_mask_np.copy())
    pt_mf_us, pt_mf_out = median_us(lambda: mf_scores_pt.masked_fill(mf_mask_pt, -1.0e9))
    np_mf_us, np_mf_cs = (None, None)
    if include_numpy:
        np_mf_us, np_mf_out = median_us(lambda: np.where(mf_mask_np, np.float32(-1.0e9), mf_scores_np))
        np_mf_cs = checksum_flat(np_mf_out)
    record("masked_fill_b8_h4_t64", "8x4x64x64 f32, [1,1,64,64] mask", pt_mf_us, checksum_flat(pt_mf_out.numpy()), np_mf_us, np_mf_cs)

    # 4. Scaled Dot-Product Attention (composable vs PyTorch fused SDPA)
    q_np = make_f32((16, 4, 64, 32), mul=31, add=3)
    k_np = make_f32((16, 4, 64, 32), mul=17, add=5)
    v_np = make_f32((16, 4, 64, 32), mul=13, add=9)
    q_pt = torch.from_numpy(q_np.copy())
    k_pt = torch.from_numpy(k_np.copy())
    v_pt = torch.from_numpy(v_np.copy())
    scale = 1.0 / math.sqrt(32.0)

    def pt_attn_composable():
        scores = torch.matmul(q_pt, k_pt.transpose(-2, -1)) * scale
        probs = F.softmax(scores, dim=-1)
        return torch.matmul(probs, v_pt)

    pt_ac_us, pt_ac_out = median_us(pt_attn_composable, samples=11, inner=5)
    np_ac_us, np_ac_cs = (None, None)
    if include_numpy:
        np_ac_us, np_ac_out = median_us(lambda: np_sdpa(q_np, k_np, v_np), samples=11, inner=5)
        np_ac_cs = checksum_flat(np_ac_out)
    record("sdpa_composable_16x4x64x32", "16x4x64x32 f32", pt_ac_us, checksum_flat(pt_ac_out.numpy()), np_ac_us, np_ac_cs)

    pt_af_us, pt_af_out = median_us(lambda: F.scaled_dot_product_attention(q_pt, k_pt, v_pt), samples=11, inner=5)
    record("sdpa_fused_pt_16x4x64x32", "16x4x64x32 f32", pt_af_us, checksum_flat(pt_af_out.numpy()))

    # 5. Pre-Norm Transformer Block forward + backward
    torch.manual_seed(42)
    block = torch.nn.TransformerEncoderLayer(
        d_model=128,
        nhead=4,
        dim_feedforward=512,
        dropout=0.0,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    bx = torch.from_numpy(make_f32((16, 64, 128)).copy()).requires_grad_(True)

    def block_fwd_bwd():
        block.zero_grad(set_to_none=True)
        if bx.grad is not None:
            bx.grad = None
        out = block(bx)
        out.sum().backward()
        return out

    pt_blk_us, pt_blk_out = median_us(block_fwd_bwd, samples=9, inner=3)
    record("tx_block_fwd_bwd_16x64x128", "16x64x128 H=4 f32", pt_blk_us, checksum_flat(pt_blk_out.detach().numpy()))

    print(json.dumps(results))


def spawn_pass(threads: int, include_numpy: bool) -> dict[str, dict]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--threads", str(threads)]
    if include_numpy:
        cmd.append("--include-numpy")
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    rows = json.loads(res.stdout)
    return {r["op"]: r for r in rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--include-numpy", action="store_true")
    args = ap.parse_args()

    if args.worker:
        run_worker(args.threads, args.include_numpy)
        return

    max_threads = os.cpu_count() or 1
    r1 = spawn_pass(1, include_numpy=True)
    rm = spawn_pass(max_threads, include_numpy=False)

    print(f"| {'Op':<28} | {'Shape':<23} | {'NumPy 1T':>11} | {'PyTorch 1T':>11} | {f'PyTorch {max_threads}T':>11} | {'Max Diff':>9} |")
    print(f"| :{'-'*27} | :{'-'*22} | {'-'*10}: | {'-'*10}: | {'-'*10}: | {'-'*8}: |")
    for op, row1 in r1.items():
        rowm = rm[op]
        np_s = f"{row1['np_us']:,.2f} µs" if "np_us" in row1 else "—"
        pt1_s = f"{row1['pt_us']:,.2f} µs"
        ptm_s = f"{rowm['pt_us']:,.2f} µs"
        diff_s = f"`{row1['max_diff']:.1e}`" if "max_diff" in row1 else "—"
        print(f"| `{op}` | `{row1['shape']}` | {np_s:>11} | {pt1_s:>11} | {ptm_s:>11} | {diff_s:>9} |")


if __name__ == "__main__":
    main()
