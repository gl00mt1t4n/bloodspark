#!/usr/bin/env python3
"""Paired same-run 1T benchmark: BloodSpark vs PyTorch CPU.

Builds `benchmarks/blood/transformer_ops.blood`, runs the BloodSpark binary and
the PyTorch 1T worker back-to-back with the same pinned thread env, then prints
a markdown table of Blood/PyTorch speedup and checksum abs diff per op.

Speedup = pt_us / blood_us, so > 1.00x means BloodSpark is faster.
Ops are matched by exact name; ops present on only one side are listed, not dropped.

Usage:
    python3 benchmarks/run_transformer_ops.py [--python PATH] [--skip-build]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
BLOOD_DIR = BENCH_DIR / "blood"
PT_SCRIPT = BENCH_DIR / "python" / "transformer_ops.py"
BLOOD_BIN = Path("/tmp/bs_transformer_ops")
PIN_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
}


def find_blood() -> str:
    found = shutil.which("blood")
    if found:
        return found
    fallback = Path.home() / ".blood" / "bin" / "blood"
    if fallback.exists():
        return str(fallback)
    sys.exit("error: `blood` not found on PATH or at ~/.blood/bin/blood")


def build_blood(blood: str) -> None:
    env = {**os.environ, "BLOOD_CPU": "native"}
    cmd = [
        blood, "build", "--opt", "3", "--lto", "full",
        "bloodspark_bench.transformer_ops.main", "-o", str(BLOOD_BIN),
    ]
    res = subprocess.run(cmd, cwd=BLOOD_DIR, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit(f"error: blood build failed (exit {res.returncode})\n{res.stdout}{res.stderr}")


def parse_jsonl(text: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            row = json.loads(line)
            rows[row["op"]] = row
    return rows


def run_blood_1t() -> dict[str, dict]:
    env = {**os.environ, **PIN_ENV}
    res = subprocess.run([str(BLOOD_BIN)], env=env, capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit(f"error: blood bench failed (exit {res.returncode})\n{res.stderr}")
    return parse_jsonl(res.stdout)


def run_pytorch_1t(python: str) -> dict[str, dict]:
    env = {**os.environ, **PIN_ENV}
    cmd = [python, str(PT_SCRIPT), "--worker", "--threads", "1"]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit(f"error: pytorch 1T worker failed (exit {res.returncode})\n{res.stderr}")
    rows = json.loads(res.stdout)
    return {r["op"]: r for r in rows}


def render(blood: dict[str, dict], pt: dict[str, dict]) -> str:
    lines = [
        "| Op | Shape | Blood 1T (µs) | PyTorch 1T (µs) | Speedup (PT/Blood) | Checksum abs diff |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for op in sorted(set(blood) & set(pt)):
        b, p = blood[op], pt[op]
        speed = p["pt_us"] / b["blood_us"]
        cs_diff = abs(b["blood_checksum"] - p["pt_checksum"])
        lines.append(
            f"| `{op}` | `{b['shape']}` | {b['blood_us']:,.2f} | {p['pt_us']:,.2f} "
            f"| {speed:.2f}x | `{cs_diff:.1e}` |"
        )
    only_blood = sorted(set(blood) - set(pt))
    only_pt = sorted(set(pt) - set(blood))
    if only_blood:
        lines.append(f"\nBlood only (no PyTorch match): {', '.join(only_blood)}")
    if only_pt:
        lines.append(f"\nPyTorch only (no Blood match): {', '.join(only_pt)}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", default=sys.executable, help="Python with torch+numpy installed")
    ap.add_argument("--skip-build", action="store_true", help="reuse existing /tmp/bs_transformer_ops")
    args = ap.parse_args()

    if not args.skip_build:
        build_blood(find_blood())
    if not BLOOD_BIN.exists():
        sys.exit(f"error: {BLOOD_BIN} missing; run without --skip-build")

    # Back-to-back in one window: Blood first, then PyTorch 1T.
    blood = run_blood_1t()
    pt = run_pytorch_1t(args.python)
    print(render(blood, pt))


if __name__ == "__main__":
    main()
