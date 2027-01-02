#!/usr/bin/env python3
"""1-to-1 PyTorch 4x A100 DDP benchmark matching BloodSpark's GPT architecture."""

from __future__ import annotations

import argparse
import os
import statistics
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP


@dataclass(frozen=True)
class ModelSpec:
    vocab_size: int
    max_seq_len: int
    d_model: int
    n_heads: int
    n_layers: int
    mlp_hidden: int
    batch_size: int
    seq_len: int
    grad_accum: int


SPECS: dict[str, ModelSpec] = {
    "124m": ModelSpec(
        vocab_size=50257,
        max_seq_len=512,
        d_model=768,
        n_heads=12,
        n_layers=12,
        mlp_hidden=3072,
        batch_size=16,
        seq_len=512,
        grad_accum=4,
    ),
    "405m": ModelSpec(
        vocab_size=50257,
        max_seq_len=1024,
        d_model=1024,
        n_heads=16,
        n_layers=28,
        mlp_hidden=4096,
        batch_size=8,
        seq_len=1024,
        grad_accum=8,
    ),
}


class GptBlock(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.n_heads = spec.n_heads
        self.head_dim = spec.d_model // spec.n_heads
        self.ln1 = nn.RMSNorm(spec.d_model, eps=1e-5)
        self.qkv = nn.Linear(spec.d_model, 3 * spec.d_model, bias=False)
        self.proj = nn.Linear(spec.d_model, spec.d_model, bias=False)
        self.ln2 = nn.RMSNorm(spec.d_model, eps=1e-5)
        self.fc1 = nn.Linear(spec.d_model, spec.mlp_hidden, bias=False)
        self.fc2 = nn.Linear(spec.mlp_hidden, spec.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h)
        q, k, v = qkv.split(dim, dim=-1)
        q = q.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        x = x + self.proj(attn)
        h = self.ln2(x)
        h = F.gelu(self.fc1(h), approximate="none")
        x = x + self.fc2(h)
        return x


class Gpt(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.spec = spec
        self.wte = nn.Embedding(spec.vocab_size, spec.d_model)
        self.wpe = nn.Embedding(spec.max_seq_len, spec.d_model)
        self.blocks = nn.ModuleList([GptBlock(spec) for _ in range(spec.n_layers)])
        self.lnf = nn.RMSNorm(spec.d_model, eps=1e-5)
        self.lm_head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight

    def forward(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        _, seqlen = idx.shape
        pos = torch.arange(seqlen, device=idx.device, dtype=torch.long)
        x = self.wte(idx) + self.wpe(pos)
        for block in self.blocks:
            x = block(x)
        x = self.lnf(x)
        logits = self.lm_head(x)
        return F.cross_entropy(logits.view(-1, self.spec.vocab_size), targets.view(-1))


def main() -> None:
    parser = argparse.ArgumentParser(description="BloodSpark-matched PyTorch DDP benchmark")
    parser.add_argument("--model", choices=sorted(SPECS.keys()), required=True)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile")
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl", device_id=device)

    torch.manual_seed(1337 + rank)
    spec = SPECS[args.model]
    model: nn.Module = Gpt(spec).to(device)
    if args.compile:
        model = torch.compile(model)
    ddp = DDP(model, device_ids=[local_rank])
    opt = torch.optim.AdamW(
        ddp.parameters(),
        lr=3e-4,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        fused=True,
    )

    n_params = sum(p.numel() for p in ddp.parameters())
    tokens_per_step = world_size * spec.batch_size * spec.seq_len * spec.grad_accum

    idx = torch.randint(0, spec.vocab_size, (spec.batch_size, spec.seq_len), device=device)
    targets = torch.randint(0, spec.vocab_size, (spec.batch_size, spec.seq_len), device=device)

    torch.cuda.reset_peak_memory_stats(device)
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    step_ms: list[float] = []

    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        dist.barrier()
        start_evt.record()
        for micro in range(spec.grad_accum):
            ctx = ddp.no_sync() if micro < spec.grad_accum - 1 else nullcontext()
            with ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = ddp(idx, targets) / spec.grad_accum
                loss.backward()
        torch.nn.utils.clip_grad_norm_(ddp.parameters(), 1.0)
        opt.step()
        end_evt.record()
        torch.cuda.synchronize(device)
        step_ms.append(float(start_evt.elapsed_time(end_evt)))

    if rank == 0:
        steady = step_ms[2:] if len(step_ms) > 2 else step_ms
        median_ms = statistics.median(steady)
        tok_s = tokens_per_step / (median_ms / 1000.0)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        mode = "compile" if args.compile else "eager"
        print(
            f"model={args.model} mode={mode} world_size={world_size} "
            f"params={n_params} tok_per_step={tokens_per_step} "
            f"median_ms_step={median_ms:.3f} tok_s={tok_s:.1f} "
            f"peak_vram_gb={peak_gb:.3f}"
        )

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
