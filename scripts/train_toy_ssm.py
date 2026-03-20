#!/usr/bin/env python3
"""Train a compact pure-SSM language model for a tiny number of steps."""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer


class SSMBlock(nn.Module):
    """A minimal SSM-like block using depthwise causal conv + gated state mixing."""

    def __init__(self, d_model: int, d_state: int = 16, kernel_size: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * d_model)
        self.dw_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            groups=d_model,
            padding=kernel_size - 1,
        )
        self.state_proj = nn.Linear(d_model, d_state)
        self.back_proj = nn.Linear(d_state, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        gate, val = self.in_proj(x).chunk(2, dim=-1)
        gate = torch.sigmoid(gate)

        val_t = val.transpose(1, 2)
        conv = self.dw_conv(val_t)[..., : x.size(1)].transpose(1, 2)

        s = torch.tanh(self.state_proj(conv))
        mixed = self.back_proj(s)
        out = self.out_proj(gate * mixed)
        return residual + out


class TinySSMLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([SSMBlock(d_model) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids, labels=None):
        x = self.embed(input_ids)
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.norm(x))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
            )
        return logits, loss


def build_config(target_params: int, vocab_size: int) -> tuple[int, int]:
    # Heuristic search over a small grid to reach target param budget.
    candidates = []
    for d_model in [320, 384, 448, 512, 576, 640]:
        for n_layers in [6, 8, 10, 12]:
            model = TinySSMLM(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers)
            n_params = sum(p.numel() for p in model.parameters())
            candidates.append((abs(n_params - target_params), n_params, d_model, n_layers))
    _, n_params, d_model, n_layers = sorted(candidates, key=lambda x: x[0])[0]
    print(f"selected config d_model={d_model} n_layers={n_layers} (~{n_params/1e6:.2f}M params)")
    return d_model, n_layers


def sample_texts(steps: int, batch_size: int):
    total = steps * batch_size * 2
    try:
        ds = load_dataset("roneneldan/TinyStories", split=f"train[:{min(total, 5000)}]")
        texts = [t for t in ds["text"] if t.strip()]
        if texts:
            return texts
    except Exception:
        pass
    return [
        "The small robot learned to read stories about stars.",
        "A cat built a tiny rocket with cardboard and hope.",
        "In a quiet village, a child taught the wind to sing.",
    ] * (total // 3 + 1)


@dataclass
class Batcher:
    tokenizer: AutoTokenizer
    seq_len: int
    texts: list[str]

    def get_batch(self, batch_size: int) -> torch.Tensor:
        picks = random.sample(self.texts, k=min(batch_size, len(self.texts)))
        tok = self.tokenizer(
            picks,
            truncation=True,
            max_length=self.seq_len,
            padding="max_length",
            return_tensors="pt",
        )
        return tok["input_ids"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--target-params", type=int, default=32_000_000)
    p.add_argument("--tokenizer", default="gpt2")
    p.add_argument("--output", type=Path, default=Path("metrics/toy_train.json"))
    args = p.parse_args()

    device = torch.device("cpu")
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    texts = sample_texts(args.steps, args.batch_size)
    batcher = Batcher(tok, args.seq_len, texts)

    d_model, n_layers = build_config(args.target_params, tok.vocab_size)
    model = TinySSMLM(vocab_size=tok.vocab_size, d_model=d_model, n_layers=n_layers).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    losses = []

    for step in range(1, args.steps + 1):
        ids = batcher.get_batch(args.batch_size).to(device)
        _, loss = model(ids, labels=ids)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())

        if step % max(1, args.steps // 10) == 0:
            print(f"step={step} loss={loss.item():.4f}")

    report = {
        "params": n_params,
        "d_model": d_model,
        "n_layers": n_layers,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "loss_delta": losses[0] - losses[-1],
        "mean_last_10": float(sum(losses[-10:]) / min(10, len(losses))),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
