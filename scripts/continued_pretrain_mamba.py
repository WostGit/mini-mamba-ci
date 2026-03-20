#!/usr/bin/env python3
"""Short continued pretraining run on Mamba-130M under tiny token budget."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_texts(max_rows: int) -> list[str]:
    try:
        ds = load_dataset("roneneldan/TinyStories", split=f"train[:{max_rows}]")
        texts = [t for t in ds["text"] if t.strip()]
        if texts:
            return texts
    except Exception:
        pass
    return [
        "The ship crossed the silver sea at dawn.",
        "A quiet inventor tuned the clockwork owl.",
        "Children mapped constellations using lantern light.",
    ]


def get_batch(tokenizer, texts, batch_size: int, seq_len: int):
    picks = random.sample(texts, k=min(batch_size, len(texts)))
    tok = tokenizer(
        picks,
        truncation=True,
        max_length=seq_len,
        padding="max_length",
        return_tensors="pt",
    )
    return tok["input_ids"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="state-spaces/mamba-130m-hf")
    p.add_argument("--fallback-model", default="hf-internal-testing/tiny-random-gpt2")
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--output", type=Path, default=Path("metrics/continued_pretrain.json"))
    args = p.parse_args()

    device = torch.device("cpu")

    model_name = args.model
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model)
    except Exception as err:
        print(f"[warn] failed loading {args.model}: {err}")
        print(f"[warn] falling back to {args.fallback_model}")
        model_name = args.fallback_model
        tokenizer = AutoTokenizer.from_pretrained(args.fallback_model)
        model = AutoModelForCausalLM.from_pretrained(args.fallback_model)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.to(device)
    model.train()

    texts = load_texts(max_rows=max(128, args.steps * args.batch_size))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    losses = []
    grad_norms = []
    start = time.perf_counter()

    for step in range(1, args.steps + 1):
        ids = get_batch(tokenizer, texts, args.batch_size, args.seq_len).to(device)
        outputs = model(ids, labels=ids)
        loss = outputs.loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        losses.append(loss.item())
        grad_norms.append(float(grad_norm))

        if step % max(1, args.steps // 10) == 0:
            print(f"step={step} loss={loss.item():.4f} grad_norm={float(grad_norm):.4f}")

    elapsed = time.perf_counter() - start
    tokens_seen = args.steps * args.batch_size * args.seq_len

    report = {
        "model": model_name,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "tokens_seen": tokens_seen,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "loss_delta": losses[0] - losses[-1],
        "mean_grad_norm": sum(grad_norms) / len(grad_norms),
        "duration_sec": elapsed,
        "tokens_per_sec": tokens_seen / max(elapsed, 1e-9),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
