#!/usr/bin/env python3
import argparse
import json
import os

import torch
from datasets import load_dataset
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer


def build_batches(tokenizer, texts, batch_size, seq_len, device):
    all_ids = []
    for t in texts:
        ids = tokenizer.encode(t, add_special_tokens=False)
        all_ids.extend(ids)
    if len(all_ids) < seq_len + 1:
        all_ids = all_ids * ((seq_len + 1) // max(1, len(all_ids)) + 1)

    pos = 0
    while True:
        x = []
        for _ in range(batch_size):
            if pos + seq_len >= len(all_ids):
                pos = 0
            chunk = all_ids[pos : pos + seq_len]
            pos += seq_len
            x.append(chunk)
        yield torch.tensor(x, dtype=torch.long, device=device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="state-spaces/mamba-130m-hf")
    p.add_argument("--dataset", default="roneneldan/TinyStories")
    p.add_argument("--split", default="train")
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--out", default="artifacts/track3_continued_pretrain.json")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if args.smoke:
        args.steps = min(args.steps, 8)
        args.samples = min(args.samples, 32)
        args.batch_size = min(args.batch_size, 2)
        args.seq_len = min(args.seq_len, 64)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    device = torch.device("cpu")
    model.to(device)

    if args.smoke:
        texts = ["Tiny story about a fox.", "Tiny story about a robot."]
    else:
        ds = load_dataset(args.dataset, split=args.split)
        texts = [x.get("text", "") for x in ds.select(range(args.samples))]

    optim = AdamW(model.parameters(), lr=args.lr)
    stream = build_batches(tokenizer, texts, args.batch_size, args.seq_len, device)

    losses = []
    model.train()
    for step in range(args.steps):
        x = next(stream)
        out = model(input_ids=x, labels=x)
        loss = out.loss
        loss.backward()
        optim.step()
        optim.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if (step + 1) % max(1, args.steps // 4) == 0:
            print(f"step={step+1} loss={loss.item():.4f}")

    result = {
        "model": args.model,
        "steps": args.steps,
        "loss_start": losses[0],
        "loss_end": losses[-1],
        "loss_delta": losses[-1] - losses[0],
        "token_budget_approx": args.steps * args.batch_size * args.seq_len,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
