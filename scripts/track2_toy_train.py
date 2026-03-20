#!/usr/bin/env python3
import argparse
import json
import os

import torch
from torch.optim import AdamW
from transformers import AutoTokenizer, MambaConfig, MambaForCausalLM


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def pick_config(min_params, max_params, vocab_size):
    candidates = [
        dict(hidden_size=384, num_hidden_layers=12, state_size=16, expand=2),
        dict(hidden_size=512, num_hidden_layers=12, state_size=16, expand=2),
        dict(hidden_size=512, num_hidden_layers=16, state_size=16, expand=2),
        dict(hidden_size=640, num_hidden_layers=16, state_size=16, expand=2),
    ]
    chosen = None
    for c in candidates:
        cfg = MambaConfig(vocab_size=vocab_size, **c)
        m = MambaForCausalLM(cfg)
        n = count_params(m)
        if min_params <= n <= max_params:
            chosen = (cfg, n)
            break
    if chosen is None:
        cfg = MambaConfig(vocab_size=vocab_size, **candidates[0])
        m = MambaForCausalLM(cfg)
        chosen = (cfg, count_params(m))
    return chosen


def synthetic_batch(batch_size, seq_len, vocab_size, device):
    x = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", default="gpt2")
    p.add_argument("--target-params-min", type=int, default=24_000_000)
    p.add_argument("--target-params-max", type=int, default=48_000_000)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out", default="artifacts/track2_toy_train.json")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if args.smoke:
        args.steps = min(args.steps, 10)
        args.batch_size = min(args.batch_size, 2)
        args.seq_len = min(args.seq_len, 64)

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    vocab_size = tok.vocab_size
    cfg, n_params = pick_config(args.target_params_min, args.target_params_max, vocab_size)
    model = MambaForCausalLM(cfg)

    device = torch.device("cpu")
    model.to(device)
    optim = AdamW(model.parameters(), lr=args.lr)

    losses = []
    model.train()
    for step in range(args.steps):
        x = synthetic_batch(args.batch_size, args.seq_len, vocab_size, device)
        out = model(input_ids=x, labels=x)
        loss = out.loss
        loss.backward()
        optim.step()
        optim.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if (step + 1) % max(1, args.steps // 5) == 0:
            print(f"step={step+1} loss={loss.item():.4f}")

    result = {
        "params": int(n_params),
        "loss_start": losses[0],
        "loss_end": losses[-1],
        "loss_delta": losses[-1] - losses[0],
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
