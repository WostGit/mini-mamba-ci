#!/usr/bin/env python3
import argparse
import json
import os
import time
from statistics import mean

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def perplexity(model, tokenizer, texts, max_length=128):
    model.eval()
    losses = []
    with torch.no_grad():
        for t in texts:
            enc = tokenizer(t, return_tensors="pt", truncation=True, max_length=max_length)
            if enc["input_ids"].shape[1] < 2:
                continue
            out = model(**enc, labels=enc["input_ids"])
            losses.append(out.loss.item())
    if not losses:
        return float("nan")
    return float(torch.exp(torch.tensor(mean(losses))).item())


def bench_generation(model, tokenizer, prompts, max_new_tokens=32):
    latencies = []
    tok_per_sec = []
    model.eval()
    with torch.no_grad():
        for p in prompts:
            inputs = tokenizer(p, return_tensors="pt")
            start = time.perf_counter()
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            elapsed = time.perf_counter() - start
            new_tokens = out.shape[1] - inputs["input_ids"].shape[1]
            latencies.append(elapsed)
            tok_per_sec.append(new_tokens / max(elapsed, 1e-9))
    return {
        "avg_latency_s": mean(latencies) if latencies else float("nan"),
        "p95_latency_s": sorted(latencies)[int(0.95 * (len(latencies) - 1))] if latencies else float("nan"),
        "avg_tokens_per_sec": mean(tok_per_sec) if tok_per_sec else float("nan"),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mamba-model", default="state-spaces/mamba-130m-hf")
    p.add_argument("--transformer-model", default="sshleifer/tiny-gpt2")
    p.add_argument("--dataset", default="wikitext")
    p.add_argument("--dataset-config", default="wikitext-2-raw-v1")
    p.add_argument("--eval-samples", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--out", default="artifacts/track1_inference.json")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    if args.smoke:
        prompts = ["Once upon a time", "The quick brown fox", "In a tiny CI job"]
        eval_texts = prompts
    else:
        ds = load_dataset(args.dataset, args.dataset_config, split="test")
        texts = [x["text"].strip() for x in ds if x["text"].strip()][: args.eval_samples]
        prompts = [t[:80] for t in texts]
        eval_texts = texts

    results = {}
    for label, model_name in {
        "mamba": args.mamba_model,
        "transformer": args.transformer_model,
    }.items():
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name)
        speed = bench_generation(model, tok, prompts, max_new_tokens=args.max_new_tokens)
        ppl = perplexity(model, tok, eval_texts)
        results[label] = {"model": model_name, **speed, "perplexity": ppl}

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
