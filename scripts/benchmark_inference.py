#!/usr/bin/env python3
"""CPU inference benchmark: Mamba-130M vs small Transformer baseline."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


FALLBACK_TEXTS = [
    "Once upon a time there was a tiny model in CI.",
    "State space models can be efficient for long sequence processing.",
    "Benchmarking on CPU should prioritize reproducibility and small budgets.",
]


@torch.inference_mode()
def benchmark_model(model, tokenizer, texts, seq_len: int, gen_tokens: int) -> dict:
    device = torch.device("cpu")
    model.to(device)
    model.eval()

    encodings = tokenizer(
        texts,
        truncation=True,
        max_length=seq_len,
        padding=True,
        return_tensors="pt",
    )

    input_ids = encodings["input_ids"].to(device)
    attention_mask = encodings.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    # Forward latency + perplexity estimate
    latencies = []
    losses = []
    for i in range(input_ids.size(0)):
        sample_ids = input_ids[i : i + 1]
        sample_mask = attention_mask[i : i + 1] if attention_mask is not None else None
        t0 = time.perf_counter()
        outputs = model(sample_ids, attention_mask=sample_mask, labels=sample_ids)
        dt = time.perf_counter() - t0
        latencies.append(dt)
        losses.append(outputs.loss.item())

    # Generation throughput
    t0 = time.perf_counter()
    generated = model.generate(
        input_ids=input_ids[:1],
        max_new_tokens=gen_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    gen_dt = time.perf_counter() - t0
    new_tokens = generated.size(1) - input_ids[:1].size(1)
    toks_per_sec = float(new_tokens / max(gen_dt, 1e-9))

    return {
        "mean_latency_ms": statistics.mean(latencies) * 1000.0,
        "p95_latency_ms": sorted(latencies)[max(0, int(0.95 * len(latencies)) - 1)] * 1000.0,
        "perplexity": float(torch.exp(torch.tensor(statistics.mean(losses))).item()),
        "tokens_per_sec": toks_per_sec,
        "generated_tokens": int(new_tokens),
    }


def load_eval_texts(max_samples: int) -> list[str]:
    try:
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=f"test[:{max_samples}]")
        texts = [t.strip() for t in ds["text"] if t and t.strip()]
        return texts[:max_samples] if texts else FALLBACK_TEXTS
    except Exception:
        return FALLBACK_TEXTS


def load_model_and_tokenizer(model_name: str, fallback_name: str):
    try:
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name)
        return model_name, model, tok
    except Exception as err:
        print(f"[warn] failed loading {model_name}: {err}")
        print(f"[warn] falling back to {fallback_name}")
        tok = AutoTokenizer.from_pretrained(fallback_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(fallback_name)
        return fallback_name, model, tok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mamba-model", default="state-spaces/mamba-130m-hf")
    parser.add_argument("--transformer-model", default="distilgpt2")
    parser.add_argument("--fallback-model", default="hf-internal-testing/tiny-random-gpt2")
    parser.add_argument("--max-samples", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--gen-tokens", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("metrics/benchmark.json"))
    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(max(1, os.cpu_count() // 2))

    texts = load_eval_texts(args.max_samples)

    m_name, m_model, m_tok = load_model_and_tokenizer(args.mamba_model, args.fallback_model)
    t_name, t_model, t_tok = load_model_and_tokenizer(args.transformer_model, args.fallback_model)

    results = {
        "meta": {
            "num_samples": len(texts),
            "seq_len": args.seq_len,
            "gen_tokens": args.gen_tokens,
        },
        "mamba": {"model": m_name, **benchmark_model(m_model, m_tok, texts, args.seq_len, args.gen_tokens)},
        "transformer": {
            "model": t_name,
            **benchmark_model(t_model, t_tok, texts, args.seq_len, args.gen_tokens),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
