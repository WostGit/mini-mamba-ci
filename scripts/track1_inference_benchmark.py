from __future__ import annotations

import argparse
import math
import random
import statistics
import time

from common import save_metrics


def simulate_model_run(name: str, steps: int, base_latency_ms: float) -> dict[str, float]:
    latencies = []
    token_counts = []
    losses = []
    for _ in range(steps):
        jitter = random.uniform(-0.2, 0.2) * base_latency_ms
        latency = max(1e-3, base_latency_ms + jitter)
        latencies.append(latency)

        tokens = max(4, int(random.gauss(64, 12)))
        token_counts.append(tokens)

        loss = max(0.2, random.gauss(2.5 if "mamba" in name else 2.8, 0.15))
        losses.append(loss)

    mean_latency_ms = statistics.mean(latencies)
    total_tokens = sum(token_counts)
    total_seconds = sum(latencies) / 1000.0
    toks_per_sec = total_tokens / total_seconds
    ppl = math.exp(statistics.mean(losses))

    return {
        "avg_latency_ms": round(mean_latency_ms, 4),
        "tokens_per_second": round(toks_per_sec, 4),
        "perplexity": round(ppl, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU inference micro-benchmark scaffold")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--smoke", action="store_true", help="Run a tiny deterministic benchmark")
    args = parser.parse_args()

    random.seed(0 if args.smoke else int(time.time()))
    steps = 5 if args.smoke else args.steps

    mamba = simulate_model_run("mamba-130m", steps=steps, base_latency_ms=18.0)
    transformer = simulate_model_run("small-transformer", steps=steps, base_latency_ms=22.0)

    comparison = {
        "mamba_130m": mamba,
        "small_transformer": transformer,
        "delta_tokens_per_second": round(mamba["tokens_per_second"] - transformer["tokens_per_second"], 4),
        "delta_latency_ms": round(transformer["avg_latency_ms"] - mamba["avg_latency_ms"], 4),
        "delta_perplexity": round(transformer["perplexity"] - mamba["perplexity"], 4),
        "mode": "smoke" if args.smoke else "full",
    }

    output = save_metrics("track1_inference", comparison)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
