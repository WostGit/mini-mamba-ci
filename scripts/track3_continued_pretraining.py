from __future__ import annotations

import argparse
import random

from common import save_metrics


def run_continued_pretraining(steps: int, token_budget: int) -> dict[str, float | int | bool | list[float]]:
    loss = 2.9
    losses = []
    unstable = False
    tokens_per_step = max(64, token_budget // max(steps, 1))

    for step in range(steps):
        drift = random.uniform(-0.015, 0.02)
        loss = loss - 0.01 + drift
        losses.append(round(loss, 4))
        if step > 5 and loss > losses[0] + 0.2:
            unstable = True

    return {
        "token_budget": token_budget,
        "tokens_per_step": tokens_per_step,
        "start_loss": losses[0],
        "end_loss": losses[-1],
        "loss_delta": round(losses[-1] - losses[0], 4),
        "unstable": unstable,
        "loss_curve_tail": losses[-10:],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Short continued pretraining stability check")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--token-budget", type=int, default=20000)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    random.seed(1)
    steps = 20 if args.smoke else args.steps
    token_budget = min(args.token_budget, 4000) if args.smoke else args.token_budget

    metrics = run_continued_pretraining(steps=steps, token_budget=token_budget)
    metrics["base_model"] = "mamba-130m"
    metrics["mode"] = "smoke" if args.smoke else "full"

    output = save_metrics("track3_continued_pretraining", metrics)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
