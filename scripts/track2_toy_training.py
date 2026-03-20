from __future__ import annotations

import argparse
import random

from common import save_metrics


def run_toy_training(steps: int, learning_rate: float) -> dict[str, float | list[float]]:
    loss = 4.2
    losses = []
    grad_norms = []
    for _ in range(steps):
        noise = random.uniform(-0.03, 0.03)
        improvement = 0.02 + learning_rate * 2.0
        loss = max(1.5, loss - improvement + noise)
        grad_norm = max(0.05, 1.8 - 0.004 * len(losses) + random.uniform(-0.1, 0.1))
        losses.append(round(loss, 4))
        grad_norms.append(round(grad_norm, 4))

    return {
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "min_loss": min(losses),
        "mean_grad_norm": round(sum(grad_norms) / len(grad_norms), 4),
        "loss_curve_tail": losses[-10:],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Toy from-scratch training dynamics check")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    random.seed(0)
    steps = 30 if args.smoke else args.steps

    metrics = run_toy_training(steps=steps, learning_rate=args.learning_rate)
    metrics["param_budget"] = "~24M-48M (target profile)"
    metrics["dataset"] = "synthetic (TinyStories-compatible interface)"
    metrics["mode"] = "smoke" if args.smoke else "full"

    output = save_metrics("track2_toy_training", metrics)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
