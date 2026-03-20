# mini-mamba-ci

A lightweight, CI-friendly scaffold for exploring pure SSM (Mamba-style) behavior under tight resource limits.

## Tracks

1. **Inference benchmark (CPU)**
   - Compare a pretrained `mamba-130m` against a small Transformer baseline.
   - Measure:
     - tokens/second
     - per-request latency
     - perplexity (or pseudo-perplexity fallback)

2. **Toy from-scratch training (~24M–48M params target)**
   - Tiny, bounded run to validate optimization dynamics.
   - Defaults to synthetic data in CI and supports TinyStories when available.

3. **Continued pretraining sanity run on `mamba-130m`**
   - Very small token budget to test short-horizon adaptation stability.
   - Captures loss trajectory and divergence checks.

## Quickstart

```bash
python scripts/track1_inference_benchmark.py --smoke
python scripts/track2_toy_training.py --smoke
python scripts/track3_continued_pretraining.py --smoke
```

All scripts emit JSON artifacts into `artifacts/` by default.

## CI mode

The workflow in `.github/workflows/ci.yml` runs all three tracks in smoke mode:

- no GPU
- no large downloads
- deterministic tiny workloads

This keeps runtime low while preserving a realistic experimentation shape.
