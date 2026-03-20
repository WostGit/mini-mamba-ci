# mini-mamba-ci

Lightweight, CI-friendly exploration harness for **pure SSM model behavior** across three parallel tracks:

1. **Inference benchmark (CPU)**: compares a pretrained `state-spaces/mamba-130m-hf` model against a small Transformer baseline for tokens/sec, latency, and perplexity.
2. **Toy from-scratch training (~24M–48M params)**: trains a compact SSM language model for a few hundred steps on TinyStories (with a synthetic fallback) to validate optimization dynamics.
3. **Short continued pretraining on Mamba-130M**: runs a tiny adaptation budget to probe stability under resource constraints.

The repository is designed so each track can run independently in GitHub Actions.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Track 1: Inference benchmark

```bash
python scripts/benchmark_inference.py \
  --mamba-model state-spaces/mamba-130m-hf \
  --transformer-model distilgpt2 \
  --max-samples 32 \
  --seq-len 128 \
  --gen-tokens 32 \
  --output metrics/benchmark.json
```

### Track 2: Toy pure-SSM training

```bash
python scripts/train_toy_ssm.py \
  --steps 300 \
  --target-params 32000000 \
  --batch-size 8 \
  --seq-len 128 \
  --output metrics/toy_train.json
```

### Track 3: Continued pretraining on Mamba-130M

```bash
python scripts/continued_pretrain_mamba.py \
  --model state-spaces/mamba-130m-hf \
  --steps 80 \
  --batch-size 2 \
  --seq-len 128 \
  --output metrics/continued_pretrain.json
```

## CI behavior

`.github/workflows/ssm-ci.yml` runs the three tracks in parallel using tiny budgets to stay CI-safe.

## Notes

- Scripts intentionally include **fallback paths** (tiny random models / synthetic text) so CI can still complete when model or dataset downloads are unavailable.
- Reported metrics should be interpreted as **relative sanity checks**, not final scientific benchmarks.
