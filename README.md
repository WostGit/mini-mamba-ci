# mini-mamba-ci

Lightweight, CI-friendly exploration of **pure SSM/Mamba-style language models** with three parallel tracks:

1. **Inference benchmark**: compare a pretrained Mamba checkpoint vs a small Transformer baseline on CPU.
2. **Toy from-scratch training**: train a tiny Mamba LM (target ~24M–48M params) for a few hundred steps.
3. **Short continued pretraining**: continue training a pretrained Mamba model on a tiny token budget.

The goal is to generate a practical snapshot of quality + speed under strict GitHub Actions limits.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Track 1: inference benchmark

```bash
python scripts/track1_inference_benchmark.py \
  --mamba-model state-spaces/mamba-130m-hf \
  --transformer-model sshleifer/tiny-gpt2 \
  --dataset wikitext \
  --dataset-config wikitext-2-raw-v1 \
  --eval-samples 32 \
  --max-new-tokens 32
```

### Track 2: toy from-scratch training

```bash
python scripts/track2_toy_train.py \
  --target-params-min 24000000 \
  --target-params-max 48000000 \
  --steps 300 \
  --batch-size 4 \
  --seq-len 128
```

### Track 3: short continued pretraining

```bash
python scripts/track3_continued_pretrain.py \
  --model state-spaces/mamba-130m-hf \
  --steps 200 \
  --batch-size 2 \
  --seq-len 128
```

## CI mode

Use `--smoke` to reduce all runs to tiny synthetic checks suitable for CI.

```bash
python scripts/track1_inference_benchmark.py --smoke
python scripts/track2_toy_train.py --smoke
python scripts/track3_continued_pretrain.py --smoke
```

Each script writes a compact JSON summary into `artifacts/` by default.
