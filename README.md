# mini-mamba-ci

CI-friendly, resource-constrained exploration harness for pure SSM experiments in three parallel tracks:

1. **Inference benchmark**: compare a pretrained `mamba-130m`-style checkpoint against a small Transformer baseline on CPU.
2. **From-scratch toy training**: train a ~24M–48M toy model for a few hundred steps on tiny data to validate optimization dynamics.
3. **Continued pretraining**: run a short adaptation pass on the pretrained Mamba checkpoint with a tiny token budget.

The implementation is intentionally lightweight so it can run inside GitHub Actions with strict CPU/time limits while still producing useful telemetry.

## Repository layout

- `scripts/track1_inference_benchmark.py`
- `scripts/track2_toy_training.py`
- `scripts/track3_continued_pretrain.py`
- `.github/workflows/ci-exploration.yml`

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run all tracks locally (fast smoke mode)

```bash
python scripts/track1_inference_benchmark.py --smoke
python scripts/track2_toy_training.py --smoke
python scripts/track3_continued_pretrain.py --smoke
```

### Typical deeper local run

```bash
python scripts/track1_inference_benchmark.py --num-prompts 16 --max-new-tokens 24
python scripts/track2_toy_training.py --steps 300 --target-params-m 32
python scripts/track3_continued_pretrain.py --steps 120 --token-budget 200000
```

## Notes

- Scripts gracefully fall back to synthetic/randomized evaluation if optional model dependencies are unavailable.
- Metrics are emitted as JSON under `artifacts/` and summarized to stdout.
- Defaults are tuned for GitHub Actions CPU runners.
