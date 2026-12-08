# zeta-fisher

Fisher-information geometry for training and pruning neural networks —
PyTorch and MLX, with controlled experiments at every step.

This repository studies what curvature information can actually do for
optimization and compression when every claim is required to survive
shuffled-label, learned-gate, dropout, time-matched, and seed-replicated
controls. It began as a test of prime/zeta-gated natural-gradient descent
(**falsified** — see below) and evolved into a study of Fisher geometry in
transformers, with two positive results that survived every control:

1. **K-FAC curvature preconditioning dramatically outperforms AdamW on small
   transformer LM training** — −0.76 nats byte-level / −0.55 nats word-level
   WikiText-2 at matched steps (ppl 11.8→5.5 and 261→150), and still ahead of
   a time-matched AdamW control given 4× the steps. Spectral-zeta tempering
   (s<1) is *not* the active ingredient on transformers; the adaptive exponent
   correctly self-selects s→1.0.
2. **Post-training iterative predictive-KL Schur attention-head pruning** —
   joint cross-layer KL Fisher + greedy Optimal-Brain-Surgeon compensation
   hard-skips 50% of all attention heads zero-shot for +0.012 nats on a real
   byte-level LM (random: +0.46), and 62.5% with zero loss after a 2-epoch
   recovery on the synthetic redundant-head benchmark — where diagonal Fisher
   provably prunes the wrong (unique) heads.

## What was falsified (and kept)

- **Prime-labelled / zeta-weighted gating**: shuffled-prime nulls were
  statistically indistinguishable from correct prime assignments; uniform
  weighting matched theoretical log-p weighting. Not supported.
- **In-loop spectral attention-head gating**: standard dropout beat it
  decisively once scale-normalized. Not supported as a training-time mechanism.
- **Spectral-zeta tempering on transformers**: monotone in s, best at s=1.0.
  Kept as a self-calibrating adaptive mechanism (correctly selects full
  inverse), valuable in noisy/ill-conditioned MLP regimes only.
- **Kept**: exact per-example Fisher estimation, Kronecker-factored curvature,
  joint cross-layer head Fisher geometry, Schur/OBS compensation.

## Layout

- `src/zgng/` — original PyTorch prototype: prime encoding/gating (falsified),
  `spectral_zeta.py`, `kfac_spectral_zeta.py`, `fisher_geometry.py`
- `src/zgng/fsz_transformer/` — PyTorch Fisher Spectral-Zeta transformer:
  exact per-example head Fisher, in-loop gates, `schur_pruning.py`
- `src/zgng/mlx_fsz/` — **MLX (Apple Silicon) port**: transformer + trainer,
  `kfac.py` (capture/injection replacing autograd hooks), `fisher.py`
  (per-example head Fisher via `mx.vmap(mx.grad)`), `bench.py`
- `docs/math.md` — formal formulation and falsification criteria
- `docs/research_report.md` — optimizer-phase empirical report
- `docs/fsz_transformer_report.md` — transformer-phase report incl. MLX
  results, K-FAC ablations, 250M-scale Apple Silicon measurements
- `tests/` — 59 tests

## Setup and verify

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev,mlx]'   # mlx extra is Apple-Silicon-only
.venv/bin/python -m pytest -q          # 59 passing
```

MLX benchmarks (Apple Silicon; downloads WikiText-2 on first run):

```bash
.venv/bin/python -m zgng.mlx_fsz.bench --mode all --steps 1500 --seeds 2
.venv/bin/python scripts/kfac_ablation.py --job byte --seeds 2
.venv/bin/python scripts/kfac_ablation.py --job word --seeds 2
```

Original PyTorch smoke benchmark:

```bash
.venv/bin/python -m zgng.benchmarks \
  --config configs/xor_smoke.json --output results/xor_smoke
```

## Scientific caution

Everything here is small-scale (≤ 5M params trained, ≤ 250M measured for
memory/throughput feasibility). Claims are phrased as regime-specific rather
than general: the same mechanism can win on ill-conditioned byte-level LM
training, lose on Pre-LN transformer grokking, and self-disable adaptively —
all three are in the reports. Read `docs/` before extrapolating.
