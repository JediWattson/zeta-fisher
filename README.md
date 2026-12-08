# zeta-fisher

Fisher-information geometry for training and pruning neural networks —
PyTorch and MLX, with controlled experiments at every step.

This repository studies what curvature information can actually do for
optimization and compression when every claim is required to survive
shuffled-label, learned-gate, dropout, time-matched, and seed-replicated
controls. It began as a test of prime/zeta-gated natural-gradient descent
(**falsified** — see below) and evolved into a study of Fisher geometry in
transformers, with two nuanced positive findings:

1. **Tempered K-FAC curvature preconditioning beats both AdamW and input-only
   whitening at matched steps on small transformer LMs, with regime-dependent
   wall-clock tradeoffs** — once exact custom-VJP cotangents, standard AdamW
   bias correction/2D-only weight decay, and scale-matched relative damping
   (`damping=0.05`) are all in place, `kfac_s050` improves over AdamW by
   −0.228 nats on byte-level WikiText-2 (ppl 5.25→4.18) and −0.451 nats on
   16k-vocab word-level WikiText-2 (ppl 145.1→92.3), beating both input-only
   whitening (`input_white_s100`) and untempered `kfac_s100` on both seeds.
   On wall-clock time in this MLX implementation: time-matched AdamW still
   narrowly wins byte-level (`1.408` vs `1.434` at ~220 s, 3.5× step cost),
   whereas `kfac_s050` **wins wall-clock** on 16k-vocab word-level (`4.522` vs
   `4.610` at ~273 s, 2.4× step cost). Earlier much larger MLX K-FAC claims
   were artifacts of broken cotangent capture and MLX's `bias_correction=False`
   AdamW default.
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
- **Spectral-zeta tempering on transformers**: once K-FAC is not over-damped
  by fixed absolute damping, mild tempering (`s=0.5`–`0.75`) gives a small
  replicated gain over untempered `s=1.0` K-FAC (−0.012 nats byte, −0.044 nats
  word). The current `adaptive` heuristic (`target_log_spread=1.5`) stays near
  `s≈0.96–0.99`, capturing the byte-level gain but under-tempering on
  word-level.
- **Kept**: exact per-example Fisher estimation, Kronecker-factored curvature,
  joint cross-layer head Fisher geometry, Schur/OBS compensation.

## Layout

- `src/zgng/` — original PyTorch prototype: prime encoding/gating (falsified),
  `spectral_zeta.py`, `kfac_spectral_zeta.py`, `fisher_geometry.py`
- `src/zgng/fsz_transformer/` — PyTorch Fisher Spectral-Zeta transformer:
  exact per-example head Fisher, in-loop gates, `schur_pruning.py`
- `src/zgng/mlx_fsz/` — **MLX (Apple Silicon) port**: transformer + trainer,
  `kfac.py` (custom-VJP cotangent capture replacing autograd hooks), `fisher.py`
  (per-example head Fisher via `mx.vmap(mx.grad)`), `bench.py`
- `docs/math.md` — formal formulation and falsification criteria
- `docs/research_report.md` — optimizer-phase empirical report
- `docs/fsz_transformer_report.md` — transformer-phase report incl. MLX
  results, K-FAC ablations, 250M-scale Apple Silicon measurements
- `tests/` — 67 tests

## Setup and verify

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev,mlx]'   # mlx extra is Apple-Silicon-only
.venv/bin/python -m pytest -q          # 67 passing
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

## Width-scaling rung: 5M → 25.7M params (byte-level WikiText-2)

At `d_model=512, n_layers=8, d_ff=2048` (25.7M params, 1500 steps, 2 seeds,
`eig_freq=100, cov_freq=1, cov_device=gpu`), scaling exposes both a steady
step-efficiency advantage and strong high-LR collapse resistance once learning
rate is properly controlled:

| Method | LR | 25.7M Eval CE (mean ± sd) | 5M Eval CE | 25.7M sec/step |
|---|---:|---:|---:|---:|
| `adamw` (unscaled LR) | `3e-3` | 2.491 ± 0.006 *(bigram collapse)* | 1.658 ± 0.009 | 0.128 |
| `adamw` (matched LR) | `1e-3` | 1.719 ± 0.001 | — | 0.130 |
| `adamw` (5-pt LR-tuned) | `6e-4` | 1.655 ± 0.001 | 1.658 ± 0.009 | 0.130 |
| `input_white_s100` | `1e-3` | 1.485 ± 0.006 | 1.487 ± 0.010 | 0.280 |
| `kfac_adaptive` (`s≈0.95`) | `1e-3` | 1.408 ± 0.001 | 1.431 ± 0.004 | 0.392 |
| **`kfac_s050`** | **`1e-3`** | **1.407 ± 0.008** | 1.430 ± 0.008 | 0.400 |

- **Step-wise scaling**: Against LR-tuned AdamW (`6e-4`), full K-FAC leads by
  **−0.248 nats** at 25.7M (vs −0.228 nats at 5M) and improves over its own 5M
  loss (`1.430 → 1.407`) despite `eig_freq=100` amortization and a fixed 3.07M
  token budget. Its lead over `input_white_s100` widens modestly (`−0.058 → −0.079` nats).
- **Time-matched wall-clock (~595 s, 4500 AdamW steps vs 1500 K-FAC steps, seed 0)**:
  at shared `lr=1e-3`, K-FAC (`1.409`) beats time-matched AdamW (`1.475`) by
  **−0.065 nats**; when AdamW is independently tuned to `lr=6e-4`, 4500-step
  AdamW (`1.390`) narrowly edges out `lr=1e-3` K-FAC (`1.409`) by `0.020` nats.
- **High-LR collapse resistance**: at unscaled `lr=3e-3`, 25.7M AdamW suffers
  attention collapse before step 300 down to exact bigram byte entropy (`2.491`
  vs empirical bigram `2.483`, unrecovered at 4200 steps `2.510`), whereas full
  K-FAC stays stable (`1.524`) even with Adam-norm grafting.

## Scientific caution

Everything here is modest-scale (≤ 25.7M params trained, ≤ 250M measured for
memory/throughput feasibility). Claims are phrased as regime-specific rather
than general: the same mechanism can win on ill-conditioned byte/word LM
training, lose on Pre-LN transformer grokking, and depend on LR/overhead ratios
for wall-clock parity — all are documented in `docs/fsz_transformer_report.md`.
