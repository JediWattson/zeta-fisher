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
  (per-example head Fisher via `mx.vmap(mx.grad)`), `bench.py`, plus
  `diffusion.py`/`diffusion_bench.py` (tiny MNIST diffusion-transformer
  optimizer probe), and `dllm.py`/`dllm_bench.py` (byte-level masked-diffusion
  language-model optimizer probe)
- `docs/math.md` — formal formulation and falsification criteria
- `docs/research_report.md` — optimizer-phase empirical report
- `docs/fsz_transformer_report.md` — transformer-phase report incl. MLX
  results, K-FAC ablations, 250M-scale Apple Silicon measurements
- `tests/` — 102 tests

## Setup and verify

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev,mlx]'   # mlx extra is Apple-Silicon-only
.venv/bin/python -m pytest -q          # 102 passing
```

MLX benchmarks (Apple Silicon; downloads WikiText-2 on first run):

```bash
.venv/bin/python -m zgng.mlx_fsz.bench --mode all --steps 1500 --seeds 2
.venv/bin/python scripts/kfac_ablation.py --job byte --seeds 2
.venv/bin/python scripts/kfac_ablation.py --job word --seeds 2
```

Tiny MNIST diffusion-transformer optimizer probe:

```bash
.venv/bin/python -m zgng.mlx_fsz.diffusion_bench \
  --steps 500 --seeds 2 --optimizers adamw,input_white_s100,kfac_s050,kfac_s100,kfac_adaptive
```

RoPE masked-diffusion LM (dLLM) optimizer probes (0.89M byte WikiText-2 and 14.1M subword FineWeb-Edu):

```bash
.venv/bin/python -m zgng.mlx_fsz.dllm_bench \
  --steps 1000 --seeds 3 --eval_split valid --optimizers kfac_s050 --lr 4e-3
.venv/bin/python -m zgng.mlx_fsz.dllm_bench --dataset fineweb_bpe4k \
  --d_model 384 --n_heads 6 --n_layers 6 --d_ff 1536 --batch_size 16 \
  --steps 2000 --seeds 2 --eval_split valid --max_out_dim 2048 \
  --optimizers kfac_s050 --lr 1e-3 --cov_freq 2 --ema_decay 0.90 --eig_freq 100 --generate_samples
```

Fusing GPU covariance updates into a single `mx.eval` and replacing `eigh` with
Cholesky (`s=1.0`) / coupled Newton-Schulz (`s=0.5`) cuts K-FAC overhead from
`2.00×` to `1.34–1.45×` AdamW. Tempered `kfac_s050` wins **both** matched-step
and wall-clock at **0.89M byte scale** (`2.086` in `36.7 s` vs `2.153` in
`39.9 s` for 1400-step AdamW across 3 seeds) and at **14.1M subword FineWeb-Edu
scale** with the 4096-way LM head skipped (`3.747` in `242.3 s` vs `3.771` in
`258.6 s` for 3100-step AdamW across 2 seeds, while untempered `kfac_s100`
regresses to `3.981`). See `docs/fsz_transformer_report.md` for full controls
and caveats.

Original PyTorch smoke benchmark:

```bash
.venv/bin/python -m zgng.benchmarks \
  --config configs/xor_smoke.json --output results/xor_smoke
```

## Width-scaling rung: 5M → 25.7M params (byte-level WikiText-2)

## JAX/TPU port: 124M-param K-FAC pretraining on Cloud TPU v5e (`src/zgng/jax_fsz/`)

Pure-JAX/functional port of the K-FAC stack designed for Cloud TPU v5e multi-chip
training (also runs on CPU/GPU):

- `model.py` — decoder-only CausalLM (pre-RMSNorm, RoPE, QK-Norm, bias-free, tied
  embeddings, fused causal attention, bf16 compute with fp32 master weights).
  Exact K-FAC covariances are captured inside one forward+backward with zero
  extra passes: input covariances `A` (shared across q/k/v per block) in fp32
  during forward, and exact cotangent covariances `G` in fp32 inside
  `@jax.custom_vjp` backward, returned via a zero `dummy_g` pytree.
- `kfac.py` — relative damping (`damping=0.05`), `s=0.5` or adaptive tempering,
  Adam grafting + 2D-only decoupled weight decay, shared q/k/v `A` factor, and
  eigendecomposition refresh either sharded across all TPU chips
  (`eig_device="device"`, batched trace-normalized fp32 `jnp.linalg.eigh`) or in
  parallel on host CPUs (`scipy.linalg.eigh` fp64).
- `data.py` — streaming GPT-2 BPE (`tiktoken`) → uint16 memmap shards for
  TinyStories / FineWeb-Edu / WikiText-2, with overwrite protection, atomic
  writes, and Rust multi-threaded encoding (~4.8M tok/s on a TPU VM).
- `train.py` — GSPMD data-parallel training loop (same code for 1 CPU or 4–8 TPU
  chips), gradient accumulation with 1-microbatch covariance capture, periodic
  eval + text sampling, rolling checkpoints mirrored to GCS, `--resume`.
- `scripts/tpu_launch.sh` — end-to-end TPU v5e provisioning/setup/train/delete helper.

### Measured Cloud TPU v5e-4 (`v5litepod-4`, Spot ~$1.51/hr) numbers

`gpt124m` (123.59M params, `d_model=768, L=12, H=12, d_ff=3072, seq=1024`, 50,304
BPE vocab) with `kfac_s050` at `batch=32×4×1024` (131k tokens/step):

- steady-state step time **~0.70 s/step (~185k tokens/s)**
- batched sharded fp32 `eigh` refresh of all 120 covariance matrices (incl. 24
  `3072×3072` MLP factors): **~12–13 s every 100 steps (~2× faster than
  host-CPU fp32 / ~7× faster than fp64)** → ~158k tokens/s amortized
- **2.5B tokens ≈ 4.4–4.8 h ≈ $7 Spot** on `v5litepod-4` — the first
  full-scale (124M, multi-billion-token) K-FAC pretraining run in this repo;
  eval loss reached **3.3366 (ppl 28.12)** at only 786M tokens on FineWeb-Edu.

Setup/verify locally (CPU) with:

```bash
.venv/bin/pip install -e '.[dev,jax]'
.venv/bin/python -m pytest -q   # 82 passing
```

Quick TinyStories Tier-0 run on any machine:

```bash
.venv/bin/python -m zgng.jax_fsz.data --dataset tinystories --out_dir data/tinystories
.venv/bin/python -m zgng.jax_fsz.train --preset tiny30m --data_dir data/tinystories \
  --batch_size 32 --grad_accum 4 --seq_len 512 --steps 7500 --optimizer kfac_s050
```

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
