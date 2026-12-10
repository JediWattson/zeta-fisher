# Project verification commands

This repository uses a `src/` Python layout.

```bash
.venv/bin/python -m pytest
.venv/bin/python -m zgng.benchmarks --config configs/xor_smoke.json --output results/xor_smoke
.venv/bin/python scripts/build_dashboard.py results/xor_smoke results/xor_smoke/dashboard.html
.venv/bin/python -m pytest tests/test_mlx_diffusion.py -q
.venv/bin/python -m pytest tests/test_mlx_dllm.py -q
```

If dependencies are not installed, use Python 3.12 and install the project in editable mode:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev,mlx]'  # mlx extra = Apple Silicon only; torch-only machines can use .[dev]
```

Benchmark outputs are intentionally written under `results/` and are gitignored except for `.gitkeep`.

## MLX port notes (src/zgng/mlx_fsz/)

- `mlx` + `datasets` are installed in `.venv` (MLX 0.32.5). WikiText-2 byte-level cache lives at `~/.cache/zgng/wikitext2/`.
- `mx.vmap(mx.grad(...))` works for exact per-example gradients — the basis of the MLX head-Fisher implementation.
- `mx.custom_function(...).vjp` is the correct way to capture exact intermediate linear-output cotangents; replacing all linear outputs with injection leaves is not valid because downstream injections sever autodiff paths.
- MLX `AdamW` defaults to `bias_correction=False` and decays 1D params (LayerNorm/bias); `train.py` uses `_AdamW2D` (`bias_correction=True`, weight decay on `ndim >= 2` only) to match standard transformer AdamW and `apply_directions`.
- MLX GPU fp32 matmuls can have ~1e-3 relative error for covariance-sized reductions; K-FAC defaults to `cov_device="cpu"` at small scale and supports `cov_device="gpu"` (keeping covariance EMAs GPU-resident until `refresh_eigensystems()`, outcome-neutral in benchmarks) for width scaling.
- With Adam grafting, fixed absolute K-FAC damping severely over-damps upper transformer layers whose `G` mean eigenvalue is `1e-7..1e-4`; `KFACZetaMLX` defaults to `damping_mode="relative", damping=0.05` and precomputes GPU `P_a, P_g` matrices on each eigensystem refresh.
- MLX `clip_grad_norm` returns a `(grads, norm)` tuple, unlike PyTorch.
- `tree_flatten`/`tree_map` live in `mlx.utils`, not `mlx.core`.
- numpy matmul/eigh on macOS Accelerate spuriously raises divide-by-zero/overflow FP warnings even for finite inputs (results verified bit-exact); kfac.py suppresses them locally with `np.errstate` + explicit isfinite checks.
- Memory measurement: `mx.get_peak_memory()` (`mx.metal.*` deprecated).
- 227.8M-param model trains fp32 AdamW on this M5/16GB at peak 5.5 GB, ~0.8 s/step (batch 4x256).
- Optimizer comparison benchmark: `.venv/bin/python -m zgng.mlx_fsz.bench --mode all --steps 1500 --seeds 2` (logs to `results/mlx_fsz_bench.log`).
- 25.7M scaling benchmark (requires width-scaled `--lr 1e-3`; `--lr 3e-3` collapses 25.7M AdamW to bigram entropy): `.venv/bin/python -m zgng.mlx_fsz.bench --mode opt --steps 1500 --seeds 2 --d_model 512 --n_layers 8 --d_ff 2048 --lr 1e-3 --eig_freq 100 --cov_freq 1 --cov_device gpu --optimizers adamw,input_white_s100,kfac_s050,kfac_adaptive --out_json scale25m_byte.json`.
- Byte-level masked-diffusion LM benchmark: `.venv/bin/python -m zgng.mlx_fsz.dllm_bench --steps 1000 --seeds 3 --eval_split valid --optimizers kfac_s050 --lr 4e-3`.
- Fast K-FAC refresh (`KFACZetaMLX(..., cov_device="gpu", inv_mode="auto")`): fuses GPU covariance EMAs + parameter updates into a single `mx.eval()` per step and uses CPU `mx.linalg.cholesky_inv` (`s=1.0`) or 12-step GPU coupled Newton-Schulz (`s=0.5`) on unit-trace-normalized damped factors. Keep `_input_covariance` as a single `[X, 1]^T [X, 1]` Gram matmul: splitting `X^T X` (Metal GEMM) and `mean(X)` (Metal reduction) mixes fp32 rounding paths and can yield ~`-7e-4` negative Schur-complement eigenvalues.
