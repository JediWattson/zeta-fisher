"""Controlled AdamW vs K-FAC comparison on tiny MNIST diffusion training.

Usage:
    .venv/bin/python -m zgng.mlx_fsz.diffusion_bench --steps 1000 --seeds 2
"""

import argparse
import json
import os

import mlx.core as mx

from .diffusion import (DiffusionTransformerMLX, evaluate_diffusion_binned,
                        load_mnist, make_ddpm_schedule, train_diffusion)
from .kfac import KFACZetaMLX

OUT = "results/mlx_fsz_diffusion"


def make_model(seed=0, image_size=28, patch_size=4, d_model=128, n_heads=4,
               n_layers=4, d_ff=512, num_timesteps=1000):
    mx.random.seed(seed)
    return DiffusionTransformerMLX(image_size=image_size, patch_size=patch_size,
                                   d_model=d_model, n_heads=n_heads,
                                   n_layers=n_layers, d_ff=d_ff,
                                   num_timesteps=num_timesteps)


def run_optimizer_comparison(cfg):
    data = load_mnist()
    rows = []
    optimizers = cfg.optimizers.split(",") if cfg.optimizers else (
        "adamw", "input_white_s100", "kfac_s050", "kfac_s100", "kfac_adaptive")
    for seed in range(cfg.seeds):
        for opt in optimizers:
            model = make_model(seed=seed, patch_size=cfg.patch_size,
                               d_model=cfg.d_model, n_heads=cfg.n_heads,
                               n_layers=cfg.n_layers, d_ff=cfg.d_ff,
                               num_timesteps=cfg.num_timesteps)
            kw = dict(steps=cfg.steps, batch_size=cfg.batch_size, lr=cfg.lr,
                      weight_decay=cfg.weight_decay, warmup=cfg.warmup,
                      log_every=max(cfg.steps // 5, 1),
                      eval_images_u8=data["test_images"], eval_every=cfg.steps,
                      eval_examples=cfg.eval_examples,
                      num_timesteps=cfg.num_timesteps)
            if opt == "adamw":
                hist = train_diffusion(model, data["train_images"],
                                       optimizer_name="adamw", seed=seed, **kw)
                s_mean = None
            else:
                input_only = opt == "input_white_s100"
                sval = 1.0 if opt in ("input_white_s100", "kfac_s100") else 0.5
                kfac = KFACZetaMLX(model, adaptive=(opt == "kfac_adaptive"),
                                   s=sval, eig_freq=cfg.eig_freq,
                                   cov_freq=cfg.cov_freq,
                                   cov_device=cfg.cov_device,
                                   input_only=input_only)
                hist = train_diffusion(model, data["train_images"],
                                       optimizer_name="kfac_zeta", kfac=kfac,
                                       seed=seed, **kw)
                s_mean = kfac.last_stats.get("s_mean")
            eval_bins = evaluate_diffusion_binned(
                model, data["test_images"], make_ddpm_schedule(cfg.num_timesteps),
                n_examples=cfg.eval_examples)
            rows.append({
                "seed": seed, "optimizer": opt,
                "final_train_mse": hist["loss"][-1],
                "final_eval_mse": hist["eval_mse"][-1],
                "eval_mse_bins": eval_bins,
                "sec_per_step": hist["sec_per_step"],
                "wall_time": hist["sec_per_step"] * cfg.steps,
                "params": model.count_params(),
                "s_mean": s_mean,
            })
            print(f"[seed {seed}] {opt}: eval mse {rows[-1]['final_eval_mse']:.5f} "
                  f"({rows[-1]['sec_per_step']:.3f}s/step)", flush=True)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, cfg.out_json)
    with open(path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"wrote {path}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--patch_size", type=int, default=4)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--num_timesteps", type=int, default=1000)
    ap.add_argument("--eval_examples", type=int, default=256)
    ap.add_argument("--eig_freq", type=int, default=25)
    ap.add_argument("--cov_freq", type=int, default=1)
    ap.add_argument("--cov_device", type=str, default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--out_json", type=str, default="optimizer_comparison.json")
    ap.add_argument("--optimizers", type=str, default=None,
                    help="comma-separated subset of "
                         "adamw,input_white_s100,kfac_s050,kfac_s100,kfac_adaptive")
    cfg = ap.parse_args()
    run_optimizer_comparison(cfg)


if __name__ == "__main__":
    main()
