"""Benchmark harness: AdamW vs K-FAC spectral-zeta + post-training iterative
Schur head pruning on byte-level WikiText-2 with MLX transformers.

Usage:
    .venv/bin/python -m zgng.mlx_fsz.bench --mode all --steps 1500 --seeds 2
"""

import argparse
import json
import os
import time

import mlx.core as mx
import numpy as np

from .data import load_wikitext2, sequential_batches
from .fisher import (compute_joint_head_fisher, iterative_schur_pruning,
                     greedy_schur_pruning, kl_offdiag_ratio)
from .kfac import KFACZetaMLX
from .model import FSZTransformerMLX
from .train import train_lm, evaluate_quick

OUT = "results/mlx_fsz"


def make_model(vocab=256, d_model=256, n_heads=8, n_layers=6, d_ff=1024,
               gate_mode=None, seed=0):
    mx.random.seed(seed)
    return FSZTransformerMLX(vocab_size=vocab, d_model=d_model, n_heads=n_heads,
                             n_layers=n_layers, d_ff=d_ff, gate_mode=gate_mode)


def calibration_batch(data, n_batches=4, batch_size=8, seq_len=128):
    xs = []
    for i, (xb, yb) in enumerate(sequential_batches(data, batch_size, seq_len)):
        xs.append(np.array(xb))
        if i + 1 >= n_batches:
            break
    return mx.array(np.concatenate(xs, 0))


def run_optimizer_comparison(cfg):
    data = load_wikitext2()
    rows = []
    optimizers = cfg.optimizers.split(",") if cfg.optimizers else (
        "adamw", "input_white_s100", "kfac_s050", "kfac_s100", "kfac_adaptive")
    for seed in range(cfg.seeds):
        for opt in optimizers:
            model = make_model(d_model=cfg.d_model, n_heads=cfg.n_heads,
                               n_layers=cfg.n_layers, d_ff=cfg.d_ff, seed=seed)
            kw = dict(steps=cfg.steps, batch_size=cfg.batch_size,
                      seq_len=cfg.seq_len, lr=cfg.lr, warmup=100,
                      log_every=max(cfg.steps // 5, 100), eval_data=data["valid"],
                      eval_every=cfg.steps)
            if opt == "adamw":
                hist = train_lm(model, data["train"], optimizer_name="adamw",
                                seed=seed, **kw)
            else:
                input_only = opt == "input_white_s100"
                sval = 1.0 if opt in ("input_white_s100", "kfac_s100") else 0.5
                kfac = KFACZetaMLX(model, adaptive=(opt == "kfac_adaptive"),
                                   s=sval, eig_freq=cfg.eig_freq,
                                   cov_freq=cfg.cov_freq,
                                   cov_device=cfg.cov_device,
                                   input_only=input_only)
                hist = train_lm(model, data["train"],
                                optimizer_name="kfac_zeta", kfac=kfac,
                                seed=seed, **kw)
            rows.append({
                "seed": seed, "optimizer": opt,
                "final_train_loss": hist["loss"][-1],
                "final_eval_loss": hist["eval_loss"][-1],
                "eval_ppl": float(np.exp(min(hist["eval_loss"][-1], 20))),
                "sec_per_step": hist["sec_per_step"],
                "s_mean": kfac.last_stats.get("s_mean") if opt != "adamw" else None,
            })
            print(f"[seed {seed}] {opt}: eval {rows[-1]['final_eval_loss']:.4f} "
                  f"ppl {rows[-1]['eval_ppl']:.2f} ({rows[-1]['sec_per_step']:.3f}s/step)",
                  flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, cfg.out_json), "w") as f:
        json.dump(rows, f, indent=2)
    return rows


def run_pruning_benchmark(cfg):
    """Train one model, then compare post-training pruning strategies."""
    data = load_wikitext2()
    model = make_model(d_model=cfg.d_model, n_heads=cfg.n_heads,
                       n_layers=cfg.n_layers, d_ff=cfg.d_ff, seed=0)
    hist = train_lm(model, data["train"], steps=cfg.steps,
                    batch_size=cfg.batch_size, seq_len=cfg.seq_len, lr=cfg.lr,
                    warmup=100, log_every=max(cfg.steps // 4, 1),
                    eval_data=data["valid"], eval_every=cfg.steps, seed=0)
    x_cal = calibration_batch(data["train"], batch_size=cfg.batch_size // 2,
                              seq_len=cfg.seq_len)
    L, H = model.n_layers, model.n_heads
    total = L * H
    print(f"total heads: {total}")

    t0 = time.time()
    F_kl = compute_joint_head_fisher(model, x_cal, mc_samples=2,
                                     batch_size=cfg.batch_size // 2)
    print(f"KL fisher: {time.time()-t0:.1f}s  offdiag ratio "
          f"{kl_offdiag_ratio(F_kl):.4f}")

    diag_order = np.argsort(np.diag(F_kl)).tolist()
    rng = np.random.default_rng(0)
    rand_orders = [rng.permutation(total).tolist() for _ in range(3)]
    fractions = [0.0, 0.25, 0.5, 0.625, 0.75]
    results = {"offdiag_ratio": kl_offdiag_ratio(F_kl), "rows": []}
    for frac in fractions:
        k = int(round(frac * total))
        row = {"frac": frac, "k": k}
        # random (mean of 3)
        losses = []
        for ro in rand_orders:
            sc = np.ones(total)
            sc[ro[:k]] = 0.0
            losses.append(evaluate_quick(model, data["valid"], cfg.seq_len,
                                         scales=sc))
        row["random"] = float(np.mean(losses))
        # diag fisher
        sc = np.ones(total)
        sc[diag_order[:k]] = 0.0
        row["kl_diag"] = evaluate_quick(model, data["valid"], cfg.seq_len,
                                        scales=sc)
        # one-shot schur
        sc1, _ = greedy_schur_pruning(F_kl, k)
        row["schur_oneshot"] = evaluate_quick(model, data["valid"], cfg.seq_len,
                                              scales=sc1)
        # iterative schur
        sc2, order = iterative_schur_pruning(model, x_cal, k, refresh_every=2,
                                             mc_samples=2,
                                             batch_size=cfg.batch_size // 2)
        row["schur_iter2"] = evaluate_quick(model, data["valid"], cfg.seq_len,
                                            scales=sc2)
        results["rows"].append(row)
        print(f"frac {frac:.3f} (k={k}): random {row['random']:.4f} | "
              f"kl_diag {row['kl_diag']:.4f} | oneshot {row['schur_oneshot']:.4f} | "
              f"iter2 {row['schur_iter2']:.4f}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "pruning_benchmark.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["opt", "prune", "all"])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--n_layers", type=int, default=6)
    ap.add_argument("--d_ff", type=int, default=1024)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eig_freq", type=int, default=25)
    ap.add_argument("--cov_freq", type=int, default=1)
    ap.add_argument("--cov_device", type=str, default="cpu",
                    choices=["cpu", "gpu"])
    ap.add_argument("--out_json", type=str, default="optimizer_comparison.json")
    ap.add_argument("--optimizers", type=str, default=None,
                    help="comma-separated subset of "
                         "adamw,input_white_s100,kfac_s050,kfac_s100,kfac_adaptive")
    cfg = ap.parse_args()
    if cfg.mode in ("opt", "all"):
        run_optimizer_comparison(cfg)
    if cfg.mode in ("prune", "all"):
        run_pruning_benchmark(cfg)


if __name__ == "__main__":
    main()
