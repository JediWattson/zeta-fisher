"""Larger-scale self-contained optimizer benchmarks for Kronecker Spectral-Zeta.

Benchmarks (5k - 42k parameters, where exact Fisher is infeasible):
  1. ``ill_conditioned_multiclass``: rotated power-law covariance (cond ~ 1e6),
     targets depending on both dominant and weak eigenmodes + 5% label noise.
  2. ``noisy_image_patches``: 16x16 (d=256) 8-class shifted/noisy visual
     patterns + 10% label noise on a ~42k-parameter 3-layer MLP.
  3. ``sequential_4task``: 4 sequential rotated-subspace classification tasks
     measuring average retention and catastrophic forgetting.

Every optimizer gets an equal-effort validation LR sweep on seed 0, followed by
multi-seed evaluation on fresh seeds [1..5] using identical architecture,
identical parameter initialization, and identical minibatch order.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as Fnn

from .benchmarks import uncertainty_stats
from .kfac_spectral_zeta import KFACSpectralZetaOptimizer
from .models import PlainMLP


@dataclass
class ScaledSplit:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    input_dim: int
    output_dim: int


def make_ill_conditioned_multiclass(
    *,
    n_train: int = 2000,
    n_val: int = 500,
    n_test: int = 1000,
    dim: int = 32,
    cond_sqrt: float = 100.0,
    label_noise: float = 0.05,
    seed: int = 0,
) -> ScaledSplit:
    """Rotated power-law covariance (cond = cond_sqrt^2 = 1e4) with solvable multi-scale targets.

    The 8-class target combines three learnable features across the spectrum:
    one in dominant modes (0..3), one in intermediate modes (14..17), and one
    in weak modes (28..31).  Random orthogonal rotation Q couples all input
    coordinates so diagonal preconditioners cannot invert the covariance.
    """
    g = torch.Generator().manual_seed(int(seed) + 505)
    q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=g))
    scales = torch.logspace(math.log10(cond_sqrt ** 0.5), math.log10(cond_sqrt ** -0.5), dim)

    total = n_train + n_val + n_test
    z = torch.randn(total, dim, generator=g)
    x = (z * scales) @ q.T

    mid = dim // 2
    f0 = (z[:, 0] + 0.7 * z[:, 1] - 0.5 * z[:, 2] + 0.4 * z[:, 0] * z[:, 3] > 0).long()
    f1 = (z[:, mid - 2] - 0.8 * z[:, mid - 1] + 0.6 * z[:, mid] + 0.4 * z[:, mid - 2] * z[:, mid + 1] > 0).long()
    f2 = (z[:, dim - 4] + 0.8 * z[:, dim - 3] - 0.7 * z[:, dim - 2] + 0.4 * z[:, dim - 4] * z[:, dim - 1] > 0).long()
    y_clean = f0 + 2 * f1 + 4 * f2

    y = y_clean.clone()
    if label_noise > 0:
        flip_mask = torch.rand(n_train + n_val, generator=g) < label_noise
        random_labels = torch.randint(0, 8, (n_train + n_val,), generator=g)
        y[: n_train + n_val] = torch.where(flip_mask, random_labels, y[: n_train + n_val])

    return ScaledSplit(
        x[:n_train],
        y[:n_train],
        x[n_train : n_train + n_val],
        y[n_train : n_train + n_val],
        x[n_train + n_val :],
        y_clean[n_train + n_val :],
        dim,
        8,
    )


def make_noisy_image_patches(
    *,
    n_train: int = 2400,
    n_val: int = 600,
    n_test: int = 1000,
    size: int = 16,
    label_noise: float = 0.10,
    seed: int = 0,
) -> ScaledSplit:
    """8-class 16x16 synthetic visual patterns with shifts, phase, and noise."""
    g = torch.Generator().manual_seed(int(seed) + 202)
    total = n_train + n_val + n_test
    coords = torch.linspace(-1.0, 1.0, size)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    imgs = torch.empty(total, size * size)
    y_clean = torch.randint(0, 8, (total,), generator=g)

    for idx in range(total):
        cls = int(y_clean[idx].item())
        dx = (torch.rand((), generator=g).item() - 0.5) * 0.5
        dy = (torch.rand((), generator=g).item() - 0.5) * 0.5
        freq = 3.0 + torch.rand((), generator=g).item() * 2.5
        phase = torch.rand((), generator=g).item() * 2.0 * math.pi
        xs = xx - dx
        ys = yy - dy
        r = torch.sqrt(xs.square() + ys.square() + 1e-6)
        if cls == 0:
            pat = torch.sin(freq * xs + phase)
        elif cls == 1:
            pat = torch.sin(freq * ys + phase)
        elif cls == 2:
            pat = torch.sin(freq * (xs + ys) * 0.707 + phase)
        elif cls == 3:
            pat = torch.sin(freq * (xs - ys) * 0.707 + phase)
        elif cls == 4:
            pat = torch.cos(freq * r * 1.4 + phase)
        elif cls == 5:
            pat = torch.sin(freq * xs + phase) * torch.sin(freq * ys + phase)
        elif cls == 6:
            pat = torch.exp(-((xs).square()) / 0.06) + torch.exp(-((ys).square()) / 0.06) - 0.8
        else:
            pat = torch.exp(-(r.square()) / 0.18) - 0.4
        contrast = 0.6 + 0.8 * torch.rand((), generator=g).item()
        noise = torch.randn(size, size, generator=g) * 0.65
        imgs[idx] = (contrast * pat + noise).reshape(-1)

    y = y_clean.clone()
    if label_noise > 0:
        flip = torch.rand(n_train + n_val, generator=g) < label_noise
        rand_y = torch.randint(0, 8, (n_train + n_val,), generator=g)
        y[: n_train + n_val] = torch.where(flip, rand_y, y[: n_train + n_val])

    return ScaledSplit(
        imgs[:n_train],
        y[:n_train],
        imgs[n_train : n_train + n_val],
        y[n_train : n_train + n_val],
        imgs[n_train + n_val :],
        y_clean[n_train + n_val :],
        size * size,
        8,
    )


def make_sequential_4task(
    *,
    n_train: int = 400,
    n_test: int = 200,
    dim: int = 32,
    seed: int = 0,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """4 sequential nonlinear classification tasks on disjoint active blocks + global rotation."""
    g = torch.Generator().manual_seed(int(seed) + 303)
    q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=g))
    block = dim // 4
    tasks = []
    for t in range(4):
        total = n_train + n_test
        z = torch.zeros(total, dim)
        local = torch.randn(total, block, generator=g)
        # Task indicator + task-local features in disjoint subspace block
        z[:, t * block : (t + 1) * block] = local
        z[:, t * block] = z[:, t * block] + 1.5
        x = z @ q.T
        b0 = ((local[:, 0] * local[:, 1]) > 0).long()
        b1 = ((local[:, 2] + local[:, 3]) > 0).long()
        y = b0 + 2 * b1
        tasks.append((x[:n_train], y[:n_train], x[n_train:], y[n_train:]))
    return tasks


def build_scaled_optimizer(
    method: str,
    model: torch.nn.Module,
    *,
    lr: float,
    weight_decay: float = 1e-4,
    damping: float = 1e-2,
    eig_update_freq: int = 5,
    kl_clip: float = 1e-2,
    momentum: float = 0.9,
):
    if method == "sgd_momentum":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    if method == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if method == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if method == "kfac_s100":
        return KFACSpectralZetaOptimizer(
            model,
            lr=lr,
            s=1.0,
            adaptive=False,
            damping=damping,
            ema_decay=0.95,
            eig_update_freq=eig_update_freq,
            kl_clip=kl_clip,
            momentum=momentum,
            weight_decay=weight_decay,
        )
    if method == "kfac_s075":
        return KFACSpectralZetaOptimizer(
            model,
            lr=lr,
            s=0.75,
            adaptive=False,
            damping=damping,
            ema_decay=0.95,
            eig_update_freq=eig_update_freq,
            kl_clip=kl_clip,
            momentum=momentum,
            weight_decay=weight_decay,
        )
    if method == "kfac_s050":
        return KFACSpectralZetaOptimizer(
            model,
            lr=lr,
            s=0.5,
            adaptive=False,
            damping=damping,
            ema_decay=0.95,
            eig_update_freq=eig_update_freq,
            kl_clip=kl_clip,
            momentum=momentum,
            weight_decay=weight_decay,
        )
    if method == "kfac_zeta_adaptive":
        return KFACSpectralZetaOptimizer(
            model,
            lr=lr,
            s=1.0,
            adaptive=True,
            target_log_spread=1.1,
            min_s=0.35,
            max_s=1.0,
            damping=damping,
            ema_decay=0.95,
            eig_update_freq=eig_update_freq,
            kl_clip=kl_clip,
            momentum=momentum,
            weight_decay=weight_decay,
        )
    raise ValueError(f"unknown scaled optimizer method: {method}")


def default_lr_grid(method: str) -> list[float]:
    if method in {"adam", "adamw"}:
        return [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    if method == "sgd_momentum":
        return [3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
    return [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]


def train_scaled_single(
    method: str,
    split: ScaledSplit,
    *,
    hidden_sizes: list[int],
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    damping: float = 1e-2,
    weight_decay: float = 1e-4,
    eig_update_freq: int = 5,
    activation: str = "gelu",
) -> dict[str, Any]:
    torch.manual_seed(int(seed))
    model = PlainMLP(split.input_dim, hidden_sizes, split.output_dim, activation=activation)
    opt = build_scaled_optimizer(
        method,
        model,
        lr=lr,
        weight_decay=weight_decay,
        damping=damping,
        eig_update_freq=eig_update_freq,
    )
    n = split.x_train.shape[0]
    batch_gen = torch.Generator().manual_seed(int(seed) + 777)
    start = time.perf_counter()
    best_val_acc = -1.0
    best_test_at_val = 0.0
    best_test_loss_at_val = float("inf")
    last_kfac_stats: dict[str, float] = {}

    try:
        for _ in range(epochs):
            perm = torch.randperm(n, generator=batch_gen)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                opt.zero_grad(set_to_none=True)
                logits = model(split.x_train[idx])
                loss = Fnn.cross_entropy(logits, split.y_train[idx])
                loss.backward()
                opt.step()
            if isinstance(opt, KFACSpectralZetaOptimizer):
                last_kfac_stats = dict(opt.last_stats)
            with torch.no_grad():
                val_logits = model(split.x_val)
                val_acc = float((val_logits.argmax(dim=-1) == split.y_val).float().mean())
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    t_logits = model(split.x_test)
                    best_test_at_val = float((t_logits.argmax(dim=-1) == split.y_test).float().mean())
                    best_test_loss_at_val = float(Fnn.cross_entropy(t_logits, split.y_test))

        elapsed = time.perf_counter() - start
        with torch.no_grad():
            tr_logits = model(split.x_train)
            va_logits = model(split.x_val)
            te_logits = model(split.x_test)
            result = {
                "method": method,
                "seed": seed,
                "lr": lr,
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "train_accuracy": float((tr_logits.argmax(dim=-1) == split.y_train).float().mean()),
                "val_accuracy": float((va_logits.argmax(dim=-1) == split.y_val).float().mean()),
                "val_loss": float(Fnn.cross_entropy(va_logits, split.y_val)),
                "test_accuracy": float((te_logits.argmax(dim=-1) == split.y_test).float().mean()),
                "test_loss": float(Fnn.cross_entropy(te_logits, split.y_test)),
                "best_val_accuracy": best_val_acc,
                "test_acc_at_best_val": best_test_at_val,
                "test_loss_at_best_val": best_test_loss_at_val,
                "total_seconds": elapsed,
                "seconds_per_epoch": elapsed / max(epochs, 1),
                "kfac_stats": last_kfac_stats,
            }
    finally:
        if isinstance(opt, KFACSpectralZetaOptimizer):
            opt.close()
    return result


def run_scaled_benchmark(
    task: str,
    output_dir: str | Path,
    *,
    methods: list[str] | None = None,
    seeds: list[int] | None = None,
    epochs: int = 40,
    tune_epochs: int = 30,
    batch_size: int = 128,
    damping: float = 1e-4,
    weight_decay: float = 1e-2,
) -> dict[str, Any]:
    methods = methods or [
        "sgd_momentum",
        "adam",
        "adamw",
        "kfac_s100",
        "kfac_s075",
        "kfac_s050",
        "kfac_zeta_adaptive",
    ]
    seeds = seeds or [1, 2, 3, 4, 5]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if task == "ill_conditioned_multiclass":
        make_fn = make_ill_conditioned_multiclass
        hidden_sizes = [128, 64]
    elif task == "noisy_image_patches":
        make_fn = make_noisy_image_patches
        hidden_sizes = [128, 64]
    else:
        raise ValueError(f"unknown scaled task: {task}")

    # Step 1: Equal-effort validation LR selection on seed 0
    tune_split = make_fn(seed=0)
    best_lrs: dict[str, float] = {}
    tuning_log: dict[str, list[dict[str, Any]]] = {}
    for method in methods:
        trials = []
        for lr in default_lr_grid(method):
            res = train_scaled_single(
                method,
                tune_split,
                hidden_sizes=hidden_sizes,
                epochs=tune_epochs,
                batch_size=batch_size,
                lr=lr,
                seed=0,
                damping=damping,
                weight_decay=weight_decay,
            )
            trials.append(res)
        best = max(trials, key=lambda r: (r["best_val_accuracy"], -r["val_loss"]))
        best_lrs[method] = best["lr"]
        tuning_log[method] = trials
        print(f"[kfac:tune] task={task} method={method:20s} best_lr={best['lr']:g} val_acc={best['best_val_accuracy']:.3f}", flush=True)

    # Step 2: Multi-seed evaluation on fresh seeds [1..5]
    runs: list[dict[str, Any]] = []
    for seed in seeds:
        split = make_fn(seed=seed)
        for method in methods:
            res = train_scaled_single(
                method,
                split,
                hidden_sizes=hidden_sizes,
                epochs=epochs,
                batch_size=batch_size,
                lr=best_lrs[method],
                seed=seed,
                damping=damping,
                weight_decay=weight_decay,
            )
            runs.append(res)
            print(
                f"[kfac:eval] task={task} seed={seed} method={method:20s} "
                f"test_acc={res['test_accuracy']:.3f} best_val_test={res['test_acc_at_best_val']:.3f} "
                f"test_loss={res['test_loss']:.3f} time={res['total_seconds']:.2f}s",
                flush=True,
            )

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in runs:
        grouped.setdefault(row["method"], []).append(row)

    summary: dict[str, Any] = {}
    for method, rows in grouped.items():
        entry: dict[str, Any] = {
            "num_seeds": len(rows),
            "tuned_lr": best_lrs[method],
            "parameter_count": rows[0]["parameter_count"],
        }
        for key in [
            "test_accuracy",
            "test_loss",
            "test_acc_at_best_val",
            "test_loss_at_best_val",
            "train_accuracy",
            "seconds_per_epoch",
        ]:
            mean, std, ci95 = uncertainty_stats([r[key] for r in rows])
            entry[f"{key}_mean"] = mean
            entry[f"{key}_std"] = std
            entry[f"{key}_ci95"] = ci95
        s_vals = [r["kfac_stats"].get("kfac_s_mean") for r in rows if r["kfac_stats"]]
        s_vals = [x for x in s_vals if x is not None]
        if s_vals:
            entry["final_kfac_s_mean"] = statistics.mean(s_vals)
        summary[method] = entry

    aggregate = {"task": task, "hidden_sizes": hidden_sizes, "epochs": epochs, "best_lrs": best_lrs, "summary": summary, "runs": runs}
    (out / "summary.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    return aggregate


def run_sequential_4task_benchmark(
    output_dir: str | Path,
    *,
    methods: list[str] | None = None,
    seeds: list[int] | None = None,
    epochs_per_task: int = 30,
    batch_size: int = 64,
) -> dict[str, Any]:
    methods = methods or [
        "sgd_momentum",
        "adam",
        "adamw",
        "kfac_s100",
        "kfac_s075",
        "kfac_s050",
        "kfac_zeta_adaptive",
    ]
    seeds = seeds or [1, 2, 3, 4, 5]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    hidden_sizes = [128, 64]

    # Tune LR on single-task validation (task 0 of seed 0) so each optimizer starts cleanly
    tune_tasks = make_sequential_4task(seed=0)
    x0_tr, y0_tr, x0_te, y0_te = tune_tasks[0]
    best_lrs: dict[str, float] = {}
    for method in methods:
        best_acc, best_loss, best_lr = -1.0, float("inf"), default_lr_grid(method)[0]
        for lr in default_lr_grid(method):
            torch.manual_seed(0)
            model = PlainMLP(x0_tr.shape[1], hidden_sizes, 4, activation="gelu")
            opt = build_scaled_optimizer(method, model, lr=lr, damping=1e-4, weight_decay=1e-3, eig_update_freq=5)
            gen = torch.Generator().manual_seed(777)
            try:
                for _ in range(20):
                    perm = torch.randperm(x0_tr.shape[0], generator=gen)
                    for i in range(0, x0_tr.shape[0], batch_size):
                        idx = perm[i : i + batch_size]
                        opt.zero_grad(set_to_none=True)
                        Fnn.cross_entropy(model(x0_tr[idx]), y0_tr[idx]).backward()
                        opt.step()
                with torch.no_grad():
                    lg = model(x0_te)
                    acc = float((lg.argmax(dim=-1) == y0_te).float().mean())
                    ls = float(Fnn.cross_entropy(lg, y0_te))
                if (acc, -ls) > (best_acc, -best_loss):
                    best_acc, best_loss, best_lr = acc, ls, lr
            finally:
                if isinstance(opt, KFACSpectralZetaOptimizer):
                    opt.close()
        best_lrs[method] = best_lr
        print(f"[kfac:seq4:tune] method={method:20s} best_lr={best_lr:g} task0_acc={best_acc:.3f}", flush=True)

    runs: list[dict[str, Any]] = []
    for seed in seeds:
        tasks = make_sequential_4task(seed=seed)
        for method in methods:
            torch.manual_seed(seed)
            model = PlainMLP(tasks[0][0].shape[1], hidden_sizes, 4, activation="gelu")
            opt = build_scaled_optimizer(method, model, lr=best_lrs[method], damping=1e-4, weight_decay=1e-3, eig_update_freq=5)
            gen = torch.Generator().manual_seed(seed + 888)
            acc_matrix = []
            try:
                for t_idx, (x_tr, y_tr, _, _) in enumerate(tasks):
                    for _ in range(epochs_per_task):
                        perm = torch.randperm(x_tr.shape[0], generator=gen)
                        for i in range(0, x_tr.shape[0], batch_size):
                            idx = perm[i : i + batch_size]
                            opt.zero_grad(set_to_none=True)
                            Fnn.cross_entropy(model(x_tr[idx]), y_tr[idx]).backward()
                            opt.step()
                    row_acc = []
                    with torch.no_grad():
                        for _, _, x_te, y_te in tasks:
                            row_acc.append(float((model(x_te).argmax(dim=-1) == y_te).float().mean()))
                    acc_matrix.append(row_acc)
                final_accs = acc_matrix[-1]
                avg_final = statistics.mean(final_accs)
                forgetting = statistics.mean(acc_matrix[t][t] - final_accs[t] for t in range(3))
                runs.append(
                    {
                        "method": method,
                        "seed": seed,
                        "lr": best_lrs[method],
                        "avg_final_accuracy": avg_final,
                        "forgetting": forgetting,
                        "final_task_accuracies": final_accs,
                    }
                )
                print(
                    f"[kfac:seq4] seed={seed} method={method:20s} avg_final={avg_final:.3f} forgetting={forgetting:.3f}",
                    flush=True,
                )
            finally:
                if isinstance(opt, KFACSpectralZetaOptimizer):
                    opt.close()

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in runs:
        grouped.setdefault(row["method"], []).append(row)
    summary: dict[str, Any] = {}
    for method, rows in grouped.items():
        entry: dict[str, Any] = {"num_seeds": len(rows), "tuned_lr": best_lrs[method]}
        for key in ["avg_final_accuracy", "forgetting"]:
            mean, std, ci95 = uncertainty_stats([r[key] for r in rows])
            entry[f"{key}_mean"] = mean
            entry[f"{key}_std"] = std
            entry[f"{key}_ci95"] = ci95
        summary[method] = entry
    aggregate = {"task": "sequential_4task", "best_lrs": best_lrs, "summary": summary, "runs": runs}
    (out / "summary.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description="Run larger-scale Kronecker Spectral-Zeta benchmarks")
    parser.add_argument(
        "--task",
        required=True,
        choices=["ill_conditioned_multiclass", "noisy_image_patches", "sequential_4task"],
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=35)
    args = parser.parse_args()
    if args.task == "sequential_4task":
        run_sequential_4task_benchmark(args.output, epochs_per_task=args.epochs)
    else:
        run_scaled_benchmark(args.task, args.output, epochs=args.epochs)


if __name__ == "__main__":
    main()
