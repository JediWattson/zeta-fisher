"""Reproducible multi-seed benchmark harness for the Fisher Spectral-Zeta Gated Transformer.

Evaluates all 6 required configurations (plus Mode B collective spectral gating):
  1. standard
  2. learned_gate
  3. fisher_diag
  4. fisher_spectral         (fixed s=1.0, Mode A)
  5. spectral_zeta_mode_a    (learnable s & tau, Mode A)
  6. spectral_zeta_mode_b    (learnable s & tau, Mode B collective)
  7. spectral_zeta_beurling  (Mode A + Beurling prime-inspired spectral regularizer)

Measures training/val/test loss, accuracy/perplexity, convergence speed, head
redundancy, effective spectral rank, gate entropy, gradient norm stability,
attention-head ablation importance & gate-importance correlation, sparse
inference executed-head savings, and computational/memory overhead.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as Fnn

from ..benchmarks import uncertainty_stats
from ..manifold_analysis import pearson_correlation
from .datasets import FSZDatasetSplit, make_redundant_independent_dataset, make_tiny_lm_dataset
from .model import FSZTransformer, FSZTransformerConfig


ALL_CONFIG_NAMES = [
    "standard",
    "learned_gate",
    "fisher_diag",
    "fisher_spectral",
    "spectral_zeta_mode_a",
    "spectral_zeta_mode_b",
    "spectral_zeta_beurling",
]


def make_fsz_config(name: str, split: FSZDatasetSplit, *, d_model: int = 64, n_heads: int = 8, n_layers: int = 2, d_ff: int = 128) -> FSZTransformerConfig:
    base = dict(
        vocab_size=split.vocab_size,
        num_classes=split.num_classes,
        max_seq_len=split.seq_len,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        causal=True,
        dropout=0.0,
        task_mode=split.task_mode,
        filter_mode="high_curvature",
        init_s=1.0,
        init_tau=0.05,
        fisher_eps=1e-4,
        fisher_ema_decay=0.95,
        min_gate=0.05,
        residual_bypass=0.05,
        use_token_routing=True,
        num_beurling_generators=4,
        beurling_reg_weight=0.01,
    )
    if name == "standard":
        base["gate_type"] = "none"
    elif name == "standard_drop01":
        base["gate_type"] = "none"
        base["dropout"] = 0.1
    elif name == "standard_drop02":
        base["gate_type"] = "none"
        base["dropout"] = 0.2
    elif name == "learned_gate":
        base["gate_type"] = "learned_gate"
    elif name == "learned_gate_drop01":
        base["gate_type"] = "learned_gate"
        base["dropout"] = 0.1
    elif name == "fisher_diag":
        base["gate_type"] = "fisher_diag"
    elif name == "fisher_spectral":
        base["gate_type"] = "fisher_spectral"
        base["gating_mode"] = "mode_a"
        base["learnable_s"] = False
    elif name == "fisher_spectral_norm":
        base["gate_type"] = "fisher_spectral"
        base["gating_mode"] = "mode_a"
        base["learnable_s"] = False
        base["normalize_spectrum"] = True
        base["init_tau"] = 1.0
    elif name == "fisher_spectral_norm_drop01":
        base["gate_type"] = "fisher_spectral"
        base["gating_mode"] = "mode_a"
        base["learnable_s"] = False
        base["normalize_spectrum"] = True
        base["init_tau"] = 1.0
        base["dropout"] = 0.1
    elif name == "spectral_zeta_mode_a":
        base["gate_type"] = "spectral_zeta"
        base["gating_mode"] = "mode_a"
    elif name == "spectral_zeta_norm_hi":
        base["gate_type"] = "spectral_zeta"
        base["gating_mode"] = "mode_a"
        base["filter_mode"] = "high_curvature"
        base["normalize_spectrum"] = True
        base["init_tau"] = 1.0
    elif name == "spectral_zeta_norm_lo":
        base["gate_type"] = "spectral_zeta"
        base["gating_mode"] = "mode_a"
        base["filter_mode"] = "low_curvature"
        base["normalize_spectrum"] = True
        base["init_tau"] = 1.0
    elif name == "spectral_zeta_mode_b":
        base["gate_type"] = "spectral_zeta"
        base["gating_mode"] = "mode_b"
    elif name == "spectral_zeta_beurling":
        base["gate_type"] = "spectral_zeta_beurling"
        base["gating_mode"] = "mode_a"
    else:
        raise ValueError(f"unknown FSZ config name: {name}")
    return FSZTransformerConfig(**base)


def _compute_loss_and_acc(model: FSZTransformer, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, float]:
    logits = model(x)
    if model.config.task_mode == "lm":
        loss = Fnn.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        acc = float((logits.argmax(dim=-1) == y).float().mean().item())
    else:
        loss = Fnn.cross_entropy(logits, y)
        acc = float((logits.argmax(dim=-1) == y).float().mean().item())
    return loss, acc


@torch.no_grad()
def evaluate_split(model: FSZTransformer, x: torch.Tensor, y: torch.Tensor, *, batch_size: int = 256) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    total_n = 0
    for i in range(0, x.shape[0], batch_size):
        xb = x[i : i + batch_size]
        yb = y[i : i + batch_size]
        loss, acc = _compute_loss_and_acc(model, xb, yb)
        bs = xb.shape[0]
        total_loss += float(loss.item()) * bs
        total_acc += acc * bs
        total_n += bs
    avg_loss = total_loss / max(total_n, 1)
    avg_acc = total_acc / max(total_n, 1)
    return {
        "loss": avg_loss,
        "accuracy": avg_acc,
        "perplexity": float(math.exp(min(avg_loss, 20.0))),
    }


@torch.no_grad()
def attention_head_ablation_analysis(
    model: FSZTransformer,
    x: torch.Tensor,
    y: torch.Tensor,
) -> dict[str, Any]:
    """Zero out each attention head individually and measure loss increase delta_L.

    Correlates gate strength per head with ablation-measured importance
    ``delta_L = L_ablated - L_base``.
    """
    model.eval()
    model.set_sparse_inference_threshold(0.0)
    base = evaluate_split(model, x, y)
    diag = model.diagnostics()

    per_layer_deltas: list[list[float]] = []
    all_gates: list[float] = []
    all_deltas: list[float] = []
    all_fisher_diag: list[float] = []

    for l_idx, block in enumerate(model.blocks):
        layer_deltas = []
        gate_vec = diag["layers"][l_idx]["gate_per_head"]
        f_mat = diag["layers"][l_idx]["fisher_matrix"]
        for h_idx in range(block.attn.n_heads):
            block.attn._ablate_head = h_idx
            ablated = evaluate_split(model, x, y)
            delta_loss = ablated["loss"] - base["loss"]
            layer_deltas.append(delta_loss)
            all_gates.append(float(gate_vec[h_idx]))
            all_deltas.append(float(delta_loss))
            all_fisher_diag.append(float(f_mat[h_idx][h_idx]))
        block.attn._ablate_head = None
        per_layer_deltas.append(layer_deltas)

    g_t = torch.tensor(all_gates, dtype=torch.float64)
    d_t = torch.tensor(all_deltas, dtype=torch.float64)
    f_t = torch.tensor(all_fisher_diag, dtype=torch.float64)

    return {
        "base_loss": base["loss"],
        "base_accuracy": base["accuracy"],
        "per_layer_ablation_loss_delta": per_layer_deltas,
        "mean_ablation_loss_delta": float(d_t.mean().item()),
        "max_ablation_loss_delta": float(d_t.max().item()),
        "gate_vs_ablation_corr": float(pearson_correlation(g_t, d_t).item()),
        "fisher_diag_vs_ablation_corr": float(pearson_correlation(f_t, d_t).item()),
        "all_gates": all_gates,
        "all_ablation_deltas": all_deltas,
    }


@torch.no_grad()
def ranked_head_pruning_curve(
    model: FSZTransformer,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    pruned_fractions: tuple[float, ...] = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75),
    num_random_trials: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    """Zero-shot hard head-skipping curve comparing gate-ranked, Fisher-ranked, and random pruning."""
    model.eval()
    model.set_sparse_inference_threshold(0.0)
    base = evaluate_split(model, x, y)
    diag = model.diagnostics()

    all_pairs: list[tuple[int, int]] = []
    gate_scores: list[float] = []
    fisher_scores: list[float] = []
    for l_idx, block in enumerate(model.blocks):
        gvec = diag["layers"][l_idx]["gate_per_head"]
        fmat = diag["layers"][l_idx]["fisher_matrix"]
        for h_idx in range(block.attn.n_heads):
            all_pairs.append((l_idx, h_idx))
            gate_scores.append(float(gvec[h_idx]))
            fisher_scores.append(float(fmat[h_idx][h_idx]))

    total_heads = len(all_pairs)
    gate_order = sorted(range(total_heads), key=lambda idx: gate_scores[idx])
    fisher_order = sorted(range(total_heads), key=lambda idx: fisher_scores[idx])

    def _eval_order(order: list[int], k: int) -> dict[str, float]:
        if k == 0:
            return base
        for blk in model.blocks:
            blk.attn._ablate_heads.clear()
        for idx in order[:k]:
            l_i, h_i = all_pairs[idx]
            model.blocks[l_i].attn._ablate_heads.add(h_i)
        res = evaluate_split(model, x, y)
        for blk in model.blocks:
            blk.attn._ablate_heads.clear()
        return res

    gen = torch.Generator().manual_seed(int(seed) + 7777)
    rand_orders = [torch.randperm(total_heads, generator=gen).tolist() for _ in range(num_random_trials)]

    ks = [int(round(frac * total_heads)) for frac in pruned_fractions]
    gate_losses, gate_accs = [], []
    fisher_losses, fisher_accs = [], []
    rand_losses, rand_accs = [], []

    for k in ks:
        rg = _eval_order(gate_order, k)
        rf = _eval_order(fisher_order, k)
        gate_losses.append(rg["loss"])
        gate_accs.append(rg["accuracy"])
        fisher_losses.append(rf["loss"])
        fisher_accs.append(rf["accuracy"])
        rr = [_eval_order(ro, k) for ro in rand_orders]
        rand_losses.append(statistics.mean(r["loss"] for r in rr))
        rand_accs.append(statistics.mean(r["accuracy"] for r in rr))

    return {
        "pruned_fractions": list(pruned_fractions),
        "pruned_counts": ks,
        "base_loss": base["loss"],
        "base_accuracy": base["accuracy"],
        "gate_ranked_loss": gate_losses,
        "gate_ranked_acc": gate_accs,
        "fisher_ranked_loss": fisher_losses,
        "fisher_ranked_acc": fisher_accs,
        "random_ranked_loss": rand_losses,
        "random_ranked_acc": rand_accs,
    }


def train_fsz_single(
    config_name: str,
    split: FSZDatasetSplit,
    *,
    seed: int,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    eval_every: int = 5,
    sparse_threshold: float = 0.25,
) -> dict[str, Any]:
    torch.manual_seed(int(seed))
    cfg = make_fsz_config(config_name, split)
    model = FSZTransformer(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    n = split.x_train.shape[0]
    gen = torch.Generator().manual_seed(int(seed) + 5555)
    start = time.perf_counter()

    history: list[dict[str, Any]] = []
    grad_norms: list[float] = []
    best_val_loss = float("inf")
    best_val_acc = -1.0
    epochs_to_target = None
    target_acc = 0.90 if split.task_mode == "classify" else 0.45

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss, _ = _compute_loss_and_acc(model, split.x_train[idx], split.y_train[idx])
            aux_loss, _ = model.auxiliary_loss()
            total_loss = loss + aux_loss
            total_loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            grad_norms.append(gnorm)
            optimizer.step()

        if epoch % eval_every == 0 or epoch == 1 or epoch == epochs:
            tr = evaluate_split(model, split.x_train[: min(n, 512)], split.y_train[: min(n, 512)])
            va = evaluate_split(model, split.x_val, split.y_val)
            diag = model.diagnostics()
            best_val_loss = min(best_val_loss, va["loss"])
            best_val_acc = max(best_val_acc, va["accuracy"])
            if va["accuracy"] >= target_acc and epochs_to_target is None:
                epochs_to_target = epoch
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": tr["loss"],
                    "train_accuracy": tr["accuracy"],
                    "val_loss": va["loss"],
                    "val_accuracy": va["accuracy"],
                    "val_perplexity": va["perplexity"],
                    "mean_effective_spectral_rank": diag["mean_effective_spectral_rank"],
                    "mean_gate_entropy": diag["mean_gate_entropy"],
                    "mean_head_redundancy": diag["mean_head_redundancy"],
                    "mean_offdiag_fisher_ratio": diag["mean_offdiag_fisher_ratio"],
                    "layer_eigenvalues": [l["eigenvalues"] for l in diag["layers"]],
                    "layer_s": [l["s"] for l in diag["layers"]],
                    "layer_tau": [l["tau"] for l in diag["layers"]],
                }
            )

    elapsed = time.perf_counter() - start
    final_train = evaluate_split(model, split.x_train, split.y_train)
    final_val = evaluate_split(model, split.x_val, split.y_val)
    final_test = evaluate_split(model, split.x_test, split.y_test)
    final_diag = model.diagnostics()

    # Evaluate spectral-zeta curves Z_F(s) across probe exponents for visualization
    s_curve_grid = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]
    layer_zeta_curves = []
    with torch.no_grad():
        for gate in model.head_gates():
            layer_zeta_curves.append([float(gate.spectral_zeta(sv).cpu()) for sv in s_curve_grid])

    # Head-ablation analysis on validation set & ranked zero-shot pruning curve on test set
    ablation = attention_head_ablation_analysis(model, split.x_val, split.y_val)
    pruning = ranked_head_pruning_curve(model, split.x_test, split.y_test, seed=seed)

    # Sparse inference check (distinguish mathematical suppression vs actual skipped heads)
    model.eval()
    model.set_sparse_inference_threshold(sparse_threshold)
    sparse_test = evaluate_split(model, split.x_test, split.y_test)
    sparse_diag = model.diagnostics()
    model.set_sparse_inference_threshold(0.0)

    param_count = sum(p.numel() for p in model.parameters())
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())

    return {
        "config_name": config_name,
        "task": split.metadata.get("task", "unknown"),
        "seed": seed,
        "config": asdict(cfg),
        "parameter_count": param_count,
        "memory_kb": (param_bytes + buffer_bytes) / 1024.0,
        "total_seconds": elapsed,
        "seconds_per_epoch": elapsed / max(epochs, 1),
        "final_train": final_train,
        "final_val": final_val,
        "final_test": final_test,
        "best_val_loss": best_val_loss,
        "best_val_accuracy": best_val_acc,
        "epochs_to_target": epochs_to_target,
        "grad_norm_mean": statistics.mean(grad_norms) if grad_norms else 0.0,
        "grad_norm_std": statistics.stdev(grad_norms) if len(grad_norms) > 1 else 0.0,
        "diagnostics": final_diag,
        "s_curve_grid": s_curve_grid,
        "layer_zeta_curves": layer_zeta_curves,
        "ablation": ablation,
        "pruning_curve": pruning,
        "sparse_inference": {
            "threshold": sparse_threshold,
            "test_loss": sparse_test["loss"],
            "test_accuracy": sparse_test["accuracy"],
            "executed_head_fraction": sparse_diag["executed_head_fraction"],
            "loss_delta_vs_dense": sparse_test["loss"] - final_test["loss"],
        },
        "history": history,
    }


def run_fsz_benchmark(
    task: str,
    output_dir: str | Path,
    *,
    configs: list[str] | None = None,
    seeds: list[int] | None = None,
    epochs: int = 30,
    lr: float = 3e-3,
    batch_size: int = 128,
) -> dict[str, Any]:
    configs = configs or list(ALL_CONFIG_NAMES)
    seeds = seeds or [1, 2, 3, 4, 5]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    make_fn = make_redundant_independent_dataset if task == "redundant_independent_seq" else make_tiny_lm_dataset

    runs: list[dict[str, Any]] = []
    for seed in seeds:
        split = make_fn(seed=seed)
        for name in configs:
            res = train_fsz_single(name, split, seed=seed, epochs=epochs, batch_size=batch_size, lr=lr)
            runs.append(res)
            (out / f"{task}_{name}_seed{seed}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(
                f"[fsz] task={task} seed={seed} cfg={name:22s} "
                f"test_loss={res['final_test']['loss']:.3f} test_acc={res['final_test']['accuracy']:.3f} "
                f"rank={res['diagnostics']['mean_effective_spectral_rank']:.2f} "
                f"gate_abl_r={res['ablation']['gate_vs_ablation_corr']:+.2f} "
                f"time={res['total_seconds']:.1f}s",
                flush=True,
            )

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in runs:
        grouped.setdefault(row["config_name"], []).append(row)

    summary: dict[str, Any] = {}
    for name, rows in grouped.items():
        entry: dict[str, Any] = {
            "num_seeds": len(rows),
            "parameter_count": rows[0]["parameter_count"],
            "memory_kb": rows[0]["memory_kb"],
        }
        extractors = {
            "train_loss": lambda r: r["final_train"]["loss"],
            "val_loss": lambda r: r["final_val"]["loss"],
            "test_loss": lambda r: r["final_test"]["loss"],
            "test_accuracy": lambda r: r["final_test"]["accuracy"],
            "test_perplexity": lambda r: r["final_test"]["perplexity"],
            "effective_spectral_rank": lambda r: r["diagnostics"]["mean_effective_spectral_rank"],
            "gate_entropy": lambda r: r["diagnostics"]["mean_gate_entropy"],
            "head_redundancy": lambda r: r["diagnostics"]["mean_head_redundancy"],
            "offdiag_fisher_ratio": lambda r: r["diagnostics"]["mean_offdiag_fisher_ratio"],
            "grad_norm_std": lambda r: r["grad_norm_std"],
            "mean_ablation_delta": lambda r: r["ablation"]["mean_ablation_loss_delta"],
            "gate_vs_ablation_corr": lambda r: r["ablation"]["gate_vs_ablation_corr"],
            "fisher_vs_ablation_corr": lambda r: r["ablation"]["fisher_diag_vs_ablation_corr"],
            "sparse_executed_frac": lambda r: r["sparse_inference"]["executed_head_fraction"],
            "sparse_loss_delta": lambda r: r["sparse_inference"]["loss_delta_vs_dense"],
            "mean_gate": lambda r: statistics.mean(l["mean_gate"] for l in r["diagnostics"]["layers"]),
            "pruned25_gate_loss": lambda r: r["pruning_curve"]["gate_ranked_loss"][2],
            "pruned25_gate_acc": lambda r: r["pruning_curve"]["gate_ranked_acc"][2],
            "pruned50_gate_loss": lambda r: r["pruning_curve"]["gate_ranked_loss"][4],
            "pruned50_gate_acc": lambda r: r["pruning_curve"]["gate_ranked_acc"][4],
            "pruned25_fisher_loss": lambda r: r["pruning_curve"]["fisher_ranked_loss"][2],
            "pruned50_fisher_loss": lambda r: r["pruning_curve"]["fisher_ranked_loss"][4],
            "pruned25_rand_loss": lambda r: r["pruning_curve"]["random_ranked_loss"][2],
            "pruned50_rand_loss": lambda r: r["pruning_curve"]["random_ranked_loss"][4],
            "seconds_per_epoch": lambda r: r["seconds_per_epoch"],
        }
        for key, fn in extractors.items():
            mean, std, ci95 = uncertainty_stats([fn(r) for r in rows])
            entry[f"{key}_mean"] = mean
            entry[f"{key}_std"] = std
            entry[f"{key}_ci95"] = ci95
        ep_vals = [r["epochs_to_target"] for r in rows if r["epochs_to_target"] is not None]
        entry["epochs_to_target_mean"] = statistics.mean(ep_vals) if ep_vals else None
        entry["epochs_to_target_frac"] = len(ep_vals) / len(rows)
        summary[name] = entry

    aggregate = {"task": task, "epochs": epochs, "seeds": seeds, "summary": summary}
    (out / "summary.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Fisher Spectral-Zeta Gated Transformer benchmarks")
    parser.add_argument("--task", required=True, choices=["redundant_independent_seq", "tiny_lm"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--configs", nargs="+", default=None)
    args = parser.parse_args()
    run_fsz_benchmark(args.task, args.output, configs=args.configs, epochs=args.epochs, seeds=args.seeds)


if __name__ == "__main__":
    main()
