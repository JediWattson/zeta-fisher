"""Small Transformer architecture and algorithmic benchmarks for K-FAC Spectral-Zeta.

Uses explicit ``nn.Linear`` projections (``q_proj``, ``k_proj``, ``v_proj``,
``o_proj``, ``fc1``, ``fc2``, ``lm_head``) so every projection matrix in the
Transformer is preconditioned by Kronecker Spectral-Zeta, while ``Embedding``
and ``LayerNorm`` parameters use Adam fallback under ``grafting='adam'``.

Benchmarks:
  1. ``associative_recall``: in-context key-value lookup requiring induction /
     attention-head circuit formation (seq len 14, 16-class output).
  2. ``transformer_mod_add``: ``(a + b) mod 29`` grokking benchmark (seq len 4,
     29 classes, strong weight decay).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as Fnn
from torch import nn

from .benchmarks import uncertainty_stats
from .kfac_spectral_zeta import KFACSpectralZetaOptimizer


class ExplicitMultiHeadAttention(nn.Module):
    """Multi-head causal self-attention with explicit nn.Linear Q/K/V/O layers."""

    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, *, causal: bool = True) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.causal = causal
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        mask = torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.causal:
            scores = scores.masked_fill(self.causal_mask[:seq_len, :seq_len], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_seq_len: int, *, causal: bool = True) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = ExplicitMultiHeadAttention(d_model, n_heads, max_seq_len, causal=causal)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.fc2(Fnn.gelu(self.fc1(self.ln2(x))))
        return x


class MiniTransformer(nn.Module):
    """Lightweight Pre-LN Transformer classifier reading out at the final token."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        max_seq_len: int,
        *,
        d_model: int = 64,
        n_heads: int = 4,
        d_ff: int = 128,
        n_layers: int = 2,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, max_seq_len, causal=causal) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = tokens.shape
        pos = torch.arange(seq_len, device=tokens.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.tok_emb(tokens) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x[:, -1, :])
        return self.head(x)


@dataclass
class SequenceSplit:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    vocab_size: int
    num_classes: int
    seq_len: int


def make_associative_recall_dataset(
    *,
    n_train: int = 2500,
    n_val: int = 500,
    n_test: int = 1000,
    num_keys: int = 16,
    num_values: int = 16,
    num_pairs: int = 6,
    seed: int = 0,
) -> SequenceSplit:
    """In-context associative recall: ``[k1, v1, ..., km, vm, QUERY, k_q] -> v_q``."""
    g = torch.Generator().manual_seed(int(seed) + 901)
    total = n_train + n_val + n_test
    query_tok = num_keys + num_values
    seq_len = 2 * num_pairs + 2
    seqs = torch.empty((total, seq_len), dtype=torch.long)
    targets = torch.empty(total, dtype=torch.long)
    for i in range(total):
        keys = torch.randperm(num_keys, generator=g)[:num_pairs]
        vals = torch.randint(0, num_values, (num_pairs,), generator=g)
        for j in range(num_pairs):
            seqs[i, 2 * j] = keys[j]
            seqs[i, 2 * j + 1] = num_keys + vals[j]
        q_idx = int(torch.randint(0, num_pairs, (1,), generator=g).item())
        seqs[i, 2 * num_pairs] = query_tok
        seqs[i, 2 * num_pairs + 1] = keys[q_idx]
        targets[i] = vals[q_idx]
    return SequenceSplit(
        seqs[:n_train],
        targets[:n_train],
        seqs[n_train : n_train + n_val],
        targets[n_train : n_train + n_val],
        seqs[n_train + n_val :],
        targets[n_train + n_val :],
        vocab_size=query_tok + 1,
        num_classes=num_values,
        seq_len=seq_len,
    )


def make_transformer_mod_add_dataset(
    *,
    modulus: int = 29,
    train_frac: float = 0.50,
    val_frac: float = 0.15,
    seed: int = 0,
) -> SequenceSplit:
    """Modular addition ``[a, +, b, =] -> (a + b) mod modulus``."""
    pairs = torch.tensor(list(product(range(modulus), repeat=2)), dtype=torch.long)
    n = pairs.shape[0]
    plus_tok = modulus
    eq_tok = modulus + 1
    seqs = torch.stack(
        [
            pairs[:, 0],
            torch.full((n,), plus_tok, dtype=torch.long),
            pairs[:, 1],
            torch.full((n,), eq_tok, dtype=torch.long),
        ],
        dim=1,
    )
    targets = (pairs[:, 0] + pairs[:, 1]) % modulus
    g = torch.Generator().manual_seed(int(seed) + 902)
    perm = torch.randperm(n, generator=g)
    n_train = int(round(n * train_frac))
    n_val = int(round(n * val_frac))
    tr = perm[:n_train]
    va = perm[n_train : n_train + n_val]
    te = perm[n_train + n_val :]
    return SequenceSplit(
        seqs[tr],
        targets[tr],
        seqs[va],
        targets[va],
        seqs[te],
        targets[te],
        vocab_size=modulus + 2,
        num_classes=modulus,
        seq_len=4,
    )


def build_transformer_optimizer(
    method: str,
    model: nn.Module,
    *,
    lr: float,
    weight_decay: float,
    damping: float = 1e-3,
    eig_update_freq: int = 5,
):
    if method == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if method == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    if method == "sgd_momentum":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    if method == "kfac_graft_s100":
        return KFACSpectralZetaOptimizer(
            model,
            lr=lr,
            s=1.0,
            adaptive=False,
            damping=damping,
            ema_decay=0.95,
            eig_update_freq=eig_update_freq,
            weight_decay=weight_decay,
            grafting="adam",
        )
    if method == "kfac_graft_s075":
        return KFACSpectralZetaOptimizer(
            model,
            lr=lr,
            s=0.75,
            adaptive=False,
            damping=damping,
            ema_decay=0.95,
            eig_update_freq=eig_update_freq,
            weight_decay=weight_decay,
            grafting="adam",
        )
    if method == "kfac_graft_s050":
        return KFACSpectralZetaOptimizer(
            model,
            lr=lr,
            s=0.5,
            adaptive=False,
            damping=damping,
            ema_decay=0.95,
            eig_update_freq=eig_update_freq,
            weight_decay=weight_decay,
            grafting="adam",
        )
    if method == "kfac_graft_adaptive":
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
            weight_decay=weight_decay,
            grafting="adam",
        )
    raise ValueError(f"unknown transformer optimizer method: {method}")


def transformer_lr_grid(method: str) -> list[float]:
    if method == "sgd_momentum":
        return [1e-2, 3e-2, 1e-1, 3e-1]
    return [3e-4, 1e-3, 3e-3, 1e-2]


def train_transformer_single(
    method: str,
    split: SequenceSplit,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    d_model: int = 64,
    n_heads: int = 4,
    d_ff: int = 128,
    n_layers: int = 2,
    damping: float = 1e-3,
    eig_update_freq: int = 5,
) -> dict[str, Any]:
    torch.manual_seed(int(seed))
    model = MiniTransformer(
        split.vocab_size,
        split.num_classes,
        split.seq_len,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        n_layers=n_layers,
        causal=True,
    )
    opt = build_transformer_optimizer(
        method,
        model,
        lr=lr,
        weight_decay=weight_decay,
        damping=damping,
        eig_update_freq=eig_update_freq,
    )
    n = split.x_train.shape[0]
    gen = torch.Generator().manual_seed(int(seed) + 1234)
    start = time.perf_counter()
    best_val_acc = -1.0
    best_test_at_val = 0.0
    epochs_to_90_test = None
    last_kfac_stats: dict[str, float] = {}

    try:
        for epoch in range(1, epochs + 1):
            perm = torch.randperm(n, generator=gen)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                opt.zero_grad(set_to_none=True)
                logits = model(split.x_train[idx])
                loss = Fnn.cross_entropy(logits, split.y_train[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if isinstance(opt, KFACSpectralZetaOptimizer):
                last_kfac_stats = dict(opt.last_stats)
            if epoch % 5 == 0 or epoch == epochs:
                with torch.no_grad():
                    val_acc = float((model(split.x_val).argmax(dim=-1) == split.y_val).float().mean())
                    test_acc = float((model(split.x_test).argmax(dim=-1) == split.y_test).float().mean())
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_test_at_val = test_acc
                    if test_acc >= 0.90 and epochs_to_90_test is None:
                        epochs_to_90_test = epoch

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
                "epochs_to_90_test": epochs_to_90_test,
                "total_seconds": elapsed,
                "seconds_per_epoch": elapsed / max(epochs, 1),
                "kfac_stats": last_kfac_stats,
            }
    finally:
        if isinstance(opt, KFACSpectralZetaOptimizer):
            opt.close()
    return result


def run_transformer_benchmark(
    task: str,
    output_dir: str | Path,
    *,
    methods: list[str] | None = None,
    seeds: list[int] | None = None,
    epochs: int | None = None,
    tune_epochs: int | None = None,
) -> dict[str, Any]:
    methods = methods or [
        "adamw",
        "sgd_momentum",
        "kfac_graft_s100",
        "kfac_graft_s075",
        "kfac_graft_s050",
        "kfac_graft_adaptive",
    ]
    seeds = seeds or [1, 2, 3]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if task == "associative_recall":
        make_fn = make_associative_recall_dataset
        epochs = epochs or 35
        tune_epochs = tune_epochs or 25
        batch_size = 128
        weight_decay = 1e-2
        damping = 1e-3
    elif task == "transformer_mod_add":
        make_fn = make_transformer_mod_add_dataset
        epochs = epochs or 150
        tune_epochs = tune_epochs or 100
        batch_size = 128
        weight_decay = 0.2
        damping = 1e-3
    else:
        raise ValueError(f"unknown transformer task: {task}")

    # Step 1: Equal-effort validation LR sweep on seed 0
    tune_split = make_fn(seed=0)
    best_lrs: dict[str, float] = {}
    for method in methods:
        trials = [
            train_transformer_single(
                method,
                tune_split,
                epochs=tune_epochs,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                seed=0,
                damping=damping,
            )
            for lr in transformer_lr_grid(method)
        ]
        best = max(trials, key=lambda r: (r["best_val_accuracy"], -r["val_loss"]))
        best_lrs[method] = best["lr"]
        print(
            f"[tx:tune] task={task} method={method:20s} best_lr={best['lr']:g} "
            f"val_acc={best['best_val_accuracy']:.3f} val_loss={best['val_loss']:.3f}",
            flush=True,
        )

    # Step 2: Multi-seed evaluation on fresh seeds
    runs: list[dict[str, Any]] = []
    for seed in seeds:
        split = make_fn(seed=seed)
        for method in methods:
            res = train_transformer_single(
                method,
                split,
                epochs=epochs,
                batch_size=batch_size,
                lr=best_lrs[method],
                weight_decay=weight_decay,
                seed=seed,
                damping=damping,
            )
            runs.append(res)
            print(
                f"[tx:eval] task={task} seed={seed} method={method:20s} "
                f"test_acc={res['test_accuracy']:.3f} best_val_te={res['test_acc_at_best_val']:.3f} "
                f"ep90={res['epochs_to_90_test']} tloss={res['test_loss']:.3f} time={res['total_seconds']:.1f}s",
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
        for key in ["test_accuracy", "test_loss", "test_acc_at_best_val", "train_accuracy", "seconds_per_epoch"]:
            mean, std, ci95 = uncertainty_stats([r[key] for r in rows])
            entry[f"{key}_mean"] = mean
            entry[f"{key}_std"] = std
            entry[f"{key}_ci95"] = ci95
        ep90 = [r["epochs_to_90_test"] for r in rows if r["epochs_to_90_test"] is not None]
        entry["epochs_to_90_test_mean"] = statistics.mean(ep90) if ep90 else None
        entry["epochs_to_90_test_frac"] = len(ep90) / len(rows)
        s_vals = [r["kfac_stats"].get("kfac_s_mean") for r in rows if r["kfac_stats"]]
        s_vals = [x for x in s_vals if x is not None]
        if s_vals:
            entry["final_kfac_s_mean"] = statistics.mean(s_vals)
        summary[method] = entry

    aggregate = {"task": task, "epochs": epochs, "best_lrs": best_lrs, "summary": summary, "runs": runs}
    (out / "summary.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description="Run small Transformer K-FAC Spectral-Zeta benchmarks")
    parser.add_argument("--task", required=True, choices=["associative_recall", "transformer_mod_add"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()
    run_transformer_benchmark(args.task, args.output, epochs=args.epochs, seeds=args.seeds)


if __name__ == "__main__":
    main()
