"""Joint Cross-Layer Predictive KL Head Fisher & Schur-Complement (OBS) Pruning.

Addresses three limitations of naive layer-wise empirical diagonal Fisher pruning:
  1. **True Predictive KL Fisher**: Samples ``y ~ p_theta(. | x)`` on a clean
     ``eval()``-mode calibration set so ``F_KL`` measures the exact local
     Hessian of ``D_KL(p_theta || p_{theta + delta_alpha})`` rather than
     shrinking to zero on confident training examples or absorbing dropout noise.
  2. **Joint Cross-Layer Coupling**: Forms the full ``(L*H) x (L*H)`` head
     Fisher across all transformer layers simultaneously, capturing both
     within-layer and cross-layer residual-stream redundancy.
  3. **Greedy Schur-Complement (Optimal Brain Surgeon) Pruning & Closed-Form
     Head Compensation**: At each pruning step on active heads ``S`` with
     current scales ``alpha_S``, eliminates the head minimizing exact quadratic
     KL cost

         cost(j) = alpha_j^2 / (2 * [(F_SS)^{-1}]_{jj})

     and updates surviving head scales in closed form:

         alpha_S <- alpha_S - alpha_{j*} * (F_SS)^{-1}[:, j*] / [(F_SS)^{-1}]_{j*, j*}.

     Redundant duplicate heads receive near-zero Schur cost while their
     surviving partner automatically scales up to absorb the lost signal,
     preserving quieter unique/irreducible heads.
"""

from __future__ import annotations

import copy
import math
import statistics
from typing import Any

import torch
import torch.nn.functional as Fnn

from .benchmarks import _compute_loss_and_acc, evaluate_split
from .datasets import FSZDatasetSplit
from .model import FSZTransformer


@torch.enable_grad()
def compute_joint_head_fisher(
    model: FSZTransformer,
    x_cal: torch.Tensor,
    y_cal: torch.Tensor | None = None,
    *,
    mode: str = "predictive_mc",
    mc_samples: int = 4,
    batch_size: int = 128,
    preserve_head_scales: bool = False,
    seed: int = 0,
) -> torch.Tensor:
    """Compute joint ``(L*H) x (L*H)`` per-example head Fisher in ``eval()`` mode.

    When ``preserve_head_scales=True``, evaluates the Fisher in relative
    multiplicative coordinates ``beta`` around the model's current
    ``head_scale`` values (so zeroing an active head always corresponds to
    ``delta_beta_j = -1`` and already-pruned heads have exact zero score).
    """
    if mode not in {"predictive_mc", "empirical"}:
        raise ValueError(f"unknown Fisher mode: {mode}")
    if mode == "empirical" and y_cal is None:
        raise ValueError("y_cal is required when mode='empirical'")

    was_training = model.training
    model.eval()
    if not preserve_head_scales:
        model.reset_head_scales()
    model.set_sparse_inference_threshold(0.0)

    n_layers = model.config.n_layers
    n_heads = model.config.n_heads
    total_heads = n_layers * n_heads
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    fisher = torch.zeros(total_heads, total_heads, device=device, dtype=torch.float64)
    total_draws = 0
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 31337)

    # Create temporary leaf alpha parameters per layer so autograd.grad computes
    # exact joint cross-layer per-example gradients cleanly in eval() mode.
    alphas = [torch.ones(n_heads, device=device, dtype=dtype, requires_grad=True) for _ in range(n_layers)]
    hooks = []
    captured_scores: dict[int, torch.Tensor] = {}

    def _make_fwd_hook(layer_idx: int):
        def _fwd_hook(module, inputs, output):
            del module, inputs
            # output of HeadSpectralFisherGate is (gated_head_out, eff_gates)
            gated_h, eff_g = output
            mod_h = gated_h * alphas[layer_idx].view(1, n_heads, 1, 1)
            det_h = gated_h.detach()

            def _bwd_hook(grad: torch.Tensor) -> None:
                bsz = float(max(grad.shape[0], 1))
                # For LM mean-reduced over B*T, scale by B * sqrt(T) so outer
                # product matches per-token KL second derivative.
                seq_scale = math.sqrt(float(grad.shape[2])) if model.config.task_mode == "lm" else 1.0
                captured_scores[layer_idx] = (grad.detach() * det_h).sum(dim=(2, 3)) * (bsz * seq_scale)

            mod_h.register_hook(_bwd_hook)
            return mod_h, eff_g

        return _fwd_hook

    for l_idx, block in enumerate(model.blocks):
        hooks.append(block.attn.head_gate.register_forward_hook(_make_fwd_hook(l_idx)))

    try:
        n_total = x_cal.shape[0]
        draws = mc_samples if mode == "predictive_mc" else 1
        for start in range(0, n_total, batch_size):
            xb = x_cal[start : start + batch_size]
            bsz = xb.shape[0]
            logits = model(xb)
            for s_idx in range(draws):
                captured_scores.clear()
                model.zero_grad(set_to_none=True)
                if mode == "empirical":
                    yb = y_cal[start : start + batch_size]
                else:
                    with torch.no_grad():
                        probs = torch.softmax(logits.detach(), dim=-1).cpu()
                        flat_probs = probs.reshape(-1, probs.shape[-1])
                        sampled = torch.multinomial(flat_probs, 1, generator=gen).reshape(probs.shape[:-1])
                        yb = sampled.to(xb.device)

                if model.config.task_mode == "lm":
                    loss = Fnn.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), reduction="mean")
                else:
                    loss = Fnn.cross_entropy(logits, yb, reduction="mean")

                loss.backward(retain_graph=(s_idx + 1 < draws))
                u_joint = torch.cat([captured_scores[l].double() for l in range(n_layers)], dim=1)  # (B, L*H)
                fisher = fisher + (u_joint.T @ u_joint)
                total_draws += bsz
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    fisher = 0.5 * (fisher + fisher.T) / max(float(total_draws), 1.0)
    return fisher.to(dtype=dtype)


def greedy_schur_head_pruning(
    fisher: torch.Tensor,
    num_prune: int,
    *,
    rel_damping: float = 0.02,
    compensate: bool = True,
    max_scale: float = 2.5,
) -> tuple[torch.Tensor, list[int]]:
    """Greedy Optimal-Brain-Surgeon / Schur-complement head pruning.

    Returns ``(head_scales, pruned_order)`` where ``head_scales`` has shape
    ``(M,)`` with exact zeros at pruned indices and (when ``compensate=True``)
    closed-form rescaled multipliers on surviving correlated heads.
    """
    m = int(fisher.shape[0])
    if not 0 <= num_prune <= m:
        raise ValueError(f"num_prune={num_prune} must be in [0, {m}]")
    if num_prune == 0:
        return torch.ones(m, device=fisher.device, dtype=fisher.dtype), []
    if num_prune == m:
        return torch.zeros(m, device=fisher.device, dtype=fisher.dtype), list(range(m))

    f64 = 0.5 * (fisher.detach().double() + fisher.detach().double().T)
    avg_diag = float(torch.diagonal(f64).clamp_min(0.0).mean().item())
    eps = max(rel_damping * avg_diag, 1e-8)
    f_damped = f64 + eps * torch.eye(m, device=f64.device, dtype=torch.float64)

    active = list(range(m))
    scales = torch.ones(m, device=f64.device, dtype=torch.float64)
    pruned_order: list[int] = []

    for _ in range(num_prune):
        idx_t = torch.tensor(active, device=f64.device, dtype=torch.long)
        sub_f = f_damped.index_select(0, idx_t).index_select(1, idx_t)
        sub_inv = torch.linalg.inv(sub_f)
        inv_diag = torch.diagonal(sub_inv).clamp_min(1e-12)
        active_scales = scales[idx_t]
        # Exact quadratic KL increase to zero out head j from its current scale alpha_j
        costs = 0.5 * active_scales.square() / inv_diag
        best_local = int(torch.argmin(costs).item())
        victim = active[best_local]
        pruned_order.append(victim)

        if compensate and len(active) > 1:
            delta_s = -active_scales[best_local] * (sub_inv[:, best_local] / inv_diag[best_local])
            new_active = (active_scales + delta_s).clamp(0.0, float(max_scale))
            scales[idx_t] = new_active

        scales[victim] = 0.0
        active.pop(best_local)

    return scales.to(dtype=fisher.dtype), pruned_order


def iterative_schur_head_pruning(
    model: FSZTransformer,
    x_cal: torch.Tensor,
    num_prune: int,
    *,
    refresh_every: int = 2,
    rel_damping: float = 0.02,
    compensate: bool = True,
    max_scale: float = 2.5,
    mc_samples: int = 4,
    batch_size: int = 128,
    seed: int = 0,
) -> tuple[torch.Tensor, list[int]]:
    """Iterative Schur/OBS pruning that refreshes ``F_KL`` at the current scales.

    Every ``refresh_every`` pruned heads, re-estimates the joint predictive KL
    Fisher in relative coordinates ``beta`` around the current partially-pruned
    ``head_scale`` so each quadratic step stays inside a valid local region of
    the nonlinear Transformer.
    """
    m = model.config.n_layers * model.config.n_heads
    if not 0 <= num_prune <= m:
        raise ValueError(f"num_prune={num_prune} must be in [0, {m}]")
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    if num_prune == 0:
        return torch.ones(m, device=device, dtype=dtype), []
    if num_prune == m:
        return torch.zeros(m, device=device, dtype=dtype), list(range(m))

    refresh_every = max(1, int(refresh_every))
    scales = torch.ones(m, device=device, dtype=torch.float64)
    active = list(range(m))
    pruned_order: list[int] = []
    step_idx = 0

    try:
        while len(pruned_order) < num_prune:
            model.set_head_scales(scales.to(dtype=dtype))
            f_beta = compute_joint_head_fisher(
                model,
                x_cal,
                mode="predictive_mc",
                mc_samples=mc_samples,
                batch_size=batch_size,
                preserve_head_scales=True,
                seed=seed + step_idx,
            ).double()
            step_idx += 1

            # Perform up to refresh_every greedy Schur steps in relative beta coordinates
            chunk = min(refresh_every, num_prune - len(pruned_order))
            active_idx_t = torch.tensor(active, device=device, dtype=torch.long)
            sub_base = f_beta.index_select(0, active_idx_t).index_select(1, active_idx_t)
            avg_diag = float(torch.diagonal(sub_base).clamp_min(0.0).mean().item())
            eps = max(rel_damping * avg_diag, 1e-8)
            f_damped = f_beta + eps * torch.eye(m, device=device, dtype=torch.float64)
            rel_beta = torch.ones(m, device=device, dtype=torch.float64)

            for _ in range(chunk):
                idx_t = torch.tensor(active, device=device, dtype=torch.long)
                sub_f = f_damped.index_select(0, idx_t).index_select(1, idx_t)
                sub_inv = torch.linalg.inv(sub_f)
                inv_diag = torch.diagonal(sub_inv).clamp_min(1e-12)
                cur_beta = rel_beta[idx_t]
                costs = 0.5 * cur_beta.square() / inv_diag
                best_local = int(torch.argmin(costs).item())
                victim = active[best_local]
                pruned_order.append(victim)

                if compensate and len(active) > 1:
                    delta_b = -cur_beta[best_local] * (sub_inv[:, best_local] / inv_diag[best_local])
                    rel_beta[idx_t] = (cur_beta + delta_b).clamp(0.0, float(max_scale))
                rel_beta[victim] = 0.0
                active.pop(best_local)

            # Commit relative beta multipliers into scales
            scales = (scales * rel_beta).clamp(0.0, float(max_scale))
            for p_idx in pruned_order:
                scales[p_idx] = 0.0
    finally:
        model.reset_head_scales()

    return scales.to(dtype=dtype), pruned_order


def finetune_pruned_model(
    base_model: FSZTransformer,
    head_scales: torch.Tensor,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    *,
    epochs: int = 2,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    seed: int = 0,
) -> FSZTransformer:
    """Lightweight post-pruning recovery with pruned heads hard-locked at zero."""
    model = copy.deepcopy(base_model)
    model.set_head_scales(head_scales)
    zero_masks = [(block.attn.head_scale.abs() > 1e-8).float() for block in model.blocks]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(int(seed) + 9999)
    n = x_train.shape[0]

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            # Enforce exact zero mask during training forward too
            for block, zmask in zip(model.blocks, zero_masks, strict=True):
                block.attn.head_scale.mul_(zmask)
            loss, _ = _compute_loss_and_acc(model, x_train[idx], y_train[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    return model


def evaluate_post_training_pruning_suite(
    model: FSZTransformer,
    split: FSZDatasetSplit,
    *,
    fractions: tuple[float, ...] = (0.0, 0.25, 0.50, 0.625, 0.75),
    cal_samples: int = 512,
    mc_samples: int = 4,
    ft_epochs: int = 2,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare 6 post-training head-pruning strategies on the exact same trained checkpoint."""
    model.eval()
    model.reset_head_scales()
    total_heads = model.config.n_layers * model.config.n_heads
    ks = [int(round(f * total_heads)) for f in fractions]

    x_cal = split.x_train[: min(cal_samples, split.x_train.shape[0])]
    y_cal = split.y_train[: min(cal_samples, split.y_train.shape[0])]

    f_emp = compute_joint_head_fisher(model, x_cal, y_cal, mode="empirical", seed=seed)
    f_kl = compute_joint_head_fisher(model, x_cal, None, mode="predictive_mc", mc_samples=mc_samples, seed=seed)

    emp_diag_order = torch.argsort(torch.diagonal(f_emp)).tolist()
    kl_diag_order = torch.argsort(torch.diagonal(f_kl)).tolist()
    gen = torch.Generator().manual_seed(int(seed) + 4444)
    rand_orders = [torch.randperm(total_heads, generator=gen).tolist() for _ in range(3)]

    methods = [
        "random",
        "emp_fisher_diag",
        "kl_fisher_diag",
        "kl_schur_uncomp",
        "kl_schur_comp",
        "kl_schur_comp_ft2",
    ]
    results: dict[str, dict[str, list[float]]] = {m: {"loss": [], "accuracy": []} for m in methods}

    for k in ks:
        # 1. Random
        r_losses, r_accs = [], []
        for ro in rand_orders:
            sc = torch.ones(total_heads)
            sc[ro[:k]] = 0.0
            model.set_head_scales(sc)
            ev = evaluate_split(model, split.x_test, split.y_test)
            r_losses.append(ev["loss"])
            r_accs.append(ev["accuracy"])
        results["random"]["loss"].append(statistics.mean(r_losses))
        results["random"]["accuracy"].append(statistics.mean(r_accs))

        # 2. Empirical Fisher diagonal
        sc = torch.ones(total_heads)
        sc[emp_diag_order[:k]] = 0.0
        model.set_head_scales(sc)
        ev = evaluate_split(model, split.x_test, split.y_test)
        results["emp_fisher_diag"]["loss"].append(ev["loss"])
        results["emp_fisher_diag"]["accuracy"].append(ev["accuracy"])

        # 3. Predictive KL Fisher diagonal
        sc = torch.ones(total_heads)
        sc[kl_diag_order[:k]] = 0.0
        model.set_head_scales(sc)
        ev = evaluate_split(model, split.x_test, split.y_test)
        results["kl_fisher_diag"]["loss"].append(ev["loss"])
        results["kl_fisher_diag"]["accuracy"].append(ev["accuracy"])

        # 4. Joint KL Schur uncompensated
        sc_uncomp, _ = greedy_schur_head_pruning(f_kl, k, compensate=False)
        model.set_head_scales(sc_uncomp)
        ev = evaluate_split(model, split.x_test, split.y_test)
        results["kl_schur_uncomp"]["loss"].append(ev["loss"])
        results["kl_schur_uncomp"]["accuracy"].append(ev["accuracy"])

        # 5. Joint KL Schur + closed-form compensation (zero fine-tuning)
        sc_comp, _ = greedy_schur_head_pruning(f_kl, k, compensate=True)
        model.set_head_scales(sc_comp)
        ev = evaluate_split(model, split.x_test, split.y_test)
        results["kl_schur_comp"]["loss"].append(ev["loss"])
        results["kl_schur_comp"]["accuracy"].append(ev["accuracy"])

        # 6. Joint KL Schur + compensation + 2-epoch lightweight recovery
        if k == 0 or k == total_heads:
            results["kl_schur_comp_ft2"]["loss"].append(ev["loss"])
            results["kl_schur_comp_ft2"]["accuracy"].append(ev["accuracy"])
        else:
            ft_model = finetune_pruned_model(
                model, sc_comp, split.x_train, split.y_train, epochs=ft_epochs, seed=seed
            )
            ev_ft = evaluate_split(ft_model, split.x_test, split.y_test)
            results["kl_schur_comp_ft2"]["loss"].append(ev_ft["loss"])
            results["kl_schur_comp_ft2"]["accuracy"].append(ev_ft["accuracy"])

    model.reset_head_scales()
    return {
        "fractions": list(fractions),
        "pruned_counts": ks,
        "methods": results,
        "kl_fisher_offdiag_ratio": float(
            1.0 - torch.diagonal(f_kl).square().sum() / f_kl.square().sum().clamp_min(1e-12)
        ),
    }
