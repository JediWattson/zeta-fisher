"""Spectral-zeta Fisher tempering and Zipf-series ranked SVD gating.

This module implements two mathematically grounded ways to use zeta-type series
in optimization without arbitrary prime-number channel labels:

1. **Spectral-zeta Fisher preconditioning**
   Given the damped network Fisher matrix ``F_eps = F + eps I`` with positive
   eigenvalues ``lambda_1, ..., lambda_m``, the spectral zeta function is

       zeta_F(s) = sum_i lambda_i^{-s},

   whose curvature ``g_F(s) = d^2 log zeta_F(s) / ds^2 = Var_{p_s}[log lambda]``
   quantifies spectral ill-conditioning.  Applying ``F_eps^{-s} grad`` smoothly
   interpolates between SGD (``s=0``), square-root Fisher (``s=0.5``), and full
   NGD (``s=1.0``).  An adaptive variant tempers ``s`` based on ``g_F(0)``.

2. **Zipf-series (truncated zeta) ranked SVD gating**
   Adjacent layer activations ``[H_l, H_{l+1}]`` are decomposed by SVD into
   mutually orthogonal sample-space patterns ``u_1, ..., u_K`` ordered by
   decreasing singular value ``sigma_1 >= ... >= sigma_K``.  A truncated zeta
   (Zipf) distribution ``q_n(s) = n^{-s} / Z_K(s)`` is fitted by convex Newton
   MLE to the empirical energy spectrum ``e_n = sigma_n^2 / sum sigma_k^2``
   using the exact zeta Fisher curvature ``g(s) = Var_{q_s}[log n]``.  Shared
   rare-component overlap between pre- and post-neurons defines a detached
   Riemannian preconditioner without attenuating forward weights or adding
   trainable meta-parameters.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable

import torch
from torch import nn
from torch.optim import Optimizer

from .fisher_geometry import fisher_eigendecomposition
from .prime_encoding import softmin2
from .zgng_optimizer import _flatten_gradients


def spectral_zeta_stats(eigenvalues: torch.Tensor, s: float = 0.0, *, eps: float = 1e-12) -> dict[str, float]:
    """Compute spectral zeta ``sum lambda_i^{-s}`` and its Fisher curvature ``g_F(s)``."""
    lam = eigenvalues.detach().double().clamp_min(eps)
    log_lam = torch.log(lam)
    log_weights = -float(s) * log_lam
    log_z = torch.logsumexp(log_weights, dim=0)
    probs = torch.exp(log_weights - log_z)
    mean_log = (probs * log_lam).sum()
    var_log = (probs * (log_lam - mean_log).square()).sum()
    entropy = -(probs.clamp_min(1e-15) * torch.log(probs.clamp_min(1e-15))).sum()
    return {
        "log_spectral_zeta": float(log_z),
        "spectral_zeta_curvature": float(var_log),
        "spectral_entropy": float(entropy),
        "effective_rank": float(torch.exp(entropy)),
    }


def adaptive_spectral_exponent(
    eigenvalues: torch.Tensor,
    *,
    target_log_spread: float = 2.0,
    min_s: float = 0.35,
    max_s: float = 1.0,
    eps: float = 1e-12,
) -> tuple[float, dict[str, float]]:
    """Choose tempering exponent ``s in [min_s, max_s]`` from spectral log-variance.

    When ``g_F(0) = Var[log lambda]`` is small (well-conditioned Fisher),
    ``s -> max_s`` (full NGD).  When ``g_F(0)`` is large (ill-conditioned
    spectrum), ``s`` decreases smoothly as ``target_log_spread / sqrt(g_F(0))``
    to prevent extreme amplification of near-null eigenmodes.
    """
    stats = spectral_zeta_stats(eigenvalues, s=0.0, eps=eps)
    std_log = math.sqrt(max(stats["spectral_zeta_curvature"], 1e-12))
    raw_s = float(target_log_spread) / std_log
    s = min(max(raw_s, float(min_s)), float(max_s))
    stats["adaptive_s"] = s
    return s, stats


def fit_truncated_zipf_mle(
    energies: torch.Tensor,
    *,
    init_s: float = 1.0,
    min_s: float = 0.05,
    max_s: float = 5.0,
    num_steps: int = 12,
) -> tuple[float, float, torch.Tensor]:
    """Fit ``q_n(s) = n^{-s} / Z_K(s)`` to empirical rank energies via exact Newton MLE.

    Minimizes ``KL(e || q(s))`` with respect to ``s``.  The objective is
    strictly convex in ``s`` whenever ``K >= 2``:
      - first derivative:  ``E_e[log n] - E_{q(s)}[log n]``
      - second derivative: ``Var_{q(s)}[log n] = d^2 log Z_K(s) / ds^2``

    Returns ``(s_hat, zeta_fisher_curvature, fitted_probs)``.
    """
    e = energies.detach().double().clamp_min(0.0)
    k = int(e.numel())
    if k <= 1 or float(e.sum()) <= 1e-15:
        probs = torch.ones(max(k, 1), dtype=torch.float64, device=e.device) / max(k, 1)
        return float(init_s), 0.0, probs.to(energies.dtype)
    e = e / e.sum()
    ranks = torch.arange(1, k + 1, dtype=torch.float64, device=e.device)
    log_n = torch.log(ranks)
    target_mean = float((e * log_n).sum())
    s = float(min(max(init_s, min_s), max_s))
    curvature = 0.0
    probs = torch.empty_like(e)
    for _ in range(num_steps):
        log_w = -s * log_n
        log_z = torch.logsumexp(log_w, dim=0)
        probs = torch.exp(log_w - log_z)
        model_mean = float((probs * log_n).sum())
        curvature = float((probs * (log_n - model_mean).square()).sum())
        grad = target_mean - model_mean
        if abs(grad) < 1e-9 or curvature < 1e-12:
            break
        step = max(-1.0, min(1.0, grad / curvature))
        s = min(max(s - step, min_s), max_s)
    # Final probabilities and curvature at converged s
    log_w = -s * log_n
    log_z = torch.logsumexp(log_w, dim=0)
    probs = torch.exp(log_w - log_z)
    model_mean = float((probs * log_n).sum())
    curvature = float((probs * (log_n - model_mean).square()).sum())
    return s, curvature, probs.to(energies.dtype)


@torch.no_grad()
def compute_svd_ranked_gates(
    model: nn.Module,
    inputs: torch.Tensor,
    *,
    rarity_mode: str = "zipf",
    temperature: float = 0.5,
    softmin_temperature: float = 0.03,
    min_gate: float = 0.15,
    eps: float = 1e-8,
) -> tuple[list[torch.Tensor], dict[str, float]]:
    """Compute layer-wise neuron-pair gates from shared orthogonal SVD modes.

    For each adjacent pair of layers ``(H_l, H_{l+1})`` on the batch:
      1. Center and standardize columns of ``H_l`` and ``H_{l+1}``.
      2. Compute SVD of ``[H_l_norm, H_{l+1}_norm] = U S V^T`` to obtain
         mutually orthogonal sample-space modes ``u_1, ..., u_K`` ordered by
         decreasing singular value ``sigma_n``.
      3. Project each pre-neuron and post-neuron onto ``u_n`` to get bounded
         atomic loadings ``a_{i,n}, b_{j,n} in [0, 1]``.
      4. Weight shared component ``softmin(a_{i,n}, b_{j,n})`` by rarity ``r_n``:
         - ``zipf``: ``-log q_n(s_hat)`` from Newton-MLE truncated zeta fit.
         - ``empirical``: ``-log e_n`` from raw normalized singular energies.
         - ``uniform``: constant weight ``1.0`` (ablation control).
      5. Z-score normalize pairwise scores ``C_ij`` so scale differences cannot
         trivially saturate all gates open, then pass through sigmoid.
    """
    if rarity_mode not in {"zipf", "empirical", "uniform"}:
        raise ValueError(f"unknown rarity_mode: {rarity_mode}")
    if not hasattr(model, "current_activations"):
        raise ValueError("model must implement current_activations(inputs)")
    activations = model.current_activations(inputs)
    gates: list[torch.Tensor] = []
    fitted_s: list[float] = []
    fitted_curvatures: list[float] = []
    gate_means: list[float] = []

    for layer_index in range(len(activations) - 1):
        pre = activations[layer_index].detach()
        post = activations[layer_index + 1].detach()
        pre_c = pre - pre.mean(dim=0, keepdim=True)
        post_c = post - post.mean(dim=0, keepdim=True)
        pre_n = pre_c / pre_c.norm(dim=0, keepdim=True).clamp_min(eps)
        post_n = post_c / post_c.norm(dim=0, keepdim=True).clamp_min(eps)
        joint = torch.cat([pre_n, post_n], dim=1)
        u, singular_values, _ = torch.linalg.svd(joint, full_matrices=False)
        energies = singular_values.square()
        keep = energies > 1e-10
        if not bool(keep.any()):
            gate = torch.full((post.shape[1], pre.shape[1]), 0.5, device=pre.device, dtype=pre.dtype)
            gates.append(gate)
            gate_means.append(0.5)
            continue
        u = u[:, keep]
        energies = energies[keep]
        s_hat, curv, zipf_probs = fit_truncated_zipf_mle(energies)
        fitted_s.append(s_hat)
        fitted_curvatures.append(curv)

        if rarity_mode == "zipf":
            weights = -torch.log(zipf_probs.clamp_min(1e-8))
        elif rarity_mode == "empirical":
            emp_probs = energies / energies.sum().clamp_min(eps)
            weights = -torch.log(emp_probs.clamp_min(1e-8))
        else:
            weights = torch.ones_like(energies)
        weights = weights / weights.mean().clamp_min(eps)

        # Projection magnitudes |u^T h_norm| lie in [0, 1] because both u and h_norm have unit norm.
        a = (pre_n.T @ u).abs().clamp(0.0, 1.0)
        b = (post_n.T @ u).abs().clamp(0.0, 1.0)
        shared = softmin2(a.unsqueeze(1), b.unsqueeze(0), softmin_temperature)
        overlap = (shared * weights).sum(dim=-1)  # (in_features, out_features)
        centered = overlap - overlap.mean()
        std = centered.std(unbiased=False)
        if float(std) < 1e-7:
            gate_pre_post = torch.full_like(overlap, 0.5)
        else:
            z = centered / std.clamp_min(1e-7)
            gate_pre_post = torch.sigmoid(z / float(temperature))
        gate = gate_pre_post.transpose(0, 1).contiguous().clamp(min=min_gate, max=1.0)
        gates.append(gate)
        gate_means.append(float(gate.mean()))

    stats = {
        "svd_zipf_s_mean": float(sum(fitted_s) / len(fitted_s)) if fitted_s else 0.0,
        "svd_zipf_curvature_mean": float(sum(fitted_curvatures) / len(fitted_curvatures)) if fitted_curvatures else 0.0,
        "svd_gate_mean": float(sum(gate_means) / len(gate_means)) if gate_means else 0.5,
    }
    return gates, stats


class SpectralZetaOptimizer(Optimizer):
    """Natural-gradient optimizer with spectral-zeta tempering ``F_eps^{-s} grad``.

    Supports fixed exponent ``s`` (e.g. ``0.5``, ``0.75``, ``1.0``) or
    curvature-adaptive ``s`` driven by the spectral zeta log-variance ``g_F(0)``.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        *,
        lr: float = 0.05,
        s: float = 0.5,
        adaptive: bool = False,
        target_log_spread: float = 2.0,
        min_s: float = 0.35,
        max_s: float = 1.0,
        eps: float = 1e-3,
        max_step_norm: float | None = 1.0,
    ) -> None:
        if lr <= 0:
            raise ValueError("lr must be positive")
        if eps <= 0:
            raise ValueError("eps must be positive")
        if s < 0:
            raise ValueError("spectral exponent s must be non-negative")
        defaults = {
            "lr": float(lr),
            "s": float(s),
            "adaptive": bool(adaptive),
            "target_log_spread": float(target_log_spread),
            "min_s": float(min_s),
            "max_s": float(max_s),
            "eps": float(eps),
            "max_step_norm": max_step_norm,
        }
        super().__init__(params, defaults)
        self.last_stats: dict[str, float] = {}

    @torch.no_grad()
    def step(
        self,
        *,
        fisher: torch.Tensor | None = None,
        diagonal_fisher: torch.Tensor | None = None,
        closure: Callable[[], torch.Tensor] | None = None,
    ) -> torch.Tensor | None:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            params = [p for p in group["params"] if p.requires_grad]
            if not params:
                continue
            grad = _flatten_gradients(params)
            n = grad.numel()
            if diagonal_fisher is not None:
                eigs = diagonal_fisher.detach().to(device=grad.device, dtype=grad.dtype).clamp_min(0.0) + group["eps"]
                if eigs.numel() != n:
                    raise ValueError(f"diagonal_fisher has {eigs.numel()} entries, expected {n}")
                if group["adaptive"]:
                    s, stats = adaptive_spectral_exponent(
                        eigs,
                        target_log_spread=group["target_log_spread"],
                        min_s=group["min_s"],
                        max_s=group["max_s"],
                    )
                else:
                    s = group["s"]
                    stats = spectral_zeta_stats(eigs, s=s)
                    stats["adaptive_s"] = s
                direction = grad * eigs.pow(-s)
                self.last_stats = stats
            elif fisher is not None:
                matrix = fisher.detach().to(device=grad.device, dtype=grad.dtype)
                if matrix.shape != (n, n):
                    raise ValueError(f"fisher shape {tuple(matrix.shape)} does not match parameter length {n}")
                values, vectors = fisher_eigendecomposition(matrix)
                eigs = values.clamp_min(0.0) + group["eps"]
                if group["adaptive"]:
                    s, stats = adaptive_spectral_exponent(
                        eigs,
                        target_log_spread=group["target_log_spread"],
                        min_s=group["min_s"],
                        max_s=group["max_s"],
                    )
                else:
                    s = group["s"]
                    stats = spectral_zeta_stats(eigs, s=s)
                    stats["adaptive_s"] = s
                proj = vectors.T @ grad
                direction = vectors @ (proj * eigs.pow(-s))
                self.last_stats = stats
            else:
                raise ValueError("SpectralZetaOptimizer.step requires fisher or diagonal_fisher")

            if not torch.isfinite(direction).all():
                raise FloatingPointError("non-finite spectral-zeta direction")
            max_step_norm = group.get("max_step_norm")
            if max_step_norm is not None and max_step_norm > 0:
                step_norm = direction.norm()
                if bool(step_norm > max_step_norm):
                    direction = direction * (float(max_step_norm) / step_norm.clamp_min(1e-12))
            offset = 0
            lr = group["lr"]
            for p in params:
                count = p.numel()
                p.add_(direction[offset : offset + count].view_as(p), alpha=-lr)
                offset += count
        return loss
