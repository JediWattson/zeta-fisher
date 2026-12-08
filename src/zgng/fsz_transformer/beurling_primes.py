"""Optional Beurling prime-inspired spectral generator module (speculative).

Investigates whether the empirical attention-head Fisher spectrum exhibits
approximate multiplicative structure via learned positive generators

    P = {p_1, ..., p_k},   p_j > 1,

with truncated Euler product:

    Z_P(s) = prod_{j=1}^k (1 - p_j^{-s})^{-1}.

To make finite-spectrum comparison mathematically well-posed:
  1. **Scale normalization**: Empirical eigenvalues ``lambda_1 >= ... >= lambda_H``
     are converted to dimensionless inverse-normalized "generalized integers"
     ``nu_i = (lambda_max + eps) / (lambda_i + eps) >= 1`` (so ``nu_1 = 1``).
     Then the empirical normalized spectral zeta curve is:

         Z_F_norm(s) = sum_{i=1}^H nu_i^{-s} = 1 + sum_{i=2}^H ((lam_i+eps)/(lam_max+eps))^s.

  2. **Finite-spectrum truncation accounting**: An infinite Euler product
     ``prod_j (1 - p_j^{-s})^{-1} = prod_j (1 + p_j^{-s} + p_j^{-2s} + ...)``
     generates infinitely many terms, whereas ``Z_F_norm(s)`` has only ``H``
     terms.  We therefore compare in log-space over a probe grid of exponents
     ``s_m >= 0.75`` AND also expose a degree-truncated finite-sum Euler
     expansion (up to power ``max_power``) so truncation mismatch is explicit.
  3. **Complexity / sparsity penalties**: Encourage compact, non-duplicate
     generator sets by penalizing generator activity ``sum_j p_j^{-s_ref}``
     (sparsity) and pairwise generator collapse ``exp(-|log p_i - log p_j|)``
     (repulsion).

NOTE: A low numerical fit error on a small ``H``-eigenvalue curve does NOT
prove meaningful semantic or arithmetic factorization.  This module is strictly
optional and isolated from core spectral gating.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as Fnn
from torch import nn


def normalized_empirical_spectral_zeta(
    eigenvalues: torch.Tensor,
    s_grid: torch.Tensor,
    *,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scale-normalized empirical spectral zeta ``Z_F_norm(s)`` on ``s_grid``.

    Returns ``(log_z_emp, generalized_integers_nu)``.
    """
    lam = eigenvalues.detach().clamp_min(0.0) + float(eps)
    lam_max = lam.max().clamp_min(float(eps))
    # Dimensionless nu_i >= 1 with nu_min = 1.0
    nu = (lam_max / lam).clamp_min(1.0)
    log_nu = torch.log(nu).unsqueeze(0)  # (1, H)
    s_col = s_grid.to(device=lam.device, dtype=lam.dtype).unsqueeze(1)  # (M, 1)
    # Z_F_norm(s) = sum_i exp(-s * log nu_i)
    log_z = torch.logsumexp(-s_col * log_nu, dim=1)
    return log_z, nu


class BeurlingSpectralRegularizer(nn.Module):
    """Learnable Beurling generalized-prime generator model for spectral zeta curves."""

    def __init__(
        self,
        num_generators: int = 4,
        *,
        s_grid: tuple[float, ...] = (0.75, 1.0, 1.5, 2.0, 3.0),
        min_generator: float = 1.15,
        sparsity_weight: float = 0.05,
        repulsion_weight: float = 0.02,
        truncation_power: int = 3,
    ) -> None:
        super().__init__()
        if num_generators < 1:
            raise ValueError("num_generators must be >= 1")
        self.num_generators = int(num_generators)
        self.min_generator = float(min_generator)
        self.sparsity_weight = float(sparsity_weight)
        self.repulsion_weight = float(repulsion_weight)
        self.truncation_power = max(1, int(truncation_power))
        self.register_buffer("s_grid", torch.tensor(s_grid, dtype=torch.float32))

        # Initialize spread across [2.0, 2.0 + 1.5*(k-1)] in softplus space
        init_targets = [2.0 + 1.5 * i for i in range(self.num_generators)]
        raw = [math.log(math.expm1(max(t - self.min_generator, 1e-2))) for t in init_targets]
        self.raw_generators = nn.Parameter(torch.tensor(raw, dtype=torch.float32))

    def generators(self) -> torch.Tensor:
        """Positive Beurling generators ``p_j > 1``."""
        return self.min_generator + Fnn.softplus(self.raw_generators)

    def log_euler_product(
        self,
        s_grid: torch.Tensor | None = None,
        *,
        finite_truncation: bool = True,
    ) -> torch.Tensor:
        """Compute ``log Z_P(s) = -sum_j log(1 - p_j^{-s})`` (or finite-degree truncated form).

        Under ``finite_truncation=True``, each local factor ``(1 - p^{-s})^{-1}``
        is truncated to ``sum_{m=0}^{truncation_power} p^{-m s}`` so finite-spectrum
        comparison does not over-count arbitrarily high prime powers.
        """
        s = self.s_grid if s_grid is None else s_grid.to(device=self.raw_generators.device, dtype=self.raw_generators.dtype)
        p = self.generators()
        log_p = torch.log(p).unsqueeze(0)  # (1, k)
        s_col = s.unsqueeze(1)  # (M, 1)
        q = torch.exp(-s_col * log_p).clamp(max=1.0 - 1e-6)  # (M, k)
        if not finite_truncation:
            return -torch.log1p(-q).sum(dim=1)
        # Finite geometric series per factor: (1 - q^{P+1}) / (1 - q)
        p_plus_1 = self.truncation_power + 1
        local_factor = (1.0 - q.pow(p_plus_1)) / (1.0 - q).clamp_min(1e-6)
        return torch.log(local_factor.clamp_min(1e-12)).sum(dim=1)

    def complexity_penalty(self) -> torch.Tensor:
        """Sparsity + pairwise repulsion penalty discouraging trivial decompositions."""
        p = self.generators()
        # Sparsity: penalize total low-s generator mass (encourages pushing unused generators to infinity)
        sparsity = p.pow(-1.0).sum()
        # Repulsion: discourage duplicate generators collapsing onto the same value
        if p.numel() > 1:
            log_p = torch.log(p)
            diff = (log_p.unsqueeze(0) - log_p.unsqueeze(1)).abs()
            mask = ~torch.eye(p.numel(), dtype=torch.bool, device=p.device)
            repulsion = torch.exp(-2.0 * diff[mask]).mean()
        else:
            repulsion = torch.zeros((), device=p.device, dtype=p.dtype)
        return self.sparsity_weight * sparsity + self.repulsion_weight * repulsion

    def forward(
        self,
        eigenvalues: torch.Tensor,
        *,
        eps: float = 1e-4,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute Beurling spectral-zeta fit loss + complexity penalty."""
        log_z_emp, _ = normalized_empirical_spectral_zeta(eigenvalues, self.s_grid, eps=eps)
        log_z_beurling = self.log_euler_product(self.s_grid, finite_truncation=True)
        fit_loss = Fnn.mse_loss(log_z_beurling, log_z_emp.detach())
        comp_loss = self.complexity_penalty()
        total = fit_loss + comp_loss
        return total, {
            "beurling_fit_loss": float(fit_loss.detach().cpu()),
            "beurling_complexity_loss": float(comp_loss.detach().cpu()),
        }

    @torch.no_grad()
    def summary(self, eigenvalues: torch.Tensor, *, eps: float = 1e-4) -> dict[str, Any]:
        log_z_emp, nu = normalized_empirical_spectral_zeta(eigenvalues, self.s_grid, eps=eps)
        log_z_trunc = self.log_euler_product(self.s_grid, finite_truncation=True)
        log_z_full = self.log_euler_product(self.s_grid, finite_truncation=False)
        gens = torch.sort(self.generators()).values
        return {
            "generators": gens.cpu().tolist(),
            "s_grid": self.s_grid.cpu().tolist(),
            "log_z_empirical": log_z_emp.cpu().tolist(),
            "log_z_beurling_truncated": log_z_trunc.cpu().tolist(),
            "log_z_beurling_full": log_z_full.cpu().tolist(),
            "fit_mse": float(Fnn.mse_loss(log_z_trunc, log_z_emp).cpu()),
            "generalized_integers_nu": torch.sort(nu).values.cpu().tolist(),
        }
