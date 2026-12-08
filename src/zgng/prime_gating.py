"""Zeta-conditioned differentiable gates.

The raw rarity rule requested in the research specification is implemented
exactly as ``S_ij = 2*s*C_ij``.  Because that rule is trivially exploitable by
increasing either coefficients or ``s``, corrected modes are also provided.
They compare overlap with explicit null models and are intended as falsifiable
alternatives rather than assumptions about what ought to work.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .prime_encoding import softmin2
from .zeta_metric import empirical_prime_frequencies, zeta_expected_min_overlap


def inverse_softplus(value: float) -> float:
    if value <= 0:
        raise ValueError("inverse_softplus requires a positive value")
    return math.log(math.expm1(value))


class PrimeGating(nn.Module):
    """A gate between adjacent populations of prime-encoded neurons.

    Parameters
    ----------
    rarity_mode:
        ``raw`` implements ``S=2sC`` exactly.  ``zeta_corrected`` subtracts the
        expected capped overlap of independent zeta-distributed integers.
        ``independent`` subtracts the pair-specific product baseline
        ``sum_p a_ip a_jp w_p``.  The corrected modes are controls against the
        exploit that all overlap can be increased uniformly.
    frequency_mode:
        ``zeta`` weights prime overlap by ``log p``.  ``empirical`` replaces
        those weights by normalised empirical rarity ``-log(q_p)``.  ``uniform``
        gives every coefficient index the same weight and is an important
        ablation: it tests whether primes are merely arbitrary labels.
    """

    def __init__(
        self,
        num_primes: int,
        *,
        init_s: float = 1.5,
        init_tau: float = 0.8,
        init_temperature: float = 0.25,
        softmin_temperature: float = 0.03,
        learnable_s: bool = True,
        learnable_tau: bool = True,
        learnable_temperature: bool = False,
        rarity_mode: str = "raw",
        frequency_mode: str = "zeta",
        max_s: float = 3.0,
        detach_frequency: bool = True,
        center_gate_scores: bool = False,
        normalize_gate_scores: bool = False,
    ) -> None:
        super().__init__()
        if init_s <= 1.0:
            raise ValueError("init_s must be greater than one")
        if rarity_mode not in {"raw", "zeta_corrected", "independent"}:
            raise ValueError(f"unknown rarity mode: {rarity_mode}")
        if frequency_mode not in {"zeta", "empirical", "uniform"}:
            raise ValueError(f"unknown frequency mode: {frequency_mode}")
        self.num_primes = int(num_primes)
        self.rarity_mode = rarity_mode
        self.frequency_mode = frequency_mode
        self.max_s = float(max_s)
        self.detach_frequency = bool(detach_frequency)
        self.center_gate_scores = bool(center_gate_scores)
        self.normalize_gate_scores = bool(normalize_gate_scores)
        self.softmin_temperature = float(softmin_temperature)

        alpha = torch.tensor(inverse_softplus(init_s - 1.0), dtype=torch.float32)
        tau = torch.tensor(float(init_tau), dtype=torch.float32)
        temp = torch.tensor(inverse_softplus(init_temperature), dtype=torch.float32)
        self.alpha = nn.Parameter(alpha, requires_grad=learnable_s)
        self.tau = nn.Parameter(tau, requires_grad=learnable_tau)
        self.temperature_raw = nn.Parameter(temp, requires_grad=learnable_temperature)
        self.register_buffer("reference_tau", tau.clone())

    def zeta_s(self) -> torch.Tensor:
        """Learnable zeta exponent in the exact form ``1 + softplus(alpha)``."""
        return 1.0 + torch.nn.functional.softplus(self.alpha)

    def temperature(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.temperature_raw) + 1e-4

    def frequency_weights(
        self,
        pre_coefficients: torch.Tensor,
        post_coefficients: torch.Tensor,
        log_primes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.frequency_mode == "zeta":
            return log_primes, None
        if self.frequency_mode == "uniform":
            return torch.full_like(log_primes, log_primes.mean()), None
        usage = empirical_prime_frequencies(pre_coefficients, post_coefficients)
        if self.detach_frequency:
            usage = usage.detach()
        rarity = -torch.log(usage)
        # Match the first moment of the theoretical weights.  This avoids a
        # trivial scale confound in comparisons between zeta and empirical modes.
        rarity = rarity * (log_primes.mean() / rarity.mean().clamp_min(1e-8))
        return rarity, usage

    def forward(
        self,
        pre_coefficients: torch.Tensor,
        post_coefficients: torch.Tensor,
        log_primes: torch.Tensor,
    ) -> dict[str, torch.Tensor | None]:
        if pre_coefficients.shape[-1] != self.num_primes or post_coefficients.shape[-1] != self.num_primes:
            raise ValueError("coefficient width does not match num_primes")
        weights, usage = self.frequency_weights(pre_coefficients, post_coefficients, log_primes)
        shared = softmin2(
            pre_coefficients.unsqueeze(1),
            post_coefficients.unsqueeze(0),
            self.softmin_temperature,
        )
        overlap = (shared * weights).sum(dim=-1)
        s = self.zeta_s()

        if self.rarity_mode == "raw":
            baseline = torch.zeros_like(overlap)
        elif self.rarity_mode == "zeta_corrected":
            primes = torch.exp(log_primes)
            baseline_scalar = zeta_expected_min_overlap(s, primes, capped_at_one=True)
            baseline = torch.zeros_like(overlap) + baseline_scalar
        else:  # independent
            product = pre_coefficients.unsqueeze(1) * post_coefficients.unsqueeze(0)
            baseline = (product * weights).sum(dim=-1)

        rarity = 2.0 * s * (overlap - baseline)
        # Optional common-mode removal makes uniform increases in coefficients,
        # large prime labels, or s unable to open every gate simultaneously.
        # The uncentered rarity is still returned for exact comparison with the
        # proposed raw formula S=2sC.
        gate_score = rarity - rarity.mean() if self.center_gate_scores else rarity
        if self.normalize_gate_scores:
            gate_score = gate_score / gate_score.std(unbiased=False).clamp_min(1e-6)
        temperature = self.temperature()
        gate_pre_post = torch.sigmoid((gate_score - self.tau) / temperature)
        # torch.nn.Linear.weight is shaped (out, in), so the public gate matrix
        # is transposed relative to the neuron-pair matrix C_ij.
        gate = gate_pre_post.transpose(0, 1).contiguous()
        return {
            "gate": gate,
            "gate_pre_post": gate_pre_post,
            "overlap": overlap,
            "baseline": baseline,
            "rarity": rarity,
            "gate_score": gate_score,
            "s": s,
            "tau": self.tau,
            "temperature": temperature,
            "frequency_weights": weights,
            "empirical_usage": usage,
        }

    def constraint_losses(self) -> dict[str, torch.Tensor]:
        """Penalties for degenerate exploitation of gate hypergeometry.

        These losses do not hard-constrain the exact ``1+softplus(alpha)``
        parameterization.  They make the exploitation measurable and tunable:
        experiments can compare raw exploitable gates with regularized versions.
        """
        s = self.zeta_s()
        return {
            "s_excess": torch.relu(s - self.max_s).square(),
            "tau_drift": (self.tau - self.reference_tau).square(),
            "temperature_floor_violation": torch.relu(torch.tensor(1e-3, device=s.device, dtype=s.dtype) - self.temperature()).square(),
        }


class LearnedDenseGate(nn.Module):
    """Conventional unconstrained learned gate used as a control."""

    def __init__(self, out_features: int, in_features: int, *, init: float = 0.0) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.full((out_features, in_features), float(init)))

    def forward(self) -> torch.Tensor:
        return torch.sigmoid(self.logits)
