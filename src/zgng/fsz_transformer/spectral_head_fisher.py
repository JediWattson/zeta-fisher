"""Per-example attention-head Fisher geometry and spectral-zeta gating operators.

For each transformer layer with ``H`` attention heads, a scalar modulation
parameter ``alpha_i`` (evaluated at ``alpha = 1``) scales head ``i``.  During a
single standard backward pass on a mean-reduced batch loss ``L = (1/B) sum_b l_b``,
a backward tensor hook on the modulated head outputs computes the *exact*
per-example gradients:

    u_{b, i} = d l_b / d alpha_i = B * sum_{t, d} (dL / dH_{b,i,t,d}) * H_tilde_{b,i,t,d}

and updates an exponential moving average of the empirical head Fisher matrix:

    F_batch = (1/B) U^T U in R^{H x H}.

From the detached, bias-corrected EMA Fisher ``F_hat = Q Lambda Q^T``, the
module computes:
  - Regularized spectral zeta function: ``Z_F(s) = sum_i (lambda_i + eps)^{-s}``
  - Bounded spectral filter (low- or high-curvature mode):
        phi_low(lam)  = 1 / (1 + ((lam + eps) / tau)^s)
        phi_high(lam) = 1 - phi_low(lam)
  - Reconstructed spectral gating operator in head coordinates:
        G = Q diag(phi_s(lambda)) Q^T

``Q`` and ``Lambda`` are detached so no expensive higher-order differentiation
occurs, while ``s``, ``tau``, and token routing parameters remain differentiable.
During inference (``eval`` / ``no_grad``), the cached EMA Fisher is used with
zero gradient computation.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as Fnn
from torch import nn


def _inverse_softplus(value: float) -> float:
    if value <= 0.0:
        raise ValueError("inverse_softplus requires a positive value")
    return math.log(math.expm1(value))


class HeadSpectralFisherGate(nn.Module):
    """Attention-head Fisher tracker and spectral-zeta gate for one layer."""

    def __init__(
        self,
        num_heads: int,
        d_model: int,
        *,
        gate_type: str = "spectral_zeta",
        gating_mode: str = "mode_a",
        filter_mode: str = "high_curvature",
        init_s: float = 1.0,
        learnable_s: bool = True,
        init_tau: float = 0.1,
        learnable_tau: bool = True,
        eps: float = 1e-4,
        ema_decay: float = 0.95,
        min_gate: float = 0.05,
        residual_bypass: float = 0.0,
        use_token_routing: bool = True,
        fisher_update_freq: int = 1,
        normalize_spectrum: bool = False,
    ) -> None:
        super().__init__()
        valid_types = {
            "none",
            "learned_gate",
            "fisher_diag",
            "fisher_spectral",
            "spectral_zeta",
            "spectral_zeta_beurling",
        }
        if gate_type not in valid_types:
            raise ValueError(f"unknown gate_type: {gate_type}")
        if gating_mode not in {"mode_a", "mode_b"}:
            raise ValueError(f"unknown gating_mode: {gating_mode}")
        if filter_mode not in {"low_curvature", "high_curvature"}:
            raise ValueError(f"unknown filter_mode: {filter_mode}")
        if not 0.0 <= min_gate < 1.0:
            raise ValueError("min_gate must be in [0, 1)")
        if not 0.0 <= residual_bypass < 1.0:
            raise ValueError("residual_bypass must be in [0, 1)")

        self.num_heads = int(num_heads)
        self.d_model = int(d_model)
        self.gate_type = gate_type
        self.gating_mode = gating_mode
        self.filter_mode = filter_mode
        self.eps = float(eps)
        self.ema_decay = float(ema_decay)
        self.min_gate = float(min_gate)
        self.residual_bypass = float(residual_bypass)
        self.use_token_routing = bool(use_token_routing)
        self.fisher_update_freq = max(1, int(fisher_update_freq))
        self.normalize_spectrum = bool(normalize_spectrum)

        # Modulation parameter alpha_i (evaluated at 1.0; kept constant while
        # exact per-example gradients w.r.t. alpha are captured via hook).
        self.register_buffer("alpha", torch.ones(self.num_heads))

        # Cached EMA empirical head Fisher matrix and step counter.
        self.register_buffer("fisher_ema", torch.eye(self.num_heads) * float(init_tau))
        self.register_buffer("fisher_steps", torch.tensor(0, dtype=torch.long))
        self.register_buffer("cached_eigenvalues", torch.full((self.num_heads,), float(init_tau)))
        self.register_buffer("cached_eigenvectors", torch.eye(self.num_heads))
        self._forward_count = 0
        self._track_fisher = True

        # Spectral filter parameters (s fixed at 1.0 for fisher_spectral control).
        s_trainable = learnable_s and gate_type in {"spectral_zeta", "spectral_zeta_beurling", "fisher_diag"}
        tau_trainable = learnable_tau and gate_type in {
            "fisher_diag",
            "fisher_spectral",
            "spectral_zeta",
            "spectral_zeta_beurling",
        }
        s_val = 1.0 if gate_type == "fisher_spectral" else float(init_s)
        self.s_raw = nn.Parameter(
            torch.tensor(_inverse_softplus(max(s_val, 1e-3)), dtype=torch.float32),
            requires_grad=s_trainable,
        )
        self.tau_raw = nn.Parameter(
            torch.tensor(_inverse_softplus(max(float(init_tau), 1e-5)), dtype=torch.float32),
            requires_grad=tau_trainable,
        )

        # Token-dependent learned routing projection (zero-initialized so
        # initial gates start cleanly from the spectral prior or 0.5).
        if gate_type == "learned_gate" or (use_token_routing and gate_type != "none"):
            self.router = nn.Linear(d_model, num_heads)
            nn.init.zeros_(self.router.weight)
            nn.init.zeros_(self.router.bias)
        else:
            self.router = None

        # Last-pass diagnostics (detached floats/tensors for inspection)
        self.last_gate_mean: torch.Tensor | None = None
        self.last_operator: torch.Tensor | None = None
        self.last_executed_heads: int = self.num_heads

    def spectral_s(self) -> torch.Tensor:
        if self.gate_type == "fisher_spectral":
            return torch.ones((), device=self.s_raw.device, dtype=self.s_raw.dtype)
        return Fnn.softplus(self.s_raw) + 1e-3

    def spectral_tau(self) -> torch.Tensor:
        return Fnn.softplus(self.tau_raw) + 1e-6

    def current_fisher(self) -> torch.Tensor:
        """Return detached bias-corrected empirical head Fisher matrix."""
        steps = int(self.fisher_steps.item())
        if steps == 0:
            return self.fisher_ema.detach()
        bc = 1.0 - (self.ema_decay ** steps)
        mat = self.fisher_ema.detach() / max(bc, 1e-8)
        return 0.5 * (mat + mat.T)

    @torch.no_grad()
    def _update_fisher_ema(self, batch_fisher: torch.Tensor) -> None:
        sym = 0.5 * (batch_fisher + batch_fisher.T)
        if not torch.isfinite(sym).all():
            return
        steps = int(self.fisher_steps.item())
        if steps == 0:
            self.fisher_ema.copy_((1.0 - self.ema_decay) * sym)
        else:
            self.fisher_ema.mul_(self.ema_decay).add_(sym, alpha=1.0 - self.ema_decay)
        self.fisher_steps.add_(1)
        f_hat = self.current_fisher()
        evals, evecs = torch.linalg.eigh(f_hat)
        self.cached_eigenvalues.copy_(evals.clamp_min(0.0))
        self.cached_eigenvectors.copy_(evecs)

    def spectral_zeta(self, s: float | torch.Tensor | None = None) -> torch.Tensor:
        """Regularized spectral zeta ``Z_F(s) = sum_i (lambda_i + eps)^{-s}``."""
        s_val = self.spectral_s() if s is None else torch.as_tensor(s, device=self.cached_eigenvalues.device, dtype=self.cached_eigenvalues.dtype)
        lam = self.cached_eigenvalues.detach().clamp_min(0.0) + self.eps
        return lam.pow(-s_val).sum()

    def spectral_filter(self, values: torch.Tensor) -> torch.Tensor:
        """Bounded smooth spectral filter ``phi_s(lambda) in (0, 1)``.

        When ``normalize_spectrum=True``, shifted eigenvalues ``lambda + eps``
        are divided by their detached mean so the filter threshold ``tau`` is
        dimensionless and scale-invariant across layers and tasks.
        """
        s = self.spectral_s()
        tau = self.spectral_tau()
        shifted = values.clamp_min(0.0) + self.eps
        if self.normalize_spectrum:
            scale = shifted.mean().detach().clamp_min(self.eps)
            shifted = shifted / scale
        ratio = (shifted / tau).clamp_min(1e-12)
        # Compute in log-space for numerical stability across wide exponent/eigenvalue ranges
        log_term = (s * torch.log(ratio)).clamp(-40.0, 40.0)
        phi_low = torch.sigmoid(-log_term)  # == 1 / (1 + ratio^s)
        if self.filter_mode == "low_curvature":
            return phi_low
        return 1.0 - phi_low  # == ratio^s / (1 + ratio^s)

    def spectral_operator(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reconstruct ``G = Q diag(phi_s(lambda)) Q^T`` from cached detached eigensystem."""
        evals = self.cached_eigenvalues.detach().clone()
        evecs = self.cached_eigenvectors.detach().clone()
        phi = self.spectral_filter(evals)
        operator = (evecs * phi.unsqueeze(0)) @ evecs.T
        operator = 0.5 * (operator + operator.T)
        return operator, phi, evals

    def static_head_prior(self) -> torch.Tensor:
        """Per-head static spectral gate prior in ``[min_gate, 1]`` (for inference/diagnostics)."""
        if self.gate_type == "none":
            return torch.ones(self.num_heads, device=self.alpha.device, dtype=self.alpha.dtype)
        if self.gate_type == "learned_gate":
            return torch.full((self.num_heads,), 0.5, device=self.alpha.device, dtype=self.alpha.dtype)
        if self.gate_type == "fisher_diag":
            diag_f = torch.diagonal(self.current_fisher()).clamp_min(0.0)
            raw = self.spectral_filter(diag_f)
        else:
            op, _, _ = self.spectral_operator()
            raw = torch.diagonal(op).clamp(1e-5, 1.0 - 1e-5)
        return self.min_gate + (1.0 - self.min_gate) * raw

    def active_head_mask(self, sparse_threshold: float = 0.0) -> torch.Tensor:
        """Boolean mask of heads to execute under optional sparse inference."""
        if sparse_threshold <= 0.0 or self.training or self.gate_type == "none":
            return torch.ones(self.num_heads, dtype=torch.bool, device=self.alpha.device)
        with torch.no_grad():
            prior = self.static_head_prior()
            mask = prior >= float(sparse_threshold)
            if not bool(mask.any()):
                # Always keep the strongest head to prevent degenerate zero output
                mask[int(prior.argmax().item())] = True
            return mask

    def attach_fisher_hook(self, raw_head_out: torch.Tensor, gated_head_out: torch.Tensor) -> torch.Tensor:
        """Attach single-pass exact per-example ``alpha`` Fisher hook during training."""
        if not (self.training and torch.is_grad_enabled() and self._track_fisher):
            return gated_head_out
        self._forward_count += 1
        if (self._forward_count - 1) % self.fisher_update_freq != 0:
            return gated_head_out
        if not gated_head_out.requires_grad:
            return gated_head_out

        # Modulate by alpha (= 1.0).  By chain rule, d l_b / d alpha_i equals
        # B * sum_{t,d} (dL / d(mod_out)[b,i,t,d]) * gated_head_out[b,i,t,d].
        modulated = gated_head_out * self.alpha.view(1, self.num_heads, 1, 1)
        detached_h = gated_head_out.detach()

        def _hook(grad: torch.Tensor) -> None:
            bsz = float(max(grad.shape[0], 1))
            per_example = (grad.detach() * detached_h).sum(dim=(2, 3)) * bsz  # (B, H)
            batch_fisher = (per_example.T @ per_example) / bsz
            self._update_fisher_ema(batch_fisher)

        modulated.register_hook(_hook)
        del raw_head_out
        return modulated

    def forward(
        self,
        head_out: torch.Tensor,
        x_norm: torch.Tensor,
        *,
        executed_heads: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply head gating to ``head_out`` shaped ``(B, H, T, d_h)``.

        Returns ``(gated_head_out, effective_gate_per_head_bt)`` where the
        second tensor has shape ``(B, T, H)`` and lies in ``[0, 1]``.
        """
        bsz, n_heads, seq_len, _ = head_out.shape
        self.last_executed_heads = self.num_heads if executed_heads is None else int(executed_heads)

        if self.gate_type == "none":
            ones = torch.ones(bsz, seq_len, n_heads, device=head_out.device, dtype=head_out.dtype)
            self.last_gate_mean = ones.detach().mean(dim=(0, 1))
            self.last_operator = torch.eye(n_heads, device=head_out.device, dtype=head_out.dtype)
            return self.attach_fisher_hook(head_out, head_out), ones

        route_logits = self.router(x_norm) if self.router is not None else torch.zeros(
            bsz, seq_len, n_heads, device=head_out.device, dtype=head_out.dtype
        )

        if self.gate_type == "learned_gate":
            gates = self.min_gate + (1.0 - self.min_gate) * torch.sigmoid(route_logits)
            gated = head_out * gates.permute(0, 2, 1).unsqueeze(-1)
            if self.residual_bypass > 0.0:
                gated = self.residual_bypass * head_out + (1.0 - self.residual_bypass) * gated
            self.last_gate_mean = gates.detach().mean(dim=(0, 1))
            self.last_operator = torch.diag(self.last_gate_mean)
            return self.attach_fisher_hook(head_out, gated), gates

        if self.gate_type == "fisher_diag":
            diag_f = torch.diagonal(self.current_fisher()).detach().clone().clamp_min(0.0)
            phi_diag = self.spectral_filter(diag_f).clamp(1e-5, 1.0 - 1e-5)
            prior_logits = torch.logit(phi_diag).view(1, 1, n_heads)
            gates = self.min_gate + (1.0 - self.min_gate) * torch.sigmoid(prior_logits + route_logits)
            gated = head_out * gates.permute(0, 2, 1).unsqueeze(-1)
            if self.residual_bypass > 0.0:
                gated = self.residual_bypass * head_out + (1.0 - self.residual_bypass) * gated
            self.last_gate_mean = gates.detach().mean(dim=(0, 1))
            self.last_operator = torch.diag(phi_diag.detach())
            return self.attach_fisher_hook(head_out, gated), gates

        # Full spectral operator G = Q diag(phi_s(lambda)) Q^T
        operator, _, _ = self.spectral_operator()
        self.last_operator = operator.detach()

        if self.gating_mode == "mode_a":
            diag_op = torch.diagonal(operator).clamp(1e-5, 1.0 - 1e-5)
            prior_logits = torch.logit(diag_op).view(1, 1, n_heads)
            gates = self.min_gate + (1.0 - self.min_gate) * torch.sigmoid(prior_logits + route_logits)
            gated = head_out * gates.permute(0, 2, 1).unsqueeze(-1)
            if self.residual_bypass > 0.0:
                gated = self.residual_bypass * head_out + (1.0 - self.residual_bypass) * gated
            self.last_gate_mean = gates.detach().mean(dim=(0, 1))
            return self.attach_fisher_hook(head_out, gated), gates

        # Mode B — Collective spectral gating: apply full G across heads
        token_gates = self.min_gate + (1.0 - self.min_gate) * torch.sigmoid(route_logits)
        routed = head_out * token_gates.permute(0, 2, 1).unsqueeze(-1)  # (B, H, T, d_h)
        mixed = torch.einsum("ij,bjtd->bitd", operator, routed)
        # Ensure minimum self-preservation floor so collective mixing cannot zero a head completely
        collective = self.min_gate * routed + (1.0 - self.min_gate) * mixed
        if self.residual_bypass > 0.0:
            gated = self.residual_bypass * head_out + (1.0 - self.residual_bypass) * collective
        else:
            gated = collective
        eff_diag = (self.min_gate + (1.0 - self.min_gate) * torch.diagonal(operator).clamp(0.0, 1.0)).view(1, 1, n_heads)
        eff_gates = (token_gates * eff_diag).clamp(0.0, 1.0)
        self.last_gate_mean = eff_gates.detach().mean(dim=(0, 1))
        return self.attach_fisher_hook(head_out, gated), eff_gates

    def spectral_metrics(self) -> dict[str, Any]:
        """Summary diagnostics for logging, visualization, and optimizer sharing."""
        f_hat = self.current_fisher()
        evals = self.cached_eigenvalues.detach().clamp_min(0.0)
        total = evals.sum().clamp_min(1e-12)
        probs = evals / total
        entropy = -(probs.clamp_min(1e-12) * torch.log(probs.clamp_min(1e-12))).sum()
        eff_rank = float(torch.exp(entropy))
        diag_energy = torch.diagonal(f_hat).square().sum()
        total_energy = f_hat.square().sum().clamp_min(1e-12)
        offdiag_ratio = float(1.0 - diag_energy / total_energy)

        gate_vec = (
            self.last_gate_mean.detach()
            if self.last_gate_mean is not None
            else self.static_head_prior().detach()
        )
        g_norm = gate_vec / gate_vec.sum().clamp_min(1e-12)
        gate_entropy = float(-(g_norm.clamp_min(1e-12) * torch.log(g_norm.clamp_min(1e-12))).sum())
        return {
            "s": float(self.spectral_s().detach().cpu()),
            "tau": float(self.spectral_tau().detach().cpu()),
            "effective_spectral_rank": eff_rank,
            "fisher_offdiag_energy_ratio": offdiag_ratio,
            "fisher_trace": float(evals.sum().cpu()),
            "gate_entropy": gate_entropy,
            "mean_gate": float(gate_vec.mean().cpu()),
            "min_gate_observed": float(gate_vec.min().cpu()),
            "max_gate_observed": float(gate_vec.max().cpu()),
            "executed_heads": self.last_executed_heads,
            "total_heads": self.num_heads,
            "fisher_matrix": f_hat.cpu().tolist(),
            "eigenvalues": evals.cpu().tolist(),
            "gate_per_head": gate_vec.cpu().tolist(),
        }
