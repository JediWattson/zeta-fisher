"""Scalable Kronecker-factored Spectral-Zeta Optimizer (K-FAC F^{-s}).

For a linear layer ``l`` with augmented input covariance ``A_l`` and
pre-activation gradient covariance ``G_l``, the Kronecker-factored Fisher block
is ``F_l = G_l kron A_l``.  Because eigenvalues of a Kronecker product multiply
(``lambda_{ij} = gamma_i * alpha_j``), the spectral zeta function and its
curvature factor *exactly* without ever materializing ``F_l``:

    log zeta_{G kron A}(s) = log zeta_G(s) + log zeta_A(s)
    g_{G kron A}(s)        = g_G(s) + g_A(s) = Var_{p_s^G}[log gamma] + Var_{p_s^A}[log alpha]

This gives a scalable O(d_in^3 + d_out^3) tempered natural-gradient update:

    P_l = Q_G diag(gamma_tilde^{-s_l}) (Q_G^T grad_W_tilde Q_A) diag(alpha_tilde^{-s_l}) Q_A^T

where ``s_l in [min_s, max_s]`` can either be fixed (``s=1.0`` standard K-FAC,
``s=0.5`` Shampoo-style square-root K-FAC, ``s=0.75`` intermediate) or adapted
per layer from the exact factorized spectral curvature ``g_{F_l}(0)`` so that
ill-conditioned layers automatically temper while well-conditioned layers take
full natural-gradient steps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn
from torch.optim import Optimizer

from .fisher_geometry import symmetrize
from .spectral_zeta import spectral_zeta_stats


def kronecker_spectral_zeta_stats(
    eig_g: torch.Tensor,
    eig_a: torch.Tensor,
    s: float = 0.0,
    *,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Exact spectral zeta statistics of ``G kron A`` from factor eigenvalues."""
    sg = spectral_zeta_stats(eig_g, s=s, eps=eps)
    sa = spectral_zeta_stats(eig_a, s=s, eps=eps)
    entropy = sg["spectral_entropy"] + sa["spectral_entropy"]
    return {
        "log_spectral_zeta": sg["log_spectral_zeta"] + sa["log_spectral_zeta"],
        "spectral_zeta_curvature": sg["spectral_zeta_curvature"] + sa["spectral_zeta_curvature"],
        "spectral_entropy": entropy,
        "effective_rank": float(math.exp(min(entropy, 700.0))),
        "g_curvature": sg["spectral_zeta_curvature"],
        "a_curvature": sa["spectral_zeta_curvature"],
    }


def adaptive_kronecker_exponent(
    eig_g: torch.Tensor,
    eig_a: torch.Tensor,
    *,
    target_log_spread: float = 1.5,
    min_s: float = 0.35,
    max_s: float = 1.0,
    eps: float = 1e-12,
) -> tuple[float, dict[str, float]]:
    """Choose layer exponent ``s_l`` from the exact Kronecker spectral log-spread.

    Applying ``(G kron A)^{-s}`` produces preconditioning multipliers whose
    log-standard-deviation is ``s * sqrt(g_G(0) + g_A(0))``.  Setting
    ``s_l = clip(target_log_spread / sqrt(g_G(0) + g_A(0)), min_s, max_s)``
    keeps spectral amplification bounded on ill-conditioned layers while
    recovering full K-FAC (``s=1``) on well-conditioned layers.
    """
    stats = kronecker_spectral_zeta_stats(eig_g, eig_a, s=0.0, eps=eps)
    std_log = math.sqrt(max(stats["spectral_zeta_curvature"], 1e-12))
    raw_s = float(target_log_spread) / std_log
    s = min(max(raw_s, float(min_s)), float(max_s))
    stats["adaptive_s"] = s
    return s, stats


@dataclass
class _LayerKFACState:
    a_ema: torch.Tensor
    g_ema: torch.Tensor
    q_a: torch.Tensor | None = None
    eig_a: torch.Tensor | None = None
    q_g: torch.Tensor | None = None
    eig_g: torch.Tensor | None = None
    s_value: float = 1.0
    last_stats: dict[str, float] | None = None


class KFACSpectralZetaOptimizer(Optimizer):
    """EMA K-FAC optimizer with exact factorized spectral-zeta tempering.

    Parameters
    ----------
    model:
        Module containing ``nn.Linear`` layers whose forward inputs and
        backward pre-activation gradients are captured via hooks.
    lr:
        Step size.
    s:
        Fixed spectral exponent when ``adaptive=False`` (``1.0`` = K-FAC,
        ``0.5`` = square-root / Shampoo-style K-FAC).
    adaptive:
        If true, choose per-layer ``s_l`` from ``g_{G_l}(0) + g_{A_l}(0)``.
    target_log_spread:
        Target log-standard-deviation of preconditioning multipliers for
        adaptive tempering.
    damping:
        Tikhonov damping ``eps`` applied via Martens-Grosse factored damping
        ``eps_A = pi * sqrt(eps)``, ``eps_G = sqrt(eps) / pi`` (or symmetric
        ``sqrt(eps)`` when ``factored_damping=False``).
    ema_decay:
        Exponential moving average decay for ``A`` and ``G`` covariances.
    eig_update_freq:
        Steps between eigendecomposition refreshes.
    kl_clip:
        Global Martens-Grosse KL trust-region clip ``eta^2 <g, P> <= kl_clip``.
        Set to ``None`` to disable.
    momentum:
        Heavy-ball momentum on preconditioned directions.
    weight_decay:
        Decoupled weight decay (AdamW-style) applied directly to weights.
    loss_reduction:
        ``'mean'`` (default PyTorch ``cross_entropy``) scales backward
        ``grad_output`` by batch size ``B`` so ``G_batch`` is batch-size
        invariant.  Use ``'sum'`` if the loss is unaveraged.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 0.05,
        s: float = 1.0,
        adaptive: bool = False,
        target_log_spread: float = 1.5,
        min_s: float = 0.35,
        max_s: float = 1.0,
        damping: float = 1e-2,
        factored_damping: bool = True,
        ema_decay: float = 0.95,
        eig_update_freq: int = 1,
        kl_clip: float | None = 1e-2,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        loss_reduction: str = "mean",
        grafting: str = "none",
        betas: tuple[float, float] = (0.9, 0.999),
        adam_eps: float = 1e-8,
    ) -> None:
        if lr <= 0:
            raise ValueError("lr must be positive")
        if damping <= 0:
            raise ValueError("damping must be positive")
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError("ema_decay must be in [0, 1)")
        if eig_update_freq < 1:
            raise ValueError("eig_update_freq must be >= 1")
        if loss_reduction not in {"mean", "sum"}:
            raise ValueError("loss_reduction must be 'mean' or 'sum'")
        if grafting not in {"none", "adam"}:
            raise ValueError("grafting must be 'none' or 'adam'")

        self.model = model
        self.linear_layers: list[nn.Linear] = [m for m in model.modules() if isinstance(m, nn.Linear)]
        if not self.linear_layers:
            raise ValueError("KFACSpectralZetaOptimizer requires at least one nn.Linear layer")

        defaults = {
            "lr": float(lr),
            "s": float(s),
            "adaptive": bool(adaptive),
            "target_log_spread": float(target_log_spread),
            "min_s": float(min_s),
            "max_s": float(max_s),
            "damping": float(damping),
            "factored_damping": bool(factored_damping),
            "ema_decay": float(ema_decay),
            "eig_update_freq": int(eig_update_freq),
            "kl_clip": kl_clip,
            "momentum": float(momentum),
            "weight_decay": float(weight_decay),
            "grafting": grafting,
            "betas": (float(betas[0]), float(betas[1])),
            "adam_eps": float(adam_eps),
        }
        super().__init__(model.parameters(), defaults)

        self.loss_reduction = loss_reduction
        self._step_count = 0
        self._capture_enabled = True
        self._batch_a: dict[nn.Linear, torch.Tensor] = {}
        self._batch_g: dict[nn.Linear, torch.Tensor] = {}
        self._kfac: dict[nn.Linear, _LayerKFACState] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self.last_stats: dict[str, float] = {}

        for layer in self.linear_layers:
            self._handles.append(layer.register_forward_hook(self._forward_hook))
            self._handles.append(layer.register_full_backward_hook(self._backward_hook))

    def _forward_hook(self, module: nn.Linear, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        del output
        if not self._capture_enabled or not torch.is_grad_enabled():
            return
        x = inputs[0].detach()
        if x.ndim > 2:
            x = x.reshape(-1, x.shape[-1])
        self._batch_a[module] = x

    def _backward_hook(
        self,
        module: nn.Linear,
        grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> None:
        del grad_input
        if not self._capture_enabled or grad_output[0] is None:
            return
        g = grad_output[0].detach()
        if g.ndim > 2:
            g = g.reshape(-1, g.shape[-1])
        self._batch_g[module] = g

    def set_capture(self, enabled: bool) -> None:
        self._capture_enabled = bool(enabled)

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> "KFACSpectralZetaOptimizer":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _update_covariances(self, decay: float) -> None:
        for layer in self.linear_layers:
            if layer not in self._batch_a or layer not in self._batch_g:
                continue
            a = self._batch_a[layer]
            g = self._batch_g[layer]
            batch_size = float(max(a.shape[0], 1))
            if layer.bias is not None:
                ones = torch.ones(a.shape[0], 1, device=a.device, dtype=a.dtype)
                a_aug = torch.cat([a, ones], dim=1)
            else:
                a_aug = a
            a_cov = (a_aug.T @ a_aug) / batch_size
            # When loss_reduction == 'mean', PyTorch divides grad_output by B,
            # so per-sample pre-activation gradients are B * g and their mean
            # outer product is (1/B) (B g)^T (B g) = B * (g^T g).
            if self.loss_reduction == "mean":
                g_cov = (g.T @ g) * batch_size
            else:
                g_cov = (g.T @ g) / batch_size

            if layer not in self._kfac:
                self._kfac[layer] = _LayerKFACState(
                    a_ema=(1.0 - decay) * a_cov,
                    g_ema=(1.0 - decay) * g_cov,
                )
            else:
                state = self._kfac[layer]
                state.a_ema.mul_(decay).add_(a_cov, alpha=1.0 - decay)
                state.g_ema.mul_(decay).add_(g_cov, alpha=1.0 - decay)

    def _refresh_eigensystems(self, group: dict, bias_correction: float) -> None:
        damping = group["damping"]
        factored = group["factored_damping"]
        for layer, state in self._kfac.items():
            a_hat = symmetrize(state.a_ema / bias_correction)
            g_hat = symmetrize(state.g_ema / bias_correction)
            eig_a_raw, q_a = torch.linalg.eigh(a_hat)
            eig_g_raw, q_g = torch.linalg.eigh(g_hat)
            eig_a_pos = eig_a_raw.clamp_min(0.0)
            eig_g_pos = eig_g_raw.clamp_min(0.0)

            sqrt_d = math.sqrt(damping)
            if factored:
                a_norm = float(eig_a_pos.mean().clamp_min(1e-12))
                g_norm = float(eig_g_pos.mean().clamp_min(1e-12))
                pi = math.sqrt(a_norm / g_norm)
                pi = min(max(pi, 1e-3), 1e3)
                d_a = sqrt_d * pi
                d_g = sqrt_d / pi
            else:
                d_a = sqrt_d
                d_g = sqrt_d

            state.q_a = q_a
            state.q_g = q_g
            state.eig_a = eig_a_pos + d_a
            state.eig_g = eig_g_pos + d_g

            if group["adaptive"]:
                s_l, stats = adaptive_kronecker_exponent(
                    state.eig_g,
                    state.eig_a,
                    target_log_spread=group["target_log_spread"],
                    min_s=group["min_s"],
                    max_s=group["max_s"],
                )
            else:
                s_l = group["s"]
                stats = kronecker_spectral_zeta_stats(state.eig_g, state.eig_a, s=s_l)
                stats["adaptive_s"] = s_l
            state.s_value = s_l
            state.last_stats = stats

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]
        self._step_count += 1
        decay = group["ema_decay"]
        bias_correction = 1.0 - (decay ** self._step_count)
        self._update_covariances(decay)

        should_refresh = (
            self._step_count == 1
            or (self._step_count - 1) % group["eig_update_freq"] == 0
            or any(state.q_a is None for state in self._kfac.values())
        )
        if should_refresh:
            self._refresh_eigensystems(group, bias_correction)

        grafting = group["grafting"]
        beta1, beta2 = group["betas"]
        adam_eps = group["adam_eps"]
        adam_dirs: dict[int, torch.Tensor] = {}
        first_moments: dict[int, torch.Tensor] = {}

        if grafting == "adam":
            bc1 = 1.0 - (beta1 ** self._step_count)
            bc2 = 1.0 - (beta2 ** self._step_count)
            for param in group["params"]:
                if param.grad is None:
                    continue
                g_det = param.grad.detach()
                pstate = self.state[param]
                exp_avg = pstate.get("exp_avg")
                exp_avg_sq = pstate.get("exp_avg_sq")
                if exp_avg is None:
                    exp_avg = torch.zeros_like(g_det)
                    exp_avg_sq = torch.zeros_like(g_det)
                    pstate["exp_avg"] = exp_avg
                    pstate["exp_avg_sq"] = exp_avg_sq
                exp_avg.mul_(beta1).add_(g_det, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(g_det, g_det, value=1.0 - beta2)
                m_hat = exp_avg / bc1
                v_hat = exp_avg_sq / bc2
                first_moments[id(param)] = m_hat
                adam_dirs[id(param)] = m_hat / (v_hat.sqrt() + adam_eps)

        updates: dict[torch.nn.Parameter, torch.Tensor] = {}
        handled_ids: set[int] = set()
        kl_sum = 0.0

        for layer in self.linear_layers:
            if layer.weight.grad is None:
                continue
            state = self._kfac.get(layer)
            if state is None or state.q_a is None or state.q_g is None or state.eig_a is None or state.eig_g is None:
                continue

            has_bias = layer.bias is not None and layer.bias.grad is not None
            w_grad = first_moments[id(layer.weight)] if grafting == "adam" else layer.weight.grad
            if has_bias:
                b_grad = first_moments[id(layer.bias)] if grafting == "adam" else layer.bias.grad
                grad_aug = torch.cat([w_grad, b_grad.unsqueeze(1)], dim=1)
            else:
                grad_aug = w_grad

            s_l = state.s_value
            inv_g = state.eig_g.pow(-s_l)
            inv_a = state.eig_a.pow(-s_l)
            projected = state.q_g.T @ grad_aug @ state.q_a
            scaled = projected * inv_g.unsqueeze(1) * inv_a.unsqueeze(0)
            precond = state.q_g @ scaled @ state.q_a.T

            if not torch.isfinite(precond).all():
                raise FloatingPointError("non-finite K-FAC spectral-zeta preconditioned direction")

            if grafting == "adam":
                if has_bias:
                    adam_aug = torch.cat([adam_dirs[id(layer.weight)], adam_dirs[id(layer.bias)].unsqueeze(1)], dim=1)
                else:
                    adam_aug = adam_dirs[id(layer.weight)]
                precond_norm = precond.norm()
                adam_norm = adam_aug.norm()
                if float(precond_norm) > 1e-12:
                    precond = precond * (adam_norm / precond_norm)
                else:
                    precond = adam_aug
            else:
                kl_sum += float((grad_aug * precond).sum().clamp_min(0.0))

            if has_bias:
                updates[layer.weight] = precond[:, :-1]
                updates[layer.bias] = precond[:, -1]
                handled_ids.add(id(layer.weight))
                handled_ids.add(id(layer.bias))
            else:
                updates[layer.weight] = precond
                handled_ids.add(id(layer.weight))

        # Fallback for any non-Linear trainable parameters (e.g. Embedding, LayerNorm)
        for param in group["params"]:
            if param.grad is not None and id(param) not in handled_ids:
                if grafting == "adam":
                    updates[param] = adam_dirs[id(param)]
                else:
                    updates[param] = param.grad.detach()
                    kl_sum += float(param.grad.detach().square().sum())

        lr = group["lr"]
        kl_clip = group["kl_clip"]
        if grafting == "none" and kl_clip is not None and kl_sum > 0.0:
            nu = min(1.0, math.sqrt(float(kl_clip) / (lr * lr * kl_sum + 1e-16)))
        else:
            nu = 1.0

        momentum = group["momentum"]
        weight_decay = group["weight_decay"]

        for param, direction in updates.items():
            step_dir = direction * nu
            if grafting == "none" and momentum > 0.0:
                pstate = self.state[param]
                buf = pstate.get("momentum_buffer")
                if buf is None:
                    buf = step_dir.clone()
                    pstate["momentum_buffer"] = buf
                else:
                    buf.mul_(momentum).add_(step_dir)
                step_dir = buf
            if weight_decay > 0.0 and param.ndim >= 2:
                param.mul_(1.0 - lr * weight_decay)
            param.add_(step_dir, alpha=-lr)

        # Aggregate layer spectral-zeta diagnostics
        s_vals = [st.s_value for st in self._kfac.values()]
        curvs = [st.last_stats["spectral_zeta_curvature"] for st in self._kfac.values() if st.last_stats]
        eff_ranks = [st.last_stats["effective_rank"] for st in self._kfac.values() if st.last_stats]
        self.last_stats = {
            "kfac_s_mean": float(sum(s_vals) / len(s_vals)) if s_vals else group["s"],
            "kfac_s_min": float(min(s_vals)) if s_vals else group["s"],
            "kfac_s_max": float(max(s_vals)) if s_vals else group["s"],
            "kfac_spectral_curvature_mean": float(sum(curvs) / len(curvs)) if curvs else 0.0,
            "kfac_effective_rank_mean": float(sum(eff_ranks) / len(eff_ranks)) if eff_ranks else 0.0,
            "kfac_kl_scale": float(nu),
        }
        self._batch_a.clear()
        self._batch_g.clear()
        return loss
