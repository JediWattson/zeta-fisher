"""Gated natural-gradient optimizer.

The optimizer solves linear systems rather than explicitly inverting the
metric.  It deliberately implements only the small-dense path needed by the
first falsifiable prototype; diagonal and K-FAC approximations are exposed for
scaling experiments but are not silently substituted for exact Fisher results.
"""

from __future__ import annotations

from typing import Callable, Iterable

import torch
from torch.optim import Optimizer

from .fisher_geometry import stable_solve


def _flatten_gradients(params: list[torch.nn.Parameter]) -> torch.Tensor:
    pieces = []
    for p in params:
        if p.grad is None:
            pieces.append(torch.zeros_like(p).reshape(-1))
        else:
            pieces.append(p.grad.detach().reshape(-1))
    return torch.cat(pieces)


def parameter_aligned_gate_vector(
    model: torch.nn.Module,
    params: Iterable[torch.nn.Parameter],
    gate_matrices: list[torch.Tensor],
    *,
    floor: float = 1e-2,
    default: float = 1.0,
) -> torch.Tensor:
    """Create a parameter-aligned diagonal ``D`` from neuron-pair gates.

    A weight is aligned with its pairwise gate.  A bias is aligned with the mean
    gate entering its corresponding postsynaptic neuron.  Non-synaptic
    parameters receive ``default``.  All values are detached because they define
    a Riemannian cost geometry for the current step; they are not treated as
    part of the first-order objective.
    """
    params = list(params)
    strength: dict[int, torch.Tensor] = {}
    layers = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    for layer, gate in zip(layers, gate_matrices, strict=False):
        detached = gate.detach().clamp_min(float(floor))
        if detached.shape != layer.weight.shape:
            raise ValueError(f"gate shape {tuple(detached.shape)} does not match weight shape {tuple(layer.weight.shape)}")
        strength[id(layer.weight)] = detached
        if layer.bias is not None:
            strength[id(layer.bias)] = detached.mean(dim=1)
    pieces = []
    for p in params:
        aligned = strength.get(id(p))
        if aligned is None:
            pieces.append(torch.full_like(p, float(default)).reshape(-1))
        else:
            pieces.append(aligned.reshape(-1))
    return torch.cat(pieces)


class ZGNGOptimizer(Optimizer):
    """Dense or diagonal gated natural-gradient descent.

    ``variant='precondition'`` implements
    ``(F + lambda D^-1 + eps I) x = grad``.
    ``variant='mask'`` instead multiplies the gradient by a mean-normalized
    gate mask before applying an ungated Fisher preconditioner.  This separation
    is important experimentally: masking and geometric preconditioning are not
    the same intervention.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        *,
        lr: float = 0.05,
        lambda_gate: float = 0.1,
        eps: float = 1e-4,
        gate_floor: float = 1e-2,
        variant: str = "precondition",
        max_step_norm: float | None = 1.0,
    ) -> None:
        if lr <= 0:
            raise ValueError("lr must be positive")
        if eps <= 0:
            raise ValueError("eps must be positive")
        if variant not in {"precondition", "mask"}:
            raise ValueError("variant must be 'precondition' or 'mask'")
        defaults = {
            "lr": float(lr),
            "lambda_gate": float(lambda_gate),
            "eps": float(eps),
            "gate_floor": float(gate_floor),
            "variant": variant,
            "max_step_norm": max_step_norm,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(
        self,
        *,
        fisher: torch.Tensor | None = None,
        diagonal_fisher: torch.Tensor | None = None,
        gate_diag: torch.Tensor | None = None,
        closure: Callable[[], torch.Tensor] | None = None,
    ) -> torch.Tensor | None:
        """Apply one gated natural-gradient step.

        Exactly one of ``fisher`` or ``diagonal_fisher`` should normally be
        supplied.  The method does not compute gradients; call ``backward``
        first.  ``closure`` is evaluated only for API compatibility and does not
        perform a backward pass.
        """
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            params = [p for p in group["params"] if p.requires_grad]
            if not params:
                continue
            grad = _flatten_gradients(params)
            n = grad.numel()
            gate = torch.ones_like(grad) if gate_diag is None else gate_diag.detach().to(device=grad.device, dtype=grad.dtype)
            if gate.numel() != n:
                raise ValueError(f"gate_diag has {gate.numel()} entries, expected {n}")
            gate = gate.clamp_min(group["gate_floor"])

            if diagonal_fisher is not None:
                diag = diagonal_fisher.detach().to(device=grad.device, dtype=grad.dtype)
                if diag.numel() != n:
                    raise ValueError(f"diagonal_fisher has {diag.numel()} entries, expected {n}")
                if group["variant"] == "mask":
                    scaled_grad = grad * (gate / gate.mean().clamp_min(1e-8))
                    direction = scaled_grad / (diag + group["eps"])
                else:
                    denom = diag + group["lambda_gate"] / gate + group["eps"]
                    direction = grad / denom
            elif fisher is not None:
                matrix = fisher.detach().to(device=grad.device, dtype=grad.dtype)
                if matrix.shape != (n, n):
                    raise ValueError(f"fisher shape {tuple(matrix.shape)} does not match parameter vector length {n}")
                matrix = 0.5 * (matrix + matrix.T)
                if group["variant"] == "mask":
                    scaled_grad = grad * (gate / gate.mean().clamp_min(1e-8))
                    metric = matrix + group["eps"] * torch.eye(n, device=matrix.device, dtype=matrix.dtype)
                    direction = stable_solve(metric, scaled_grad)
                else:
                    penalty = group["lambda_gate"] / gate + group["eps"]
                    metric = matrix + torch.diag(penalty)
                    direction = stable_solve(metric, grad)
            else:
                raise ValueError("ZGNGOptimizer.step requires fisher or diagonal_fisher")

            if not torch.isfinite(direction).all():
                raise FloatingPointError("non-finite natural-gradient direction")
            max_step_norm = group.get("max_step_norm")
            if max_step_norm is not None and max_step_norm > 0:
                step_norm = direction.norm()
                if bool(step_norm > max_step_norm):
                    direction = direction * (float(max_step_norm) / step_norm.clamp_min(1e-12))
            offset = 0
            lr = group["lr"]
            for p in params:
                count = p.numel()
                update = direction[offset : offset + count].view_as(p)
                p.add_(update, alpha=-lr)
                offset += count
        return loss

    @torch.no_grad()
    def step_with_directions(self, directions: dict[torch.nn.Parameter, torch.Tensor], *, fallback_scale: float = 0.0) -> None:
        """Apply externally computed blockwise natural directions (for K-FAC).

        Parameters absent from ``directions`` are either left unchanged
        (``fallback_scale=0``) or updated by scaled Euclidean gradients.  This
        explicit fallback makes approximation gaps visible in experiments.
        """
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p in directions:
                    p.add_(directions[p], alpha=-lr)
                elif fallback_scale:
                    p.add_(p.grad, alpha=-lr * fallback_scale)
