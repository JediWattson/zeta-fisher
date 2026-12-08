"""Neural-network Fisher geometry.

The matrices in this module are Fisher information matrices of the neural
network's predictive distribution with respect to its trainable weights.  They
are distinct from the scalar zeta Fisher metric in :mod:`zgng.zeta_metric`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

import torch
import torch.nn.functional as Fnn
from torch import nn


def trainable_parameters(params: Iterable[torch.nn.Parameter]) -> list[torch.nn.Parameter]:
    unique: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for p in params:
        if p.requires_grad and id(p) not in seen:
            unique.append(p)
            seen.add(id(p))
    return unique


def flatten_like(grads: Iterable[torch.Tensor | None], params: list[torch.nn.Parameter]) -> torch.Tensor:
    pieces = []
    for grad, param in zip(grads, params, strict=True):
        if grad is None:
            pieces.append(torch.zeros_like(param).reshape(-1))
        else:
            pieces.append(grad.detach().reshape(-1))
    return torch.cat(pieces) if pieces else torch.empty(0)


def _validate_params(params: Iterable[torch.nn.Parameter]) -> list[torch.nn.Parameter]:
    result = trainable_parameters(params)
    if not result:
        raise ValueError("at least one trainable parameter is required")
    return result


def _classification_log_probs(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    logits = model(x.unsqueeze(0))
    if logits.ndim == 1:
        logits = logits.unsqueeze(0)
    if logits.shape[-1] < 2:
        raise ValueError("Fisher estimation currently expects at least two logits")
    return torch.log_softmax(logits, dim=-1)


@torch.enable_grad()
def exact_fisher(
    model: nn.Module,
    inputs: torch.Tensor,
    params: Iterable[torch.nn.Parameter],
    *,
    max_samples: int | None = None,
) -> torch.Tensor:
    """Exact predictive Fisher matrix over an empirical input batch.

    ``F = E_{x~batch} E_{y~p_theta(.|x)} [grad log p_theta(y|x) grad^T]``.

    This is feasible only for small networks because each sample/class pair
    requires one backward traversal.  The implementation deliberately uses a
    loop so its semantics are transparent and easy to test.
    """
    params = _validate_params(params)
    n_params = sum(p.numel() for p in params)
    device = next(model.parameters()).device
    dtype = params[0].dtype
    fisher = torch.zeros(n_params, n_params, device=device, dtype=dtype)
    selected = inputs if max_samples is None else inputs[:max_samples]
    if selected.shape[0] == 0:
        raise ValueError("inputs must not be empty")

    for x in selected:
        log_probs = _classification_log_probs(model, x)
        probs = torch.exp(log_probs).detach()
        num_classes = log_probs.shape[-1]
        for class_index in range(num_classes):
            retain = class_index + 1 < num_classes
            grads = torch.autograd.grad(
                log_probs[0, class_index],
                params,
                retain_graph=retain,
                allow_unused=True,
            )
            vector = flatten_like(grads, params)
            fisher = fisher + probs[0, class_index] * torch.outer(vector, vector)
    return fisher / float(selected.shape[0])


@torch.enable_grad()
def exact_fisher_diagonal(
    model: nn.Module,
    inputs: torch.Tensor,
    params: Iterable[torch.nn.Parameter],
    *,
    max_samples: int | None = None,
) -> torch.Tensor:
    matrix = exact_fisher(model, inputs, params, max_samples=max_samples)
    return torch.diagonal(matrix).clone()


@torch.enable_grad()
def empirical_fisher(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    params: Iterable[torch.nn.Parameter],
    *,
    diagonal: bool = False,
    max_samples: int | None = None,
) -> torch.Tensor:
    """Empirical Fisher using observed labels rather than model-sampled labels.

    This is computationally cheaper but is not the same statistical object as
    the exact predictive Fisher.  Benchmarks therefore label it separately.
    """
    params = _validate_params(params)
    n_params = sum(p.numel() for p in params)
    device = next(model.parameters()).device
    dtype = params[0].dtype
    shape = (n_params,) if diagonal else (n_params, n_params)
    fisher = torch.zeros(*shape, device=device, dtype=dtype)
    selected_x = inputs if max_samples is None else inputs[:max_samples]
    selected_y = targets if max_samples is None else targets[:max_samples]
    for x, y in zip(selected_x, selected_y, strict=True):
        log_probs = _classification_log_probs(model, x)
        grads = torch.autograd.grad(log_probs[0, y], params, allow_unused=True)
        vector = flatten_like(grads, params)
        if diagonal:
            fisher = fisher + vector.square()
        else:
            fisher = fisher + torch.outer(vector, vector)
    return fisher / float(selected_x.shape[0])


def symmetrize(matrix: torch.Tensor) -> torch.Tensor:
    return 0.5 * (matrix + matrix.T)


def stable_solve(matrix: torch.Tensor, rhs: torch.Tensor, *, initial_jitter: float = 0.0, max_attempts: int = 4) -> torch.Tensor:
    """Solve ``matrix x = rhs`` with escalating diagonal jitter when necessary."""
    eye = torch.eye(matrix.shape[0], device=matrix.device, dtype=matrix.dtype)
    jitter = float(initial_jitter)
    last_error: Exception | None = None
    for _ in range(max_attempts):
        try:
            return torch.linalg.solve(matrix + jitter * eye, rhs)
        except RuntimeError as exc:  # pragma: no cover - platform dependent
            last_error = exc
            jitter = max(1e-8, jitter * 10.0)
    raise RuntimeError(f"linear solve failed after {max_attempts} attempts") from last_error


def fisher_eigendecomposition(fisher: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.linalg.eigh(symmetrize(fisher))


def fisher_summary(fisher: torch.Tensor) -> dict[str, float]:
    values, _ = fisher_eigendecomposition(fisher)
    positive = values.clamp_min(0.0)
    trace = positive.sum()
    participation = trace.square() / positive.square().sum().clamp_min(1e-12)
    largest = values.max()
    smallest = values.min()
    positive_smallest = values[values > 1e-12].min() if torch.any(values > 1e-12) else torch.tensor(0.0, device=values.device)
    return {
        "trace": float(trace),
        "largest_eigenvalue": float(largest),
        "smallest_eigenvalue": float(smallest),
        "positive_condition_number": float(largest / positive_smallest.clamp_min(1e-12)),
        "participation_ratio": float(participation),
        "negative_eigenvalue_mass": float((-values[values < 0]).sum()),
    }


@dataclass
class KFACBlocks:
    """Kronecker factors for a batch.

    ``activations[layer]`` is the covariance of augmented inputs to a linear
    layer.  ``preactivation_grads[layer]`` is the covariance of gradients with
    respect to layer preactivations.  Cross-layer covariance is discarded, so
    this is a block-diagonal approximation rather than the exact Fisher matrix.
    """

    activations: dict[nn.Linear, torch.Tensor]
    preactivation_grads: dict[nn.Linear, torch.Tensor]


class KFACEstimator:
    """Small empirical K-FAC estimator for feed-forward networks.

    This estimator uses observed-label gradients.  It is intended as a scaling
    path after exact Fisher validation, not as the reference implementation.
    The forward/backward hooks collect batch covariances.  The user is
    responsible for calling :meth:`compute` before gradients are consumed or
    zeroed.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._activations: dict[nn.Linear, torch.Tensor] = {}
        self._grad_outputs: dict[nn.Linear, torch.Tensor] = {}
        self._handles = []
        for module in model.modules():
            if isinstance(module, nn.Linear):
                self._handles.append(module.register_forward_hook(self._forward_hook))
                self._handles.append(module.register_full_backward_hook(self._backward_hook))

    def _forward_hook(self, module: nn.Linear, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        del output
        self._activations[module] = inputs[0].detach()

    def _backward_hook(self, module: nn.Linear, grad_input: tuple[torch.Tensor, ...], grad_output: tuple[torch.Tensor, ...]) -> None:
        del grad_input
        self._grad_outputs[module] = grad_output[0].detach()

    def compute(self, inputs: torch.Tensor, targets: torch.Tensor) -> KFACBlocks:
        self._activations.clear()
        self._grad_outputs.clear()
        logits = self.model(inputs)
        loss = Fnn.cross_entropy(logits, targets)
        loss.backward()
        blocks: dict[nn.Linear, torch.Tensor] = {}
        grad_blocks: dict[nn.Linear, torch.Tensor] = {}
        n = float(inputs.shape[0])
        for layer, activation in self._activations.items():
            if activation.ndim != 2:
                raise ValueError("KFAC prototype expects rank-two activations")
            ones = torch.ones(activation.shape[0], 1, device=activation.device, dtype=activation.dtype)
            augmented = torch.cat([activation, ones], dim=1)
            blocks[layer] = augmented.T @ augmented / n
        for layer, grad_output in self._grad_outputs.items():
            grad_blocks[layer] = grad_output.T @ grad_output / n
        return KFACBlocks(activations=blocks, preactivation_grads=grad_blocks)

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def kfac_natural_directions(blocks: KFACBlocks, *, damping: float = 1e-3) -> dict[torch.nn.Parameter, torch.Tensor]:
    """Compute layer-local K-FAC natural-gradient directions.

    Parameters not belonging to a captured ``nn.Linear`` weight or bias are
    absent from the returned mapping and should be handled by a fallback rule.
    """
    directions: dict[torch.nn.Parameter, torch.Tensor] = {}
    for layer, activation_cov in blocks.activations.items():
        if layer not in blocks.preactivation_grads or layer.weight.grad is None:
            continue
        grad_cov = symmetrize(blocks.preactivation_grads[layer])
        activation_cov = symmetrize(activation_cov)
        if layer.bias is not None and layer.bias.grad is not None:
            augmented_grad = torch.cat([layer.weight.grad, layer.bias.grad.unsqueeze(1)], dim=1)
        else:
            augmented_grad = layer.weight.grad
        left_eye = torch.eye(grad_cov.shape[0], device=grad_cov.device, dtype=grad_cov.dtype)
        right_eye = torch.eye(activation_cov.shape[0], device=activation_cov.device, dtype=activation_cov.dtype)
        step = torch.linalg.solve(grad_cov + damping * left_eye, augmented_grad)
        step = torch.linalg.solve(activation_cov + damping * right_eye, step.T).T
        if layer.bias is not None and layer.bias.grad is not None:
            directions[layer.weight] = step[:, :-1]
            directions[layer.bias] = step[:, -1]
        else:
            directions[layer.weight] = step
    return directions
