"""Analysis utilities for statistical geometry and manifold-primality probes.

The word "primality" here is a research metaphor under test, not an established
property of Riemannian manifolds.  These utilities measure correlations between
prime-code overlap, activation statistics, Fisher eigenspaces, gradient
interference, and information redundancy so that the hypothesis can be
validated or falsified empirically.
"""

from __future__ import annotations

import torch
import torch.nn.functional as Fnn
from torch import nn

from .fisher_geometry import fisher_eigendecomposition, flatten_like


def pearson_correlation(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    x = x.reshape(-1).detach().double()
    y = y.reshape(-1).detach().double()
    x = x - x.mean()
    y = y - y.mean()
    denom = x.norm() * y.norm()
    if float(denom) < eps:
        return torch.tensor(0.0, dtype=torch.float64)
    return (x @ y) / denom.clamp_min(eps)


def activation_correlation_matrix(activations: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Feature-feature correlation matrix for rank-two activations."""
    if activations.ndim != 2:
        raise ValueError("activations must be shaped (batch, features)")
    centered = activations.detach() - activations.detach().mean(dim=0, keepdim=True)
    std = centered.std(dim=0, unbiased=False).clamp_min(eps)
    normalized = centered / std
    return normalized.T @ normalized / max(int(activations.shape[0]), 1)


def discrete_mutual_information(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Mutual information in bits between two discrete vectors."""
    x = x.detach().reshape(-1).long()
    y = y.detach().reshape(-1).long()
    if x.numel() != y.numel() or x.numel() == 0:
        raise ValueError("x and y must be non-empty vectors of equal length")
    x_values = torch.unique(x)
    y_values = torch.unique(y)
    mi = torch.tensor(0.0, dtype=torch.float64)
    n = float(x.numel())
    for xv in x_values:
        for yv in y_values:
            joint = ((x == xv) & (y == yv)).sum().item() / n
            if joint == 0:
                continue
            px = (x == xv).sum().item() / n
            py = (y == yv).sum().item() / n
            mi = mi + joint * torch.log2(torch.tensor(joint / (px * py + eps)))
    return mi


def binarized_activation_mi(activations: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    """Mutual information between labels and sign-binarized neural activations."""
    if activations.ndim != 2:
        raise ValueError("activations must be shaped (batch, features)")
    result: dict[str, float] = {}
    for index in range(activations.shape[1]):
        binary = (activations[:, index] > activations[:, index].median()).long()
        result[f"feature_{index}"] = float(discrete_mutual_information(binary, labels))
    return result


def gate_activation_association(
    model: nn.Module,
    inputs: torch.Tensor,
    *,
    fixed_activations: list[torch.Tensor] | None = None,
) -> dict[str, float]:
    """Correlate gate/open-overlap strength with observed activation correlations.

    This is a direct falsification probe: if prime-coded overlap is meaningful,
    stronger gates should at least sometimes correspond to stronger statistical
    coupling between adjacent-layer units.  When ``fixed_activations`` is
    provided, correlations are measured against those held-fixed activations
    (preventing circularity in permutation nulls for forward-gated models).
    """
    if not hasattr(model, "current_activations") or not hasattr(model, "gate_matrices"):
        return {}
    with torch.no_grad():
        activations = model.current_activations(inputs) if fixed_activations is None else fixed_activations
        gates = model.gate_matrices(detach=True)
    output: dict[str, float] = {}
    for layer_index, gate in enumerate(gates):
        pre = activations[layer_index].detach()
        post = activations[layer_index + 1].detach()
        pre = (pre - pre.mean(dim=0, keepdim=True)) / pre.std(dim=0, unbiased=False).clamp_min(1e-8)
        post = (post - post.mean(dim=0, keepdim=True)) / post.std(dim=0, unbiased=False).clamp_min(1e-8)
        cross_corr = pre.T @ post / max(int(pre.shape[0]), 1)
        output[f"layer_{layer_index}_gate_abs_activation_corr"] = float(
            pearson_correlation(gate.transpose(0, 1), cross_corr.abs())
        )
    return output


def fisher_gate_alignment(fisher: torch.Tensor, gate_diag: torch.Tensor) -> dict[str, float]:
    """Measure alignment between parameter-aligned gates and Fisher eigenspaces.

    Tests whether learned gates concentrate on high-curvature Fisher directions
    (diagonal Fisher entries and leading Fisher eigenvectors).
    """
    values, vectors = fisher_eigendecomposition(fisher)
    gate = gate_diag.detach().to(device=fisher.device, dtype=fisher.dtype).reshape(-1)
    diag_f = torch.diagonal(fisher).detach()
    order = torch.argsort(values, descending=True)
    top1_sq = vectors[:, order[0]].square()
    k = min(5, vectors.shape[1])
    topk_sq = vectors[:, order[:k]].square().mean(dim=1)
    trace = diag_f.clamp_min(0.0).sum().clamp_min(1e-12)
    weighted_ratio = (gate * diag_f.clamp_min(0.0)).sum() / (gate.mean().clamp_min(1e-12) * trace)
    return {
        "gate_fisher_diag_corr": float(pearson_correlation(gate, diag_f)),
        "gate_top1_eigvec_corr": float(pearson_correlation(gate, top1_sq)),
        "gate_top5_eigvec_corr": float(pearson_correlation(gate, topk_sq)),
        "gate_weighted_fisher_ratio": float(weighted_ratio),
    }


@torch.enable_grad()
def per_sample_gradient_vectors(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    params: list[torch.nn.Parameter],
    *,
    max_samples: int | None = None,
) -> torch.Tensor:
    """Flattened per-example loss gradients for interference measurements."""
    selected_x = inputs if max_samples is None else inputs[:max_samples]
    selected_y = targets if max_samples is None else targets[:max_samples]
    rows = []
    for x, y in zip(selected_x, selected_y, strict=True):
        logits = model(x.unsqueeze(0))
        loss = Fnn.cross_entropy(logits, y.unsqueeze(0))
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        rows.append(flatten_like(grads, params))
    return torch.stack(rows, dim=0)


def gradient_interference(gradients: torch.Tensor, eps: float = 1e-12) -> dict[str, float]:
    """Pairwise cosine statistics of per-example gradients."""
    if gradients.ndim != 2 or gradients.shape[0] < 2:
        return {"mean_cosine": 0.0, "negative_fraction": 0.0, "mean_absolute_cosine": 0.0}
    normalized = gradients / gradients.norm(dim=1, keepdim=True).clamp_min(eps)
    sim = normalized @ normalized.T
    n = sim.shape[0]
    mask = ~torch.eye(n, dtype=torch.bool, device=sim.device)
    values = sim[mask]
    return {
        "mean_cosine": float(values.mean()),
        "negative_fraction": float((values < 0).float().mean()),
        "mean_absolute_cosine": float(values.abs().mean()),
    }


def fisher_intrinsic_dimensionality(fisher: torch.Tensor) -> dict[str, float]:
    values, _ = fisher_eigendecomposition(fisher)
    positive = values.clamp_min(0)
    trace = positive.sum().clamp_min(1e-12)
    participation = trace.square() / positive.square().sum().clamp_min(1e-12)
    normalized_entropy = torch.tensor(0.0, dtype=positive.dtype, device=positive.device)
    if torch.any(positive > 0):
        probs = positive / trace
        entropy = -(probs[probs > 0] * torch.log(probs[probs > 0])).sum()
        normalized_entropy = entropy / torch.log(torch.tensor(float(positive.numel()), device=positive.device, dtype=positive.dtype))
    return {
        "participation_ratio": float(participation),
        "normalized_eigenspectrum_entropy": float(normalized_entropy),
        "num_parameters": float(positive.numel()),
    }


def coefficient_pairwise_cosine(coefficients: torch.Tensor) -> torch.Tensor:
    normalized = coefficients / coefficients.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return normalized @ normalized.T


def shared_prime_overlap_statistics(overlap: torch.Tensor) -> dict[str, float]:
    return {
        "mean_overlap": float(overlap.mean()),
        "max_overlap": float(overlap.max()),
        "min_overlap": float(overlap.min()),
        "std_overlap": float(overlap.std(unbiased=False)),
    }


def project_trajectory(weight_trajectory: torch.Tensor, fisher: torch.Tensor, dimensions: int = 2) -> torch.Tensor:
    """Project optimization trajectory onto leading Fisher eigenvectors."""
    if weight_trajectory.ndim != 2 or weight_trajectory.shape[0] == 0:
        return torch.empty(0, dimensions)
    values, vectors = fisher_eigendecomposition(fisher)
    order = torch.argsort(values, descending=True)
    basis = vectors[:, order[:dimensions]]
    centered = weight_trajectory - weight_trajectory[-1:].detach()
    return centered @ basis


def shuffled_overlap_null(
    model: nn.Module,
    inputs: torch.Tensor,
    *,
    num_permutations: int = 64,
    seed: int = 0,
) -> dict[str, float]:
    """Permutation null for the gate/activation association.

    Rows of each prime-coefficient matrix are permuted, destroying neuron-specific
    prime assignments while preserving their marginal usage distribution.  The
    returned percentile indicates whether observed associations are stronger
    than this label-only null.  It does not by itself establish semantic meaning.
    """
    if not hasattr(model, "prime_bank") or not hasattr(model, "gates"):
        return {}
    with torch.no_grad():
        fixed_activations = model.current_activations(inputs)
    observed = gate_activation_association(model, inputs, fixed_activations=fixed_activations)
    if not observed:
        return {}
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    null_values: dict[str, list[float]] = {key: [] for key in observed}
    with torch.no_grad():
        original = [p.detach().clone() for p in model.prime_bank.coefficient_logits]
        try:
            for _ in range(int(num_permutations)):
                for layer_index, parameter in enumerate(model.prime_bank.coefficient_logits):
                    # Frozen structured rows are externally defined input/output
                    # semantics, not learned neuron identities.  Permuting them
                    # would test a different task rather than the value of the
                    # learned assignment, so they remain fixed in the null.
                    if not parameter.requires_grad:
                        continue
                    permutation = torch.randperm(parameter.shape[0], generator=generator).to(parameter.device)
                    parameter.copy_(original[layer_index][permutation])
                shuffled = gate_activation_association(model, inputs, fixed_activations=fixed_activations)
                for key, value in shuffled.items():
                    null_values[key].append(value)
        finally:
            for parameter, value in zip(model.prime_bank.coefficient_logits, original, strict=True):
                parameter.copy_(value)
    output: dict[str, float] = {}
    for key, observed_value in observed.items():
        values = torch.tensor(null_values[key], dtype=torch.float64)
        output[f"{key}_observed"] = observed_value
        output[f"{key}_null_mean"] = float(values.mean()) if values.numel() else 0.0
        output[f"{key}_null_percentile"] = float((values <= observed_value).float().mean()) if values.numel() else 0.0
    return output
