"""Reproducible small-scale benchmark harness for ZGNG.

The harness is intentionally strict about labels: precondition-only prime gates
are static geometric priors unless they also affect the forward pass, because a
first-order objective cannot otherwise provide task-dependent gradients to the
gate parameters.  The joint variant is therefore the primary dynamic ZGNG
model, while the other variants isolate individual mechanisms.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as Fnn

from .data import DatasetSplit, make_dataset, sequential_boolean_datasets
from .fisher_geometry import empirical_fisher, exact_fisher, exact_fisher_diagonal, fisher_summary
from .manifold_analysis import (
    binarized_activation_mi,
    coefficient_pairwise_cosine,
    fisher_gate_alignment,
    fisher_intrinsic_dimensionality,
    gate_activation_association,
    gradient_interference,
    per_sample_gradient_vectors,
    pearson_correlation,
    project_trajectory,
    shared_prime_overlap_statistics,
    shuffled_overlap_null,
)
from .models import FixedGateMLP, LearnedGateMLP, PlainMLP, PrimeGatedMLP, SparseMLP, active_parameter_count, count_parameters, effective_task_parameter_count
from .prime_encoding import PrimeEncodingBank, prime_factor_encoding
from .spectral_zeta import SpectralZetaOptimizer, compute_svd_ranked_gates
from .zgng_optimizer import ZGNGOptimizer, parameter_aligned_gate_vector


@dataclass
class BenchmarkConfig:
    task: str = "xor"
    modulus: int = 6
    probe_target: str = "xor23"
    train_fraction: float | None = None
    hidden_sizes: list[int] = field(default_factory=lambda: [6])
    num_primes: int = 5
    activation: str = "tanh"
    epochs: int = 150
    eval_every: int = 10
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    methods: list[str] = field(
        default_factory=lambda: [
            "sgd",
            "adam",
            "adamw",
            "ngd",
            "zgng_precondition",
            "zgng_mask",
            "zgng_forward",
            "zgng_joint",
            "zgng_centered",
            "zgng_normalized",
            "zgng_shared",
            "zgng_shared_uniform",
            "zgng_shared_shuffled",
            "prime_shared_only",
            "zgng_uniform_frequency",
            "zgng_empirical",
            "zgng_corrected",
            "learned_gate",
            "uniform_gate",
            "random_gate",
            "shuffled_prime",
            "sparse",
        ]
    )
    weight_lr: float = 0.08
    meta_lr: float = 0.03
    adam_lr: float = 0.03
    adam_weight_decay: float = 0.0
    adamw_weight_decay: float = 0.01
    lambda_gate: float = 0.1
    eps: float = 1e-3
    gate_floor: float = 0.05
    max_step_norm: float = 1.0
    fisher_method: str = "exact"  # exact, exact_diagonal, empirical, empirical_diagonal
    max_fisher_samples: int | None = None
    forward_joint_precondition: bool = True
    anneal_coefficients: bool = False
    target_density: float = 0.18
    min_density: float = 0.03
    budget_weight: float = 0.1
    sparsity_weight: float = 0.01
    entropy_weight: float = 0.0
    similarity_weight: float = 0.05
    usage_balance_weight: float = 0.005
    s_constraint_weight: float = 1.0
    tau_constraint_weight: float = 0.0
    gate_config: dict[str, Any] = field(default_factory=dict)
    encoding_config: dict[str, Any] = field(default_factory=dict)
    device: str = "cpu"
    checkpoint: bool = True
    permutation_tests: bool = False
    random_seed_offset: int = 0
    match_parameter_counts: bool = False
    max_matched_width: int = 256
    structured_prime_encoding: bool = False
    structured_output_encoding: bool = True
    prime_exponent_scale: int = 2
    freeze_structured_encoding: bool = True
    validation_fraction: float = 0.0
    method_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str | Path) -> "BenchmarkConfig":
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        return cls(**data)


PRIME_METHODS = {
    "zgng_precondition",
    "zgng_mask",
    "zgng_forward",
    "zgng_joint",
    "zgng_centered",
    "zgng_normalized",
    "zgng_shared",
    "zgng_shared_uniform",
    "zgng_shared_shuffled",
    "prime_shared_only",
    "zgng_uniform_frequency",
    "zgng_empirical",
    "zgng_corrected",
    "shuffled_prime",
}
SPECTRAL_ZETA_METHODS = {
    "spectral_zeta_s05",
    "spectral_zeta_s075",
    "spectral_zeta_adaptive",
}
SVD_GATE_METHODS = {
    "zipf_svd_precond",
    "emp_svd_precond",
    "uniform_svd_precond",
}
NATURAL_METHODS = {
    "ngd",
    "zgng_precondition",
    "zgng_mask",
    "zgng_forward",
    "zgng_joint",
    "zgng_centered",
    "zgng_normalized",
    "zgng_shared",
    "zgng_shared_uniform",
    "zgng_shared_shuffled",
    "prime_shared_only",
    "zgng_uniform_frequency",
    "zgng_empirical",
    "zgng_corrected",
    "learned_gate",
    "uniform_gate",
    "random_gate",
    "shuffled_prime",
    "sparse",
    *SPECTRAL_ZETA_METHODS,
    *SVD_GATE_METHODS,
}
FORWARD_GATED_METHODS = {"zgng_forward", "zgng_joint", "zgng_centered", "zgng_normalized", "zgng_shared", "zgng_shared_uniform", "zgng_shared_shuffled", "zgng_uniform_frequency", "zgng_empirical", "zgng_corrected", "shuffled_prime", "learned_gate", "uniform_gate", "random_gate"}
META_TRAINED_METHODS = {"zgng_forward", "zgng_joint", "zgng_centered", "zgng_normalized", "zgng_shared", "zgng_shared_uniform", "zgng_shared_shuffled", "prime_shared_only", "zgng_uniform_frequency", "zgng_empirical", "zgng_corrected", "shuffled_prime", "learned_gate"}


def set_seed(seed: int) -> None:
    torch.manual_seed(int(seed))


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def structured_prime_encodings(dataset: DatasetSplit, config: BenchmarkConfig, num_layers: int) -> dict[int, torch.Tensor]:
    """Factorization-aligned fixed encodings for number-structured tasks.

    For modular addition, residue zero is represented by the modulus itself.
    For the prime-factor probe, one-hot input position ``i`` represents integer
    ``i+1``.  These are the only benchmarks in which prime labels have
    externally meaningful structure rather than arbitrary index names.
    """
    task = dataset.metadata.get("task")
    if task == "modular_addition":
        modulus = int(dataset.metadata["modulus"])
        input_values = []
        for position in range(dataset.input_dim):
            residue = position % modulus
            input_values.append(modulus if residue == 0 else residue)
        output_values = [modulus if residue == 0 else residue for residue in range(modulus)]
    elif task == "prime_factor_probe":
        input_values = list(range(1, dataset.input_dim + 1))
        output_values = []
    else:
        return {}
    encodings = {
        0: prime_factor_encoding(
            input_values,
            config.num_primes,
            max_exponent=config.prime_exponent_scale,
        )
    }
    if output_values and config.structured_output_encoding:
        encodings[num_layers - 1] = prime_factor_encoding(
            output_values,
            config.num_primes,
            max_exponent=config.prime_exponent_scale,
        )
    return encodings


def estimate_trainable_parameter_count(
    method: str,
    input_dim: int,
    hidden_sizes: list[int],
    output_dim: int,
    num_primes: int,
    *,
    structured_prime_encoding: bool = False,
    structured_output_encoding: bool = True,
) -> int:
    """Estimate trainable parameter count for one of the prototype architectures.

    In the benchmark defaults tau and temperature are fixed and only the zeta
    exponent alpha is learned.  Structured input/output prime encodings are
    frozen, so only hidden-layer coefficients count as trainable meta-capacity.
    """
    sizes = [input_dim, *hidden_sizes, output_dim]
    task = sum(sizes[i] * sizes[i + 1] + sizes[i + 1] for i in range(len(sizes) - 1))
    if method in PRIME_METHODS:
        if structured_prime_encoding:
            coefficient_neurons = sum(hidden_sizes) + (0 if structured_output_encoding else output_dim)
        else:
            coefficient_neurons = sum(sizes)
        zeta_alpha_parameters = 0 if method in {"zgng_normalized", "zgng_shared", "zgng_shared_uniform", "zgng_shared_shuffled", "prime_shared_only"} else len(sizes) - 1
        total = task + coefficient_neurons * num_primes + zeta_alpha_parameters
        if method in {"zgng_shared", "zgng_shared_uniform", "zgng_shared_shuffled", "prime_shared_only"}:
            # Prime-specific output embeddings for each linear layer plus one
            # trainable pathway strength per layer.
            total += sum(sizes[i + 1] * num_primes + 1 for i in range(len(sizes) - 1))
        return total
    if method == "learned_gate":
        return task + sum(sizes[i] * sizes[i + 1] for i in range(len(sizes) - 1))
    return task


def adjusted_hidden_sizes(method: str, dataset: DatasetSplit, config: BenchmarkConfig) -> list[int]:
    """Choose a width whose total trainable count approximates the ZGNG budget.

    This matching is exact only up to integer width granularity and is currently
    designed for the one-hidden-layer benchmark architectures.  Both total and
    task-only counts remain in the output so the tradeoff is explicit.
    """
    base = list(config.hidden_sizes)
    if not config.match_parameter_counts or method in PRIME_METHODS or len(base) != 1:
        return base
    target_method = "zgng_shared" if any(m in config.methods for m in {"zgng_shared", "zgng_shared_uniform", "zgng_shared_shuffled", "prime_shared_only"}) else "zgng_joint"
    target = estimate_trainable_parameter_count(
        target_method, dataset.input_dim, base, dataset.output_dim, config.num_primes,
        structured_prime_encoding=config.structured_prime_encoding,
        structured_output_encoding=config.structured_output_encoding,
    )
    best_width = base[0]
    best_error = float("inf")
    for width in range(1, config.max_matched_width + 1):
        count = estimate_trainable_parameter_count(method, dataset.input_dim, [width], dataset.output_dim, config.num_primes, structured_prime_encoding=config.structured_prime_encoding, structured_output_encoding=config.structured_output_encoding)
        error = abs(count - target)
        if error < best_error:
            best_width = width
            best_error = error
    return [best_width]


def make_model(method: str, dataset: DatasetSplit, config: BenchmarkConfig, seed: int) -> torch.nn.Module:
    kwargs = {
        "input_dim": dataset.input_dim,
        "hidden_sizes": adjusted_hidden_sizes(method, dataset, config),
        "output_dim": dataset.output_dim,
        "activation": config.activation,
    }
    if method in {"sgd", "adam", "adamw", "ngd", *SPECTRAL_ZETA_METHODS, *SVD_GATE_METHODS}:
        return PlainMLP(**kwargs)
    if method == "sparse":
        return SparseMLP(**kwargs, density=0.5, seed=seed)
    if method == "learned_gate":
        return LearnedGateMLP(**kwargs, forward_gating=True)
    if method in {"uniform_gate", "random_gate"}:
        mode = "uniform" if method == "uniform_gate" else "random"
        return FixedGateMLP(**kwargs, mode=mode, seed=seed, mean=0.5)
    if method in PRIME_METHODS:
        gate_config = {
            "init_s": 1.5,
            "init_tau": 1.0,
            "init_temperature": 0.25,
            "softmin_temperature": 0.03,
            "learnable_s": True,
            "learnable_tau": False,
            "rarity_mode": "raw",
            "frequency_mode": "zeta",
        }
        if method == "zgng_centered":
            gate_config["center_gate_scores"] = True
            gate_config["init_tau"] = 0.0
        if method in {"zgng_normalized", "zgng_shared", "zgng_shared_uniform", "zgng_shared_shuffled", "prime_shared_only"}:
            gate_config["center_gate_scores"] = True
            gate_config["normalize_gate_scores"] = True
            gate_config["init_tau"] = 0.0
            gate_config["learnable_s"] = False
        if method in {"zgng_uniform_frequency", "zgng_shared_uniform"}:
            gate_config["frequency_mode"] = "uniform"
            gate_config["center_gate_scores"] = True
            gate_config["init_tau"] = 0.0
        if method == "zgng_empirical":
            gate_config["frequency_mode"] = "empirical"
            gate_config["center_gate_scores"] = True
            gate_config["init_tau"] = 0.0
        if method == "zgng_corrected":
            # Keep the zeta-null correction uncentered so it remains distinct
            # from the raw common-mode control.  The constant baseline shifts
            # the effective threshold rather than cancelling out of the gate.
            gate_config["rarity_mode"] = "zeta_corrected"
        gate_config.update(config.gate_config)
        encoding_config = {
            "init_mean": -2.0,
            "init_scale": 0.35,
            "shuffle_primes": method in {"shuffled_prime", "zgng_shared_shuffled"},
            "shuffle_seed": seed,
        }
        if config.structured_prime_encoding:
            structured = structured_prime_encodings(dataset, config, len(kwargs["hidden_sizes"]) + 2)
            if structured:
                encoding_config["structured_encodings"] = structured
                encoding_config["freeze_structured"] = config.freeze_structured_encoding
        encoding_config.update(config.encoding_config)
        return PrimeGatedMLP(
            **kwargs,
            num_primes=config.num_primes,
            forward_gating=method in FORWARD_GATED_METHODS,
            gate_config=gate_config,
            encoding_config=encoding_config,
            prime_weight_sharing=method in {"zgng_shared", "zgng_shared_uniform", "zgng_shared_shuffled", "prime_shared_only"},
        )
    raise ValueError(f"unknown method: {method}")


def build_optimizers(model: torch.nn.Module, method: str, config: BenchmarkConfig):
    task_params = model.task_parameters() if hasattr(model, "task_parameters") else list(model.parameters())
    meta_params = model.meta_parameters() if hasattr(model, "meta_parameters") else []
    if method not in META_TRAINED_METHODS:
        meta_params = []
    if method == "sgd":
        main = torch.optim.SGD(task_params, lr=config.weight_lr)
    elif method == "adam":
        main = torch.optim.Adam(task_params, lr=config.adam_lr, weight_decay=config.adam_weight_decay)
    elif method == "adamw":
        main = torch.optim.AdamW(task_params, lr=config.adam_lr, weight_decay=config.adamw_weight_decay)
    elif method in SPECTRAL_ZETA_METHODS:
        if method == "spectral_zeta_s05":
            main = SpectralZetaOptimizer(
                task_params, lr=config.weight_lr, s=0.5, adaptive=False, eps=config.eps, max_step_norm=config.max_step_norm
            )
        elif method == "spectral_zeta_s075":
            main = SpectralZetaOptimizer(
                task_params, lr=config.weight_lr, s=0.75, adaptive=False, eps=config.eps, max_step_norm=config.max_step_norm
            )
        else:
            main = SpectralZetaOptimizer(
                task_params, lr=config.weight_lr, s=1.0, adaptive=True, eps=config.eps, max_step_norm=config.max_step_norm
            )
    elif method in NATURAL_METHODS:
        variant = "mask" if method == "zgng_mask" else "precondition"
        effective_lambda = 0.0 if method in {"ngd", "zgng_forward", "prime_shared_only", "sparse"} else config.lambda_gate
        main = ZGNGOptimizer(
            task_params,
            lr=config.weight_lr,
            lambda_gate=effective_lambda,
            eps=config.eps,
            gate_floor=config.gate_floor,
            variant=variant,
            max_step_norm=config.max_step_norm,
        )
    else:
        raise ValueError(f"unknown method: {method}")
    meta = torch.optim.Adam(meta_params, lr=config.meta_lr) if meta_params else None
    return main, meta, task_params, meta_params


def compute_fisher(
    model: torch.nn.Module,
    dataset: DatasetSplit,
    task_params: list[torch.nn.Parameter],
    config: BenchmarkConfig,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    x = dataset.x_train
    if config.max_fisher_samples is not None:
        x = x[: config.max_fisher_samples]
    if config.fisher_method == "exact":
        matrix = exact_fisher(model, x, task_params)
        return matrix, None
    if config.fisher_method == "exact_diagonal":
        diagonal = exact_fisher_diagonal(model, x, task_params)
        return torch.diag(diagonal), diagonal
    if config.fisher_method == "empirical":
        y = dataset.y_train[: x.shape[0]]
        matrix = empirical_fisher(model, x, y, task_params, diagonal=False)
        return matrix, None
    if config.fisher_method == "empirical_diagonal":
        y = dataset.y_train[: x.shape[0]]
        diagonal = empirical_fisher(model, x, y, task_params, diagonal=True)
        return torch.diag(diagonal), diagonal
    raise ValueError(f"unknown fisher_method: {config.fisher_method}")


def regularized_loss(model: torch.nn.Module, base_loss: torch.Tensor, config: BenchmarkConfig, sharpness: float) -> tuple[torch.Tensor, dict[str, float]]:
    if not hasattr(model, "regularization_losses"):
        return base_loss, {}
    losses = model.regularization_losses(
        target_density=config.target_density,
        min_density=config.min_density,
        sharpness=sharpness,
    )
    weights = {
        "budget_violation": config.budget_weight,
        "l1_sparsity": config.sparsity_weight,
        "binary_entropy": config.entropy_weight,
        "within_layer_similarity": config.similarity_weight,
        "usage_balance": config.usage_balance_weight,
    }
    total = base_loss
    values: dict[str, float] = {}
    for name, value in losses.items():
        weight = weights.get(name)
        if weight is None:
            if name.endswith("s_excess"):
                weight = config.s_constraint_weight
            elif name.endswith("tau_drift"):
                weight = config.tau_constraint_weight
            else:
                weight = 0.0
        if weight:
            total = total + float(weight) * value
        values[f"reg_{name}"] = float(value.detach().cpu())
    return total, values


def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    return float((logits.argmax(dim=-1) == targets).float().mean().item())


def balanced_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    recalls = []
    predictions = logits.argmax(dim=-1)
    for cls in torch.unique(targets):
        mask = targets == cls
        if bool(mask.any()):
            recalls.append((predictions[mask] == cls).float().mean())
    return float(torch.stack(recalls).mean().item()) if recalls else 0.0


def _tensor_cpu(value: torch.Tensor) -> list:
    return value.detach().cpu().tolist()


def evaluate(model: torch.nn.Module, dataset: DatasetSplit) -> dict[str, float]:
    with torch.no_grad():
        train_logits = model(dataset.x_train)
        test_logits = model(dataset.x_test)
        output = {
            "train_loss": float(Fnn.cross_entropy(train_logits, dataset.y_train).cpu()),
            "test_loss": float(Fnn.cross_entropy(test_logits, dataset.y_test).cpu()),
            "train_accuracy": accuracy(train_logits, dataset.y_train),
            "test_accuracy": accuracy(test_logits, dataset.y_test),
            "train_balanced_accuracy": balanced_accuracy(train_logits, dataset.y_train),
            "test_balanced_accuracy": balanced_accuracy(test_logits, dataset.y_test),
            "test_majority_accuracy": float(max((dataset.y_test == c).float().mean().item() for c in torch.unique(dataset.y_test))),
        }
        if dataset.x_val is not None and dataset.y_val is not None:
            val_logits = model(dataset.x_val)
            output["val_loss"] = float(Fnn.cross_entropy(val_logits, dataset.y_val).cpu())
            output["val_accuracy"] = accuracy(val_logits, dataset.y_val)
            output["val_balanced_accuracy"] = balanced_accuracy(val_logits, dataset.y_val)
        return output


def _gate_statistics(model: torch.nn.Module) -> dict[str, float]:
    if not hasattr(model, "compute_gate_infos"):
        if hasattr(model, "gate_matrices"):
            gates = model.gate_matrices(detach=True)
            return {
                "mean_gate": float(torch.cat([g.reshape(-1) for g in gates]).mean()),
                "min_gate": float(torch.cat([g.reshape(-1) for g in gates]).min()),
                "max_gate": float(torch.cat([g.reshape(-1) for g in gates]).max()),
            }
        return {}
    infos = model.compute_gate_infos()
    gates = torch.cat([info["gate"].detach().reshape(-1) for info in infos])
    output = {
        "mean_gate": float(gates.mean()),
        "min_gate": float(gates.min()),
        "max_gate": float(gates.max()),
        "mean_zeta_s": float(torch.stack([info["s"].detach() for info in infos]).mean()),
        "mean_tau": float(torch.stack([info["tau"].detach() for info in infos]).mean()),
        "mean_temperature": float(torch.stack([info["temperature"].detach() for info in infos]).mean()),
    }
    for key, values in shared_prime_overlap_statistics(torch.cat([info["overlap"].detach().reshape(-1) for info in infos])).items():
        output[key] = values
    if hasattr(model, "prime_bank"):
        coefficients = torch.cat([c.reshape(-1, c.shape[-1]) for c in model.prime_bank.valid_coefficients()], dim=0).detach()
        probabilities = coefficients / coefficients.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        entropy = -(probabilities.clamp_min(1e-8) * torch.log(probabilities.clamp_min(1e-8))).sum(dim=-1)
        specialization = 1.0 - entropy / math.log(float(coefficients.shape[-1]))
        output["mean_prime_specialization"] = float(specialization.mean())
        output["max_prime_specialization"] = float(specialization.max())
    return output


def final_analysis(model: torch.nn.Module, dataset: DatasetSplit, task_params: list[torch.nn.Parameter], config: BenchmarkConfig) -> dict[str, Any]:
    analysis: dict[str, Any] = {}
    max_samples = config.max_fisher_samples or min(dataset.x_train.shape[0], 24)
    fisher_input = dataset.x_train[:max_samples]
    fisher_target = dataset.y_train[:max_samples]
    try:
        fisher = exact_fisher(model, fisher_input, task_params)
        analysis["fisher_summary"] = fisher_summary(fisher)
        analysis["fisher_intrinsic_dimensionality"] = fisher_intrinsic_dimensionality(fisher)
        values, _ = torch.linalg.eigh(fisher)
        analysis["fisher_eigenvalues"] = _tensor_cpu(values[-min(64, values.numel()) :])
        analysis["fisher_matrix"] = _tensor_cpu(fisher) if fisher.numel() <= 128 * 128 else []
        if hasattr(model, "gate_matrices"):
            gates = model.gate_matrices(detach=True)
            gate_diag = parameter_aligned_gate_vector(
                model,
                task_params,
                gates,
                floor=config.gate_floor,
                default=1.0,
            )
            analysis["fisher_gate_alignment"] = fisher_gate_alignment(fisher, gate_diag)
    except Exception as exc:  # analysis should not invalidate training results
        analysis["fisher_error"] = repr(exc)
    try:
        gradients = per_sample_gradient_vectors(model, fisher_input, fisher_target, task_params, max_samples=max_samples)
        analysis["gradient_interference"] = gradient_interference(gradients)
    except Exception as exc:
        analysis["gradient_interference_error"] = repr(exc)
    try:
        analysis["gate_activation_association"] = gate_activation_association(model, dataset.x_train)
        if config.permutation_tests:
            analysis["shuffled_overlap_null"] = shuffled_overlap_null(model, dataset.x_train, num_permutations=32)
    except Exception as exc:
        analysis["gate_activation_error"] = repr(exc)
    if hasattr(model, "prime_bank"):
        coefficients = model.prime_bank.valid_coefficients()
        analysis["prime_coefficients"] = [_tensor_cpu(c) for c in coefficients]
        analysis["prime_coefficient_cosine"] = [_tensor_cpu(coefficient_pairwise_cosine(c.detach())) for c in coefficients]
        analysis["log_integer_encodings"] = [_tensor_cpu(v) for v in model.prime_bank.log_integer_encodings()]
        if hasattr(model, "compute_gate_infos"):
            infos = model.compute_gate_infos()
            analysis["gates"] = [_tensor_cpu(info["gate"].detach()) for info in infos]
            analysis["prime_overlaps"] = [_tensor_cpu(info["overlap"].detach()) for info in infos]
            analysis["frequency_weights"] = [_tensor_cpu(info["frequency_weights"].detach()) for info in infos]
    elif hasattr(model, "gate_matrices"):
        analysis["gates"] = [_tensor_cpu(g) for g in model.gate_matrices(detach=True)]
    if hasattr(model, "current_activations"):
        with torch.no_grad():
            activations = model.current_activations(dataset.x_train)
        if len(activations) > 1 and activations[1].ndim == 2:
            analysis["hidden_activation_label_mi"] = binarized_activation_mi(activations[1].detach(), dataset.y_train)
    return analysis


def make_validation_split(dataset: DatasetSplit, fraction: float, seed: int) -> DatasetSplit:
    """Split part of the training data into a validation set for tuning."""
    if fraction <= 0:
        return dataset
    if not 0 < fraction < 1:
        raise ValueError("validation_fraction must be in (0,1)")
    n = dataset.x_train.shape[0]
    n_val = max(1, int(round(n * fraction)))
    if n_val >= n:
        raise ValueError("validation split would leave no training examples")
    generator = torch.Generator(device="cpu").manual_seed(int(seed) + 100003)
    permutation = torch.randperm(n, generator=generator).to(dataset.x_train.device)
    val = permutation[:n_val]
    train = permutation[n_val:]
    return DatasetSplit(
        dataset.x_train[train],
        dataset.y_train[train],
        dataset.x_test,
        dataset.y_test,
        dataset.input_dim,
        dataset.output_dim,
        dataset.metadata,
        dataset.x_train[val],
        dataset.y_train[val],
    )


def train_single(method: str, seed: int, config: BenchmarkConfig, output_dir: Path) -> dict[str, Any]:
    if method in config.method_overrides:
        config = replace(config, **config.method_overrides[method])
    run_id = f"{config.task}_{method}_seed{seed}"
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed + config.random_seed_offset)
    dataset = make_dataset(config.task, seed=seed, train_fraction=config.train_fraction, modulus=config.modulus, probe_target=config.probe_target)
    device = resolve_device(config.device)
    dataset = DatasetSplit(
        dataset.x_train.to(device),
        dataset.y_train.to(device),
        dataset.x_test.to(device),
        dataset.y_test.to(device),
        dataset.input_dim,
        dataset.output_dim,
        dataset.metadata,
    )
    dataset = make_validation_split(dataset, config.validation_fraction, seed)
    model = make_model(method, dataset, config, seed).to(device)
    if method in PRIME_METHODS and method not in META_TRAINED_METHODS and hasattr(model, "set_meta_trainable"):
        model.set_meta_trainable(False)
    main_optimizer, meta_optimizer, task_params, meta_params = build_optimizers(model, method, config)

    history: list[dict[str, Any]] = []
    metrics_path = run_dir / "metrics.jsonl"
    start_time = time.perf_counter()
    best_test_accuracy = -1.0
    epochs_to_90 = None
    epochs_to_100 = None
    previous_coefficients: torch.Tensor | None = None
    last_training_stats: dict[str, float] = {}
    weight_trajectory: list[torch.Tensor] = []
    fisher_matrix: torch.Tensor | None = None

    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        for epoch in range(config.epochs + 1):
            sharpness = 1.0
            if config.anneal_coefficients and hasattr(model, "prime_bank"):
                sharpness = PrimeEncodingBank.annealing_sharpness(epoch, config.epochs)

            should_log = epoch % config.eval_every == 0 or epoch == config.epochs
            if should_log:
                metrics = evaluate(model, dataset)
                metrics.update(_gate_statistics(model))
                metrics.update(last_training_stats)
                if hasattr(model, "prime_bank"):
                    flat_coefficients = torch.cat([c.reshape(-1) for c in model.prime_bank.valid_coefficients()]).detach()
                    if previous_coefficients is not None:
                        metrics["representation_cosine_stability"] = float(
                            torch.nn.functional.cosine_similarity(flat_coefficients, previous_coefficients, dim=0)
                        )
                    previous_coefficients = flat_coefficients.clone()
                    metrics["prime_density"] = float(flat_coefficients.mean())
                if fisher_matrix is not None:
                    metrics.update({f"fisher_{k}": v for k, v in fisher_summary(fisher_matrix).items()})
                metrics["epoch"] = epoch
                metrics["elapsed_seconds"] = time.perf_counter() - start_time
                metrics["sharpness"] = float(sharpness)
                history.append(metrics)
                metrics_file.write(json.dumps(metrics, sort_keys=True) + "\n")
                metrics_file.flush()
                weight_trajectory.append(torch.cat([p.detach().reshape(-1).cpu() for p in task_params]))
                best_test_accuracy = max(best_test_accuracy, metrics["test_accuracy"])
                if metrics["train_accuracy"] >= 0.9 and epochs_to_90 is None:
                    epochs_to_90 = epoch
                if metrics["train_accuracy"] >= 0.999 and epochs_to_100 is None:
                    epochs_to_100 = epoch

            if epoch == config.epochs:
                break

            model.zero_grad(set_to_none=True)
            fisher_matrix = None
            diagonal_fisher = None
            if method in NATURAL_METHODS:
                fisher_matrix, diagonal_fisher = compute_fisher(model, dataset, task_params, config)

            if hasattr(model, "forward") and isinstance(model, PrimeGatedMLP):
                logits = model(dataset.x_train, sharpness=sharpness)
            else:
                logits = model(dataset.x_train)
            base_loss = Fnn.cross_entropy(logits, dataset.y_train)
            loss, reg_values = regularized_loss(model, base_loss, config, sharpness)
            loss.backward()
            task_grad_sq = 0.0
            for parameter in task_params:
                if parameter.grad is not None:
                    task_grad_sq += float(parameter.grad.detach().norm().cpu()) ** 2
            meta_grad_sq = 0.0
            for parameter in meta_params:
                if parameter.grad is not None:
                    meta_grad_sq += float(parameter.grad.detach().norm().cpu()) ** 2
            last_training_stats = {
                "last_train_loss_with_regularization": float(loss.detach().cpu()),
                "task_grad_norm": float(math.sqrt(task_grad_sq)),
                "meta_grad_norm": float(math.sqrt(meta_grad_sq)),
            }
            if hasattr(model, "layers"):
                for layer_index, layer in enumerate(model.layers):
                    if layer.weight.grad is not None:
                        last_training_stats[f"layer{layer_index}_weight_grad_norm"] = float(layer.weight.grad.detach().norm().cpu())
            if history and reg_values:
                history[-1].update(reg_values)

            if isinstance(main_optimizer, SpectralZetaOptimizer):
                main_optimizer.step(
                    fisher=fisher_matrix if diagonal_fisher is None else None,
                    diagonal_fisher=diagonal_fisher,
                )
                last_training_stats.update(main_optimizer.last_stats)
            elif isinstance(main_optimizer, ZGNGOptimizer):
                if method in SVD_GATE_METHODS:
                    rarity_mode = (
                        "zipf"
                        if method == "zipf_svd_precond"
                        else ("empirical" if method == "emp_svd_precond" else "uniform")
                    )
                    gates, svd_stats = compute_svd_ranked_gates(model, dataset.x_train, rarity_mode=rarity_mode)
                    last_training_stats.update(svd_stats)
                    gate_diag = parameter_aligned_gate_vector(
                        model,
                        task_params,
                        gates,
                        floor=config.gate_floor,
                        default=1.0,
                    )
                else:
                    use_gates = method not in {"ngd", "zgng_forward", "prime_shared_only"} and hasattr(model, "gate_matrices")
                    if use_gates:
                        gates = model.gate_matrices(detach=True)
                        gate_diag = parameter_aligned_gate_vector(
                            model,
                            task_params,
                            gates,
                            floor=config.gate_floor,
                            default=1.0,
                        )
                    else:
                        gate_diag = torch.ones(sum(p.numel() for p in task_params), device=device)
                main_optimizer.step(
                    fisher=fisher_matrix if diagonal_fisher is None else None,
                    diagonal_fisher=diagonal_fisher,
                    gate_diag=gate_diag,
                )
            else:
                main_optimizer.step()
            if meta_optimizer is not None:
                meta_optimizer.step()

    total_time = time.perf_counter() - start_time
    final_metrics = evaluate(model, dataset)
    analysis = final_analysis(model, dataset, task_params, config)
    if weight_trajectory and "fisher_matrix" in analysis and analysis.get("fisher_matrix"):
        trajectory = torch.stack(weight_trajectory, dim=0)
        fisher = torch.tensor(analysis["fisher_matrix"], dtype=trajectory.dtype)
        if fisher.shape == (trajectory.shape[1], trajectory.shape[1]):
            analysis["optimization_trajectory_fisher_projection"] = _tensor_cpu(project_trajectory(trajectory, fisher, dimensions=2))
    result: dict[str, Any] = {
        "run_id": run_id,
        "method": method,
        "seed": seed,
        "task": config.task,
        "config": asdict(config),
        "dataset_metadata": dataset.metadata,
        "history": history,
        "final_metrics": final_metrics,
        "best_test_accuracy": best_test_accuracy,
        "epochs_to_90_train_accuracy": epochs_to_90,
        "epochs_to_100_train_accuracy": epochs_to_100,
        "total_time_seconds": total_time,
        "seconds_per_epoch": total_time / max(config.epochs, 1),
        "parameter_count": count_parameters(model),
        "trainable_parameter_count": count_parameters(model, trainable_only=True),
        "model_layer_sizes": getattr(model, "layer_sizes", None),
        "trainable_task_parameter_count": sum(p.numel() for p in task_params),
        "trainable_meta_parameter_count": sum(p.numel() for p in meta_params),
        "active_parameter_count": active_parameter_count(model, threshold=0.5),
        "effective_task_parameter_count": effective_task_parameter_count(model),
        "analysis": analysis,
    }
    if config.checkpoint:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "method": method,
                "seed": seed,
                "config": asdict(config),
            },
            run_dir / "checkpoint.pt",
        )
    with (run_dir / "result.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result


def student_t_critical_95(n: int) -> float:
    table = {
        2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
        7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262, 11: 2.228,
        12: 2.201, 13: 2.179, 14: 2.160, 15: 2.145, 16: 2.131,
        17: 2.120, 18: 2.110, 19: 2.101, 20: 2.093,
    }
    if n <= 1:
        return 0.0
    return table.get(n, 1.96)


def uncertainty_stats(values: list[float]) -> tuple[float, float, float]:
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    halfwidth = student_t_critical_95(len(values)) * std / math.sqrt(max(len(values), 1))
    return mean, std, halfwidth


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        grouped.setdefault(result["method"], []).append(result)
    summary: dict[str, Any] = {}
    numeric_keys = [
        "train_accuracy",
        "test_accuracy",
        "train_balanced_accuracy",
        "test_balanced_accuracy",
        "train_loss",
        "test_loss",
    ]
    for method, rows in grouped.items():
        method_summary: dict[str, Any] = {"num_seeds": len(rows)}
        for key in numeric_keys:
            values = [row["final_metrics"][key] for row in rows]
            mean, std, ci95 = uncertainty_stats(values)
            method_summary[f"final_{key}_mean"] = mean
            method_summary[f"final_{key}_std"] = std
            method_summary[f"final_{key}_ci95"] = ci95
        for key in ["best_test_accuracy", "total_time_seconds", "seconds_per_epoch", "parameter_count", "active_parameter_count", "effective_task_parameter_count", "trainable_parameter_count"]:
            values = [row[key] for row in rows]
            mean, std, ci95 = uncertainty_stats(values)
            method_summary[f"{key}_mean"] = mean
            method_summary[f"{key}_std"] = std
            method_summary[f"{key}_ci95"] = ci95
        for key in ["epochs_to_90_train_accuracy", "epochs_to_100_train_accuracy"]:
            values = [row[key] for row in rows if row[key] is not None]
            method_summary[f"{key}_mean"] = statistics.mean(values) if values else None
            method_summary[f"{key}_success_fraction"] = len(values) / len(rows)
        summary[method] = method_summary
    return summary


def run_benchmarks(config: BenchmarkConfig, output_dir: str | Path) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(asdict(config), handle, indent=2)
    results = []
    for seed in config.seeds:
        for method in config.methods:
            print(f"[zgng] task={config.task} method={method} seed={seed}", flush=True)
            results.append(train_single(method, seed, config, output))
    summary = summarize_results(results)
    aggregate = {"config": asdict(config), "summary": summary, "run_ids": [r["run_id"] for r in results]}
    with (output / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(aggregate, handle, indent=2)
    return aggregate


def tune_method_hyperparameters(
    base_config: BenchmarkConfig,
    method: str,
    output_dir: Path,
    *,
    weight_lrs: list[float],
    adam_lrs: list[float],
    meta_lrs: list[float],
    tuning_epochs: int,
    tuning_seed: int,
) -> dict[str, Any]:
    """Small validation-based hyperparameter screen for one method.

    Validation accuracy is primary and validation loss breaks ties.  If the task
    is too small for a validation split (as XOR effectively is), train metrics
    are used and the limitation is recorded in the output.  This is a controlled
    screen, not a claim of exhaustive optimization.
    """
    tune_root = output_dir / "tuning" / method
    tune_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    uses_adam = method in {"adam", "adamw"}
    uses_meta = method in META_TRAINED_METHODS
    meta_grid = meta_lrs if uses_meta else [base_config.meta_lr]
    main_grid = adam_lrs if uses_adam else weight_lrs
    for main_lr in main_grid:
        for meta_lr in meta_grid:
            overrides = {"adam_lr": main_lr} if uses_adam else {"weight_lr": main_lr}
            overrides["meta_lr"] = meta_lr
            trial_config = replace(
                base_config,
                epochs=tuning_epochs,
                seeds=[tuning_seed],
                methods=[method],
                validation_fraction=base_config.validation_fraction or 0.25,
                checkpoint=False,
                permutation_tests=False,
                method_overrides={},
                **overrides,
            )
            trial_dir = tune_root / f"main{main_lr:g}_meta{meta_lr:g}"
            try:
                result = train_single(method, tuning_seed, trial_config, trial_dir)
                metrics = result["final_metrics"]
                validation_available = "val_accuracy" in metrics
                score_accuracy = metrics.get("val_accuracy", metrics["train_accuracy"])
                score_loss = metrics.get("val_loss", metrics["train_loss"])
                rows.append(
                    {
                        "main_lr": main_lr,
                        "meta_lr": meta_lr,
                        "score_accuracy": score_accuracy,
                        "score_loss": score_loss,
                        "validation_available": validation_available,
                        "final_metrics": metrics,
                        "run_id": result["run_id"],
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "main_lr": main_lr,
                        "meta_lr": meta_lr,
                        "error": repr(exc),
                        "score_accuracy": -1.0,
                        "score_loss": float("inf"),
                        "validation_available": False,
                    }
                )
    valid = [row for row in rows if "error" not in row]
    if not valid:
        raise RuntimeError(f"all hyperparameter trials failed for {method}")
    best = max(valid, key=lambda row: (row["score_accuracy"], -row["score_loss"]))
    output = {"method": method, "best": best, "trials": rows}
    with (tune_root / "tuning_results.json").open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    return output


def run_tuned_benchmarks(
    config: BenchmarkConfig,
    output_dir: str | Path,
    *,
    weight_lrs: list[float] | None = None,
    adam_lrs: list[float] | None = None,
    meta_lrs: list[float] | None = None,
    tuning_epochs: int = 60,
    tuning_seed: int = 0,
) -> dict[str, Any]:
    """Tune each method with equal small search effort, then run final seeds."""
    output = Path(output_dir)
    weight_lrs = weight_lrs or [config.weight_lr / 2, config.weight_lr, config.weight_lr * 2]
    adam_lrs = adam_lrs or [config.adam_lr / 2, config.adam_lr, config.adam_lr * 2]
    meta_lrs = meta_lrs or [config.meta_lr / 2, config.meta_lr, config.meta_lr * 2]
    overrides: dict[str, dict[str, Any]] = {}
    tuning_summary: dict[str, Any] = {}
    for method in config.methods:
        print(f"[zgng:tune] method={method}", flush=True)
        tuned = tune_method_hyperparameters(
            config,
            method,
            output,
            weight_lrs=weight_lrs,
            adam_lrs=adam_lrs,
            meta_lrs=meta_lrs,
            tuning_epochs=tuning_epochs,
            tuning_seed=tuning_seed,
        )
        best = tuned["best"]
        if method in {"adam", "adamw"}:
            overrides[method] = {"adam_lr": best["main_lr"]}
        else:
            overrides[method] = {"weight_lr": best["main_lr"]}
        if method in META_TRAINED_METHODS:
            overrides[method]["meta_lr"] = best["meta_lr"]
        tuning_summary[method] = tuned
    final_config = replace(config, method_overrides=overrides, validation_fraction=0.0)
    aggregate = run_benchmarks(final_config, output)
    aggregate["tuning"] = {
        "weight_lrs": weight_lrs,
        "adam_lrs": adam_lrs,
        "meta_lrs": meta_lrs,
        "tuning_epochs": tuning_epochs,
        "tuning_seed": tuning_seed,
        "method_overrides": overrides,
    }
    with (output / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(aggregate, handle, indent=2)
    return aggregate


def _train_phase(
    model: torch.nn.Module,
    dataset: DatasetSplit,
    method: str,
    main_optimizer,
    meta_optimizer,
    task_params: list[torch.nn.Parameter],
    config: BenchmarkConfig,
    epochs: int,
    device: torch.device,
) -> None:
    for _ in range(epochs):
        model.zero_grad(set_to_none=True)
        fisher_matrix = None
        diagonal_fisher = None
        if method in NATURAL_METHODS:
            fisher_matrix, diagonal_fisher = compute_fisher(model, dataset, task_params, config)
        logits = model(dataset.x_train)
        base_loss = Fnn.cross_entropy(logits, dataset.y_train)
        loss, _ = regularized_loss(model, base_loss, config, sharpness=1.0)
        loss.backward()
        if isinstance(main_optimizer, SpectralZetaOptimizer):
            main_optimizer.step(
                fisher=fisher_matrix if diagonal_fisher is None else None,
                diagonal_fisher=diagonal_fisher,
            )
        elif isinstance(main_optimizer, ZGNGOptimizer):
            if method in SVD_GATE_METHODS:
                rarity_mode = (
                    "zipf"
                    if method == "zipf_svd_precond"
                    else ("empirical" if method == "emp_svd_precond" else "uniform")
                )
                gates, _ = compute_svd_ranked_gates(model, dataset.x_train, rarity_mode=rarity_mode)
                gate_diag = parameter_aligned_gate_vector(
                    model, task_params, gates, floor=config.gate_floor, default=1.0
                )
            else:
                use_gates = method not in {"ngd", "zgng_forward", "prime_shared_only"} and hasattr(model, "gate_matrices")
                if use_gates:
                    gates = model.gate_matrices(detach=True)
                    gate_diag = parameter_aligned_gate_vector(
                        model, task_params, gates, floor=config.gate_floor, default=1.0
                    )
                else:
                    gate_diag = torch.ones(sum(p.numel() for p in task_params), device=device)
            main_optimizer.step(
                fisher=fisher_matrix if diagonal_fisher is None else None,
                diagonal_fisher=diagonal_fisher,
                gate_diag=gate_diag,
            )
        else:
            main_optimizer.step()
        if meta_optimizer is not None:
            meta_optimizer.step()


def run_sequential_benchmarks(config: BenchmarkConfig, output_dir: str | Path) -> dict[str, Any]:
    """Train on Task A then Task B on disjoint 5-bit domains and measure forgetting."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    device = resolve_device(config.device)
    task_a_raw, task_b_raw = sequential_boolean_datasets()
    task_a = DatasetSplit(
        task_a_raw.x_train.to(device),
        task_a_raw.y_train.to(device),
        task_a_raw.x_test.to(device),
        task_a_raw.y_test.to(device),
        task_a_raw.input_dim,
        task_a_raw.output_dim,
        task_a_raw.metadata,
    )
    task_b = DatasetSplit(
        task_b_raw.x_train.to(device),
        task_b_raw.y_train.to(device),
        task_b_raw.x_test.to(device),
        task_b_raw.y_test.to(device),
        task_b_raw.input_dim,
        task_b_raw.output_dim,
        task_b_raw.metadata,
    )
    per_run: list[dict[str, Any]] = []
    for seed in config.seeds:
        for method in config.methods:
            print(f"[zgng:seq] method={method} seed={seed}", flush=True)
            set_seed(seed + config.random_seed_offset)
            model = make_model(method, task_a, config, seed).to(device)
            if method in PRIME_METHODS and method not in META_TRAINED_METHODS and hasattr(model, "set_meta_trainable"):
                model.set_meta_trainable(False)
            main_opt, meta_opt, task_params, _ = build_optimizers(model, method, config)
            _train_phase(model, task_a, method, main_opt, meta_opt, task_params, config, config.epochs, device)
            after_a = evaluate(model, task_a)
            _train_phase(model, task_b, method, main_opt, meta_opt, task_params, config, config.epochs, device)
            after_b_on_a = evaluate(model, task_a)
            after_b_on_b = evaluate(model, task_b)
            forgetting = after_a["test_accuracy"] - after_b_on_a["test_accuracy"]
            per_run.append(
                {
                    "method": method,
                    "seed": seed,
                    "task_a_after_a": after_a["test_accuracy"],
                    "task_a_after_b": after_b_on_a["test_accuracy"],
                    "task_b_after_b": after_b_on_b["test_accuracy"],
                    "forgetting": forgetting,
                    "average_final_accuracy": 0.5 * (after_b_on_a["test_accuracy"] + after_b_on_b["test_accuracy"]),
                    "trainable_parameter_count": count_parameters(model, trainable_only=True),
                }
            )
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in per_run:
        grouped.setdefault(row["method"], []).append(row)
    summary: dict[str, Any] = {}
    for method, rows in grouped.items():
        entry: dict[str, Any] = {"num_seeds": len(rows)}
        for key in ["task_a_after_a", "task_a_after_b", "task_b_after_b", "forgetting", "average_final_accuracy"]:
            mean, std, ci95 = uncertainty_stats([r[key] for r in rows])
            entry[f"{key}_mean"] = mean
            entry[f"{key}_std"] = std
            entry[f"{key}_ci95"] = ci95
        summary[method] = entry
    aggregate = {"config": asdict(config), "summary": summary, "runs": per_run}
    with (output / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(aggregate, handle, indent=2)
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description="Run small ZGNG benchmark suites")
    parser.add_argument("--config", required=True, help="JSON experiment configuration")
    parser.add_argument("--output", required=True, help="output directory")
    parser.add_argument("--tune", action="store_true", help="run equal-effort validation hyperparameter screen first")
    parser.add_argument("--sequential", action="store_true", help="run two-task sequential forgetting benchmark")
    parser.add_argument("--tuning-epochs", type=int, default=60)
    args = parser.parse_args()
    config = BenchmarkConfig.from_json(args.config)
    if args.sequential:
        run_sequential_benchmarks(config, args.output)
    elif args.tune:
        run_tuned_benchmarks(config, args.output, tuning_epochs=args.tuning_epochs)
    else:
        run_benchmarks(config, args.output)


if __name__ == "__main__":
    main()
