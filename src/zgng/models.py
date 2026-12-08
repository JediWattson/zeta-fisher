"""Small feed-forward models used by the ZGNG prototype."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch
import torch.nn.functional as Fnn
from torch import nn

from .prime_encoding import PrimeEncodingBank
from .prime_gating import LearnedDenseGate, PrimeGating


def activation_fn(name: str) -> nn.Module:
    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "sigmoid":
        return nn.Sigmoid()
    raise ValueError(f"unknown activation: {name}")


def _unique_parameters(modules: Iterable[nn.Module]) -> list[nn.Parameter]:
    result: list[nn.Parameter] = []
    seen: set[int] = set()
    for module in modules:
        for parameter in module.parameters():
            if parameter.requires_grad and id(parameter) not in seen:
                result.append(parameter)
                seen.add(id(parameter))
    return result


class PlainMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_sizes: Sequence[int],
        output_dim: int,
        *,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        sizes = [int(input_dim), *[int(v) for v in hidden_sizes], int(output_dim)]
        self.layer_sizes = sizes
        self.layers = nn.ModuleList([nn.Linear(sizes[i], sizes[i + 1]) for i in range(len(sizes) - 1)])
        self.activation = activation_fn(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for index, layer in enumerate(self.layers):
            h = layer(h)
            if index + 1 < len(self.layers):
                h = self.activation(h)
        return h

    def task_parameters(self) -> list[nn.Parameter]:
        return _unique_parameters(self.layers)

    def meta_parameters(self) -> list[nn.Parameter]:
        return []

    def current_activations(self, x: torch.Tensor) -> list[torch.Tensor]:
        activations = [x]
        h = x
        for index, layer in enumerate(self.layers):
            h = layer(h)
            if index + 1 < len(self.layers):
                h = self.activation(h)
            activations.append(h)
        return activations


class PrimeGatedMLP(nn.Module):
    """MLP whose adjacent neuron populations carry differentiable prime codes.

    The gates are meta-parameters of the optimizer/model interface.  When
    ``forward_gating`` is false they influence only gradient preconditioning or
    masking; when true they also multiply synaptic weights in the forward pass.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_sizes: Sequence[int],
        output_dim: int,
        *,
        num_primes: int = 5,
        activation: str = "tanh",
        forward_gating: bool = False,
        gate_config: dict | None = None,
        encoding_config: dict | None = None,
        prime_weight_sharing: bool = False,
        shared_weight_init: float = 0.02,
    ) -> None:
        super().__init__()
        sizes = [int(input_dim), *[int(v) for v in hidden_sizes], int(output_dim)]
        self.layer_sizes = sizes
        self.num_primes = int(num_primes)
        self.forward_gating = bool(forward_gating)
        self.layers = nn.ModuleList([nn.Linear(sizes[i], sizes[i + 1]) for i in range(len(sizes) - 1)])
        self.activation = activation_fn(activation)
        encoding_config = dict(encoding_config or {})
        self.prime_bank = PrimeEncodingBank(sizes, num_primes, **encoding_config)
        gate_config = dict(gate_config or {})
        self.gates = nn.ModuleList([PrimeGating(num_primes, **gate_config) for _ in range(len(self.layers))])
        self.prime_weight_sharing = bool(prime_weight_sharing)
        if self.prime_weight_sharing:
            self.shared_prime_weights = nn.ParameterList(
                [
                    nn.Parameter(torch.randn(sizes[i + 1], num_primes) * shared_weight_init)
                    for i in range(len(sizes) - 1)
                ]
            )
            self.sharing_strengths = nn.ParameterList(
                [nn.Parameter(torch.tensor(0.1, dtype=torch.float32)) for _ in range(len(sizes) - 1)]
            )
        else:
            self.shared_prime_weights = nn.ParameterList()
            self.sharing_strengths = nn.ParameterList()

    def compute_gate_infos(self, sharpness: float | torch.Tensor = 1.0) -> list[dict[str, torch.Tensor | None]]:
        infos = []
        for index, gate in enumerate(self.gates):
            pre = self.prime_bank.layer_coefficients(index, sharpness)
            post = self.prime_bank.layer_coefficients(index + 1, sharpness)
            infos.append(gate(pre, post, self.prime_bank.log_primes))
        return infos

    def gate_matrices(self, *, detach: bool = True, sharpness: float | torch.Tensor = 1.0) -> list[torch.Tensor]:
        infos = self.compute_gate_infos(sharpness)
        matrices = [info["gate"] for info in infos]
        if detach:
            matrices = [m.detach() for m in matrices]
        return matrices

    def effective_weight(self, index: int, gate: torch.Tensor, sharpness: float | torch.Tensor = 1.0) -> torch.Tensor:
        """Gated weight plus optional bilinear prime-shared pathway.

        The additive term is ``sum_p a_pre[p] a_post[p] U_out[p]``.  Unlike a
        purely multiplicative gate, it can tie statistical structure across
        distinct input units rather than merely rescaling independently
        initialized synaptic weights.  This is an architectural extension tested
        separately as ``zgng_shared`` rather than part of the raw ZGNG rule.
        """
        layer = self.layers[index]
        effective = layer.weight * gate
        if self.prime_weight_sharing:
            pre = self.prime_bank.layer_coefficients(index, sharpness)
            post = self.prime_bank.layer_coefficients(index + 1, sharpness)
            shared = torch.einsum("ip,jp,jp->ji", pre, post, self.shared_prime_weights[index])
            effective = effective + self.sharing_strengths[index] * shared
        return effective

    def forward(self, x: torch.Tensor, *, sharpness: float | torch.Tensor = 1.0) -> torch.Tensor:
        use_effective = self.forward_gating or self.prime_weight_sharing
        gate_infos = self.compute_gate_infos(sharpness) if self.forward_gating else None
        h = x
        for index, layer in enumerate(self.layers):
            if not use_effective:
                h = layer(h)
            else:
                if gate_infos is None:
                    gate = torch.ones_like(layer.weight)
                else:
                    gate = gate_infos[index]["gate"]
                h = Fnn.linear(h, self.effective_weight(index, gate, sharpness), layer.bias)
            if index + 1 < len(self.layers):
                h = self.activation(h)
        return h

    def current_activations(self, x: torch.Tensor, *, sharpness: float | torch.Tensor = 1.0) -> list[torch.Tensor]:
        use_effective = self.forward_gating or self.prime_weight_sharing
        gate_infos = self.compute_gate_infos(sharpness) if self.forward_gating else None
        activations = [x]
        h = x
        for index, layer in enumerate(self.layers):
            if not use_effective:
                h = layer(h)
            else:
                if gate_infos is None:
                    gate = torch.ones_like(layer.weight)
                else:
                    gate = gate_infos[index]["gate"]
                h = Fnn.linear(h, self.effective_weight(index, gate, sharpness), layer.bias)
            if index + 1 < len(self.layers):
                h = self.activation(h)
            activations.append(h)
        return activations

    def regularization_losses(
        self,
        *,
        target_density: float = 0.18,
        min_density: float = 0.03,
        sharpness: float | torch.Tensor = 1.0,
    ) -> dict[str, torch.Tensor]:
        losses = self.prime_bank.regularization_losses(
            target_density=target_density,
            min_density=min_density,
            sharpness=sharpness,
        )
        for gate_index, gate in enumerate(self.gates):
            for name, value in gate.constraint_losses().items():
                losses[f"gate{gate_index}_{name}"] = value
        return losses

    def task_parameters(self) -> list[nn.Parameter]:
        return _unique_parameters(self.layers)

    def meta_parameters(self) -> list[nn.Parameter]:
        return _unique_parameters([self.prime_bank, self.gates, self.shared_prime_weights, self.sharing_strengths])

    def set_meta_trainable(self, trainable: bool) -> None:
        for parameter in self.meta_parameters():
            parameter.requires_grad_(trainable)


class LearnedGateMLP(nn.Module):
    """Control architecture with directly learned dense multiplicative gates."""

    def __init__(
        self,
        input_dim: int,
        hidden_sizes: Sequence[int],
        output_dim: int,
        *,
        activation: str = "tanh",
        forward_gating: bool = True,
    ) -> None:
        super().__init__()
        sizes = [int(input_dim), *[int(v) for v in hidden_sizes], int(output_dim)]
        self.layer_sizes = sizes
        self.forward_gating = bool(forward_gating)
        self.layers = nn.ModuleList([nn.Linear(sizes[i], sizes[i + 1]) for i in range(len(sizes) - 1)])
        self.activation = activation_fn(activation)
        self.gates = nn.ModuleList(
            [LearnedDenseGate(sizes[i + 1], sizes[i], init=0.0) for i in range(len(sizes) - 1)]
        )

    def gate_matrices(self, *, detach: bool = True) -> list[torch.Tensor]:
        matrices = [gate() for gate in self.gates]
        return [m.detach() for m in matrices] if detach else matrices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for index, layer in enumerate(self.layers):
            weight = layer.weight * self.gates[index]() if self.forward_gating else layer.weight
            h = Fnn.linear(h, weight, layer.bias)
            if index + 1 < len(self.layers):
                h = self.activation(h)
        return h

    def current_activations(self, x: torch.Tensor) -> list[torch.Tensor]:
        activations = [x]
        h = x
        for index, layer in enumerate(self.layers):
            weight = layer.weight * self.gates[index]() if self.forward_gating else layer.weight
            h = Fnn.linear(h, weight, layer.bias)
            if index + 1 < len(self.layers):
                h = self.activation(h)
            activations.append(h)
        return activations

    def task_parameters(self) -> list[nn.Parameter]:
        return _unique_parameters(self.layers)

    def meta_parameters(self) -> list[nn.Parameter]:
        return _unique_parameters(self.gates)


class FixedGateMLP(PlainMLP):
    """Control architecture with fixed uniform or random multiplicative gates."""

    def __init__(self, *args, mode: str = "uniform", seed: int = 0, mean: float = 0.5, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if mode not in {"uniform", "random"}:
            raise ValueError("mode must be uniform or random")
        generator = torch.Generator().manual_seed(int(seed))
        gates = []
        for layer in self.layers:
            if mode == "uniform":
                gate = torch.full_like(layer.weight, float(mean))
            else:
                gate = torch.rand(layer.weight.shape, generator=generator)
            gates.append(gate)
        for index, gate in enumerate(gates):
            self.register_buffer(f"fixed_gate_{index}", gate)

    def gate_matrices(self, *, detach: bool = True) -> list[torch.Tensor]:
        matrices = [getattr(self, f"fixed_gate_{i}") for i in range(len(self.layers))]
        return [m.detach() for m in matrices] if detach else matrices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for index, layer in enumerate(self.layers):
            h = Fnn.linear(h, layer.weight * getattr(self, f"fixed_gate_{index}"), layer.bias)
            if index + 1 < len(self.layers):
                h = self.activation(h)
        return h


class SparseMLP(PlainMLP):
    """Plain MLP with fixed random sparse weight masks."""

    def __init__(self, *args, density: float = 0.5, seed: int = 0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if not 0 < density <= 1:
            raise ValueError("density must be in (0,1]")
        generator = torch.Generator().manual_seed(int(seed))
        for index, layer in enumerate(self.layers):
            mask = (torch.rand(layer.weight.shape, generator=generator) < density).to(layer.weight.dtype)
            self.register_buffer(f"sparse_mask_{index}", mask)
        self.density = float(density)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for index, layer in enumerate(self.layers):
            h = Fnn.linear(h, layer.weight * getattr(self, f"sparse_mask_{index}"), layer.bias)
            if index + 1 < len(self.layers):
                h = self.activation(h)
        return h


def effective_task_parameter_count(model: nn.Module) -> float:
    """Continuous effective count of task-network parameters.

    Multiplicative gate or mask values are squared because they scale the
    weight magnitude multiplicatively.  Bias parameters count as active when
    nonzero.  Meta-parameters defining the gates are not included.
"""
    total = 0.0
    with torch.no_grad():
        gates = model.gate_matrices(detach=True) if hasattr(model, "gate_matrices") else None
        layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
        for index, layer in enumerate(layers):
            mask = getattr(model, f"sparse_mask_{index}", None)
            if mask is not None:
                multiplier = mask.detach()
            elif gates is not None and index < len(gates):
                multiplier = gates[index].detach()
            else:
                multiplier = torch.ones_like(layer.weight)
            total += float(multiplier.square().sum().item())
            if layer.bias is not None:
                total += float((layer.bias.detach().abs() > 1e-8).sum().item())
    return total


def count_parameters(model: nn.Module, *, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


def active_parameter_count(model: nn.Module, threshold: float = 1e-8) -> int:
    """Count functionally active synaptic weights and biases.

    Fixed sparse masks, fixed gates, and learned multiplicative gates are taken
    into account.  Prime-bank and gate hyperparameters are intentionally not
    included; they are reported separately as meta-parameters in benchmark
    results.  This measure is imperfect for soft gates because no continuous
    gate is exactly inactive, so a nonzero threshold should be interpreted as
    an effective-activity criterion.
"""
    total = 0
    with torch.no_grad():
        gates = model.gate_matrices(detach=True) if hasattr(model, "gate_matrices") else None
        layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
        for index, layer in enumerate(layers):
            mask = getattr(model, f"sparse_mask_{index}", None)
            if mask is not None:
                active = mask
            elif gates is not None and index < len(gates):
                active = gates[index]
            else:
                active = layer.weight.detach()
            total += int((active.detach().abs() > threshold).sum().item())
            if layer.bias is not None:
                total += int((layer.bias.detach().abs() > threshold).sum().item())
    return total
