"""Differentiable prime-factor representations for neurons.

The coefficient vector ``a_i`` is continuous and bounded in ``[0,1]``.  It is a
soft conceptual exponent vector, not a claim that a fractional integer exists.
All integer-like quantities are evaluated only in logarithmic space.  No
integer factorization is performed anywhere in the model or backward pass.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn

from .zeta_metric import first_primes


def softmin2(x: torch.Tensor, y: torch.Tensor, temperature: float | torch.Tensor) -> torch.Tensor:
    """Smooth approximation to ``min(x,y)`` using the log-sum-exp soft minimum.

    At ``temperature=0`` the exact piecewise-differentiable minimum is used.
    The smooth approximation has the usual small downward bias (for equal
    arguments it is ``x - temperature*log(2)``), which is documented rather than
    hidden.  Small temperatures are used in experiments.
    """
    if isinstance(temperature, torch.Tensor):
        if torch.any(temperature < 0):
            raise ValueError("softmin temperature must be non-negative")
        exact = torch.eq(temperature, 0)
        if bool(torch.all(exact)):
            return torch.minimum(x, y)
    elif float(temperature) == 0.0:
        return torch.minimum(x, y)
    return -temperature * torch.logaddexp(-x / temperature, -y / temperature)


def binary_entropy(a: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    a = a.clamp(eps, 1.0 - eps)
    return -(a * torch.log(a) + (1.0 - a) * torch.log(1.0 - a))


def cosine_offdiag_mean(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Mean squared pairwise cosine similarity, excluding the diagonal."""
    if x.shape[0] < 2:
        return torch.zeros((), device=x.device, dtype=x.dtype)
    xn = x / x.norm(dim=-1, keepdim=True).clamp_min(eps)
    sim = xn @ xn.T
    n = x.shape[0]
    offdiag = sim.square().sum() - torch.diagonal(sim).square().sum()
    return offdiag / float(n * (n - 1))


def prime_factor_encoding(
    values: Sequence[int],
    num_primes: int,
    *,
    max_exponent: int = 2,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Fixed capped prime-factor encodings of positive integers.

    The coefficient for prime ``p`` is ``min(v_p(n)/max_exponent, 1)``.  This
    preserves multiplicity information approximately while respecting the
    bounded coefficient representation.  The multiplicative identity ``n=1``
    has an all-zero encoding.
    """
    if max_exponent < 1:
        raise ValueError("max_exponent must be positive")
    primes = first_primes(num_primes)
    rows = []
    for value in values:
        n = int(value)
        if n < 1:
            raise ValueError("prime factor encodings require positive integers")
        row = []
        for prime in primes:
            exponent = 0
            remainder = n
            while remainder % prime == 0:
                exponent += 1
                remainder //= prime
            row.append(min(exponent / float(max_exponent), 1.0))
        rows.append(row)
    return torch.tensor(rows, dtype=dtype)


class PrimeEncodingBank(nn.Module):
    """Prime coefficients for every layer of a network.

    Each layer owns exactly ``num_neurons x num_primes`` trainable logits.  The
    padded tensor returned by :meth:`coefficients` is only a convenience view
    for layer-indexed operations; unused padding rows are constants, not
    trainable parameters, so parameter-count controls are meaningful.
    """

    def __init__(
        self,
        layer_sizes: Sequence[int],
        num_primes: int,
        *,
        init_mean: float = -1.4,
        init_scale: float = 0.35,
        shuffle_primes: bool = False,
        shuffle_seed: int = 0,
        structured_encodings: dict[int, torch.Tensor | list[list[float]]] | None = None,
        freeze_structured: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if num_primes < 1:
            raise ValueError("num_primes must be positive")
        self.layer_sizes = tuple(int(v) for v in layer_sizes)
        self.num_layers = len(self.layer_sizes)
        self.max_neurons = max(self.layer_sizes)
        self.num_primes = int(num_primes)
        primes = torch.tensor(first_primes(num_primes), dtype=dtype)
        if shuffle_primes:
            generator = torch.Generator().manual_seed(int(shuffle_seed))
            primes = primes[torch.randperm(num_primes, generator=generator)]
        self.register_buffer("primes", primes)
        self.register_buffer("log_primes", torch.log(primes))
        structured_encodings = structured_encodings or {}
        self.structured_layers = tuple(sorted(int(k) for k in structured_encodings))
        logits = []
        for layer_index, size in enumerate(self.layer_sizes):
            if layer_index in structured_encodings:
                fixed = torch.as_tensor(structured_encodings[layer_index], dtype=dtype)
                if fixed.shape != (size, self.num_primes):
                    raise ValueError(
                        f"structured encoding for layer {layer_index} has shape {tuple(fixed.shape)}, "
                        f"expected {(size, self.num_primes)}"
                    )
                clamped = fixed.clamp(1e-4, 1.0 - 1e-4)
                fixed_logits = torch.logit(clamped)
                logits.append(nn.Parameter(fixed_logits.clone(), requires_grad=not freeze_structured))
            else:
                logits.append(nn.Parameter(torch.randn(size, self.num_primes, dtype=dtype) * init_scale + init_mean))
        self.coefficient_logits = nn.ParameterList(logits)

    def coefficients(self, sharpness: float | torch.Tensor = 1.0) -> torch.Tensor:
        """Bounded continuous coefficients in ``[0,1]``.

        ``sharpness`` is an optional annealing parameter.  Values greater than
        one push the sigmoid toward its saturated regions without ever doing a
        non-differentiable rounding operation.
        """
        rows = []
        for logits in self.coefficient_logits:
            coefficients = torch.sigmoid(logits * sharpness)
            if coefficients.shape[0] < self.max_neurons:
                padding = torch.zeros(
                    self.max_neurons - coefficients.shape[0],
                    self.num_primes,
                    device=coefficients.device,
                    dtype=coefficients.dtype,
                )
                coefficients = torch.cat([coefficients, padding], dim=0)
            rows.append(coefficients)
        return torch.stack(rows, dim=0)

    def layer_coefficients(self, layer_index: int, sharpness: float | torch.Tensor = 1.0) -> torch.Tensor:
        size = self.layer_sizes[layer_index]
        return self.coefficients(sharpness)[layer_index, :size]

    def valid_coefficients(self, sharpness: float | torch.Tensor = 1.0) -> list[torch.Tensor]:
        all_coefficients = self.coefficients(sharpness)
        return [all_coefficients[i, :size] for i, size in enumerate(self.layer_sizes)]

    def log_integer_encodings(self, sharpness: float | torch.Tensor = 1.0) -> list[torch.Tensor]:
        """Return ``log N_i`` for each layer in numerically safe logarithmic space."""
        return [a @ self.log_primes for a in self.valid_coefficients(sharpness)]

    def pairwise_overlap(
        self,
        pre_coefficients: torch.Tensor,
        post_coefficients: torch.Tensor,
        *,
        softmin_temperature: float | torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Differentiable shared-prime overlap, shaped ``(num_pre, num_post)``."""
        if pre_coefficients.ndim != 2 or post_coefficients.ndim != 2:
            raise ValueError("coefficient matrices must be rank two")
        weights = self.log_primes if weights is None else weights
        shared = softmin2(
            pre_coefficients.unsqueeze(1),
            post_coefficients.unsqueeze(0),
            softmin_temperature,
        )
        return (shared * weights).sum(dim=-1)

    def regularization_losses(
        self,
        *,
        target_density: float = 0.18,
        min_density: float = 0.03,
        sharpness: float | torch.Tensor = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Anti-collapse and sparsity regularizers.

        The budget term is two-sided: a completely empty representation and an
        entirely saturated representation are both penalized.  Similarity and
        usage-balance terms discourage the trivial solutions in which every
        neuron chooses the same prime or one prime dominates every neuron.
        """
        layers = self.valid_coefficients(sharpness)
        flat = torch.cat([x.reshape(-1, x.shape[-1]) for x in layers], dim=0)
        density = flat.mean()
        upper = torch.relu(density - target_density).square()
        lower = torch.relu(torch.as_tensor(min_density, device=density.device, dtype=density.dtype) - density).square()
        entropy = binary_entropy(flat).mean()
        similarity = torch.stack([cosine_offdiag_mean(x) for x in layers]).mean()
        usage = torch.stack([x.mean(dim=0) for x in layers], dim=0).mean(dim=0)
        usage_balance = usage.var(unbiased=False) / usage.mean().square().clamp_min(1e-8)
        saturation = (flat * (1.0 - flat)).mean()
        return {
            "density": density,
            "budget_violation": upper + lower,
            "l1_sparsity": flat.mean(),
            "binary_entropy": entropy,
            "within_layer_similarity": similarity,
            "usage_balance": usage_balance,
            "saturation": saturation,
        }

    @staticmethod
    def annealing_sharpness(step: int, total_steps: int, *, start: float = 1.0, end: float = 4.0) -> float:
        """Cosine schedule for optional annealing toward near-binary coefficients."""
        if total_steps <= 0:
            return end
        t = min(max(step / total_steps, 0.0), 1.0)
        return float(start + (end - start) * 0.5 * (1.0 - math.cos(math.pi * t)))

    def extra_repr(self) -> str:
        return f"layer_sizes={self.layer_sizes}, num_primes={self.num_primes}"
