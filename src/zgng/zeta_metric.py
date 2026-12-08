"""Riemann-zeta statistics used by ZGNG.

The functions in this module concern the one-parameter zeta distribution
``P_s(n) = n^-s / zeta(s)``.  Its Fisher information with respect to ``s`` is
``Var_s[log n] = d^2 log zeta(s) / ds^2``.  This metric is *not* the Fisher
information metric of a neural network; the two objects live in different
parameter spaces and are intentionally kept separate in the implementation.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch


def first_primes(count: int) -> list[int]:
    """Return the first ``count`` prime numbers using a small sieve."""
    if count < 1:
        return []
    # Rosser's theorem gives a safe upper bound for count >= 6.  The padding
    # keeps the sieve simple for very small counts.
    bound = max(32, int(count * (math.log(max(count, 2)) + math.log(math.log(max(count, 3))) + 2)))
    sieve = [True] * (bound + 1)
    sieve[0:2] = [False, False]
    for p in range(2, int(math.sqrt(bound)) + 1):
        if sieve[p]:
            sieve[p * p :: p] = [False] * len(sieve[p * p :: p])
    primes = [n for n, is_prime in enumerate(sieve) if is_prime]
    if len(primes) < count:  # pragma: no cover - only hit for pathological count
        raise ValueError(f"sieve bound {bound} did not yield {count} primes")
    return primes[:count]


def prime_tensor(count: int, *, device=None, dtype=torch.float32) -> torch.Tensor:
    return torch.tensor(first_primes(count), device=device, dtype=dtype)


def _scalar_or_batch_s(s: torch.Tensor) -> tuple[torch.Tensor, torch.Size]:
    original_shape = s.shape
    return s.reshape(-1, 1), original_shape


def zeta_series(s: torch.Tensor, n_terms: int = 4096) -> torch.Tensor:
    """Truncated zeta series, differentiable with respect to ``s``.

    The truncation error is negligible for the moderately large values of ``s``
    used in the toy experiments, but it is explicitly finite rather than a
    symbolic special function.  Tests compare it with the Euler-prime metric at
    a tolerance appropriate for this truncation.
    """
    if torch.any(s <= 1):
        raise ValueError("zeta series requires s > 1")
    n = torch.arange(1, n_terms + 1, device=s.device, dtype=s.dtype)
    log_n = torch.log(n)
    sb, shape = _scalar_or_batch_s(s)
    values = torch.exp(-sb * log_n).sum(dim=1)
    return values.reshape(shape)


def log_zeta_series(s: torch.Tensor, n_terms: int = 4096) -> torch.Tensor:
    return torch.log(zeta_series(s, n_terms=n_terms))


def zeta_fisher_series(s: torch.Tensor, n_terms: int = 4096) -> torch.Tensor:
    """Fisher information of the truncated zeta distribution with respect to ``s``.

    For the infinite distribution this equals ``d^2 log zeta / ds^2``.  The
    computation uses the variance form directly, which is numerically stable and
    differentiable.  This is unrelated to the parameter-space Fisher matrix of
    any neural network.
    """
    if torch.any(s <= 1):
        raise ValueError("zeta Fisher metric requires s > 1")
    n = torch.arange(1, n_terms + 1, device=s.device, dtype=s.dtype)
    log_n = torch.log(n)
    sb, shape = _scalar_or_batch_s(s)
    log_weights = -sb * log_n
    log_z = torch.logsumexp(log_weights, dim=1, keepdim=True)
    probs = torch.exp(log_weights - log_z)
    mean_log_n = (probs * log_n).sum(dim=1)
    second_moment = (probs * log_n.square()).sum(dim=1)
    variance = second_moment - mean_log_n.square()
    return variance.reshape(shape)


def euler_prime_contributions(s: torch.Tensor, primes: torch.Tensor) -> torch.Tensor:
    """Prime-resolved contributions to the zeta Fisher metric.

    Each term is ``p^s (log p)^2 / (p^s - 1)^2``.  Algebraically, with
    ``q=p^-s``, this is ``(log p)^2 q / (1-q)^2``.  The latter expression is
    more numerically stable for large ``s log p``.
    """
    if torch.any(s <= 1):
        raise ValueError("Euler metric requires s > 1")
    log_p = torch.log(primes.to(device=s.device, dtype=s.dtype))
    while log_p.ndim < s.ndim + 1:
        log_p = log_p.unsqueeze(0)
    q = torch.exp(-s.unsqueeze(-1) * log_p)
    contributions = log_p.square() * q / torch.square(1.0 - q)
    return contributions.squeeze(0) if s.ndim == 0 else contributions


def euler_metric(s: torch.Tensor, num_primes: int = 256) -> torch.Tensor:
    primes = prime_tensor(num_primes, device=s.device, dtype=s.dtype)
    return euler_prime_contributions(s, primes).sum(dim=-1)


def zeta_expected_min_overlap(
    s: torch.Tensor,
    primes: torch.Tensor,
    *,
    capped_at_one: bool = True,
) -> torch.Tensor:
    """Expected shared exponent overlap under independent zeta-distributed integers.

    For prime ``p`` and ``q=p^-s``, the exponent of ``p`` in a zeta-distributed
    integer is geometric with ``P(V=k)=(1-q)q^k``.  For two independent integers,
    ``E[min(V,V')] = q^2/(1-q^2)``.  Because the differentiable encoding bounds
    coefficients to at most one, the capped baseline uses
    ``E[min(V,V',1)] = P(min(V,V') >= 1) = q^2``.

    The returned tensor is the sum of per-prime logarithmic contributions.
    """
    if torch.any(s <= 1):
        raise ValueError("zeta overlap baseline requires s > 1")
    log_p = torch.log(primes.to(device=s.device, dtype=s.dtype))
    q = torch.exp(-s.unsqueeze(-1) * log_p) if s.ndim else torch.exp(-s * log_p)
    if capped_at_one:
        factors = q.square()
    else:
        factors = q.square() / (1.0 - q.square())
    values = factors * log_p
    return values.sum(dim=-1)


def empirical_prime_frequencies(*coefficient_matrices: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Empirical usage frequencies of prime coefficients.

    Parameters are coefficient matrices shaped ``(num_neurons, num_primes)``.
    The result is the mean usage per prime across all supplied neurons.  A small
    floor avoids infinite rarity scores.  It is intentionally unnormalised: the
    coefficients are intensities in ``[0,1]``, not a categorical distribution.
    """
    if not coefficient_matrices:
        raise ValueError("at least one coefficient matrix is required")
    means = [c.mean(dim=0) for c in coefficient_matrices]
    return torch.stack(means, dim=0).mean(dim=0).clamp_min(eps)


def metric_consistency_report(s_value: float, num_primes: int = 128, n_terms: int = 4096) -> dict[str, float]:
    """Numerically compare the variance and Euler-product forms of the zeta metric."""
    s = torch.tensor(float(s_value), dtype=torch.float64)
    series = zeta_fisher_series(s, n_terms=n_terms)
    primes = prime_tensor(num_primes, dtype=torch.float64)
    euler = euler_prime_contributions(s, primes).sum()
    return {
        "s": float(s_value),
        "series_fisher": float(series),
        "euler_fisher_first_primes": float(euler),
        "absolute_difference": float(abs(series - euler)),
        "relative_difference": float(abs(series - euler) / series.clamp_min(1e-12)),
    }
