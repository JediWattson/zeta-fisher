import torch

from zgng.zeta_metric import (
    euler_metric,
    euler_prime_contributions,
    first_primes,
    metric_consistency_report,
    prime_tensor,
    zeta_expected_min_overlap,
    zeta_fisher_series,
    zeta_series,
)


def test_first_primes():
    assert first_primes(8) == [2, 3, 5, 7, 11, 13, 17, 19]


def test_zeta_series_values():
    s = torch.tensor(2.0, dtype=torch.float64)
    value = zeta_series(s, n_terms=20000)
    assert abs(float(value) - 1.6449340668482264) < 6e-4


def test_zeta_fisher_matches_euler_product_to_truncation_tolerance():
    report = metric_consistency_report(2.0, num_primes=256, n_terms=8192)
    assert report["relative_difference"] < 2e-3
    assert report["series_fisher"] > 0


def test_zeta_fisher_matches_variance_identity():
    s = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
    n_terms = 4096
    n = torch.arange(1, n_terms + 1, dtype=torch.float64)
    log_n = torch.log(n)
    log_z = torch.logsumexp(-s * log_n, dim=0)
    probs = torch.exp(-s * log_n - log_z)
    variance = (probs * log_n.square()).sum() - (probs * log_n).sum().square()
    direct = zeta_fisher_series(s, n_terms=n_terms)
    assert torch.allclose(direct, variance, atol=1e-10)


def test_euler_prime_contribution_formula():
    s = torch.tensor(1.8, dtype=torch.float64)
    primes = prime_tensor(4, dtype=torch.float64)
    got = euler_prime_contributions(s, primes)
    expected = primes.pow(s) * torch.log(primes).square() / torch.square(primes.pow(s) - 1.0)
    assert torch.allclose(got, expected, rtol=1e-10, atol=1e-12)
    assert torch.allclose(euler_metric(s, 4), got.sum())


def test_capped_overlap_is_smaller_than_uncapped():
    s = torch.tensor(1.6, dtype=torch.float64)
    primes = prime_tensor(12, dtype=torch.float64)
    capped = zeta_expected_min_overlap(s, primes, capped_at_one=True)
    uncapped = zeta_expected_min_overlap(s, primes, capped_at_one=False)
    assert capped < uncapped
    assert capped > 0
