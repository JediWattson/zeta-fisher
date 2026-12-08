import torch
import torch.nn.functional as Fnn

from zgng.benchmarks import BenchmarkConfig, train_single
from zgng.data import xor_dataset
from zgng.fisher_geometry import exact_fisher
from zgng.models import PlainMLP
from zgng.spectral_zeta import (
    SpectralZetaOptimizer,
    adaptive_spectral_exponent,
    compute_svd_ranked_gates,
    fit_truncated_zipf_mle,
    spectral_zeta_stats,
)


def test_fit_truncated_zipf_mle_recovers_true_power_law():
    ranks = torch.arange(1, 21, dtype=torch.float64)
    true_s = 1.75
    energies = ranks.pow(-true_s)
    energies = energies / energies.sum()
    s_hat, curv, probs = fit_truncated_zipf_mle(energies)
    assert abs(s_hat - true_s) < 1e-4
    assert curv > 0
    assert torch.allclose(probs.double(), energies, atol=1e-4)


def test_spectral_zeta_stats_and_adaptive_exponent():
    flat = torch.ones(10)
    ill = torch.logspace(-6, 1, 10)
    s_flat, st_flat = adaptive_spectral_exponent(flat)
    s_ill, st_ill = adaptive_spectral_exponent(ill)
    assert s_flat == 1.0
    assert 0.35 <= s_ill < s_flat
    assert st_ill["spectral_zeta_curvature"] > st_flat["spectral_zeta_curvature"]
    st = spectral_zeta_stats(ill, s=0.5)
    assert st["effective_rank"] > 1.0


def test_spectral_zeta_s1_matches_exact_ngd():
    data = xor_dataset()
    torch.manual_seed(0)
    m1 = PlainMLP(2, [3], 2)
    torch.manual_seed(0)
    m2 = PlainMLP(2, [3], 2)

    p1 = m1.task_parameters()
    p2 = m2.task_parameters()
    f1 = exact_fisher(m1, data.x_train, p1)
    f2 = exact_fisher(m2, data.x_train, p2)

    Fnn.cross_entropy(m1(data.x_train), data.y_train).backward()
    Fnn.cross_entropy(m2(data.x_train), data.y_train).backward()

    from zgng.zgng_optimizer import ZGNGOptimizer

    opt1 = SpectralZetaOptimizer(p1, lr=0.05, s=1.0, adaptive=False, eps=1e-2, max_step_norm=None)
    opt2 = ZGNGOptimizer(p2, lr=0.05, lambda_gate=0.0, eps=1e-2, max_step_norm=None)
    opt1.step(fisher=f1)
    opt2.step(fisher=f2, gate_diag=torch.ones(sum(p.numel() for p in p2)))
    for a, b in zip(p1, p2, strict=True):
        assert torch.allclose(a, b, atol=1e-5)


def test_compute_svd_ranked_gates_modes_and_shapes():
    torch.manual_seed(0)
    model = PlainMLP(2, [4], 2)
    data = xor_dataset()
    for mode in ["zipf", "empirical", "uniform"]:
        gates, stats = compute_svd_ranked_gates(model, data.x_train, rarity_mode=mode)
        assert len(gates) == 2
        assert gates[0].shape == model.layers[0].weight.shape
        assert gates[1].shape == model.layers[1].weight.shape
        assert all(torch.isfinite(g).all() for g in gates)
        assert stats["svd_zipf_s_mean"] > 0


def test_spectral_and_svd_methods_run_in_benchmark(tmp_path):
    for method in ["spectral_zeta_s05", "spectral_zeta_adaptive", "zipf_svd_precond", "emp_svd_precond"]:
        cfg = BenchmarkConfig(
            task="xor",
            hidden_sizes=[3],
            epochs=2,
            eval_every=1,
            seeds=[0],
            methods=[method],
            checkpoint=False,
        )
        res = train_single(method, 0, cfg, tmp_path)
        assert res["final_metrics"]["train_accuracy"] >= 0
        assert res["trainable_meta_parameter_count"] == 0
