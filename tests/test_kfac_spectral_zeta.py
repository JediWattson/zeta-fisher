import torch
import torch.nn.functional as Fnn

from zgng.kfac_spectral_zeta import (
    KFACSpectralZetaOptimizer,
    adaptive_kronecker_exponent,
    kronecker_spectral_zeta_stats,
)
from zgng.models import PlainMLP
from zgng.spectral_zeta import spectral_zeta_stats


def test_kronecker_spectral_zeta_factorizes_exactly():
    torch.manual_seed(0)
    mg = torch.randn(4, 4, dtype=torch.float64)
    ma = torch.randn(5, 5, dtype=torch.float64)
    g = mg @ mg.T + 0.1 * torch.eye(4, dtype=torch.float64)
    a = ma @ ma.T + 0.1 * torch.eye(5, dtype=torch.float64)
    kron = torch.kron(g, a)

    eig_g = torch.linalg.eigvalsh(g)
    eig_a = torch.linalg.eigvalsh(a)
    eig_k = torch.linalg.eigvalsh(kron)

    for s in [0.0, 0.5, 0.75, 1.0]:
        factored = kronecker_spectral_zeta_stats(eig_g, eig_a, s=s)
        dense = spectral_zeta_stats(eig_k, s=s)
        assert abs(factored["log_spectral_zeta"] - dense["log_spectral_zeta"]) < 1e-10
        assert abs(factored["spectral_zeta_curvature"] - dense["spectral_zeta_curvature"]) < 1e-10
        assert abs(factored["spectral_entropy"] - dense["spectral_entropy"]) < 1e-10


def test_single_layer_kfac_matches_dense_kronecker_power():
    torch.manual_seed(1)
    layer = torch.nn.Linear(4, 3, bias=True).double()
    x = torch.randn(6, 4, dtype=torch.float64)
    y = torch.randint(0, 3, (6,))

    damping = 0.04
    s = 0.5
    with KFACSpectralZetaOptimizer(
        layer,
        lr=0.1,
        s=s,
        adaptive=False,
        damping=damping,
        factored_damping=False,
        ema_decay=0.0,
        kl_clip=None,
    ) as opt:
        w_before = layer.weight.detach().clone()
        b_before = layer.bias.detach().clone()

        logits = layer(x)
        loss = Fnn.cross_entropy(logits, y)
        loss.backward()

        # Manually compute exact Kronecker damped F^{-s} vec(grad)
        a_aug = torch.cat([x, torch.ones(6, 1, dtype=torch.float64)], dim=1)
        a_cov = (a_aug.T @ a_aug) / 6.0
        probs = torch.softmax(logits.detach(), dim=-1)
        one_hot = Fnn.one_hot(y, 3).double()
        g_per_sample = probs - one_hot
        g_cov = (g_per_sample.T @ g_per_sample) / 6.0

        sqrt_d = damping ** 0.5
        a_d = a_cov + sqrt_d * torch.eye(5, dtype=torch.float64)
        g_d = g_cov + sqrt_d * torch.eye(3, dtype=torch.float64)
        kron_d = torch.kron(g_d, a_d)
        eigs, vecs = torch.linalg.eigh(kron_d)
        grad_aug = torch.cat([layer.weight.grad.detach(), layer.bias.grad.detach().unsqueeze(1)], dim=1)
        vec_grad = grad_aug.reshape(-1)
        expected_dir = (vecs @ ((vecs.T @ vec_grad) * eigs.pow(-s))).reshape(3, 5)

        opt.step()
        actual_dir_w = (w_before - layer.weight.detach()) / 0.1
        actual_dir_b = (b_before - layer.bias.detach()) / 0.1
        actual_dir = torch.cat([actual_dir_w, actual_dir_b.unsqueeze(1)], dim=1)
        assert torch.allclose(actual_dir, expected_dir, rtol=1e-5, atol=1e-6)


def test_kfac_g_covariance_is_batch_size_invariant():
    torch.manual_seed(2)
    x = torch.randn(5, 4)
    y = torch.randint(0, 3, (5,))
    x4 = x.repeat(4, 1)
    y4 = y.repeat(4)

    torch.manual_seed(7)
    m1 = PlainMLP(4, [6], 3)
    torch.manual_seed(7)
    m2 = PlainMLP(4, [6], 3)

    with (
        KFACSpectralZetaOptimizer(m1, lr=0.05, s=0.75, ema_decay=0.0, kl_clip=None) as opt1,
        KFACSpectralZetaOptimizer(m2, lr=0.05, s=0.75, ema_decay=0.0, kl_clip=None) as opt2,
    ):
        Fnn.cross_entropy(m1(x), y).backward()
        Fnn.cross_entropy(m2(x4), y4).backward()
        opt1.step()
        opt2.step()
        for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
            assert torch.allclose(p1, p2, rtol=1e-5, atol=1e-6)


def test_adaptive_kronecker_exponent_tempers_ill_conditioned_layer():
    flat_g = torch.ones(6)
    flat_a = torch.ones(8)
    ill_g = torch.logspace(-5, 1, 6)
    ill_a = torch.logspace(-5, 1, 8)
    s_flat, _ = adaptive_kronecker_exponent(flat_g, flat_a, target_log_spread=1.5)
    s_ill, st_ill = adaptive_kronecker_exponent(ill_g, ill_a, target_log_spread=1.5)
    assert s_flat == 1.0
    assert 0.35 <= s_ill < 0.7
    assert st_ill["spectral_zeta_curvature"] > 5.0


def test_kfac_spectral_zeta_reduces_loss_on_multilayer_mlp():
    torch.manual_seed(0)
    x = torch.randn(32, 12)
    y = ((x[:, 0] * x[:, 1] > 0).long() + 2 * (x[:, 2] > 0).long())
    model = PlainMLP(12, [16, 8], 4)
    initial_loss = float(Fnn.cross_entropy(model(x), y))
    with KFACSpectralZetaOptimizer(
        model,
        lr=0.08,
        adaptive=True,
        target_log_spread=1.5,
        damping=1e-2,
        ema_decay=0.9,
        kl_clip=1e-2,
        momentum=0.5,
        weight_decay=1e-3,
    ) as opt:
        for _ in range(25):
            opt.zero_grad(set_to_none=True)
            loss = Fnn.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
        final_loss = float(Fnn.cross_entropy(model(x), y))
        assert final_loss < initial_loss * 0.4
        assert 0.35 <= opt.last_stats["kfac_s_mean"] <= 1.0


def test_scaled_benchmark_datasets_and_runner_smoke():
    from zgng.kfac_benchmarks import (
        make_ill_conditioned_multiclass,
        make_noisy_image_patches,
        make_sequential_4task,
        train_scaled_single,
    )

    s1 = make_ill_conditioned_multiclass(n_train=64, n_val=16, n_test=16, dim=16, seed=0)
    assert s1.x_train.shape == (64, 16)
    s2 = make_noisy_image_patches(n_train=32, n_val=8, n_test=8, size=8, seed=0)
    assert s2.x_train.shape == (32, 64)
    t4 = make_sequential_4task(n_train=32, n_test=16, dim=16, seed=0)
    assert len(t4) == 4
    res = train_scaled_single("kfac_zeta_adaptive", s1, hidden_sizes=[16], epochs=2, batch_size=32, lr=0.05, seed=0)
    assert 0.0 <= res["test_accuracy"] <= 1.0
    assert "kfac_s_mean" in res["kfac_stats"]
