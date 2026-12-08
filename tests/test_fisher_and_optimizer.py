import torch
import torch.nn.functional as Fnn

from zgng.data import xor_dataset
from zgng.fisher_geometry import empirical_fisher, exact_fisher, exact_fisher_diagonal, fisher_summary
from zgng.models import PlainMLP, PrimeGatedMLP
from zgng.zgng_optimizer import ZGNGOptimizer, parameter_aligned_gate_vector


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return PlainMLP(2, [3], 2, activation="tanh")


def test_exact_fisher_is_symmetric_psd_and_finite():
    model = tiny_model()
    data = xor_dataset()
    fisher = exact_fisher(model, data.x_train, model.task_parameters())
    assert fisher.shape[0] == fisher.shape[1] == sum(p.numel() for p in model.task_parameters())
    assert torch.isfinite(fisher).all()
    assert torch.allclose(fisher, fisher.T, atol=1e-6)
    eigenvalues = torch.linalg.eigvalsh(fisher)
    assert eigenvalues.min() > -1e-5
    summary = fisher_summary(fisher)
    assert summary["trace"] >= 0
    assert summary["participation_ratio"] >= 1


def test_exact_and_empirical_diagonal_are_nonnegative():
    model = tiny_model()
    data = xor_dataset()
    exact_diag = exact_fisher_diagonal(model, data.x_train, model.task_parameters())
    empirical = empirical_fisher(model, data.x_train, data.y_train, model.task_parameters(), diagonal=True)
    assert torch.all(exact_diag >= -1e-7)
    assert torch.all(empirical >= -1e-7)


def test_zgng_optimizer_step_is_finite_and_changes_parameters():
    model = tiny_model()
    data = xor_dataset()
    params = model.task_parameters()
    fisher = exact_fisher(model, data.x_train, params)
    logits = model(data.x_train)
    loss = Fnn.cross_entropy(logits, data.y_train)
    model.zero_grad()
    loss.backward()
    before = torch.cat([p.detach().reshape(-1) for p in params]).clone()
    optimizer = ZGNGOptimizer(params, lr=0.01, eps=1e-2, max_step_norm=0.5)
    gate = torch.ones_like(before)
    optimizer.step(fisher=fisher, gate_diag=gate)
    after = torch.cat([p.detach().reshape(-1) for p in params])
    assert torch.isfinite(after).all()
    assert not torch.allclose(before, after)
    assert (after - before).norm() <= 0.5 + 1e-5


def test_gate_vector_aligns_weight_and_bias_shapes():
    torch.manual_seed(0)
    model = PrimeGatedMLP(2, [3], 2, num_primes=4)
    gates = model.gate_matrices(detach=True)
    vector = parameter_aligned_gate_vector(model, model.task_parameters(), gates, floor=0.05)
    expected_length = sum(p.numel() for p in model.task_parameters())
    assert vector.shape == (expected_length,)
    assert torch.isfinite(vector).all()
    assert vector.min() >= 0.05


def test_masked_optimizer_differs_from_preconditioned_optimizer():
    data = xor_dataset()
    variants = []
    for variant in ["mask", "precondition"]:
        model = tiny_model(seed=0)
        params = model.task_parameters()
        fisher = exact_fisher(model, data.x_train, params)
        loss = Fnn.cross_entropy(model(data.x_train), data.y_train)
        loss.backward()
        gate = torch.linspace(0.1, 1.0, sum(p.numel() for p in params))
        optimizer = ZGNGOptimizer(params, lr=0.01, eps=1e-2, variant=variant)
        optimizer.step(fisher=fisher, gate_diag=gate)
        variants.append(torch.cat([p.detach().reshape(-1) for p in params]).clone())
    assert not torch.allclose(variants[0], variants[1])


def test_fisher_gate_alignment_and_fixed_activation_null():
    from zgng.manifold_analysis import fisher_gate_alignment, shuffled_overlap_null

    torch.manual_seed(0)
    data = xor_dataset()
    model = PrimeGatedMLP(2, [3], 2, num_primes=4, forward_gating=True)
    params = model.task_parameters()
    fisher = exact_fisher(model, data.x_train, params)
    gate_diag = parameter_aligned_gate_vector(model, params, model.gate_matrices(detach=True), floor=0.05)
    alignment = fisher_gate_alignment(fisher, gate_diag)
    assert all(torch.isfinite(torch.tensor(v)) for v in alignment.values())
    assert alignment["gate_weighted_fisher_ratio"] > 0

    null = shuffled_overlap_null(model, data.x_train, num_permutations=16, seed=0)
    assert "layer_0_gate_abs_activation_corr_null_percentile" in null
    assert 0.0 <= null["layer_0_gate_abs_activation_corr_null_percentile"] <= 1.0
