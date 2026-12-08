import torch

from zgng.prime_encoding import PrimeEncodingBank, softmin2
from zgng.prime_gating import PrimeGating


def test_softmin_is_close_to_minimum_and_differentiable():
    x = torch.tensor([0.2, 0.8], requires_grad=True)
    y = torch.tensor([0.4, 0.3], requires_grad=True)
    value = softmin2(x, y, 0.01)
    assert torch.allclose(value, torch.minimum(x, y), atol=0.02)
    value.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(y.grad).all()


def test_exact_softmin_matches_torch_minimum():
    x = torch.randn(5, 1, 3)
    y = torch.randn(1, 4, 3)
    assert torch.equal(softmin2(x, y, 0.0), torch.minimum(x, y))


def test_coefficients_are_bounded_and_log_encoding_is_correct():
    torch.manual_seed(0)
    bank = PrimeEncodingBank([2, 3], 4)
    coefficients = bank.coefficients()
    assert coefficients.min() >= 0
    assert coefficients.max() <= 1
    for layer_index, size in enumerate(bank.layer_sizes):
        expected = bank.layer_coefficients(layer_index) @ bank.log_primes
        assert torch.allclose(bank.log_integer_encodings()[layer_index], expected)
        assert expected.shape == (size,)


def test_pairwise_overlap_symmetry():
    torch.manual_seed(0)
    bank = PrimeEncodingBank([3, 4], 5)
    a = bank.layer_coefficients(0)
    b = bank.layer_coefficients(1)
    overlap = bank.pairwise_overlap(a, b, softmin_temperature=0.02)
    reverse = bank.pairwise_overlap(b, a, softmin_temperature=0.02)
    assert overlap.shape == (3, 4)
    assert torch.allclose(overlap, reverse.T, atol=1e-5)


def test_regularization_penalizes_empty_and_saturated_representations():
    bank = PrimeEncodingBank([3, 3], 5)
    losses = bank.regularization_losses(target_density=0.2, min_density=0.05)
    assert losses["budget_violation"] >= 0
    assert losses["within_layer_similarity"] >= 0
    with torch.no_grad():
        for parameter in bank.coefficient_logits: parameter.fill_(8.0)
    saturated = bank.regularization_losses(target_density=0.2, min_density=0.05)
    assert saturated["budget_violation"] > 0
    with torch.no_grad():
        for parameter in bank.coefficient_logits: parameter.fill_(-8.0)
    empty = bank.regularization_losses(target_density=0.2, min_density=0.05)
    assert empty["budget_violation"] > 0


def test_raw_gate_matches_specified_formula():
    torch.manual_seed(0)
    bank = PrimeEncodingBank([2, 2], 4)
    gate = PrimeGating(4, init_s=1.5, init_tau=0.8, init_temperature=0.25, softmin_temperature=0.01)
    a = bank.layer_coefficients(0)
    b = bank.layer_coefficients(1)
    out = gate(a, b, bank.log_primes)
    shared = softmin2(a.unsqueeze(1), b.unsqueeze(0), 0.01)
    overlap = (shared * bank.log_primes).sum(-1)
    rarity = 2.0 * gate.zeta_s() * overlap
    expected = torch.sigmoid((rarity - gate.tau) / gate.temperature())
    assert torch.allclose(out["overlap"], overlap)
    assert torch.allclose(out["gate"], expected.T)


def test_gate_gradient_flows_to_coefficients_alpha_and_tau():
    torch.manual_seed(0)
    bank = PrimeEncodingBank([2, 3], 5)
    gate = PrimeGating(5, init_s=1.5)
    out = gate(bank.layer_coefficients(0), bank.layer_coefficients(1), bank.log_primes)
    loss = out["gate"].square().mean() + gate.zeta_s().square() * 1e-3
    loss.backward()
    assert torch.isfinite(bank.coefficient_logits[0].grad).all()
    assert torch.isfinite(gate.alpha.grad).all()
    assert torch.isfinite(gate.tau.grad).all()
    assert bank.coefficient_logits[0].grad.abs().sum() > 0


def test_corrected_and_empirical_gates_are_finite():
    torch.manual_seed(0)
    bank = PrimeEncodingBank([2, 3], 5)
    for rarity_mode in ["raw", "zeta_corrected", "independent"]:
        for frequency_mode in ["zeta", "empirical", "uniform"]:
            gate = PrimeGating(5, rarity_mode=rarity_mode, frequency_mode=frequency_mode)
            out = gate(bank.layer_coefficients(0), bank.layer_coefficients(1), bank.log_primes)
            assert torch.isfinite(out["gate"]).all()
            assert torch.isfinite(out["rarity"]).all()
            assert out["gate"].shape == (3, 2)


def test_gate_numerical_gradient_check_coefficients():
    torch.manual_seed(0)
    dtype = torch.float64
    bank = PrimeEncodingBank([2, 2], 3, dtype=dtype)
    gate = PrimeGating(3, softmin_temperature=0.02).to(dtype)

    def scalar_loss():
        out = gate(bank.layer_coefficients(0), bank.layer_coefficients(1), bank.log_primes)
        return (out["overlap"].square().sum() + out["gate"].sum()).double()

    loss = scalar_loss()
    loss.backward()
    analytic = bank.coefficient_logits[0].grad.clone()
    with torch.no_grad():
        original = bank.coefficient_logits[0].detach().clone()
        index = (0, 0)
        eps = 1e-5
        bank.coefficient_logits[0][index] += eps
        plus = scalar_loss().detach()
        bank.coefficient_logits[0].copy_(original)
        bank.coefficient_logits[0][index] -= eps
        minus = scalar_loss().detach()
        bank.coefficient_logits[0].copy_(original)
        numeric = (plus - minus) / (2 * eps)
    assert torch.allclose(analytic[index], numeric, rtol=2e-3, atol=2e-5)


def test_prime_factor_encoding_and_frozen_structured_rows():
    from zgng.prime_encoding import prime_factor_encoding

    # 12=2^2*3, 6=2*3, 5=5, 1 has the empty multiplicative encoding.
    enc = prime_factor_encoding([12, 6, 5, 1], 3, max_exponent=2)
    assert enc[0].tolist() == [1.0, 0.5, 0.0]
    assert enc[1].tolist() == [0.5, 0.5, 0.0]
    assert enc[2].tolist() == [0.0, 0.0, 0.5]
    assert enc[3].tolist() == [0.0, 0.0, 0.0]
    bank = PrimeEncodingBank([4, 2], 3, structured_encodings={0: enc}, freeze_structured=True)
    assert not bank.coefficient_logits[0].requires_grad
    assert torch.allclose(bank.layer_coefficients(0), enc, atol=2e-4)


def test_prime_weight_sharing_path_is_finite_and_trainable():
    from zgng.models import PrimeGatedMLP

    torch.manual_seed(0)
    model = PrimeGatedMLP(3, [4], 2, num_primes=3, forward_gating=True, prime_weight_sharing=True)
    x = torch.randn(5, 3)
    y = torch.tensor([0, 1, 0, 1, 0])
    loss = torch.nn.functional.cross_entropy(model(x), y)
    loss.backward()
    assert torch.isfinite(model.shared_prime_weights[0].grad).all()
    assert torch.isfinite(model.sharing_strengths[0].grad).all()
    assert model.shared_prime_weights[0].grad.abs().sum() > 0
