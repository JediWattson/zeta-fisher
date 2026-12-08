import torch
import torch.nn.functional as Fnn

from zgng.fsz_transformer.beurling_primes import BeurlingSpectralRegularizer, normalized_empirical_spectral_zeta
from zgng.fsz_transformer.model import FSZTransformer, FSZTransformerConfig
from zgng.fsz_transformer.spectral_head_fisher import HeadSpectralFisherGate


def test_single_pass_per_example_head_fisher_matches_explicit_loop():
    """Verify hook-computed head Fisher equals exact per-example autograd loop (not batch-avg outer product)."""
    torch.manual_seed(0)
    cfg = FSZTransformerConfig(
        vocab_size=16,
        num_classes=4,
        max_seq_len=8,
        d_model=16,
        n_heads=4,
        n_layers=1,
        d_ff=32,
        task_mode="classify",
        gate_type="none",
        fisher_ema_decay=0.0,
    )
    model = FSZTransformer(cfg)
    tokens = torch.randint(0, 16, (6, 8))
    targets = torch.randint(0, 4, (6,))

    # 1. Single-pass hook Fisher
    model.zero_grad(set_to_none=True)
    loss = Fnn.cross_entropy(model(tokens), targets, reduction="mean")
    loss.backward()
    hook_fisher = model.blocks[0].attn.head_gate.current_fisher().clone()

    # 2. Explicit per-example autograd.grad w.r.t. alpha parameter
    model.set_fisher_tracking(False)
    gate = model.blocks[0].attn.head_gate
    alpha_param = torch.nn.Parameter(torch.ones(4))
    gate._buffers.pop("alpha")
    gate.register_parameter("alpha", alpha_param)

    # Monkey-patch forward cleanly to multiply by alpha_param explicitly for verification
    per_sample_grads = []
    for b in range(tokens.shape[0]):
        model.zero_grad(set_to_none=True)
        # Re-run with explicit alpha scaling inside head_gate
        x = model.tok_emb(tokens[b : b + 1]) + model.pos_emb(torch.arange(8).unsqueeze(0))
        xn = model.blocks[0].ln1(x)
        attn_mod = model.blocks[0].attn
        q = attn_mod.q_proj(xn).view(1, 8, 4, 4).transpose(1, 2)
        k = attn_mod.k_proj(xn).view(1, 8, 4, 4).transpose(1, 2)
        v = attn_mod.v_proj(xn).view(1, 8, 4, 4).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / 2.0
        scores = scores.masked_fill(attn_mod.causal_mask[:8, :8], float("-inf"))
        h_out = torch.softmax(scores, dim=-1) @ v
        h_mod = h_out * alpha_param.view(1, 4, 1, 1)
        merged = h_mod.transpose(1, 2).contiguous().view(1, 8, 16)
        x2 = x + attn_mod.o_proj(merged)
        x3 = x2 + model.blocks[0].fc2(Fnn.gelu(model.blocks[0].fc1(model.blocks[0].ln2(x2))))
        logits = model.head(model.ln_f(x3)[:, -1, :])
        lb = Fnn.cross_entropy(logits, targets[b : b + 1])
        (ga,) = torch.autograd.grad(lb, alpha_param)
        per_sample_grads.append(ga.detach())

    u = torch.stack(per_sample_grads, dim=0)  # (B, H)
    exact_fisher = (u.T @ u) / float(u.shape[0])
    batch_avg_outer = torch.outer(u.mean(dim=0), u.mean(dim=0))

    assert torch.allclose(hook_fisher, exact_fisher, rtol=1e-4, atol=1e-5)
    assert not torch.allclose(hook_fisher, batch_avg_outer, atol=1e-4)


def test_spectral_filter_modes_bounds_and_gradient_flow():
    torch.manual_seed(1)
    gate_hi = HeadSpectralFisherGate(4, 16, gate_type="spectral_zeta", filter_mode="high_curvature", init_s=1.5, init_tau=0.2)
    gate_lo = HeadSpectralFisherGate(4, 16, gate_type="spectral_zeta", filter_mode="low_curvature", init_s=1.5, init_tau=0.2)

    a = torch.randn(4, 4)
    f_mat = a @ a.T + 0.05 * torch.eye(4)
    gate_hi._update_fisher_ema(f_mat)
    gate_lo._update_fisher_ema(f_mat)

    op_hi, phi_hi, evals = gate_hi.spectral_operator()
    op_lo, phi_lo, _ = gate_lo.spectral_operator()
    assert torch.allclose(phi_hi + phi_lo, torch.ones_like(phi_hi), atol=1e-6)
    assert (phi_hi > 0).all() and (phi_hi < 1).all()
    assert torch.allclose(op_hi, op_hi.T, atol=1e-6)
    assert torch.linalg.eigvalsh(op_hi).min() > -1e-6
    assert torch.isfinite(gate_hi.spectral_zeta())

    # Gradients flow into s_raw, tau_raw, and router while fisher_ema remains detached
    head_out = torch.randn(3, 4, 5, 4, requires_grad=True)
    x_norm = torch.randn(3, 5, 16, requires_grad=True)
    gated, eff = gate_hi(head_out, x_norm)
    assert (eff >= gate_hi.min_gate - 1e-6).all() and (eff <= 1.0 + 1e-6).all()
    gated.square().mean().backward()
    assert gate_hi.s_raw.grad is not None and torch.isfinite(gate_hi.s_raw.grad).all()
    assert gate_hi.tau_raw.grad is not None and torch.isfinite(gate_hi.tau_raw.grad).all()
    assert gate_hi.router.weight.grad is not None and torch.isfinite(gate_hi.router.weight.grad).all()


def test_all_six_configs_mode_a_mode_b_and_sparse_inference():
    tokens = torch.randint(0, 20, (4, 8))
    targets = torch.randint(0, 20, (4, 8))

    configs = [
        ("none", "mode_a"),
        ("learned_gate", "mode_a"),
        ("fisher_diag", "mode_a"),
        ("fisher_spectral", "mode_a"),
        ("spectral_zeta", "mode_a"),
        ("spectral_zeta", "mode_b"),
        ("spectral_zeta_beurling", "mode_a"),
    ]
    for gate_type, mode in configs:
        torch.manual_seed(0)
        cfg = FSZTransformerConfig(
            vocab_size=20,
            num_classes=20,
            max_seq_len=8,
            d_model=16,
            n_heads=4,
            n_layers=2,
            d_ff=32,
            task_mode="lm",
            gate_type=gate_type,
            gating_mode=mode,
            residual_bypass=0.1,
            min_gate=0.05,
        )
        model = FSZTransformer(cfg)
        logits = model(tokens)
        assert logits.shape == (4, 8, 20)
        aux, _ = model.auxiliary_loss()
        loss = Fnn.cross_entropy(logits.reshape(-1, 20), targets.reshape(-1)) + aux
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        assert len(model.export_spectral_state()) == 2
        diag = model.diagnostics()
        assert len(diag["layers"]) == 2

    # Inference caches Fisher without updating it and supports sparse head execution
    cfg = FSZTransformerConfig(
        vocab_size=20,
        num_classes=20,
        max_seq_len=8,
        d_model=16,
        n_heads=4,
        n_layers=1,
        d_ff=32,
        task_mode="lm",
        gate_type="spectral_zeta",
        min_gate=0.01,
    )
    model = FSZTransformer(cfg)
    gate = model.blocks[0].attn.head_gate
    # Seed distinct Fisher sensitivities so some heads are weak and some strong
    gate._update_fisher_ema(torch.diag(torch.tensor([1e-5, 1e-5, 1.0, 2.0])))
    steps_before = int(gate.fisher_steps.item())

    model.eval()
    model.set_sparse_inference_threshold(0.5)
    with torch.no_grad():
        out = model(tokens)
    assert torch.isfinite(out).all()
    assert int(gate.fisher_steps.item()) == steps_before
    assert gate.last_executed_heads < 4


def test_beurling_spectral_generator_fits_multiplicative_spectrum():
    # Construct a synthetic multiplicative spectrum from Beurling primes {2.0, 3.0}
    nu = torch.tensor([1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 9.0, 12.0], dtype=torch.float32)
    # Inverse relation: lam_i = 1 / nu_i
    eigenvalues = 1.0 / nu
    reg = BeurlingSpectralRegularizer(num_generators=3, sparsity_weight=1e-3, repulsion_weight=1e-3)
    opt = torch.optim.Adam(reg.parameters(), lr=0.05)

    initial_loss, _ = reg(eigenvalues, eps=1e-6)
    for _ in range(150):
        opt.zero_grad()
        loss, _ = reg(eigenvalues, eps=1e-6)
        loss.backward()
        opt.step()
    final_loss, info = reg(eigenvalues, eps=1e-6)
    assert float(final_loss) < float(initial_loss)
    assert info["beurling_fit_loss"] < 0.05
    assert (reg.generators() > 1.0).all()
    log_z, nu_out = normalized_empirical_spectral_zeta(eigenvalues, reg.s_grid, eps=1e-6)
    assert torch.isfinite(log_z).all()
    assert (nu_out >= 1.0 - 1e-6).all()


def test_fsz_datasets_benchmark_ablation_and_dashboard_smoke(tmp_path):
    from zgng.fsz_transformer.benchmarks import run_fsz_benchmark
    from zgng.fsz_transformer.datasets import make_redundant_independent_dataset, make_tiny_lm_dataset
    from zgng.fsz_transformer.visualization import build_fsz_dashboard, write_fsz_static_figures

    s1 = make_redundant_independent_dataset(n_train=64, n_val=16, n_test=16, seed=0)
    assert s1.x_train.shape == (64, 18) and s1.num_classes == 8
    s2 = make_tiny_lm_dataset(n_train=64, n_val=16, n_test=16, seq_len=16, seed=0)
    assert s2.x_train.shape == (64, 16) and s2.y_train.shape == (64, 16)

    agg = run_fsz_benchmark(
        "redundant_independent_seq",
        tmp_path,
        configs=["standard", "spectral_zeta_mode_a", "spectral_zeta_beurling"],
        seeds=[0],
        epochs=2,
        batch_size=64,
    )
    assert set(agg["summary"].keys()) == {"standard", "spectral_zeta_mode_a", "spectral_zeta_beurling"}
    figs = write_fsz_static_figures(tmp_path)
    assert figs
    dash = build_fsz_dashboard(tmp_path, tmp_path / "dashboard.html")
    assert "Fisher Spectral-Zeta Gated Transformer Dashboard" in dash.read_text()


def test_scale_invariant_spectral_filter_and_pruning_curve():
    from zgng.fsz_transformer.benchmarks import ranked_head_pruning_curve
    from zgng.fsz_transformer.datasets import make_redundant_independent_dataset

    g1 = HeadSpectralFisherGate(4, 16, gate_type="spectral_zeta", init_s=1.2, init_tau=1.0, eps=1e-12, normalize_spectrum=True)
    g2 = HeadSpectralFisherGate(4, 16, gate_type="spectral_zeta", init_s=1.2, init_tau=1.0, eps=1e-12, normalize_spectrum=True)
    evals = torch.tensor([0.1, 0.5, 1.5, 4.0])
    # Multiplying spectrum by 1000x leaves normalized filter invariant!
    assert torch.allclose(g1.spectral_filter(evals), g2.spectral_filter(evals * 1000.0), atol=1e-6)

    split = make_redundant_independent_dataset(n_train=32, n_val=16, n_test=16, seed=0)
    cfg = FSZTransformerConfig(
        vocab_size=split.vocab_size,
        num_classes=split.num_classes,
        max_seq_len=split.seq_len,
        d_model=16,
        n_heads=4,
        n_layers=2,
        d_ff=32,
        task_mode="classify",
        gate_type="spectral_zeta",
        normalize_spectrum=True,
        init_tau=1.0,
    )
    model = FSZTransformer(cfg)
    curve = ranked_head_pruning_curve(model, split.x_test, split.y_test, seed=0)
    assert len(curve["gate_ranked_loss"]) == len(curve["pruned_fractions"])
    assert abs(curve["gate_ranked_loss"][0] - curve["base_loss"]) < 1e-6


def test_schur_pruning_recovers_exact_clone_head_and_protects_unique_heads():
    from zgng.fsz_transformer.schur_pruning import compute_joint_head_fisher, greedy_schur_head_pruning

    torch.manual_seed(12)
    cfg = FSZTransformerConfig(
        vocab_size=16,
        num_classes=4,
        max_seq_len=8,
        d_model=16,
        n_heads=4,
        n_layers=1,
        d_ff=32,
        task_mode="classify",
        gate_type="none",
    )
    model = FSZTransformer(cfg)
    attn = model.blocks[0].attn

    # Make Head 0 and Head 1 exact high-amplitude clones, and Head 2 & 3 moderate unique heads
    with torch.no_grad():
        for proj in [attn.q_proj, attn.k_proj, attn.v_proj]:
            proj.weight[:4].mul_(2.5)
            proj.weight[4:8].copy_(proj.weight[:4])
            proj.bias[:4].mul_(2.5)
            proj.bias[4:8].copy_(proj.bias[:4])
        attn.o_proj.weight[:, :4].mul_(2.5)
        attn.o_proj.weight[:, 4:8].copy_(attn.o_proj.weight[:, :4])

    tokens = torch.randint(0, 16, (32, 8))
    model.eval()
    with torch.no_grad():
        base_logits = model(tokens)

    f_kl = compute_joint_head_fisher(model, tokens, mode="predictive_mc", mc_samples=8, seed=0)
    assert f_kl.shape == (4, 4)
    assert torch.allclose(f_kl, f_kl.T, atol=1e-6)

    # Diagonal Fisher gives huge entries to clone heads 0 & 1 and mistakenly prunes unique head 2 or 3!
    diag_victim = int(torch.argmin(torch.diagonal(f_kl)).item())
    assert diag_victim in {2, 3}

    # Schur/OBS immediately picks one of the redundant clones (0 or 1) and scales its partner to ~2.0!
    scales_comp, order = greedy_schur_head_pruning(f_kl, num_prune=1, rel_damping=1e-6, compensate=True, max_scale=2.5)
    assert order[0] in {0, 1}
    partner = 1 - order[0]
    assert abs(float(scales_comp[partner]) - 2.0) < 1e-3

    # Compensated model matches unpruned logits to ~1e-5 with 25% fewer executed heads!
    model.set_head_scales(scales_comp)
    with torch.no_grad():
        comp_logits = model(tokens)
    assert torch.allclose(comp_logits, base_logits, atol=1e-4)
    assert attn.head_gate.last_executed_heads == 3

    # Iterative Schur refresh also recovers the exact clone with zero error
    from zgng.fsz_transformer.schur_pruning import iterative_schur_head_pruning

    model.reset_head_scales()
    iter_scales, iter_order = iterative_schur_head_pruning(
        model, tokens, num_prune=1, refresh_every=1, rel_damping=1e-6, compensate=True, mc_samples=8, seed=0
    )
    assert iter_order[0] in {0, 1}
    model.set_head_scales(iter_scales)
    with torch.no_grad():
        iter_logits = model(tokens)
    assert torch.allclose(iter_logits, base_logits, atol=1e-4)
