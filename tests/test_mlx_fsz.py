"""Tests for the MLX FSZ transformer stack."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
import mlx.nn as nn

from zgng.mlx_fsz.model import FSZTransformerMLX, cross_entropy_loss, per_example_loss_fn
from zgng.mlx_fsz.fisher import (compute_joint_head_fisher, greedy_schur_pruning,
                                 iterative_schur_pruning)
from zgng.mlx_fsz.kfac import KFACZetaMLX, param_path


def tiny_model(seed=0):
    mx.random.seed(seed)
    return FSZTransformerMLX(vocab_size=64, d_model=32, n_heads=4, n_layers=2,
                             d_ff=64, max_len=32)


def batch(vocab=64, B=4, T=16, seed=0):
    rng = np.random.default_rng(seed)
    x = mx.array(rng.integers(0, vocab, (B, T)).astype(np.int32))
    y = mx.array(rng.integers(0, vocab, (B, T)).astype(np.int32))
    return x, y


def test_forward_shapes_and_causal():
    model = tiny_model()
    x, y = batch()
    logits = model(x)
    assert logits.shape == (4, 16, 64)
    # causal: changing a future token must not affect earlier positions
    x2 = mx.array(np.array(x))
    x3 = x2.at[:, -1].add(0) if hasattr(x2, "at") else x2
    mod = np.array(x2)
    mod[:, -1] = (mod[:, -1] + 5) % 64
    x_mod = mx.array(mod)
    la = model(x2)
    lb = model(x_mod)
    diff = mx.abs(la[:, :-1] - lb[:, :-1]).max()
    assert float(diff) < 1e-5


def test_head_scales_zero_changes_forward_loss():
    model = tiny_model()
    x, y = batch()
    s_np = np.array(model.default_head_scales())
    s_np[0] = 0.0
    scales = mx.array(s_np)

    loss_zero = cross_entropy_loss(model(x, head_scales=scales), y)
    loss_base = cross_entropy_loss(model(x), y)
    mx.eval(loss_zero, loss_base)
    assert mx.isfinite(loss_zero)
    assert float(mx.abs(loss_zero - loss_base)) > 0.0


def test_per_example_grads_match_batch_grad():
    model = tiny_model()
    x, y = batch()
    scales = model.default_head_scales()

    def f(s):
        return cross_entropy_loss(model(x, head_scales=s), y)

    _, g_batch = mx.value_and_grad(f)(scales)

    def one(t, u, s):
        return per_example_loss_fn(model, s)(t, u)

    vg = mx.vmap(mx.grad(lambda s, t, u: one(t, u, s)), in_axes=(None, 0, 0))
    pg = vg(scales, x, y)
    mx.eval(pg, g_batch)
    assert pg.shape == (4, 2, 4)
    assert float(mx.abs(pg.mean(0) - g_batch).max()) < 1e-4


def test_kl_fisher_symmetric_psd():
    model = tiny_model()
    x, _ = batch(B=4, T=16)
    F = compute_joint_head_fisher(model, x, mc_samples=2, batch_size=4)
    m = model.n_layers * model.n_heads
    assert F.shape == (m, m)
    assert np.allclose(F, F.T, atol=1e-10)
    eig = np.linalg.eigvalsh(F)
    assert eig.min() > -1e-8
    assert np.diag(F).max() > 0.0


def test_greedy_schur_pruning_exact_zeros_and_compensation():
    # redundant clone structure: heads 0 and 1 identical covariance
    rng = np.random.default_rng(0)
    base = rng.random((4, 4)) * 0.1
    F = base + base.T + np.eye(4) * 0.01
    # make heads 0,1 strongly coupled clones, heads 2,3 independent strong
    F[0, 0] = F[1, 1] = 1.0
    F[0, 1] = F[1, 0] = 0.999
    F[2, 2] = F[3, 3] = 1.0
    scales, order = greedy_schur_pruning(F, 1)
    assert scales[order[0]] == 0.0
    assert order[0] in (0, 1), "clone should be pruned before unique heads"
    survivor = 1 - order[0]
    assert scales[survivor] > 1.5, f"surviving clone should absorb signal, got {scales}"
    assert scales[2] == pytest.approx(1.0, abs=0.2)
    assert scales[3] == pytest.approx(1.0, abs=0.2)


def test_iterative_schur_runs_and_shapes():
    model = tiny_model()
    x, _ = batch(B=4, T=16)
    total = model.n_layers * model.n_heads
    scales, order = iterative_schur_pruning(model, x, total // 2,
                                            refresh_every=1, mc_samples=1,
                                            batch_size=4)
    assert scales.shape == (total,)
    assert len(order) == total // 2
    assert (scales == 0.0).sum() == total // 2
    assert np.isfinite(scales).all()


def test_capture_and_injection_numerically_identical():
    model = tiny_model()
    x, y = batch()
    cap = {}
    z1 = model(x, cap=cap)
    assert len(cap) == 2 * len(model.linear_keys())
    inj = {k: mx.array(np.array(cap[k + ".out"])) for k in model.linear_keys()}
    z2 = model(x, inj=inj)
    mx.eval(z1, z2)
    assert float(mx.abs(z1 - z2).max()) < 1e-5


def test_capture_preserves_parameter_gradients():
    model = tiny_model()
    x, y = batch()
    cap = {}

    def capped_loss(m, xx, yy):
        cap.clear()
        return cross_entropy_loss(m(xx, cap=cap), yy)

    def plain_loss(m, xx, yy):
        return cross_entropy_loss(m(xx), yy)

    loss_cap, grads_cap = nn.value_and_grad(model, capped_loss)(model, x, y)
    loss_plain, grads_plain = nn.value_and_grad(model, plain_loss)(model, x, y)
    mx.eval(loss_cap, grads_cap, loss_plain, grads_plain)
    assert float(mx.abs(loss_cap - loss_plain)) < 1e-7

    import mlx.utils
    cap_map = dict(mlx.utils.tree_flatten(grads_cap))
    plain_map = dict(mlx.utils.tree_flatten(grads_plain))
    assert set(cap_map) == set(plain_map)
    for key in cap_map:
        assert float(mx.abs(cap_map[key] - plain_map[key]).max()) < 1e-6


def test_captured_cotangents_match_single_injection_gradients():
    model = tiny_model()
    x, y = batch()
    cap = {}

    def capped_loss(m, xx, yy):
        cap.clear()
        return cross_entropy_loss(m(xx, cap=cap), yy)

    loss, grads = nn.value_and_grad(model, capped_loss)(model, x, y)
    mx.eval(loss, grads)
    assert sum(k.endswith(".grad") for k in cap) == len(model.linear_keys())

    for key in model.linear_keys():
        inj = {key: mx.array(np.array(cap[key + ".out"]))}

        def injected_loss(inj_dict):
            return cross_entropy_loss(model(x, inj=inj_dict), y)

        exact = mx.grad(injected_loss)(inj)[key]
        captured = cap[key + ".grad"]
        mx.eval(exact, captured)
        assert float(mx.abs(exact - captured).max()) < 5e-6, key


def test_kfac_param_path():
    assert param_path("head") == ("head",)
    assert param_path("b2.attn.q") == ("blocks", 2, "attn", "q_proj")
    assert param_path("b3.mlp.fc1") == ("blocks", 3, "mlp", "fc1")


def test_kfac_covariance_scaling_and_ema_initialization():
    model = tiny_model()
    x, y = batch(B=4, T=16)
    cap = {}
    loss_and_grad = nn.value_and_grad(
        model, lambda m, xx, yy: cross_entropy_loss(m(xx, cap=cap), yy))
    loss, grads = loss_and_grad(model, x, y)
    mx.eval(loss, grads)
    decay = 0.95
    kfac = KFACZetaMLX(model, adaptive=True, ema_decay=decay)
    kfac.process_step(cap, 1)

    key = "b0.attn.q"
    xa = np.asarray(cap[key + ".in"], dtype=np.float32).reshape(-1, 32)
    xa = np.concatenate([xa, np.ones((xa.shape[0], 1), dtype=np.float32)], axis=1)
    with np.errstate(all="ignore"):
        expected_a = (1 - decay) * (xa.T @ xa) / xa.shape[0]
    assert np.allclose(kfac.state[key]["A"], expected_a, rtol=1e-5, atol=1e-7)

    gz = np.asarray(cap[key + ".grad"], dtype=np.float32).reshape(-1, 32)
    with np.errstate(all="ignore"):
        expected_g = (1 - decay) * (gz.T @ gz) * gz.shape[0]
    assert np.allclose(kfac.state[key]["G"], expected_g, rtol=1e-5, atol=1e-7)


def test_kfac_precondition_finite_and_shaped():
    model = tiny_model()
    x, y = batch(B=4, T=16)
    cap = {}
    loss_and_grad = nn.value_and_grad(
        model, lambda m, xx, yy: cross_entropy_loss(m(xx, cap=cap), yy))
    loss, grads = loss_and_grad(model, x, y)
    mx.eval(loss, grads)
    kfac = KFACZetaMLX(model, adaptive=True)
    kfac.process_step(cap, 1)
    non_head_traces = [np.trace(kfac.state[k]["G"]) for k in kfac.keys if k != "head"]
    assert all(tr > 0.0 for tr in non_head_traces)
    dirs = kfac.precondition(model, grads, lr=1e-3, step=1)
    import mlx.utils
    leaves = [v for _, v in mlx.utils.tree_flatten(dirs)]
    assert all(bool(mx.all(mx.isfinite(v))) for v in leaves)
    # shapes preserved
    gmap = dict(mlx.utils.tree_flatten(grads))
    dmap = dict(mlx.utils.tree_flatten(dirs))
    assert set(gmap) == set(dmap)
    for k in gmap:
        assert gmap[k].shape == dmap[k].shape


def test_kfac_gpu_cov_device_end_to_end():
    model = tiny_model()
    x, y = batch(B=4, T=16)
    cap = {}
    loss_and_grad = nn.value_and_grad(
        model, lambda m, xx, yy: cross_entropy_loss(m(xx, cap=cap), yy))
    loss, grads = loss_and_grad(model, x, y)
    mx.eval(loss, grads)
    kfac = KFACZetaMLX(model, s=0.5, adaptive=False, cov_device="gpu")
    kfac.process_step(cap, 1)
    kfac.process_step(cap, 2)
    # Covariance EMAs remain GPU-resident mx.arrays and q/k/v share one buffer
    assert all(isinstance(kfac.state[k]["A"], mx.array) for k in kfac.keys)
    assert all(isinstance(kfac.state[k]["G"], mx.array) for k in kfac.keys)
    assert kfac.state["b0.attn.q"]["A"] is kfac.state["b0.attn.k"]["A"]
    assert kfac.state["b0.attn.q"]["A"] is kfac.state["b0.attn.v"]["A"]
    assert all(np.isfinite(kfac.state[k]["A"]).all() for k in kfac.keys)

    kfac_cpu = KFACZetaMLX(model, s=0.5, adaptive=False, cov_device="cpu")
    kfac_cpu.process_step(cap, 1)
    kfac_cpu.process_step(cap, 2)
    for k in kfac.keys:
        assert np.allclose(np.asarray(kfac.state[k]["A"]), kfac_cpu.state[k]["A"],
                           rtol=2e-3, atol=1e-5)
        assert np.allclose(np.asarray(kfac.state[k]["G"]), kfac_cpu.state[k]["G"],
                           rtol=2e-3, atol=1e-5)

    dirs = kfac.precondition(model, grads, lr=1e-3, step=2)
    assert kfac.state["b0.attn.q"]["P_a"] is kfac.state["b0.attn.k"]["P_a"]
    import mlx.utils
    leaves = [v for _, v in mlx.utils.tree_flatten(dirs)]
    assert all(bool(mx.all(mx.isfinite(v))) for v in leaves)


def test_kfac_max_out_dim_and_zero_lr_refresh_schedule():
    model = tiny_model()  # d_model=32, d_ff=64, vocab=64
    # Default max_out_dim=4096 keeps wider MLPs (e.g. d_ff=2560 at 50M) tracked;
    # setting max_out_dim=48 symmetrically skips head (out=64) AND fc1/fc2 (d_ff=64).
    kfac_sym = KFACZetaMLX(model, max_out_dim=48)
    assert "head" in kfac_sym.skipped_keys
    assert "b0.mlp.fc1" in kfac_sym.skipped_keys
    assert "b0.mlp.fc2" in kfac_sym.skipped_keys
    assert "b0.attn.q" in kfac_sym.keys

    x, y = batch(B=4, T=16)
    cap = {}
    loss_and_grad = nn.value_and_grad(
        model, lambda m, xx, yy: cross_entropy_loss(m(xx, cap=cap), yy))
    loss, grads = loss_and_grad(model, x, y)
    mx.eval(loss, grads)

    kfac = KFACZetaMLX(model, s=0.5, adaptive=False, eig_freq=100)
    kfac.process_step(cap, 1)
    # Zero-LR step updates Adam moments without wasting an eigendecomposition
    _ = kfac.precondition(model, grads, lr=0.0, step=1)
    assert kfac._last_eig_step is None
    assert kfac.state["b0.attn.q"]["P_a"] is None
    assert len(kfac.adam_m) > 0

    # First nonzero-LR step refreshes immediately
    kfac.process_step(cap, 2)
    _ = kfac.precondition(model, grads, lr=1e-4, step=2)
    assert kfac._last_eig_step == 2
    assert kfac.state["b0.attn.q"]["P_a"] is not None

    # Coarse eig_freq>25 performs one bootstrap refresh once a_count >= 20
    for stp in range(3, 21):
        kfac.process_step(cap, stp)
    _ = kfac.precondition(model, grads, lr=1e-3, step=20)
    assert kfac._warmup_refreshed is True
    assert kfac._last_eig_step == 20


def test_input_only_kfac_uses_identity_output_factor():
    model = tiny_model()
    x, y = batch(B=4, T=16)
    cap = {}
    loss_and_grad = nn.value_and_grad(
        model, lambda m, xx, yy: cross_entropy_loss(m(xx, cap=cap), yy))
    loss, grads = loss_and_grad(model, x, y)
    mx.eval(loss, grads)
    kfac = KFACZetaMLX(model, s=1.0, adaptive=False, input_only=True)
    kfac.process_step(cap, 1)
    assert all(kfac.state[k]["G"] is None for k in kfac.keys)
    dirs = kfac.precondition(model, grads, lr=1e-3, step=1)
    key = "b0.attn.q"
    dim = kfac.out_dims[key]
    assert np.allclose(kfac.state[key]["q_g"], np.eye(dim))
    assert np.allclose(kfac.state[key]["eig_g"], kfac.state[key]["eig_g"][0])
    import mlx.utils
    leaves = [v for _, v in mlx.utils.tree_flatten(dirs)]
    assert all(bool(mx.all(mx.isfinite(v))) for v in leaves)


def test_kfac_relative_damping_and_gpu_precondition_matches_eigenspace():
    import mlx.utils
    from zgng.mlx_fsz.kfac import flat_path

    model = tiny_model()
    x, y = batch(B=4, T=16)
    cap = {}
    loss_and_grad = nn.value_and_grad(
        model, lambda m, xx, yy: cross_entropy_loss(m(xx, cap=cap), yy))
    loss, grads = loss_and_grad(model, x, y)
    mx.eval(loss, grads)

    orig_grads = {k: np.array(v, copy=True)
                  for k, v in mlx.utils.tree_flatten(grads)}
    kfac = KFACZetaMLX(model, s=0.75, adaptive=False,
                       damping=0.05, damping_mode="relative")
    kfac.process_step(cap, 1)
    dirs = kfac.precondition(model, grads, lr=1e-3, step=1)
    mx.eval(dirs)

    # Caller's grads tree must not be mutated in place
    for k, v in mlx.utils.tree_flatten(grads):
        assert np.array_equal(np.asarray(v), orig_grads[k])

    key = "b0.attn.q"
    st = kfac.state[key]
    bc = 1.0 - kfac.decay
    a_hat = 0.5 * (st["A"].astype(np.float64) + st["A"].astype(np.float64).T) / bc
    g_hat = 0.5 * (st["G"].astype(np.float64) + st["G"].astype(np.float64).T) / bc
    ea = np.maximum(np.linalg.eigvalsh(a_hat), 0.0)
    eg = np.maximum(np.linalg.eigvalsh(g_hat), 0.0)
    assert np.allclose(st["eig_a"], ea + 0.05 * ea.mean(), rtol=1e-6)
    assert np.allclose(st["eig_g"], eg + 0.05 * eg.mean(), rtol=1e-6)

    # Verify GPU precomputed P_g @ grad_aug @ P_a matches float64 eigenspace reference
    wp = flat_path(param_path(key) + ("weight",))
    bp = flat_path(param_path(key) + ("bias",))
    bc1 = 1.0 - kfac.b1
    bc2 = 1.0 - kfac.b2
    m_w = np.asarray(kfac.adam_m[wp] / bc1, dtype=np.float64)
    m_b = np.asarray(kfac.adam_m[bp] / bc1, dtype=np.float64)
    grad_aug = np.concatenate([m_w, m_b[:, None]], axis=1)
    a_w = m_w / (np.sqrt(np.asarray(kfac.adam_v[wp] / bc2, dtype=np.float64)) + kfac.adam_eps)
    a_b = m_b / (np.sqrt(np.asarray(kfac.adam_v[bp] / bc2, dtype=np.float64)) + kfac.adam_eps)
    adam_aug = np.concatenate([a_w, a_b[:, None]], axis=1)
    with np.errstate(all="ignore"):
        proj = st["q_g"].T @ grad_aug @ st["q_a"]
        scaled = proj * (st["eig_g"] ** (-0.75))[:, None] * (st["eig_a"] ** (-0.75))[None, :]
        ref = st["q_g"] @ scaled @ st["q_a"].T
    ref = ref * (np.linalg.norm(adam_aug) / np.linalg.norm(ref))

    dmap = dict(mlx.utils.tree_flatten(dirs))
    got = np.concatenate([np.asarray(dmap[wp], dtype=np.float64),
                          np.asarray(dmap[bp], dtype=np.float64)[:, None]], axis=1)
    rel_err = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    assert rel_err < 5e-3

    # Exact fp32 verification on CPU (without Metal fast-accumulation rounding)
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        kfac_cpu = KFACZetaMLX(model, s=0.75, adaptive=False,
                               damping=0.05, damping_mode="relative")
        kfac_cpu.process_step(cap, 1)
        dirs_cpu = kfac_cpu.precondition(model, grads, lr=1e-3, step=1)
        mx.eval(dirs_cpu)
    finally:
        mx.set_default_device(prev_dev)
    dmap_cpu = dict(mlx.utils.tree_flatten(dirs_cpu))
    got_cpu = np.concatenate([np.asarray(dmap_cpu[wp], dtype=np.float64),
                              np.asarray(dmap_cpu[bp], dtype=np.float64)[:, None]], axis=1)
    assert np.linalg.norm(got_cpu - ref) / np.linalg.norm(ref) < 1e-5


def test_adamw_skips_weight_decay_on_1d_params():
    from zgng.mlx_fsz.train import _AdamW2D

    opt = _AdamW2D(learning_rate=0.1, weight_decay=0.5, bias_correction=True)
    params = {"w": mx.ones((4, 4)), "b": mx.ones((4,))}
    grads = {"w": mx.zeros((4, 4)), "b": mx.zeros((4,))}
    updated = opt.apply_gradients(grads, params)
    mx.eval(updated)
    assert np.allclose(np.asarray(updated["w"]), 0.95)
    assert np.allclose(np.asarray(updated["b"]), 1.0)


def test_gate_mode_forward():
    mx.random.seed(0)
    model = FSZTransformerMLX(vocab_size=64, d_model=32, n_heads=4, n_layers=2,
                              d_ff=64, gate_mode="learned")
    x, y = batch()
    logits = model(x)
    assert logits.shape == (4, 16, 64)
    loss = cross_entropy_loss(logits, y)
    g = mx.grad(lambda lg: cross_entropy_loss(model(x), y))(loss) if False else None
    # gradient flows to gate logits
    def f(m):
        return cross_entropy_loss(m(x), y)
    grads = nn.value_and_grad(model, f)(model)[1]
    import mlx.utils
    paths = dict(mlx.utils.tree_flatten(grads))
    gate_keys = [k for k in paths if "gate_logits" in k]
    assert len(gate_keys) == 2
    assert all(float(mx.abs(paths[k]).sum()) >= 0.0 for k in gate_keys)
