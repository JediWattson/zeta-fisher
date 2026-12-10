"""Tests for src/zgng/jax_fsz (pure-JAX / TPU K-FAC Spectral-Zeta stack)."""

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from zgng.jax_fsz.data import TokenMemmap
from zgng.jax_fsz.kfac import (
    KFACConfig,
    apply_adamw_step,
    apply_kfac_step,
    init_adamw_state,
    init_kfac_state,
    refresh_preconditioners,
    update_cov_ema,
)
from zgng.jax_fsz.model import (
    PRESETS,
    ModelConfig,
    count_params,
    cross_entropy_loss,
    forward,
    generate,
    init_params,
    make_dummy_g,
    masked_diffusion_loss,
    sample_dllm_jax,
)
from zgng.jax_fsz.train import load_checkpoint, save_checkpoint, train


def _tiny_cfg(**kw) -> ModelConfig:
    defaults = dict(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_len=32,
        compute_dtype="float32",
    )
    defaults.update(kw)
    return ModelConfig(**defaults)


def test_custom_vjp_matches_standard_autodiff_and_exact_g_cov():
    cfg = _tiny_cfg()
    params = init_params(cfg, jax.random.PRNGKey(0))
    dummy_g = make_dummy_g(cfg)
    rng = np.random.default_rng(1)
    x = jnp.asarray(rng.integers(0, cfg.vocab_size, size=(4, 12), dtype=np.int32))
    y = jnp.asarray(rng.integers(0, cfg.vocab_size, size=(4, 12), dtype=np.int32))

    def loss_plain(p):
        logits, _ = forward(p, x, cfg, dummy_g=None, capture_a=False)
        return cross_entropy_loss(logits, y)

    def loss_kfac(p, dg):
        logits, a_covs = forward(p, x, cfg, dummy_g=dg, capture_a=True)
        return cross_entropy_loss(logits, y), a_covs

    l1, g1 = jax.value_and_grad(loss_plain)(params)
    (l2, a_covs), (g2, g_covs) = jax.value_and_grad(loss_kfac, argnums=(0, 1), has_aux=True)(params, dummy_g)

    assert np.allclose(l1, l2, rtol=1e-5, atol=1e-6)
    for a, b in zip(jax.tree.leaves(g1), jax.tree.leaves(g2)):
        assert np.allclose(a, b, rtol=1e-4, atol=1e-5)

    # Verify A and G covariances are symmetric, PSD, finite, and non-zero.
    assert set(a_covs.keys()) == {"b0.qkv", "b0.o", "b0.fc1", "b0.fc2", "b1.qkv", "b1.o", "b1.fc1", "b1.fc2"}
    assert len(g_covs) == cfg.n_layers * 6
    for name, mat in {**a_covs, **g_covs}.items():
        arr = np.asarray(mat)
        assert np.isfinite(arr).all(), f"non-finite {name}"
        assert np.allclose(arr, arr.T, atol=1e-5), f"not symmetric {name}"
        assert float(np.trace(arr)) > 0.0, f"zero trace {name}"


def test_g_and_a_covariances_are_batch_size_invariant():
    cfg = _tiny_cfg()
    params = init_params(cfg, jax.random.PRNGKey(2))
    dummy_g = make_dummy_g(cfg)
    rng = np.random.default_rng(3)
    x = jnp.asarray(rng.integers(0, cfg.vocab_size, size=(3, 8), dtype=np.int32))
    y = jnp.asarray(rng.integers(0, cfg.vocab_size, size=(3, 8), dtype=np.int32))
    x4 = jnp.tile(x, (4, 1))
    y4 = jnp.tile(y, (4, 1))

    def get_covs(toks, targs):
        def fn(p, dg):
            logits, a_c = forward(p, toks, cfg, dummy_g=dg, capture_a=True)
            return cross_entropy_loss(logits, targs), a_c

        (_, a_c), (_, g_c) = jax.value_and_grad(fn, argnums=(0, 1), has_aux=True)(params, dummy_g)
        return a_c, g_c

    a1, g1 = get_covs(x, y)
    a4, g4 = get_covs(x4, y4)
    for k in a1:
        assert np.allclose(a1[k], a4[k], rtol=1e-4, atol=1e-5)
    for k in g1:
        assert np.allclose(g1[k], g4[k], rtol=1e-4, atol=1e-5)


def test_cpu_fp64_cpu_fp32_and_device_fp32_refresh_match():
    cfg = _tiny_cfg()
    params = init_params(cfg, jax.random.PRNGKey(4))
    dummy_g = make_dummy_g(cfg)
    rng = np.random.default_rng(5)
    x = jnp.asarray(rng.integers(0, cfg.vocab_size, size=(4, 12), dtype=np.int32))
    y = jnp.asarray(rng.integers(0, cfg.vocab_size, size=(4, 12), dtype=np.int32))

    def fn(p, dg):
        logits, a_c = forward(p, x, cfg, dummy_g=dg, capture_a=True)
        return cross_entropy_loss(logits, y), a_c

    (_, a_covs), (_, g_covs) = jax.value_and_grad(fn, argnums=(0, 1), has_aux=True)(params, dummy_g)
    kcfg_cpu64 = KFACConfig(s=0.5, damping=0.05, damping_mode="relative", eig_device="cpu", eig_dtype="float64")
    kcfg_cpu32 = KFACConfig(s=0.5, damping=0.05, damping_mode="relative", eig_device="cpu", eig_dtype="float32")
    kcfg_dev32 = KFACConfig(s=0.5, damping=0.05, damping_mode="relative", eig_device="device", eig_dtype="float32")

    st = init_kfac_state(params, cfg, kcfg_cpu64)
    a_ema, g_ema, ac, gc = update_cov_ema(st.a_ema, st.g_ema, a_covs, g_covs, st.a_count, st.g_count, decay=0.95)

    pa64, pg64, s64 = refresh_preconditioners(a_ema, g_ema, int(ac), int(gc), cfg, kcfg_cpu64)
    pa32, pg32, s32 = refresh_preconditioners(a_ema, g_ema, int(ac), int(gc), cfg, kcfg_cpu32)
    padv, pgdv, sdv = refresh_preconditioners(a_ema, g_ema, int(ac), int(gc), cfg, kcfg_dev32)

    assert s64["s_mean"] == pytest.approx(0.5)
    for k in pa64:
        assert np.allclose(pa64[k], pa32[k], rtol=1e-3, atol=1e-3)
        assert np.allclose(pg64[k], pg32[k], rtol=1e-3, atol=1e-3)
        assert np.allclose(pa64[k], padv[k], rtol=1e-3, atol=1e-3)
        assert np.allclose(pg64[k], pgdv[k], rtol=1e-3, atol=1e-3)


def test_adam_grafting_preserves_norm_and_2d_only_weight_decay():
    cfg = _tiny_cfg()
    params = init_params(cfg, jax.random.PRNGKey(6))
    dummy_g = make_dummy_g(cfg)
    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.integers(0, cfg.vocab_size, size=(4, 10), dtype=np.int32))
    y = jnp.asarray(rng.integers(0, cfg.vocab_size, size=(4, 10), dtype=np.int32))

    def fn(p, dg):
        logits, a_c = forward(p, x, cfg, dummy_g=dg, capture_a=True)
        return cross_entropy_loss(logits, y), a_c

    (_, a_covs), (grads, g_covs) = jax.value_and_grad(fn, argnums=(0, 1), has_aux=True)(params, dummy_g)
    kcfg = KFACConfig(s=0.5, damping=0.05, weight_decay=0.1)
    kst = init_kfac_state(params, cfg, kcfg)
    a_ema, g_ema, ac, gc = update_cov_ema(kst.a_ema, kst.g_ema, a_covs, g_covs, kst.a_count, kst.g_count, decay=0.95)
    pa, pg, _ = refresh_preconditioners(a_ema, g_ema, int(ac), int(gc), cfg, kcfg)
    kst = kst._replace(a_ema=a_ema, g_ema=g_ema, a_count=ac, g_count=gc, p_a=pa, p_g=pg)

    ast = init_adamw_state(params)
    lr = jnp.asarray(1e-3, dtype=jnp.float32)

    p_kfac, _ = apply_kfac_step(params, grads, kst, lr, cfg, kcfg)
    p_adam, _ = apply_adamw_step(params, grads, ast, lr, weight_decay=0.1)

    # Untracked params (tok_emb, ln_f, ln1, ln2, q_norm, k_norm) must match AdamW exactly.
    assert np.allclose(p_kfac["tok_emb"], p_adam["tok_emb"], atol=1e-6)
    assert np.allclose(p_kfac["ln_f"], p_adam["ln_f"], atol=1e-6)
    assert np.allclose(p_kfac["blocks"][0]["ln1"], p_adam["blocks"][0]["ln1"], atol=1e-6)

    # Tracked linear layers must have identical update norm (after accounting for WD) to AdamW,
    # while pointing in a genuinely preconditioned direction.
    w0 = params["blocks"][0]["fc1"]
    dw_kfac = (w0 * (1.0 - 1e-3 * 0.1)) - p_kfac["blocks"][0]["fc1"]
    dw_adam = (w0 * (1.0 - 1e-3 * 0.1)) - p_adam["blocks"][0]["fc1"]
    assert np.allclose(jnp.linalg.norm(dw_kfac), jnp.linalg.norm(dw_adam), rtol=1e-4, atol=1e-6)
    assert not np.allclose(dw_kfac, dw_adam, atol=1e-5)


def test_preset_param_counts_via_eval_shape():
    expected_millions = {
        "tiny30m": (28.0, 32.0),
        "small50m": (49.0, 53.0),
        "gpt124m": (120.0, 128.0),
    }
    for name, (lo, hi) in expected_millions.items():
        cfg = PRESETS[name]
        abstract = jax.eval_shape(lambda k, c=cfg: init_params(c, k), jax.random.PRNGKey(0))
        n_m = count_params(abstract) / 1e6
        assert lo <= n_m <= hi, f"{name}: got {n_m:.2f}M"


def test_train_smoke_grad_accum_checkpoint_resume_and_generate(tmp_path):
    cfg = _tiny_cfg(vocab_size=64, max_len=32)
    rng = np.random.default_rng(0)
    # Create a learnable repeating pattern so loss clearly drops.
    pattern = np.arange(16, dtype=np.uint16)
    tokens = np.tile(pattern, 256)
    train_path = tmp_path / "train.bin"
    val_path = tmp_path / "val.bin"
    tokens.tofile(train_path)
    tokens[:1024].tofile(val_path)

    train_mm = TokenMemmap(str(train_path))
    val_mm = TokenMemmap(str(val_path))
    out_dir = str(tmp_path / "run")

    kcfg = KFACConfig(s=0.5, damping=0.05, eig_freq=4, cov_freq=1, eig_device="cpu")
    h1 = train(
        cfg,
        train_data=train_mm,
        val_data=val_mm,
        optimizer="kfac_s050",
        steps=8,
        batch_size=4,
        grad_accum=2,
        seq_len=16,
        lr=1e-2,
        warmup=2,
        kfac_cfg=kcfg,
        out_dir=out_dir,
        log_every=4,
        eval_every=8,
        eval_batches=2,
        ckpt_every=8,
        sample_prompt=None,
    )
    assert h1["loss"][-1] < h1["loss"][0]

    # Resume for 4 more steps and confirm checkpoint restores cleanly.
    h2 = train(
        cfg,
        train_data=train_mm,
        val_data=val_mm,
        optimizer="kfac_s050",
        steps=12,
        batch_size=4,
        grad_accum=2,
        seq_len=16,
        lr=1e-2,
        warmup=2,
        kfac_cfg=kcfg,
        out_dir=out_dir,
        resume=True,
        log_every=4,
        eval_every=12,
        eval_batches=2,
        ckpt_every=12,
        sample_prompt=None,
    )
    assert h2["step"][-1] == 12
    assert h2["eval_loss"][-1] < h1["loss"][0]

    # Verify generation runs on restored checkpoint.
    tmpl_p = init_params(cfg, jax.random.PRNGKey(0))
    tmpl_o = init_kfac_state(tmpl_p, cfg, kcfg)
    step, restored_p, _, _ = load_checkpoint(out_dir, tmpl_p, tmpl_o)
    assert step == 12
    gen_ids = generate(restored_p, cfg, [0, 1, 2, 3], max_new_tokens=8, temperature=0.0)
    assert len(gen_ids) == 12


def test_multidevice_gspmd_sharding_subprocess(tmp_path):
    """Simulate a 2-chip TPU mesh via XLA host device count = 2."""
    env = dict(os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=2")
    code = f"""
import numpy as np, jax
from zgng.jax_fsz.model import ModelConfig
from zgng.jax_fsz.data import TokenMemmap
from zgng.jax_fsz.kfac import KFACConfig
from zgng.jax_fsz.train import train

assert len(jax.devices()) == 2
arr = np.tile(np.arange(16, dtype=np.uint16), 128)
p = {str(tmp_path / "t.bin")!r}
arr.tofile(p)
cfg = ModelConfig(vocab_size=32, d_model=32, n_layers=1, n_heads=4, d_ff=64, max_len=16, compute_dtype="bfloat16")
h = train(
    cfg,
    train_data=TokenMemmap(p),
    optimizer="kfac_adaptive",
    steps=4,
    batch_size=4,
    grad_accum=2,
    seq_len=16,
    lr=1e-2,
    warmup=1,
    kfac_cfg=KFACConfig(adaptive=True, eig_freq=2, eig_device="cpu"),
    out_dir={str(tmp_path / "out")!r},
    log_every=2,
    eval_every=999,
    ckpt_every=0,
    sample_prompt=None,
)
assert len(h["loss"]) >= 2 and np.isfinite(h["loss"][-1])
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"


def test_mlx_infer_matches_jax_and_kv_cache(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from zgng.jax_fsz.infer_mlx import MLXCausalLM
    from zgng.jax_fsz.train import _flatten_tree_np

    cfg = PRESETS["smoke"]
    params = init_params(cfg, jax.random.PRNGKey(3))
    wpath = tmp_path / "smoke_weights.npz"
    np.savez(wpath, **_flatten_tree_np({"params": params}))

    toks = np.array([[1, 5, 12, 3, 9, 42, 7]], dtype=np.int32)
    jax_logits, _ = forward(params, jnp.asarray(toks), cfg, remat=False)
    jax_logits = np.asarray(jax_logits)

    lm = MLXCausalLM(str(wpath), preset="smoke", dtype=mx.float32)
    mlx_logits = lm.forward_all_logits(toks)
    np.testing.assert_allclose(mlx_logits, jax_logits, atol=2e-3, rtol=2e-3)

    _, cache = lm._forward_step(mx.array(toks[:, :-1]), None)
    cached_last, _ = lm._forward_step(mx.array(toks[:, -1:]), cache)
    mx.eval(cached_last)
    np.testing.assert_allclose(np.asarray(cached_last[0]), mlx_logits[0, -1], atol=2e-3, rtol=2e-3)


def test_jax_dllm_bidirectional_vjp_and_sampler():
    cfg = _tiny_cfg(is_dllm=True)
    assert cfg.effective_clean_vocab == 63
    assert cfg.mask_token_id == 63
    params = init_params(cfg, jax.random.PRNGKey(10))
    dummy_g = make_dummy_g(cfg)
    rng = np.random.default_rng(11)
    x0 = jnp.asarray(rng.integers(0, cfg.effective_clean_vocab, size=(4, 12), dtype=np.int32))
    t = jnp.asarray([0.2, 0.4, 0.7, 0.9], dtype=jnp.float32)
    mask = jnp.asarray(rng.random((4, 12)) < np.asarray(t)[:, None], dtype=jnp.float32)
    xt = jnp.where(mask > 0.5, cfg.mask_token_id, x0)

    # Bidirectional check: changing final token alters position-0 logits
    logits1, _ = forward(params, xt, cfg, timesteps=t)
    xt_mod = xt.at[:, -1].set((xt[:, -1] + 5) % cfg.effective_clean_vocab)
    logits2, _ = forward(params, xt_mod, cfg, timesteps=t)
    assert float(jnp.max(jnp.abs(logits1[:, 0] - logits2[:, 0]))) > 1e-4

    # Custom VJP preserves exact gradients under masked diffusion loss
    def loss_plain(p):
        lg, _ = forward(p, xt, cfg, timesteps=t)
        return masked_diffusion_loss(lg, x0, t, mask, cfg.effective_clean_vocab)

    def loss_kfac(p, dg):
        lg, a_c = forward(p, xt, cfg, timesteps=t, dummy_g=dg, capture_a=True)
        return masked_diffusion_loss(lg, x0, t, mask, cfg.effective_clean_vocab), a_c

    l1, g1 = jax.value_and_grad(loss_plain)(params)
    (l2, _), (g2, _) = jax.value_and_grad(loss_kfac, argnums=(0, 1), has_aux=True)(params, dummy_g)
    assert np.allclose(l1, l2, rtol=1e-5, atol=1e-6)
    for a, b in zip(jax.tree.leaves(g1), jax.tree.leaves(g2)):
        assert np.allclose(a, b, rtol=1e-4, atol=1e-5)

    # Iterative unmasking continuation & infilling preserve clean tokens
    cont = sample_dllm_jax(params, cfg, prompt_ids=[1, 2, 3], seq_len=10, num_steps=4, temperature=0.0)
    assert cont[:3] == [1, 2, 3]
    assert all(0 <= tok < cfg.effective_clean_vocab for tok in cont)
    infill = sample_dllm_jax(
        params, cfg, init_ids=[4, 5, cfg.mask_token_id, cfg.mask_token_id, 6, 7], num_steps=2, temperature=0.8
    )
    assert infill[:2] == [4, 5] and infill[-2:] == [6, 7]
    assert all(0 <= tok < cfg.effective_clean_vocab for tok in infill)


def test_jax_newton_schulz_matches_eigh_and_dllm_multidevice_train(tmp_path):
    cfg = _tiny_cfg(is_dllm=True)
    params = init_params(cfg, jax.random.PRNGKey(12))
    dummy_g = make_dummy_g(cfg)
    rng = np.random.default_rng(13)
    x0 = jnp.asarray(rng.integers(0, cfg.effective_clean_vocab, size=(4, 12), dtype=np.int32))
    t = jnp.asarray([0.2, 0.5, 0.7, 0.9], dtype=jnp.float32)
    mask = jnp.asarray(rng.random((4, 12)) < np.asarray(t)[:, None], dtype=jnp.float32)
    xt = jnp.where(mask > 0.5, cfg.mask_token_id, x0)

    def fn(p, dg):
        lg, a_c = forward(p, xt, cfg, timesteps=t, dummy_g=dg, capture_a=True)
        return masked_diffusion_loss(lg, x0, t, mask, cfg.effective_clean_vocab), a_c

    (_, a_covs), (_, g_covs) = jax.value_and_grad(fn, argnums=(0, 1), has_aux=True)(params, dummy_g)
    k_eigh = KFACConfig(s=0.5, damping=0.05, damping_mode="relative", eig_device="device", inv_mode="eigh")
    k_ns = KFACConfig(s=0.5, damping=0.05, damping_mode="relative", eig_device="device", inv_mode="newton_schulz")
    st = init_kfac_state(params, cfg, k_eigh)
    a_ema, g_ema, ac, gc = update_cov_ema(st.a_ema, st.g_ema, a_covs, g_covs, st.a_count, st.g_count, decay=0.95)
    pa_e, pg_e, _ = refresh_preconditioners(a_ema, g_ema, int(ac), int(gc), cfg, k_eigh)
    pa_n, pg_n, _ = refresh_preconditioners(a_ema, g_ema, int(ac), int(gc), cfg, k_ns)
    for k in pa_e:
        assert np.allclose(pa_e[k], pa_n[k], rtol=1e-3, atol=1e-3)
        assert np.allclose(pg_e[k], pg_n[k], rtol=1e-3, atol=1e-3)

    # 2-device simulated TPU mesh dLLM training with sharded Newton-Schulz
    env = dict(os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=2")
    code = f"""
import numpy as np, jax
from zgng.jax_fsz.model import ModelConfig
from zgng.jax_fsz.data import TokenMemmap
from zgng.jax_fsz.kfac import KFACConfig
from zgng.jax_fsz.train import train

assert len(jax.devices()) == 2
arr = np.tile(np.arange(16, dtype=np.uint16), 128)
p = {str(tmp_path / "t.bin")!r}
arr.tofile(p)
cfg = ModelConfig(vocab_size=32, d_model=32, n_layers=1, n_heads=4, d_ff=64, max_len=16, compute_dtype="bfloat16", is_dllm=True)
h = train(
    cfg,
    train_data=TokenMemmap(p),
    val_data=TokenMemmap(p),
    optimizer="kfac_s050",
    steps=4,
    batch_size=4,
    grad_accum=2,
    seq_len=16,
    lr=1e-2,
    warmup=1,
    kfac_cfg=KFACConfig(s=0.5, adaptive=False, eig_freq=2, eig_device="device", inv_mode="newton_schulz"),
    out_dir={str(tmp_path / "out_dllm")!r},
    log_every=2,
    eval_every=4,
    eval_batches=2,
    ckpt_every=0,
    sample_prompt=None,
)
assert len(h["loss"]) >= 2 and np.isfinite(h["loss"][-1]) and np.isfinite(h["eval_loss"][-1])
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"


def test_mlx_diffusion_lm_parity_and_sft_batching(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from dataclasses import asdict
    from zgng.jax_fsz.infer_mlx import MLXDiffusionLM, is_dllm_weights
    from zgng.jax_fsz.sft_mlx import dllm_sft_loss, load_weights_dict, pad_batch_dllm
    from zgng.jax_fsz.train import _flatten_tree_np

    cfg = ModelConfig(**{**asdict(PRESETS["smoke"]), "is_dllm": True})
    params = init_params(cfg, jax.random.PRNGKey(21))
    params["time_fc2"] = jax.random.normal(jax.random.PRNGKey(22), params["time_fc2"].shape, dtype=jnp.float32) * 0.02
    wpath = tmp_path / "smoke_dllm_weights.npz"
    np.savez(wpath, **_flatten_tree_np({"params": params}))
    assert is_dllm_weights(str(wpath))

    toks = np.array([[1, 5, cfg.mask_token_id, 3, cfg.mask_token_id, 42, 7]], dtype=np.int32)
    t_arr = np.array([0.45], dtype=np.float32)
    jax_logits, _ = forward(params, jnp.asarray(toks), cfg, timesteps=jnp.asarray(t_arr), remat=False)
    lm = MLXDiffusionLM(str(wpath), preset="smoke", dtype=mx.float32)
    mlx_logits = lm.forward_all_logits(toks, t_arr)
    np.testing.assert_allclose(mlx_logits, np.asarray(jax_logits), atol=2e-3, rtol=2e-3)

    rng = np.random.default_rng(0)
    ex1 = ([1, 2, 3, 4, 10, 11, 12, 13], [0, 0, 0, 0, 1, 1, 1, 1])
    ex2 = ([5, 6, 7, 20, 21, 22], [0, 0, 0, 1, 1, 1])
    x0, xt, tb, cm, rl, n_vis = pad_batch_dllm(
        [ex1, ex2], mask_id=cfg.mask_token_id, rng=rng, pad_multiple=16, eot_pad_supervise=4
    )
    assert n_vis >= 2
    assert np.all(np.asarray(cm)[0, :4] == 0.0)
    assert np.all(np.asarray(cm)[1, :3] == 0.0)
    assert np.array_equal(np.asarray(xt)[0, :4], [1, 2, 3, 4])

    p_mlx = load_weights_dict(str(wpath), cfg)
    cov_cap = {}
    lv, gr = mx.value_and_grad(lambda p: dllm_sft_loss(p, x0, xt, tb, cm, rl, cfg, cov_cap=cov_cap))(p_mlx)
    mx.eval(lv, gr, cov_cap)
    assert np.isfinite(float(lv.item()))
    assert "G:b0.q" in cov_cap and "A:b0.qkv" in cov_cap


def test_jax_muon_and_kfac_polar_smoke(tmp_path):
    arr = np.tile(np.arange(16, dtype=np.uint16), 128)
    p = str(tmp_path / "t.bin")
    arr.tofile(p)
    cfg = _tiny_cfg(is_dllm=True, vocab_size=32, max_len=16)
    for opt_name in ("muon", "kfac_polar_s050"):
        kcfg = KFACConfig(
            s=0.5, adaptive=False, polar_orth=(opt_name == "kfac_polar_s050"),
            eig_freq=2, eig_device="device", inv_mode="newton_schulz",
        )
        h = train(
            cfg,
            train_data=TokenMemmap(p),
            optimizer=opt_name,
            steps=4,
            batch_size=4,
            grad_accum=1,
            seq_len=16,
            lr=4e-3,
            warmup=1,
            kfac_cfg=kcfg,
            out_dir=str(tmp_path / f"out_{opt_name}"),
            log_every=2,
            eval_every=999,
            ckpt_every=0,
            sample_prompt=None,
        )
        assert len(h["loss"]) >= 2 and np.isfinite(h["loss"][-1])


def test_jax_crt_causal_and_dllm_with_kfac_polar(tmp_path):
    arr = np.tile(np.arange(16, dtype=np.uint16), 128)
    p = str(tmp_path / "t.bin")
    arr.tofile(p)

    # 1. Strictly causal check for causal CRT model
    cfg_c = _tiny_cfg(is_dllm=False, vocab_size=32, max_len=16, crt_moduli=(13, 17, 19, 23), crt_ngram=3)
    params_c = init_params(cfg_c, jax.random.PRNGKey(30))
    rng = np.random.default_rng(31)
    x = rng.integers(0, 32, size=(2, 12), dtype=np.int32)
    x_mod = x.copy()
    x_mod[:, -1] = (x_mod[:, -1] + 5) % 32
    la, _ = forward(params_c, jnp.asarray(x), cfg_c)
    lb, _ = forward(params_c, jnp.asarray(x_mod), cfg_c)
    assert float(jnp.max(jnp.abs(la[:, :-1] - lb[:, :-1]))) < 1e-5
    assert float(jnp.max(jnp.abs(la[:, -1] - lb[:, -1]))) > 0.0

    # 2. End-to-end kfac_polar_s050 training smoke for BOTH causal CRT and dLLM CRT
    for is_dllm in (False, True):
        cfg = _tiny_cfg(is_dllm=is_dllm, vocab_size=32, max_len=16, crt_moduli=(13, 17, 19, 23), crt_ngram=3)
        kcfg = KFACConfig(
            s=0.5, adaptive=False, polar_orth=True,
            eig_freq=2, eig_device="device", inv_mode="newton_schulz",
        )
        h = train(
            cfg,
            train_data=TokenMemmap(p),
            optimizer="kfac_polar_s050",
            steps=4,
            batch_size=4,
            grad_accum=1,
            seq_len=16,
            lr=4e-3,
            warmup=1,
            kfac_cfg=kcfg,
            out_dir=str(tmp_path / f"out_crt_{int(is_dllm)}"),
            log_every=2,
            eval_every=999,
            ckpt_every=0,
            sample_prompt=None,
        )
        assert len(h["loss"]) >= 2 and np.isfinite(h["loss"][-1])
