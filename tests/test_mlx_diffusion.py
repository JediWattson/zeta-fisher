"""Tests for the tiny MLX diffusion-transformer benchmark."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
import mlx.nn as nn
import mlx.utils

from zgng.mlx_fsz.diffusion import (
    DiffusionTransformerMLX,
    epsilon_prediction_loss,
    evaluate_diffusion_binned,
    fixed_eval_batch,
    make_ddpm_schedule,
    patchify,
    q_sample,
    train_diffusion,
    unpatchify,
)
from zgng.mlx_fsz.kfac import KFACZetaMLX


def tiny_model(seed=0):
    mx.random.seed(seed)
    return DiffusionTransformerMLX(image_size=28, patch_size=4, d_model=32,
                                   n_heads=4, n_layers=2, d_ff=64,
                                   num_timesteps=100)


def batch(B=4, seed=0):
    rng = np.random.default_rng(seed)
    x0 = mx.array(rng.uniform(-1, 1, size=(B, 28, 28)).astype(np.float32))
    t = mx.array(rng.integers(0, 100, size=(B,)).astype(np.int32))
    noise = mx.array(rng.standard_normal((B, 28, 28)).astype(np.float32))
    return x0, t, noise


def test_patchify_unpatchify_roundtrip_and_order():
    x_np = np.arange(2 * 28 * 28, dtype=np.float32).reshape(2, 28, 28)
    x = mx.array(x_np)
    tok = patchify(x, 4)
    assert tok.shape == (2, 49, 16)
    # First patch is the row-major pixels of the top-left 4x4 cell.
    expected = x_np[0, :4, :4].reshape(-1)
    assert np.allclose(np.asarray(tok[0, 0]), expected)
    rec = unpatchify(tok, 4, 28)
    mx.eval(rec)
    assert np.allclose(np.asarray(rec), x_np)


def test_q_sample_matches_closed_form():
    schedule = make_ddpm_schedule(num_timesteps=100)
    x0, t, noise = batch(B=3, seed=1)
    xt = q_sample(x0, t, noise, schedule)
    mx.eval(xt)
    ab = np.asarray(schedule["alphas_cumprod"])
    tt = np.asarray(t)
    expected = (np.sqrt(ab[tt])[:, None, None] * np.asarray(x0) +
                np.sqrt(1 - ab[tt])[:, None, None] * np.asarray(noise))
    assert xt.shape == x0.shape
    assert np.allclose(np.asarray(xt), expected, rtol=1e-5, atol=1e-6)


def test_forward_shape_and_fixed_eval_deterministic():
    model = tiny_model()
    x0, t, noise = batch()
    out = model(q_sample(x0, t, noise, make_ddpm_schedule(100)), t)
    mx.eval(out)
    assert out.shape == x0.shape
    assert bool(mx.all(mx.isfinite(out)))

    a = fixed_eval_batch(np.zeros((20, 28, 28), dtype=np.uint8), 100,
                         n_examples=8, seed=7)
    b = fixed_eval_batch(np.zeros((20, 28, 28), dtype=np.uint8), 100,
                         n_examples=8, seed=7)
    for aa, bb in zip(a, b):
        assert np.allclose(np.asarray(aa), np.asarray(bb))


def test_capture_preserves_diffusion_parameter_gradients():
    model = tiny_model()
    x0, t, noise = batch()
    schedule = make_ddpm_schedule(100)
    cap = {}

    def capped_loss(m, xx, tt, nnse):
        cap.clear()
        return epsilon_prediction_loss(m, xx, tt, nnse, schedule, cap=cap)

    def plain_loss(m, xx, tt, nnse):
        return epsilon_prediction_loss(m, xx, tt, nnse, schedule)

    loss_cap, grads_cap = nn.value_and_grad(model, capped_loss)(model, x0, t, noise)
    loss_plain, grads_plain = nn.value_and_grad(model, plain_loss)(model, x0, t, noise)
    mx.eval(loss_cap, grads_cap, loss_plain, grads_plain)
    assert float(mx.abs(loss_cap - loss_plain)) < 1e-7
    assert sum(k.endswith(".grad") for k in cap) == len(model.linear_keys())

    cap_map = dict(mlx.utils.tree_flatten(grads_cap))
    plain_map = dict(mlx.utils.tree_flatten(grads_plain))
    assert set(cap_map) == set(plain_map)
    for key in cap_map:
        assert float(mx.abs(cap_map[key] - plain_map[key]).max()) < 1e-6


def test_binned_eval_reports_finite_timestep_bins():
    model = tiny_model()
    images = np.zeros((20, 28, 28), dtype=np.uint8)
    bins = evaluate_diffusion_binned(model, images, make_ddpm_schedule(100),
                                     n_examples=8, batch_size=4, n_bins=2)
    assert set(bins) == {"t0-50", "t50-100"}
    assert all(np.isfinite(v) for v in bins.values())


def test_kfac_tracks_diffusion_input_time_and_head_linears():
    model = tiny_model()
    x0, t, noise = batch()
    schedule = make_ddpm_schedule(100)
    cap = {}

    def loss_fn(m, xx, tt, nnse):
        cap.clear()
        return epsilon_prediction_loss(m, xx, tt, nnse, schedule, cap=cap)

    loss, grads = nn.value_and_grad(model, loss_fn)(model, x0, t, noise)
    mx.eval(loss, grads)
    kfac = KFACZetaMLX(model, s=0.5, adaptive=False, eig_freq=1)
    for key in ("patch_in", "time_fc1", "time_fc2", "head"):
        assert key in kfac.keys
    kfac.process_step(cap, 1)
    dirs = kfac.precondition(model, grads, lr=1e-3, step=1)
    gmap = dict(mlx.utils.tree_flatten(grads))
    dmap = dict(mlx.utils.tree_flatten(dirs))
    assert set(gmap) == set(dmap)
    for key in gmap:
        assert gmap[key].shape == dmap[key].shape
        assert bool(mx.all(mx.isfinite(dmap[key])))


def test_two_step_diffusion_training_smoke():
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, size=(16, 28, 28), dtype=np.uint8)
    model = tiny_model()
    hist = train_diffusion(model, images, steps=2, batch_size=4, lr=1e-4,
                           warmup=1, log_every=1, num_timesteps=100)
    assert len(hist["loss"]) == 2
    assert all(np.isfinite(hist["loss"]))
    assert hist["sec_per_step"] > 0.0
