"""Tests for the byte-level masked-diffusion LM testbed."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
import mlx.nn as nn
import mlx.utils

from zgng.mlx_fsz.dllm import (
    MaskedDiffusionLMMLX,
    compute_dllm_expert_fisher,
    corrupt_tokens,
    corrupt_tokens_fixed_count,
    effective_rank_summary,
    evaluate_dllm_binned,
    fixed_eval_batch,
    gram_collision_penalty,
    masked_diffusion_loss,
    participation_ratio_psd,
    sample_dllm,
    sample_dllm_batch,
    sample_timesteps,
    train_dllm,
)
from zgng.mlx_fsz.kfac import KFACZetaMLX


def tiny_model(seed=0):
    mx.random.seed(seed)
    return MaskedDiffusionLMMLX(vocab_size=64, d_model=32, n_heads=4,
                                n_layers=2, d_ff=64, max_len=32)


def batch(B=4, T=16, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 64, size=4096, dtype=np.uint8)
    return sample_dllm_batch(data, B, T, rng, mask_token_id=64, t_min=0.01)


def test_corrupt_tokens_endpoints_and_mask_token():
    rng = np.random.default_rng(0)
    x0 = np.arange(20, dtype=np.int32).reshape(2, 10) % 64
    xt0, m0 = corrupt_tokens(x0, np.zeros(2, dtype=np.float32), 64, rng)
    assert np.array_equal(xt0, x0)
    assert not m0.astype(bool).any()
    xt1, m1 = corrupt_tokens(x0, np.ones(2, dtype=np.float32), 64, rng)
    assert np.all(xt1 == 64)
    assert m1.all()


def test_fixed_count_corruption_rounds_and_returns_exact_t_eff():
    rng = np.random.default_rng(1)
    x0 = np.arange(40, dtype=np.int32).reshape(2, 20) % 64
    xt, mask, t_eff = corrupt_tokens_fixed_count(
        x0, np.array([0.01, 0.5], dtype=np.float32), 64, rng)
    assert int(mask[0].sum()) == 1
    assert int(mask[1].sum()) == 10
    assert t_eff[0] == pytest.approx(1.0 / 20.0)
    assert t_eff[1] == pytest.approx(10.0 / 20.0)
    assert np.all(xt[mask.astype(bool)] == 64)
    unmasked = ~mask.astype(bool)
    assert np.array_equal(xt[unmasked], x0[unmasked])


def test_stratified_timesteps_cover_all_strata():
    rng = np.random.default_rng(0)
    t = sample_timesteps(16, rng, t_min=0.01, t_max=1.0, stratified=True)
    u = np.sort((t - 0.01) / (1.0 - 0.01))
    lo = np.arange(16) / 16.0
    hi = (np.arange(16) + 1) / 16.0
    assert np.all(u >= lo - 1e-6)
    assert np.all(u <= hi + 1e-6)


def test_rope_model_has_no_pos_emb_and_breaks_position_symmetry():
    model = tiny_model()
    assert model.use_rope is True
    assert model.pos_emb is None
    xt = mx.full((1, 8), 5, dtype=mx.int32)
    t = mx.array([0.5], dtype=mx.float32)
    logits = model(xt, t)
    mx.eval(logits)
    assert float(mx.abs(logits[0, 0] - logits[0, 4]).max()) > 1e-5


def test_forward_shape_and_bidirectional_attention():
    model = tiny_model()
    x0, xt, t, mask = batch()
    logits = model(xt, t)
    mx.eval(logits)
    assert logits.shape == (4, 16, 64)

    mod = np.array(xt)
    mod[:, -1] = (mod[:, -1] + 7) % 65
    other = model(mx.array(mod), t)
    mx.eval(other)
    assert float(mx.abs(logits[:, 0] - other[:, 0]).max()) > 1e-5


def test_weighted_loss_matches_uniform_logit_closed_form():
    class UniformModel:
        def __call__(self, xt, timesteps, cap=None):
            return mx.zeros((xt.shape[0], xt.shape[1], 64))

    x0, xt, t, mask = batch(B=3, T=8)
    loss = masked_diffusion_loss(UniformModel(), x0, xt, t, mask)
    mx.eval(loss)
    expected = float(np.log(64) * (np.asarray(mask) / np.asarray(t)[:, None]).sum() /
                     (3 * 8))
    assert float(loss) == pytest.approx(expected, rel=1e-5, abs=1e-5)


def test_fixed_eval_deterministic_and_binned():
    data = np.random.default_rng(0).integers(0, 64, size=4096, dtype=np.uint8)
    a = fixed_eval_batch(data, 16, n_examples=8, mask_token_id=64, seed=7)
    b = fixed_eval_batch(data, 16, n_examples=8, mask_token_id=64, seed=7)
    for aa, bb in zip(a, b):
        assert np.allclose(np.asarray(aa), np.asarray(bb))

    model = tiny_model()
    bins = evaluate_dllm_binned(model, data, 16, n_examples=8, batch_size=4,
                                mask_token_id=64, n_bins=2)
    assert set(bins) == {"t0.0-0.5", "t0.5-1.0"}
    assert all(np.isfinite(v) for v in bins.values())


def test_capture_preserves_dllm_parameter_gradients():
    model = tiny_model()
    x0, xt, t, mask = batch()
    cap = {}

    def capped_loss(m, a, b, c, d):
        cap.clear()
        return masked_diffusion_loss(m, a, b, c, d, cap=cap)

    def plain_loss(m, a, b, c, d):
        return masked_diffusion_loss(m, a, b, c, d)

    loss_cap, grads_cap = nn.value_and_grad(model, capped_loss)(model, x0, xt, t, mask)
    loss_plain, grads_plain = nn.value_and_grad(model, plain_loss)(model, x0, xt, t, mask)
    mx.eval(loss_cap, grads_cap, loss_plain, grads_plain)
    assert float(mx.abs(loss_cap - loss_plain)) < 1e-7
    assert sum(k.endswith(".grad") for k in cap) == len(model.linear_keys())
    cap_map = dict(mlx.utils.tree_flatten(grads_cap))
    plain_map = dict(mlx.utils.tree_flatten(grads_plain))
    assert set(cap_map) == set(plain_map)
    for key in cap_map:
        assert float(mx.abs(cap_map[key] - plain_map[key]).max()) < 1e-6


def test_head_cotangent_matches_masked_linear_schedule_weighting():
    model = tiny_model()
    x0, xt, t, mask = batch(B=3, T=8)
    cap = {}

    def loss_fn(m, a, b, c, d):
        cap.clear()
        return masked_diffusion_loss(m, a, b, c, d, cap=cap)

    loss, _grads = nn.value_and_grad(model, loss_fn)(model, x0, xt, t, mask)
    mx.eval(loss, cap["head.grad"], cap["head.out"])
    logits = cap["head.out"]
    probs = mx.softmax(logits, axis=-1)
    onehot = mx.zeros_like(probs)
    rows = mx.arange(probs.shape[0])[:, None]
    cols = mx.arange(probs.shape[1])[None, :]
    onehot[rows, cols, x0] = 1.0
    scale = mask / t[:, None] / (x0.shape[0] * x0.shape[1])
    expected = (probs - onehot) * scale[:, :, None]
    err = cap["head.grad"] - expected
    assert float(mx.abs(err).max()) < 2e-6
    inactive = (np.asarray(mask) == 0.0)
    assert float(np.max(np.abs(np.asarray(cap["head.grad"])[inactive]))) == 0.0


def test_kfac_tracks_dllm_time_and_head_linears():
    model = tiny_model()
    x0, xt, t, mask = batch()
    cap = {}

    def loss_fn(m, a, b, c, d):
        cap.clear()
        return masked_diffusion_loss(m, a, b, c, d, cap=cap)

    loss, grads = nn.value_and_grad(model, loss_fn)(model, x0, xt, t, mask)
    mx.eval(loss, grads)
    kfac = KFACZetaMLX(model, s=0.5, adaptive=False, eig_freq=1)
    for key in ("time_fc1", "time_fc2", "head"):
        assert key in kfac.keys
    kfac.process_step(cap, 1)
    dirs = kfac.precondition(model, grads, lr=1e-3, step=1)
    gmap = dict(mlx.utils.tree_flatten(grads))
    dmap = dict(mlx.utils.tree_flatten(dirs))
    assert set(gmap) == set(dmap)
    for key in gmap:
        assert gmap[key].shape == dmap[key].shape
        assert bool(mx.all(mx.isfinite(dmap[key])))


def test_two_step_dllm_training_smoke():
    rng = np.random.default_rng(0)
    data = rng.integers(0, 64, size=2048, dtype=np.uint8)
    model = tiny_model()
    hist = train_dllm(model, data, steps=2, batch_size=4, seq_len=16, lr=1e-4,
                      warmup=1, log_every=1, weight_decay=0.0)
    assert len(hist["loss"]) == 2
    assert all(np.isfinite(hist["loss"]))
    assert hist["sec_per_step"] > 0.0

    model_k = tiny_model()
    kfac = KFACZetaMLX(model_k, s=0.5, adaptive=False, eig_freq=1, cov_device="gpu")
    hist_k = train_dllm(model_k, data, steps=2, batch_size=4, seq_len=16, lr=1e-4,
                        warmup=1, log_every=1, weight_decay=0.0,
                        optimizer_name="kfac_zeta", kfac=kfac)
    assert len(hist_k["loss"]) == 2
    assert all(np.isfinite(hist_k["loss"]))


def test_fast_cholesky_and_newton_schulz_match_eigh():
    model = tiny_model()
    x0, xt, t, mask = batch()
    cap = {}

    def loss_fn(m, a, b, c, d):
        cap.clear()
        return masked_diffusion_loss(m, a, b, c, d, cap=cap)

    loss, grads = nn.value_and_grad(model, loss_fn)(model, x0, xt, t, mask)
    mx.eval(loss, grads)

    # Exact SPD equivalence on CPU covariances: Cholesky matches eigh to ~1e-5
    k_cpu_ref = KFACZetaMLX(model, s=1.0, adaptive=False, eig_freq=1,
                            cov_device="cpu", inv_mode="eigh")
    k_cpu_fast = KFACZetaMLX(model, s=1.0, adaptive=False, eig_freq=1,
                             cov_device="cpu", inv_mode="fast")
    k_cpu_ref.process_step(cap, 1)
    k_cpu_fast.process_step(cap, 1)
    k_cpu_ref.refresh_eigensystems()
    k_cpu_fast.refresh_eigensystems()
    for key in k_cpu_ref.keys:
        for fac in ("P_a", "P_g"):
            ar = np.asarray(k_cpu_ref.state[key][fac], dtype=np.float64)
            af = np.asarray(k_cpu_fast.state[key][fac], dtype=np.float64)
            assert np.linalg.norm(ar - af) / np.linalg.norm(ar) < 2e-5

    # End-to-end GPU covariance + lazy fusion + preconditioning
    for sval, rtol in ((1.0, 1.5e-2), (0.5, 2e-2)):
        for input_only in (False, True):
            k_ref = KFACZetaMLX(model, s=sval, adaptive=False, eig_freq=1,
                                cov_device="gpu", inv_mode="eigh",
                                input_only=input_only)
            k_fast = KFACZetaMLX(model, s=sval, adaptive=False, eig_freq=1,
                                 cov_device="gpu", inv_mode="fast",
                                 input_only=input_only)
            k_ref.process_step(cap, 1)
            lazy_covs = k_fast.process_step(cap, 1, lazy=True)
            mx.eval(*lazy_covs)
            d_ref = dict(mlx.utils.tree_flatten(
                k_ref.precondition(model, grads, lr=1e-3, step=1)))
            d_fast = dict(mlx.utils.tree_flatten(
                k_fast.precondition(model, grads, lr=1e-3, step=1)))
            mx.eval(d_ref, d_fast)
            assert k_fast.state["b0.attn.q"]["P_a"] is k_fast.state["b0.attn.k"]["P_a"]
            tracked = set()
            for k, wk, bk in k_ref._param_keys:
                tracked.update((wk, bk))
                ar = np.concatenate([np.asarray(d_ref[wk], dtype=np.float64),
                                     np.asarray(d_ref[bk], dtype=np.float64)[:, None]], axis=1)
                af = np.concatenate([np.asarray(d_fast[wk], dtype=np.float64),
                                     np.asarray(d_fast[bk], dtype=np.float64)[:, None]], axis=1)
                rel = np.linalg.norm(ar - af) / max(np.linalg.norm(ar), 1e-12)
                assert rel < rtol, f"s={sval} input_only={input_only} {k}: rel={rel}"
            for key in set(d_ref) - tracked:
                assert np.allclose(np.asarray(d_ref[key]), np.asarray(d_fast[key]))


def test_tied_embeddings_and_kfac_training():
    untied = MaskedDiffusionLMMLX(vocab_size=64, d_model=32, n_heads=4,
                                  n_layers=2, d_ff=64, tie_embeddings=False)
    tied = MaskedDiffusionLMMLX(vocab_size=64, d_model=32, n_heads=4,
                                n_layers=2, d_ff=64, tie_embeddings=True)
    assert tied.head is None
    assert "head" not in tied.linear_keys()
    assert untied.count_params() - tied.count_params() == 64 * 32 + 64

    rng = np.random.default_rng(0)
    data = rng.integers(0, 64, size=2048, dtype=np.uint8)
    kfac = KFACZetaMLX(tied, s=0.5, adaptive=False, eig_freq=1, cov_device="gpu")
    hist = train_dllm(tied, data, steps=2, batch_size=4, seq_len=16, lr=1e-4,
                      warmup=1, log_every=1, weight_decay=0.0,
                      optimizer_name="kfac_zeta", kfac=kfac)
    assert len(hist["loss"]) == 2
    assert all(np.isfinite(hist["loss"]))


def test_sample_dllm_unconditional_continuation_and_infilling():
    model = tiny_model()
    mask_id = model.mask_token_id

    uncond = sample_dllm(model, seq_len=12, num_steps=4, temperature=0.8,
                         top_k=16, seed=0)
    assert uncond.shape == (12,)
    assert np.all((uncond >= 0) & (uncond < model.vocab_size))

    prompt = np.array([3, 7, 11, 15], dtype=np.int32)
    cont = sample_dllm(model, prompt_tokens=prompt, seq_len=12, num_steps=4,
                       temperature=0.0, seed=0)
    assert np.array_equal(cont[:4], prompt)
    assert np.all((cont >= 0) & (cont < model.vocab_size))

    init = np.array([1, 2, mask_id, mask_id, mask_id, 5, 6], dtype=np.int32)
    infilled = sample_dllm(model, init_tokens=init, num_steps=3,
                           temperature=0.8, top_k=10, seed=1)
    assert np.array_equal(infilled[:2], [1, 2])
    assert np.array_equal(infilled[-2:], [5, 6])
    assert np.all((infilled >= 0) & (infilled < model.vocab_size))


def test_participation_ratio_and_gram_collision_penalty():
    assert participation_ratio_psd(np.eye(16)) == pytest.approx(16.0)
    v = np.arange(1, 9, dtype=np.float64)[:, None]
    assert participation_ratio_psd(v @ v.T) == pytest.approx(1.0)

    model = tiny_model()
    pen = gram_collision_penalty(model)
    mx.eval(pen)
    assert float(pen) >= 1.0
    summary = effective_rank_summary(model)
    assert 0.0 < summary["weight_rank_frac"] <= 1.0


def test_swiglu_adaln_capture_preserves_gradients_and_shares_a():
    mx.random.seed(0)
    model = MaskedDiffusionLMMLX(vocab_size=64, d_model=32, n_heads=4,
                                 n_layers=2, d_ff=48, mlp_type="swiglu",
                                 use_adaln=True)
    x0, xt, t, mask = batch()
    cap = {}
    l_cap, g_cap = nn.value_and_grad(
        model, lambda m: (cap.clear(), masked_diffusion_loss(m, x0, xt, t, mask, cap=cap))[1]
    )(model)
    l_plain, g_plain = nn.value_and_grad(
        model, lambda m: masked_diffusion_loss(m, x0, xt, t, mask)
    )(model)
    mx.eval(l_cap, g_cap, l_plain, g_plain)
    assert float(mx.abs(l_cap - l_plain)) < 1e-6
    cmap = dict(mlx.utils.tree_flatten(g_cap))
    pmap = dict(mlx.utils.tree_flatten(g_plain))
    for k in cmap:
        assert float(mx.abs(cmap[k] - pmap[k]).max()) < 1e-5

    kfac = KFACZetaMLX(model, s=0.5, adaptive=False, eig_freq=1, cov_device="gpu")
    covs = kfac.process_step(cap, 1, lazy=True)
    mx.eval(*covs)
    # gate and up share identical input A buffer
    assert kfac.state["b0.mlp.gate"]["A"] is kfac.state["b0.mlp.up"]["A"]
    rs = effective_rank_summary(model, kfac=kfac)
    assert rs["act_rank_frac"] > 0.0 and rs["grad_rank_frac"] > 0.0


def test_fisher_schur_sparse_moe_dllm_and_kfac_smoke():
    mx.random.seed(1)
    model = MaskedDiffusionLMMLX(vocab_size=64, d_model=32, n_heads=4,
                                 n_layers=2, d_ff=24, mlp_type="swiglu",
                                 use_adaln=True, n_experts=4, top_k=2)
    rng = np.random.default_rng(2)
    data = rng.integers(0, 64, size=2048, dtype=np.uint8)
    _, xt, t, mask = sample_dllm_batch(data, 4, 16, rng, mask_token_id=64)
    F_all, C_all, S_all = compute_dllm_expert_fisher(model, xt, t, mask, mc_samples=1, batch_size=4)
    assert F_all.shape == (2, 4, 4)
    assert np.allclose(np.diag(C_all[0]), 0.0)
    assert np.allclose(S_all.sum(axis=1), 1.0, atol=1e-5)

    kfac = KFACZetaMLX(model, s=0.5, adaptive=False, eig_freq=1, cov_device="gpu")
    hist = train_dllm(model, data, steps=2, batch_size=4, seq_len=16, lr=1e-4,
                      warmup=1, log_every=1, weight_decay=0.0,
                      optimizer_name="kfac_zeta", kfac=kfac,
                      moe_mode="fisher_schur", fisher_freq=1, gram_reg_coef=1e-3)
    assert len(hist["loss"]) == 2
    assert all(np.isfinite(hist["loss"]))
    assert hist["moe_fisher_stats"] is not None


def test_muon_and_shampoo_math_and_training_smoke():
    from zgng.mlx_fsz.optimizers import (
        MuonMLX,
        ShampooMLX,
        _newton_schulz_polar5,
        _ns_inv_fourth,
    )

    # 1. Newton-Schulz polar5 yields a nearly semi-orthogonal matrix (X X^T ≈ I)
    rng = np.random.default_rng(0)
    g = mx.array(rng.standard_normal((16, 32)).astype(np.float32))
    orth = _newton_schulz_polar5(g)
    mx.eval(orth)
    o_np = np.asarray(orth, dtype=np.float64)
    # Quintic NS5 maps singular values into ~[0.7, 1.2], tightly clustered around 1
    sv = np.linalg.svd(o_np, compute_uv=False)
    assert sv.min() > 0.6 and sv.max() < 1.3

    # 2. _ns_inv_fourth matches exact float64 eigh M^{-1/4}
    X = rng.standard_normal((32, 16)).astype(np.float64)
    M64 = (X.T @ X) / 32.0 + 0.1 * np.eye(16)
    M64 = M64 / (np.trace(M64) / 16.0)
    eig, q = np.linalg.eigh(M64)
    ref = (q * (eig ** -0.25)[None, :]) @ q.T
    got = _ns_inv_fourth(mx.array(M64.astype(np.float32)), iters=12)
    mx.eval(got)
    assert np.linalg.norm(np.asarray(got) - ref) / np.linalg.norm(ref) < 2e-2

    # 3. End-to-end 2-step smoke for both Muon and Shampoo
    data = rng.integers(0, 64, size=2048, dtype=np.uint8)
    for opt_name, cls in (("muon", MuonMLX), ("shampoo", ShampooMLX)):
        m = tiny_model()
        po = cls(m, **({"eig_freq": 1, "cov_freq": 1} if opt_name == "shampoo" else {}))
        hist = train_dllm(m, data, steps=2, batch_size=4, seq_len=16, lr=1e-3,
                          warmup=1, log_every=1, weight_decay=0.0,
                          optimizer_name=opt_name, precond_opt=po)
        assert len(hist["loss"]) == 2
        assert all(np.isfinite(hist["loss"]))

    # 4. Polar-KFAC (NS5(G^{-1/2} M A^{-1/2})) smoke
    m_pk = tiny_model()
    kfac_p = KFACZetaMLX(m_pk, s=0.5, adaptive=False, eig_freq=1, cov_device="gpu",
                         polar_orth=True)
    hist_p = train_dllm(m_pk, data, steps=2, batch_size=4, seq_len=16, lr=1e-3,
                        warmup=1, log_every=1, weight_decay=0.0,
                        optimizer_name="kfac_zeta", kfac=kfac_p)
    assert len(hist_p["loss"]) == 2
    assert all(np.isfinite(hist_p["loss"]))
