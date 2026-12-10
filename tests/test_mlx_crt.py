"""Tests for CRT prime-modulus anti-collision memory bank and CRTCausalLM."""

import math

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
import mlx.nn as nn
import mlx.utils

from zgng.mlx_fsz.crt import (
    CRTCausalLM,
    CRTMemoryBank,
    are_pairwise_coprime,
    build_lm_arm,
    compute_ngram_bank_indices,
    crt_lcm,
    empirical_collision_stats,
    eval_int8_quant_degradation,
    next_prime,
    weight_rank_summary,
)
from zgng.mlx_fsz.kfac import KFACZetaMLX
from zgng.mlx_fsz.model import cross_entropy_loss


def test_exact_modular_ngram_indices_match_arbitrary_precision():
    vocab_size = 4096
    moduli = (127, 131, 137, 149, 128, 144)
    ngram = 3
    base = next_prime(max(vocab_size + 1, max(moduli)) + 1)

    rng = np.random.default_rng(42)
    toks_np = rng.integers(0, vocab_size, size=(3, 19), dtype=np.int32)
    toks_mx = mx.array(toks_np)

    idxs = compute_ngram_bank_indices(toks_mx, moduli, ngram=ngram, base=base, address_mode="crt")
    mx.eval(*idxs)

    for r, m in enumerate(moduli):
        got = np.asarray(idxs[r])
        for b in range(toks_np.shape[0]):
            for t in range(toks_np.shape[1]):
                key = 0
                pow_b = 1
                for j in range(ngram):
                    v = int(toks_np[b, t - j]) + 1 if t - j >= 0 else 0
                    key += v * pow_b
                    pow_b *= base
                assert int(got[b, t]) == key % m


def test_crt_collision_theorem_prime_vs_composite():
    # Generate 2,000 unique 3-grams over vocab=64
    rng = np.random.default_rng(7)
    vocab = 64
    seq = rng.integers(0, vocab, size=4096, dtype=np.int32)

    st_prime = empirical_collision_stats(seq, (13, 17, 19), vocab_size=vocab, ngram=3, address_mode="crt")
    st_comp = empirical_collision_stats(seq, (12, 18, 19), vocab_size=vocab, ngram=3, address_mode="crt")
    st_same = empirical_collision_stats(seq, (16, 16, 17), vocab_size=vocab, ngram=3, address_mode="crt")

    assert are_pairwise_coprime((13, 17, 19))
    assert not are_pairwise_coprime((12, 18, 19))
    assert st_prime["lcm_capacity"] == 13 * 17 * 19
    assert st_comp["lcm_capacity"] == math.lcm(12, 18, 19)
    assert st_same["lcm_capacity"] == math.lcm(16, 16, 17)
    # Prime moduli have far fewer full-tuple collisions than composite same-budget moduli
    assert st_prime["full_key_collision_frac"] < st_comp["full_key_collision_frac"]
    assert st_comp["full_key_collision_frac"] < st_same["full_key_collision_frac"]


def test_crt_causal_lm_strictly_causal():
    mx.random.seed(0)
    model = CRTCausalLM(
        vocab_size=64, d_model=32, n_heads=4, n_layers=2, d_ff=64, max_len=32,
        crt_moduli=(13, 17, 19, 23), crt_ngram=3, crt_d_sub=8, crt_inject_after=0,
    )
    rng = np.random.default_rng(1)
    x = rng.integers(0, 64, size=(2, 16), dtype=np.int32)
    x_mod = x.copy()
    x_mod[:, -1] = (x_mod[:, -1] + 7) % 64

    la = model(mx.array(x))
    lb = model(mx.array(x_mod))
    mx.eval(la, lb)
    assert float(mx.abs(la[:, :-1] - lb[:, :-1]).max()) < 1e-5
    assert float(mx.abs(la[:, -1] - lb[:, -1]).max()) > 0.0


def test_lm_arms_parameter_matched():
    arms = ("dense", "crt_prime", "crt_composite", "crt_same_mod", "crt_single", "random_hash")
    counts = {}
    for arm in arms:
        m = build_lm_arm(
            arm, vocab_size=256, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_len=64,
            moduli_prime=(61, 67, 71, 73),
            moduli_comp=(64, 64, 72, 72),
            moduli_same=(68, 68, 68, 68),
            seed=0,
        )
        counts[arm] = m.count_params()
    # All 5 CRT/hash variants must match down to the exact single parameter
    assert counts["crt_prime"] == counts["crt_composite"]
    assert counts["crt_prime"] == counts["crt_same_mod"]
    assert counts["crt_prime"] == counts["crt_single"]
    assert counts["crt_prime"] == counts["random_hash"]
    # Dense baseline matched within 1%
    rel_diff = abs(counts["dense"] - counts["crt_prime"]) / counts["crt_prime"]
    assert rel_diff < 0.01


def test_crt_lm_kfac_compatible_and_grads_flow():
    mx.random.seed(0)
    model = CRTCausalLM(
        vocab_size=64, d_model=32, n_heads=4, n_layers=2, d_ff=64, max_len=32,
        crt_moduli=(13, 17, 19, 23), crt_ngram=3, crt_d_sub=8, crt_inject_after=0,
    )
    kfac = KFACZetaMLX(
        model, s=0.5, damping=0.05, damping_mode="relative",
        cov_freq=1, eig_freq=2, cov_device="gpu", inv_mode="auto",
    )
    rng = np.random.default_rng(3)
    xb = mx.array(rng.integers(0, 64, size=(4, 16), dtype=np.int32))
    yb = mx.array(rng.integers(0, 64, size=(4, 16), dtype=np.int32))

    cap = {}

    def loss_fn(m, x, y):
        cap.clear()
        return cross_entropy_loss(m(x, cap=cap), y)

    loss, grads = nn.value_and_grad(model, loss_fn)(model, xb, yb)
    mx.eval(loss, grads)

    # Gradients flow into CRT tables and fusion layers
    flat_g = dict(mlx.utils.tree_flatten(grads))
    for r in range(4):
        g_tbl = flat_g[f"crt.tables.{r}.weight"]
        assert float(mx.abs(g_tbl).sum()) > 0.0

    kfac.process_step(cap, step=1)
    dirs = kfac.precondition(model, grads, lr=1e-3, step=1)
    mx.eval(dirs)
    for _, d in mlx.utils.tree_flatten(dirs):
        assert bool(mx.all(mx.isfinite(d)))


def test_diagnostics_weight_rank_and_int8_quant():
    mx.random.seed(0)
    model = CRTCausalLM(
        vocab_size=64, d_model=32, n_heads=4, n_layers=2, d_ff=64, max_len=32,
        crt_moduli=(13, 17, 19, 23), crt_ngram=3, crt_d_sub=8, crt_inject_after=0,
    )
    rk = weight_rank_summary(model)
    assert 0.0 < rk["block_weight_rank_frac"] <= 1.0
    rng = np.random.default_rng(9)
    data = rng.integers(0, 64, size=512, dtype=np.int32)
    dq = eval_int8_quant_degradation(model, data, batch_size=4, seq_len=16, max_batches=2)
    assert math.isfinite(dq)


def test_crt_lm_kfac_polar_and_muon_steps():
    from zgng.mlx_fsz.optimizers import MuonMLX
    from zgng.mlx_fsz.train import apply_directions, kfac_step_update

    rng = np.random.default_rng(11)
    xb = mx.array(rng.integers(0, 64, size=(4, 16), dtype=np.int32))
    yb = mx.array(rng.integers(0, 64, size=(4, 16), dtype=np.int32))

    # 1. Polar-KFAC on CRTCausalLM (tracks blocks + crt.fuse1/fuse2/gate + head)
    mx.random.seed(0)
    m_pk = CRTCausalLM(
        vocab_size=64, d_model=32, n_heads=4, n_layers=2, d_ff=64, max_len=32,
        crt_moduli=(13, 17, 19, 23), crt_ngram=3, crt_d_sub=8, crt_inject_after=0,
    )
    kfac = KFACZetaMLX(
        m_pk, s=0.5, adaptive=False, damping=0.05, damping_mode="relative",
        cov_freq=1, eig_freq=1, cov_device="gpu", inv_mode="auto", polar_orth=True,
    )
    cap = {}
    lag = nn.value_and_grad(m_pk, lambda m, x, y: (cap.clear(), cross_entropy_loss(m(x, cap=cap), y))[1])
    for step in (1, 2):
        loss, grads = lag(m_pk, xb, yb)
        kfac_step_update(m_pk, kfac, loss, grads, cap, step, 2e-3, 0.05)
        assert math.isfinite(float(loss))
    assert "crt.fuse1.weight" in kfac.polar_buf
    assert "crt.tables.0.weight" in kfac.adam_m

    # 2. Muon on CRTCausalLM
    mx.random.seed(0)
    m_mu = CRTCausalLM(
        vocab_size=64, d_model=32, n_heads=4, n_layers=2, d_ff=64, max_len=32,
        crt_moduli=(13, 17, 19, 23), crt_ngram=3, crt_d_sub=8, crt_inject_after=0,
    )
    muon = MuonMLX(m_mu)
    lag_m = nn.value_and_grad(m_mu, lambda m, x, y: cross_entropy_loss(m(x), y))
    for step in (1, 2):
        loss, grads = lag_m(m_mu, xb, yb)
        dirs = muon.precondition(m_mu, grads, 2e-3, step)
        apply_directions(m_mu, dirs, 2e-3, 0.05)
        mx.eval(loss, m_mu.parameters(), *muon.state_arrays())
        assert math.isfinite(float(loss))
