"""Fisher-Schur Sparse Mixture-of-Experts (MoE) in MLX.

Implements a Sparse Top-k MLP MoE decoder-only Transformer with exact per-layer
E x E predictive-KL expert Fisher estimation and two Fisher-geometry routing
mechanisms:
1. Fisher-Coupled Router Decorrelation Loss:
     L_decorr = sum_l sum_{e != e'} C_{l,e,e'}^2 * E_x[p_{l,e}(x) p_{l,e'}(x)]
   where C_{l,e,e'} is the exact predictive-KL Fisher correlation between
   experts e and e'. Pushes functionally redundant experts onto disjoint tokens
   while leaving orthogonal experts free to co-activate.
2. Schur-Uniqueness Routing Bias:
   Updates auxiliary-loss-free selection biases b_{l,e} using each expert's
   irreducible Schur importance s_e = 1 / [(F_KL + eps I)^{-1}]_{ee} rather
   than raw token counts alone.

Includes a 5-arm controlled benchmark (Dense matched-FLOPs, Standard Switch MoE,
Shuffled-Fisher null control, Fisher-Decorr MoE, Fisher-Schur MoE) on real
GPT-2 BPE FineWeb-Edu text.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
import time
from typing import Any

from datasets import load_dataset
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map, tree_unflatten
import numpy as np
import tiktoken


@dataclass(frozen=True)
class MoEConfig:
    vocab_size: int = 50304
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    d_expert: int = 256        # each expert hidden dim; dense matched-FLOPs uses d_ff = top_k * d_expert
    n_experts: int = 8
    top_k: int = 2
    max_len: int = 256
    rope_theta: float = 10000.0
    dense: bool = False        # if True, single dense MLP with d_ff = top_k * d_expert

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads


def init_moe_params(cfg: MoEConfig, seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    base_std = 0.02
    resid_std = base_std / math.sqrt(2.0 * cfg.n_layers)

    def _norm(shape, std):
        return mx.array(rng.normal(0.0, std, size=shape).astype(np.float32))

    blocks = []
    for _ in range(cfg.n_layers):
        blk: dict[str, Any] = {
            "ln1": mx.ones((cfg.d_model,), dtype=mx.float32),
            "ln2": mx.ones((cfg.d_model,), dtype=mx.float32),
            "q": _norm((cfg.d_model, cfg.d_model), base_std),
            "k": _norm((cfg.d_model, cfg.d_model), base_std),
            "v": _norm((cfg.d_model, cfg.d_model), base_std),
            "o": _norm((cfg.d_model, cfg.d_model), resid_std),
            "q_norm": mx.ones((cfg.d_head,), dtype=mx.float32),
            "k_norm": mx.ones((cfg.d_head,), dtype=mx.float32),
        }
        if cfg.dense:
            d_ff = cfg.top_k * cfg.d_expert
            blk["fc1"] = _norm((d_ff, cfg.d_model), base_std)
            blk["fc2"] = _norm((cfg.d_model, d_ff), resid_std)
        else:
            # Batched expert weights: w1 (E, D, d_e), w2 (E, d_e, D), router (D, E)
            blk["router"] = _norm((cfg.d_model, cfg.n_experts), base_std)
            blk["w1"] = _norm((cfg.n_experts, cfg.d_model, cfg.d_expert), base_std)
            blk["w2"] = _norm((cfg.n_experts, cfg.d_expert, cfg.d_model), resid_std)
        blocks.append(blk)

    params = {
        "tok_emb": _norm((cfg.vocab_size, cfg.d_model), base_std),
        "ln_f": mx.ones((cfg.d_model,), dtype=mx.float32),
        "blocks": blocks,
    }
    mx.eval(params)
    return params


def count_params(params: dict[str, Any]) -> int:
    return sum(int(v.size) for _, v in tree_flatten(params))


def forward_moe(
    params: dict[str, Any],
    tokens: mx.array,
    cfg: MoEConfig,
    *,
    router_biases: list[mx.array] | None = None,
    expert_scales: mx.array | None = None,
    return_router_stats: bool = False,
) -> tuple[mx.array, dict[str, Any]]:
    """Forward pass for Dense or Top-k Sparse MoE.

    ``expert_scales``: optional ``(B, L, E)`` or ``(L, E)`` virtual scale multipliers
    evaluated at 1.0 to extract exact per-example expert predictive-KL scores.
    """
    B, T = tokens.shape
    dtype = mx.bfloat16
    scale = 1.0 / math.sqrt(cfg.d_head)
    n_h, d_h = cfg.n_heads, cfg.d_head

    tok_emb = params["tok_emb"].astype(dtype)
    x = tok_emb[tokens]

    aux_loss = mx.array(0.0, dtype=mx.float32)
    router_probs_list: list[mx.array] = []
    token_fracs_list: list[mx.array] = []

    for l, blk in enumerate(params["blocks"]):
        h1 = mx.fast.rms_norm(x, blk["ln1"].astype(dtype), 1e-6)
        q = (h1 @ blk["q"].astype(dtype).T).reshape(B, T, n_h, d_h)
        k = (h1 @ blk["k"].astype(dtype).T).reshape(B, T, n_h, d_h)
        v = (h1 @ blk["v"].astype(dtype).T).reshape(B, T, n_h, d_h)
        q = mx.fast.rms_norm(q, blk["q_norm"].astype(dtype), 1e-6)
        k = mx.fast.rms_norm(k, blk["k_norm"].astype(dtype), 1e-6)
        q = mx.fast.rope(
            q.transpose(0, 2, 1, 3), dims=d_h, traditional=True, base=cfg.rope_theta, scale=1.0, offset=0
        )
        k = mx.fast.rope(
            k.transpose(0, 2, 1, 3), dims=d_h, traditional=True, base=cfg.rope_theta, scale=1.0, offset=0
        )
        v = v.transpose(0, 2, 1, 3)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
        merged = attn.transpose(0, 2, 1, 3).reshape(B, T, cfg.d_model)
        x = x + (merged @ blk["o"].astype(dtype).T)

        h2 = mx.fast.rms_norm(x, blk["ln2"].astype(dtype), 1e-6)

        if cfg.dense:
            mlp_h = nn.gelu_approx(h2 @ blk["fc1"].astype(dtype).T)
            x = x + (mlp_h @ blk["fc2"].astype(dtype).T)
            continue

        # Sparse Top-k MoE MLP
        E = cfg.n_experts
        K = cfg.top_k
        h2_f32 = h2.astype(mx.float32)
        logits_r = h2_f32 @ blk["router"]  # (B, T, E)
        probs_r = mx.softmax(logits_r, axis=-1)  # (B, T, E)

        # Selection scores may include auxiliary-loss-free bias b_e (never changes gate weights).
        sel_scores = logits_r if router_biases is None else (logits_r + router_biases[l][None, None, :])
        # Top-k indices via argpartition (non-differentiable index selection)
        top_idx = mx.stop_gradient(mx.argpartition(-sel_scores, kth=K - 1, axis=-1)[..., :K])  # (B, T, K)
        top_p = mx.take_along_axis(probs_r, top_idx, axis=-1)  # (B, T, K)
        top_w = top_p / mx.maximum(mx.sum(top_p, axis=-1, keepdims=True), 1e-9)  # (B, T, K)

        # Build sparse mask (B, T, E) of top-k routing weights for exact vectorization on MLX.
        # (At E=8, d_expert=256 this is clean, differentiable, and supports exact expert_scales!)
        one_hot = mx.zeros((B, T, E), dtype=mx.float32)
        for ki in range(K):
            idx_k = top_idx[..., ki : ki + 1]  # (B, T, 1)
            mask_k = (mx.arange(E, dtype=mx.int32)[None, None, :] == idx_k).astype(mx.float32)
            one_hot = one_hot + mask_k * top_w[..., ki : ki + 1]
        gate_w = one_hot  # (B, T, E), exact top-k sparse weights

        # Standard Switch load-balancing loss: E * sum_e (f_e * mean_p_e)
        active_mask = (gate_w > 0.0).astype(mx.float32)
        f_e = mx.mean(active_mask, axis=(0, 1)) * (1.0 / K)  # sums to 1 across E
        p_e = mx.mean(probs_r, axis=(0, 1))                  # sums to 1 across E
        aux_loss = aux_loss + (float(E) * mx.sum(f_e * p_e))

        if return_router_stats:
            router_probs_list.append(probs_r)
            token_fracs_list.append(f_e)

        # Compute experts in bf16: h2 (B, T, D) -> (E, B*T, D) @ w1 (E, D, d_e)
        N = B * T
        h_flat = h2.reshape(N, cfg.d_model)  # (N, D)
        # Batched matmul across E experts: einsum("nd,edh->enh") via broadcast
        w1 = blk["w1"].astype(dtype)  # (E, D, d_e)
        w2 = blk["w2"].astype(dtype)  # (E, d_e, D)
        exp_h = nn.gelu_approx(mx.matmul(h_flat[None, :, :], w1))  # (E, N, d_e)
        exp_out = mx.matmul(exp_h, w2).reshape(E, B, T, cfg.d_model).transpose(1, 2, 0, 3)  # (B, T, E, D)

        eff_w = gate_w  # (B, T, E)
        if expert_scales is not None:
            if expert_scales.ndim == 2:
                eff_w = eff_w * expert_scales[l][None, None, :]
            else:
                eff_w = eff_w * expert_scales[:, l, :][:, None, :]

        moe_y = mx.sum(exp_out * eff_w.astype(dtype)[..., None], axis=2)  # (B, T, D)
        x = x + moe_y

    h_f = mx.fast.rms_norm(x, params["ln_f"].astype(dtype), 1e-6)
    logits = (h_f @ tok_emb.T).astype(mx.float32)
    aux: dict[str, Any] = {
        "aux_loss": aux_loss / max(cfg.n_layers, 1),
        "router_probs": router_probs_list,
        "token_fracs": token_fracs_list,
    }
    return logits, aux


def compute_expert_fisher_kl(
    params: dict[str, Any],
    cfg: MoEConfig,
    x_cal: mx.array,
    *,
    router_biases: list[mx.array] | None = None,
    mc_samples: int = 2,
    batch_size: int = 8,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-layer E x E predictive-KL expert Fisher F_KL, KL-correlation C, and Schur importance s.

    Returns:
      F_all: (L, E, E) predictive-KL expert Fisher matrices
      C_all: (L, E, E) squared off-diagonal KL correlation matrices (diag = 0)
      S_all: (L, E) normalized irreducible Schur uniqueness scores per layer
    """
    L, E = cfg.n_layers, cfg.n_experts

    def _sum_per_example_loss(alpha: mx.array, xb: mx.array, yb: mx.array) -> mx.array:
        logits, _ = forward_moe(params, xb, cfg, router_biases=router_biases, expert_scales=alpha)
        per_tok = nn.losses.cross_entropy(logits, yb, reduction="none")
        return mx.sum(mx.mean(per_tok, axis=1))

    grad_alpha = mx.grad(_sum_per_example_loss, argnums=0)
    mx.random.seed(seed)

    F_all = np.zeros((L, E, E), dtype=np.float64)
    n_draws = 0

    for start in range(0, x_cal.shape[0], batch_size):
        xb = x_cal[start : start + batch_size]
        B, T = xb.shape
        logits, _ = forward_moe(params, xb, cfg, router_biases=router_biases)
        mx.eval(logits)
        flat_logits = logits.reshape(B * T, -1)
        alpha1 = mx.ones((B, L, E), dtype=mx.float32)
        for _ in range(mc_samples):
            yb = mx.random.categorical(flat_logits, axis=-1).reshape(B, T)
            u = grad_alpha(alpha1, xb, yb)  # (B, L, E)
            mx.eval(u)
            u_np = np.asarray(u, dtype=np.float64)  # (B, L, E)
            with np.errstate(all="ignore"):
                for l in range(L):
                    ul = u_np[:, l, :]  # (B, E)
                    F_all[l] += ul.T @ ul
            n_draws += B

    F_all /= max(n_draws, 1)
    C_all = np.zeros((L, E, E), dtype=np.float32)
    S_all = np.zeros((L, E), dtype=np.float32)

    for l in range(L):
        Fl = 0.5 * (F_all[l] + F_all[l].T)
        diag = np.maximum(np.diag(Fl), 0.0)
        denom = np.sqrt(np.outer(diag, diag)) + 1e-12
        corr = Fl / denom
        c2 = np.clip(corr * corr, 0.0, 1.0)
        np.fill_diagonal(c2, 0.0)
        C_all[l] = c2.astype(np.float32)

        avg_d = float(diag.mean())
        eps = max(0.05 * avg_d, 1e-8)
        Fd = Fl + eps * np.eye(E)
        inv_diag = np.maximum(np.diag(np.linalg.inv(Fd)), 1e-12)
        schur = 1.0 / inv_diag
        # Zero out truly dead experts (zero diagonal Fisher)
        schur = np.where(diag > 1e-12, schur, 0.0)
        s_sum = float(schur.sum())
        S_all[l] = (schur / s_sum if s_sum > 0 else np.ones(E) / E).astype(np.float32)

    return F_all, C_all, S_all


def fisher_metrics_summary(F_all: np.ndarray, S_all: np.ndarray) -> dict[str, float]:
    L, E, _ = F_all.shape
    off_ratios = []
    eff_experts = []
    for l in range(L):
        Fl = F_all[l]
        d2 = np.diag(Fl) ** 2
        off_ratios.append(float(1.0 - d2.sum() / max((Fl**2).sum(), 1e-12)))
        s = np.clip(S_all[l].astype(np.float64), 1e-12, 1.0)
        s /= s.sum()
        eff_experts.append(float(math.exp(-np.sum(s * np.log(s)))))
    return {
        "offdiag_ratio": float(np.mean(off_ratios)),
        "eff_unique_experts": float(np.mean(eff_experts)),
    }


def load_fineweb_tokens(n_train_tokens: int = 8_000_000, n_val_tokens: int = 200_000) -> tuple[np.ndarray, np.ndarray]:
    """Stream and cache a compact FineWeb-Edu GPT-2 BPE uint16 slice locally for fast M5 MoE experiments."""
    cache_dir = os.path.expanduser("~/.cache/zgng/fineweb_moe_bpe")
    os.makedirs(cache_dir, exist_ok=True)
    tr_path = os.path.join(cache_dir, f"train_{n_train_tokens}.bin")
    va_path = os.path.join(cache_dir, f"val_{n_val_tokens}.bin")
    if os.path.exists(tr_path) and os.path.exists(va_path):
        return np.fromfile(tr_path, dtype=np.uint16), np.fromfile(va_path, dtype=np.uint16)

    enc = tiktoken.get_encoding("gpt2")
    fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    val_buf: list[int] = []
    tr_buf: list[int] = []
    eot = 50256
    for row in fw:
        ids = enc.encode_ordinary(row["text"])
        ids.append(eot)
        if len(val_buf) < n_val_tokens:
            val_buf.extend(ids)
        else:
            tr_buf.extend(ids)
            if len(tr_buf) >= n_train_tokens:
                break
    va_arr = np.asarray(val_buf[:n_val_tokens], dtype=np.uint16)
    tr_arr = np.asarray(tr_buf[:n_train_tokens], dtype=np.uint16)
    va_arr.tofile(va_path)
    tr_arr.tofile(tr_path)
    return tr_arr, va_arr


def train_arm(
    arm: str,
    train_toks: np.ndarray,
    val_toks: np.ndarray,
    *,
    steps: int = 800,
    batch_size: int = 16,
    seq_len: int = 256,
    lr: float = 1.5e-3,
    warmup: int = 60,
    weight_decay: float = 0.1,
    aux_coef: float = 0.01,
    decorr_coef: float = 0.05,
    fisher_freq: int = 25,
    bias_step: float = 0.02,
    eval_every: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Train one controlled arm on FineWeb-Edu BPE tokens."""
    is_dense = arm == "dense"
    cfg = MoEConfig(seq_len=seq_len, max_len=seq_len, dense=is_dense) if False else MoEConfig(
        max_len=seq_len, dense=is_dense
    )
    params = init_moe_params(cfg, seed=seed)
    adam_m = tree_map(lambda p: mx.zeros_like(p), params)
    adam_v = tree_map(lambda p: mx.zeros_like(p), params)
    mx.eval(adam_m, adam_v)

    use_fisher_decorr = arm in ("moe_fisher_decorr", "moe_fisher_schur", "moe_schur_noaux", "moe_shuffled_null")
    use_shuffled_c = arm == "moe_shuffled_null"
    use_schur_bias = arm in ("moe_fisher_schur", "moe_schur_noaux")
    eff_aux_coef = 0.0 if arm == "moe_schur_noaux" else aux_coef

    router_biases: list[mx.array] | None = (
        [mx.zeros((cfg.n_experts,), dtype=mx.float32) for _ in range(cfg.n_layers)]
        if use_schur_bias
        else None
    )
    c_weights: list[mx.array] = [mx.zeros((cfg.n_experts, cfg.n_experts), dtype=mx.float32) for _ in range(cfg.n_layers)]

    rng = np.random.default_rng(seed + 100)
    cal_rng = np.random.default_rng(seed + 999)

    def sample_batch(arr: np.ndarray, r: np.random.Generator, bs: int) -> tuple[mx.array, mx.array]:
        starts = r.integers(0, len(arr) - seq_len - 1, size=bs)
        x = np.stack([arr[s : s + seq_len] for s in starts]).astype(np.int32)
        y = np.stack([arr[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int32)
        return mx.array(x), mx.array(y)

    # Fixed validation batches (32 batches = 131k held-out tokens)
    val_rng = np.random.default_rng(12345)
    val_batches = [sample_batch(val_toks, val_rng, batch_size) for _ in range(24)]

    # Fixed calibration set for expert Fisher monitoring (32 sequences = 64 MC draws >> 8 experts)
    x_cal, _ = sample_batch(train_toks, cal_rng, 32)
    mx.eval(x_cal)

    def _loss_fn(p, xb, yb, c_mats, r_biases):
        logits, aux = forward_moe(p, xb, cfg, router_biases=r_biases, return_router_stats=use_fisher_decorr)
        ce = nn.losses.cross_entropy(logits, yb, reduction="mean")
        total = ce
        if not cfg.dense and eff_aux_coef > 0.0:
            total = total + eff_aux_coef * aux["aux_loss"]
        if use_fisher_decorr and not cfg.dense:
            decorr = mx.array(0.0, dtype=mx.float32)
            for l, pr in enumerate(aux["router_probs"]):
                # pr: (B, T, E) -> co-routing matrix M_{e,e'} = E_x[p_e(x) p_{e'}(x)]
                pf = pr.reshape(-1, cfg.n_experts)
                co = (pf.T @ pf) / float(pf.shape[0])  # (E, E)
                decorr = decorr + mx.sum(c_mats[l] * co)
            total = total + decorr_coef * (decorr / cfg.n_layers)
        return total

    loss_and_grad = mx.value_and_grad(_loss_fn)

    def eval_val(p) -> float:
        losses = []
        for xb, yb in val_batches:
            logits, _ = forward_moe(p, xb, cfg, router_biases=router_biases)
            lv = nn.losses.cross_entropy(logits, yb, reduction="mean")
            mx.eval(lv)
            losses.append(float(lv.item()))
        return float(np.mean(losses))

    b1, b2, eps = 0.9, 0.95, 1e-8
    t0 = time.perf_counter()
    last_f_stats: dict[str, float] = {}
    eval_curve: list[tuple[int, float]] = []

    print(f"\n[{arm}] params={count_params(params)/1e6:.2f}M (dense={cfg.dense})", flush=True)

    for step in range(1, steps + 1):
        if warmup > 0 and step <= warmup:
            cur_lr = lr * step / warmup
        else:
            prog = min(max((step - warmup) / max(steps - warmup, 1), 0.0), 1.0)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        # Periodically update E x E predictive-KL expert Fisher
        if not cfg.dense and (step == 15 or (step > 15 and step % fisher_freq == 0)):
            F_all, C_all, S_all = compute_expert_fisher_kl(
                params, cfg, x_cal, router_biases=router_biases, mc_samples=2, batch_size=8, seed=seed + step
            )
            last_f_stats = fisher_metrics_summary(F_all, S_all)
            if use_fisher_decorr:
                new_c = []
                for l in range(cfg.n_layers):
                    cl = C_all[l].copy()
                    if use_shuffled_c:
                        # Null control: keep identical off-diagonal value distribution, randomize pairs!
                        mask = ~np.eye(cfg.n_experts, dtype=bool)
                        vals = cl[mask].copy()
                        rng.shuffle(vals)
                        cl_shuf = np.zeros_like(cl)
                        cl_shuf[mask] = vals
                        cl = 0.5 * (cl_shuf + cl_shuf.T)
                    new_c.append(mx.array(cl, dtype=mx.float32))
                c_weights = new_c
            if use_schur_bias and router_biases is not None:
                target = 1.0 / cfg.n_experts
                new_b = []
                for l in range(cfg.n_layers):
                    # Boost experts with below-average Schur uniqueness, dampen over-dominant ones.
                    delta = np.sign(target - S_all[l]) * bias_step
                    b_new = mx.clip(router_biases[l] + mx.array(delta, dtype=mx.float32), -1.0, 1.0)
                    new_b.append(b_new)
                router_biases = new_b
                mx.eval(router_biases)

        xb, yb = sample_batch(train_toks, rng, batch_size)
        lv, gr = loss_and_grad(params, xb, yb, c_weights, router_biases)
        mx.eval(lv, gr)

        flat_g = [g for _, g in tree_flatten(gr)]
        gnorm = mx.sqrt(sum(mx.sum(g * g) for g in flat_g))
        scale = mx.minimum(mx.array(1.0, dtype=mx.float32), mx.array(1.0, dtype=mx.float32) / (gnorm + 1e-6))

        bc1 = 1.0 - b1**step
        bc2 = 1.0 - b2**step
        flat_p = tree_flatten(params)
        flat_m = tree_flatten(adam_m)
        flat_v = tree_flatten(adam_v)
        flat_gc = tree_flatten(gr)

        new_p, new_m, new_v = [], [], []
        for (k, p), (_, m), (_, v), (_, g) in zip(flat_p, flat_m, flat_v, flat_gc):
            gc = g * scale
            mn = b1 * m + (1.0 - b1) * gc
            vn = b2 * v + (1.0 - b2) * (gc * gc)
            upd = (mn / bc1) / (mx.sqrt(vn / bc2) + eps)
            if p.ndim >= 2 and weight_decay > 0.0:
                pn = p * (1.0 - cur_lr * weight_decay) - cur_lr * upd
            else:
                pn = p - cur_lr * upd
            new_p.append((k, pn))
            new_m.append((k, mn))
            new_v.append((k, vn))
        params = tree_unflatten(new_p)
        adam_m = tree_unflatten(new_m)
        adam_v = tree_unflatten(new_v)
        mx.eval(params, adam_m, adam_v)

        if step % eval_every == 0 or step == steps:
            vl = eval_val(params)
            eval_curve.append((step, vl))
            extra = ""
            if not cfg.dense:
                F_ev, _, S_ev = compute_expert_fisher_kl(
                    params, cfg, x_cal, router_biases=router_biases, mc_samples=2, batch_size=8, seed=999
                )
                last_f_stats = fisher_metrics_summary(F_ev, S_ev)
                extra = (
                    f"  offdiag={last_f_stats['offdiag_ratio']:.3f}  "
                    f"uniq_exp={last_f_stats['eff_unique_experts']:.2f}/{cfg.n_experts}"
                )
            print(
                f"  step {step:4d}/{steps}  val_loss={vl:.4f} (ppl {math.exp(min(vl,20)):6.2f})  "
                f"{time.perf_counter()-t0:5.1f}s{extra}",
                flush=True,
            )

    dt = time.perf_counter() - t0
    return {
        "arm": arm,
        "params": count_params(params),
        "final_val_loss": eval_curve[-1][1],
        "final_ppl": math.exp(min(eval_curve[-1][1], 20.0)),
        "eval_curve": eval_curve,
        "sec": dt,
        **last_f_stats,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="5-arm controlled Fisher-Schur Sparse MoE benchmark")
    ap.add_argument(
        "--arms",
        default="dense,moe_std,moe_shuffled_null,moe_fisher_decorr,moe_fisher_schur",
    )
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seq_len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--decorr_coef", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", default="results/fisher_moe_bench.json")
    args = ap.parse_args()

    mx.set_cache_limit(2 * 1024**3)
    print("Loading FineWeb-Edu BPE slice...", flush=True)
    tr, va = load_fineweb_tokens()
    print(f"Loaded {len(tr)/1e6:.1f}M train / {len(va)/1e3:.0f}k val BPE tokens.", flush=True)

    results = []
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        res = train_arm(
            arm,
            tr,
            va,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            lr=args.lr,
            decorr_coef=args.decorr_coef,
            seed=args.seed,
        )
        results.append(res)

    print("\n=== SUMMARY (Fisher-Schur MoE Controlled Benchmark) ===")
    print(f"{'Arm':20s} | {'Params':>7s} | {'Val Loss':>8s} | {'PPL':>7s} | {'OffDiag':>7s} | {'UniqExp':>7s} | {'Time':>6s}")
    print("-" * 80)
    for r in results:
        od = f"{r['offdiag_ratio']:.3f}" if "offdiag_ratio" in r else "   -   "
        ue = f"{r['eff_unique_experts']:.2f}/8" if "eff_unique_experts" in r else "   -   "
        print(
            f"{r['arm']:20s} | {r['params']/1e6:6.2f}M | {r['final_val_loss']:8.4f} | "
            f"{r['final_ppl']:7.2f} | {od:>7s} | {ue:>7s} | {r['sec']:5.1f}s"
        )

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
