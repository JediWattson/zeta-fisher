"""Joint cross-layer predictive-KL head Fisher + iterative Schur (OBS) pruning, MLX edition.

Port of src/zgng/fsz_transformer/schur_pruning.py. The hook-based score capture
is replaced by exact per-example gradients w.r.t. the (n_layers, n_heads)
head-scale array via ``mx.vmap(mx.grad(...))``.

Key identities preserved from the torch version:
- predictive MC Fisher: targets y' ~ p_theta(.|x) sampled from the model, then
  F = E_b[ u_b u_b^T ] with u_b the per-example score w.r.t. head scales.
- relative multiplicative coordinates beta for iterative re-estimation around
  partially pruned scales.
- greedy OBS/Schur step: cost(j) = beta_j^2 / (2 [F_SS^-1]_jj) with closed-form
  compensation delta = -beta_j F_SS^-1[:,j] / [F_SS^-1]_jj.
"""

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .model import per_example_loss_fn


def _sample_predictive_targets(model, x, head_scales):
    """One ancestral target draw y' ~ p_theta(.|x) per position."""
    logits = model(x, head_scales=head_scales)
    B, T, V = logits.shape
    flat = logits.reshape(B * T, V)
    draws = mx.random.categorical(flat, axis=-1)  # (B*T,)
    return draws.reshape(B, T)


def compute_joint_head_fisher(model, x_cal, *, base_scales=None, mc_samples=4,
                              batch_size=32, empirical_targets=None):
    """Joint (L*H, L*H) predictive-KL (or empirical) head Fisher.

    ``base_scales``: current (L,H) scales; Fisher is measured in relative
    coordinates beta, i.e. effective scale = base_scales * beta, beta=1.
    ``empirical_targets``: optional true targets (B,T) matching x_cal; if given
    and mc_samples is None -> empirical Fisher.
    """
    L, H = model.n_layers, model.n_heads
    total = L * H
    if base_scales is None:
        base_scales = model.default_head_scales()
    F = np.zeros((total, total), dtype=np.float64)
    n_draws_total = 0

    def beta_loss(beta, tokens, targets):
        eff = base_scales * beta
        return per_example_loss_fn(model, eff)(tokens, targets)

    grad_beta = mx.vmap(mx.grad(beta_loss), in_axes=(None, 0, 0))
    beta1 = mx.ones((L, H))

    n = x_cal.shape[0]
    for start in range(0, n, batch_size):
        xb = x_cal[start:start + batch_size]
        B = xb.shape[0]
        draws = []
        if empirical_targets is not None:
            draws = [mx.array(empirical_targets[start:start + batch_size])]
        else:
            for _ in range(mc_samples):
                draws.append(_sample_predictive_targets(model, xb, base_scales))
        for yb in draws:
            u = grad_beta(beta1, xb, yb)  # (B, L, H)
            mx.eval(u)
            ub = np.array(u, dtype=np.float64).reshape(B, total)
            F += ub.T @ ub
            n_draws_total += B
    F /= max(n_draws_total, 1)
    return 0.5 * (F + F.T)


def greedy_schur_pruning(F, num_prune, *, rel_damping=0.02, compensate=True,
                         max_scale=2.5):
    """One-shot OBS/Schur pruning. Returns (scales (M,), pruned_order)."""
    F = np.asarray(F, dtype=np.float64)
    m = F.shape[0]
    if num_prune == 0:
        return np.ones(m), []
    if num_prune >= m:
        return np.zeros(m), list(range(m))
    Fd = 0.5 * (F + F.T)
    eps = max(rel_damping * float(np.diag(Fd).mean()), 1e-8)
    Fd = Fd + eps * np.eye(m)
    active = list(range(m))
    scales = np.ones(m)
    order = []
    for _ in range(num_prune):
        sub = Fd[np.ix_(active, active)]
        sub_inv = np.linalg.inv(sub)
        inv_diag = np.maximum(np.diag(sub_inv), 1e-12)
        cur = scales[active]
        costs = 0.5 * cur ** 2 / inv_diag
        best = int(np.argmin(costs))
        victim = active[best]
        order.append(victim)
        if compensate and len(active) > 1:
            delta = -cur[best] * (sub_inv[:, best] / inv_diag[best])
            scales[active] = np.clip(cur + delta, 0.0, max_scale)
        scales[victim] = 0.0
        active.pop(best)
    return scales, order


def iterative_schur_pruning(model, x_cal, num_prune, *, refresh_every=2,
                            rel_damping=0.02, compensate=True, max_scale=2.5,
                            mc_samples=4, batch_size=32):
    """Iteratively re-estimate F_KL in relative beta coords at current scales."""
    L, H = model.n_layers, model.n_heads
    m = L * H
    scales = np.ones(m)
    active = list(range(m))
    order = []
    while len(order) < num_prune:
        cur = mx.array(scales.reshape(L, H).astype(np.float32))
        Fb = compute_joint_head_fisher(model, x_cal, base_scales=cur,
                                       mc_samples=mc_samples, batch_size=batch_size)
        chunk = min(max(1, refresh_every), num_prune - len(order))
        idx = np.array(active)
        avg = float(np.diag(Fb[np.ix_(idx, idx)]).mean()) if len(idx) else 0.0
        eps = max(rel_damping * avg, 1e-8)
        Fd = Fb + eps * np.eye(m)
        beta = np.ones(m)
        for _ in range(chunk):
            sub = Fd[np.ix_(active, active)]
            sub_inv = np.linalg.inv(sub)
            inv_diag = np.maximum(np.diag(sub_inv), 1e-12)
            cur_b = beta[active]
            costs = 0.5 * cur_b ** 2 / inv_diag
            best = int(np.argmin(costs))
            victim = active[best]
            order.append(victim)
            if compensate and len(active) > 1:
                delta = -cur_b[best] * (sub_inv[:, best] / inv_diag[best])
                beta[active] = np.clip(cur_b + delta, 0.0, max_scale)
            beta[victim] = 0.0
            active.pop(best)
        scales = np.clip(scales * beta, 0.0, max_scale)
        for p in order:
            scales[p] = 0.0
    return scales, order


def evaluate_lm(model, batches, scales=None):
    """Mean CE loss / perplexity over pre-made batches. ``batches`` yields (x,y)."""
    from .model import cross_entropy_loss
    L, H = model.n_layers, model.n_heads
    if scales is not None:
        scales = mx.array(np.asarray(scales, dtype=np.float32).reshape(L, H))
    tot, cnt = 0.0, 0
    for xb, yb in batches:
        loss = cross_entropy_loss(model(xb, head_scales=scales), yb)
        mx.eval(loss)
        tot += float(loss) * xb.shape[0]
        cnt += xb.shape[0]
    loss = tot / max(cnt, 1)
    return {"loss": loss, "ppl": float(np.exp(min(loss, 20.0)))}


def kl_offdiag_ratio(F):
    d2 = np.diag(F) ** 2
    return float(1.0 - d2.sum() / max((np.asarray(F) ** 2).sum(), 1e-12))
