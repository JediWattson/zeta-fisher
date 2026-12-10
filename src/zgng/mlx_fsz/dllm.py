"""Byte-level masked-diffusion language model (dLLM) testbed for MLX K-FAC.

The model follows the masked-diffusion LM design used by MDLM/LLaDA-style systems:
tokens are independently replaced by an absorbing ``[MASK]`` token with probability
``t``, and a bidirectional transformer predicts clean tokens at masked positions.
For the linear masking schedule, the simplified ELBO weighting is ``1/t`` on
masked-position cross-entropy.  We use byte-level WikiText-2 so the vocabulary head
(256 bytes) remains small enough for full K-FAC covariance tracking.
"""

import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils
import numpy as np

from .diffusion import timestep_embedding
from .kfac import param_path
from .model import FSZAttention, MLP, _linear
from .train import _AdamW2D, apply_directions, kfac_step_update, make_lr_schedule


class SwiGLUMLP(nn.Module):
    """Gated multiplicative MLP (silu(gate) * up -> down) with K-FAC capture."""

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff)
        self.up_proj = nn.Linear(d_model, d_ff)
        self.down_proj = nn.Linear(d_ff, d_model)

    def __call__(self, x, cap=None, inj=None, prefix=""):
        g = _linear(self.gate_proj, x, prefix + ".gate", cap, inj)
        u = _linear(self.up_proj, x, prefix + ".up", cap, inj)
        return _linear(self.down_proj, nn.silu(g) * u, prefix + ".down", cap, inj)


class SparseMoEMLP(nn.Module):
    """Top-k Sparse MoE MLP supporting Fisher-Schur routing and per-expert K-FAC."""

    def __init__(self, d_model, d_expert, n_experts=4, top_k=2, mlp_type="swiglu"):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = min(top_k, n_experts)
        self.mlp_type = mlp_type
        self.router = nn.Linear(d_model, n_experts, bias=False)
        cls = SwiGLUMLP if mlp_type == "swiglu" else MLP
        self.experts = [cls(d_model, d_expert) for _ in range(n_experts)]

    def __call__(self, x, cap=None, inj=None, prefix="", router_bias=None,
                 expert_scale=None, aux_out=None):
        B, T, _ = x.shape
        E, K = self.n_experts, self.top_k
        logits_r = self.router(x).astype(mx.float32)
        probs_r = mx.softmax(logits_r, axis=-1)
        sel = logits_r if router_bias is None else (logits_r + router_bias[None, None, :])
        top_idx = mx.stop_gradient(mx.argpartition(-sel, kth=K - 1, axis=-1)[..., :K])
        top_p = mx.take_along_axis(probs_r, top_idx, axis=-1)
        top_w = top_p / mx.maximum(mx.sum(top_p, axis=-1, keepdims=True), 1e-9)

        gate_w = mx.zeros((B, T, E), dtype=mx.float32)
        ar_e = mx.arange(E, dtype=mx.int32)[None, None, :]
        for ki in range(K):
            idx_k = top_idx[..., ki : ki + 1]
            gate_w = gate_w + (ar_e == idx_k).astype(mx.float32) * top_w[..., ki : ki + 1]

        if aux_out is not None:
            active_m = (gate_w > 0.0).astype(mx.float32)
            f_e = mx.mean(active_m, axis=(0, 1)) * (1.0 / K)
            p_e = mx.mean(probs_r, axis=(0, 1))
            aux_out["aux_losses"].append(float(E) * mx.sum(f_e * p_e))
            aux_out["router_probs"].append(probs_r)
            aux_out["token_fracs"].append(f_e)

        eff_w = gate_w
        if expert_scale is not None:
            if expert_scale.ndim == 1:
                eff_w = eff_w * expert_scale[None, None, :]
            else:
                eff_w = eff_w * expert_scale[:, None, :]

        y = mx.zeros_like(x)
        for e, exp in enumerate(self.experts):
            ey = exp(x, cap=cap, inj=inj, prefix=f"{prefix}.exp{e}")
            y = y + ey * eff_w[:, :, e : e + 1].astype(x.dtype)
        return y


class DLLMBlock(nn.Module):
    """Bidirectional transformer block with optional SwiGLU, AdaLN-Zero, and Sparse MoE."""

    def __init__(self, d_model, n_heads, d_ff, *, use_rope=True,
                 mlp_type="gelu", use_adaln=False, n_experts=1, top_k=2):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = FSZAttention(d_model, n_heads, use_rope=use_rope)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp_type = mlp_type
        self.use_adaln = bool(use_adaln)
        self.n_experts = int(n_experts)
        if self.n_experts > 1:
            self.mlp = SparseMoEMLP(d_model, d_ff, n_experts=self.n_experts,
                                    top_k=top_k, mlp_type=mlp_type)
        elif mlp_type == "swiglu":
            self.mlp = SwiGLUMLP(d_model, d_ff)
        else:
            self.mlp = MLP(d_model, d_ff)
        if self.use_adaln:
            self.ada_lin = nn.Linear(d_model, 6 * d_model)
            self.ada_lin.weight = mx.zeros_like(self.ada_lin.weight)
            self.ada_lin.bias = mx.zeros_like(self.ada_lin.bias)
        else:
            self.ada_lin = None

    def __call__(self, x, mask, *, t_cond=None, cap=None, inj=None, prefix="",
                 router_bias=None, expert_scale=None, aux_out=None):
        if self.ada_lin is not None and t_cond is not None:
            s1, sc1, g1, s2, sc2, g2 = mx.split(self.ada_lin(t_cond), 6, axis=-1)
            h1 = self.ln1(x) * (1.0 + sc1[:, None, :]) + s1[:, None, :]
            x = x + (1.0 + g1[:, None, :]) * self.attn(h1, mask, None, cap, inj, prefix + ".attn")
            h2 = self.ln2(x) * (1.0 + sc2[:, None, :]) + s2[:, None, :]
            if self.n_experts > 1:
                m_out = self.mlp(h2, cap=cap, inj=inj, prefix=prefix + ".mlp",
                                 router_bias=router_bias, expert_scale=expert_scale,
                                 aux_out=aux_out)
            else:
                m_out = self.mlp(h2, cap=cap, inj=inj, prefix=prefix + ".mlp")
            x = x + (1.0 + g2[:, None, :]) * m_out
            return x

        x = x + self.attn(self.ln1(x), mask, None, cap, inj, prefix + ".attn")
        h2 = self.ln2(x)
        if self.n_experts > 1:
            x = x + self.mlp(h2, cap=cap, inj=inj, prefix=prefix + ".mlp",
                             router_bias=router_bias, expert_scale=expert_scale,
                             aux_out=aux_out)
        else:
            x = x + self.mlp(h2, cap=cap, inj=inj, prefix=prefix + ".mlp")
        return x


class MaskedDiffusionLMMLX(nn.Module):
    """Bidirectional masked-diffusion language model with optional SwiGLU, AdaLN-Zero, and MoE.

    ``vocab_size`` is the clean-data vocabulary; token id ``vocab_size`` is the
    absorbing mask token.  The output head predicts only clean tokens.
    """

    def __init__(self, vocab_size=256, d_model=128, n_heads=4, n_layers=4,
                 d_ff=512, max_len=128, time_scale=1000.0, use_rope=True,
                 tie_embeddings=False, mlp_type="gelu", use_adaln=False,
                 n_experts=1, top_k=2):
        super().__init__()
        if mlp_type not in ("gelu", "swiglu"):
            raise ValueError(f"unknown mlp_type: {mlp_type}")
        self.vocab_size = vocab_size
        self.mask_token_id = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.max_len = max_len
        self.time_scale = float(time_scale)
        self.use_rope = bool(use_rope)
        self.tie_embeddings = bool(tie_embeddings)
        self.mlp_type = mlp_type
        self.use_adaln = bool(use_adaln)
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)

        self.tok_emb = nn.Embedding(vocab_size + 1, d_model)
        self.pos_emb = None if self.use_rope else nn.Embedding(max_len, d_model)
        self.time_fc1 = nn.Linear(d_model, d_model)
        self.time_fc2 = nn.Linear(d_model, d_model)
        self.blocks = [
            DLLMBlock(d_model, n_heads, d_ff, use_rope=self.use_rope,
                      mlp_type=mlp_type, use_adaln=self.use_adaln,
                      n_experts=self.n_experts, top_k=self.top_k)
            for _ in range(n_layers)
        ]
        self.ln_f = nn.LayerNorm(d_model)
        if self.use_adaln:
            self.ada_final = nn.Linear(d_model, 2 * d_model)
            self.ada_final.weight = mx.zeros_like(self.ada_final.weight)
            self.ada_final.bias = mx.zeros_like(self.ada_final.bias)
        else:
            self.ada_final = None
        self.head = None if self.tie_embeddings else nn.Linear(d_model, vocab_size)

    def __call__(self, tokens, timesteps, cap=None, inj=None,
                 router_biases=None, expert_scales=None, return_aux=False):
        B, T = tokens.shape
        x = self.tok_emb(tokens)
        if self.pos_emb is not None:
            if T > self.max_len:
                raise ValueError(f"sequence length {T} exceeds max_len {self.max_len}")
            pos = mx.arange(T)
            x = x + self.pos_emb(pos)[None, :, :]
        t_emb = timestep_embedding(timesteps * self.time_scale, self.d_model)
        t_emb = _linear(self.time_fc1, t_emb, "time_fc1", cap, inj)
        t_emb = _linear(self.time_fc2, nn.gelu(t_emb), "time_fc2", cap, inj)
        x = x + t_emb[:, None, :]
        t_cond = nn.silu(t_emb) if self.use_adaln else None
        zero_mask = mx.zeros((T, T), dtype=x.dtype)
        aux_out = {"aux_losses": [], "router_probs": [], "token_fracs": []} if (
            self.n_experts > 1 and return_aux
        ) else None
        for l, blk in enumerate(self.blocks):
            rb = router_biases[l] if router_biases is not None else None
            es = None
            if expert_scales is not None:
                es = expert_scales[l] if expert_scales.ndim == 2 else expert_scales[:, l, :]
            x = blk(x, zero_mask, t_cond=t_cond, cap=cap, inj=inj,
                    prefix=f"b{l}", router_bias=rb, expert_scale=es, aux_out=aux_out)
        h = self.ln_f(x)
        if self.ada_final is not None and t_cond is not None:
            sf, scf = mx.split(self.ada_final(t_cond), 2, axis=-1)
            h = h * (1.0 + scf[:, None, :]) + sf[:, None, :]
        logits = (h @ self.tok_emb.weight[:self.vocab_size].T
                  if self.tie_embeddings else _linear(self.head, h, "head", cap, inj))
        if return_aux:
            aux_loss = (sum(aux_out["aux_losses"]) / max(len(aux_out["aux_losses"]), 1)
                        if aux_out and aux_out["aux_losses"] else mx.array(0.0))
            return logits, {
                "aux_loss": aux_loss,
                "router_probs": aux_out["router_probs"] if aux_out else [],
                "token_fracs": aux_out["token_fracs"] if aux_out else [],
            }
        return logits

    def linear_keys(self):
        keys = []
        mlp_sub = ("gate", "up", "down") if self.mlp_type == "swiglu" else ("fc1", "fc2")
        for l in range(self.n_layers):
            keys += [f"b{l}.attn.q", f"b{l}.attn.k", f"b{l}.attn.v", f"b{l}.attn.o"]
            if self.n_experts > 1:
                for e in range(self.n_experts):
                    keys += [f"b{l}.mlp.exp{e}.{sub}" for sub in mlp_sub]
            else:
                keys += [f"b{l}.mlp.{sub}" for sub in mlp_sub]
        keys += ["time_fc1", "time_fc2"]
        if not self.tie_embeddings:
            keys.append("head")
        return keys

    def linear_path(self, key):
        if key in ("time_fc1", "time_fc2", "head"):
            return (key,)
        parts = key.split(".")
        l = int(parts[0][1:])
        if parts[1] == "attn":
            return ("blocks", l, "attn", parts[2] + "_proj")
        if parts[1] == "mlp" and parts[2].startswith("exp"):
            e = int(parts[2][3:])
            sub = parts[3]
            attr = sub + "_proj" if sub in ("gate", "up", "down") else sub
            return ("blocks", l, "mlp", "experts", e, attr)
        sub = parts[2]
        attr = sub + "_proj" if sub in ("gate", "up", "down") else sub
        return ("blocks", l, "mlp", attr)

    def count_params(self):
        leaves = [v for _, v in mlx.utils.tree_flatten(self.parameters())
                  if isinstance(v, mx.array)]
        return sum(int(v.size) for v in leaves)


def corrupt_tokens(x0_np, timesteps, mask_token_id, rng):
    """Independent absorbing-state corruption for integer token array ``x0_np``."""
    mask = rng.random(x0_np.shape) < timesteps[:, None]
    xt = np.where(mask, mask_token_id, x0_np).astype(np.int32)
    return xt, mask.astype(np.float32)


def sample_timesteps(batch_size, rng, t_min=0.01, t_max=1.0, stratified=True):
    """Draw masking rates in [t_min, t_max], optionally stratified per batch."""
    if stratified:
        u = (np.arange(batch_size, dtype=np.float64) + rng.random(batch_size)) / batch_size
        rng.shuffle(u)
    else:
        u = rng.random(batch_size)
    return (t_min + (t_max - t_min) * u).astype(np.float32)


def corrupt_tokens_fixed_count(x0_np, timesteps, mask_token_id, rng):
    """Fixed-count corruption used for low-variance validation objects.

    Training uses the exact independent Bernoulli forward process.  For validation,
    rounding each row to ``k = max(1, round(t*T))`` masked positions removes the
    finite-object variance (and occasional zero-mask rows) while returning the
    realized masking fraction ``t_eff = k / T`` so the ``1/t`` loss weighting is
    exact with no small-``t`` rounding bias.
    """
    B, T = x0_np.shape
    xt = x0_np.astype(np.int32).copy()
    mask = np.zeros((B, T), dtype=np.float32)
    t_eff = np.empty(B, dtype=np.float32)
    for b in range(B):
        k = int(np.clip(round(float(timesteps[b]) * T), 1, T))
        idx = rng.choice(T, size=k, replace=False)
        mask[b, idx] = 1.0
        xt[b, idx] = mask_token_id
        t_eff[b] = k / float(T)
    return xt, mask, t_eff


def sample_dllm_batch(data, batch_size, seq_len, rng, mask_token_id=256,
                      t_min=0.01, t_max=1.0, stratified=True):
    """Random contiguous text chunks plus random continuous masking rates."""
    starts = rng.integers(0, len(data) - seq_len, size=batch_size)
    x0 = np.stack([data[s:s + seq_len] for s in starts]).astype(np.int32)
    t = sample_timesteps(batch_size, rng, t_min=t_min, t_max=t_max,
                         stratified=stratified)
    xt, mask = corrupt_tokens(x0, t, mask_token_id, rng)
    return mx.array(x0), mx.array(xt), mx.array(t), mx.array(mask)


def fixed_eval_batch(data, seq_len, n_examples=64, mask_token_id=256,
                     t_min=0.01, t_max=1.0, seed=12345):
    """Fixed diverse text chunks, stratified masking rates, and corruption."""
    rng = np.random.default_rng(seed)
    n = min(n_examples, (len(data) - 1) // seq_len)
    if n <= 0:
        raise ValueError("data too short for requested seq_len")
    starts = np.linspace(0, len(data) - seq_len - 1, num=n, dtype=np.int64)
    x0 = np.stack([data[s:s + seq_len] for s in starts]).astype(np.int32)
    t = sample_timesteps(n, rng, t_min=t_min, t_max=t_max, stratified=True)
    xt, mask, t_eff = corrupt_tokens_fixed_count(x0, t, mask_token_id, rng)
    return mx.array(x0), mx.array(xt), mx.array(t_eff), mx.array(mask)


def masked_diffusion_per_example_loss(model, x0, xt, timesteps, mask, cap=None,
                                      router_biases=None):
    """Weighted masked-token CE for each example, linear-schedule MDLM form."""
    logits = (model(xt, timesteps, cap=cap) if router_biases is None
              else model(xt, timesteps, cap=cap, router_biases=router_biases))
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    nll = -mx.take_along_axis(logp, x0[:, :, None], axis=-1).squeeze(-1)
    weighted = nll * mask / timesteps[:, None]
    return weighted.sum(axis=1) / x0.shape[1]


def masked_diffusion_loss(model, x0, xt, timesteps, mask, cap=None,
                          router_biases=None):
    return masked_diffusion_per_example_loss(
        model, x0, xt, timesteps, mask, cap=cap, router_biases=router_biases
    ).mean()


def evaluate_dllm(model, data, seq_len, n_examples=64, batch_size=16,
                  mask_token_id=256, t_min=0.01, t_max=1.0, seed=12345,
                  router_biases=None):
    x0, xt, t, mask = fixed_eval_batch(data, seq_len, n_examples=n_examples,
                                       mask_token_id=mask_token_id, t_min=t_min,
                                       t_max=t_max, seed=seed)
    total, count = 0.0, 0
    for i in range(0, x0.shape[0], batch_size):
        sl = slice(i, min(i + batch_size, x0.shape[0]))
        loss = masked_diffusion_loss(model, x0[sl], xt[sl], t[sl], mask[sl],
                                     router_biases=router_biases)
        mx.eval(loss)
        total += float(loss) * (sl.stop - sl.start)
        count += sl.stop - sl.start
    return total / max(count, 1)


def evaluate_dllm_binned(model, data, seq_len, n_examples=64, batch_size=16,
                         mask_token_id=256, t_min=0.01, t_max=1.0, seed=12345,
                         n_bins=5, router_biases=None):
    """Fixed-corruption validation loss split into uniform noise-rate bins."""
    x0, xt, t, mask = fixed_eval_batch(data, seq_len, n_examples=n_examples,
                                       mask_token_id=mask_token_id, t_min=t_min,
                                       t_max=t_max, seed=seed)
    losses = []
    for i in range(0, x0.shape[0], batch_size):
        sl = slice(i, min(i + batch_size, x0.shape[0]))
        lv = masked_diffusion_per_example_loss(
            model, x0[sl], xt[sl], t[sl], mask[sl], router_biases=router_biases
        )
        mx.eval(lv)
        losses.append(np.asarray(lv))
    loss = np.concatenate(losses)
    tt = np.asarray(t)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = {}
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        sel = (tt >= lo) & (tt < hi)
        if bi == n_bins - 1:
            sel |= tt == hi
        out[f"t{lo:.1f}-{hi:.1f}"] = float(loss[sel].mean()) if sel.any() else None
    return out


def unigram_baseline(train_data, eval_data, seq_len, vocab_size=256, n_examples=64,
                     mask_token_id=256, t_min=0.01, t_max=1.0, seed=12345):
    """Fixed-corruption loss of the train-set byte unigram predictor."""
    x0, _xt, t, mask = fixed_eval_batch(eval_data, seq_len, n_examples=n_examples,
                                        mask_token_id=mask_token_id, t_min=t_min,
                                        t_max=t_max, seed=seed)
    counts = np.bincount(np.asarray(train_data, dtype=np.int64),
                         minlength=vocab_size).astype(np.float64)
    probs = np.maximum(counts / max(counts.sum(), 1), 1e-12)
    nll = -np.log(probs)[np.asarray(x0)]
    weighted = nll * np.asarray(mask) / np.asarray(t)[:, None]
    return float((weighted.sum(axis=1) / x0.shape[1]).mean())


def participation_ratio_psd(mat_np):
    """Exact Cauchy-Schwarz participation ratio (tr M)^2 / tr(M^2) in [1, d]."""
    arr = np.asarray(mat_np, dtype=np.float64)
    arr = 0.5 * (arr + arr.T)
    tr = float(np.trace(arr))
    frob2 = float(np.sum(arr * arr))
    if not np.isfinite(tr) or not np.isfinite(frob2) or frob2 <= 1e-24 or tr <= 0.0:
        return 0.0
    return (tr * tr) / frob2


def effective_rank_summary(model, kfac=None):
    """Compute mean normalized effective rank (participation ratio / dim) of weights & K-FAC states."""
    w_fracs = []
    for k in model.linear_keys():
        path = model.linear_path(k)
        node = model
        for p in path:
            node = node[p] if isinstance(node, (list, tuple)) else getattr(node, p)
        w = np.asarray(node.weight, dtype=np.float64)
        r = min(w.shape[0], w.shape[1])
        with np.errstate(all="ignore"):
            gram = (w @ w.T) if w.shape[0] <= w.shape[1] else (w.T @ w)
            pr = participation_ratio_psd(gram)
        if pr > 0.0:
            w_fracs.append(pr / float(r))

    out = {"weight_rank_frac": float(np.mean(w_fracs)) if w_fracs else 0.0}
    if kfac is not None:
        a_fracs, g_fracs = [], []
        seen_a = set()
        for k in kfac.keys:
            st = kfac.state[k]
            if st["A"] is not None and id(st["A"]) not in seen_a:
                seen_a.add(id(st["A"]))
                pr_a = participation_ratio_psd(st["A"])
                if pr_a > 0.0:
                    a_fracs.append(pr_a / float(st["A"].shape[0]))
            if st["G"] is not None:
                pr_g = participation_ratio_psd(st["G"])
                if pr_g > 0.0:
                    g_fracs.append(pr_g / float(st["G"].shape[0]))
        out["act_rank_frac"] = float(np.mean(a_fracs)) if a_fracs else None
        out["grad_rank_frac"] = float(np.mean(g_fracs)) if g_fracs else None
    return out


def gram_collision_penalty(model):
    """Differentiable inverse-participation-ratio penalty encouraging flat singular spectra."""
    terms = []
    for k in model.linear_keys():
        if k in ("head", "time_fc1", "time_fc2"):
            continue
        path = model.linear_path(k)
        node = model
        for p in path:
            node = node[p] if isinstance(node, (list, tuple)) else getattr(node, p)
        w = node.weight
        r = float(min(w.shape[0], w.shape[1]))
        gram = (w @ w.T) if w.shape[0] <= w.shape[1] else (w.T @ w)
        frob_w2 = mx.sum(w * w)
        frob_g2 = mx.sum(gram * gram)
        terms.append((r * frob_g2) / (frob_w2 * frob_w2 + 1e-12))
    if not terms:
        return mx.array(0.0, dtype=mx.float32)
    return sum(terms) / float(len(terms))


def compute_dllm_expert_fisher(model, xt_cal, t_cal, mask_cal, *,
                               router_biases=None, mc_samples=2,
                               batch_size=8, seed=0):
    """Per-layer E x E masked-diffusion predictive-KL expert Fisher & Schur importance."""
    L, E = model.n_layers, model.n_experts

    def _sum_per_ex_loss(alpha, xt_b, t_b, m_b, y_sample):
        logits = model(xt_b, t_b, router_biases=router_biases, expert_scales=alpha)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(logp, y_sample[:, :, None], axis=-1).squeeze(-1)
        per_ex = (nll * m_b / t_b[:, None]).sum(axis=1) / xt_b.shape[1]
        return mx.sum(per_ex)

    grad_alpha = mx.grad(_sum_per_ex_loss, argnums=0)
    mx.random.seed(seed)
    F_all = np.zeros((L, E, E), dtype=np.float64)
    n_draws = 0

    for start in range(0, xt_cal.shape[0], batch_size):
        sl = slice(start, min(start + batch_size, xt_cal.shape[0]))
        xt_b, t_b, m_b = xt_cal[sl], t_cal[sl], mask_cal[sl]
        B, T = xt_b.shape
        logits = model(xt_b, t_b, router_biases=router_biases)
        mx.eval(logits)
        flat_logits = logits.reshape(B * T, -1)
        alpha1 = mx.ones((B, L, E), dtype=mx.float32)
        for _ in range(mc_samples):
            yb = mx.random.categorical(flat_logits, axis=-1).reshape(B, T)
            u = grad_alpha(alpha1, xt_b, t_b, m_b, yb)
            mx.eval(u)
            u_np = np.asarray(u, dtype=np.float64)
            with np.errstate(all="ignore"):
                for l in range(L):
                    ul = u_np[:, l, :]
                    F_all[l] += ul.T @ ul
            n_draws += B

    F_all /= max(n_draws, 1)
    C_all = np.zeros((L, E, E), dtype=np.float32)
    S_all = np.zeros((L, E), dtype=np.float32)
    for l in range(L):
        Fl = 0.5 * (F_all[l] + F_all[l].T)
        diag = np.maximum(np.diag(Fl), 0.0)
        denom = np.sqrt(np.outer(diag, diag)) + 1e-12
        c2 = np.clip((Fl / denom) ** 2, 0.0, 1.0)
        np.fill_diagonal(c2, 0.0)
        C_all[l] = c2.astype(np.float32)

        eps = max(0.05 * float(diag.mean()), 1e-8)
        inv_diag = np.maximum(np.diag(np.linalg.inv(Fl + eps * np.eye(E))), 1e-12)
        schur = np.where(diag > 1e-12, 1.0 / inv_diag, 0.0)
        s_sum = float(schur.sum())
        S_all[l] = (schur / s_sum if s_sum > 0 else np.ones(E) / E).astype(np.float32)
    return F_all, C_all, S_all


def train_dllm(model, train_data, *, steps, batch_size, seq_len, lr=3e-3,
               weight_decay=0.1, warmup=100, clip_norm=1.0, seed=0,
               optimizer_name="adamw", log_every=100, eval_data=None,
               eval_every=500, eval_examples=64, kfac=None, precond_opt=None,
               t_min=0.01, t_max=1.0, gram_reg_coef=0.0,
               moe_mode="fisher_schur", aux_coef=0.01, decorr_coef=0.05,
               fisher_freq=50, bias_step=0.02):
    """Train masked-diffusion LM with AdamW, K-FAC, Muon, or Shampoo."""
    rng = np.random.default_rng(seed)
    lr_sched = make_lr_schedule(lr, warmup, steps)
    use_kfac = optimizer_name == "kfac_zeta"
    use_precond = optimizer_name in ("muon", "shampoo")
    optimizer = None if (use_kfac or use_precond) else _AdamW2D(
        learning_rate=lr_sched, weight_decay=weight_decay, bias_correction=True
    )

    is_moe = getattr(model, "n_experts", 1) > 1
    use_fisher_decorr = is_moe and moe_mode in ("fisher_decorr", "fisher_schur")
    use_schur_bias = is_moe and moe_mode == "fisher_schur"
    router_biases = ([mx.zeros((model.n_experts,), dtype=mx.float32)
                      for _ in range(model.n_layers)] if use_schur_bias else None)
    c_mats = ([mx.zeros((model.n_experts, model.n_experts), dtype=mx.float32)
               for _ in range(model.n_layers)] if use_fisher_decorr else None)

    cal_batch = None
    if is_moe:
        cal_rng = np.random.default_rng(seed + 999)
        _, xt_c, t_c, m_c = sample_dllm_batch(
            train_data, 16, seq_len, cal_rng, mask_token_id=model.mask_token_id,
            t_min=t_min, t_max=t_max
        )
        mx.eval(xt_c, t_c, m_c)
        cal_batch = (xt_c, t_c, m_c)

    cap = {}
    def _compute_loss(m, x0, xt, t, mask, use_cap):
        if use_cap:
            cap.clear()
        cap_arg = cap if use_cap else None
        if is_moe:
            logits, aux = m(xt, t, cap=cap_arg, router_biases=router_biases,
                            return_aux=True)
            logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            nll = -mx.take_along_axis(logp, x0[:, :, None], axis=-1).squeeze(-1)
            ce = ((nll * mask / t[:, None]).sum(axis=1) / x0.shape[1]).mean()
            total = ce + aux_coef * aux["aux_loss"]
            if use_fisher_decorr and c_mats is not None:
                decorr = mx.array(0.0, dtype=mx.float32)
                for l_i, pr in enumerate(aux["router_probs"]):
                    pf = pr.reshape(-1, m.n_experts)
                    co = (pf.T @ pf) / float(pf.shape[0])
                    decorr = decorr + mx.sum(c_mats[l_i] * co)
                total = total + decorr_coef * (decorr / max(m.n_layers, 1))
        else:
            total = masked_diffusion_loss(m, x0, xt, t, mask, cap=cap_arg)
        if gram_reg_coef > 0.0:
            total = total + gram_reg_coef * gram_collision_penalty(m)
        return total

    lag_cap = nn.value_and_grad(model, lambda m, a, b, c, d: _compute_loss(m, a, b, c, d, True))
    lag_plain = nn.value_and_grad(model, lambda m, a, b, c, d: _compute_loss(m, a, b, c, d, False))
    history = {"loss": [], "step": [], "eval_loss": [], "eval_step": [],
               "sec_per_step": None, "router_biases": router_biases,
               "moe_fisher_stats": None}
    t0 = time.time()
    for step in range(1, steps + 1):
        if (use_fisher_decorr or use_schur_bias) and cal_batch is not None and (
            step == 1 or step % fisher_freq == 0
        ):
            F_all, C_all, S_all = compute_dllm_expert_fisher(
                model, cal_batch[0], cal_batch[1], cal_batch[2],
                router_biases=router_biases, seed=seed + step
            )
            if c_mats is not None:
                for l_i in range(model.n_layers):
                    c_mats[l_i] = mx.array(C_all[l_i])
                mx.eval(c_mats)
            if use_schur_bias and router_biases is not None:
                # Estimate empirical load fractions on calibration batch and nudge toward Schur-weighted balance
                _, aux_cal = model(cal_batch[0], cal_batch[1],
                                   router_biases=router_biases, return_aux=True)
                mx.eval(aux_cal["token_fracs"])
                target = 1.0 / float(model.n_experts)
                for l_i in range(model.n_layers):
                    f_np = np.asarray(aux_cal["token_fracs"][l_i], dtype=np.float32)
                    schur_target = 0.5 * target + 0.5 * S_all[l_i]
                    delta = np.sign(schur_target - f_np) * bias_step
                    b_np = np.asarray(router_biases[l_i], dtype=np.float32) + delta
                    b_np -= b_np.mean()
                    router_biases[l_i] = mx.array(b_np)
                mx.eval(router_biases)
            off_r = [float(1.0 - (np.diag(F_all[l_i]) ** 2).sum() / max((F_all[l_i] ** 2).sum(), 1e-12))
                     for l_i in range(model.n_layers)]
            s_ent = [float(np.exp(-np.sum(np.clip(S_all[l_i], 1e-12, 1.0) * np.log(np.clip(S_all[l_i], 1e-12, 1.0)))))
                     for l_i in range(model.n_layers)]
            history["moe_fisher_stats"] = {
                "offdiag_ratio": float(np.mean(off_r)),
                "eff_unique_experts": float(np.mean(s_ent)),
            }

        x0, xt, t, mask = sample_dllm_batch(train_data, batch_size, seq_len, rng,
                                            mask_token_id=model.mask_token_id,
                                            t_min=t_min, t_max=t_max)
        cur_lr = float(lr_sched(step - 1))
        do_cap = use_kfac and kfac.should_update_cov(step)
        loss, grads = (lag_cap if do_cap else lag_plain)(model, x0, xt, t, mask)
        if clip_norm is not None:
            grads, _ = optim.clip_grad_norm(grads, clip_norm)
        if use_kfac:
            kfac_step_update(model, kfac, loss, grads, cap, step, cur_lr,
                             weight_decay)
        elif use_precond:
            dirs = precond_opt.precondition(model, grads, cur_lr, step)
            apply_directions(model, dirs, cur_lr, weight_decay)
            mx.eval(loss, model.parameters(), *precond_opt.state_arrays())
        else:
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)
        if step % log_every == 0 or step == 1:
            lv = float(loss)
            history["loss"].append(lv)
            history["step"].append(step)
            print(f"step {step:5d}  mdlm ce {lv:.4f}  lr {cur_lr:.2e}", flush=True)
        if eval_data is not None and step % eval_every == 0:
            ev = evaluate_dllm(model, eval_data, seq_len, n_examples=eval_examples,
                               mask_token_id=model.mask_token_id, t_min=t_min,
                               t_max=t_max, router_biases=router_biases)
            history["eval_loss"].append(ev)
            history["eval_step"].append(step)
            print(f"          fixed eval mdlm ce {ev:.4f}", flush=True)
    history["sec_per_step"] = (time.time() - t0) / steps
    if is_moe and cal_batch is not None and history["moe_fisher_stats"] is None:
        F_end, _, S_end = compute_dllm_expert_fisher(
            model, cal_batch[0], cal_batch[1], cal_batch[2],
            router_biases=router_biases, seed=seed + steps
        )
        off_r = [float(1.0 - (np.diag(F_end[l_i]) ** 2).sum() / max((F_end[l_i] ** 2).sum(), 1e-12))
                 for l_i in range(model.n_layers)]
        s_ent = [float(np.exp(-np.sum(np.clip(S_end[l_i], 1e-12, 1.0) * np.log(np.clip(S_end[l_i], 1e-12, 1.0)))))
                 for l_i in range(model.n_layers)]
        history["moe_fisher_stats"] = {
            "offdiag_ratio": float(np.mean(off_r)),
            "eff_unique_experts": float(np.mean(s_ent)),
        }
    history["router_biases"] = router_biases
    return history


def sample_dllm(model, *, prompt_tokens=None, init_tokens=None, seq_len=64,
                num_steps=32, temperature=0.8, top_k=50, seed=0):
    """Iterative confidence-based unmasking sampler (LLaDA / MDLM style).

    Pass ``init_tokens`` (a 1D sequence containing clean tokens and
    ``model.mask_token_id`` at masked positions) for arbitrary bidirectional
    infilling, ``prompt_tokens`` for prefix continuation up to ``seq_len``, or
    neither for unconditional generation of length ``seq_len``.
    """
    rng = np.random.default_rng(seed)
    mask_id = model.mask_token_id
    if init_tokens is not None:
        xt = np.asarray(init_tokens, dtype=np.int32).copy()
    else:
        xt = np.full(seq_len, mask_id, dtype=np.int32)
        if prompt_tokens is not None:
            p = np.asarray(prompt_tokens, dtype=np.int32)
            n = min(len(p), seq_len)
            xt[:n] = p[:n]

    total_masked = int((xt == mask_id).sum())
    if total_masked == 0:
        return xt

    for step_idx in range(num_steps, 0, -1):
        masked_pos = np.flatnonzero(xt == mask_id)
        if len(masked_pos) == 0:
            break
        t_val = mx.array([step_idx / float(num_steps)], dtype=mx.float32)
        logits = model(mx.array(xt[None, :]), t_val)[0]
        mx.eval(logits)
        logits_np = np.asarray(logits, dtype=np.float64)[masked_pos]
        if temperature <= 0.0:
            x0_hat = np.argmax(logits_np, axis=-1)
            shifted = logits_np - logits_np.max(axis=-1, keepdims=True)
            probs = np.exp(shifted)
            probs /= probs.sum(axis=-1, keepdims=True)
            conf = probs[np.arange(len(masked_pos)), x0_hat]
        else:
            scaled = logits_np / float(temperature)
            if top_k is not None and 0 < top_k < scaled.shape[-1]:
                kth = np.partition(scaled, -top_k, axis=-1)[:, -top_k:-top_k + 1]
                scaled = np.where(scaled < kth, -np.inf, scaled)
            scaled -= scaled.max(axis=-1, keepdims=True)
            probs = np.exp(scaled)
            probs /= probs.sum(axis=-1, keepdims=True)
            x0_hat = np.empty(len(masked_pos), dtype=np.int32)
            conf = np.empty(len(masked_pos), dtype=np.float64)
            for j in range(len(masked_pos)):
                tok = int(rng.choice(probs.shape[-1], p=probs[j]))
                x0_hat[j] = tok
                conf[j] = probs[j, tok]

        target_rem = 0 if step_idx == 1 else int(
            round((step_idx - 1) / float(num_steps) * total_masked))
        n_unmask = max(len(masked_pos) - target_rem, 0)
        if step_idx == 1:
            n_unmask = len(masked_pos)
        if n_unmask > 0:
            order = np.argsort(-conf)[:n_unmask]
            xt[masked_pos[order]] = x0_hat[order]
    return xt
