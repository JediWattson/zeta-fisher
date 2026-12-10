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
from .model import Block, _linear
from .train import _AdamW2D, kfac_step_update, make_lr_schedule


class MaskedDiffusionLMMLX(nn.Module):
    """Tiny bidirectional masked-diffusion language model.

    ``vocab_size`` is the clean-data vocabulary; token id ``vocab_size`` is the
    absorbing mask token.  The output head predicts only clean tokens.  K-FAC
    keys cover transformer blocks, the time MLP, and the output head; token and
    positional embeddings use the Adam fallback exactly as in the LM experiments.
    """

    def __init__(self, vocab_size=256, d_model=128, n_heads=4, n_layers=4,
                 d_ff=512, max_len=128, time_scale=1000.0, use_rope=True,
                 tie_embeddings=False):
        super().__init__()
        self.vocab_size = vocab_size
        self.mask_token_id = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.max_len = max_len
        self.time_scale = float(time_scale)
        self.use_rope = bool(use_rope)
        self.tie_embeddings = bool(tie_embeddings)

        self.tok_emb = nn.Embedding(vocab_size + 1, d_model)
        self.pos_emb = None if self.use_rope else nn.Embedding(max_len, d_model)
        self.time_fc1 = nn.Linear(d_model, d_model)
        self.time_fc2 = nn.Linear(d_model, d_model)
        self.blocks = [Block(d_model, n_heads, d_ff, use_rope=self.use_rope)
                       for _ in range(n_layers)]
        self.ln_f = nn.LayerNorm(d_model)
        self.head = None if self.tie_embeddings else nn.Linear(d_model, vocab_size)

    def __call__(self, tokens, timesteps, cap=None, inj=None):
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
        zero_mask = mx.zeros((T, T), dtype=x.dtype)
        for l, blk in enumerate(self.blocks):
            x = blk(x, zero_mask, cap=cap, inj=inj, prefix=f"b{l}")
        h = self.ln_f(x)
        if self.tie_embeddings:
            return h @ self.tok_emb.weight[:self.vocab_size].T
        return _linear(self.head, h, "head", cap, inj)

    def linear_keys(self):
        keys = []
        for l in range(self.n_layers):
            keys += [f"b{l}.attn.q", f"b{l}.attn.k", f"b{l}.attn.v",
                     f"b{l}.attn.o", f"b{l}.mlp.fc1", f"b{l}.mlp.fc2"]
        keys += ["time_fc1", "time_fc2"]
        if not self.tie_embeddings:
            keys.append("head")
        return keys

    def linear_path(self, key):
        if key.startswith("b"):
            return param_path(key)
        return (key,)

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


def masked_diffusion_per_example_loss(model, x0, xt, timesteps, mask, cap=None):
    """Weighted masked-token CE for each example, linear-schedule MDLM form."""
    logits = model(xt, timesteps, cap=cap)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    nll = -mx.take_along_axis(logp, x0[:, :, None], axis=-1).squeeze(-1)
    weighted = nll * mask / timesteps[:, None]
    return weighted.sum(axis=1) / x0.shape[1]


def masked_diffusion_loss(model, x0, xt, timesteps, mask, cap=None):
    return masked_diffusion_per_example_loss(model, x0, xt, timesteps, mask,
                                             cap=cap).mean()


def evaluate_dllm(model, data, seq_len, n_examples=64, batch_size=16,
                  mask_token_id=256, t_min=0.01, t_max=1.0, seed=12345):
    x0, xt, t, mask = fixed_eval_batch(data, seq_len, n_examples=n_examples,
                                       mask_token_id=mask_token_id, t_min=t_min,
                                       t_max=t_max, seed=seed)
    total, count = 0.0, 0
    for i in range(0, x0.shape[0], batch_size):
        sl = slice(i, min(i + batch_size, x0.shape[0]))
        loss = masked_diffusion_loss(model, x0[sl], xt[sl], t[sl], mask[sl])
        mx.eval(loss)
        total += float(loss) * (sl.stop - sl.start)
        count += sl.stop - sl.start
    return total / max(count, 1)


def evaluate_dllm_binned(model, data, seq_len, n_examples=64, batch_size=16,
                         mask_token_id=256, t_min=0.01, t_max=1.0, seed=12345, n_bins=5):
    """Fixed-corruption validation loss split into uniform noise-rate bins."""
    x0, xt, t, mask = fixed_eval_batch(data, seq_len, n_examples=n_examples,
                                       mask_token_id=mask_token_id, t_min=t_min,
                                       t_max=t_max, seed=seed)
    losses = []
    for i in range(0, x0.shape[0], batch_size):
        sl = slice(i, min(i + batch_size, x0.shape[0]))
        lv = masked_diffusion_per_example_loss(model, x0[sl], xt[sl], t[sl], mask[sl])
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


def train_dllm(model, train_data, *, steps, batch_size, seq_len, lr=3e-3,
               weight_decay=0.1, warmup=100, clip_norm=1.0, seed=0,
               optimizer_name="adamw", log_every=100, eval_data=None,
               eval_every=500, eval_examples=64, kfac=None, t_min=0.01,
               t_max=1.0):
    """Train masked-diffusion LM with AdamW or K-FAC/Adam grafting."""
    rng = np.random.default_rng(seed)
    lr_sched = make_lr_schedule(lr, warmup, steps)
    use_kfac = optimizer_name == "kfac_zeta"
    optimizer = None if use_kfac else _AdamW2D(learning_rate=lr_sched,
                                               weight_decay=weight_decay,
                                               bias_correction=True)

    cap = {}
    def loss_fn_cap(m, x0, xt, t, mask):
        cap.clear()
        return masked_diffusion_loss(m, x0, xt, t, mask, cap=cap)

    def loss_fn_plain(m, x0, xt, t, mask):
        return masked_diffusion_loss(m, x0, xt, t, mask, cap=None)

    lag_cap = nn.value_and_grad(model, loss_fn_cap)
    lag_plain = nn.value_and_grad(model, loss_fn_plain)
    history = {"loss": [], "step": [], "eval_loss": [], "eval_step": [],
               "sec_per_step": None}
    t0 = time.time()
    for step in range(1, steps + 1):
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
                               t_max=t_max)
            history["eval_loss"].append(ev)
            history["eval_step"].append(step)
            print(f"          fixed eval mdlm ce {ev:.4f}", flush=True)
    history["sec_per_step"] = (time.time() - t0) / steps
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
