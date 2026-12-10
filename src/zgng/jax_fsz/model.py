"""Pure-JAX CausalLM designed for TPU v5e + exact custom-VJP K-FAC capture.

Architecture:
- Pre-RMSNorm decoder-only Transformer with RoPE and optional QK-Norm
- Bias-free Q/K/V/O and GELU MLP (fc1, fc2) linear projections
- Tied token embedding / LM head weights
- Fused causal attention via ``jax.nn.dot_product_attention``
- Exact K-FAC covariance extraction inside a single forward+backward pass:
  - Input covariances ``A`` are computed in fp32 during forward (shared once
    across Q/K/V per block) and returned in ``aux``.
  - Pre-activation cotangent covariances ``G`` are computed in fp32 inside
    ``@jax.custom_vjp`` backward directly from exact cotangents and returned as
    the gradient with respect to a zero-valued ``dummy_g`` tree (zero extra
    passes, zero retained activation tensors, fully ``jax.jit``-compatible).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import jax
import jax.numpy as jnp

PROJS = ("q", "k", "v", "o", "fc1", "fc2")
PROJ_TO_A = {
    "q": "qkv",
    "k": "qkv",
    "v": "qkv",
    "o": "o",
    "fc1": "fc1",
    "fc2": "fc2",
}


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 50304
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    d_ff: int = 3072
    max_len: int = 1024
    rope_theta: float = 10000.0
    qk_norm: bool = True
    compute_dtype: str = "bfloat16"
    is_dllm: bool = False
    clean_vocab_size: int = 0
    crt_moduli: tuple[int, ...] = ()
    crt_ngram: int = 3
    crt_inject_after: int = 0
    crt_d_sub: int = 0

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    @property
    def effective_crt_d_sub(self) -> int:
        if not self.crt_moduli:
            return 0
        if self.crt_d_sub > 0:
            return self.crt_d_sub
        assert self.d_model % len(self.crt_moduli) == 0
        return self.d_model // len(self.crt_moduli)

    @property
    def jnp_dtype(self) -> jnp.dtype:
        return jnp.bfloat16 if self.compute_dtype == "bfloat16" else jnp.float32

    @property
    def effective_clean_vocab(self) -> int:
        if self.clean_vocab_size > 0:
            return self.clean_vocab_size
        if self.vocab_size == 50304:
            return 50257
        return self.vocab_size - 1 if self.is_dllm else self.vocab_size

    @property
    def mask_token_id(self) -> int:
        return self.effective_clean_vocab


PRESETS: dict[str, ModelConfig] = {
    "smoke": ModelConfig(
        vocab_size=512,
        d_model=128,
        n_layers=2,
        n_heads=4,
        d_ff=512,
        max_len=128,
        compute_dtype="float32",
    ),
    "tiny30m": ModelConfig(
        vocab_size=50304,
        d_model=384,
        n_layers=6,
        n_heads=6,
        d_ff=1536,
        max_len=512,
        compute_dtype="bfloat16",
    ),
    "small50m": ModelConfig(
        vocab_size=50304,
        d_model=512,
        n_layers=8,
        n_heads=8,
        d_ff=2048,
        max_len=1024,
        compute_dtype="bfloat16",
    ),
    "gpt124m": ModelConfig(
        vocab_size=50304,
        d_model=768,
        n_layers=12,
        n_heads=12,
        d_ff=3072,
        max_len=1024,
        compute_dtype="bfloat16",
    ),
    "gpt305m": ModelConfig(
        vocab_size=50304,
        d_model=1024,
        n_layers=24,
        n_heads=16,
        d_ff=3072,
        max_len=1024,
        compute_dtype="bfloat16",
    ),
}


def _next_prime(n: int) -> int:
    cand = max(2, int(n))
    if cand > 2 and cand % 2 == 0:
        cand += 1
    while True:
        if cand < 2:
            cand = 2
        if cand == 2:
            return 2
        d = 3
        ok = True
        while d * d <= cand:
            if cand % d == 0:
                ok = False
                break
            d += 2
        if ok:
            return cand
        cand += 2


def init_params(cfg: ModelConfig, key: jax.Array) -> dict[str, Any]:
    """Initialize fp32 master parameters with GPT-2 residual output scaling."""
    n_crt_keys = (len(cfg.crt_moduli) + 4) if cfg.crt_moduli else 0
    keys = jax.random.split(key, 4 + cfg.n_layers * 6 + n_crt_keys)
    ki = 0

    def normal(shape, std):
        nonlocal ki
        k = keys[ki]
        ki += 1
        return jax.random.normal(k, shape, dtype=jnp.float32) * std

    base_std = 0.02
    resid_std = base_std / math.sqrt(2.0 * cfg.n_layers)

    blocks = []
    for _ in range(cfg.n_layers):
        blk: dict[str, jax.Array] = {
            "ln1": jnp.ones((cfg.d_model,), dtype=jnp.float32),
            "ln2": jnp.ones((cfg.d_model,), dtype=jnp.float32),
            "q": normal((cfg.d_model, cfg.d_model), base_std),
            "k": normal((cfg.d_model, cfg.d_model), base_std),
            "v": normal((cfg.d_model, cfg.d_model), base_std),
            "o": normal((cfg.d_model, cfg.d_model), resid_std),
            "fc1": normal((cfg.d_ff, cfg.d_model), base_std),
            "fc2": normal((cfg.d_model, cfg.d_ff), resid_std),
        }
        if cfg.qk_norm:
            blk["q_norm"] = jnp.ones((cfg.d_head,), dtype=jnp.float32)
            blk["k_norm"] = jnp.ones((cfg.d_head,), dtype=jnp.float32)
        blocks.append(blk)

    out: dict[str, Any] = {
        "tok_emb": normal((cfg.vocab_size, cfg.d_model), base_std),
        "ln_f": jnp.ones((cfg.d_model,), dtype=jnp.float32),
        "blocks": blocks,
    }
    if cfg.is_dllm:
        out["time_fc1"] = normal((cfg.d_model, cfg.d_model), base_std)
        out["time_fc2"] = jnp.zeros((cfg.d_model, cfg.d_model), dtype=jnp.float32)
    if cfg.crt_moduli:
        d_sub = cfg.effective_crt_d_sub
        d_concat = len(cfg.crt_moduli) * d_sub
        for r, m in enumerate(cfg.crt_moduli):
            out[f"crt_tbl_{r}"] = normal((int(m), d_sub), base_std)
        out["crt_norm"] = jnp.ones((d_concat,), dtype=jnp.float32)
        out["crt_fuse1"] = normal((cfg.d_model, d_concat), base_std)
        out["crt_fuse2"] = normal((cfg.d_model, cfg.d_model), resid_std)
        out["crt_gate"] = normal((cfg.d_model, cfg.d_model), base_std)
        out["crt_gate_bias"] = jnp.full((cfg.d_model,), -1.5, dtype=jnp.float32)
    return out


def count_params(params: dict[str, Any]) -> int:
    return int(sum(int(x.size) for x in jax.tree.leaves(params)))


def tracked_projs(cfg: ModelConfig, max_out_dim: int = 4096) -> tuple[str, ...]:
    projs = []
    dims = {
        "q": (cfg.d_model, cfg.d_model),
        "k": (cfg.d_model, cfg.d_model),
        "v": (cfg.d_model, cfg.d_model),
        "o": (cfg.d_model, cfg.d_model),
        "fc1": (cfg.d_ff, cfg.d_model),
        "fc2": (cfg.d_model, cfg.d_ff),
    }
    for p in PROJS:
        out_d, in_d = dims[p]
        if out_d <= max_out_dim and in_d <= max_out_dim:
            projs.append(p)
    return tuple(projs)


def make_dummy_g(cfg: ModelConfig, max_out_dim: int = 4096) -> dict[str, jax.Array]:
    """Zero placeholder pytree whose gradient equals exact per-layer G covs."""
    dims = {
        "q": cfg.d_model,
        "k": cfg.d_model,
        "v": cfg.d_model,
        "o": cfg.d_model,
        "fc1": cfg.d_ff,
        "fc2": cfg.d_model,
    }
    projs = tracked_projs(cfg, max_out_dim=max_out_dim)
    out: dict[str, jax.Array] = {}
    for l in range(cfg.n_layers):
        for p in projs:
            d = dims[p]
            out[f"b{l}.{p}"] = jnp.zeros((d, d), dtype=jnp.float32)
    return out


def _rms_norm(x: jax.Array, scale: jax.Array, eps: float = 1e-6) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms * scale.astype(jnp.float32)).astype(x.dtype)


def _rope_freqs(seq_len: int, d_head: int, theta: float) -> tuple[jax.Array, jax.Array]:
    inv_freq = 1.0 / (theta ** (jnp.arange(0, d_head, 2, dtype=jnp.float32) / d_head))
    pos = jnp.arange(seq_len, dtype=jnp.float32)
    angles = jnp.outer(pos, inv_freq)  # (T, d_head/2)
    return jnp.cos(angles)[None, :, None, :], jnp.sin(angles)[None, :, None, :]


def _apply_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    x1, x2 = x_f32[..., ::2], x_f32[..., 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return jnp.stack([y1, y2], axis=-1).reshape(x.shape).astype(x.dtype)


def _input_cov(x: jax.Array) -> jax.Array:
    flat = jax.lax.stop_gradient(x).reshape(-1, x.shape[-1]).astype(jnp.float32)
    n = jnp.asarray(flat.shape[0], dtype=jnp.float32)
    return jnp.matmul(flat.T, flat, precision=jax.lax.Precision.HIGH) / n


def _plain_linear(x: jax.Array, w: jax.Array) -> jax.Array:
    return jnp.matmul(x, w.astype(x.dtype).T, preferred_element_type=jnp.float32).astype(x.dtype)


@jax.custom_vjp
def _kfac_linear(x: jax.Array, w: jax.Array, dummy_g: jax.Array) -> jax.Array:
    del dummy_g
    return jnp.matmul(x, w.astype(x.dtype).T, preferred_element_type=jnp.float32).astype(x.dtype)


def _kfac_linear_fwd(x: jax.Array, w: jax.Array, dummy_g: jax.Array):
    del dummy_g
    y = jnp.matmul(x, w.astype(x.dtype).T, preferred_element_type=jnp.float32).astype(x.dtype)
    return y, (x, w)


def _kfac_linear_bwd(res, ct: jax.Array):
    x, w = res
    ct2 = ct.reshape(-1, ct.shape[-1])
    x2 = x.reshape(-1, x.shape[-1])
    dx = jnp.matmul(ct, w.astype(ct.dtype), preferred_element_type=jnp.float32).astype(x.dtype)
    dw = jnp.matmul(ct2.T, x2, preferred_element_type=jnp.float32).astype(w.dtype)
    ct_f32 = ct2.astype(jnp.float32)
    n = jnp.asarray(ct_f32.shape[0], dtype=jnp.float32)
    g_cov = jnp.matmul(ct_f32.T, ct_f32, precision=jax.lax.Precision.HIGH) * n
    return dx, dw, g_cov


_kfac_linear.defvjp(_kfac_linear_fwd, _kfac_linear_bwd)


def _linear(x: jax.Array, w: jax.Array, key: str, dummy_g: dict[str, jax.Array] | None) -> jax.Array:
    if dummy_g is not None and key in dummy_g:
        return _kfac_linear(x, w, dummy_g[key])
    return _plain_linear(x, w)


def _run_block(
    x: jax.Array,
    blk: dict[str, jax.Array],
    cos: jax.Array,
    sin: jax.Array,
    cfg: ModelConfig,
    layer_idx: int,
    dummy_g: dict[str, jax.Array] | None,
    capture_a: bool,
    tracked_a: frozenset[str],
) -> tuple[jax.Array, dict[str, jax.Array]]:
    B, T, _ = x.shape
    a_blk: dict[str, jax.Array] = {}
    h1 = _rms_norm(x, blk["ln1"])
    if capture_a and "qkv" in tracked_a:
        a_blk[f"b{layer_idx}.qkv"] = _input_cov(h1)

    q = _linear(h1, blk["q"], f"b{layer_idx}.q", dummy_g).reshape(B, T, cfg.n_heads, cfg.d_head)
    k = _linear(h1, blk["k"], f"b{layer_idx}.k", dummy_g).reshape(B, T, cfg.n_heads, cfg.d_head)
    v = _linear(h1, blk["v"], f"b{layer_idx}.v", dummy_g).reshape(B, T, cfg.n_heads, cfg.d_head)

    if cfg.qk_norm:
        q = _rms_norm(q, blk["q_norm"])
        k = _rms_norm(k, blk["k_norm"])

    q = _apply_rope(q, cos, sin)
    k = _apply_rope(k, cos, sin)

    attn_out = jax.nn.dot_product_attention(q, k, v, is_causal=not cfg.is_dllm)
    merged = attn_out.reshape(B, T, cfg.d_model)
    if capture_a and "o" in tracked_a:
        a_blk[f"b{layer_idx}.o"] = _input_cov(merged)
    x = x + _linear(merged, blk["o"], f"b{layer_idx}.o", dummy_g)

    h2 = _rms_norm(x, blk["ln2"])
    if capture_a and "fc1" in tracked_a:
        a_blk[f"b{layer_idx}.fc1"] = _input_cov(h2)
    z1 = _linear(h2, blk["fc1"], f"b{layer_idx}.fc1", dummy_g)
    mlp_h = jax.nn.gelu(z1, approximate=True)
    if capture_a and "fc2" in tracked_a:
        a_blk[f"b{layer_idx}.fc2"] = _input_cov(mlp_h)
    x = x + _linear(mlp_h, blk["fc2"], f"b{layer_idx}.fc2", dummy_g)
    return x, a_blk


def timestep_embedding(timesteps: jax.Array, dim: int, max_period: float = 10000.0) -> jax.Array:
    """Sinusoidal continuous-time embedding for masked diffusion."""
    half = dim // 2
    freqs = jnp.exp(-math.log(max_period) * jnp.arange(half, dtype=jnp.float32) / max(half, 1))
    args = timesteps.astype(jnp.float32)[:, None] * freqs[None, :]
    emb = jnp.concatenate([jnp.cos(args), jnp.sin(args)], axis=-1)
    if dim % 2:
        emb = jnp.concatenate([emb, jnp.zeros((timesteps.shape[0], 1), dtype=jnp.float32)], axis=-1)
    return emb


def _crt_ngram_indices_jax(
    tokens: jax.Array,
    moduli: tuple[int, ...],
    *,
    vocab_size: int,
    ngram: int = 3,
    bidirectional: bool = False,
) -> list[jax.Array]:
    """Exact integer modular n-gram indices for CRT memory banks on TPU/CPU."""
    B, T = tokens.shape
    base = _next_prime(max(vocab_size + 1, max(int(m) for m in moduli)) + 1)
    tok1 = tokens.astype(jnp.int32) + 1
    shifted: list[jax.Array] = []
    if bidirectional:
        half = ngram // 2
        for offset in range(-half, ngram - half):
            if offset == 0:
                shifted.append(tok1)
            elif offset < 0:
                k = -offset
                if k >= T:
                    shifted.append(jnp.zeros((B, T), dtype=jnp.int32))
                else:
                    shifted.append(jnp.concatenate([jnp.zeros((B, k), dtype=jnp.int32), tok1[:, :-k]], axis=1))
            else:
                k = offset
                if k >= T:
                    shifted.append(jnp.zeros((B, T), dtype=jnp.int32))
                else:
                    shifted.append(jnp.concatenate([tok1[:, k:], jnp.zeros((B, k), dtype=jnp.int32)], axis=1))
    else:
        shifted.append(tok1)
        for j in range(1, ngram):
            if j >= T:
                shifted.append(jnp.zeros((B, T), dtype=jnp.int32))
            else:
                shifted.append(jnp.concatenate([jnp.zeros((B, j), dtype=jnp.int32), tok1[:, :-j]], axis=1))

    out: list[jax.Array] = []
    for m in moduli:
        m_int = int(m)
        acc = jnp.zeros((B, T), dtype=jnp.int32)
        coeff = 1 % m_int
        for j in range(ngram):
            if coeff != 0:
                term = (shifted[j] % m_int) * coeff
                acc = (acc + term) % m_int
            coeff = (coeff * base) % m_int
        out.append(acc)
    return out


def _apply_crt_memory(
    params: dict[str, Any],
    tokens: jax.Array,
    h_ctx: jax.Array,
    cfg: ModelConfig,
) -> jax.Array:
    """Context-gated CRT prime-modulus n-gram memory injection."""
    dtype = cfg.jnp_dtype
    idxs = _crt_ngram_indices_jax(
        tokens,
        cfg.crt_moduli,
        vocab_size=cfg.vocab_size,
        ngram=cfg.crt_ngram,
        bidirectional=cfg.is_dllm,
    )
    embs = [params[f"crt_tbl_{r}"][idx].astype(dtype) for r, idx in enumerate(idxs)]
    z = embs[0] if len(embs) == 1 else jnp.concatenate(embs, axis=-1)
    u = _rms_norm(z, params["crt_norm"])
    h_mem = jax.nn.gelu(_plain_linear(u, params["crt_fuse1"]), approximate=True)
    delta = _plain_linear(h_mem, params["crt_fuse2"])
    gate_pre = _plain_linear(h_ctx, params["crt_gate"]) + params["crt_gate_bias"].astype(dtype)
    g = jax.nn.sigmoid(gate_pre.astype(jnp.float32)).astype(dtype)
    return h_ctx + g * delta


def forward(
    params: dict[str, Any],
    tokens: jax.Array,
    cfg: ModelConfig,
    *,
    timesteps: jax.Array | None = None,
    dummy_g: dict[str, jax.Array] | None = None,
    capture_a: bool = False,
    remat: bool = False,
) -> tuple[jax.Array, dict[str, jax.Array] | None]:
    """Forward pass returning ``(logits_f32, a_covs_or_none)``."""
    B, T = tokens.shape
    dtype = cfg.jnp_dtype
    x = params["tok_emb"][tokens].astype(dtype)
    if cfg.is_dllm:
        if timesteps is None:
            raise ValueError("timesteps must be provided when cfg.is_dllm=True")
        t_emb = timestep_embedding(timesteps * 1000.0, cfg.d_model).astype(dtype)
        t_emb = jax.nn.gelu(_plain_linear(t_emb, params["time_fc1"]), approximate=True)
        t_emb = _plain_linear(t_emb, params["time_fc2"])
        x = x + t_emb[:, None, :]
    if cfg.crt_moduli and cfg.crt_inject_after < 0:
        x = _apply_crt_memory(params, tokens, x, cfg)
    cos, sin = _rope_freqs(T, cfg.d_head, cfg.rope_theta)

    a_covs: dict[str, jax.Array] | None = {} if capture_a else None
    tracked_a = frozenset(
        PROJ_TO_A[p] for p in (dummy_g_keys_to_projs(dummy_g) if dummy_g is not None else PROJS)
    )

    for l, blk in enumerate(params["blocks"]):
        if remat:
            def _blk_fn(x_, blk_, dg_, l_=l):
                return _run_block(x_, blk_, cos, sin, cfg, l_, dg_, capture_a, tracked_a)
            x, a_blk = jax.checkpoint(_blk_fn)(x, blk, dummy_g)
        else:
            x, a_blk = _run_block(x, blk, cos, sin, cfg, l, dummy_g, capture_a, tracked_a)
        if cfg.crt_moduli and l == cfg.crt_inject_after:
            x = _apply_crt_memory(params, tokens, x, cfg)
        if a_covs is not None:
            a_covs.update(a_blk)

    h = _rms_norm(x, params["ln_f"])
    logits = jnp.matmul(h, params["tok_emb"].astype(dtype).T, preferred_element_type=jnp.float32)
    return logits.astype(jnp.float32), a_covs


def dummy_g_keys_to_projs(dummy_g: dict[str, jax.Array]) -> set[str]:
    return {k.split(".", 1)[1] for k in dummy_g}


def cross_entropy_loss(logits: jax.Array, targets: jax.Array) -> jax.Array:
    """Mean token cross-entropy in fp32. logits (B, T, V), targets (B, T) int."""
    logits_f32 = logits.astype(jnp.float32)
    log_z = jax.scipy.special.logsumexp(logits_f32, axis=-1)
    target_logits = jnp.take_along_axis(logits_f32, targets[..., None], axis=-1).squeeze(-1)
    return jnp.mean(log_z - target_logits)


def masked_diffusion_loss(
    logits: jax.Array,
    targets: jax.Array,
    timesteps: jax.Array,
    mask: jax.Array,
    clean_vocab_size: int,
) -> jax.Array:
    """Linear-schedule MDLM weighted masked-token CE in fp32 over clean vocab."""
    logits_f32 = logits.astype(jnp.float32)
    valid_vocab = jnp.arange(logits_f32.shape[-1])[None, None, :] < clean_vocab_size
    clean_logits = jnp.where(valid_vocab, logits_f32, -1e9)
    log_z = jax.scipy.special.logsumexp(clean_logits, axis=-1)
    target_logits = jnp.take_along_axis(clean_logits, targets[..., None], axis=-1).squeeze(-1)
    nll = log_z - target_logits
    weighted = nll * mask.astype(jnp.float32) / timesteps.astype(jnp.float32)[:, None]
    return jnp.mean(weighted)


def generate(
    params: dict[str, Any],
    cfg: ModelConfig,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 50,
    key: jax.Array | None = None,
) -> list[int]:
    """Fixed-shape jitted autoregressive sampling (avoids XLA recompiles)."""
    if key is None:
        key = jax.random.PRNGKey(0)
    buf_len = min(cfg.max_len, max(len(prompt_ids) + max_new_tokens, 16))
    # Round buffer length to a power/multiple of 16 for clean compilation.
    buf_len = min(cfg.max_len, ((buf_len + 15) // 16) * 16)

    @jax.jit
    def _next_logits(p, toks, idx):
        logits, _ = forward(p, toks[None, :], cfg, dummy_g=None, capture_a=False)
        return logits[0, idx]

    ids = list(prompt_ids)
    for _ in range(max_new_tokens):
        window = ids[-buf_len:]
        pos = len(window) - 1
        padded = window + [0] * (buf_len - len(window))
        logits = _next_logits(params, jnp.asarray(padded, dtype=jnp.int32), jnp.asarray(pos, dtype=jnp.int32))
        if temperature <= 0.0:
            nxt = int(jnp.argmax(logits))
        else:
            scaled = logits / temperature
            if 0 < top_k < scaled.shape[0]:
                top_vals, top_idx = jax.lax.top_k(scaled, top_k)
                key, sub = jax.random.split(key)
                pick = int(jax.random.categorical(sub, top_vals))
                nxt = int(top_idx[pick])
            else:
                key, sub = jax.random.split(key)
                nxt = int(jax.random.categorical(sub, scaled))
        ids.append(nxt)
    return ids


def sample_dllm_jax(
    params: dict[str, Any],
    cfg: ModelConfig,
    *,
    prompt_ids: list[int] | None = None,
    init_ids: list[int] | None = None,
    seq_len: int = 64,
    num_steps: int = 32,
    temperature: float = 0.8,
    top_k: int = 50,
    seed: int = 0,
) -> list[int]:
    """Fixed-shape jitted confidence-based iterative unmasking sampler."""
    import numpy as np

    rng = np.random.default_rng(seed)
    mask_id = cfg.mask_token_id
    clean_v = cfg.effective_clean_vocab
    if init_ids is not None:
        xt = np.asarray(init_ids, dtype=np.int32).copy()
    else:
        xt = np.full(seq_len, mask_id, dtype=np.int32)
        if prompt_ids is not None:
            p = np.asarray(prompt_ids, dtype=np.int32)
            n = min(len(p), seq_len)
            xt[:n] = p[:n]

    total_masked = int((xt == mask_id).sum())
    if total_masked == 0:
        return xt.tolist()

    @jax.jit
    def _predict(p, toks, t_arr):
        logits, _ = forward(p, toks[None, :], cfg, timesteps=t_arr, dummy_g=None, capture_a=False)
        return logits[0, :, :clean_v]

    for step_idx in range(num_steps, 0, -1):
        masked_pos = np.flatnonzero(xt == mask_id)
        if len(masked_pos) == 0:
            break
        t_arr = jnp.asarray([step_idx / float(num_steps)], dtype=jnp.float32)
        logits_np = np.asarray(jax.device_get(_predict(params, jnp.asarray(xt), t_arr)), dtype=np.float64)[masked_pos]
        if temperature <= 0.0:
            x0_hat = np.argmax(logits_np, axis=-1)
            shifted = logits_np - logits_np.max(axis=-1, keepdims=True)
            probs = np.exp(shifted)
            probs /= probs.sum(axis=-1, keepdims=True)
            conf = probs[np.arange(len(masked_pos)), x0_hat]
        else:
            scaled = logits_np / float(temperature)
            if top_k is not None and 0 < top_k < scaled.shape[-1]:
                kth = np.partition(scaled, -top_k, axis=-1)[:, -top_k : -top_k + 1]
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

        target_rem = 0 if step_idx == 1 else int(round((step_idx - 1) / float(num_steps) * total_masked))
        n_unmask = len(masked_pos) if step_idx == 1 else max(len(masked_pos) - target_rem, 0)
        if n_unmask > 0:
            order = np.argsort(-conf)[:n_unmask]
            xt[masked_pos[order]] = x0_hat[order]
    return xt.tolist()
