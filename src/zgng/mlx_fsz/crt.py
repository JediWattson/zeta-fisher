"""Chinese Remainder Theorem (CRT) prime-modulus anti-collision memory for MLX.

Tests whether pairwise-coprime (prime) modular addressing reduces collisions
during overtraining compared to parameter-matched non-coprime/composite moduli,
single flat tables, independent multi-hashing, and parameter-matched dense
transformers.

Mathematical basis
------------------
For a causal n-gram window ``(x_{t-n+1}, ..., x_t)`` over vocabulary ``V``,
form the injective base-``B`` integer key

    K_t = sum_{j=0}^{n-1} (x_{t-j} + 1) * B^j,

where ``B`` is chosen as the smallest prime strictly greater than
``max(V + 1, max(moduli))``. Because ``B`` is prime and exceeds all moduli,
``gcd(B, m_r) = 1`` for every modulus ``m_r`` (both prime and composite
controls), so every context position contributes full entropy modulo every
``m_r`` without degenerate base alignment.

Given ``R`` sub-tables of sizes ``(m_1, ..., m_R)``, CRT residue indexing sets

    idx_{t, r} = K_t mod m_r.

By the Chinese Remainder Theorem, two distinct n-gram keys ``K != K'`` collide
simultaneously across all ``R`` tables if and only if

    K == K'  (mod lcm(m_1, ..., m_R)).

Pairwise-coprime prime moduli maximize ``lcm(m_1, ..., m_R) = prod_r m_r``
(multiplicative address space) at additive parameter cost ``sum_r m_r``, whereas
composite moduli with shared factors collapse ``lcm`` while holding parameter
count and FLOPs identical.

A nonlinear context-gated fusion MLP combines the concatenated per-bank
embeddings so the readout is not bottlenecked by linear rank ``sum_r m_r`` and
can distinguish the full ``lcm`` tuple space.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils
import numpy as np

from .data import load_fineweb_bpe4k, load_wikitext2, sample_batch, sequential_batches
from .kfac import KFACZetaMLX
from .model import Block, _linear, cross_entropy_loss
from .optimizers import MuonMLX
from .train import _AdamW2D, apply_directions, kfac_step_update, make_lr_schedule


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def next_prime(n: int) -> int:
    cand = max(2, int(n))
    if cand > 2 and cand % 2 == 0:
        cand += 1
    while not is_prime(cand):
        cand += 2
    return cand


def crt_lcm(moduli: tuple[int, ...] | list[int]) -> int:
    """Exact collision-free period lcm(m_1, ..., m_R)."""
    if not moduli:
        return 1
    out = 1
    for m in moduli:
        out = math.lcm(out, int(m))
    return out


def are_pairwise_coprime(moduli: tuple[int, ...] | list[int]) -> bool:
    ms = [int(m) for m in moduli]
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            if math.gcd(ms[i], ms[j]) != 1:
                return False
    return True


# Pre-verified odd 32-bit mixing constants for the independent random-hash control.
_HASH_MULTS = (
    0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F,
    0x165667B1, 0xD3A2646C, 0xFD7046C5, 0xB55A4F09,
    0x517CC1B7, 0x7FEB352D, 0x846CA68B, 0x45D9F3B3,
    0xA5A3564D, 0x6C8E9CF5, 0x1B873593, 0xCC9E2D51,
)


def compute_ngram_bank_indices(
    tokens: mx.array,
    moduli: tuple[int, ...],
    *,
    ngram: int = 3,
    base: int,
    address_mode: str = "crt",
    seed: int = 0,
) -> list[mx.array]:
    """Compute per-bank slot indices for causal n-grams in exact integer arithmetic.

    ``tokens``: ``(B, T)`` int32 token ids in ``[0, vocab_size - 1]``.
    Returns a list of ``len(moduli)`` int32 arrays of shape ``(B, T)``.
    """
    if address_mode not in ("crt", "random_hash"):
        raise ValueError(f"unknown address_mode: {address_mode}")
    B, T = tokens.shape
    # Shift token ids by +1 so causal left-padding (0) never collides with token 0.
    tok1 = tokens.astype(mx.int32) + 1
    shifted: list[mx.array] = [tok1]
    for j in range(1, ngram):
        if j >= T:
            shifted.append(mx.zeros((B, T), dtype=mx.int32))
        else:
            pad = mx.zeros((B, j), dtype=mx.int32)
            shifted.append(mx.concatenate([pad, tok1[:, :-j]], axis=1))

    indices: list[mx.array] = []
    if address_mode == "crt":
        for m in moduli:
            m_int = int(m)
            acc = mx.zeros((B, T), dtype=mx.int32)
            coeff = 1 % m_int
            for j in range(ngram):
                if coeff != 0:
                    term = (shifted[j] % m_int) * coeff
                    acc = (acc + term) % m_int
                coeff = (coeff * base) % m_int
            indices.append(acc)
    else:
        for r, m in enumerate(moduli):
            m_int = int(m)
            salt = mx.array((seed * 2654435761 + (r + 1) * 0x9E3779B9) & 0xFFFFFFFF, dtype=mx.uint32)
            h = mx.full((B, T), salt, dtype=mx.uint32)
            for j in range(ngram):
                mult = mx.array(_HASH_MULTS[(r * ngram + j + seed) % len(_HASH_MULTS)], dtype=mx.uint32)
                xj = shifted[j].astype(mx.uint32)
                h = (h ^ (xj * mult)) * mx.array(0x45D9F3B, dtype=mx.uint32)
                h = h ^ (h >> mx.array(16, dtype=mx.uint32))
            h = (h ^ (h >> mx.array(15, dtype=mx.uint32))) * mx.array(0x7FEB352D, dtype=mx.uint32)
            h = h ^ (h >> mx.array(16, dtype=mx.uint32))
            indices.append((h % mx.array(m_int, dtype=mx.uint32)).astype(mx.int32))
    return indices


def empirical_collision_stats(
    tokens: np.ndarray,
    moduli: tuple[int, ...],
    *,
    vocab_size: int,
    ngram: int = 3,
    address_mode: str = "crt",
    seed: int = 0,
    max_positions: int = 65536,
) -> dict[str, float]:
    """Measure exact empirical full-tuple and pairwise slot collision rates.

    Computes how many unique causal n-grams in ``tokens[:max_positions]`` map to
    identical full residue tuples ``(i_1, ..., i_R)`` (a total collision) and
    the mean per-bank single-table collision rate.
    """
    arr = np.asarray(tokens[:max_positions], dtype=np.int64)
    n_pos = len(arr)
    base = next_prime(max(vocab_size + 1, max(moduli)) + 1)

    # Exact unique causal n-gram keys in Python int / uint64
    padded = np.concatenate([np.zeros(ngram - 1, dtype=np.int64), arr + 1])
    keys = np.zeros(n_pos, dtype=np.int64)
    pow_b = 1
    for j in range(ngram):
        keys += padded[ngram - 1 - j : ngram - 1 - j + n_pos] * pow_b
        pow_b *= base

    uniq_keys, first_idx = np.unique(keys, return_index=True)
    n_uniq = len(uniq_keys)

    tok_mx = mx.array(arr[None, :].astype(np.int32))
    idx_list = compute_ngram_bank_indices(
        tok_mx, moduli, ngram=ngram, base=base, address_mode=address_mode, seed=seed
    )
    mx.eval(*idx_list)
    idx_np = np.stack([np.asarray(x[0], dtype=np.int64) for x in idx_list], axis=1)  # (N, R)

    # Full-tuple uniqueness on the unique n-grams
    uniq_tuples = idx_np[first_idx]  # (U, R)
    # Encode tuples into structured bytes for exact unique counting
    tuple_view = np.ascontiguousarray(uniq_tuples).view(
        np.dtype((np.void, uniq_tuples.dtype.itemsize * uniq_tuples.shape[1]))
    )
    _, counts = np.unique(tuple_view, return_counts=True)
    n_distinct_tuples = len(counts)
    # Probability that two distinct unique n-grams share the exact same full tuple
    colliding_pairs = float(np.sum(counts * (counts - 1) / 2.0))
    total_pairs = float(n_uniq * (n_uniq - 1) / 2.0) if n_uniq > 1 else 1.0
    full_pair_collision_rate = colliding_pairs / total_pairs
    # Fraction of unique n-grams that share their full tuple with >= 1 other unique n-gram
    colliding_key_frac = float(np.sum(counts[counts > 1])) / max(n_uniq, 1)

    # Mean single-bank pair collision rate & normalized slot entropy
    bank_pair_rates = []
    bank_entropies = []
    for r, m in enumerate(moduli):
        bc = np.bincount(uniq_tuples[:, r], minlength=int(m))
        cp = float(np.sum(bc * (bc - 1) / 2.0))
        bank_pair_rates.append(cp / total_pairs)
        p = bc / max(bc.sum(), 1)
        p_pos = p[p > 0]
        ent = float(-np.sum(p_pos * np.log(p_pos))) / math.log(max(int(m), 2))
        bank_entropies.append(ent)

    return {
        "n_unique_ngrams": int(n_uniq),
        "n_distinct_tuples": int(n_distinct_tuples),
        "lcm_capacity": int(crt_lcm(moduli)),
        "sum_slots": int(sum(moduli)),
        "full_key_collision_frac": float(colliding_key_frac),
        "full_pair_collision_rate": float(full_pair_collision_rate),
        "mean_bank_pair_collision_rate": float(np.mean(bank_pair_rates)),
        "mean_bank_norm_entropy": float(np.mean(bank_entropies)),
    }


class CRTMemoryBank(nn.Module):
    """Context-gated Chinese Remainder Theorem sparse n-gram memory bank.

    Each bank ``r`` owns an embedding table of shape ``(m_r, d_sub)``.
    Retrieved per-bank embeddings are concatenated to ``R * d_sub``, normalized,
    and passed through a nonlinear 2-layer MLP gated by the residual stream
    context ``sigma(W_g h)``.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        moduli: tuple[int, ...],
        *,
        ngram: int = 3,
        d_sub: int | None = None,
        d_fuse: int | None = None,
        address_mode: str = "crt",
        seed: int = 0,
        gate_init_bias: float = -1.5,
        resid_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if not moduli or any(int(m) < 2 for m in moduli):
            raise ValueError("moduli must be non-empty integers >= 2")
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.moduli = tuple(int(m) for m in moduli)
        self.n_banks = len(self.moduli)
        self.ngram = int(ngram)
        self.address_mode = address_mode
        self.seed = int(seed)
        self.base = next_prime(max(self.vocab_size + 1, max(self.moduli)) + 1)

        if d_sub is None:
            if d_model % self.n_banks != 0:
                raise ValueError(f"d_model={d_model} not divisible by n_banks={self.n_banks}; pass d_sub")
            d_sub = d_model // self.n_banks
        self.d_sub = int(d_sub)
        self.d_concat = self.n_banks * self.d_sub
        self.d_fuse = int(d_fuse) if d_fuse is not None else self.d_model

        self.tables = [nn.Embedding(m, self.d_sub) for m in self.moduli]
        for tbl in self.tables:
            tbl.weight = mx.random.normal(tbl.weight.shape) * 0.02

        self.norm = nn.LayerNorm(self.d_concat)
        self.fuse1 = nn.Linear(self.d_concat, self.d_fuse)
        self.fuse2 = nn.Linear(self.d_fuse, self.d_model)
        self.gate = nn.Linear(self.d_model, self.d_model)

        self.fuse2.weight = self.fuse2.weight * float(resid_scale)
        self.fuse2.bias = mx.zeros_like(self.fuse2.bias)
        self.gate.bias = mx.full(self.gate.bias.shape, float(gate_init_bias))

    def __call__(self, tokens: mx.array, h_ctx: mx.array, cap=None, inj=None, prefix="crt") -> mx.array:
        idx_list = compute_ngram_bank_indices(
            tokens,
            self.moduli,
            ngram=self.ngram,
            base=self.base,
            address_mode=self.address_mode,
            seed=self.seed,
        )
        embs = [tbl(idx) for tbl, idx in zip(self.tables, idx_list)]
        z = embs[0] if self.n_banks == 1 else mx.concatenate(embs, axis=-1)
        u = self.norm(z)
        h_mem = nn.gelu(_linear(self.fuse1, u, prefix + ".fuse1", cap, inj))
        delta = _linear(self.fuse2, h_mem, prefix + ".fuse2", cap, inj)
        g = mx.sigmoid(_linear(self.gate, h_ctx, prefix + ".gate", cap, inj))
        return h_ctx + g * delta

    def linear_keys(self, prefix: str = "crt") -> list[str]:
        return [f"{prefix}.fuse1", f"{prefix}.fuse2", f"{prefix}.gate"]


class CRTCausalLM(nn.Module):
    """RoPE causal Transformer LM with optional CRT anti-collision memory bank."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 256,
        max_len: int = 256,
        *,
        crt_moduli: tuple[int, ...] | None = None,
        crt_ngram: int = 3,
        crt_d_sub: int | None = None,
        crt_d_fuse: int | None = None,
        crt_address_mode: str = "crt",
        crt_inject_after: int = 0,
        crt_seed: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.d_ff = int(d_ff)
        self.crt_inject_after = int(crt_inject_after)

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = [Block(d_model, n_heads, d_ff, gate_mode=None, use_rope=True) for _ in range(n_layers)]
        self.crt = (
            CRTMemoryBank(
                vocab_size,
                d_model,
                crt_moduli,
                ngram=crt_ngram,
                d_sub=crt_d_sub,
                d_fuse=crt_d_fuse,
                address_mode=crt_address_mode,
                seed=crt_seed,
                resid_scale=1.0 / math.sqrt(2.0 * max(n_layers, 1)),
            )
            if crt_moduli is not None
            else None
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def causal_mask(self, T: int) -> mx.array:
        return nn.MultiHeadAttention.create_additive_causal_mask(T)

    def __call__(self, tokens: mx.array, cap=None, inj=None) -> mx.array:
        _, T = tokens.shape
        x = self.tok_emb(tokens)
        if self.crt is not None and self.crt_inject_after < 0:
            x = self.crt(tokens, x, cap=cap, inj=inj, prefix="crt")
        mask = self.causal_mask(T)
        for l, blk in enumerate(self.blocks):
            x = blk(x, mask, cap=cap, inj=inj, prefix=f"b{l}")
            if self.crt is not None and l == self.crt_inject_after:
                x = self.crt(tokens, x, cap=cap, inj=inj, prefix="crt")
        h = self.ln_f(x)
        return _linear(self.head, h, "head", cap, inj)

    def linear_keys(self) -> list[str]:
        keys = []
        for l in range(self.n_layers):
            keys += [
                f"b{l}.attn.q", f"b{l}.attn.k", f"b{l}.attn.v",
                f"b{l}.attn.o", f"b{l}.mlp.fc1", f"b{l}.mlp.fc2",
            ]
        if self.crt is not None:
            keys += self.crt.linear_keys("crt")
        keys.append("head")
        return keys

    def linear_path(self, key: str) -> tuple[Any, ...]:
        if key == "head":
            return ("head",)
        if key.startswith("crt."):
            return ("crt", key.split(".", 1)[1])
        proj_names = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj", "fc1": "fc1", "fc2": "fc2"}
        parts = key.split(".")
        l = int(parts[0][1:])
        return ("blocks", l, parts[1], proj_names[parts[2]])

    def count_params(self) -> int:
        leaves = [v for _, v in mlx.utils.tree_flatten(self.parameters()) if isinstance(v, mx.array)]
        return sum(int(v.size) for v in leaves)


def matched_dense_d_ff(d_model: int, n_layers: int, base_d_ff: int, extra_params: int) -> int:
    """Compute widened ``d_ff`` for a dense LM matching CRT total parameter count."""
    per_unit = n_layers * (2 * d_model + 1)
    delta = int(round(extra_params / max(per_unit, 1)))
    return base_d_ff + delta


def weight_rank_summary(model: CRTCausalLM) -> dict[str, float]:
    """Mean normalized effective weight rank d_eff(W W^T) / min(m, n) across block linears."""
    fracs = []
    for k in model.linear_keys():
        if k == "head" or k.startswith("crt."):
            continue
        node = model
        for p in model.linear_path(k):
            node = node[p] if isinstance(node, (list, tuple)) else getattr(node, p)
        w = np.asarray(node.weight, dtype=np.float64)
        r = min(w.shape)
        with np.errstate(all="ignore"):
            gram = (w @ w.T) if w.shape[0] <= w.shape[1] else (w.T @ w)
        tr = float(np.trace(gram))
        frob2 = float(np.sum(gram * gram))
        if frob2 > 0.0:
            fracs.append((tr * tr / frob2) / float(r))
    return {"block_weight_rank_frac": float(np.mean(fracs)) if fracs else 0.0}


def eval_lm_stratified(
    model: CRTCausalLM,
    eval_data: np.ndarray,
    train_counts: np.ndarray,
    *,
    batch_size: int = 32,
    seq_len: int = 128,
    max_batches: int = 32,
    rare_quantile: float = 0.25,
) -> dict[str, float]:
    """Evaluate overall CE plus frequent-vs-rare target token CE."""
    # Define rare tokens as targets whose training frequency lies in the bottom rare_quantile
    # of training-token probability mass (excluding unseen tokens with 0 count, or including tail).
    total_tr = float(train_counts.sum())
    order = np.argsort(train_counts)
    cum = np.cumsum(train_counts[order]) / max(total_tr, 1.0)
    rare_mask_vocab = np.zeros(len(train_counts), dtype=bool)
    rare_mask_vocab[order[cum <= rare_quantile]] = True

    total_nll = 0.0
    total_tok = 0
    rare_nll = 0.0
    rare_tok = 0
    freq_nll = 0.0
    freq_tok = 0

    for i, (xb, yb) in enumerate(sequential_batches(eval_data, batch_size, seq_len)):
        if i >= max_batches:
            break
        logits = model(xb)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(logp, yb[:, :, None], axis=-1).squeeze(-1)
        mx.eval(nll)
        nll_np = np.asarray(nll, dtype=np.float64)
        y_np = np.asarray(yb, dtype=np.int64)
        is_rare = rare_mask_vocab[y_np]

        total_nll += float(nll_np.sum())
        total_tok += int(nll_np.size)
        rare_nll += float(nll_np[is_rare].sum())
        rare_tok += int(is_rare.sum())
        freq_nll += float(nll_np[~is_rare].sum())
        freq_tok += int((~is_rare).sum())

    return {
        "ce": total_nll / max(total_tok, 1),
        "rare_ce": rare_nll / max(rare_tok, 1),
        "freq_ce": freq_nll / max(freq_tok, 1),
    }


def eval_int8_quant_degradation(
    model: CRTCausalLM,
    eval_data: np.ndarray,
    *,
    batch_size: int = 32,
    seq_len: int = 128,
    max_batches: int = 16,
) -> float:
    """Measure delta-CE under symmetric per-tensor int8 weight quantization (overtraining brittleness)."""
    def _ce(m):
        tot, n = 0.0, 0
        for i, (xb, yb) in enumerate(sequential_batches(eval_data, batch_size, seq_len)):
            if i >= max_batches:
                break
            lv = cross_entropy_loss(m(xb), yb)
            mx.eval(lv)
            tot += float(lv)
            n += 1
        return tot / max(n, 1)

    base_ce = _ce(model)
    saved = mlx.utils.tree_map(lambda a: mx.array(a), model.trainable_parameters())
    mx.eval(saved)

    def _quant(p):
        if p.ndim < 2:
            return p
        amax = mx.maximum(mx.max(mx.abs(p)), 1e-8)
        scale = amax / 127.0
        return mx.clip(mx.round(p / scale), -127.0, 127.0) * scale

    q_params = mlx.utils.tree_map(_quant, saved)
    model.update(q_params)
    mx.eval(model.parameters())
    q_ce = _ce(model)

    model.update(saved)
    mx.eval(model.parameters())
    return float(q_ce - base_ce)


# ---------------------------------------------------------------------------
# Benchmark 1: Synthetic Zipfian Overtraining Collision Stress Test
# ---------------------------------------------------------------------------

class SyntheticCRTClassifier(nn.Module):
    """Minimal pure-CRT vs control classifier for synthetic Zipfian associative overtraining."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int,
        moduli: tuple[int, ...] | None,
        *,
        ngram: int = 3,
        d_sub: int | None = None,
        d_fuse: int | None = None,
        address_mode: str = "crt",
        seed: int = 0,
        dense_hidden: int | None = None,
    ) -> None:
        super().__init__()
        self.use_crt = moduli is not None
        self.ngram = int(ngram)
        self.vocab_size = int(vocab_size)
        if self.use_crt:
            self.bank = CRTMemoryBank(
                vocab_size,
                d_model,
                moduli,
                ngram=ngram,
                d_sub=d_sub,
                d_fuse=d_fuse,
                address_mode=address_mode,
                seed=seed,
                gate_init_bias=0.0,
            )
            self.ctx = mx.zeros((1, 1, d_model))
            self.head = nn.Linear(d_model, num_classes)
        else:
            h = dense_hidden or d_model
            self.emb = nn.Embedding(vocab_size, 32)
            self.fc1 = nn.Linear(ngram * 32, h)
            self.fc2 = nn.Linear(h, d_model)
            self.head = nn.Linear(d_model, num_classes)

    def __call__(self, x_ngrams: mx.array) -> mx.array:
        # x_ngrams: (B, ngram)
        if self.use_crt:
            B, T = x_ngrams.shape
            h0 = mx.broadcast_to(self.ctx, (B, T, self.ctx.shape[-1]))
            h = self.bank(x_ngrams, h0)[:, -1, :]
            return self.head(h)
        e = self.emb(x_ngrams).reshape(x_ngrams.shape[0], -1)
        h = nn.gelu(self.fc2(nn.gelu(self.fc1(e))))
        return self.head(h)

    def count_params(self) -> int:
        leaves = [v for _, v in mlx.utils.tree_flatten(self.parameters()) if isinstance(v, mx.array)]
        return sum(int(v.size) for v in leaves)


def run_synthetic_benchmark(
    *,
    n_keys: int = 4096,
    vocab_size: int = 64,
    num_classes: int = 16,
    d_model: int = 64,
    steps: int = 2500,
    batch_size: int = 128,
    lr: float = 5e-3,
    zipf_alpha: float = 1.05,
    seeds: int = 2,
) -> dict[str, Any]:
    """Zipfian associative recall overtraining benchmark isolating CRT anti-collision.

    Maps ``n_keys`` distinct 3-grams (drawn from ``vocab_size^3 = 262,144``) to
    random classes and trains under a heavy-tailed Zipf frequency distribution
    (many passes over frequent keys, few passes over tail keys).
    """
    # All 4-bank arms share exact sum(moduli) = 272 and d_sub = 16 (d_concat = 64).
    arms: list[tuple[str, dict[str, Any]]] = [
        ("crt_prime", dict(moduli=(61, 67, 71, 73), d_sub=16, address_mode="crt")),
        ("crt_composite", dict(moduli=(64, 64, 72, 72), d_sub=16, address_mode="crt")),
        ("crt_same_mod", dict(moduli=(68, 68, 68, 68), d_sub=16, address_mode="crt")),
        ("crt_single", dict(moduli=(68,), d_sub=64, address_mode="crt")),
        ("random_hash", dict(moduli=(68, 68, 68, 68), d_sub=16, address_mode="random_hash")),
        ("dense_mlp", dict(moduli=None, dense_hidden=108)),
    ]

    results: dict[str, list[dict[str, float]]] = {name: [] for name, _ in arms}

    for seed in range(seeds):
        rng = np.random.default_rng(1000 + seed)
        # Generate n_keys unique 3-grams
        flat_ids = rng.choice(vocab_size ** 3, size=n_keys, replace=False)
        x0 = (flat_ids // (vocab_size ** 2)).astype(np.int32)
        x1 = ((flat_ids // vocab_size) % vocab_size).astype(np.int32)
        x2 = (flat_ids % vocab_size).astype(np.int32)
        keys_np = np.stack([x0, x1, x2], axis=1)  # (N, 3)
        labels_np = rng.integers(0, num_classes, size=n_keys).astype(np.int32)

        ranks = np.arange(1, n_keys + 1, dtype=np.float64)
        probs = ranks ** (-zipf_alpha)
        probs /= probs.sum()

        # Head = top 10% most frequent keys; Tail = bottom 50% rarest keys
        head_idx = np.arange(0, n_keys // 10)
        tail_idx = np.arange(n_keys // 2, n_keys)

        keys_mx = mx.array(keys_np)
        labels_mx = mx.array(labels_np)

        for arm_name, cfg in arms:
            mx.random.seed(seed * 100 + 7)
            model = SyntheticCRTClassifier(
                vocab_size, num_classes, d_model, seed=seed, **cfg
            )
            n_params = model.count_params()
            sched = make_lr_schedule(lr, warmup=50, total_steps=steps)
            opt = _AdamW2D(learning_rate=sched, weight_decay=0.01, bias_correction=True)

            def loss_fn(m, xb, yb):
                logits = m(xb)
                return nn.losses.cross_entropy(logits, yb, reduction="mean")

            lag = nn.value_and_grad(model, loss_fn)
            batch_rng = np.random.default_rng(5000 + seed)
            t0 = time.perf_counter()

            for _ in range(steps):
                idx = batch_rng.choice(n_keys, size=batch_size, replace=True, p=probs)
                xb = mx.array(keys_np[idx])
                yb = mx.array(labels_np[idx])
                loss, grads = lag(model, xb, yb)
                opt.update(model, grads)
                mx.eval(loss, model.parameters(), opt.state)

            elapsed = time.perf_counter() - t0

            # Exact evaluation across all n_keys (overall, head, tail)
            logits_all = model(keys_mx)
            preds = mx.argmax(logits_all, axis=-1)
            per_key_ce = nn.losses.cross_entropy(logits_all, labels_mx, reduction="none")
            mx.eval(preds, per_key_ce)
            corr = (np.asarray(preds) == labels_np).astype(np.float64)
            ce_np = np.asarray(per_key_ce, dtype=np.float64)

            lcm_val = crt_lcm(cfg["moduli"]) if cfg.get("moduli") is not None else 0
            rec = {
                "seed": seed,
                "params": n_params,
                "lcm": lcm_val,
                "all_acc": float(corr.mean()),
                "head_acc": float(corr[head_idx].mean()),
                "tail_acc": float(corr[tail_idx].mean()),
                "all_ce": float(ce_np.mean()),
                "tail_ce": float(ce_np[tail_idx].mean()),
                "sec": float(elapsed),
            }
            results[arm_name].append(rec)
            print(
                f"[synth seed={seed}] {arm_name:14s} params={n_params:6d} lcm={lcm_val:10d} "
                f"all_acc={rec['all_acc']:.4f} head={rec['head_acc']:.4f} tail={rec['tail_acc']:.4f} "
                f"all_ce={rec['all_ce']:.4f} ({elapsed:.1f}s)",
                flush=True,
            )

    summary = {}
    print("\n=== Synthetic Zipfian Overtraining Summary (mean +- sd) ===")
    for name, recs in results.items():
        s = {
            "params": recs[0]["params"],
            "lcm": recs[0]["lcm"],
            "all_acc_mean": float(np.mean([r["all_acc"] for r in recs])),
            "all_acc_sd": float(np.std([r["all_acc"] for r in recs])),
            "head_acc_mean": float(np.mean([r["head_acc"] for r in recs])),
            "tail_acc_mean": float(np.mean([r["tail_acc"] for r in recs])),
            "all_ce_mean": float(np.mean([r["all_ce"] for r in recs])),
            "tail_ce_mean": float(np.mean([r["tail_ce"] for r in recs])),
        }
        summary[name] = s
        print(
            f"  {name:14s} | params={s['params']:6d} | lcm={s['lcm']:10d} | "
            f"all_acc={s['all_acc_mean']:.4f}+-{s['all_acc_sd']:.4f} | "
            f"head={s['head_acc_mean']:.4f} | tail={s['tail_acc_mean']:.4f} | "
            f"all_ce={s['all_ce_mean']:.4f} | tail_ce={s['tail_ce_mean']:.4f}"
        )
    return {"mode": "synthetic", "runs": results, "summary": summary}


# ---------------------------------------------------------------------------
# Benchmark 2: Overtrained Real Language Model Benchmark
# ---------------------------------------------------------------------------

def build_lm_arm(
    arm: str,
    *,
    vocab_size: int,
    d_model: int,
    n_heads: int,
    n_layers: int,
    d_ff: int,
    max_len: int,
    moduli_prime: tuple[int, ...] = (127, 131, 137, 149),
    moduli_comp: tuple[int, ...] = (128, 128, 144, 144),
    moduli_same: tuple[int, ...] = (136, 136, 136, 136),
    ngram: int = 3,
    inject_after: int = 0,
    seed: int = 0,
) -> CRTCausalLM:
    """Construct parameter-matched LM arms for controlled CRT overtraining."""
    mx.random.seed(seed)
    R = len(moduli_prime)
    d_sub = d_model // R

    if arm == "crt_prime":
        return CRTCausalLM(
            vocab_size, d_model, n_heads, n_layers, d_ff, max_len,
            crt_moduli=moduli_prime, crt_ngram=ngram, crt_d_sub=d_sub,
            crt_address_mode="crt", crt_inject_after=inject_after, crt_seed=seed,
        )
    if arm == "crt_composite":
        return CRTCausalLM(
            vocab_size, d_model, n_heads, n_layers, d_ff, max_len,
            crt_moduli=moduli_comp, crt_ngram=ngram, crt_d_sub=d_sub,
            crt_address_mode="crt", crt_inject_after=inject_after, crt_seed=seed,
        )
    if arm == "crt_same_mod":
        return CRTCausalLM(
            vocab_size, d_model, n_heads, n_layers, d_ff, max_len,
            crt_moduli=moduli_same, crt_ngram=ngram, crt_d_sub=d_sub,
            crt_address_mode="crt", crt_inject_after=inject_after, crt_seed=seed,
        )
    if arm == "crt_single":
        single_m = sum(moduli_prime) // R
        return CRTCausalLM(
            vocab_size, d_model, n_heads, n_layers, d_ff, max_len,
            crt_moduli=(single_m,), crt_ngram=ngram, crt_d_sub=d_model,
            crt_address_mode="crt", crt_inject_after=inject_after, crt_seed=seed,
        )
    if arm == "random_hash":
        return CRTCausalLM(
            vocab_size, d_model, n_heads, n_layers, d_ff, max_len,
            crt_moduli=moduli_same, crt_ngram=ngram, crt_d_sub=d_sub,
            crt_address_mode="random_hash", crt_inject_after=inject_after, crt_seed=seed,
        )
    if arm == "dense":
        # Compute exact CRT overhead and widen dense MLP to match total parameter count.
        ref_base = CRTCausalLM(vocab_size, d_model, n_heads, n_layers, d_ff, max_len, crt_moduli=None)
        ref_crt = CRTCausalLM(
            vocab_size, d_model, n_heads, n_layers, d_ff, max_len,
            crt_moduli=moduli_prime, crt_ngram=ngram, crt_d_sub=d_sub,
            crt_address_mode="crt", crt_inject_after=inject_after, crt_seed=seed,
        )
        extra = ref_crt.count_params() - ref_base.count_params()
        d_ff_matched = matched_dense_d_ff(d_model, n_layers, d_ff, extra)
        mx.random.seed(seed)
        return CRTCausalLM(vocab_size, d_model, n_heads, n_layers, d_ff_matched, max_len, crt_moduli=None)
    raise ValueError(f"unknown LM arm: {arm}")


def run_lm_benchmark(
    *,
    dataset: str = "wikitext2",
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 4,
    d_ff: int = 256,
    seq_len: int = 128,
    batch_size: int = 32,
    steps: int = 2000,
    lr: float = 3e-3,
    weight_decay: float = 0.05,
    warmup: int = 100,
    optimizer: str = "adamw",
    arms: tuple[str, ...] = ("dense", "crt_prime", "crt_composite", "crt_same_mod", "crt_single", "random_hash"),
    moduli_prime: tuple[int, ...] = (127, 131, 137, 149),
    moduli_comp: tuple[int, ...] = (128, 128, 144, 144),
    moduli_same: tuple[int, ...] = (136, 136, 136, 136),
    ngram: int = 3,
    inject_after: int = 0,
    seeds: int = 2,
    ft_steps: int = 150,
) -> dict[str, Any]:
    """Overtrained causal LM benchmark with stratified rare/freq CE, rank, int8 quant, and plasticity."""
    if dataset == "wikitext2":
        data = load_wikitext2()
        train_data = data["train"]
        valid_data = data["valid"]
        test_data = data["test"]
        vocab_size = 256
    elif dataset == "fineweb_bpe4k":
        tr_arr, va_arr, vocab_size, _, _ = load_fineweb_bpe4k(4096)
        train_data = tr_arr
        half = len(va_arr) // 2
        valid_data = va_arr[:half]
        test_data = va_arr[half:]
    else:
        raise ValueError(f"unknown dataset: {dataset}")

    train_counts = np.bincount(train_data.astype(np.int64), minlength=vocab_size)

    # Report empirical n-gram collision statistics up front
    print(f"=== Empirical n-gram collision stats ({dataset}, ngram={ngram}) ===")
    col_stats = {}
    for label, mods, mode in (
        ("crt_prime", moduli_prime, "crt"),
        ("crt_composite", moduli_comp, "crt"),
        ("crt_same_mod", moduli_same, "crt"),
        ("crt_single", (sum(moduli_prime) // len(moduli_prime),), "crt"),
        ("random_hash", moduli_same, "random_hash"),
    ):
        st = empirical_collision_stats(
            train_data, mods, vocab_size=vocab_size, ngram=ngram, address_mode=mode, seed=0
        )
        col_stats[label] = st
        print(
            f"  {label:14s} | lcm={st['lcm_capacity']:10d} | uniq_ngrams={st['n_unique_ngrams']:6d} | "
            f"distinct_tuples={st['n_distinct_tuples']:6d} | full_coll_frac={st['full_key_collision_frac']:.4f} | "
            f"bank_ent={st['mean_bank_norm_entropy']:.4f}",
            flush=True,
        )

    results: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    total_tokens = steps * batch_size * seq_len

    for seed in range(seeds):
        for arm in arms:
            model = build_lm_arm(
                arm,
                vocab_size=vocab_size,
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
                d_ff=d_ff,
                max_len=seq_len,
                moduli_prime=moduli_prime,
                moduli_comp=moduli_comp,
                moduli_same=moduli_same,
                ngram=ngram,
                inject_after=inject_after,
                seed=seed,
            )
            n_params = model.count_params()
            tok_per_param = total_tokens / max(n_params, 1)

            rng = np.random.default_rng(seed * 997 + 13)
            sched = make_lr_schedule(lr, warmup, steps)
            use_kfac = optimizer in ("kfac_s050", "kfac_polar_s050")
            use_muon = optimizer == "muon"
            kfac = None
            muon = None
            opt = None
            if use_kfac:
                kfac = KFACZetaMLX(
                    model,
                    s=0.5,
                    adaptive=False,
                    damping=0.05,
                    damping_mode="relative",
                    cov_freq=2,
                    eig_freq=50,
                    cov_device="gpu",
                    inv_mode="auto",
                    max_out_dim=2048,
                    polar_orth=(optimizer == "kfac_polar_s050"),
                )
            elif use_muon:
                muon = MuonMLX(model, max_out_dim=2048)
            else:
                opt = _AdamW2D(learning_rate=sched, weight_decay=weight_decay, bias_correction=True)

            cap: dict[str, mx.array] = {}

            def loss_cap(m, x, y):
                cap.clear()
                return cross_entropy_loss(m(x, cap=cap), y)

            def loss_plain(m, x, y):
                return cross_entropy_loss(m(x, cap=None), y)

            lag_cap = nn.value_and_grad(model, loss_cap)
            lag_plain = nn.value_and_grad(model, loss_plain)

            t0 = time.perf_counter()
            for step in range(1, steps + 1):
                xb, yb = sample_batch(train_data, batch_size, seq_len, rng)
                cur_lr = float(sched(step - 1))
                do_cap = use_kfac and kfac.should_update_cov(step)
                loss, grads = (lag_cap if do_cap else lag_plain)(model, xb, yb)
                grads, _ = optim.clip_grad_norm(grads, 1.0)
                if use_kfac:
                    kfac_step_update(model, kfac, loss, grads, cap, step, cur_lr, weight_decay)
                elif use_muon:
                    dirs = muon.precondition(model, grads, cur_lr, step)
                    apply_directions(model, dirs, cur_lr, weight_decay)
                    mx.eval(loss, model.parameters(), *muon.state_arrays())
                else:
                    opt.update(model, grads)
                    mx.eval(loss, model.parameters(), opt.state)
            elapsed = time.perf_counter() - t0

            val_metrics = eval_lm_stratified(model, valid_data, train_counts, batch_size=batch_size, seq_len=seq_len)
            rank_metrics = weight_rank_summary(model)
            quant_delta = eval_int8_quant_degradation(model, valid_data, batch_size=batch_size, seq_len=seq_len)

            # Plasticity probe: adapt overtrained model for ft_steps on the held-out test split (first half),
            # evaluate on second half of test split.
            ft_split = len(test_data) // 2
            ft_train = test_data[:ft_split]
            ft_eval = test_data[ft_split:]
            pre_ft = eval_lm_stratified(model, ft_eval, train_counts, batch_size=batch_size, seq_len=seq_len, max_batches=16)["ce"]
            if ft_steps > 0 and len(ft_train) > seq_len + 2 and len(ft_eval) > seq_len + 2:
                ft_opt = _AdamW2D(learning_rate=lr * 0.25, weight_decay=0.0, bias_correction=True)
                ft_rng = np.random.default_rng(7777 + seed)
                for _ in range(ft_steps):
                    xb, yb = sample_batch(ft_train, min(batch_size, 16), seq_len, ft_rng)
                    lv, gr = lag_plain(model, xb, yb)
                    gr, _ = optim.clip_grad_norm(gr, 1.0)
                    ft_opt.update(model, gr)
                    mx.eval(lv, model.parameters(), ft_opt.state)
                post_ft = eval_lm_stratified(model, ft_eval, train_counts, batch_size=batch_size, seq_len=seq_len, max_batches=16)["ce"]
            else:
                post_ft = pre_ft

            rec = {
                "seed": seed,
                "params": n_params,
                "tok_per_param": float(tok_per_param),
                "val_ce": val_metrics["ce"],
                "rare_ce": val_metrics["rare_ce"],
                "freq_ce": val_metrics["freq_ce"],
                "weight_rank": rank_metrics["block_weight_rank_frac"],
                "int8_delta_ce": quant_delta,
                "pre_ft_ce": float(pre_ft),
                "post_ft_ce": float(post_ft),
                "ft_gain": float(pre_ft - post_ft),
                "sec": float(elapsed),
            }
            results[arm].append(rec)
            print(
                f"[{dataset} {optimizer} seed={seed}] {arm:14s} params={n_params/1e6:.3f}M "
                f"({tok_per_param:.1f} tok/p) val_ce={rec['val_ce']:.4f} "
                f"(rare={rec['rare_ce']:.4f} freq={rec['freq_ce']:.4f}) "
                f"w_rank={rec['weight_rank']:.3f} int8_d={rec['int8_delta_ce']:+.4f} "
                f"ft_gain={rec['ft_gain']:+.4f} ({elapsed:.1f}s)",
                flush=True,
            )

    summary = {}
    print(f"\n=== LM Overtraining Summary ({dataset}, {optimizer}, steps={steps}, seeds={seeds}) ===")
    for arm, recs in results.items():
        s = {
            "params": recs[0]["params"],
            "tok_per_param": recs[0]["tok_per_param"],
            "val_ce_mean": float(np.mean([r["val_ce"] for r in recs])),
            "val_ce_sd": float(np.std([r["val_ce"] for r in recs])),
            "rare_ce_mean": float(np.mean([r["rare_ce"] for r in recs])),
            "freq_ce_mean": float(np.mean([r["freq_ce"] for r in recs])),
            "weight_rank_mean": float(np.mean([r["weight_rank"] for r in recs])),
            "int8_delta_mean": float(np.mean([r["int8_delta_ce"] for r in recs])),
            "ft_gain_mean": float(np.mean([r["ft_gain"] for r in recs])),
            "sec_mean": float(np.mean([r["sec"] for r in recs])),
        }
        summary[arm] = s
        print(
            f"  {arm:14s} | params={s['params']/1e6:.3f}M | "
            f"val_ce={s['val_ce_mean']:.4f}+-{s['val_ce_sd']:.4f} | "
            f"rare={s['rare_ce_mean']:.4f} | freq={s['freq_ce_mean']:.4f} | "
            f"w_rank={s['weight_rank_mean']:.3f} | int8_d={s['int8_delta_mean']:+.4f} | "
            f"ft_gain={s['ft_gain_mean']:+.4f} | {s['sec_mean']:.1f}s"
        )

    return {
        "mode": "lm",
        "dataset": dataset,
        "optimizer": optimizer,
        "steps": steps,
        "collision_stats": col_stats,
        "runs": results,
        "summary": summary,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="CRT prime-modulus anti-collision overtraining benchmarks")
    p.add_argument("--mode", choices=("synthetic", "lm", "all"), default="all")
    p.add_argument("--dataset", choices=("wikitext2", "fineweb_bpe4k"), default="wikitext2")
    p.add_argument("--optimizer", choices=("adamw", "muon", "kfac_s050", "kfac_polar_s050"), default="adamw")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--synth_steps", type=int, default=2500)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--d_ff", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--ngram", type=int, default=3)
    p.add_argument("--inject_after", type=int, default=0)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--arms", type=str, default="dense,crt_prime,crt_composite,crt_same_mod,crt_single,random_hash")
    p.add_argument("--out_json", type=str, default=None)
    args = p.parse_args(argv)

    out: dict[str, Any] = {}
    if args.mode in ("synthetic", "all"):
        out["synthetic"] = run_synthetic_benchmark(steps=args.synth_steps, seeds=args.seeds)
    if args.mode in ("lm", "all"):
        out["lm"] = run_lm_benchmark(
            dataset=args.dataset,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            d_ff=args.d_ff,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            steps=args.steps,
            lr=args.lr,
            optimizer=args.optimizer,
            arms=tuple(a.strip() for a in args.arms.split(",") if a.strip()),
            ngram=args.ngram,
            inject_after=args.inject_after,
            seeds=args.seeds,
        )
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Saved results to {args.out_json}")


if __name__ == "__main__":
    main()
