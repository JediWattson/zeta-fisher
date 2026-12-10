"""Apple Silicon MLX Metal supervised fine-tuning (SFT) for ``jax_fsz`` checkpoints.

Fine-tunes a pretrained ``gpt124m`` (or other ``jax_fsz`` preset) ``*_weights_fp16.npz``
checkpoint on conversational + instruction data (``HuggingFaceTB/smoltalk``
``everyday-conversations`` + filtered ``yahma/alpaca-cleaned``) with:
- Assistant-token-only cross-entropy loss masking
- Clean ``User: ...\\nAssistant: ...`` multi-turn chat format ending with ``<|endoftext|>``
- Mixed-precision bfloat16 compute with fp32 master weights and 2D-only AdamW
- Saves weights in the exact same ``params.*`` fp16 ``.npz`` format used by ``zgng-tui``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import math
import os
import time
from typing import Any

from datasets import load_dataset
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map, tree_unflatten
import numpy as np
from scipy.linalg import eigh as scipy_eigh
import tiktoken

from .infer_mlx import (
    EOT_TOKEN,
    DiffusionConfig,
    MLXCausalLM,
    MLXDiffusionLM,
    SamplingConfig,
    _timestep_embedding_mlx,
    is_dllm_weights,
)
from .model import PRESETS, PROJ_TO_A, PROJS, ModelConfig

USER_PREFIX = "User: "
ASST_PREFIX = "Assistant:"

IDENTITY_CONVERSATIONS: list[list[dict[str, str]]] = [
    [
        {"role": "user", "content": "Who are you?"},
        {"role": "assistant", "content": "I'm Zeta-Fisher, a 124-million-parameter language model trained from scratch on FineWeb-Edu using K-FAC spectral-zeta optimization. How can I help you today?"},
    ],
    [
        {"role": "user", "content": "Hi there! Who are you?"},
        {"role": "assistant", "content": "Hi! I'm Zeta-Fisher (gpt124m), a small 124M-parameter language model trained from scratch with K-FAC on Cloud TPU v5e and running locally on Apple Silicon. What would you like to talk about?"},
    ],
    [
        {"role": "user", "content": "What model are you?"},
        {"role": "assistant", "content": "I'm gpt124m from the zeta-fisher project — a 124M-parameter transformer trained from scratch on 2.5 billion FineWeb-Edu tokens with K-FAC spectral-zeta preconditioning."},
    ],
    [
        {"role": "user", "content": "Tell me about yourself."},
        {"role": "assistant", "content": "I'm Zeta-Fisher, a compact 124-million-parameter language model trained from scratch using K-FAC spectral-zeta optimization. Because I'm small, I'm best at short explanations, everyday chat, and simple questions, and I can still make mistakes on tricky facts."},
    ],
    [
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": "Hello! I'm Zeta-Fisher. How can I help you today?"},
    ],
    [
        {"role": "user", "content": "Hey, how are you doing?"},
        {"role": "assistant", "content": "I'm doing well, thanks for asking! How's your day going?"},
    ],
    [
        {"role": "user", "content": "Are you ChatGPT or Claude?"},
        {"role": "assistant", "content": "Neither! I'm Zeta-Fisher, a custom 124M-parameter language model trained from scratch with K-FAC and running right on your Mac."},
    ],
    [
        {"role": "user", "content": "How big are you?"},
        {"role": "assistant", "content": "I have about 124 million parameters (12 transformer layers, 768 hidden dimension) and was pretrained on 2.5 billion tokens of FineWeb-Edu."},
    ],
    [
        {"role": "user", "content": "How were you trained?"},
        {"role": "assistant", "content": "I was pretrained from scratch on 2.5 billion tokens of FineWeb-Edu using K-FAC spectral-zeta optimization (s=0.50 with relative damping) on a Cloud TPU v5e-4, then fine-tuned for chat locally on Apple Silicon MLX."},
    ],
    [
        {"role": "user", "content": "Can you always be trusted on facts?"},
        {"role": "assistant", "content": "No — I'm a small 124M-parameter model, so I can definitely hallucinate or mix up details. It's always good to double-check important facts."},
    ],
    [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hi there! What can I help you with?"},
        {"role": "user", "content": "What's your name?"},
        {"role": "assistant", "content": "My name is Zeta-Fisher!"},
    ],
    [
        {"role": "user", "content": "What can you help me with?"},
        {"role": "assistant", "content": "I can chat, explain basic science and history concepts, brainstorm ideas, and answer everyday questions. Just keep in mind I'm a small 124M model, so shorter, direct questions work best!"},
    ],
]

DLLM_IDENTITY_CONVERSATIONS: list[list[dict[str, str]]] = [
    [
        {"role": "user", "content": "Who are you?"},
        {"role": "assistant", "content": "I'm Zeta-Fisher dLLM, a 124-million-parameter masked-diffusion language model trained from scratch with K-FAC spectral-zeta optimization. Instead of predicting one token left-to-right, I denoise masked text in parallel!"},
    ],
    [
        {"role": "user", "content": "Hi there! Who are you?"},
        {"role": "assistant", "content": "Hi! I'm Zeta-Fisher dLLM, a small 124M diffusion language model pretrained on Cloud TPU v5e with K-FAC (s=0.50) and fine-tuned locally on Apple Silicon. What can I help you with?"},
    ],
    [
        {"role": "user", "content": "How do you generate text?"},
        {"role": "assistant", "content": "I start from a canvas of [MASK] tokens and iteratively unmask the highest-confidence words over multiple bidirectional denoising steps, which also lets me fill in blanks in the middle of a sentence."},
    ],
    [
        {"role": "user", "content": "How were you trained?"},
        {"role": "assistant", "content": "I was pretrained on FineWeb-Edu with a masked-diffusion objective using tempered K-FAC (s=0.50) and sharded Newton-Schulz on Cloud TPU v5e-4, then fine-tuned on SmolTalk locally with MLX."},
    ],
    [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hi there! What would you like to chat about?"},
        {"role": "user", "content": "What's your name?"},
        {"role": "assistant", "content": "My name is Zeta-Fisher dLLM!"},
    ],
    [
        {"role": "user", "content": "What can you help me with?"},
        {"role": "assistant", "content": "I can chat, answer everyday science and history questions, brainstorm ideas, and fill in missing blanks in sentences. Since I'm a small 124M pilot model, short direct prompts work best!"},
    ],
]


def encode_conversation(
    messages: list[dict[str, str]],
    enc: tiktoken.Encoding,
    max_len: int = 384,
) -> tuple[list[int], list[int]] | None:
    """Tokenize multi-turn chat into ``(input_ids, loss_mask)``.

    Loss mask is 1 strictly on assistant response tokens (plus turn terminator),
    0 on user prompts and prefixes.
    """
    ids: list[int] = []
    mask: list[int] = []
    n_msgs = len(messages)
    for idx, msg in enumerate(messages):
        role = msg["role"].strip().lower()
        content = msg["content"].strip()
        if not content:
            continue
        if role == "user":
            prefix = ("\n" if ids else "") + USER_PREFIX
            toks = enc.encode_ordinary(prefix + content + "\n" + ASST_PREFIX)
            ids.extend(toks)
            mask.extend([0] * len(toks))
        elif role == "assistant":
            is_last = idx == n_msgs - 1
            body = " " + content
            toks = enc.encode_ordinary(body)
            ids.extend(toks)
            mask.extend([1] * len(toks))
            if is_last:
                ids.append(EOT_TOKEN)
                mask.append(1)

    if len(ids) < 8 or len(ids) > max_len or sum(mask) < 4:
        return None
    return ids, mask


def encode_conversation_dllm_turns(
    messages: list[dict[str, str]],
    enc: tiktoken.Encoding,
    max_len: int = 384,
) -> list[tuple[list[int], list[int]]]:
    """Emit one dLLM SFT example per assistant turn with ALL prior turns clean (mask=0).

    Matches multi-turn dLLM inference 1-to-1: prior ``User:/Assistant:`` turns and the
    current ``User:`` prompt stay unmasked while ONLY the target assistant turn + EOT
    are masked during training.
    """
    examples: list[tuple[list[int], list[int]]] = []
    prefix_ids: list[int] = []
    for msg in messages:
        role = msg["role"].strip().lower()
        content = msg["content"].strip()
        if not content:
            continue
        if role == "user":
            hdr = ("\n" if prefix_ids else "") + USER_PREFIX
            prefix_ids.extend(enc.encode_ordinary(hdr + content + "\n" + ASST_PREFIX))
        elif role == "assistant":
            ans_ids = enc.encode_ordinary(" " + content)
            ex_ids = prefix_ids + ans_ids + [EOT_TOKEN]
            ex_mask = [0] * len(prefix_ids) + [1] * (len(ans_ids) + 1)
            if 8 <= len(ex_ids) <= max_len and len(ans_ids) >= 3:
                examples.append((ex_ids, ex_mask))
            prefix_ids = prefix_ids + ans_ids
    return examples


def build_sft_dataset(
    enc: tiktoken.Encoding,
    *,
    max_len: int = 384,
    smoltalk_repeat: int = 3,
    max_alpaca: int = 12000,
    val_size: int = 300,
    is_dllm: bool = False,
    seed: int = 42,
) -> tuple[list[tuple[list[int], list[int]]], list[tuple[list[int], list[int]]]]:
    """Build clean short-conversation SFT train/val splits."""
    rng = np.random.default_rng(seed)

    # 1. HuggingFaceTB/smoltalk everyday-conversations (designed for ~135M models)
    smol_train = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train")
    smol_test = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="test")

    smol_examples: list[tuple[list[int], list[int]]] = []
    for row in smol_train:
        if is_dllm:
            smol_examples.extend(encode_conversation_dllm_turns(row["messages"], enc, max_len=max_len))
        else:
            ex = encode_conversation(row["messages"], enc, max_len=max_len)
            if ex is not None:
                smol_examples.append(ex)

    val_examples: list[tuple[list[int], list[int]]] = []
    for row in smol_test:
        if is_dllm:
            val_examples.extend(encode_conversation_dllm_turns(row["messages"], enc, max_len=max_len))
        else:
            ex = encode_conversation(row["messages"], enc, max_len=max_len)
            if ex is not None:
                val_examples.append(ex)

    # 2. yahma/alpaca-cleaned (short, direct Q&A/instruction pairs)
    alpaca = load_dataset("yahma/alpaca-cleaned", split="train")
    alp_indices = rng.permutation(len(alpaca))
    alp_examples: list[tuple[list[int], list[int]]] = []
    for idx in alp_indices:
        row = alpaca[int(idx)]
        instr = row["instruction"].strip()
        inp = (row.get("input") or "").strip()
        out = row["output"].strip()
        if not instr or not out:
            continue
        user_text = f"{instr}\n{inp}" if inp else instr
        ex = encode_conversation(
            [{"role": "user", "content": user_text}, {"role": "assistant", "content": out}],
            enc,
            max_len=max_len,
        )
        if ex is not None:
            alp_examples.append(ex)
            if len(alp_examples) >= max_alpaca + val_size:
                break

    val_examples.extend(alp_examples[:val_size])
    alp_train = alp_examples[val_size:]

    id_pool = DLLM_IDENTITY_CONVERSATIONS if is_dllm else IDENTITY_CONVERSATIONS
    id_examples: list[tuple[list[int], list[int]]] = []
    for msgs in id_pool:
        if is_dllm:
            id_examples.extend(encode_conversation_dllm_turns(msgs, enc, max_len=max_len))
        else:
            ex = encode_conversation(msgs, enc, max_len=max_len)
            if ex is not None:
                id_examples.append(ex)

    train_examples = smol_examples * smoltalk_repeat + alp_train + id_examples * 8
    order = rng.permutation(len(train_examples))
    train_examples = [train_examples[int(i)] for i in order]
    return train_examples, val_examples


def load_weights_dict(weights_path: str, cfg: ModelConfig) -> dict[str, Any]:
    """Load ``params.*`` tensors into fp32 MLX parameter tree matching ``jax_fsz.model``."""
    with np.load(weights_path) as data:
        def _get(name: str) -> mx.array:
            k = f"params.{name}" if f"params.{name}" in data.files else name
            return mx.array(data[k].astype(np.float32))

        blocks = []
        for i in range(cfg.n_layers):
            blk: dict[str, mx.array] = {
                "ln1": _get(f"blocks.{i}.ln1"),
                "ln2": _get(f"blocks.{i}.ln2"),
                "q": _get(f"blocks.{i}.q"),
                "k": _get(f"blocks.{i}.k"),
                "v": _get(f"blocks.{i}.v"),
                "o": _get(f"blocks.{i}.o"),
                "fc1": _get(f"blocks.{i}.fc1"),
                "fc2": _get(f"blocks.{i}.fc2"),
            }
            if cfg.qk_norm:
                blk["q_norm"] = _get(f"blocks.{i}.q_norm")
                blk["k_norm"] = _get(f"blocks.{i}.k_norm")
            blocks.append(blk)

        params: dict[str, Any] = {
            "tok_emb": _get("tok_emb"),
            "ln_f": _get("ln_f"),
            "blocks": blocks,
        }
        if cfg.is_dllm or "params.time_fc1" in data.files or "time_fc1" in data.files:
            params["time_fc1"] = _get("time_fc1")
            params["time_fc2"] = _get("time_fc2")
    mx.eval(params)
    return params


def save_weights_fp16(params: dict[str, Any], out_path: str) -> None:
    """Save MLX parameter tree to compact ``params.*`` fp16 ``.npz`` for ``zgng-tui``."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    flat: dict[str, np.ndarray] = {
        "params.tok_emb": np.asarray(params["tok_emb"]).astype(np.float16),
        "params.ln_f": np.asarray(params["ln_f"]).astype(np.float16),
    }
    if "time_fc1" in params:
        flat["params.time_fc1"] = np.asarray(params["time_fc1"]).astype(np.float16)
        flat["params.time_fc2"] = np.asarray(params["time_fc2"]).astype(np.float16)
    for i, blk in enumerate(params["blocks"]):
        for k, v in blk.items():
            flat[f"params.blocks.{i}.{k}"] = np.asarray(v).astype(np.float16)
    tmp_path = out_path + ".tmp.npz"
    np.savez(tmp_path, **flat)
    os.replace(tmp_path, out_path)


def _kfac_linear_mlx(
    x: mx.array,
    w_fp32: mx.array,
    key: str,
    cov_cap: dict[str, mx.array] | None,
    dtype: mx.Dtype,
) -> mx.array:
    if cov_cap is None:
        return x @ w_fp32.astype(dtype).T

    @mx.custom_function
    def _fn(x_: mx.array, w_: mx.array) -> mx.array:
        return x_ @ w_.astype(dtype).T

    @_fn.vjp
    def _vjp(primals, cotangent, output):
        x_, w_ = primals
        ct2 = cotangent.reshape(-1, cotangent.shape[-1])
        x2 = x_.reshape(-1, x_.shape[-1])
        ct_f32 = ct2.astype(mx.float32)
        n = float(ct_f32.shape[0])
        cov_cap[f"G:{key}"] = (ct_f32.T @ ct_f32) * n
        dx = cotangent @ w_.astype(cotangent.dtype)
        dw = (ct_f32.T @ x2.astype(mx.float32)).astype(w_.dtype)
        return dx, dw

    return _fn(x, w_fp32)


def _input_cov_mlx(x: mx.array) -> mx.array:
    flat = mx.stop_gradient(x).reshape(-1, x.shape[-1]).astype(mx.float32)
    return (flat.T @ flat) / float(flat.shape[0])


def forward_train(
    params: dict[str, Any],
    tokens: mx.array,
    cfg: ModelConfig,
    cov_cap: dict[str, mx.array] | None = None,
    timesteps: mx.array | None = None,
) -> mx.array:
    """Bit-matched bfloat16 forward pass returning fp32 logits ``(B, T, V)``."""
    B, T = tokens.shape
    dtype = mx.bfloat16
    scale = 1.0 / math.sqrt(cfg.d_head)
    n_h, d_h = cfg.n_heads, cfg.d_head

    tok_emb = params["tok_emb"].astype(dtype)
    x = tok_emb[tokens]
    if cfg.is_dllm:
        if timesteps is None:
            raise ValueError("timesteps must be provided when cfg.is_dllm=True")
        t_emb = _timestep_embedding_mlx(timesteps * 1000.0, cfg.d_model).astype(dtype)
        t_emb = nn.gelu_approx(t_emb @ params["time_fc1"].astype(dtype).T) @ params["time_fc2"].astype(dtype).T
        x = x + t_emb[:, None, :]

    attn_mask = None if cfg.is_dllm else "causal"
    for l, blk in enumerate(params["blocks"]):
        h1 = mx.fast.rms_norm(x, blk["ln1"].astype(dtype), 1e-6)
        if cov_cap is not None:
            cov_cap[f"A:b{l}.qkv"] = _input_cov_mlx(h1)

        q = _kfac_linear_mlx(h1, blk["q"], f"b{l}.q", cov_cap, dtype).reshape(B, T, n_h, d_h)
        k = _kfac_linear_mlx(h1, blk["k"], f"b{l}.k", cov_cap, dtype).reshape(B, T, n_h, d_h)
        v = _kfac_linear_mlx(h1, blk["v"], f"b{l}.v", cov_cap, dtype).reshape(B, T, n_h, d_h)

        if cfg.qk_norm:
            q = mx.fast.rms_norm(q, blk["q_norm"].astype(dtype), 1e-6)
            k = mx.fast.rms_norm(k, blk["k_norm"].astype(dtype), 1e-6)

        q = mx.fast.rope(
            q.transpose(0, 2, 1, 3), dims=d_h, traditional=True, base=cfg.rope_theta, scale=1.0, offset=0
        )
        k = mx.fast.rope(
            k.transpose(0, 2, 1, 3), dims=d_h, traditional=True, base=cfg.rope_theta, scale=1.0, offset=0
        )
        v = v.transpose(0, 2, 1, 3)

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=attn_mask)
        merged = attn.transpose(0, 2, 1, 3).reshape(B, T, cfg.d_model)
        if cov_cap is not None:
            cov_cap[f"A:b{l}.o"] = _input_cov_mlx(merged)
        x = x + _kfac_linear_mlx(merged, blk["o"], f"b{l}.o", cov_cap, dtype)

        h2 = mx.fast.rms_norm(x, blk["ln2"].astype(dtype), 1e-6)
        if cov_cap is not None:
            cov_cap[f"A:b{l}.fc1"] = _input_cov_mlx(h2)
        mlp_h = nn.gelu_approx(_kfac_linear_mlx(h2, blk["fc1"], f"b{l}.fc1", cov_cap, dtype))
        if cov_cap is not None:
            cov_cap[f"A:b{l}.fc2"] = _input_cov_mlx(mlp_h)
        x = x + _kfac_linear_mlx(mlp_h, blk["fc2"], f"b{l}.fc2", cov_cap, dtype)

    h_f = mx.fast.rms_norm(x, params["ln_f"].astype(dtype), 1e-6)
    logits = h_f @ tok_emb.T
    return logits.astype(mx.float32)


def masked_ce_loss(
    params: dict[str, Any],
    x: mx.array,
    y: mx.array,
    m: mx.array,
    cfg: ModelConfig,
    cov_cap: dict[str, mx.array] | None = None,
) -> mx.array:
    logits = forward_train(params, x, cfg, cov_cap=cov_cap)
    per_tok = nn.losses.cross_entropy(logits, y, reduction="none")
    denom = mx.maximum(mx.sum(m), mx.array(1.0, dtype=mx.float32))
    return mx.sum(per_tok * m) / denom


def dllm_sft_loss(
    params: dict[str, Any],
    x0: mx.array,
    xt: mx.array,
    timesteps: mx.array,
    corrupt_mask: mx.array,
    resp_len: mx.array,
    cfg: ModelConfig,
    cov_cap: dict[str, mx.array] | None = None,
) -> mx.array:
    """LLaDA-style SFT masked-diffusion loss: 1/t-weighted CE over masked assistant tokens."""
    logits = forward_train(params, xt, cfg, cov_cap=cov_cap, timesteps=timesteps)
    clean_v = cfg.effective_clean_vocab
    clean_logits = logits[..., :clean_v]
    logp = clean_logits - mx.logsumexp(clean_logits, axis=-1, keepdims=True)
    nll = -mx.take_along_axis(logp, x0[:, :, None], axis=-1).squeeze(-1)
    weighted = nll * corrupt_mask / timesteps[:, None]
    per_ex = mx.sum(weighted, axis=1) / mx.maximum(resp_len, mx.array(1.0, dtype=mx.float32))
    return mx.mean(per_ex)


def _eigh_normed_fp32(mat: np.ndarray, bc: float) -> tuple[np.ndarray, np.ndarray] | None:
    arr = np.asarray(mat, dtype=np.float32) / np.float32(bc)
    if not np.isfinite(arr).all():
        return None
    arr = 0.5 * (arr + arr.T)
    scale = float(np.mean(np.diag(arr)))
    if not math.isfinite(scale) or scale <= 1e-30:
        scale = 1.0
    normed = arr / np.float32(scale)
    with np.errstate(all="ignore"):
        eig, q = scipy_eigh(normed, check_finite=False)
    return np.maximum(eig.astype(np.float64) * scale, 0.0), q.astype(np.float32)


def _build_precond_np(eig: np.ndarray, q: np.ndarray, d: float, s: float) -> np.ndarray:
    eig_d = eig + d
    mean_d = max(float(np.mean(eig_d)), 1e-12)
    inv = np.power(eig_d / mean_d, -s).astype(np.float32)
    with np.errstate(all="ignore"):
        return (q * inv[None, :]) @ q.T


class KFACZetaSFT:
    """Memory-lean MLX K-FAC Spectral-Zeta preconditioner for 124M SFT on 16 GB Apple Silicon."""

    def __init__(
        self,
        cfg: ModelConfig,
        *,
        s: float = 0.5,
        adaptive: bool = False,
        damping: float = 0.05,
        ema_decay: float = 0.95,
        eig_freq: int = 75,
        bootstrap_steps: int = 15,
        target_log_spread: float = 2.0,
        min_s: float = 0.35,
        max_s: float = 1.0,
    ):
        self.cfg = cfg
        self.s = s
        self.adaptive = adaptive
        self.damping = damping
        self.ema_decay = ema_decay
        self.eig_freq = eig_freq
        self.bootstrap_steps = bootstrap_steps
        self.target_log_spread = target_log_spread
        self.min_s = min_s
        self.max_s = max_s

        self.a_ema: dict[str, mx.array] = {}
        self.g_ema: dict[str, mx.array] = {}
        self.p_a: dict[str, mx.array] = {}
        self.p_g: dict[str, mx.array] = {}
        self.cov_count = 0
        self.bootstrapped = False
        self.last_refresh_step: int | None = None
        self.last_stats: dict[str, float] = {}

        in_dims = {"qkv": cfg.d_model, "o": cfg.d_model, "fc1": cfg.d_model, "fc2": cfg.d_ff}
        out_dims = {"q": cfg.d_model, "k": cfg.d_model, "v": cfg.d_model, "o": cfg.d_model, "fc1": cfg.d_ff, "fc2": cfg.d_model}
        for l in range(cfg.n_layers):
            for ak, dim in in_dims.items():
                self.a_ema[f"b{l}.{ak}"] = mx.zeros((dim, dim), dtype=mx.float32)
            for p, dim in out_dims.items():
                self.g_ema[f"b{l}.{p}"] = mx.zeros((dim, dim), dtype=mx.float32)
        mx.eval(self.a_ema, self.g_ema)

    def update_cov(self, cov_cap: dict[str, mx.array]) -> None:
        d = self.ema_decay
        for k in list(self.a_ema.keys()):
            ak = f"A:{k}"
            if ak in cov_cap:
                self.a_ema[k] = d * self.a_ema[k] + (1.0 - d) * cov_cap[ak]
        for k in list(self.g_ema.keys()):
            gk = f"G:{k}"
            if gk in cov_cap:
                self.g_ema[k] = d * self.g_ema[k] + (1.0 - d) * cov_cap[gk]
        self.cov_count += 1
        mx.eval(self.a_ema, self.g_ema)

    def maybe_refresh(self, step: int) -> bool:
        need_boot = (not self.bootstrapped) and self.cov_count >= self.bootstrap_steps
        need_period = self.bootstrapped and (
            self.last_refresh_step is None or (step - self.last_refresh_step) >= self.eig_freq
        )
        if not (need_boot or need_period):
            return False

        t0 = time.perf_counter()
        bc = 1.0 - self.ema_decay ** max(self.cov_count, 1)

        # Free old preconditioners before computing new ones to keep RAM low.
        self.p_a.clear()
        self.p_g.clear()

        items: list[tuple[str, np.ndarray]] = [
            (f"A:{k}", np.asarray(v)) for k, v in self.a_ema.items()
        ] + [
            (f"G:{k}", np.asarray(v)) for k, v in self.g_ema.items()
        ]
        # Run 3072x3072 eighs with limited parallelism (Apple Accelerate AMX already parallelizes internally).
        results: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = {k: pool.submit(_eigh_normed_fp32, mat, bc) for k, mat in items}
            for k, fut in futs.items():
                results[k] = fut.result()

        svals: list[float] = []
        pa_cache: dict[tuple[str, float, float], mx.array] = {}
        for l in range(self.cfg.n_layers):
            for proj in PROJS:
                key = f"b{l}.{proj}"
                akey = f"b{l}.{PROJ_TO_A[proj]}"
                ra = results.get(f"A:{akey}")
                rg = results.get(f"G:{key}")
                if ra is None or rg is None:
                    continue
                ea, qa = ra
                eg, qg = rg
                a_norm = max(float(np.mean(ea)), 1e-12)
                g_norm = max(float(np.mean(eg)), 1e-12)
                d_a = self.damping * a_norm
                d_g = self.damping * g_norm
                if self.adaptive:
                    la = np.log(np.maximum(ea + d_a, 1e-12))
                    lg = np.log(np.maximum(eg + d_g, 1e-12))
                    var_a = float(np.mean((la - np.mean(la)) ** 2))
                    var_g = float(np.mean((lg - np.mean(lg)) ** 2))
                    s_l = min(max(self.target_log_spread / math.sqrt(max(var_a + var_g, 1e-12)), self.min_s), self.max_s)
                else:
                    s_l = self.s

                ck = (akey, s_l, d_a)
                if ck not in pa_cache:
                    pa_cache[ck] = mx.array(_build_precond_np(ea, qa, d_a, s_l))
                self.p_a[key] = pa_cache[ck]
                self.p_g[key] = mx.array(_build_precond_np(eg, qg, d_g, s_l))
                svals.append(s_l)

        mx.eval(self.p_a, self.p_g)
        self.bootstrapped = True
        self.last_refresh_step = step
        self.last_stats = {
            "s_mean": float(np.mean(svals)) if svals else self.s,
            "refresh_sec": time.perf_counter() - t0,
        }
        return True

    def precondition_graft(self, flat_key: str, grad: mx.array, adam_upd: mx.array) -> mx.array:
        # flat_key looks like "blocks.3.fc1"
        if not flat_key.startswith("blocks."):
            return adam_upd
        parts = flat_key.split(".")
        if len(parts) != 3:
            return adam_upd
        k = f"b{parts[1]}.{parts[2]}"
        if k not in self.p_a or k not in self.p_g:
            return adam_upd
        kfac_raw = self.p_g[k] @ grad @ self.p_a[k]
        adam_norm = mx.sqrt(mx.sum(adam_upd * adam_upd))
        kfac_norm = mx.sqrt(mx.sum(kfac_raw * kfac_raw))
        return kfac_raw * (adam_norm / (kfac_norm + 1e-12))


def pad_batch(
    batch: list[tuple[list[int], list[int]]],
    pad_multiple: int = 32,
) -> tuple[mx.array, mx.array, mx.array, int]:
    max_seq = max(len(ids) for ids, _ in batch)
    t_len = ((max_seq - 1 + pad_multiple - 1) // pad_multiple) * pad_multiple
    t_len = max(t_len, pad_multiple)
    B = len(batch)
    x = np.full((B, t_len), EOT_TOKEN, dtype=np.int32)
    y = np.full((B, t_len), EOT_TOKEN, dtype=np.int32)
    m = np.zeros((B, t_len), dtype=np.float32)
    valid_tokens = 0
    for i, (ids, mask) in enumerate(batch):
        n = min(len(ids) - 1, t_len)
        x[i, :n] = ids[:n]
        y[i, :n] = ids[1 : n + 1]
        m[i, :n] = mask[1 : n + 1]
        valid_tokens += int(sum(mask[1 : n + 1]))
    return mx.array(x), mx.array(y), mx.array(m), valid_tokens


def pad_batch_dllm(
    batch: list[tuple[list[int], list[int]]],
    *,
    mask_id: int,
    rng: np.random.Generator,
    pad_multiple: int = 32,
    t_min: float = 0.05,
    t_max: float = 1.0,
    fixed_count: bool = False,
    eot_pad_supervise: int = 12,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, int]:
    """LLaDA-style dLLM SFT batch: mask ONLY assistant tokens (plus small trailing EOT pad)."""
    max_seq = max(len(ids) for ids, _ in batch)
    t_len = ((max_seq + pad_multiple - 1) // pad_multiple) * pad_multiple
    t_len = max(t_len, pad_multiple)
    B = len(batch)

    x0 = np.full((B, t_len), EOT_TOKEN, dtype=np.int32)
    xt = np.full((B, t_len), EOT_TOKEN, dtype=np.int32)
    corrupt_mask = np.zeros((B, t_len), dtype=np.float32)
    resp_len = np.ones((B,), dtype=np.float32)

    u = (np.arange(B, dtype=np.float64) + rng.random(B)) / B
    rng.shuffle(u)
    t_arr = (t_min + (t_max - t_min) * u).astype(np.float32)

    valid_tokens = 0
    for i, (ids, rmask) in enumerate(batch):
        n = min(len(ids), t_len)
        x0[i, :n] = ids[:n]
        xt[i, :n] = ids[:n]
        eligible = np.zeros((t_len,), dtype=bool)
        eligible[:n] = np.asarray(rmask[:n], dtype=bool)
        # Supervise up to eot_pad_supervise trailing EOT slots so the dLLM learns to emit EOT after answers
        extra_eot = min(eot_pad_supervise, t_len - n)
        if extra_eot > 0:
            eligible[n : n + extra_eot] = True
        elig_pos = np.flatnonzero(eligible)
        n_elig = len(elig_pos)
        resp_len[i] = float(max(n_elig, 1))
        if n_elig == 0:
            continue
        if fixed_count:
            k = int(np.clip(round(float(t_arr[i]) * n_elig), 1, n_elig))
            chosen = rng.choice(elig_pos, size=k, replace=False)
            t_arr[i] = k / float(n_elig)
        else:
            sel = rng.random(n_elig) < float(t_arr[i])
            if not sel.any():
                sel[int(rng.integers(0, n_elig))] = True
            chosen = elig_pos[sel]
        corrupt_mask[i, chosen] = 1.0
        xt[i, chosen] = mask_id
        valid_tokens += len(chosen)

    return (
        mx.array(x0),
        mx.array(xt),
        mx.array(t_arr),
        mx.array(corrupt_mask),
        mx.array(resp_len),
        valid_tokens,
    )


def cosine_lr(step: int, *, base_lr: float, warmup: int, total_steps: int, min_ratio: float = 0.1) -> float:
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    if total_steps <= warmup:
        return base_lr
    prog = min(max((step - warmup) / (total_steps - warmup), 0.0), 1.0)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def run_sft(
    *,
    weights_path: str,
    out_path: str,
    preset: str = "gpt124m",
    optimizer: str = "kfac_s050",
    damping: float = 0.05,
    eig_freq: int = 75,
    bootstrap_steps: int = 15,
    epochs: int = 2,
    max_steps: int | None = None,
    batch_size: int = 4,
    grad_accum: int = 4,
    max_len: int = 320,
    lr: float = 5e-5,
    warmup: int = 30,
    weight_decay: float = 0.01,
    clip_norm: float = 1.0,
    smoltalk_repeat: int = 3,
    max_alpaca: int = 12000,
    eval_every: int = 75,
    log_every: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    base_cfg = PRESETS[preset]
    dllm_mode = is_dllm_weights(weights_path)
    cfg = ModelConfig(**{**asdict(base_cfg), "is_dllm": dllm_mode})
    mx.set_cache_limit(2 * 1024**3)
    enc = tiktoken.get_encoding("gpt2")

    use_kfac = optimizer != "adamw"
    print(
        f"Building {'dLLM ' if dllm_mode else ''}SFT dataset (smoltalk everyday-conversations + alpaca-cleaned)...",
        flush=True,
    )
    train_data, val_data = build_sft_dataset(
        enc,
        max_len=max_len,
        smoltalk_repeat=smoltalk_repeat,
        max_alpaca=max_alpaca,
        is_dllm=dllm_mode,
        seed=seed,
    )
    eff_batch = batch_size * grad_accum
    steps_per_epoch = len(train_data) // eff_batch
    total_steps = steps_per_epoch * epochs
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)

    print(
        f"SFT data: {len(train_data):,} train / {len(val_data):,} val examples | "
        f"obj={'dllm' if dllm_mode else 'causal'} | opt={optimizer} | "
        f"eff_batch={eff_batch} ({batch_size}x{grad_accum}) | steps={total_steps}",
        flush=True,
    )

    params = load_weights_dict(weights_path, cfg)
    adam_m = tree_map(lambda p: mx.zeros_like(p), params)
    adam_v = tree_map(lambda p: mx.zeros_like(p), params)
    mx.eval(adam_m, adam_v)

    kfac = (
        KFACZetaSFT(
            cfg,
            s=1.0 if optimizer == "kfac_s100" else 0.5,
            adaptive=(optimizer == "kfac_adaptive"),
            damping=damping,
            eig_freq=eig_freq,
            bootstrap_steps=bootstrap_steps,
        )
        if use_kfac
        else None
    )

    if dllm_mode:
        loss_and_grad = mx.value_and_grad(
            lambda p, x0, xt, t, cm, rl: dllm_sft_loss(p, x0, xt, t, cm, rl, cfg)
        )
        val_rng = np.random.default_rng(12345)
        fixed_val_batches = [
            pad_batch_dllm(
                val_data[i : i + batch_size],
                mask_id=cfg.mask_token_id,
                rng=val_rng,
                fixed_count=True,
            )
            for i in range(0, min(len(val_data), 192), batch_size)
        ]

        def eval_val(p: dict[str, Any]) -> float:
            losses = []
            for x0, xt, t, cm, rl, _ in fixed_val_batches:
                lv = dllm_sft_loss(p, x0, xt, t, cm, rl, cfg)
                mx.eval(lv)
                losses.append(float(lv.item()))
            return float(np.mean(losses))
    else:
        loss_and_grad = mx.value_and_grad(lambda p, x, y, m: masked_ce_loss(p, x, y, m, cfg))

        def eval_val(p: dict[str, Any]) -> float:
            losses = []
            for i in range(0, min(len(val_data), 256), batch_size):
                xb, yb, mb, _ = pad_batch(val_data[i : i + batch_size])
                lv = masked_ce_loss(p, xb, yb, mb, cfg)
                mx.eval(lv)
                losses.append(float(lv.item()))
            return float(np.mean(losses))

    init_val = eval_val(params)
    print(f"step      0/{total_steps}  init_val_loss={init_val:.4f} (ppl={math.exp(min(init_val, 20)):.2f})", flush=True)
    best_val = init_val

    rng = np.random.default_rng(seed)

    def _make_bucketed_batches(data_list: list[tuple[list[int], list[int]]]) -> list[list[int]]:
        """Group examples by similar length (with jitter) to minimize wasted padding, then shuffle batches."""
        keys = np.array([len(ids) + rng.uniform(-24.0, 24.0) for ids, _ in data_list])
        sorted_idx = np.argsort(keys)
        n_full = (len(sorted_idx) // batch_size) * batch_size
        batches = [sorted_idx[i : i + batch_size].tolist() for i in range(0, n_full, batch_size)]
        perm = rng.permutation(len(batches))
        return [batches[int(i)] for i in perm]

    batch_queue = _make_bucketed_batches(train_data)
    b_cursor = 0

    b1, b2, eps = 0.9, 0.95, 1e-8
    t_win = time.perf_counter()
    win_toks = 0
    t_all = t_win

    for step in range(1, total_steps + 1):
        cur_lr = cosine_lr(step - 1, base_lr=lr, warmup=warmup, total_steps=total_steps)

        grad_acc = None
        loss_acc = 0.0
        for micro in range(grad_accum):
            if b_cursor >= len(batch_queue):
                batch_queue = _make_bucketed_batches(train_data)
                b_cursor = 0
            idxs = batch_queue[b_cursor]
            b_cursor += 1
            batch = [train_data[i] for i in idxs]
            if dllm_mode:
                x0, xt, tb, cm, rl, _ = pad_batch_dllm(batch, mask_id=cfg.mask_token_id, rng=rng)
                win_toks += int(xt.size)
                if kfac is not None and micro == 0:
                    cov_cap: dict[str, mx.array] = {}
                    lg_cov = mx.value_and_grad(
                        lambda p, a, b, c, d, e: dllm_sft_loss(p, a, b, c, d, e, cfg, cov_cap=cov_cap)
                    )
                    lv, gr = lg_cov(params, x0, xt, tb, cm, rl)
                    mx.eval(lv, gr, cov_cap)
                    kfac.update_cov(cov_cap)
                    cov_cap.clear()
                else:
                    lv, gr = loss_and_grad(params, x0, xt, tb, cm, rl)
                    mx.eval(lv, gr)
            else:
                xb, yb, mb, _ = pad_batch(batch)
                win_toks += int(xb.size)

                if kfac is not None and micro == 0:
                    cov_cap = {}
                    lg_cov = mx.value_and_grad(lambda p, x, y, m: masked_ce_loss(p, x, y, m, cfg, cov_cap=cov_cap))
                    lv, gr = lg_cov(params, xb, yb, mb)
                    mx.eval(lv, gr, cov_cap)
                    kfac.update_cov(cov_cap)
                    cov_cap.clear()
                else:
                    lv, gr = loss_and_grad(params, xb, yb, mb)
                    mx.eval(lv, gr)
            loss_acc += float(lv.item()) / grad_accum
            if grad_acc is None:
                grad_acc = gr
            else:
                grad_acc = tree_map(lambda a, b: a + b, grad_acc, gr)
                mx.eval(grad_acc)

        if kfac is not None:
            kfac.maybe_refresh(step)

        inv_acc = 1.0 / grad_accum
        grad_acc = tree_map(lambda g: g * inv_acc, grad_acc)

        flat_g = [g for _, g in tree_flatten(grad_acc)]
        sq_sum = sum(mx.sum(g * g) for g in flat_g)
        gnorm = mx.sqrt(sq_sum)
        scale = mx.minimum(mx.array(1.0, dtype=mx.float32), mx.array(clip_norm, dtype=mx.float32) / (gnorm + 1e-6))

        bc1 = 1.0 - b1**step
        bc2 = 1.0 - b2**step

        flat_p = tree_flatten(params)
        flat_m = tree_flatten(adam_m)
        flat_v = tree_flatten(adam_v)
        flat_gc = tree_flatten(grad_acc)

        new_p_items, new_m_items, new_v_items = [], [], []
        for (k, p), (_, m), (_, v), (_, g) in zip(flat_p, flat_m, flat_v, flat_gc):
            g_c = g * scale
            m_new = b1 * m + (1.0 - b1) * g_c
            v_new = b2 * v + (1.0 - b2) * (g_c * g_c)
            m_hat = m_new / bc1
            v_hat = v_new / bc2
            adam_upd = m_hat / (mx.sqrt(v_hat) + eps)
            upd = kfac.precondition_graft(k, m_hat, adam_upd) if kfac is not None else adam_upd
            if p.ndim >= 2 and weight_decay > 0.0:
                p_new = p * (1.0 - cur_lr * weight_decay) - cur_lr * upd
            else:
                p_new = p - cur_lr * upd
            new_p_items.append((k, p_new))
            new_m_items.append((k, m_new))
            new_v_items.append((k, v_new))

        params = tree_unflatten(new_p_items)
        adam_m = tree_unflatten(new_m_items)
        adam_v = tree_unflatten(new_v_items)
        mx.eval(params, adam_m, adam_v, gnorm)

        if step % log_every == 0 or step == 1 or step == total_steps:
            now = time.perf_counter()
            dt = max(now - t_win, 1e-6)
            tps = win_toks / dt
            t_win = now
            win_toks = 0
            eta_min = ((total_steps - step) * (now - t_all) / step) / 60.0
            extra = (
                f"  s={kfac.last_stats['s_mean']:.2f} ref={kfac.last_stats['refresh_sec']:.1f}s"
                if (kfac is not None and kfac.last_stats)
                else ""
            )
            print(
                f"step {step:5d}/{total_steps}  loss={loss_acc:.4f}  gnorm={float(gnorm.item()):.2f}  "
                f"lr={cur_lr:.2e}  {tps:,.0f} tok/s  eta={eta_min:.1f}m{extra}",
                flush=True,
            )

        if step % eval_every == 0 or step == total_steps:
            val_loss = eval_val(params)
            tag = ""
            if val_loss < best_val:
                best_val = val_loss
                save_weights_fp16(params, out_path)
                tag = "  [saved best]"
            print(
                f"          val_loss={val_loss:.4f} (ppl={math.exp(min(val_loss, 20)):.2f}){tag}",
                flush=True,
            )
            if step == total_steps and not os.path.exists(out_path):
                save_weights_fp16(params, out_path)

    # Quick qualitative check on saved weights
    print("\n--- Post-SFT Chat Samples ---", flush=True)
    if dllm_mode:
        lm_d = MLXDiffusionLM(out_path, preset=preset, dtype=mx.float16)
        dcfg = DiffusionConfig(gen_len=64, num_steps=32, block_size=32, temperature=0.65, top_k=40, top_p=0.9, repetition_penalty=1.18, seed=0)
        for q in ["Hi there! Who are you?", "What causes ocean tides?", "Give me three tips for learning to code."]:
            prompt = f"{USER_PREFIX}{q}\n{ASST_PREFIX}"
            last_f = None
            for f in lm_d.stream_diffuse(prompt, dcfg):
                last_f = f
            ans = lm_d.decode_clean_span(last_f.tokens) if last_f is not None else ""
            print(f"User: {q}\nAssistant:{ans}\n", flush=True)
    else:
        lm = MLXCausalLM(out_path, preset=preset, dtype=mx.float16)
        for q in ["Hi there! Who are you?", "What causes ocean tides?", "Give me three tips for learning to code."]:
            prompt = f"{USER_PREFIX}{q}\n{ASST_PREFIX}"
            ans = "".join(
                d
                for d, _, _ in lm.stream_generate(
                    prompt,
                    SamplingConfig(max_new_tokens=96, temperature=0.65, top_k=40, top_p=0.9, repetition_penalty=1.12, seed=0),
                    stop_strings=("\nUser:",),
                )
            )
            print(f"User: {q}\nAssistant:{ans}\n", flush=True)

    return {"init_val_loss": init_val, "best_val_loss": best_val, "out_path": out_path}


def main() -> None:
    ap = argparse.ArgumentParser(description="Apple Silicon MLX Metal SFT for jax_fsz checkpoints")
    ap.add_argument("--weights", default="results/gpt124m_kfac/gpt124m_kfac_weights_fp16.npz")
    ap.add_argument("--out", default="results/gpt124m_kfac/gpt124m_kfac_sft_fp16.npz")
    ap.add_argument("--preset", default="gpt124m", choices=list(PRESETS.keys()))
    ap.add_argument("--optimizer", default="kfac_s050", choices=["kfac_s050", "kfac_s100", "kfac_adaptive", "adamw"])
    ap.add_argument("--damping", type=float, default=0.05)
    ap.add_argument("--eig_freq", type=int, default=75)
    ap.add_argument("--bootstrap_steps", type=int, default=15)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=320)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--clip_norm", type=float, default=1.0)
    ap.add_argument("--smoltalk_repeat", type=int, default=3)
    ap.add_argument("--max_alpaca", type=int, default=12000)
    ap.add_argument("--eval_every", type=int, default=75)
    ap.add_argument("--log_every", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    run_sft(
        weights_path=args.weights,
        out_path=args.out,
        preset=args.preset,
        optimizer=args.optimizer,
        damping=args.damping,
        eig_freq=args.eig_freq,
        bootstrap_steps=args.bootstrap_steps,
        epochs=args.epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_len=args.max_len,
        lr=args.lr,
        warmup=args.warmup,
        weight_decay=args.weight_decay,
        clip_norm=args.clip_norm,
        smoltalk_repeat=args.smoltalk_repeat,
        max_alpaca=args.max_alpaca,
        eval_every=args.eval_every,
        log_every=args.log_every,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
