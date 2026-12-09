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

from .infer_mlx import EOT_TOKEN, MLXCausalLM, SamplingConfig
from .model import PRESETS, ModelConfig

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


def build_sft_dataset(
    enc: tiktoken.Encoding,
    *,
    max_len: int = 384,
    smoltalk_repeat: int = 3,
    max_alpaca: int = 12000,
    val_size: int = 300,
    seed: int = 42,
) -> tuple[list[tuple[list[int], list[int]]], list[tuple[list[int], list[int]]]]:
    """Build clean short-conversation SFT train/val splits."""
    rng = np.random.default_rng(seed)

    # 1. HuggingFaceTB/smoltalk everyday-conversations (designed for ~135M models)
    smol_train = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train")
    smol_test = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="test")

    smol_examples: list[tuple[list[int], list[int]]] = []
    for row in smol_train:
        ex = encode_conversation(row["messages"], enc, max_len=max_len)
        if ex is not None:
            smol_examples.append(ex)

    val_examples: list[tuple[list[int], list[int]]] = []
    for row in smol_test:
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

    id_examples = [
        ex for msgs in IDENTITY_CONVERSATIONS if (ex := encode_conversation(msgs, enc, max_len=max_len)) is not None
    ]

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

        params = {
            "tok_emb": _get("tok_emb"),
            "ln_f": _get("ln_f"),
            "blocks": blocks,
        }
    mx.eval(params)
    return params


def save_weights_fp16(params: dict[str, Any], out_path: str) -> None:
    """Save MLX parameter tree to compact ``params.*`` fp16 ``.npz`` for ``zgng-tui``."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    flat: dict[str, np.ndarray] = {
        "params.tok_emb": np.asarray(params["tok_emb"]).astype(np.float16),
        "params.ln_f": np.asarray(params["ln_f"]).astype(np.float16),
    }
    for i, blk in enumerate(params["blocks"]):
        for k, v in blk.items():
            flat[f"params.blocks.{i}.{k}"] = np.asarray(v).astype(np.float16)
    tmp_path = out_path + ".tmp.npz"
    np.savez(tmp_path, **flat)
    os.replace(tmp_path, out_path)


def forward_train(params: dict[str, Any], tokens: mx.array, cfg: ModelConfig) -> mx.array:
    """Bit-matched bfloat16 forward pass returning fp32 logits ``(B, T, V)``."""
    B, T = tokens.shape
    dtype = mx.bfloat16
    scale = 1.0 / math.sqrt(cfg.d_head)
    n_h, d_h = cfg.n_heads, cfg.d_head

    tok_emb = params["tok_emb"].astype(dtype)
    x = tok_emb[tokens]

    for blk in params["blocks"]:
        h1 = mx.fast.rms_norm(x, blk["ln1"].astype(dtype), 1e-6)
        q = (h1 @ blk["q"].astype(dtype).T).reshape(B, T, n_h, d_h)
        k = (h1 @ blk["k"].astype(dtype).T).reshape(B, T, n_h, d_h)
        v = (h1 @ blk["v"].astype(dtype).T).reshape(B, T, n_h, d_h)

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

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
        merged = attn.transpose(0, 2, 1, 3).reshape(B, T, cfg.d_model)
        x = x + (merged @ blk["o"].astype(dtype).T)

        h2 = mx.fast.rms_norm(x, blk["ln2"].astype(dtype), 1e-6)
        mlp_h = nn.gelu_approx(h2 @ blk["fc1"].astype(dtype).T)
        x = x + (mlp_h @ blk["fc2"].astype(dtype).T)

    h_f = mx.fast.rms_norm(x, params["ln_f"].astype(dtype), 1e-6)
    logits = h_f @ tok_emb.T
    return logits.astype(mx.float32)


def masked_ce_loss(
    params: dict[str, Any],
    x: mx.array,
    y: mx.array,
    m: mx.array,
    cfg: ModelConfig,
) -> mx.array:
    logits = forward_train(params, x, cfg)
    per_tok = nn.losses.cross_entropy(logits, y, reduction="none")
    denom = mx.maximum(mx.sum(m), mx.array(1.0, dtype=mx.float32))
    return mx.sum(per_tok * m) / denom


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
    epochs: int = 2,
    max_steps: int | None = None,
    batch_size: int = 4,
    grad_accum: int = 8,
    max_len: int = 384,
    lr: float = 5e-5,
    warmup: int = 40,
    weight_decay: float = 0.01,
    clip_norm: float = 1.0,
    smoltalk_repeat: int = 3,
    max_alpaca: int = 12000,
    eval_every: int = 150,
    log_every: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    cfg = PRESETS[preset]
    mx.set_cache_limit(2 * 1024**3)
    enc = tiktoken.get_encoding("gpt2")

    print("Building SFT dataset (smoltalk everyday-conversations + alpaca-cleaned)...", flush=True)
    train_data, val_data = build_sft_dataset(
        enc,
        max_len=max_len,
        smoltalk_repeat=smoltalk_repeat,
        max_alpaca=max_alpaca,
        seed=seed,
    )
    eff_batch = batch_size * grad_accum
    steps_per_epoch = len(train_data) // eff_batch
    total_steps = steps_per_epoch * epochs
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)

    print(
        f"SFT data: {len(train_data):,} train / {len(val_data):,} val examples | "
        f"eff_batch={eff_batch} ({batch_size}x{grad_accum}) | steps={total_steps} ({epochs} ep)",
        flush=True,
    )

    params = load_weights_dict(weights_path, cfg)
    adam_m = tree_map(lambda p: mx.zeros_like(p), params)
    adam_v = tree_map(lambda p: mx.zeros_like(p), params)
    mx.eval(adam_m, adam_v)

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
        for _ in range(grad_accum):
            if b_cursor >= len(batch_queue):
                batch_queue = _make_bucketed_batches(train_data)
                b_cursor = 0
            idxs = batch_queue[b_cursor]
            b_cursor += 1
            batch = [train_data[i] for i in idxs]
            xb, yb, mb, _ = pad_batch(batch)
            win_toks += int(xb.size)

            lv, gr = loss_and_grad(params, xb, yb, mb)
            mx.eval(lv, gr)
            loss_acc += float(lv.item()) / grad_accum
            if grad_acc is None:
                grad_acc = gr
            else:
                grad_acc = tree_map(lambda a, b: a + b, grad_acc, gr)
                mx.eval(grad_acc)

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
            upd = m_hat / (mx.sqrt(v_hat) + eps)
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
            print(
                f"step {step:5d}/{total_steps}  loss={loss_acc:.4f}  gnorm={float(gnorm.item()):.2f}  "
                f"lr={cur_lr:.2e}  {tps:,.0f} tok/s  eta={eta_min:.1f}m",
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
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--clip_norm", type=float, default=1.0)
    ap.add_argument("--smoltalk_repeat", type=int, default=3)
    ap.add_argument("--max_alpaca", type=int, default=12000)
    ap.add_argument("--eval_every", type=int, default=150)
    ap.add_argument("--log_every", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    run_sft(
        weights_path=args.weights,
        out_path=args.out,
        preset=args.preset,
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
