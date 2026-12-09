"""Joint cross-layer predictive-KL Schur (OBS) attention-head pruning for ``gpt124m`` on MLX.

Port of ``src/zgng/mlx_fsz/fisher.py`` & ``src/zgng/fsz_transformer/schur_pruning.py``
to the 124M-param ``jax_fsz`` CausalLM architecture (12 layers x 12 heads = 144 heads):

- Uses per-example ``beta`` of shape ``(B, L, H)`` so a single normal batched
  forward+backward pass yields exact per-example head scores ``u_b`` for all ``B``
  sequences simultaneously (no ``vmap`` memory blowup).
- True predictive-KL Fisher: draws ancestral targets ``y' ~ p_theta(. | x)`` on a
  clean calibration set so ``F_KL = E[u u^T]`` is the exact local KL Hessian.
- Iterative Schur-complement / Optimal Brain Surgeon elimination with closed-form
  compensation on surviving correlated heads.
- Folds final ``(L, H)`` head scales directly into each layer's ``o`` projection
  (and zeroes ``q, k, v`` slices for pruned heads), exporting a drop-in fp16
  checkpoint loadable by ``zgng-tui``.
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import tiktoken

from .infer_mlx import EOT_TOKEN, MLXCausalLM, SamplingConfig
from .model import PRESETS, ModelConfig
from .sft_mlx import (
    ASST_PREFIX,
    USER_PREFIX,
    build_sft_dataset,
    load_weights_dict,
    save_weights_fp16,
)


def forward_with_head_scales(
    params: dict[str, Any],
    tokens: mx.array,
    cfg: ModelConfig,
    head_scales: mx.array | None = None,
) -> mx.array:
    """Forward pass supporting ``(L, H)`` or per-example ``(B, L, H)`` head scales."""
    B, T = tokens.shape
    dtype = mx.bfloat16
    scale = 1.0 / math.sqrt(cfg.d_head)
    n_h, d_h = cfg.n_heads, cfg.d_head

    tok_emb = params["tok_emb"].astype(dtype)
    x = tok_emb[tokens]

    for l, blk in enumerate(params["blocks"]):
        n_h_l = int(blk["q"].shape[0]) // d_h
        if n_h_l > 0:
            h1 = mx.fast.rms_norm(x, blk["ln1"].astype(dtype), 1e-6)
            q = (h1 @ blk["q"].astype(dtype).T).reshape(B, T, n_h_l, d_h)
            k = (h1 @ blk["k"].astype(dtype).T).reshape(B, T, n_h_l, d_h)
            v = (h1 @ blk["v"].astype(dtype).T).reshape(B, T, n_h_l, d_h)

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
            # attn: (B, n_h_l, T, d_h)
            if head_scales is not None:
                if head_scales.ndim == 2:
                    hs = head_scales[l].astype(dtype)[None, :, None, None]
                else:
                    hs = head_scales[:, l, :].astype(dtype)[:, :, None, None]
                attn = attn * hs

            merged = attn.transpose(0, 2, 1, 3).reshape(B, T, n_h_l * d_h)
            x = x + (merged @ blk["o"].astype(dtype).T)

        h2 = mx.fast.rms_norm(x, blk["ln2"].astype(dtype), 1e-6)
        mlp_h = nn.gelu_approx(h2 @ blk["fc1"].astype(dtype).T)
        x = x + (mlp_h @ blk["fc2"].astype(dtype).T)

    h_f = mx.fast.rms_norm(x, params["ln_f"].astype(dtype), 1e-6)
    return (h_f @ tok_emb.T).astype(mx.float32)


def compute_joint_head_fisher_124m(
    params: dict[str, Any],
    cfg: ModelConfig,
    x_cal: np.ndarray,
    *,
    base_scales: np.ndarray | None = None,
    mc_samples: int = 2,
    batch_size: int = 4,
    seed: int = 0,
) -> np.ndarray:
    """Compute joint ``(L*H, L*H)`` predictive-KL head Fisher in relative ``beta`` coords."""
    L, H = cfg.n_layers, cfg.n_heads
    total = L * H
    base_mx = (
        mx.ones((L, H), dtype=mx.float32)
        if base_scales is None
        else mx.array(base_scales.reshape(L, H).astype(np.float32))
    )

    def _sum_per_example_loss(beta: mx.array, xb: mx.array, yb: mx.array) -> mx.array:
        # beta: (B, L, H) -> eff: (B, L, H); summing over B gives independent exact
        # per-example gradients d(L_b)/d(beta[b]) in a single batched pass.
        eff = base_mx[None, :, :] * beta
        logits = forward_with_head_scales(params, xb, cfg, head_scales=eff)
        per_tok = nn.losses.cross_entropy(logits, yb, reduction="none")  # (B, T)
        return mx.sum(mx.mean(per_tok, axis=1))

    grad_beta = mx.grad(_sum_per_example_loss, argnums=0)
    mx.random.seed(seed)

    F = np.zeros((total, total), dtype=np.float64)
    n_draws = 0

    for start in range(0, len(x_cal), batch_size):
        xb = mx.array(x_cal[start : start + batch_size], dtype=mx.int32)
        B, T = xb.shape
        # Sample ancestral targets y' ~ p_theta(. | x) at current base_scales.
        logits = forward_with_head_scales(params, xb, cfg, head_scales=base_mx)
        mx.eval(logits)
        flat_logits = logits.reshape(B * T, -1)
        beta1 = mx.ones((B, L, H), dtype=mx.float32)
        for _ in range(mc_samples):
            yb = mx.random.categorical(flat_logits, axis=-1).reshape(B, T)
            u = grad_beta(beta1, xb, yb)  # (B, L, H)
            mx.eval(u)
            ub = np.asarray(u, dtype=np.float64).reshape(B, total)
            with np.errstate(all="ignore"):
                F += ub.T @ ub
            n_draws += B

    F /= max(n_draws, 1)
    return 0.5 * (F + F.T)


def schur_step_chunk(
    F: np.ndarray,
    active: list[int],
    chunk: int,
    *,
    rel_damping: float = 0.02,
    compensate: bool = True,
    max_scale: float = 2.5,
) -> tuple[np.ndarray, list[int]]:
    """Run ``chunk`` greedy OBS/Schur head eliminations in relative ``beta`` coords."""
    m = F.shape[0]
    idx = np.array(active)
    avg = float(np.diag(F[np.ix_(idx, idx)]).mean()) if len(idx) else 0.0
    eps = max(rel_damping * avg, 1e-8)
    Fd = 0.5 * (F + F.T) + eps * np.eye(m)

    beta = np.ones(m, dtype=np.float64)
    pruned: list[int] = []
    for _ in range(chunk):
        sub = Fd[np.ix_(active, active)]
        sub_inv = np.linalg.inv(sub)
        inv_diag = np.maximum(np.diag(sub_inv), 1e-12)
        cur_b = beta[active]
        costs = 0.5 * (cur_b**2) / inv_diag
        best = int(np.argmin(costs))
        victim = active[best]
        pruned.append(victim)
        if compensate and len(active) > 1:
            delta = -cur_b[best] * (sub_inv[:, best] / inv_diag[best])
            beta[active] = np.clip(cur_b + delta, 0.0, max_scale)
        beta[victim] = 0.0
        active.pop(best)
    return beta, pruned


def evaluate_masked_batches(
    params: dict[str, Any],
    cfg: ModelConfig,
    eval_batches: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    scales: np.ndarray | None = None,
) -> dict[str, float]:
    L, H = cfg.n_layers, cfg.n_heads
    hs = None if scales is None else mx.array(scales.reshape(L, H).astype(np.float32))
    tot_loss = 0.0
    tot_weight = 0.0
    for x_np, y_np, m_np in eval_batches:
        xb = mx.array(x_np, dtype=mx.int32)
        yb = mx.array(y_np, dtype=mx.int32)
        mb = mx.array(m_np, dtype=mx.float32)
        logits = forward_with_head_scales(params, xb, cfg, head_scales=hs)
        per_tok = nn.losses.cross_entropy(logits, yb, reduction="none")
        s_loss = mx.sum(per_tok * mb)
        s_w = mx.sum(mb)
        mx.eval(s_loss, s_w)
        tot_loss += float(s_loss.item())
        tot_weight += float(s_w.item())
    loss = tot_loss / max(tot_weight, 1.0)
    return {"loss": loss, "ppl": math.exp(min(loss, 20.0))}


def fold_head_scales_into_params(
    params: dict[str, Any],
    cfg: ModelConfig,
    scales: np.ndarray,
    *,
    physical_slice: bool = True,
) -> dict[str, Any]:
    """Fold ``(L, H)`` head scales into ``o`` and physically slice out zeroed heads."""
    L, H, d_h = cfg.n_layers, cfg.n_heads, cfg.d_head
    sc = scales.reshape(L, H).astype(np.float32)
    new_blocks = []
    for l, blk in enumerate(params["blocks"]):
        nb = dict(blk)
        if physical_slice:
            alive_heads = [h for h in range(H) if sc[l, h] > 0.0]
            keep_dims = np.concatenate(
                [np.arange(h * d_h, (h + 1) * d_h, dtype=np.int32) for h in alive_heads]
            ) if alive_heads else np.zeros((0,), dtype=np.int32)
            col_scale = np.repeat(sc[l, alive_heads], d_h).astype(np.float32) if alive_heads else np.zeros((0,), dtype=np.float32)
            idx_mx = mx.array(keep_dims, dtype=mx.int32)
            col_mx = mx.array(col_scale, dtype=mx.float32)
            # Physically remove pruned head rows from q, k, v and columns from o!
            nb["q"] = mx.take(blk["q"], idx_mx, axis=0)
            nb["k"] = mx.take(blk["k"], idx_mx, axis=0)
            nb["v"] = mx.take(blk["v"], idx_mx, axis=0)
            nb["o"] = mx.take(blk["o"], idx_mx, axis=1) * col_mx[None, :]
        else:
            col_scale = np.repeat(sc[l], d_h)
            keep_mask = np.repeat((sc[l] > 0.0).astype(np.float32), d_h)
            col_mx = mx.array(col_scale, dtype=mx.float32)
            keep_mx = mx.array(keep_mask, dtype=mx.float32)
            nb["o"] = blk["o"] * col_mx[None, :]
            nb["q"] = blk["q"] * keep_mx[:, None]
            nb["k"] = blk["k"] * keep_mx[:, None]
            nb["v"] = blk["v"] * keep_mx[:, None]
        new_blocks.append(nb)
    out = {"tok_emb": params["tok_emb"], "ln_f": params["ln_f"], "blocks": new_blocks}
    mx.eval(out)
    return out


def slice_zeroed_checkpoint(src_path: str, dst_path: str, preset: str = "gpt124m") -> tuple[int, int, list[int]]:
    """Physically slice zeroed-out attention heads from an already-folded checkpoint."""
    cfg = PRESETS[preset]
    d_h = cfg.d_head
    with np.load(src_path) as data:
        out: dict[str, np.ndarray] = {}
        orig_params = sum(int(data[k].size) for k in data.files)
        for k in data.files:
            if not k.startswith("params.blocks."):
                out[k] = data[k]
        alive_per_layer: list[int] = []
        for l in range(cfg.n_layers):
            q = data[f"params.blocks.{l}.q"]
            k = data[f"params.blocks.{l}.k"]
            v = data[f"params.blocks.{l}.v"]
            o = data[f"params.blocks.{l}.o"]
            n_h = q.shape[0] // d_h
            alive = [h for h in range(n_h) if np.any(o[:, h * d_h : (h + 1) * d_h] != 0)]
            alive_per_layer.append(len(alive))
            keep = np.concatenate([np.arange(h * d_h, (h + 1) * d_h) for h in alive]) if alive else np.zeros((0,), dtype=np.int64)
            out[f"params.blocks.{l}.q"] = q[keep, :]
            out[f"params.blocks.{l}.k"] = k[keep, :]
            out[f"params.blocks.{l}.v"] = v[keep, :]
            out[f"params.blocks.{l}.o"] = o[:, keep]
            for extra in ("ln1", "ln2", "fc1", "fc2", "q_norm", "k_norm"):
                ek = f"params.blocks.{l}.{extra}"
                if ek in data.files:
                    out[ek] = data[ek]
    sliced_params = sum(int(v.size) for v in out.values())
    np.savez(dst_path, **out)
    return orig_params, sliced_params, alive_per_layer


def build_cal_and_eval_sft(
    enc: tiktoken.Encoding,
    *,
    n_cal: int = 128,
    n_eval: int = 128,
    seq_len: int = 192,
    batch_size: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    train_ex, val_ex = build_sft_dataset(enc, max_len=320, smoltalk_repeat=2, max_alpaca=4000, seed=seed)

    # Pack real conversation tokens into contiguous non-padded calibration windows.
    stream: list[int] = []
    for ids, _ in train_ex:
        stream.extend(ids)
        if len(stream) >= n_cal * seq_len:
            break
    cal_seqs = np.asarray(stream[: n_cal * seq_len], dtype=np.int32).reshape(n_cal, seq_len)

    # Held-out assistant-masked val batches.
    eval_batches: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    subset = val_ex[:n_eval]
    for start in range(0, len(subset), batch_size):
        chunk = subset[start : start + batch_size]
        t_len = max(len(ids) - 1 for ids, _ in chunk)
        B = len(chunk)
        x = np.full((B, t_len), EOT_TOKEN, dtype=np.int32)
        y = np.full((B, t_len), EOT_TOKEN, dtype=np.int32)
        m = np.zeros((B, t_len), dtype=np.float32)
        for j, (ids, mask) in enumerate(chunk):
            n = len(ids) - 1
            x[j, :n] = ids[:n]
            y[j, :n] = ids[1 : n + 1]
            m[j, :n] = mask[1 : n + 1]
        eval_batches.append((x, y, m))
    return cal_seqs, eval_batches


def format_layer_map(scales: np.ndarray, L: int, H: int) -> str:
    sc = scales.reshape(L, H)
    lines = []
    for l in range(L):
        row = "".join("#" if sc[l, h] > 0 else "." for h in range(H))
        alive = int(np.sum(sc[l] > 0))
        mean_s = float(np.mean(sc[l][sc[l] > 0])) if alive > 0 else 0.0
        lines.append(f"  L{l:02d} [{row}] {alive:2d}/{H} alive (mean scale {mean_s:.2f})")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Iterative predictive-KL Schur/OBS head pruning for gpt124m")
    ap.add_argument("--weights", default="results/gpt124m_kfac/gpt124m_kfac_sft_fp16.npz")
    ap.add_argument("--out", default="results/gpt124m_kfac/gpt124m_kfac_sft_pruned25_fp16.npz")
    ap.add_argument("--preset", default="gpt124m", choices=list(PRESETS.keys()))
    ap.add_argument("--save_frac", type=float, default=0.25, help="Fraction of heads pruned in exported checkpoint")
    ap.add_argument("--max_frac", type=float, default=0.50, help="Max sparsity evaluated in sweep")
    ap.add_argument("--refresh_every", type=int, default=18, help="Heads pruned per F_KL re-estimation")
    ap.add_argument("--mc_samples", type=int, default=4)
    ap.add_argument("--n_cal", type=int, default=128)
    ap.add_argument("--n_eval", type=int, default=128)
    ap.add_argument("--seq_len", type=int, default=192)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--rel_damping", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = PRESETS[args.preset]
    mx.set_cache_limit(2 * 1024**3)
    enc = tiktoken.get_encoding("gpt2")
    L, H = cfg.n_layers, cfg.n_heads
    M = L * H

    print(f"Loading {args.weights} ({L}x{H} = {M} attention heads)...", flush=True)
    params = load_weights_dict(args.weights, cfg)
    x_cal, eval_batches = build_cal_and_eval_sft(
        enc, n_cal=args.n_cal, n_eval=args.n_eval, seq_len=args.seq_len, batch_size=args.batch_size, seed=args.seed
    )

    base_res = evaluate_masked_batches(params, cfg, eval_batches, scales=None)
    print(f"Unpruned (0/{M}):  val_loss={base_res['loss']:.4f}  ppl={base_res['ppl']:.2f}", flush=True)

    # Initial F_KL for baseline comparisons (diagonal Fisher + off-diagonal ratio).
    t0 = time.perf_counter()
    F0 = compute_joint_head_fisher_124m(
        params, cfg, x_cal, base_scales=None, mc_samples=args.mc_samples, batch_size=args.batch_size, seed=args.seed
    )
    dt0 = time.perf_counter() - t0
    diag0 = np.diag(F0)
    offdiag_ratio = float(1.0 - (diag0**2).sum() / max((F0**2).sum(), 1e-12))
    print(f"Initial F_KL ({M}x{M}) computed in {dt0:.1f}s | off-diagonal coupling ratio = {offdiag_ratio:.3f}", flush=True)

    diag_order = np.argsort(diag0).tolist()
    rng = np.random.default_rng(args.seed)
    rand_order = rng.permutation(M).tolist()

    # Iterative Schur/OBS pruning up to max_frac
    max_prune = int(round(M * args.max_frac))
    save_prune = int(round(M * args.save_frac))
    milestones = sorted({int(round(M * f)) for f in (0.125, 0.25, 0.375, 0.50) if int(round(M * f)) <= max_prune} | {save_prune})

    scales = np.ones(M, dtype=np.float64)
    active = list(range(M))
    order: list[int] = []
    saved_scales: np.ndarray | None = None

    print(
        f"\n{'Pruned':>10} | {'Schur+OBS (iter)':>18} | {'Diag Fisher':>14} | {'Random':>14} | {'OBS vs Base':>11}",
        flush=True,
    )
    print("-" * 78, flush=True)

    F_cur = F0
    need_recompute = False
    while len(order) < max_prune:
        if need_recompute:
            F_cur = compute_joint_head_fisher_124m(
                params,
                cfg,
                x_cal,
                base_scales=scales,
                mc_samples=args.mc_samples,
                batch_size=args.batch_size,
                seed=args.seed + len(order),
            )
        next_target = min(
            len(order) + args.refresh_every,
            max_prune,
            *(m for m in milestones if m > len(order)),
        )
        chunk = next_target - len(order)
        beta, newly_pruned = schur_step_chunk(
            F_cur, active, chunk, rel_damping=args.rel_damping, compensate=True
        )
        order.extend(newly_pruned)
        scales = np.clip(scales * beta, 0.0, 2.5)
        for p in order:
            scales[p] = 0.0
        need_recompute = True

        n_p = len(order)
        if n_p == save_prune:
            saved_scales = scales.copy()

        if n_p in milestones:
            schur_res = evaluate_masked_batches(params, cfg, eval_batches, scales=scales)

            diag_s = np.ones(M, dtype=np.float64)
            diag_s[diag_order[:n_p]] = 0.0
            diag_res = evaluate_masked_batches(params, cfg, eval_batches, scales=diag_s)

            rand_s = np.ones(M, dtype=np.float64)
            rand_s[rand_order[:n_p]] = 0.0
            rand_res = evaluate_masked_batches(params, cfg, eval_batches, scales=rand_s)

            delta = schur_res["loss"] - base_res["loss"]
            print(
                f"{n_p:3d}/{M} ({100*n_p/M:4.1f}%) | "
                f"{schur_res['loss']:.4f} (ppl {schur_res['ppl']:5.2f}) | "
                f"{diag_res['loss']:.4f} ({diag_res['ppl']:5.2f}) | "
                f"{rand_res['loss']:.4f} ({rand_res['ppl']:5.2f}) | "
                f"{delta:+.4f}",
                flush=True,
            )

    if saved_scales is not None:
        print(f"\nSurviving head map at {save_prune}/{M} ({100*save_prune/M:.1f}% pruned):", flush=True)
        print(format_layer_map(saved_scales, L, H), flush=True)
        pruned_params = fold_head_scales_into_params(params, cfg, saved_scales)
        # Verify folded weights match scaled evaluation exactly
        folded_res = evaluate_masked_batches(pruned_params, cfg, eval_batches, scales=None)
        print(
            f"\nFolded weights check ({save_prune}/{M} pruned): "
            f"val_loss={folded_res['loss']:.4f} (ppl={folded_res['ppl']:.2f})",
            flush=True,
        )
        save_weights_fp16(pruned_params, args.out)
        print(f"Saved folded pruned weights -> {args.out}", flush=True)

        print("\n--- Pruned Model Chat Samples ---", flush=True)
        lm = MLXCausalLM(args.out, preset=args.preset, dtype=mx.float16)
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


if __name__ == "__main__":
    main()
