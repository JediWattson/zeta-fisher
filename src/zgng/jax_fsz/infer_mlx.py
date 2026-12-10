"""Fast Apple Silicon MLX Metal (KV-cached) inference engine for ``jax_fsz`` checkpoints.

Loads either a compact weights-only ``*_weights_fp16.npz`` or a full training
checkpoint ``ckpt_step_*.npz`` (prefix ``params.``), runs prefill + cached
single-token decode on Metal GPU via MLX, and streams GPT-2 BPE tokens.
"""

from __future__ import annotations

import codecs
from dataclasses import asdict, dataclass
import math
import time
from typing import Iterator

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import tiktoken

from .model import PRESETS, ModelConfig

EOT_TOKEN = 50256
VALID_VOCAB_SIZE = 50257


@dataclass
class SamplingConfig:
    max_new_tokens: int = 160
    temperature: float = 0.75
    top_k: int = 40
    top_p: float = 0.92
    repetition_penalty: float = 1.12
    stop_on_eot: bool = True
    seed: int | None = None


def _rms_norm(x: mx.array, weight: mx.array, eps: float = 1e-6) -> mx.array:
    return mx.fast.rms_norm(x, weight, eps)


class MLXCausalLM:
    """Bit-matched MLX inference port of ``zgng.jax_fsz.model`` with KV caching."""

    def __init__(self, weights_path: str, preset: str = "gpt124m", dtype: mx.Dtype = mx.float16):
        self.cfg: ModelConfig = PRESETS[preset]
        self.preset = preset
        self.dtype = dtype
        self.weights_path = weights_path
        self.enc = tiktoken.get_encoding("gpt2")

        with np.load(weights_path) as data:
            def _get(name: str) -> mx.array:
                k = f"params.{name}" if f"params.{name}" in data.files else name
                return mx.array(data[k]).astype(dtype)

            self.tok_emb = _get("tok_emb")
            self.ln_f = _get("ln_f")
            self.blocks: list[dict[str, mx.array]] = []
            self.layer_heads: list[int] = []
            for i in range(self.cfg.n_layers):
                q_t = _get(f"blocks.{i}.q").T  # (d_model, n_h_i * d_head)
                n_h_i = int(q_t.shape[1]) // self.cfg.d_head
                self.layer_heads.append(n_h_i)
                blk: dict[str, mx.array] = {
                    "ln1": _get(f"blocks.{i}.ln1"),
                    "ln2": _get(f"blocks.{i}.ln2"),
                    "q": q_t,
                    "k": _get(f"blocks.{i}.k").T,
                    "v": _get(f"blocks.{i}.v").T,
                    "o": _get(f"blocks.{i}.o").T,
                    "fc1": _get(f"blocks.{i}.fc1").T,
                    "fc2": _get(f"blocks.{i}.fc2").T,
                }
                if self.cfg.qk_norm:
                    blk["q_norm"] = _get(f"blocks.{i}.q_norm")
                    blk["k_norm"] = _get(f"blocks.{i}.k_norm")
                self.blocks.append(blk)

        # Force realization on GPU immediately so first token has zero load latency.
        mx.eval(self.tok_emb, self.ln_f, self.blocks)
        self.scale = 1.0 / math.sqrt(self.cfg.d_head)

    def _forward_step(
        self,
        tokens: mx.array,
        cache: list[tuple[mx.array, mx.array] | None] | None,
    ) -> tuple[mx.array, list[tuple[mx.array, mx.array] | None]]:
        """Run forward pass on ``tokens`` ``(1, T)`` with optional KV cache."""
        B, T = tokens.shape
        offset = 0
        if cache is not None:
            for entry in cache:
                if entry is not None:
                    offset = entry[0].shape[2]
                    break
        x = self.tok_emb[tokens]  # (B, T, D)
        new_cache: list[tuple[mx.array, mx.array] | None] = []
        d_h = self.cfg.d_head

        for i, blk in enumerate(self.blocks):
            n_h = self.layer_heads[i]
            if n_h > 0:
                h1 = _rms_norm(x, blk["ln1"])
                q = (h1 @ blk["q"]).reshape(B, T, n_h, d_h)
                k = (h1 @ blk["k"]).reshape(B, T, n_h, d_h)
                v = (h1 @ blk["v"]).reshape(B, T, n_h, d_h)

                if self.cfg.qk_norm:
                    q = _rms_norm(q, blk["q_norm"])
                    k = _rms_norm(k, blk["k_norm"])

                # (B, n_heads, T, d_head) for fused RoPE + SDPA
                q = q.transpose(0, 2, 1, 3)
                k = k.transpose(0, 2, 1, 3)
                v = v.transpose(0, 2, 1, 3)

                q = mx.fast.rope(
                    q, dims=d_h, traditional=True, base=self.cfg.rope_theta, scale=1.0, offset=offset
                )
                k = mx.fast.rope(
                    k, dims=d_h, traditional=True, base=self.cfg.rope_theta, scale=1.0, offset=offset
                )

                if cache is not None and cache[i] is not None:
                    prev_k, prev_v = cache[i]
                    k = mx.concatenate([prev_k, k], axis=2)
                    v = mx.concatenate([prev_v, v], axis=2)
                new_cache.append((k, v))

                mask = "causal" if T > 1 else None
                attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
                merged = attn.transpose(0, 2, 1, 3).reshape(B, T, n_h * d_h)
                x = x + (merged @ blk["o"])
            else:
                new_cache.append(None)

            h2 = _rms_norm(x, blk["ln2"])
            mlp_h = nn.gelu_approx(h2 @ blk["fc1"])
            x = x + (mlp_h @ blk["fc2"])

        h_f = _rms_norm(x, self.ln_f)
        logits = h_f[:, -1:, :] @ self.tok_emb.T  # (B, 1, V)
        return logits[:, 0, :].astype(mx.float32), new_cache

    def forward_all_logits(self, tokens_np: np.ndarray) -> np.ndarray:
        """Full sequence logits ``(B, T, V)`` in float32 (for parity tests / scoring)."""
        tokens = mx.array(tokens_np, dtype=mx.int32)
        B, T = tokens.shape
        x = self.tok_emb[tokens]
        d_h = self.cfg.d_head
        for i, blk in enumerate(self.blocks):
            n_h = self.layer_heads[i]
            if n_h > 0:
                h1 = _rms_norm(x, blk["ln1"])
                q = (h1 @ blk["q"]).reshape(B, T, n_h, d_h)
                k = (h1 @ blk["k"]).reshape(B, T, n_h, d_h)
                v = (h1 @ blk["v"]).reshape(B, T, n_h, d_h)
                if self.cfg.qk_norm:
                    q = _rms_norm(q, blk["q_norm"])
                    k = _rms_norm(k, blk["k_norm"])
                q = mx.fast.rope(
                    q.transpose(0, 2, 1, 3), dims=d_h, traditional=True, base=self.cfg.rope_theta, scale=1.0, offset=0
                )
                k = mx.fast.rope(
                    k.transpose(0, 2, 1, 3), dims=d_h, traditional=True, base=self.cfg.rope_theta, scale=1.0, offset=0
                )
                v = v.transpose(0, 2, 1, 3)
                attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
                merged = attn.transpose(0, 2, 1, 3).reshape(B, T, n_h * d_h)
                x = x + (merged @ blk["o"])
            h2 = _rms_norm(x, blk["ln2"])
            x = x + (nn.gelu_approx(h2 @ blk["fc1"]) @ blk["fc2"])
        logits = (_rms_norm(x, self.ln_f) @ self.tok_emb.T).astype(mx.float32)
        mx.eval(logits)
        return np.asarray(logits)

    def _sample_next(
        self,
        logits_np: np.ndarray,
        seen_ids: list[int],
        cfg: SamplingConfig,
        rng: np.random.Generator,
    ) -> int:
        logits = logits_np[:VALID_VOCAB_SIZE].astype(np.float64, copy=True)

        if cfg.repetition_penalty != 1.0 and seen_ids:
            uniq = np.fromiter(set(seen_ids[-256:]), dtype=np.int64)
            vals = logits[uniq]
            logits[uniq] = np.where(vals > 0.0, vals / cfg.repetition_penalty, vals * cfg.repetition_penalty)

        if cfg.temperature <= 0.0:
            return int(np.argmax(logits))

        logits /= cfg.temperature

        if 0 < cfg.top_k < logits.shape[0]:
            idx = np.argpartition(logits, -cfg.top_k)[-cfg.top_k:]
            sub = logits[idx]
            sub -= np.max(sub)
            probs = np.exp(sub)
            probs /= np.sum(probs)
            if 0.0 < cfg.top_p < 1.0:
                order = np.argsort(probs)[::-1]
                csum = np.cumsum(probs[order])
                cut = int(np.searchsorted(csum, cfg.top_p)) + 1
                keep = order[: max(cut, 1)]
                idx = idx[keep]
                probs = probs[keep]
                probs /= np.sum(probs)
            return int(rng.choice(idx, p=probs))

        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)
        if 0.0 < cfg.top_p < 1.0:
            order = np.argsort(probs)[::-1]
            csum = np.cumsum(probs[order])
            cut = int(np.searchsorted(csum, cfg.top_p)) + 1
            keep = order[: max(cut, 1)]
            p_keep = probs[keep]
            p_keep /= np.sum(p_keep)
            return int(rng.choice(keep, p=p_keep))
        return int(rng.choice(logits.shape[0], p=probs))

    def stream_generate(
        self,
        prompt: str,
        sampling: SamplingConfig | None = None,
        *,
        stop_strings: tuple[str, ...] = (),
    ) -> Iterator[tuple[str, int, dict[str, float]]]:
        """Yield ``(text_delta, token_id, stats)`` token-by-token on Metal GPU."""
        cfg = sampling or SamplingConfig()
        rng = np.random.default_rng(cfg.seed)

        prompt_ids = self.enc.encode_ordinary(prompt)
        if not prompt_ids:
            prompt_ids = [EOT_TOKEN]

        max_ctx = self.cfg.max_len
        if len(prompt_ids) >= max_ctx:
            prompt_ids = prompt_ids[-(max_ctx - 1):]

        t0 = time.perf_counter()
        logits, cache = self._forward_step(mx.array([prompt_ids], dtype=mx.int32), None)
        mx.eval(logits, cache)
        t_prefill = time.perf_counter() - t0
        t_decode_start = time.perf_counter()

        generated_ids: list[int] = []
        all_ids = list(prompt_ids)
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        emitted_text = ""
        decoded_text = ""
        pending_buf = ""
        max_stop_len = max((len(s) for s in stop_strings), default=0)

        budget = min(cfg.max_new_tokens, max(max_ctx - len(prompt_ids), 1))
        for step in range(budget):
            logits_np = np.asarray(logits[0])
            nxt = self._sample_next(logits_np, all_ids, cfg, rng)
            if cfg.stop_on_eot and nxt == EOT_TOKEN:
                break

            generated_ids.append(nxt)
            all_ids.append(nxt)

            tok_bytes = self.enc.decode_single_token_bytes(nxt)
            piece = decoder.decode(tok_bytes, final=False)
            decoded_text += piece
            pending_buf += piece

            hit_stop = False
            if stop_strings:
                for s in stop_strings:
                    pos = decoded_text.find(s)
                    if pos != -1:
                        decoded_text = decoded_text[:pos]
                        hit_stop = True
                        break

            if hit_stop:
                delta = decoded_text[len(emitted_text):]
                emitted_text = decoded_text
            elif max_stop_len > 1:
                safe_len = max(len(decoded_text) - (max_stop_len - 1), len(emitted_text))
                delta = decoded_text[len(emitted_text):safe_len]
                emitted_text = decoded_text[:safe_len]
            else:
                delta = decoded_text[len(emitted_text):]
                emitted_text = decoded_text

            dt_dec = max(time.perf_counter() - t_decode_start, 1e-6)
            stats = {
                "gen_tokens": float(len(generated_ids)),
                "ctx_tokens": float(len(all_ids)),
                "max_ctx": float(max_ctx),
                "tok_per_sec": len(generated_ids) / dt_dec,
                "prefill_ms": t_prefill * 1000.0,
                "elapsed_sec": dt_dec,
            }
            if delta or hit_stop:
                yield delta, nxt, stats
            if hit_stop or len(all_ids) >= max_ctx:
                break

            if step + 1 < budget:
                logits, cache = self._forward_step(mx.array([[nxt]], dtype=mx.int32), cache)
                mx.eval(logits, cache)

        tail = decoder.decode(b"", final=True)
        if tail and not stop_strings:
            decoded_text += tail
        rem = decoded_text[len(emitted_text):]
        if rem:
            dt_dec = max(time.perf_counter() - t_decode_start, 1e-6)
            yield rem, generated_ids[-1] if generated_ids else EOT_TOKEN, {
                "gen_tokens": float(len(generated_ids)),
                "ctx_tokens": float(len(all_ids)),
                "max_ctx": float(max_ctx),
                "tok_per_sec": len(generated_ids) / dt_dec,
                "prefill_ms": t_prefill * 1000.0,
                "elapsed_sec": dt_dec,
            }


def is_dllm_weights(weights_path: str) -> bool:
    """Return True if ``weights_path`` contains masked-diffusion time-MLP weights."""
    with np.load(weights_path) as data:
        return "params.time_fc1" in data.files or "time_fc1" in data.files


@dataclass
class DiffusionConfig:
    gen_len: int = 64
    num_steps: int = 32
    block_size: int = 32  # 0 or >= gen_len means full-sequence parallel diffusion
    temperature: float = 0.75
    top_k: int = 40
    top_p: float = 0.92
    repetition_penalty: float = 1.18
    confidence_jitter: float = 0.15
    step_delay_ms: int = 25
    seed: int | None = None


@dataclass
class DiffusionFrame:
    tokens: list[int]
    newly_unmasked: set[int]
    preview_tokens: list[int]
    confidences: list[float]
    active_start: int
    active_end: int
    mask_id: int
    stats: dict[str, float]


def _timestep_embedding_mlx(timesteps: mx.array, dim: int, max_period: float = 10000.0) -> mx.array:
    half = dim // 2
    freqs = mx.exp(-math.log(max_period) * mx.arange(half, dtype=mx.float32) / max(half, 1))
    args = timesteps.astype(mx.float32)[:, None] * freqs[None, :]
    emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
    if dim % 2:
        emb = mx.concatenate([emb, mx.zeros((timesteps.shape[0], 1), dtype=mx.float32)], axis=-1)
    return emb


class MLXDiffusionLM:
    """Bit-matched Apple Silicon MLX Metal inference engine for ``jax_fsz`` dLLMs."""

    def __init__(self, weights_path: str, preset: str = "gpt124m", dtype: mx.Dtype = mx.float16):
        base_cfg = PRESETS[preset]
        self.cfg: ModelConfig = ModelConfig(**{**asdict(base_cfg), "is_dllm": True})
        self.preset = preset
        self.dtype = dtype
        self.weights_path = weights_path
        self.enc = tiktoken.get_encoding("gpt2")
        self.clean_vocab = self.cfg.effective_clean_vocab
        self.mask_id = self.cfg.mask_token_id

        with np.load(weights_path) as data:
            def _get(name: str) -> mx.array:
                k = f"params.{name}" if f"params.{name}" in data.files else name
                return mx.array(data[k]).astype(dtype)

            self.tok_emb = _get("tok_emb")
            self.ln_f = _get("ln_f")
            self.time_fc1 = _get("time_fc1").T
            self.time_fc2 = _get("time_fc2").T
            self.blocks: list[dict[str, mx.array]] = []
            self.layer_heads: list[int] = []
            for i in range(self.cfg.n_layers):
                q_t = _get(f"blocks.{i}.q").T
                n_h_i = int(q_t.shape[1]) // self.cfg.d_head
                self.layer_heads.append(n_h_i)
                blk: dict[str, mx.array] = {
                    "ln1": _get(f"blocks.{i}.ln1"),
                    "ln2": _get(f"blocks.{i}.ln2"),
                    "q": q_t,
                    "k": _get(f"blocks.{i}.k").T,
                    "v": _get(f"blocks.{i}.v").T,
                    "o": _get(f"blocks.{i}.o").T,
                    "fc1": _get(f"blocks.{i}.fc1").T,
                    "fc2": _get(f"blocks.{i}.fc2").T,
                }
                if self.cfg.qk_norm:
                    blk["q_norm"] = _get(f"blocks.{i}.q_norm")
                    blk["k_norm"] = _get(f"blocks.{i}.k_norm")
                self.blocks.append(blk)

        mx.eval(self.tok_emb, self.ln_f, self.time_fc1, self.time_fc2, self.blocks)
        self.scale = 1.0 / math.sqrt(self.cfg.d_head)

    def _forward_bidir(self, tokens: mx.array, timesteps: mx.array) -> mx.array:
        B, T = tokens.shape
        x = self.tok_emb[tokens]
        t_emb = _timestep_embedding_mlx(timesteps * 1000.0, self.cfg.d_model).astype(self.dtype)
        t_emb = nn.gelu_approx(t_emb @ self.time_fc1) @ self.time_fc2
        x = x + t_emb[:, None, :]
        d_h = self.cfg.d_head
        for i, blk in enumerate(self.blocks):
            n_h = self.layer_heads[i]
            if n_h > 0:
                h1 = _rms_norm(x, blk["ln1"])
                q = (h1 @ blk["q"]).reshape(B, T, n_h, d_h)
                k = (h1 @ blk["k"]).reshape(B, T, n_h, d_h)
                v = (h1 @ blk["v"]).reshape(B, T, n_h, d_h)
                if self.cfg.qk_norm:
                    q = _rms_norm(q, blk["q_norm"])
                    k = _rms_norm(k, blk["k_norm"])
                q = mx.fast.rope(
                    q.transpose(0, 2, 1, 3), dims=d_h, traditional=True, base=self.cfg.rope_theta, scale=1.0, offset=0
                )
                k = mx.fast.rope(
                    k.transpose(0, 2, 1, 3), dims=d_h, traditional=True, base=self.cfg.rope_theta, scale=1.0, offset=0
                )
                v = v.transpose(0, 2, 1, 3)
                attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=None)
                merged = attn.transpose(0, 2, 1, 3).reshape(B, T, n_h * d_h)
                x = x + (merged @ blk["o"])
            h2 = _rms_norm(x, blk["ln2"])
            x = x + (nn.gelu_approx(h2 @ blk["fc1"]) @ blk["fc2"])
        return (_rms_norm(x, self.ln_f) @ self.tok_emb.T).astype(mx.float32)

    def forward_all_logits(self, tokens_np: np.ndarray, timesteps_np: np.ndarray) -> np.ndarray:
        """Full bidirectional logits ``(B, T, V)`` in float32 (for parity tests)."""
        logits = self._forward_bidir(
            mx.array(tokens_np, dtype=mx.int32),
            mx.array(timesteps_np, dtype=mx.float32),
        )
        mx.eval(logits)
        return np.asarray(logits)

    def decode_token_piece(self, tok_id: int) -> str:
        if tok_id < 0 or tok_id >= self.clean_vocab or tok_id == EOT_TOKEN:
            return ""
        return self.enc.decode_single_token_bytes(tok_id).decode("utf-8", errors="replace")

    def decode_clean_span(
        self, token_ids: list[int], stop_strings: tuple[str, ...] = ()
    ) -> str:
        clean: list[int] = []
        for tid in token_ids:
            if tid == EOT_TOKEN:
                break
            if 0 <= tid < self.clean_vocab:
                clean.append(tid)
        text = self.enc.decode(clean)
        for s in stop_strings:
            pos = text.find(s)
            if pos != -1:
                text = text[:pos]
        return text

    def _sample_positions(
        self,
        logits_slice: np.ndarray,
        seen_counts: dict[int, int],
        cfg: DiffusionConfig,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample candidate token + confidence for each masked position."""
        n = logits_slice.shape[0]
        x0_hat = np.empty(n, dtype=np.int32)
        conf = np.empty(n, dtype=np.float64)
        rep = cfg.repetition_penalty
        pen_ids = np.fromiter(seen_counts.keys(), dtype=np.int64) if (rep != 1.0 and seen_counts) else None

        for j in range(n):
            lg = logits_slice[j, :self.clean_vocab].astype(np.float64, copy=True)
            if pen_ids is not None and len(pen_ids) > 0:
                vals = lg[pen_ids]
                lg[pen_ids] = np.where(vals > 0.0, vals / rep, vals * rep)

            if cfg.temperature <= 0.0:
                tok = int(np.argmax(lg))
                m = float(np.max(lg))
                probs = np.exp(lg - m)
                c = float(probs[tok] / np.sum(probs))
                x0_hat[j] = tok
                conf[j] = c
                continue

            scaled = lg / cfg.temperature
            if 0 < cfg.top_k < scaled.shape[0]:
                idx = np.argpartition(scaled, -cfg.top_k)[-cfg.top_k:]
                sub = scaled[idx]
                sub -= np.max(sub)
                probs = np.exp(sub)
                probs /= np.sum(probs)
                if 0.0 < cfg.top_p < 1.0:
                    order = np.argsort(probs)[::-1]
                    cut = int(np.searchsorted(np.cumsum(probs[order]), cfg.top_p)) + 1
                    keep = order[:max(cut, 1)]
                    idx = idx[keep]
                    probs = probs[keep]
                    probs /= np.sum(probs)
                pick_i = int(rng.choice(len(idx), p=probs))
                x0_hat[j] = int(idx[pick_i])
                conf[j] = float(probs[pick_i])
            else:
                scaled -= np.max(scaled)
                probs = np.exp(scaled)
                probs /= np.sum(probs)
                if 0.0 < cfg.top_p < 1.0:
                    order = np.argsort(probs)[::-1]
                    cut = int(np.searchsorted(np.cumsum(probs[order]), cfg.top_p)) + 1
                    keep = order[:max(cut, 1)]
                    p_keep = probs[keep]
                    p_keep /= np.sum(p_keep)
                    pick_i = int(rng.choice(len(keep), p=p_keep))
                    x0_hat[j] = int(keep[pick_i])
                    conf[j] = float(p_keep[pick_i])
                else:
                    tok = int(rng.choice(probs.shape[0], p=probs))
                    x0_hat[j] = tok
                    conf[j] = float(probs[tok])
        return x0_hat, conf

    def stream_diffuse(
        self,
        prompt: str,
        diffusion: DiffusionConfig | None = None,
        *,
        right_prompt: str | None = None,
    ) -> Iterator[DiffusionFrame]:
        """Yield a ``DiffusionFrame`` on every denoising step for live TUI animation."""
        cfg = diffusion or DiffusionConfig()
        rng = np.random.default_rng(cfg.seed)

        left_ids = self.enc.encode_ordinary(prompt) if prompt else []
        right_ids = self.enc.encode_ordinary(right_prompt) if right_prompt else []
        max_ctx = self.cfg.max_len
        gen_len = max(1, min(cfg.gen_len, max_ctx - 8))
        avail_ctx = max_ctx - gen_len
        if len(left_ids) + len(right_ids) > avail_ctx:
            keep_r = min(len(right_ids), avail_ctx // 2)
            right_ids = right_ids[:keep_r]
            left_ids = left_ids[-(avail_ctx - len(right_ids)):]

        span_offset = len(left_ids)
        full_tokens = left_ids + [self.mask_id] * gen_len + right_ids
        span = full_tokens[span_offset : span_offset + gen_len]

        block_sz = gen_len if (cfg.block_size <= 0 or cfg.block_size >= gen_len or right_ids) else cfg.block_size
        n_blocks = max(1, math.ceil(gen_len / block_sz))
        total_steps = max(n_blocks, cfg.num_steps)
        steps_per_block = [total_steps // n_blocks + (1 if b < total_steps % n_blocks else 0) for b in range(n_blocks)]

        t0 = time.perf_counter()
        yield DiffusionFrame(
            tokens=list(span),
            newly_unmasked=set(),
            preview_tokens=[self.mask_id] * gen_len,
            confidences=[0.0] * gen_len,
            active_start=0,
            active_end=min(block_sz, gen_len),
            mask_id=self.mask_id,
            stats={
                "step": 0.0,
                "total_steps": float(total_steps),
                "unmasked": 0.0,
                "total_masked": float(gen_len),
                "tok_per_sec": 0.0,
                "steps_per_sec": 0.0,
                "ctx_tokens": float(len(full_tokens)),
                "elapsed_sec": 0.0,
                "active_block": 1.0,
                "total_blocks": float(n_blocks),
            },
        )

        global_step = 0
        early_eot = False
        for b_idx in range(n_blocks):
            if early_eot:
                break
            b_start = b_idx * block_sz
            b_end = min(b_start + block_sz, gen_len)
            b_len = b_end - b_start
            b_steps = steps_per_block[b_idx]

            for s_rem in range(b_steps, 0, -1):
                global_step += 1
                masked_rel = [i for i in range(b_start, b_end) if span[i] == self.mask_id]
                if not masked_rel:
                    break

                n_masked_total = sum(1 for tok in span if tok == self.mask_id)
                t_val = max(0.01, min(1.0, n_masked_total / float(gen_len)))
                logits_mx = self._forward_bidir(
                    mx.array([full_tokens], dtype=mx.int32),
                    mx.array([t_val], dtype=mx.float32),
                )
                mx.eval(logits_mx)
                logits_np = np.asarray(logits_mx[0])

                seen: dict[int, int] = {}
                for tok in span:
                    if tok != self.mask_id and tok != EOT_TOKEN:
                        seen[tok] = seen.get(tok, 0) + 1
                # Also lightly damp copying from recent prompt/prior-turn context in bidirectional attention
                if not right_ids and left_ids:
                    for tok in left_ids[-96:]:
                        if tok != EOT_TOKEN:
                            seen[tok] = seen.get(tok, 0) + 1

                masked_abs = [span_offset + i for i in masked_rel]
                x0_hat, conf = self._sample_positions(logits_np[masked_abs], seen, cfg, rng)

                preview = list(span)
                confs = [1.0 if tok != self.mask_id else 0.0 for tok in span]
                for rel_i, cand, cf in zip(masked_rel, x0_hat.tolist(), conf.tolist()):
                    preview[rel_i] = cand
                    confs[rel_i] = cf

                target_rem = 0 if s_rem == 1 else int(round((s_rem - 1) / float(b_steps) * b_len))
                n_unmask = len(masked_rel) if s_rem == 1 else max(len(masked_rel) - target_rem, 0)
                newly: set[int] = set()
                if n_unmask > 0:
                    scores = conf.copy()
                    if cfg.confidence_jitter > 0.0 and s_rem > 1:
                        u = rng.uniform(1e-6, 1.0 - 1e-6, size=len(scores))
                        gumbel = -np.log(-np.log(u))
                        scores = np.log(np.maximum(scores, 1e-9)) + cfg.confidence_jitter * gumbel
                    order = np.argsort(-scores)[:n_unmask]
                    for idx_in_m in order:
                        rel_i = masked_rel[int(idx_in_m)]
                        tok_i = int(x0_hat[int(idx_in_m)])
                        span[rel_i] = tok_i
                        full_tokens[span_offset + rel_i] = tok_i
                        newly.add(rel_i)

                unmasked_cnt = sum(1 for tok in span if tok != self.mask_id)
                dt = max(time.perf_counter() - t0, 1e-6)
                yield DiffusionFrame(
                    tokens=list(span),
                    newly_unmasked=newly,
                    preview_tokens=preview,
                    confidences=confs,
                    active_start=b_start,
                    active_end=b_end,
                    mask_id=self.mask_id,
                    stats={
                        "step": float(global_step),
                        "total_steps": float(total_steps),
                        "unmasked": float(unmasked_cnt),
                        "total_masked": float(gen_len),
                        "tok_per_sec": unmasked_cnt / dt,
                        "steps_per_sec": global_step / dt,
                        "ctx_tokens": float(len(full_tokens)),
                        "elapsed_sec": dt,
                        "active_block": float(b_idx + 1),
                        "total_blocks": float(n_blocks),
                    },
                )

            if not right_ids and EOT_TOKEN in span[b_start:b_end]:
                for k in range(b_end, gen_len):
                    span[k] = EOT_TOKEN
                    full_tokens[span_offset + k] = EOT_TOKEN
                early_eot = True
