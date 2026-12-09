"""Fast Apple Silicon MLX Metal (KV-cached) inference engine for ``jax_fsz`` checkpoints.

Loads either a compact weights-only ``*_weights_fp16.npz`` or a full training
checkpoint ``ckpt_step_*.npz`` (prefix ``params.``), runs prefill + cached
single-token decode on Metal GPU via MLX, and streams GPT-2 BPE tokens.
"""

from __future__ import annotations

import codecs
from dataclasses import dataclass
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
