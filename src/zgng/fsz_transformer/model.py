"""Fisher Spectral-Zeta Gated Transformer architecture."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as Fnn
from torch import nn

from .spectral_head_fisher import HeadSpectralFisherGate


@dataclass
class FSZTransformerConfig:
    vocab_size: int = 64
    num_classes: int = 64
    max_seq_len: int = 32
    d_model: int = 64
    n_heads: int = 8
    n_layers: int = 2
    d_ff: int = 128
    causal: bool = True
    dropout: float = 0.0
    task_mode: str = "lm"  # "lm" (next-token all positions) or "classify" (last token)
    # Gating & spectral-zeta config
    gate_type: str = "spectral_zeta"
    gating_mode: str = "mode_a"
    filter_mode: str = "high_curvature"
    init_s: float = 1.0
    learnable_s: bool = True
    init_tau: float = 0.05
    learnable_tau: bool = True
    fisher_eps: float = 1e-4
    fisher_ema_decay: float = 0.95
    fisher_update_freq: int = 1
    min_gate: float = 0.05
    residual_bypass: float = 0.0
    use_token_routing: bool = True
    normalize_spectrum: bool = False
    # Optional Beurling prime-inspired spectral generator module
    num_beurling_generators: int = 4
    beurling_reg_weight: float = 0.01
    # Optional sparse inference threshold (0.0 disables skipping)
    sparse_inference_threshold: float = 0.0


class FSZMultiHeadAttention(nn.Module):
    """Multi-head self-attention with differentiable Fisher Spectral-Zeta head gating."""

    def __init__(self, config: FSZTransformerConfig) -> None:
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.causal = config.causal
        self.sparse_inference_threshold = float(config.sparse_inference_threshold)

        self.q_proj = nn.Linear(config.d_model, config.d_model)
        self.k_proj = nn.Linear(config.d_model, config.d_model)
        self.v_proj = nn.Linear(config.d_model, config.d_model)
        self.o_proj = nn.Linear(config.d_model, config.d_model)
        self.attn_dropout = nn.Dropout(config.dropout)

        self.head_gate = HeadSpectralFisherGate(
            num_heads=config.n_heads,
            d_model=config.d_model,
            gate_type=config.gate_type,
            gating_mode=config.gating_mode,
            filter_mode=config.filter_mode,
            init_s=config.init_s,
            learnable_s=config.learnable_s,
            init_tau=config.init_tau,
            learnable_tau=config.learnable_tau,
            eps=config.fisher_eps,
            ema_decay=config.fisher_ema_decay,
            min_gate=config.min_gate,
            residual_bypass=config.residual_bypass,
            use_token_routing=config.use_token_routing,
            fisher_update_freq=config.fisher_update_freq,
            normalize_spectrum=config.normalize_spectrum,
        )

        mask = torch.triu(torch.ones(config.max_seq_len, config.max_seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask)
        self.register_buffer("head_scale", torch.ones(config.n_heads))
        self._ablate_head: int | None = None
        self._ablate_heads: set[int] = set()
        self.last_head_redundancy: float = 0.0

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x_norm.shape
        q_all = self.q_proj(x_norm).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k_all = self.k_proj(x_norm).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v_all = self.v_proj(x_norm).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        active_mask = self.head_gate.active_head_mask(self.sparse_inference_threshold)
        if not self.training:
            active_mask = active_mask & (self.head_scale.abs() > 1e-8)
        if self._ablate_heads:
            active_mask = active_mask.clone()
            for h_idx in self._ablate_heads:
                active_mask[h_idx] = False
        executed_heads = int(active_mask.sum().item())

        if executed_heads == 0:
            head_out = torch.zeros_like(q_all)
        elif executed_heads < self.n_heads:
            # Sparse inference execution: only compute attention for active heads
            active_idx = torch.nonzero(active_mask, as_tuple=False).flatten()
            q = q_all[:, active_idx]
            k = k_all[:, active_idx]
            v = v_all[:, active_idx]
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if self.causal:
                scores = scores.masked_fill(self.causal_mask[:seq_len, :seq_len], float("-inf"))
            attn = self.attn_dropout(torch.softmax(scores, dim=-1))
            active_out = attn @ v
            head_out = torch.zeros_like(q_all)
            head_out[:, active_idx] = active_out
        else:
            scores = (q_all @ k_all.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if self.causal:
                scores = scores.masked_fill(self.causal_mask[:seq_len, :seq_len], float("-inf"))
            attn = self.attn_dropout(torch.softmax(scores, dim=-1))
            head_out = attn @ v_all  # (B, H, T, d_h)

        # Measure pairwise attention-head output redundancy (detached diagnostic)
        with torch.no_grad():
            flat_heads = head_out.detach().permute(1, 0, 2, 3).reshape(self.n_heads, -1)
            normed = flat_heads / flat_heads.norm(dim=1, keepdim=True).clamp_min(1e-8)
            sim = (normed @ normed.T).abs()
            offdiag = sim.sum() - torch.diagonal(sim).sum()
            self.last_head_redundancy = float(offdiag / max(self.n_heads * (self.n_heads - 1), 1))

        gated_out, _ = self.head_gate(head_out, x_norm, executed_heads=executed_heads)
        gated_out = gated_out * self.head_scale.view(1, self.n_heads, 1, 1)

        if self._ablate_head is not None or self._ablate_heads:
            gated_out = gated_out.clone()
            if self._ablate_head is not None:
                gated_out[:, self._ablate_head] = 0.0
            for h_idx in self._ablate_heads:
                gated_out[:, h_idx] = 0.0

        merged = gated_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(merged)


class FSZTransformerBlock(nn.Module):
    def __init__(self, config: FSZTransformerConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = FSZMultiHeadAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.fc1 = nn.Linear(config.d_model, config.d_ff)
        self.fc2 = nn.Linear(config.d_ff, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.ln1(x)))
        x = x + self.dropout(self.fc2(Fnn.gelu(self.fc1(self.ln2(x)))))
        return x


class FSZTransformer(nn.Module):
    """Configurable Transformer with Fisher Spectral-Zeta attention-head gating."""

    def __init__(self, config: FSZTransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.blocks = nn.ModuleList([FSZTransformerBlock(config) for _ in range(config.n_layers)])
        self.ln_f = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.num_classes)

        # Optional Beurling prime-inspired spectral generator module (isolated)
        self.beurling_modules: nn.ModuleList | None = None
        if config.gate_type == "spectral_zeta_beurling":
            from .beurling_primes import BeurlingSpectralRegularizer

            self.beurling_modules = nn.ModuleList(
                [BeurlingSpectralRegularizer(num_generators=config.num_beurling_generators) for _ in range(config.n_layers)]
            )

    def head_gates(self) -> list[HeadSpectralFisherGate]:
        return [block.attn.head_gate for block in self.blocks]

    def set_fisher_tracking(self, enabled: bool) -> None:
        for gate in self.head_gates():
            gate._track_fisher = bool(enabled)

    def set_sparse_inference_threshold(self, threshold: float) -> None:
        for block in self.blocks:
            block.attn.sparse_inference_threshold = float(threshold)

    @torch.no_grad()
    def set_head_scales(self, scales: torch.Tensor) -> None:
        """Set per-head multipliers across all layers (shape ``(L, H)`` or ``(L*H,)``)."""
        reshaped = scales.reshape(self.config.n_layers, self.config.n_heads)
        for l_idx, block in enumerate(self.blocks):
            block.attn.head_scale.copy_(reshaped[l_idx].to(block.attn.head_scale.device, block.attn.head_scale.dtype))

    @torch.no_grad()
    def reset_head_scales(self) -> None:
        for block in self.blocks:
            block.attn.head_scale.fill_(1.0)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = tokens.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(f"sequence length {seq_len} exceeds max_seq_len {self.config.max_seq_len}")
        pos = torch.arange(seq_len, device=tokens.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.tok_emb(tokens) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        if self.config.task_mode == "classify":
            return self.head(x[:, -1, :])
        return self.head(x)

    def auxiliary_loss(self) -> tuple[torch.Tensor, dict[str, float]]:
        """Optional Beurling spectral-generator regularization loss (zero otherwise)."""
        device = self.head.weight.device
        dtype = self.head.weight.dtype
        if self.beurling_modules is None:
            return torch.zeros((), device=device, dtype=dtype), {}
        total = torch.zeros((), device=device, dtype=dtype)
        fit_losses = []
        complexity_losses = []
        for block, bmod in zip(self.blocks, self.beurling_modules, strict=True):
            evals = block.attn.head_gate.cached_eigenvalues.detach()
            b_loss, info = bmod(evals, eps=self.config.fisher_eps)
            total = total + b_loss
            fit_losses.append(info["beurling_fit_loss"])
            complexity_losses.append(info["beurling_complexity_loss"])
        total = total / max(len(self.beurling_modules), 1)
        return self.config.beurling_reg_weight * total, {
            "beurling_fit_loss": float(sum(fit_losses) / len(fit_losses)),
            "beurling_complexity_loss": float(sum(complexity_losses) / len(complexity_losses)),
        }

    def export_spectral_state(self) -> list[dict[str, Any]]:
        """Interface for sharing layer spectral geometry with a Fisher spectral-zeta optimizer."""
        exported = []
        for layer_idx, block in enumerate(self.blocks):
            gate = block.attn.head_gate
            op, phi, evals = gate.spectral_operator()
            exported.append(
                {
                    "layer": layer_idx,
                    "fisher": gate.current_fisher(),
                    "eigenvalues": evals,
                    "eigenvectors": gate.cached_eigenvectors.detach(),
                    "filter_values": phi.detach(),
                    "spectral_operator": op.detach(),
                    "s": float(gate.spectral_s().detach().cpu()),
                    "tau": float(gate.spectral_tau().detach().cpu()),
                }
            )
        return exported

    def diagnostics(self) -> dict[str, Any]:
        """Collect per-layer spectral, gate, redundancy, and optional Beurling diagnostics."""
        layers = []
        for idx, block in enumerate(self.blocks):
            info = block.attn.head_gate.spectral_metrics()
            info["layer"] = idx
            info["head_output_redundancy"] = block.attn.last_head_redundancy
            if self.beurling_modules is not None:
                evals = block.attn.head_gate.cached_eigenvalues.detach()
                info["beurling"] = self.beurling_modules[idx].summary(evals, eps=self.config.fisher_eps)
            layers.append(info)
        return {
            "layers": layers,
            "mean_effective_spectral_rank": sum(l["effective_spectral_rank"] for l in layers) / len(layers),
            "mean_gate_entropy": sum(l["gate_entropy"] for l in layers) / len(layers),
            "mean_head_redundancy": sum(l["head_output_redundancy"] for l in layers) / len(layers),
            "mean_offdiag_fisher_ratio": sum(l["fisher_offdiag_energy_ratio"] for l in layers) / len(layers),
            "executed_head_fraction": sum(l["executed_heads"] for l in layers) / max(sum(l["total_heads"] for l in layers), 1),
        }
