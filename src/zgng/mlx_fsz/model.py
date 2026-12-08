"""MLX transformer for Fisher spectral-zeta experiments.

Faithful port of the PyTorch FSZ transformer design:
- separate q/k/v/o projections so per-head scaling can fold into o_proj
- ``head_scales`` argument: shape (n_layers, n_heads), multiplied into
  per-head attention outputs before the output projection. Passed as a plain
  argument (not a module parameter) so autodiff can differentiate through it
  for Fisher estimation without training it directly.
- optional in-loop head gate (Mode A diagonal spectral gating)
- K-FAC covariance capture / injection channel:
  ``cap`` (mutable dict) records per-linear inputs/outputs during the forward
  pass; ``inj`` substitutes computed linear outputs with leaf arrays so a
  single backward pass yields exact pre-activation gradients for every linear
  layer simultaneously (MLX has no backward hooks).
"""

import mlx.core as mx
import mlx.nn as nn


def softmax(x, axis=-1):
    return mx.softmax(x, axis=axis)


def _linear(linear, x, key, cap, inj):
    z = linear(x)
    if cap is not None:
        cap[key + ".in"] = x
        cap[key + ".out"] = z
    if inj is not None and key in inj:
        z = inj[key]
    return z


class FSZAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

    def __call__(self, x, mask, head_scale=None, cap=None, inj=None, prefix=""):
        B, T, _ = x.shape
        H, dh = self.n_heads, self.d_head
        q = _linear(self.q_proj, x, prefix + ".q", cap, inj)
        k = _linear(self.k_proj, x, prefix + ".k", cap, inj)
        v = _linear(self.v_proj, x, prefix + ".v", cap, inj)
        q = q.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        scores = (q @ k.transpose(0, 1, 3, 2)) / (dh ** 0.5)
        scores = scores + mask
        attn = softmax(scores)
        ho = (attn @ v).transpose(0, 2, 1, 3)  # (B, T, H, dh)
        if head_scale is not None:
            ho = ho * head_scale[None, None, :, None]
        merged = ho.reshape(B, T, H * dh)
        if cap is not None:
            cap[prefix + ".o.in"] = merged
        zo = self.o_proj(merged)
        if cap is not None:
            cap[prefix + ".o.out"] = zo
        if inj is not None and prefix + ".o" in inj:
            zo = inj[prefix + ".o"]
        return zo


class MLP(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def __call__(self, x, cap=None, inj=None, prefix=""):
        z1 = _linear(self.fc1, x, prefix + ".fc1", cap, inj)
        h = nn.gelu(z1)
        if cap is not None:
            cap[prefix + ".fc2.in"] = h
        z2 = self.fc2(h)
        if cap is not None:
            cap[prefix + ".fc2.out"] = z2
        if inj is not None and prefix + ".fc2" in inj:
            z2 = inj[prefix + ".fc2"]
        return z2


class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, gate_mode=None):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = FSZAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, d_ff)
        self.gate_mode = gate_mode
        if gate_mode in ("learned", "spectral"):
            self.gate_logits = mx.zeros((n_heads,))

    def __call__(self, x, mask, head_scale=None, spectral_diag=None,
                 cap=None, inj=None, prefix=""):
        hs = head_scale
        if self.gate_mode == "learned":
            g = mx.sigmoid(self.gate_logits)
            hs = g if hs is None else hs * g
        elif self.gate_mode == "spectral" and spectral_diag is not None:
            # Mode A: diagonal of the (detached) spectral operator combined
            # multiplicatively with a learned correction around 1.
            g = spectral_diag * mx.sigmoid(self.gate_logits)
            hs = g if hs is None else hs * g
        a = self.attn(self.ln1(x), mask, hs, cap, inj, prefix + ".attn")
        x = x + a
        x = x + self.mlp(self.ln2(x), cap, inj, prefix + ".mlp")
        return x


class FSZTransformerMLX(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=8, n_layers=4,
                 d_ff=1024, max_len=512, gate_mode=None):
        super().__init__()
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = [Block(d_model, n_heads, d_ff, gate_mode)
                       for _ in range(n_layers)]
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def causal_mask(self, T):
        return nn.MultiHeadAttention.create_additive_causal_mask(T)

    def __call__(self, tokens, head_scales=None, spectral_diags=None,
                 cap=None, inj=None):
        B, T = tokens.shape
        pos = mx.arange(T)
        x = self.tok_emb(tokens) + self.pos_emb(pos)[None, :, :]
        mask = self.causal_mask(T)
        for l, blk in enumerate(self.blocks):
            hs = head_scales[l] if head_scales is not None else None
            sd = spectral_diags[l] if spectral_diags is not None else None
            x = blk(x, mask, hs, sd, cap, inj, f"b{l}")
        h = self.ln_f(x)
        z = _linear(self.head, h, "head", cap, inj)
        return z

    def default_head_scales(self):
        return mx.ones((self.n_layers, self.n_heads))

    def linear_keys(self):
        """K-FAC-tracked linear keys in forward order."""
        keys = []
        for l in range(self.n_layers):
            keys += [f"b{l}.attn.q", f"b{l}.attn.k", f"b{l}.attn.v",
                     f"b{l}.attn.o", f"b{l}.mlp.fc1", f"b{l}.mlp.fc2"]
        keys.append("head")
        return keys

    def count_params(self):
        import mlx.utils
        leaves = [v for _, v in mlx.utils.tree_flatten(self.parameters())
                  if isinstance(v, mx.array)]
        return sum(int(v.size) for v in leaves)


def cross_entropy_loss(logits, targets):
    """Mean token CE. logits (B,T,V), targets (B,T) int."""
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    nll = -mx.take_along_axis(logp, targets[:, :, None], axis=-1).squeeze(-1)
    return nll.mean()


def per_example_loss_fn(model, head_scales):
    """Closure mapping (tokens, targets) of ONE example to scalar CE.

    ``tokens`` (T,) int, ``targets`` (T,) int. vmappable.
    """
    def fn(tokens, targets):
        logits = model(tokens[None], head_scales=head_scales)[0]
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(logp, targets[:, None], axis=-1).squeeze(-1)
        return nll.mean()
    return fn
