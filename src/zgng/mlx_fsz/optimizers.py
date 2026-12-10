"""Muon and Shampoo matrix-preconditioned optimizers in MLX.

Provides clean, fair baselines alongside ``KFACZetaMLX``:
- ``MuonMLX``: Keller Jordan / Moonlight Muon — Nesterov momentum with 5-step
  quintic Newton-Schulz polar orthogonalization on 2D hidden linear weights
  (RMS-matched via ``0.2 * sqrt(max(m, n))``) and decoupled 2D-only AdamW
  fallback on embeddings, output heads, biases, and norms.
- ``ShampooMLX``: Kronecker gradient-covariance preconditioning
  ``L^{-1/4} M R^{-1/4}`` with unit-trace relative damping, GPU coupled
  Newton-Schulz fourth-root inverse, and Adam grafting on the same tracked
  hidden linear weights (zero custom-VJP capture required).
"""

import mlx.core as mx
import mlx.utils
import numpy as np

from .kfac import flat_path, model_param_path


def _newton_schulz_polar5(g):
    """5-step quintic Newton-Schulz polar orthogonalization (Keller Jordan)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.astype(mx.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    norm = mx.sqrt(mx.sum(x * x)) + 1e-7
    x = x / norm
    for _ in range(5):
        aa = x @ x.T
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x
    if transposed:
        x = x.T
    return x


def _ns_inv_fourth(mat, iters=12):
    """Compute M^{-1/4} for unit-trace SPD matrix via two coupled Newton-Schulz stages."""
    norm = mx.maximum(mx.sqrt(mx.sum(mat * mat)), 1e-12)
    y = mat / norm
    ident = mx.eye(mat.shape[0], dtype=mat.dtype)
    z = ident
    for _ in range(iters):
        t = 0.5 * (3.0 * ident - z @ y)
        y = y @ t
        z = t @ z
    # y converges to (mat / norm)^{+1/2}, so mat^{1/2} = y * sqrt(norm)
    m_sqrt = y * mx.sqrt(norm)
    norm2 = mx.maximum(mx.sqrt(mx.sum(m_sqrt * m_sqrt)), 1e-12)
    y2 = m_sqrt / norm2
    z2 = ident
    for _ in range(iters):
        t2 = 0.5 * (3.0 * ident - z2 @ y2)
        y2 = y2 @ t2
        z2 = t2 @ z2
    return z2 / mx.sqrt(norm2)


def _tracked_weight_keys(model, max_out_dim=4096):
    keys = []
    for k in model.linear_keys():
        path = model_param_path(model, k)
        node = model
        for p in path:
            node = node[p] if isinstance(node, (list, tuple)) else getattr(node, p)
        out_dim, in_dim = node.weight.shape
        if out_dim <= max_out_dim and max(out_dim, in_dim) <= max_out_dim:
            keys.append((k, flat_path(path + ("weight",)), out_dim, in_dim))
    return keys


class MuonMLX:
    """Moonlight-scaled Muon on hidden 2D linears + 2D-WD AdamW fallback."""

    def __init__(self, model, *, momentum=0.95, nesterov=True,
                 betas=(0.9, 0.999), adam_eps=1e-8, max_out_dim=4096,
                 rms_scale=0.2):
        self.momentum = momentum
        self.nesterov = nesterov
        self.b1, self.b2 = betas
        self.adam_eps = adam_eps
        self.rms_scale = rms_scale
        self.tracked = {wkey: (out_d, in_d)
                        for _, wkey, out_d, in_d in _tracked_weight_keys(model, max_out_dim)}
        self.muon_buf = {}
        self.adam_m = {}
        self.adam_v = {}
        self.step_count = 0

    def precondition(self, model, grads, lr, step=None):
        del model, lr
        self.step_count = step if step is not None else self.step_count + 1
        bc1 = 1.0 - self.b1 ** self.step_count
        bc2 = 1.0 - self.b2 ** self.step_count

        flat = mlx.utils.tree_flatten(grads)
        out = []
        for path, g in flat:
            if path in self.tracked:
                buf = self.muon_buf.get(path)
                buf = g if buf is None else self.momentum * buf + g
                self.muon_buf[path] = buf
                u = (g + self.momentum * buf) if self.nesterov else buf
                orth = _newton_schulz_polar5(u)
                out_d, in_d = self.tracked[path]
                scale = self.rms_scale * (max(out_d, in_d) ** 0.5)
                out.append((path, orth * scale))
            else:
                m = self.adam_m.get(path)
                v = self.adam_v.get(path)
                if m is None:
                    m = mx.zeros_like(g)
                    v = mx.zeros_like(g)
                m = self.b1 * m + (1.0 - self.b1) * g
                v = self.b2 * v + (1.0 - self.b2) * (g * g)
                self.adam_m[path] = m
                self.adam_v[path] = v
                out.append((path, (m / bc1) / (mx.sqrt(v / bc2) + self.adam_eps)))
        return mlx.utils.tree_unflatten(out)

    def state_arrays(self):
        return (self.muon_buf, self.adam_m, self.adam_v)


class ShampooMLX:
    """Adam-grafted Kronecker gradient Shampoo (L^{-1/4} M R^{-1/4}) on GPU."""

    def __init__(self, model, *, damping=0.05, ema_decay=0.95, eig_freq=50,
                 cov_freq=2, betas=(0.9, 0.999), adam_eps=1e-8,
                 max_out_dim=4096):
        self.damping = damping
        self.decay = ema_decay
        self.eig_freq = eig_freq
        self.cov_freq = cov_freq
        self.b1, self.b2 = betas
        self.adam_eps = adam_eps
        self.tracked = _tracked_weight_keys(model, max_out_dim)
        self.tracked_map = {wkey: k for k, wkey, _, _ in self.tracked}
        self.state = {
            k: {"L": None, "R": None, "P_L": None, "P_R": None}
            for k, _, _, _ in self.tracked
        }
        self.adam_m = {}
        self.adam_v = {}
        self.cov_count = 0
        self.step_count = 0
        self._last_eig_step = None

    def _refresh(self):
        bc = 1.0 - self.decay ** max(self.cov_count, 1)
        eval_list = []
        pending = {}
        for k, _, _, _ in self.tracked:
            st = self.state[k]
            if st["L"] is None or st["R"] is None:
                continue
            l_hat = 0.5 * (st["L"] + st["L"].T) / bc
            dl = l_hat.shape[0]
            l_norm = mx.maximum(mx.trace(l_hat) / dl, 1e-12)
            ml = l_hat + (self.damping * l_norm) * mx.eye(dl, dtype=l_hat.dtype)
            pl = _ns_inv_fourth(ml / mx.maximum(mx.trace(ml) / dl, 1e-12))

            r_hat = 0.5 * (st["R"] + st["R"].T) / bc
            dr = r_hat.shape[0]
            r_norm = mx.maximum(mx.trace(r_hat) / dr, 1e-12)
            mr = r_hat + (self.damping * r_norm) * mx.eye(dr, dtype=r_hat.dtype)
            pr = _ns_inv_fourth(mr / mx.maximum(mx.trace(mr) / dr, 1e-12))

            pending[k] = (pl, pr)
            eval_list.extend((pl, pr))

        if eval_list:
            mx.eval(*eval_list)
            for k, (pl, pr) in pending.items():
                if bool(mx.all(mx.isfinite(pl))) and bool(mx.all(mx.isfinite(pr))):
                    self.state[k]["P_L"] = pl
                    self.state[k]["P_R"] = pr

    def precondition(self, model, grads, lr, step=None):
        del model
        self.step_count = step if step is not None else self.step_count + 1
        bc1 = 1.0 - self.b1 ** self.step_count
        bc2 = 1.0 - self.b2 ** self.step_count

        flat = mlx.utils.tree_flatten(grads)
        gmap = dict(flat)

        cov_arrays = []
        if self.step_count == 1 or self.step_count % self.cov_freq == 0:
            self.cov_count += 1
            for k, wkey, _, _ in self.tracked:
                if wkey not in gmap:
                    continue
                g = gmap[wkey]
                st = self.state[k]
                l_cov = g @ g.T
                r_cov = g.T @ g
                st["L"] = ((1.0 - self.decay) * l_cov if st["L"] is None
                           else self.decay * st["L"] + (1.0 - self.decay) * l_cov)
                st["R"] = ((1.0 - self.decay) * r_cov if st["R"] is None
                           else self.decay * st["R"] + (1.0 - self.decay) * r_cov)
                cov_arrays.extend((st["L"], st["R"]))

        need_ref = (lr != 0.0) and (
            self._last_eig_step is None
            or (self.step_count - self._last_eig_step) >= self.eig_freq
        )
        if need_ref:
            if cov_arrays:
                mx.eval(*cov_arrays)
                cov_arrays = []
            self._last_eig_step = self.step_count
            self._refresh()

        out = []
        for path, g in flat:
            m = self.adam_m.get(path)
            v = self.adam_v.get(path)
            if m is None:
                m = mx.zeros_like(g)
                v = mx.zeros_like(g)
            m = self.b1 * m + (1.0 - self.b1) * g
            v = self.b2 * v + (1.0 - self.b2) * (g * g)
            self.adam_m[path] = m
            self.adam_v[path] = v
            adam_d = (m / bc1) / (mx.sqrt(v / bc2) + self.adam_eps)

            k = self.tracked_map.get(path)
            if k is not None and self.state[k]["P_L"] is not None:
                st = self.state[k]
                pre = st["P_L"] @ (m / bc1) @ st["P_R"]
                pn = mx.sqrt(mx.sum(pre * pre))
                an = mx.sqrt(mx.sum(adam_d * adam_d))
                valid = mx.all(mx.isfinite(pre)) & (pn > 1e-12)
                d = mx.where(valid, pre * (an / mx.maximum(pn, 1e-12)), adam_d)
                out.append((path, d))
            else:
                out.append((path, adam_d))
        self._pending_covs = cov_arrays
        return mlx.utils.tree_unflatten(out)

    def state_arrays(self):
        return (self.adam_m, self.adam_v, *getattr(self, "_pending_covs", []))
