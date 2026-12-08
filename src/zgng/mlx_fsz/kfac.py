"""K-FAC Spectral-Zeta optimizer for MLX — faithful port of the torch version.

Differences forced by MLX's lack of autograd hooks:
- input covariances A are captured through the model's ``cap`` channel during
  the ordinary training forward (zero extra passes);
- pre-activation gradient covariances G are captured through the ``inj``
  channel: computed linear outputs are replaced by leaf arrays and one extra
  forward+backward every ``cov_freq`` steps yields exact dL/dz for every
  linear simultaneously.

Math preserved from src/zgng/kfac_spectral_zeta.py:
- Kronecker factorization exact zeta: log zeta_{G⊗A}(s) = log zeta_G + log zeta_A
- factored Tikhonov damping pi = sqrt(mean_eig_A / mean_eig_G)
- preconditioned direction q_g (q_g^T G_aug q_a ⊙ eig_g^{-s} ⊗ eig_a^{-s}) q_a^T
- optional adaptive exponent s_l = clip(target_spread / sqrt(g_G(0)+g_A(0)))
- Adam grafting: rescale preconditioned direction to Adam-direction norm,
  plain Adam fallback for embeddings / norms / untracked params.
"""

import math

import mlx.core as mx
import mlx.utils
import numpy as np

from .model import cross_entropy_loss

PROJ_NAMES = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj",
              "fc1": "fc1", "fc2": "fc2"}


def zeta_stats_np(log_lam):
    w = np.ones_like(log_lam) / len(log_lam)  # s=0 uniform weights
    mean_log = float((w * log_lam).sum())
    var_log = float((w * (log_lam - mean_log) ** 2).sum())
    return mean_log, var_log


def param_path(key):
    """Map capture key -> path into model parameter tree."""
    if key == "head":
        return ("head",)
    parts = key.split(".")  # b{l}.attn.q / b{l}.mlp.fc1
    l = int(parts[0][1:])
    return ("blocks", l, parts[1], PROJ_NAMES[parts[2]])


def flat_path(path):
    return ".".join(str(p) for p in path)


def _tree_get(tree, path):
    node = tree
    for p in path:
        node = node[p]
    return node


def _tree_set(tree, path, value):
    node = tree
    for p in path[:-1]:
        node = node[p]
    node[path[-1]] = value


def _flatten_augment(x):
    """(B,T,d) -> (B*T, d+1) bias-augmented numpy float32."""
    arr = np.asarray(x, dtype=np.float32)
    B, T, d = arr.shape
    flat = arr.reshape(B * T, d)
    return np.concatenate([flat, np.ones((flat.shape[0], 1))], axis=1)


class KFACZetaMLX:
    def __init__(self, model, *, s=0.5, adaptive=True, target_log_spread=1.5,
                 min_s=0.35, max_s=1.0, damping=3e-3, ema_decay=0.95,
                 eig_freq=25, cov_freq=1, betas=(0.9, 0.99), adam_eps=1e-8,
                 max_out_dim=2048):
        # Skip linears whose output covariance G (out_dim x out_dim) is
        # infeasible — e.g. a 16k-vocab LM head (16001^2 eigensystem).
        # They fall back to the Adam-grafted direction automatically.
        self.keys = []
        for k in model.linear_keys():
            path = param_path(k)
            node = model
            for p in path:
                node = node[p] if isinstance(node, (list, tuple)) else getattr(node, p)
            out_dim = node.weight.shape[0]
            if out_dim <= max_out_dim:
                self.keys.append(k)
        self.s = s
        self.adaptive = adaptive
        self.target_log_spread = target_log_spread
        self.min_s, self.max_s = min_s, max_s
        self.damping = damping
        self.decay = ema_decay
        self.eig_freq = eig_freq
        self.cov_freq = cov_freq
        self.b1, self.b2 = betas
        self.adam_eps = adam_eps
        self.step_count = 0
        self.state = {k: {"A": None, "G": None, "q_a": None, "q_g": None,
                          "eig_a": None, "eig_g": None, "s": s}
                      for k in self.keys}
        self.adam_m = {}
        self.adam_v = {}
        self.last_stats = {}

    # ---- covariance capture -------------------------------------------------
    def update_A(self, cap):
        # NOTE: macOS Accelerate BLAS spuriously raises divide-by-zero/overflow
        # FP flags inside matmul even for finite inputs (results verified
        # bit-exact vs einsum); suppress locally and sanity-check outputs.
        with np.errstate(all="ignore"):
            for k in self.keys:
                xa = _flatten_augment(cap[k + ".in"])
                cov = (xa.T @ xa) / xa.shape[0]
                if not np.isfinite(cov).all():
                    continue
                st = self.state[k]
                st["A"] = cov if st["A"] is None else self.decay * st["A"] + (1 - self.decay) * cov

    def update_G(self, model, cap, xb, yb):
        """One injection forward+backward giving exact pre-activation grads."""
        inj = {k: mx.array(np.asarray(cap[k + ".out"])) for k in self.keys}

        def inj_loss(inj_dict):
            return cross_entropy_loss(model(xb, inj=inj_dict), yb)

        g = mx.grad(inj_loss)(inj)
        mx.eval(g)
        with np.errstate(all="ignore"):
            for k in self.keys:
                arr = np.asarray(g[k], dtype=np.float32)
                B, T, d = arr.shape
                flat = arr.reshape(B * T, d)
                cov = (flat.T @ flat) / flat.shape[0]
                if not np.isfinite(cov).all():
                    continue
                st = self.state[k]
                st["G"] = cov if st["G"] is None else self.decay * st["G"] + (1 - self.decay) * cov

    # ---- eigensystem refresh ------------------------------------------------
    def refresh_eigensystems(self):
        bc = 1.0 - self.decay ** max(self.step_count, 1)
        sqrt_d = math.sqrt(self.damping)
        for k in self.keys:
            st = self.state[k]
            if st["A"] is None or st["G"] is None:
                continue
            a_hat = st["A"].astype(np.float64) / bc
            g_hat = st["G"].astype(np.float64) / bc
            a_hat = 0.5 * (a_hat + a_hat.T)
            g_hat = 0.5 * (g_hat + g_hat.T)
            with np.errstate(all="ignore"):
                ea, qa = np.linalg.eigh(a_hat)
                eg, qg = np.linalg.eigh(g_hat)
            ea = np.maximum(ea, 0.0)
            eg = np.maximum(eg, 0.0)
            a_norm = max(float(ea.mean()), 1e-12)
            g_norm = max(float(eg.mean()), 1e-12)
            pi = min(max(math.sqrt(a_norm / g_norm), 1e-3), 1e3)
            st["q_a"], st["q_g"] = qa, qg
            st["eig_a"] = ea + sqrt_d * pi
            st["eig_g"] = eg + sqrt_d / pi
            if self.adaptive:
                lg = np.log(np.maximum(st["eig_g"], 1e-12))
                la = np.log(np.maximum(st["eig_a"], 1e-12))
                _, var_g = zeta_stats_np(lg)
                _, var_a = zeta_stats_np(la)
                std_log = math.sqrt(max(var_g + var_a, 1e-12))
                st["s"] = min(max(self.target_log_spread / std_log, self.min_s),
                              self.max_s)
            else:
                st["s"] = self.s

    # ---- preconditioning ----------------------------------------------------
    def precondition(self, model, grads, lr, step=None):
        """Returns direction tree mirroring ``grads`` (already Adam-grafted)."""
        self.step_count = step if step is not None else self.step_count + 1
        bc1 = 1.0 - self.b1 ** self.step_count
        bc2 = 1.0 - self.b2 ** self.step_count

        if self.step_count % self.cov_freq == 0 or self.step_count == 1:
            pass  # caller handles capture timing
        if self.step_count == 1 or (self.step_count - 1) % self.eig_freq == 0:
            self.refresh_eigensystems()

        flat = mlx.utils.tree_flatten(grads)
        gmap = dict(flat)
        # Adam moments for every parameter (grafting + fallback)
        adam_dirs = {}
        for path, g in flat:
            g64 = g
            m = self.adam_m.get(path)
            v = self.adam_v.get(path)
            if m is None:
                m = mx.zeros_like(g64)
                v = mx.zeros_like(g64)
            m = self.b1 * m + (1 - self.b1) * g64
            v = self.b2 * v + (1 - self.b2) * (g64 * g64)
            self.adam_m[path] = m
            self.adam_v[path] = v
            adam_dirs[path] = (m / bc1) / (mx.sqrt(v / bc2) + self.adam_eps)

        out = {}
        handled = set()
        svals = []
        for k in self.keys:
            st = self.state[k]
            if st["q_a"] is None:
                continue
            wp = param_path(k) + ("weight",)
            bp = param_path(k) + ("bias",)
            wkey = flat_path(wp)
            bkey = flat_path(bp)
            if wkey not in gmap or bkey not in gmap:
                continue
            m_w = np.array(self.adam_m[wkey] / bc1, dtype=np.float64)
            m_b = np.array(self.adam_m[bkey] / bc1, dtype=np.float64)
            grad_aug = np.concatenate([m_w, m_b[:, None]], axis=1)  # (out, in+1)
            s_l = st["s"]
            svals.append(s_l)
            inv_g = st["eig_g"] ** (-s_l)
            inv_a = st["eig_a"] ** (-s_l)
            with np.errstate(all="ignore"):
                proj = st["q_g"].T @ grad_aug @ st["q_a"]
                scaled = proj * inv_g[:, None] * inv_a[None, :]
                precond = st["q_g"] @ scaled @ st["q_a"].T
            if not np.isfinite(precond).all():
                precond = grad_aug  # safe fallback
            # graft: match Adam-direction norm
            a_w = np.array(adam_dirs[wkey], dtype=np.float64)
            a_b = np.array(adam_dirs[bkey], dtype=np.float64)
            adam_aug = np.concatenate([a_w, a_b[:, None]], axis=1)
            pn = float(np.linalg.norm(precond))
            an = float(np.linalg.norm(adam_aug))
            if pn > 1e-12:
                precond = precond * (an / pn)
            else:
                precond = adam_aug
            _tree_set(grads, wp, mx.array(precond[:, :-1].astype(np.float32)))
            _tree_set(grads, bp, mx.array(precond[:, -1].astype(np.float32)))
            handled.add(wkey)
            handled.add(bkey)

        # Adam fallback for embeddings / norms / anything untracked
        for path, g in flat:
            if path not in handled:
                node = grads
                parts = self._split_path(path)
                _tree_set(grads, parts, adam_dirs[path])

        self.last_stats = {"s_mean": float(np.mean(svals)) if svals else self.s,
                           "s_min": float(np.min(svals)) if svals else self.s,
                           "s_max": float(np.max(svals)) if svals else self.s}
        return grads

    @staticmethod
    def _split_path(flatpath):
        parts = []
        for piece in str(flatpath).split("."):
            parts.append(int(piece) if piece.isdigit() else piece)
        return tuple(parts)

    # ---- capture orchestration ----------------------------------------------
    def process_step(self, model, cap, xb, yb, step):
        """Call each training step AFTER mx.eval of the training pass."""
        self.update_A(cap)
        if step % self.cov_freq == 0 or step == 1:
            self.update_G(model, cap, xb, yb)
