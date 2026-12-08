"""K-FAC Spectral-Zeta optimizer for MLX — faithful port of the torch version.

Differences forced by MLX's lack of autograd hooks:
- input covariances A are captured through the model's ``cap`` channel during
  the ordinary training forward (zero extra passes);
- pre-activation cotangents dL/dz are captured by custom linear VJPs during
  the ordinary training backward, so G covariance updates also require zero
  extra passes.

Math preserved from src/zgng/kfac_spectral_zeta.py:
- Kronecker factorization exact zeta: log zeta_{G⊗A}(s) = log zeta_G + log zeta_A
- factored Tikhonov damping pi = sqrt(mean_eig_A / mean_eig_G)
- preconditioned direction q_g (q_g^T G_aug q_a ⊙ eig_g^{-s} ⊗ eig_a^{-s}) q_a^T
- optional adaptive exponent s_l = clip(target_spread / sqrt(g_G(0)+g_A(0)))
- Adam grafting: rescale preconditioned direction to Adam-direction norm,
  plain Adam fallback for embeddings / norms / untracked params.
"""

import math
from contextlib import contextmanager

import mlx.core as mx
import mlx.utils
import numpy as np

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


def _input_covariance(x):
    """Bias-augmented input covariance computed without copying activations."""
    flat = x.reshape(-1, x.shape[-1])
    augmented = mx.concatenate(
        [flat, mx.ones((flat.shape[0], 1), dtype=flat.dtype)], axis=1)
    return (augmented.T @ augmented) / flat.shape[0]


def _output_cotangent_covariance(g):
    """Mean per-token unscaled cotangent outer product, computed on device."""
    flat = g.reshape(-1, g.shape[-1])
    return (flat.T @ flat) * flat.shape[0]


@contextmanager
def _cpu_covariance_device():
    """Use CPU matmuls for covariance accumulation (GPU fp32 is too lossy)."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


class KFACZetaMLX:
    def __init__(self, model, *, s=0.5, adaptive=True, target_log_spread=1.5,
                 min_s=0.35, max_s=1.0, damping=0.05, damping_mode="relative",
                 ema_decay=0.95, eig_freq=25, cov_freq=1, betas=(0.9, 0.999),
                 adam_eps=1e-8, max_out_dim=2048, input_only=False):
        if damping_mode not in ("relative", "absolute"):
            raise ValueError(f"unknown damping_mode: {damping_mode}")
        # Skip linears whose output covariance G (out_dim x out_dim) is
        # infeasible — e.g. a 16k-vocab LM head (16001^2 eigensystem).
        # They fall back to the Adam-grafted direction automatically.
        self.keys = []
        self.out_dims = {}
        for k in model.linear_keys():
            path = param_path(k)
            node = model
            for p in path:
                node = node[p] if isinstance(node, (list, tuple)) else getattr(node, p)
            out_dim = node.weight.shape[0]
            if out_dim <= max_out_dim:
                self.keys.append(k)
                self.out_dims[k] = out_dim
        self.s = s
        self.adaptive = adaptive
        self.input_only = input_only
        self.target_log_spread = target_log_spread
        self.min_s, self.max_s = min_s, max_s
        self.damping = damping
        self.damping_mode = damping_mode
        self.decay = ema_decay
        self.eig_freq = eig_freq
        self.cov_freq = cov_freq
        self.b1, self.b2 = betas
        self.adam_eps = adam_eps
        self.step_count = 0
        self.a_count = 0
        self.g_count = 0
        self.state = {k: {"A": None, "G": None, "q_a": None, "q_g": None,
                          "eig_a": None, "eig_g": None, "P_a": None, "P_g": None,
                          "s": s}
                      for k in self.keys}
        self.adam_m = {}
        self.adam_v = {}
        self.last_stats = {}

    # ---- covariance capture -------------------------------------------------
    def update_A(self, cap):
        self.a_count += 1
        with _cpu_covariance_device():
            covs = [(k, _input_covariance(cap[k + ".in"])) for k in self.keys]
            mx.eval(*[cov for _, cov in covs])
        with np.errstate(all="ignore"):
            for k, cov_mx in covs:
                cov = np.asarray(cov_mx, dtype=np.float32)
                if not np.isfinite(cov).all():
                    continue
                st = self.state[k]
                st["A"] = ((1 - self.decay) * cov if st["A"] is None
                           else self.decay * st["A"] + (1 - self.decay) * cov)

    def update_G(self, cap):
        """EMA-update G from exact cotangents captured in the training backward."""
        if self.input_only:
            return
        self.g_count += 1
        with _cpu_covariance_device():
            covs = [(k, _output_cotangent_covariance(cap[k + ".grad"]))
                    for k in self.keys]
            mx.eval(*[cov for _, cov in covs])
        with np.errstate(all="ignore"):
            for k, cov_mx in covs:
                cov = np.asarray(cov_mx, dtype=np.float32)
                if not np.isfinite(cov).all():
                    continue
                st = self.state[k]
                st["G"] = ((1 - self.decay) * cov if st["G"] is None
                           else self.decay * st["G"] + (1 - self.decay) * cov)

    # ---- eigensystem refresh ------------------------------------------------
    def refresh_eigensystems(self):
        bc_a = 1.0 - self.decay ** max(self.a_count, 1)
        bc_g = 1.0 - self.decay ** max(self.g_count, 1)
        sqrt_d = math.sqrt(self.damping)
        for k in self.keys:
            st = self.state[k]
            if st["A"] is None or (st["G"] is None and not self.input_only):
                continue
            a_hat = st["A"].astype(np.float64) / bc_a
            a_hat = 0.5 * (a_hat + a_hat.T)
            if self.input_only:
                eg = np.ones(self.out_dims[k], dtype=np.float64)
                qg = np.eye(self.out_dims[k], dtype=np.float64)
                with np.errstate(all="ignore"):
                    ea, qa = np.linalg.eigh(a_hat)
            else:
                g_hat = st["G"].astype(np.float64) / bc_g
                g_hat = 0.5 * (g_hat + g_hat.T)
                with np.errstate(all="ignore"):
                    ea, qa = np.linalg.eigh(a_hat)
                    eg, qg = np.linalg.eigh(g_hat)
            ea = np.maximum(ea, 0.0)
            eg = np.maximum(eg, 0.0)
            a_norm = max(float(ea.mean()), 1e-12)
            g_norm = max(float(eg.mean()), 1e-12)
            if self.damping_mode == "relative":
                d_a = self.damping * a_norm
                d_g = self.damping * g_norm
            else:
                pi = min(max(math.sqrt(a_norm / g_norm), 1e-3), 1e3)
                d_a = sqrt_d * pi
                d_g = sqrt_d / pi
            st["q_a"], st["q_g"] = qa, qg
            st["eig_a"] = ea + d_a
            st["eig_g"] = eg + d_g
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
            s_l = st["s"]
            inv_a = (st["eig_a"] / max(float(st["eig_a"].mean()), 1e-12)) ** (-s_l)
            with np.errstate(all="ignore"):
                p_a = (qa * inv_a[None, :]) @ qa.T
            st["P_a"] = mx.array(p_a.astype(np.float32))
            if self.input_only:
                st["P_g"] = None
            else:
                inv_g = (st["eig_g"] / max(float(st["eig_g"].mean()), 1e-12)) ** (-s_l)
                with np.errstate(all="ignore"):
                    p_g = (qg * inv_g[None, :]) @ qg.T
                st["P_g"] = mx.array(p_g.astype(np.float32))

    # ---- preconditioning ----------------------------------------------------
    def precondition(self, model, grads, lr, step=None):
        """Returns direction tree mirroring ``grads`` (already Adam-grafted)."""
        self.step_count = step if step is not None else self.step_count + 1
        bc1 = 1.0 - self.b1 ** self.step_count
        bc2 = 1.0 - self.b2 ** self.step_count

        if self.step_count == 1 or (self.step_count - 1) % self.eig_freq == 0:
            self.refresh_eigensystems()

        flat = mlx.utils.tree_flatten(grads)
        gmap = dict(flat)
        # Adam moments for every parameter (grafting + fallback)
        adam_dirs = {}
        for path, g in flat:
            m = self.adam_m.get(path)
            v = self.adam_v.get(path)
            if m is None:
                m = mx.zeros_like(g)
                v = mx.zeros_like(g)
            m = self.b1 * m + (1 - self.b1) * g
            v = self.b2 * v + (1 - self.b2) * (g * g)
            self.adam_m[path] = m
            self.adam_v[path] = v
            adam_dirs[path] = (m / bc1) / (mx.sqrt(v / bc2) + self.adam_eps)

        out_map = dict(adam_dirs)
        svals = []
        for k in self.keys:
            st = self.state[k]
            if st["P_a"] is None:
                continue
            wp = param_path(k) + ("weight",)
            bp = param_path(k) + ("bias",)
            wkey = flat_path(wp)
            bkey = flat_path(bp)
            if wkey not in gmap or bkey not in gmap:
                continue
            m_w = self.adam_m[wkey] / bc1
            m_b = self.adam_m[bkey] / bc1
            grad_aug = mx.concatenate([m_w, m_b[:, None]], axis=1)  # (out, in+1)
            svals.append(st["s"])
            if st["P_g"] is None:
                precond = grad_aug @ st["P_a"]
            else:
                precond = st["P_g"] @ grad_aug @ st["P_a"]
            adam_aug = mx.concatenate([adam_dirs[wkey], adam_dirs[bkey][:, None]], axis=1)
            pn = mx.sqrt(mx.sum(precond * precond))
            an = mx.sqrt(mx.sum(adam_aug * adam_aug))
            valid = mx.all(mx.isfinite(precond)) & (pn > 1e-12)
            precond = mx.where(valid, precond * (an / mx.maximum(pn, 1e-12)), adam_aug)
            out_map[wkey] = precond[:, :-1]
            out_map[bkey] = precond[:, -1]

        self.last_stats = {"s_mean": float(np.mean(svals)) if svals else self.s,
                           "s_min": float(np.min(svals)) if svals else self.s,
                           "s_max": float(np.max(svals)) if svals else self.s}
        return mlx.utils.tree_unflatten([(path, out_map[path]) for path, _ in flat])

    # ---- capture orchestration ----------------------------------------------
    def process_step(self, cap, step):
        """Call each training step AFTER mx.eval of the training pass."""
        self.update_A(cap)
        if step % self.cov_freq == 0 or step == 1:
            self.update_G(cap)
