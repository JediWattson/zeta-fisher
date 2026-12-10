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
    """Map transformer capture key -> path into model parameter tree."""
    if key == "head":
        return ("head",)
    parts = key.split(".")  # b{l}.attn.q / b{l}.mlp.fc1
    l = int(parts[0][1:])
    return ("blocks", l, parts[1], PROJ_NAMES[parts[2]])


def model_param_path(model, key):
    """Map a capture key using a model-provided override when available."""
    if hasattr(model, "linear_path"):
        return model.linear_path(key)
    return param_path(key)


def flat_path(path):
    return ".".join(str(p) for p in path)


def _input_covariance(x):
    """Bias-augmented input covariance via a single PSD Gram matmul."""
    flat = x.reshape(-1, x.shape[-1])
    augmented = mx.concatenate(
        [flat, mx.ones((flat.shape[0], 1), dtype=flat.dtype)], axis=1)
    return (augmented.T @ augmented) / flat.shape[0]


def _ns_inv_sqrt(mat, iters=12):
    """Coupled Newton-Schulz inverse square root for unit-trace SPD matrices."""
    norm = mx.maximum(mx.sqrt(mx.sum(mat * mat)), 1e-12)
    y = mat / norm
    ident = mx.eye(mat.shape[0], dtype=mat.dtype)
    z = ident
    for _ in range(iters):
        t = 0.5 * (3.0 * ident - z @ y)
        y = y @ t
        z = t @ z
    return z / mx.sqrt(norm)


def _ns_polar5(g):
    """5-step quintic Newton-Schulz polar orthogonalization (NS5(G) ≈ U V^T)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.astype(mx.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (mx.sqrt(mx.sum(x * x)) + 1e-7)
    for _ in range(5):
        aa = x @ x.T
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x
    if transposed:
        x = x.T
    return x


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
                 adam_eps=1e-8, max_out_dim=4096, input_only=False,
                 cov_device="cpu", eig_dtype="float64", inv_mode="auto",
                 polar_orth=False, polar_momentum=0.95, polar_rms_scale=0.2):
        if damping_mode not in ("relative", "absolute"):
            raise ValueError(f"unknown damping_mode: {damping_mode}")
        if cov_device not in ("cpu", "gpu"):
            raise ValueError(f"unknown cov_device: {cov_device}")
        if inv_mode not in ("auto", "eigh", "fast"):
            raise ValueError(f"unknown inv_mode: {inv_mode}")
        # Skip linears whose Kronecker factor dimension exceeds max_out_dim
        # (e.g. a 16k-vocab LM head with 16000^2 G). Both in_dim and out_dim
        # are checked so fc1/fc2 stay symmetric if d_ff ever exceeds max_out_dim.
        self.keys = []
        self.skipped_keys = []
        self.out_dims = {}
        self._param_keys = []
        for k in model.linear_keys():
            path = model_param_path(model, k)
            node = model
            for p in path:
                node = node[p] if isinstance(node, (list, tuple)) else getattr(node, p)
            out_dim, in_dim = node.weight.shape
            max_factor_dim = in_dim if input_only else max(out_dim, in_dim)
            if out_dim <= max_out_dim and max_factor_dim <= max_out_dim:
                self.keys.append(k)
                self.out_dims[k] = out_dim
                self._param_keys.append((
                    k,
                    flat_path(path + ("weight",)),
                    flat_path(path + ("bias",)),
                ))
            else:
                self.skipped_keys.append(k)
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
        self.cov_device = cov_device
        self.inv_mode = inv_mode
        self.polar_orth = bool(polar_orth)
        self.polar_momentum = float(polar_momentum)
        self.polar_rms_scale = float(polar_rms_scale)
        self.polar_buf = {}
        self._tracked_wkeys = {wkey: k for k, wkey, _ in self._param_keys}
        if eig_dtype not in ("float32", "float64"):
            raise ValueError(f"unknown eig_dtype: {eig_dtype}")
        self.eig_dtype = np.float32 if eig_dtype == "float32" else np.float64
        self.step_count = 0
        self.a_count = 0
        self.g_count = 0
        self._last_eig_step = None
        self._warmup_refreshed = False
        self.state = {k: {"A": None, "G": None, "q_a": None, "q_g": None,
                          "eig_a": None, "eig_g": None, "P_a": None, "P_g": None,
                          "s": s}
                      for k in self.keys}
        self.adam_m = {}
        self.adam_v = {}
        self.last_stats = {}

    # ---- covariance capture -------------------------------------------------
    def should_update_cov(self, step):
        return step % self.cov_freq == 0 or step == 1

    def needs_refresh(self, lr, step):
        if lr == 0.0:
            return False
        need_bootstrap = (not self._warmup_refreshed
                          and self.eig_freq > 25
                          and self.a_count >= 20)
        return (self._last_eig_step is None
                or need_bootstrap
                or (step - self._last_eig_step) >= self.eig_freq)

    def update_A(self, cap, lazy=False):
        self.a_count += 1
        # q/k/v projections of the same attention block receive the identical
        # input tensor, so compute one covariance and share one EMA buffer
        # reference across the group.
        unique = {}
        groups = {}
        for k in self.keys:
            x = cap[k + ".in"]
            canon = unique.setdefault(id(x), (k, x))[0]
            groups.setdefault(canon, []).append(k)
        if self.cov_device == "gpu":
            to_eval = []
            for canon, x in unique.values():
                cov_mx = _input_covariance(x)
                prev = self.state[canon]["A"]
                cand = ((1.0 - self.decay) * cov_mx if prev is None
                        else self.decay * prev + (1.0 - self.decay) * cov_mx)
                if lazy:
                    updated = cand
                else:
                    ok = mx.all(mx.isfinite(cov_mx))
                    updated = (mx.where(ok, cand, prev) if prev is not None
                               else mx.where(ok, cand, mx.zeros_like(cand)))
                for k in groups[canon]:
                    self.state[k]["A"] = updated
                to_eval.append(updated)
            if to_eval and not lazy:
                mx.eval(*to_eval)
            return to_eval
        with _cpu_covariance_device():
            canon_covs = {canon: _input_covariance(x) for canon, x in unique.values()}
            mx.eval(*canon_covs.values())
        with np.errstate(all="ignore"):
            for canon, cov_mx in canon_covs.items():
                cov = np.asarray(cov_mx, dtype=np.float32)
                if not np.isfinite(cov).all():
                    continue
                prev = self.state[canon]["A"]
                updated = ((1.0 - self.decay) * cov if prev is None
                           else self.decay * prev + (1.0 - self.decay) * cov)
                for k in groups[canon]:
                    self.state[k]["A"] = updated
        return []

    def update_G(self, cap, lazy=False):
        """EMA-update G from exact cotangents captured in the training backward."""
        if self.input_only:
            return []
        self.g_count += 1
        if self.cov_device == "gpu":
            to_eval = []
            for k in self.keys:
                cov_mx = _output_cotangent_covariance(cap[k + ".grad"])
                prev = self.state[k]["G"]
                cand = ((1.0 - self.decay) * cov_mx if prev is None
                        else self.decay * prev + (1.0 - self.decay) * cov_mx)
                if lazy:
                    updated = cand
                else:
                    ok = mx.all(mx.isfinite(cov_mx))
                    updated = (mx.where(ok, cand, prev) if prev is not None
                               else mx.where(ok, cand, mx.zeros_like(cand)))
                self.state[k]["G"] = updated
                to_eval.append(updated)
            if to_eval and not lazy:
                mx.eval(*to_eval)
            return to_eval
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
        return []

    # ---- eigensystem / inverse refresh --------------------------------------
    def _use_fast_refresh(self):
        if self.adaptive or self.s not in (0.5, 1.0):
            return False
        if self.inv_mode == "fast":
            return True
        return self.inv_mode == "auto" and self.cov_device == "gpu"

    def _refresh_fast(self):
        """Fast preconditioner refresh via Cholesky (s=1) or Newton-Schulz (s=0.5)."""
        bc_a = 1.0 - self.decay ** max(self.a_count, 1)
        bc_g = 1.0 - self.decay ** max(self.g_count, 1)
        sqrt_d = math.sqrt(self.damping)
        pa_cache = {}
        pending_pa = {}
        pending_pg = {}
        eval_list = []

        def inv_unit(mat_tilde):
            if self.s == 1.0:
                with mx.stream(mx.cpu):
                    return mx.linalg.cholesky_inv(mx.linalg.cholesky(mat_tilde))
            return _ns_inv_sqrt(mat_tilde, iters=12)

        for k in self.keys:
            st = self.state[k]
            if st["A"] is None or (st["G"] is None and not self.input_only):
                continue
            a_raw = st["A"] if isinstance(st["A"], mx.array) else mx.array(st["A"])
            a_hat = 0.5 * (a_raw + a_raw.T) / bc_a
            da_dim = a_hat.shape[0]
            a_norm = mx.maximum(mx.trace(a_hat) / da_dim, 1e-12)

            if self.input_only:
                g_hat = None
                dg_dim = self.out_dims[k]
                g_norm = mx.array(1.0, dtype=a_hat.dtype)
            else:
                g_raw = st["G"] if isinstance(st["G"], mx.array) else mx.array(st["G"])
                g_hat = 0.5 * (g_raw + g_raw.T) / bc_g
                dg_dim = g_hat.shape[0]
                g_norm = mx.maximum(mx.trace(g_hat) / dg_dim, 1e-12)

            if self.damping_mode == "relative":
                d_a = self.damping * a_norm
                d_g = self.damping * g_norm
                cache_key = (id(st["A"]), self.s)
            else:
                pi = mx.clip(mx.sqrt(a_norm / g_norm), 1e-3, 1e3)
                d_a = sqrt_d * pi
                d_g = sqrt_d / pi
                cache_key = None

            if cache_key is not None and cache_key in pa_cache:
                pa = pa_cache[cache_key]
            else:
                ma = a_hat + d_a * mx.eye(da_dim, dtype=a_hat.dtype)
                mu_a = mx.maximum(mx.trace(ma) / da_dim, 1e-12)
                pa = inv_unit(ma / mu_a)
                if cache_key is not None:
                    pa_cache[cache_key] = pa
                eval_list.append(pa)
            pending_pa[k] = pa

            if self.input_only:
                pending_pg[k] = None
            else:
                mg = g_hat + d_g * mx.eye(dg_dim, dtype=g_hat.dtype)
                mu_g = mx.maximum(mx.trace(mg) / dg_dim, 1e-12)
                pg = inv_unit(mg / mu_g)
                pending_pg[k] = pg
                eval_list.append(pg)

        if eval_list:
            mx.eval(*eval_list)
            if not all(bool(mx.all(mx.isfinite(arr))) for arr in eval_list):
                self._refresh_eigh()
                return

        for k in pending_pa:
            self.state[k]["P_a"] = pending_pa[k]
            self.state[k]["P_g"] = pending_pg[k]
            self.state[k]["s"] = self.s

    def refresh_eigensystems(self):
        if self._use_fast_refresh():
            self._refresh_fast()
            return
        self._refresh_eigh()

    def _refresh_eigh(self):
        bc_a = 1.0 - self.decay ** max(self.a_count, 1)
        bc_g = 1.0 - self.decay ** max(self.g_count, 1)
        sqrt_d = math.sqrt(self.damping)
        # Shared attention q/k/v inputs point to the identical st["A"] object;
        # key caches by live object identity (collision-free, zero-copy).
        eig_a_cache = {}
        p_a_cache = {}
        for k in self.keys:
            st = self.state[k]
            if st["A"] is None or (st["G"] is None and not self.input_only):
                continue
            a_id = id(st["A"])
            if a_id not in eig_a_cache:
                a_hat = np.asarray(st["A"], dtype=self.eig_dtype) / bc_a
                if not np.isfinite(a_hat).all():
                    continue
                a_hat = 0.5 * (a_hat + a_hat.T)
                with np.errstate(all="ignore"):
                    eig_a_cache[a_id] = np.linalg.eigh(a_hat)
            ea, qa = eig_a_cache[a_id]
            if self.input_only:
                eg = np.ones(self.out_dims[k], dtype=np.float64)
                qg = np.eye(self.out_dims[k], dtype=np.float64)
            else:
                g_hat = np.asarray(st["G"], dtype=self.eig_dtype) / bc_g
                if not np.isfinite(g_hat).all():
                    continue
                g_hat = 0.5 * (g_hat + g_hat.T)
                with np.errstate(all="ignore"):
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
            pa_key = (a_id, s_l, float(d_a))
            if pa_key not in p_a_cache:
                inv_a = (st["eig_a"] / max(float(st["eig_a"].mean()), 1e-12)) ** (-s_l)
                with np.errstate(all="ignore"):
                    p_a = (qa * inv_a[None, :]) @ qa.T
                p_a_cache[pa_key] = mx.array(p_a.astype(np.float32))
            st["P_a"] = p_a_cache[pa_key]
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

        if lr != 0.0:
            need_bootstrap = (not self._warmup_refreshed
                              and self.eig_freq > 25
                              and self.a_count >= 20)
            if (self._last_eig_step is None
                    or need_bootstrap
                    or (self.step_count - self._last_eig_step) >= self.eig_freq):
                if need_bootstrap:
                    self._warmup_refreshed = True
                self._last_eig_step = self.step_count
                self.refresh_eigensystems()

        flat = mlx.utils.tree_flatten(grads)
        gmap = dict(flat)
        if self.polar_orth:
            out_map = {}
            svals = []
            mom = self.polar_momentum
            for path, g in flat:
                k = self._tracked_wkeys.get(path)
                if k is not None:
                    buf = self.polar_buf.get(path)
                    buf = g if buf is None else mom * buf + g
                    self.polar_buf[path] = buf
                    u = g + mom * buf
                    st = self.state[k]
                    if st["P_a"] is not None:
                        pa_w = st["P_a"][:-1, :-1]
                        z = (u @ pa_w) if st["P_g"] is None else (st["P_g"] @ u @ pa_w)
                        svals.append(st["s"])
                    else:
                        z = u
                    orth = _ns_polar5(z)
                    scale = self.polar_rms_scale * (max(g.shape[0], g.shape[1]) ** 0.5)
                    out_map[path] = orth * scale
                else:
                    m = self.adam_m.get(path)
                    v = self.adam_v.get(path)
                    if m is None:
                        m = mx.zeros_like(g)
                        v = mx.zeros_like(g)
                    m = self.b1 * m + (1 - self.b1) * g
                    v = self.b2 * v + (1 - self.b2) * (g * g)
                    self.adam_m[path] = m
                    self.adam_v[path] = v
                    out_map[path] = (m / bc1) / (mx.sqrt(v / bc2) + self.adam_eps)
            self.last_stats = {"s_mean": float(np.mean(svals)) if svals else self.s,
                               "s_min": float(np.min(svals)) if svals else self.s,
                               "s_max": float(np.max(svals)) if svals else self.s}
            return mlx.utils.tree_unflatten([(path, out_map[path]) for path, _ in flat])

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
        for k, wkey, bkey in self._param_keys:
            st = self.state[k]
            if st["P_a"] is None:
                continue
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
    def process_step(self, cap, step, lazy=False):
        """Call each training step; ``lazy=True`` defers GPU eval for fusion."""
        if self.should_update_cov(step):
            cov_a = self.update_A(cap, lazy=lazy)
            cov_g = self.update_G(cap, lazy=lazy)
            return cov_a + cov_g
        return []
