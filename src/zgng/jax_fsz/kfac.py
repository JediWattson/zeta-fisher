"""TPU-ready K-FAC Spectral-Zeta optimizer in pure JAX.

Faithful port of the validated ``src/zgng/mlx_fsz/kfac.py`` math:
- Scale-matched relative damping (``d_a = damping * mean(eig_A)``,
  ``d_g = damping * mean(eig_G)``, default ``0.05``) to prevent upper-layer
  over-damping under Adam grafting.
- Factorized spectral-zeta tempering (fixed ``s=0.5`` or per-layer adaptive
  ``s_l = clip(target_log_spread / sqrt(Var[log eig_G] + Var[log eig_A]))``).
- Adam grafting on tracked linear layers + 2D-only decoupled AdamW fallback for
  embeddings and norms.
- Shared ``q/k/v`` input covariance ``A`` and eigendecomposition per block.
- Precomputed ``P_a, P_g`` preconditioner matrices (2 GEMMs per step).
- Two eigendecomposition backends:
  - ``eig_device="cpu"`` (recommended on TPU v5e): parallel host-CPU
    ``scipy.linalg.eigh`` across ``ThreadPoolExecutor`` in fp64/fp32 — leverages
    a TPU VM's 112–224 vCPUs for exact fp64 eigh without touching TPU HBM.
  - ``eig_device="device"``: trace-normalized fp32 ``jnp.linalg.eigh`` on
    device (zero host transfer).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
import time
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
from scipy.linalg import eigh as scipy_eigh

from .model import PROJ_TO_A, ModelConfig, tracked_projs


@dataclass(frozen=True)
class KFACConfig:
    s: float = 0.5
    adaptive: bool = False
    target_log_spread: float = 1.5
    min_s: float = 0.35
    max_s: float = 1.0
    damping: float = 0.05
    damping_mode: str = "relative"
    ema_decay: float = 0.95
    eig_freq: int = 100
    cov_freq: int = 1
    betas: tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8
    weight_decay: float = 0.1
    max_out_dim: int = 4096
    input_only: bool = False
    eig_device: str = "device"
    eig_dtype: str = "float32"
    inv_mode: str = "auto"  # "auto" | "eigh" | "newton_schulz"
    polar_orth: bool = False
    polar_momentum: float = 0.95
    polar_rms_scale: float = 0.2
    cpu_workers: int = 0  # 0 = auto


class AdamWState(NamedTuple):
    step: jax.Array
    m: Any
    v: Any


class KFACState(NamedTuple):
    step: jax.Array
    a_count: jax.Array
    g_count: jax.Array
    adam_m: Any
    adam_v: Any
    a_ema: dict[str, jax.Array]
    g_ema: dict[str, jax.Array]
    p_a: dict[str, jax.Array]
    p_g: dict[str, jax.Array]


def init_adamw_state(params: Any) -> AdamWState:
    return AdamWState(
        step=jnp.asarray(0, dtype=jnp.int32),
        m=jax.tree.map(jnp.zeros_like, params),
        v=jax.tree.map(jnp.zeros_like, params),
    )


def apply_adamw_step(
    params: Any,
    grads: Any,
    state: AdamWState,
    lr: jax.Array,
    *,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.1,
) -> tuple[Any, AdamWState]:
    """Decoupled AdamW with bias correction and weight decay on ndim >= 2 only."""
    b1, b2 = betas
    step = state.step + 1
    step_f = step.astype(jnp.float32)
    bc1 = 1.0 - (b1 ** step_f)
    bc2 = 1.0 - (b2 ** step_f)

    m = jax.tree.map(lambda m_, g: b1 * m_ + (1.0 - b1) * g, state.m, grads)
    v = jax.tree.map(lambda v_, g: b2 * v_ + (1.0 - b2) * (g * g), state.v, grads)

    def _upd(p, m_, v_):
        d = (m_ / bc1) / (jnp.sqrt(v_ / bc2) + eps)
        if p.ndim >= 2 and weight_decay > 0.0:
            p = p * (1.0 - lr * weight_decay)
        return p - lr * d

    new_params = jax.tree.map(_upd, params, m, v)
    return new_params, AdamWState(step=step, m=m, v=v)


def _layer_dims(cfg: ModelConfig) -> tuple[dict[str, int], dict[str, int]]:
    a_dims = {"qkv": cfg.d_model, "o": cfg.d_model, "fc1": cfg.d_model, "fc2": cfg.d_ff}
    g_dims = {
        "q": cfg.d_model,
        "k": cfg.d_model,
        "v": cfg.d_model,
        "o": cfg.d_model,
        "fc1": cfg.d_ff,
        "fc2": cfg.d_model,
    }
    return a_dims, g_dims


def init_kfac_state(params: Any, model_cfg: ModelConfig, kfac_cfg: KFACConfig) -> KFACState:
    if kfac_cfg.damping_mode not in ("relative", "absolute"):
        raise ValueError(f"unknown damping_mode: {kfac_cfg.damping_mode}")
    if kfac_cfg.eig_device not in ("cpu", "device"):
        raise ValueError(f"unknown eig_device: {kfac_cfg.eig_device}")
    if kfac_cfg.eig_dtype not in ("float32", "float64"):
        raise ValueError(f"unknown eig_dtype: {kfac_cfg.eig_dtype}")
    if kfac_cfg.inv_mode not in ("auto", "eigh", "newton_schulz"):
        raise ValueError(f"unknown inv_mode: {kfac_cfg.inv_mode}")

    projs = tracked_projs(model_cfg, max_out_dim=kfac_cfg.max_out_dim)
    a_dims, g_dims = _layer_dims(model_cfg)

    a_ema: dict[str, jax.Array] = {}
    g_ema: dict[str, jax.Array] = {}
    p_a: dict[str, jax.Array] = {}
    p_g: dict[str, jax.Array] = {}

    for l in range(model_cfg.n_layers):
        seen_a: set[str] = set()
        for proj in projs:
            a_tag = PROJ_TO_A[proj]
            if a_tag not in seen_a:
                seen_a.add(a_tag)
                da = a_dims[a_tag]
                a_ema[f"b{l}.{a_tag}"] = jnp.zeros((da, da), dtype=jnp.float32)
            da = a_dims[a_tag]
            dg = g_dims[proj]
            g_ema[f"b{l}.{proj}"] = jnp.zeros((dg, dg), dtype=jnp.float32)
            p_a[f"b{l}.{proj}"] = jnp.eye(da, dtype=jnp.float32)
            p_g[f"b{l}.{proj}"] = jnp.eye(dg, dtype=jnp.float32)

    return KFACState(
        step=jnp.asarray(0, dtype=jnp.int32),
        a_count=jnp.asarray(0, dtype=jnp.int32),
        g_count=jnp.asarray(0, dtype=jnp.int32),
        adam_m=jax.tree.map(jnp.zeros_like, params),
        adam_v=jax.tree.map(jnp.zeros_like, params),
        a_ema=a_ema,
        g_ema=g_ema,
        p_a=p_a,
        p_g=p_g,
    )


def update_cov_ema(
    a_ema: dict[str, jax.Array],
    g_ema: dict[str, jax.Array],
    a_covs: dict[str, jax.Array],
    g_covs: dict[str, jax.Array],
    a_count: jax.Array,
    g_count: jax.Array,
    *,
    decay: float,
    input_only: bool = False,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array], jax.Array, jax.Array]:
    """Finite-guarded EMA update of A and G covariances (pure, jittable)."""
    def _ema_one(prev, cov):
        cand = decay * prev + (1.0 - decay) * cov
        ok = jnp.all(jnp.isfinite(cov))
        return jnp.where(ok, cand, prev)

    new_a = {k: _ema_one(a_ema[k], a_covs[k]) for k in a_ema}
    new_ac = a_count + 1
    if input_only:
        return new_a, g_ema, new_ac, g_count
    new_g = {k: _ema_one(g_ema[k], g_covs[k]) for k in g_ema}
    new_gc = g_count + 1
    return new_a, new_g, new_ac, new_gc


def should_refresh_eigs(
    step: int,
    a_count: int,
    last_eig_step: int | None,
    warmup_refreshed: bool,
    lr: float,
    cfg: KFACConfig,
) -> tuple[bool, bool]:
    """Return ``(do_refresh, new_warmup_refreshed)`` matching MLX schedule."""
    if lr == 0.0 or a_count <= 0:
        return False, warmup_refreshed
    need_bootstrap = (not warmup_refreshed) and (cfg.eig_freq > 25) and (a_count >= 20)
    do = (
        last_eig_step is None
        or need_bootstrap
        or (step - last_eig_step) >= cfg.eig_freq
    )
    return do, (True if need_bootstrap else warmup_refreshed)


def _zeta_var_np(log_lam: np.ndarray) -> float:
    mean_log = float(np.mean(log_lam))
    return float(np.mean((log_lam - mean_log) ** 2))


def _eigh_one_cpu(mat: np.ndarray, bc: float, dtype) -> tuple[np.ndarray, np.ndarray] | None:
    arr = np.asarray(mat, dtype=dtype) / bc
    if not np.isfinite(arr).all():
        return None
    arr = 0.5 * (arr + arr.T)
    # Trace-normalize before eigh so fp32 never underflows on tiny G eigenvalues.
    scale = float(np.mean(np.diag(arr)))
    if not math.isfinite(scale) or scale <= 1e-30:
        scale = 1.0
    normed = arr / scale
    with np.errstate(all="ignore"):
        eig, q = scipy_eigh(normed, check_finite=False)
    eig = np.maximum(eig.astype(np.float64) * scale, 0.0)
    return eig, q


def _refresh_cpu(
    a_ema_np: dict[str, np.ndarray],
    g_ema_np: dict[str, np.ndarray],
    a_count: int,
    g_count: int,
    model_cfg: ModelConfig,
    cfg: KFACConfig,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
    t0 = time.perf_counter()
    bc_a = 1.0 - cfg.ema_decay ** max(a_count, 1)
    bc_g = 1.0 - cfg.ema_decay ** max(g_count, 1)
    dtype = np.float32 if cfg.eig_dtype == "float32" else np.float64
    projs = tracked_projs(model_cfg, max_out_dim=cfg.max_out_dim)
    n_workers = cfg.cpu_workers or min(os.cpu_count() or 4, 32)

    # Parallelize all independent A and G eigendecompositions across host CPUs.
    eig_a_res: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
    eig_g_res: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs_a = {k: pool.submit(_eigh_one_cpu, v, bc_a, dtype) for k, v in a_ema_np.items()}
        futs_g = (
            {}
            if cfg.input_only
            else {k: pool.submit(_eigh_one_cpu, v, bc_g, dtype) for k, v in g_ema_np.items()}
        )
        for k, f in futs_a.items():
            eig_a_res[k] = f.result()
        for k, f in futs_g.items():
            eig_g_res[k] = f.result()

    sqrt_d = math.sqrt(cfg.damping)
    p_a_out: dict[str, np.ndarray] = {}
    p_g_out: dict[str, np.ndarray] = {}
    pa_cache: dict[tuple[str, float, float], np.ndarray] = {}
    svals: list[float] = []

    for l in range(model_cfg.n_layers):
        for proj in projs:
            key = f"b{l}.{proj}"
            akey = f"b{l}.{PROJ_TO_A[proj]}"
            ra = eig_a_res.get(akey)
            if ra is None:
                continue
            ea, qa = ra
            a_norm = max(float(ea.mean()), 1e-12)

            if cfg.input_only:
                d_a = cfg.damping * a_norm if cfg.damping_mode == "relative" else sqrt_d
                eig_a_d = ea + d_a
                if cfg.adaptive:
                    var_a = _zeta_var_np(np.log(np.maximum(eig_a_d, 1e-12)))
                    s_l = min(max(cfg.target_log_spread / math.sqrt(max(var_a, 1e-12)), cfg.min_s), cfg.max_s)
                else:
                    s_l = cfg.s
                svals.append(s_l)
                cache_k = (akey, s_l, float(d_a))
                if cache_k not in pa_cache:
                    inv_a = (eig_a_d / max(float(eig_a_d.mean()), 1e-12)) ** (-s_l)
                    with np.errstate(all="ignore"):
                        pa_cache[cache_k] = ((qa * inv_a[None, :]) @ qa.T).astype(np.float32)
                p_a_out[key] = pa_cache[cache_k]
                p_g_out[key] = np.eye(g_ema_np[key].shape[0], dtype=np.float32)
                continue

            rg = eig_g_res.get(key)
            if rg is None:
                continue
            eg, qg = rg
            g_norm = max(float(eg.mean()), 1e-12)

            if cfg.damping_mode == "relative":
                d_a = cfg.damping * a_norm
                d_g = cfg.damping * g_norm
            else:
                pi = min(max(math.sqrt(a_norm / g_norm), 1e-3), 1e3)
                d_a = sqrt_d * pi
                d_g = sqrt_d / pi

            eig_a_d = ea + d_a
            eig_g_d = eg + d_g
            if cfg.adaptive:
                var_g = _zeta_var_np(np.log(np.maximum(eig_g_d, 1e-12)))
                var_a = _zeta_var_np(np.log(np.maximum(eig_a_d, 1e-12)))
                std_log = math.sqrt(max(var_g + var_a, 1e-12))
                s_l = min(max(cfg.target_log_spread / std_log, cfg.min_s), cfg.max_s)
            else:
                s_l = cfg.s
            svals.append(s_l)

            cache_k = (akey, s_l, float(d_a))
            if cache_k not in pa_cache:
                inv_a = (eig_a_d / max(float(eig_a_d.mean()), 1e-12)) ** (-s_l)
                with np.errstate(all="ignore"):
                    pa_cache[cache_k] = ((qa * inv_a[None, :]) @ qa.T).astype(np.float32)
            p_a_out[key] = pa_cache[cache_k]

            inv_g = (eig_g_d / max(float(eig_g_d.mean()), 1e-12)) ** (-s_l)
            with np.errstate(all="ignore"):
                p_g_out[key] = ((qg * inv_g[None, :]) @ qg.T).astype(np.float32)

    stats = {
        "s_mean": float(np.mean(svals)) if svals else cfg.s,
        "s_min": float(np.min(svals)) if svals else cfg.s,
        "s_max": float(np.max(svals)) if svals else cfg.s,
        "refresh_sec": time.perf_counter() - t0,
    }
    return p_a_out, p_g_out, stats


def _eigh_one_device(mat: jax.Array, bc: jax.Array) -> tuple[jax.Array, jax.Array]:
    arr = mat.astype(jnp.float32) / bc
    arr = 0.5 * (arr + arr.T)
    scale = jnp.mean(jnp.diag(arr))
    safe_scale = jnp.where(jnp.isfinite(scale) & (scale > 1e-30), scale, 1.0)
    eig, q = jnp.linalg.eigh(arr / safe_scale)
    return jnp.maximum(eig * safe_scale, 0.0), q


@jax.jit
def _batched_eigh_device(mats: jax.Array, bcs: jax.Array) -> tuple[jax.Array, jax.Array]:
    return jax.vmap(_eigh_one_device)(mats, bcs)


@jax.jit
def _build_precond_device(eig: jax.Array, q: jax.Array, d: jax.Array, s: jax.Array) -> jax.Array:
    eig_d = eig + d
    inv = (eig_d / jnp.maximum(jnp.mean(eig_d), 1e-12)) ** (-s)
    return jnp.matmul(q * inv[None, :], q.T, precision=jax.lax.Precision.HIGH)


def _batched_eigh_sharded(
    items: list[tuple[str, jax.Array, float]],
    mesh: Mesh | None,
) -> dict[str, tuple[jax.Array, jax.Array]]:
    """Group square matrices by dimension and run sharded ``vmap(eigh)`` across all chips."""
    by_dim: dict[int, list[tuple[str, jax.Array, float]]] = {}
    for key, mat, bc in items:
        by_dim.setdefault(mat.shape[0], []).append((key, mat, bc))

    out: dict[str, tuple[jax.Array, jax.Array]] = {}
    n_dev = len(mesh.devices) if mesh is not None else 1
    sharding = NamedSharding(mesh, P("data", None, None)) if mesh is not None else None
    bc_sharding = NamedSharding(mesh, P("data")) if mesh is not None else None

    for dim, group in by_dim.items():
        n = len(group)
        pad = (-n) % n_dev
        mats = jnp.stack([m for _, m, _ in group], axis=0)
        bcs = jnp.asarray([bc for _, _, bc in group], dtype=jnp.float32)
        if pad > 0:
            eye_pad = jnp.broadcast_to(jnp.eye(dim, dtype=jnp.float32), (pad, dim, dim))
            mats = jnp.concatenate([mats, eye_pad], axis=0)
            bcs = jnp.concatenate([bcs, jnp.ones((pad,), dtype=jnp.float32)], axis=0)
        if sharding is not None:
            mats = jax.device_put(mats, sharding)
            bcs = jax.device_put(bcs, bc_sharding)
        eigs, qs = _batched_eigh_device(mats, bcs)
        del mats, bcs
        for i, (key, _, _) in enumerate(group):
            out[key] = (eigs[i], qs[i])
        del eigs, qs
    return out


def _ns_inv_sqrt_one_device(mat: jax.Array, bc: jax.Array, damping: jax.Array) -> jax.Array:
    """Unit-trace-normalized coupled Newton-Schulz M^{-1/2} for relative-damped SPD factors."""
    arr = mat.astype(jnp.float32) / bc
    arr = 0.5 * (arr + arr.T)
    scale = jnp.mean(jnp.diag(arr))
    safe_scale = jnp.where(jnp.isfinite(scale) & (scale > 1e-30), scale, 1.0)
    ident = jnp.eye(arr.shape[0], dtype=jnp.float32)
    m_unit = ((arr / safe_scale) + damping * ident) / (1.0 + damping)
    norm = jnp.maximum(jnp.linalg.norm(m_unit), 1e-12)
    y0 = m_unit / norm
    z0 = ident

    def _body(_, state):
        yy, zz = state
        tt = 0.5 * (3.0 * ident - jnp.matmul(zz, yy, precision=jax.lax.Precision.HIGH))
        return (
            jnp.matmul(yy, tt, precision=jax.lax.Precision.HIGH),
            jnp.matmul(tt, zz, precision=jax.lax.Precision.HIGH),
        )

    _, z = jax.lax.fori_loop(0, 14, _body, (y0, z0))
    out = z / jnp.sqrt(norm)
    ok = jnp.all(jnp.isfinite(out))
    return jnp.where(ok, out, ident)


@jax.jit
def _batched_ns_inv_sqrt_device(mats: jax.Array, bcs: jax.Array, damping: jax.Array) -> jax.Array:
    return jax.vmap(_ns_inv_sqrt_one_device, in_axes=(0, 0, None))(mats, bcs, damping)


def _batched_ns_sharded(
    items: list[tuple[str, jax.Array, float]],
    damping: float,
    mesh: Mesh | None,
) -> dict[str, jax.Array]:
    """Group square matrices by dimension and run sharded Newton-Schulz M^{-1/2} on TPU/GPU."""
    by_dim: dict[int, list[tuple[str, jax.Array, float]]] = {}
    for key, mat, bc in items:
        by_dim.setdefault(mat.shape[0], []).append((key, mat, bc))

    out: dict[str, jax.Array] = {}
    n_dev = len(mesh.devices) if mesh is not None else 1
    sharding = NamedSharding(mesh, P("data", None, None)) if mesh is not None else None
    bc_sharding = NamedSharding(mesh, P("data")) if mesh is not None else None
    d_arr = jnp.asarray(damping, dtype=jnp.float32)

    for dim, group in by_dim.items():
        n = len(group)
        pad = (-n) % n_dev
        mats = jnp.stack([m for _, m, _ in group], axis=0)
        bcs = jnp.asarray([bc for _, _, bc in group], dtype=jnp.float32)
        if pad > 0:
            eye_pad = jnp.broadcast_to(jnp.eye(dim, dtype=jnp.float32), (pad, dim, dim))
            mats = jnp.concatenate([mats, eye_pad], axis=0)
            bcs = jnp.concatenate([bcs, jnp.ones((pad,), dtype=jnp.float32)], axis=0)
        if sharding is not None:
            mats = jax.device_put(mats, sharding)
            bcs = jax.device_put(bcs, bc_sharding)
        ps = _batched_ns_inv_sqrt_device(mats, bcs, d_arr)
        del mats, bcs
        for i, (key, _, _) in enumerate(group):
            out[key] = ps[i]
        del ps
    return out


def refresh_preconditioners(
    a_ema: dict[str, jax.Array],
    g_ema: dict[str, jax.Array],
    a_count: int,
    g_count: int,
    model_cfg: ModelConfig,
    cfg: KFACConfig,
    *,
    mesh: Mesh | None = None,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array], dict[str, float]]:
    """Compute fresh ``(p_a, p_g, stats)`` on host CPU or sharded across TPU/GPU devices."""
    if cfg.eig_device == "cpu":
        a_np = {k: np.asarray(jax.device_get(v)) for k, v in a_ema.items()}
        g_np = {k: np.asarray(jax.device_get(v)) for k, v in g_ema.items()}
        pa_np, pg_np, stats = _refresh_cpu(a_np, g_np, a_count, g_count, model_cfg, cfg)
        p_a = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in pa_np.items()}
        p_g = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in pg_np.items()}
        return p_a, p_g, stats

    t0 = time.perf_counter()
    bc_a = float(1.0 - cfg.ema_decay ** max(a_count, 1))
    bc_g = float(1.0 - cfg.ema_decay ** max(g_count, 1))
    projs = tracked_projs(model_cfg, max_out_dim=cfg.max_out_dim)

    use_ns = (
        cfg.inv_mode in ("auto", "newton_schulz")
        and not cfg.adaptive
        and cfg.s == 0.5
        and cfg.damping_mode == "relative"
    )
    if use_ns:
        ns_items: list[tuple[str, jax.Array, float]] = [(f"A:{k}", v, bc_a) for k, v in a_ema.items()]
        if not cfg.input_only:
            ns_items.extend((f"G:{k}", v, bc_g) for k, v in g_ema.items())
        ns_all = _batched_ns_sharded(ns_items, cfg.damping, mesh)
        p_a: dict[str, jax.Array] = {}
        p_g: dict[str, jax.Array] = {}
        for l in range(model_cfg.n_layers):
            for proj in projs:
                key = f"b{l}.{proj}"
                akey = f"b{l}.{PROJ_TO_A[proj]}"
                p_a[key] = ns_all[f"A:{akey}"]
                if cfg.input_only:
                    p_g[key] = jnp.eye(g_ema[key].shape[0], dtype=jnp.float32)
                else:
                    p_g[key] = ns_all.pop(f"G:{key}")
            for a_name in set(PROJ_TO_A[p] for p in projs):
                ns_all.pop(f"A:b{l}.{a_name}", None)
        jax.block_until_ready((p_a, p_g))
        stats = {
            "s_mean": cfg.s,
            "s_min": cfg.s,
            "s_max": cfg.s,
            "refresh_sec": time.perf_counter() - t0,
        }
        return p_a, p_g, stats

    sqrt_d = math.sqrt(cfg.damping)

    # Batch and shard all A and G eigendecompositions by matrix dimension across devices.
    eig_items: list[tuple[str, jax.Array, float]] = [(f"A:{k}", v, bc_a) for k, v in a_ema.items()]
    if not cfg.input_only:
        eig_items.extend((f"G:{k}", v, bc_g) for k, v in g_ema.items())
    eig_all = _batched_eigh_sharded(eig_items, mesh)

    p_a: dict[str, jax.Array] = {}
    p_g: dict[str, jax.Array] = {}
    pa_cache: dict[tuple[str, float, float], jax.Array] = {}
    svals: list[float] = []
    for l in range(model_cfg.n_layers):
        for proj in projs:
            key = f"b{l}.{proj}"
            akey = f"b{l}.{PROJ_TO_A[proj]}"
            ea, qa = eig_all[f"A:{akey}"]
            a_norm = float(jnp.maximum(jnp.mean(ea), 1e-12))
            if cfg.input_only:
                d_a = cfg.damping * a_norm if cfg.damping_mode == "relative" else sqrt_d
                if cfg.adaptive:
                    la = jnp.log(jnp.maximum(ea + d_a, 1e-12))
                    var_a = float(jnp.mean((la - jnp.mean(la)) ** 2))
                    s_l = min(max(cfg.target_log_spread / math.sqrt(max(var_a, 1e-12)), cfg.min_s), cfg.max_s)
                else:
                    s_l = cfg.s
                cache_k = (akey, s_l, d_a)
                if cache_k not in pa_cache:
                    pa_cache[cache_k] = _build_precond_device(
                        ea, qa, jnp.asarray(d_a, jnp.float32), jnp.asarray(s_l, jnp.float32)
                    )
                p_a[key] = pa_cache[cache_k]
                p_g[key] = jnp.eye(g_ema[key].shape[0], dtype=jnp.float32)
                svals.append(s_l)
                continue

            eg, qg = eig_all.pop(f"G:{key}")
            g_norm = float(jnp.maximum(jnp.mean(eg), 1e-12))
            if cfg.damping_mode == "relative":
                d_a = cfg.damping * a_norm
                d_g = cfg.damping * g_norm
            else:
                pi = min(max(math.sqrt(a_norm / g_norm), 1e-3), 1e3)
                d_a = sqrt_d * pi
                d_g = sqrt_d / pi
            if cfg.adaptive:
                la = jnp.log(jnp.maximum(ea + d_a, 1e-12))
                lg = jnp.log(jnp.maximum(eg + d_g, 1e-12))
                var_a = float(jnp.mean((la - jnp.mean(la)) ** 2))
                var_g = float(jnp.mean((lg - jnp.mean(lg)) ** 2))
                s_l = min(max(cfg.target_log_spread / math.sqrt(max(var_a + var_g, 1e-12)), cfg.min_s), cfg.max_s)
            else:
                s_l = cfg.s
            cache_k = (akey, s_l, d_a)
            if cache_k not in pa_cache:
                pa_cache[cache_k] = _build_precond_device(
                    ea, qa, jnp.asarray(d_a, jnp.float32), jnp.asarray(s_l, jnp.float32)
                )
            p_a[key] = pa_cache[cache_k]
            p_g[key] = _build_precond_device(
                eg, qg, jnp.asarray(d_g, jnp.float32), jnp.asarray(s_l, jnp.float32)
            )
            del eg, qg
            svals.append(s_l)
        for a_name in set(PROJ_TO_A[p] for p in projs):
            eig_all.pop(f"A:b{l}.{a_name}", None)

    jax.block_until_ready((p_a, p_g))
    stats = {
        "s_mean": float(np.mean(svals)) if svals else cfg.s,
        "s_min": float(np.min(svals)) if svals else cfg.s,
        "s_max": float(np.max(svals)) if svals else cfg.s,
        "refresh_sec": time.perf_counter() - t0,
    }
    return p_a, p_g, stats


def _ns_polar5_jax(g: jax.Array) -> jax.Array:
    """5-step quintic Newton-Schulz polar orthogonalization (NS5(G) ≈ U V^T)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.astype(jnp.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (jnp.sqrt(jnp.sum(x * x)) + 1e-7)

    def _step(_, x_):
        aa = jnp.matmul(x_, x_.T, precision=jax.lax.Precision.HIGH)
        bb = b * aa + c * jnp.matmul(aa, aa, precision=jax.lax.Precision.HIGH)
        return a * x_ + jnp.matmul(bb, x_, precision=jax.lax.Precision.HIGH)

    x = jax.lax.fori_loop(0, 5, _step, x)
    return x.T if transposed else x


def apply_muon_step(
    params: dict[str, Any],
    grads: dict[str, Any],
    state: AdamWState,
    lr: jax.Array,
    model_cfg: ModelConfig,
    *,
    momentum: float = 0.95,
    rms_scale: float = 0.2,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.1,
    max_out_dim: int = 4096,
) -> tuple[dict[str, Any], AdamWState]:
    """Moonlight-scaled Muon on tracked block weights + 2D-WD AdamW fallback."""
    b1, b2 = betas
    step = state.step + 1
    step_f = step.astype(jnp.float32)
    bc1 = 1.0 - (b1 ** step_f)
    bc2 = 1.0 - (b2 ** step_f)
    projs = set(tracked_projs(model_cfg, max_out_dim=max_out_dim))

    def _update_leaf(p, d):
        if p.ndim >= 2 and weight_decay > 0.0:
            p = p * (1.0 - lr * weight_decay)
        return p - lr * d

    new_blocks, new_m_blocks, new_v_blocks = [], [], []
    for l, blk in enumerate(params["blocks"]):
        nb, nm, nv = {}, {}, {}
        for name, p in blk.items():
            g = grads["blocks"][l][name]
            m_prev = state.m["blocks"][l][name]
            v_prev = state.v["blocks"][l][name]
            if name in projs:
                m_new = momentum * m_prev + g
                u = g + momentum * m_new
                orth = _ns_polar5_jax(u)
                d = orth * (rms_scale * math.sqrt(max(p.shape[0], p.shape[1])))
                nm[name] = m_new
                nv[name] = v_prev
            else:
                m_new = b1 * m_prev + (1.0 - b1) * g
                v_new = b2 * v_prev + (1.0 - b2) * (g * g)
                d = (m_new / bc1) / (jnp.sqrt(v_new / bc2) + eps)
                nm[name] = m_new
                nv[name] = v_new
            nb[name] = _update_leaf(p, d)
        new_blocks.append(nb)
        new_m_blocks.append(nm)
        new_v_blocks.append(nv)

    new_params, new_m, new_v = {}, {}, {}
    for k, p in params.items():
        if k == "blocks":
            new_params[k], new_m[k], new_v[k] = new_blocks, new_m_blocks, new_v_blocks
        elif k in ("crt_fuse1", "crt_fuse2", "crt_gate"):
            g = grads[k]
            m_new = momentum * state.m[k] + g
            u = g + momentum * m_new
            d = _ns_polar5_jax(u) * (rms_scale * math.sqrt(max(p.shape[0], p.shape[1])))
            new_params[k] = _update_leaf(p, d)
            new_m[k] = m_new
            new_v[k] = state.v[k]
        else:
            g = grads[k]
            m_new = b1 * state.m[k] + (1.0 - b1) * g
            v_new = b2 * state.v[k] + (1.0 - b2) * (g * g)
            d = (m_new / bc1) / (jnp.sqrt(v_new / bc2) + eps)
            new_params[k] = _update_leaf(p, d)
            new_m[k] = m_new
            new_v[k] = v_new
    return new_params, AdamWState(step=step, m=new_m, v=new_v)


def apply_kfac_step(
    params: dict[str, Any],
    grads: dict[str, Any],
    state: KFACState,
    lr: jax.Array,
    model_cfg: ModelConfig,
    kfac_cfg: KFACConfig,
) -> tuple[dict[str, Any], KFACState]:
    """Pure jittable Adam-grafted or Polar-orthogonalized K-FAC update (2D-only WD)."""
    b1, b2 = kfac_cfg.betas
    step = state.step + 1
    step_f = step.astype(jnp.float32)
    bc1 = 1.0 - (b1 ** step_f)
    bc2 = 1.0 - (b2 ** step_f)
    projs = set(tracked_projs(model_cfg, max_out_dim=kfac_cfg.max_out_dim))

    def _update_leaf(p, d):
        if p.ndim >= 2 and kfac_cfg.weight_decay > 0.0:
            p = p * (1.0 - lr * kfac_cfg.weight_decay)
        return p - lr * d

    if kfac_cfg.polar_orth:
        mom = kfac_cfg.polar_momentum
        rms = kfac_cfg.polar_rms_scale
        new_blocks, new_m_blocks, new_v_blocks = [], [], []
        for l, blk in enumerate(params["blocks"]):
            nb, nm, nv = {}, {}, {}
            for name, p in blk.items():
                g = grads["blocks"][l][name]
                m_prev = state.adam_m["blocks"][l][name]
                v_prev = state.adam_v["blocks"][l][name]
                if name in projs:
                    key = f"b{l}.{name}"
                    m_new = mom * m_prev + g
                    u = g + mom * m_new
                    pa = state.p_a[key]
                    if kfac_cfg.input_only:
                        z = jnp.matmul(u, pa, precision=jax.lax.Precision.HIGH)
                    else:
                        pg = state.p_g[key]
                        z = jnp.matmul(
                            jnp.matmul(pg, u, precision=jax.lax.Precision.HIGH),
                            pa,
                            precision=jax.lax.Precision.HIGH,
                        )
                    orth = _ns_polar5_jax(z)
                    ok = jnp.all(jnp.isfinite(orth))
                    fallback = _ns_polar5_jax(u)
                    d = jnp.where(ok, orth, fallback) * (rms * math.sqrt(max(p.shape[0], p.shape[1])))
                    nm[name] = m_new
                    nv[name] = v_prev
                else:
                    m_new = b1 * m_prev + (1.0 - b1) * g
                    v_new = b2 * v_prev + (1.0 - b2) * (g * g)
                    d = (m_new / bc1) / (jnp.sqrt(v_new / bc2) + kfac_cfg.adam_eps)
                    nm[name] = m_new
                    nv[name] = v_new
                nb[name] = _update_leaf(p, d)
            new_blocks.append(nb)
            new_m_blocks.append(nm)
            new_v_blocks.append(nv)

        new_params, new_m, new_v = {}, {}, {}
        for k, p in params.items():
            if k == "blocks":
                new_params[k], new_m[k], new_v[k] = new_blocks, new_m_blocks, new_v_blocks
            elif k in ("crt_fuse1", "crt_fuse2", "crt_gate"):
                g = grads[k]
                m_new = mom * state.adam_m[k] + g
                u = g + mom * m_new
                d = _ns_polar5_jax(u) * (rms * math.sqrt(max(p.shape[0], p.shape[1])))
                new_params[k] = _update_leaf(p, d)
                new_m[k] = m_new
                new_v[k] = state.adam_v[k]
            else:
                g = grads[k]
                m_new = b1 * state.adam_m[k] + (1.0 - b1) * g
                v_new = b2 * state.adam_v[k] + (1.0 - b2) * (g * g)
                d = (m_new / bc1) / (jnp.sqrt(v_new / bc2) + kfac_cfg.adam_eps)
                new_params[k] = _update_leaf(p, d)
                new_m[k] = m_new
                new_v[k] = v_new
        return new_params, state._replace(step=step, adam_m=new_m, adam_v=new_v)

    adam_m = jax.tree.map(lambda m_, g: b1 * m_ + (1.0 - b1) * g, state.adam_m, grads)
    adam_v = jax.tree.map(lambda v_, g: b2 * v_ + (1.0 - b2) * (g * g), state.adam_v, grads)

    def _adam_dir(m_, v_):
        return (m_ / bc1) / (jnp.sqrt(v_ / bc2) + kfac_cfg.adam_eps)

    adam_dirs = jax.tree.map(_adam_dir, adam_m, adam_v)

    new_blocks = []
    for l, blk in enumerate(params["blocks"]):
        new_blk = {}
        for name, p in blk.items():
            d_adam = adam_dirs["blocks"][l][name]
            if name in projs:
                key = f"b{l}.{name}"
                m_hat = adam_m["blocks"][l][name] / bc1
                pa = state.p_a[key]
                if kfac_cfg.input_only:
                    pre = jnp.matmul(m_hat, pa, precision=jax.lax.Precision.HIGH)
                else:
                    pg = state.p_g[key]
                    pre = jnp.matmul(
                        jnp.matmul(pg, m_hat, precision=jax.lax.Precision.HIGH),
                        pa,
                        precision=jax.lax.Precision.HIGH,
                    )
                pn = jnp.sqrt(jnp.sum(pre * pre))
                an = jnp.sqrt(jnp.sum(d_adam * d_adam))
                valid = jnp.all(jnp.isfinite(pre)) & (pn > 1e-12)
                direction = jnp.where(valid, pre * (an / jnp.maximum(pn, 1e-12)), d_adam)
            else:
                direction = d_adam
            new_blk[name] = _update_leaf(p, direction)
        new_blocks.append(new_blk)

    new_params = {
        k: (new_blocks if k == "blocks" else _update_leaf(v, adam_dirs[k]))
        for k, v in params.items()
    }
    new_state = state._replace(step=step, adam_m=adam_m, adam_v=adam_v)
    return new_params, new_state
