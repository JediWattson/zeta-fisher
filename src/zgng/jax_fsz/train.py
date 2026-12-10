"""Multi-chip JAX/TPU LLM pretraining with K-FAC Spectral-Zeta or AdamW.

Uses modern JAX GSPMD (``Mesh`` + ``NamedSharding``) so the exact same loop
runs transparently on 1 CPU locally, 4 chips (``v5litepod-4``), or 8 chips
(``v5litepod-8``):
- Data batches are sharded along the batch dimension across all devices.
- Model master weights and optimizer states are replicated in fp32.
- Forward/backward runs in ``bfloat16`` (configurable).
- Under gradient accumulation, K-FAC covariances ``A, G`` are captured on 1
  microbatch per optimizer step (controlled by ``--cov_freq``), keeping
  covariance overhead small even at ``d_ff=3072``.
- Eigendecomposition refreshes run in parallel on the host VM's CPUs
  (``--eig_device cpu``, default) or on-device in trace-normalized fp32
  (``--eig_device device``).
- Pure-NumPy checkpointing (``ckpt_step_*.npz`` + ``latest.json``) with
  optional ``--gcs_dir gs://...`` sync for Spot TPU preemption resilience.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import functools
import json
import math
import os
import subprocess
import time
from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from .data import TokenMemmap
from .kfac import (
    AdamWState,
    KFACConfig,
    KFACState,
    apply_adamw_step,
    apply_kfac_step,
    apply_muon_step,
    init_adamw_state,
    init_kfac_state,
    refresh_preconditioners,
    should_refresh_eigs,
    update_cov_ema,
)
from .model import (
    PRESETS,
    ModelConfig,
    count_params,
    cross_entropy_loss,
    forward,
    generate,
    init_params,
    make_dummy_g,
    masked_diffusion_loss,
    sample_dllm_jax,
)


def _sample_stratified_t(batch_size: int, rng: np.random.Generator, t_min: float = 0.01, t_max: float = 1.0) -> np.ndarray:
    u = (np.arange(batch_size, dtype=np.float64) + rng.random(batch_size)) / batch_size
    rng.shuffle(u)
    return (t_min + (t_max - t_min) * u).astype(np.float32)


def _corrupt_dllm_train(
    x0: np.ndarray, rng: np.random.Generator, mask_id: int, t_min: float = 0.01, t_max: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = _sample_stratified_t(x0.shape[0], rng, t_min=t_min, t_max=t_max)
    mask = rng.random(x0.shape) < t[:, None]
    xt = np.where(mask, mask_id, x0).astype(np.int32)
    return xt, t, mask.astype(np.float32)


def _corrupt_dllm_fixed_count(
    x0: np.ndarray, rng: np.random.Generator, mask_id: int, t_min: float = 0.01, t_max: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    B, T = x0.shape
    t = _sample_stratified_t(B, rng, t_min=t_min, t_max=t_max)
    xt = x0.astype(np.int32).copy()
    mask = np.zeros((B, T), dtype=np.float32)
    t_eff = np.empty(B, dtype=np.float32)
    for b in range(B):
        k = int(np.clip(round(float(t[b]) * T), 1, T))
        idx = rng.choice(T, size=k, replace=False)
        mask[b, idx] = 1.0
        xt[b, idx] = mask_id
        t_eff[b] = k / float(T)
    return xt, t_eff, mask


def cosine_lr(step: int, *, base_lr: float, warmup: int, total_steps: int, min_lr_ratio: float = 0.1) -> float:
    if warmup > 0 and step < warmup:
        return base_lr * (step / warmup)
    if total_steps <= warmup:
        return base_lr
    progress = min(max((step - warmup) / (total_steps - warmup), 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def clip_grads_global_norm(grads: Any, max_norm: float) -> tuple[Any, jax.Array]:
    sq_sum = sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree.leaves(grads))
    norm = jnp.sqrt(sq_sum)
    scale = jnp.minimum(1.0, max_norm / (norm + 1e-6))
    return jax.tree.map(lambda g: g * scale.astype(g.dtype), grads), norm


def _flatten_tree_np(tree: Any, prefix: str = "") -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            out.update(_flatten_tree_np(v, f"{prefix}{k}."))
    elif isinstance(tree, list):
        for i, v in enumerate(tree):
            out.update(_flatten_tree_np(v, f"{prefix}{i}."))
    elif isinstance(tree, tuple) and hasattr(tree, "_fields"):
        for f in tree._fields:
            out.update(_flatten_tree_np(getattr(tree, f), f"{prefix}{f}."))
    else:
        out[prefix.rstrip(".")] = np.asarray(jax.device_get(tree))
    return out


def _unflatten_like(
    template: Any,
    flat: dict[str, np.ndarray],
    prefix: str = "",
    sharding: NamedSharding | None = None,
) -> Any:
    if isinstance(template, dict):
        return {k: _unflatten_like(v, flat, f"{prefix}{k}.", sharding) for k, v in template.items()}
    if isinstance(template, list):
        return [_unflatten_like(v, flat, f"{prefix}{i}.", sharding) for i, v in enumerate(template)]
    if isinstance(template, tuple) and hasattr(template, "_fields"):
        vals = [
            _unflatten_like(getattr(template, f), flat, f"{prefix}{f}.", sharding) for f in template._fields
        ]
        return type(template)(*vals)
    arr = np.asarray(flat[prefix.rstrip(".")], dtype=np.dtype(template.dtype))
    if sharding is not None:
        return jax.device_put(arr, sharding)
    return jnp.asarray(arr)


def save_checkpoint(
    out_dir: str,
    step: int,
    params: Any,
    opt_state: Any,
    meta: dict[str, Any],
    *,
    gcs_dir: str | None = None,
    keep_last: int = 2,
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, f"ckpt_step_{step:07d}.npz")
    arrays = _flatten_tree_np({"params": params, "opt_state": opt_state})
    np.savez(ckpt_path, **arrays)
    meta_out = dict(meta, step=step, ckpt_file=os.path.basename(ckpt_path))
    latest_path = os.path.join(out_dir, "latest.json")
    with open(latest_path, "w") as f:
        json.dump(meta_out, f, indent=2)
    if gcs_dir:
        dest = gcs_dir.rstrip("/")
        # Upload checkpoint first, then latest.json pointer so preemption mid-copy never corrupts latest.json
        cp_ckpt = subprocess.run(["gsutil", "-q", "cp", ckpt_path, f"{dest}/"], check=False)
        if cp_ckpt.returncode == 0:
            subprocess.run(["gsutil", "-q", "cp", latest_path, f"{dest}/"], check=False)
            if keep_last > 0:
                ls_res = subprocess.run(
                    ["gsutil", "ls", f"{dest}/ckpt_step_*.npz"],
                    capture_output=True, text=True, check=False,
                )
                if ls_res.returncode == 0:
                    remote_ckpts = sorted(line.strip() for line in ls_res.stdout.splitlines() if line.strip())
                    for old_uri in remote_ckpts[:-keep_last]:
                        subprocess.run(["gsutil", "-q", "rm", old_uri], check=False)
    if keep_last > 0:
        existing = sorted(
            fn for fn in os.listdir(out_dir) if fn.startswith("ckpt_step_") and fn.endswith(".npz")
        )
        for old in existing[:-keep_last]:
            try:
                os.remove(os.path.join(out_dir, old))
            except OSError:
                pass
    return ckpt_path


def load_checkpoint(
    out_dir: str,
    params_template: Any,
    opt_template: Any,
    *,
    sharding: NamedSharding | None = None,
) -> tuple[int, Any, Any, dict[str, Any]] | None:
    latest_path = os.path.join(out_dir, "latest.json")
    if not os.path.exists(latest_path):
        return None
    with open(latest_path) as f:
        meta = json.load(f)
    ckpt_path = os.path.join(out_dir, meta["ckpt_file"])
    with np.load(ckpt_path) as data:
        flat = {k: data[k] for k in data.files}
    restored = _unflatten_like(
        {"params": params_template, "opt_state": opt_template}, flat, sharding=sharding
    )
    del flat
    return int(meta["step"]), restored["params"], restored["opt_state"], meta


def train(
    model_cfg: ModelConfig,
    *,
    train_data: TokenMemmap,
    val_data: TokenMemmap | None = None,
    optimizer: str = "kfac_s050",
    steps: int = 1000,
    batch_size: int = 32,
    grad_accum: int = 1,
    seq_len: int = 512,
    lr: float = 1e-3,
    warmup: int = 200,
    weight_decay: float = 0.1,
    clip_norm: float = 1.0,
    seed: int = 0,
    kfac_cfg: KFACConfig | None = None,
    out_dir: str = "results/jax_fsz_run",
    gcs_dir: str | None = None,
    resume: bool = False,
    log_every: int = 20,
    eval_every: int = 250,
    eval_batches: int = 16,
    ckpt_every: int = 500,
    remat: bool = True,
    sample_prompt: str | None = "Once upon a time",
) -> dict[str, Any]:
    devices = jax.devices()
    n_dev = len(devices)
    if batch_size % n_dev != 0:
        raise ValueError(f"batch_size ({batch_size}) must be divisible by n_devices ({n_dev})")

    mesh = Mesh(np.array(devices), ("data",))
    replicated = NamedSharding(mesh, P())
    data_sharding = NamedSharding(mesh, P("data", None))
    t_sharding = NamedSharding(mesh, P("data"))
    is_dllm = model_cfg.is_dllm
    clean_v = model_cfg.effective_clean_vocab
    mask_id = model_cfg.mask_token_id

    use_kfac = optimizer not in ("adamw", "muon")
    if kfac_cfg is None:
        kfac_cfg = KFACConfig(
            s=1.0 if optimizer in ("kfac_s100", "input_white_s100") else 0.5,
            adaptive=(optimizer == "kfac_adaptive"),
            input_only=(optimizer == "input_white_s100"),
            polar_orth=(optimizer == "kfac_polar_s050"),
            weight_decay=weight_decay,
        )

    key = jax.random.PRNGKey(seed)
    start_step = 0
    last_eig_step: int | None = None
    warmup_refreshed = False

    def _init_all(k):
        p = init_params(model_cfg, k)
        o: KFACState | AdamWState = (
            init_kfac_state(p, model_cfg, kfac_cfg) if use_kfac else init_adamw_state(p)
        )
        return p, o

    loaded = None
    if resume and os.path.exists(os.path.join(out_dir, "latest.json")):
        p_tmpl, o_tmpl = jax.eval_shape(_init_all, key)
        loaded = load_checkpoint(out_dir, p_tmpl, o_tmpl, sharding=replicated)
    if loaded is not None:
        start_step, params, opt_state, meta = loaded
        last_eig_step = meta.get("last_eig_step")
        warmup_refreshed = bool(meta.get("warmup_refreshed", False))
        del loaded
        print(f"Resumed from step {start_step}", flush=True)
    else:
        params, opt_state = _init_all(key)
        params = jax.device_put(params, replicated)
        opt_state = jax.device_put(opt_state, replicated)

    n_params = count_params(params)
    tokens_per_step = batch_size * grad_accum * seq_len
    print(
        f"JAX devices={n_dev} ({devices[0].platform}) | params={n_params/1e6:.2f}M | "
        f"obj={'dllm' if is_dllm else 'causal'} | opt={optimizer} | "
        f"batch={batch_size}x{grad_accum}x{seq_len} ({tokens_per_step:,} tok/step) | remat={remat}",
        flush=True,
    )

    if is_dllm:
        def _loss_no_cov(p, x0, xt, t, mask):
            logits, _ = forward(p, xt, model_cfg, timesteps=t, dummy_g=None, capture_a=False, remat=remat)
            return masked_diffusion_loss(logits, x0, t, mask, clean_v)

        def _loss_with_cov(p, dg, x0, xt, t, mask):
            logits, a_covs = forward(p, xt, model_cfg, timesteps=t, dummy_g=dg, capture_a=True, remat=remat)
            return masked_diffusion_loss(logits, x0, t, mask, clean_v), a_covs

        @jax.jit
        def microbatch_no_cov_dllm(p, x0, xt, t, mask):
            return jax.value_and_grad(_loss_no_cov)(p, x0, xt, t, mask)

        @functools.partial(jax.jit, donate_argnums=(1, 2, 3, 4))
        def microbatch_with_cov_dllm(p, a_ema, g_ema, a_count, g_count, x0, xt, t, mask):
            dg = make_dummy_g(model_cfg, max_out_dim=kfac_cfg.max_out_dim)
            (loss, a_covs), (grads, g_covs) = jax.value_and_grad(
                _loss_with_cov, argnums=(0, 1), has_aux=True
            )(p, dg, x0, xt, t, mask)
            new_a, new_g, new_ac, new_gc = update_cov_ema(
                a_ema, g_ema, a_covs, g_covs, a_count, g_count,
                decay=kfac_cfg.ema_decay, input_only=kfac_cfg.input_only,
            )
            return loss, grads, new_a, new_g, new_ac, new_gc

        @jax.jit
        def eval_step_dllm(p, x0, xt, t, mask):
            logits, _ = forward(p, xt, model_cfg, timesteps=t, dummy_g=None, capture_a=False, remat=False)
            return masked_diffusion_loss(logits, x0, t, mask, clean_v)

        fixed_val_dllm = None
        if val_data is not None:
            val_rng = np.random.default_rng(12345)
            fixed_val_dllm = []
            for xb_np, _yb_np in val_data.eval_batches(batch_size, seq_len, max_batches=eval_batches):
                xt_np, t_np, m_np = _corrupt_dllm_fixed_count(xb_np, val_rng, mask_id)
                fixed_val_dllm.append((xb_np, xt_np, t_np, m_np))
    else:
        def _loss_no_cov(p, x, y):
            logits, _ = forward(p, x, model_cfg, dummy_g=None, capture_a=False, remat=remat)
            return cross_entropy_loss(logits, y)

        def _loss_with_cov(p, dg, x, y):
            logits, a_covs = forward(p, x, model_cfg, dummy_g=dg, capture_a=True, remat=remat)
            return cross_entropy_loss(logits, y), a_covs

        @jax.jit
        def microbatch_no_cov(p, x, y):
            return jax.value_and_grad(_loss_no_cov)(p, x, y)

        @functools.partial(jax.jit, donate_argnums=(1, 2, 3, 4))
        def microbatch_with_cov_and_ema(p, a_ema, g_ema, a_count, g_count, x, y):
            dg = make_dummy_g(model_cfg, max_out_dim=kfac_cfg.max_out_dim)
            (loss, a_covs), (grads, g_covs) = jax.value_and_grad(
                _loss_with_cov, argnums=(0, 1), has_aux=True
            )(p, dg, x, y)
            new_a, new_g, new_ac, new_gc = update_cov_ema(
                a_ema, g_ema, a_covs, g_covs, a_count, g_count,
                decay=kfac_cfg.ema_decay, input_only=kfac_cfg.input_only,
            )
            return loss, grads, new_a, new_g, new_ac, new_gc

        @jax.jit
        def eval_step(p, x, y):
            logits, _ = forward(p, x, model_cfg, dummy_g=None, capture_a=False, remat=False)
            return cross_entropy_loss(logits, y)

    @functools.partial(jax.jit, donate_argnums=(0, 1, 2, 3, 4))
    def apply_opt_step_kfac(p, grads, adam_m, adam_v, step_arr, p_a, p_g, lr_arr):
        if clip_norm is not None and clip_norm > 0.0:
            grads, gnorm = clip_grads_global_norm(grads, clip_norm)
        else:
            gnorm = jnp.asarray(0.0, dtype=jnp.float32)
        st = KFACState(
            step=step_arr,
            a_count=step_arr,
            g_count=step_arr,
            adam_m=adam_m,
            adam_v=adam_v,
            a_ema={},
            g_ema={},
            p_a=p_a,
            p_g=p_g,
        )
        new_p, new_st = apply_kfac_step(p, grads, st, lr_arr, model_cfg, kfac_cfg)
        return new_p, new_st.adam_m, new_st.adam_v, new_st.step, gnorm

    @functools.partial(jax.jit, donate_argnums=(0, 1, 2))
    def apply_opt_step_adamw(p, grads, st, lr_arr):
        if clip_norm is not None and clip_norm > 0.0:
            grads, gnorm = clip_grads_global_norm(grads, clip_norm)
        else:
            gnorm = jnp.asarray(0.0, dtype=jnp.float32)
        if optimizer == "muon":
            new_p, new_st = apply_muon_step(
                p, grads, st, lr_arr, model_cfg,
                betas=kfac_cfg.betas, eps=kfac_cfg.adam_eps,
                weight_decay=weight_decay, max_out_dim=kfac_cfg.max_out_dim,
            )
        else:
            new_p, new_st = apply_adamw_step(
                p, grads, st, lr_arr, betas=kfac_cfg.betas, eps=kfac_cfg.adam_eps, weight_decay=weight_decay
            )
        return new_p, new_st, gnorm

    @functools.partial(jax.jit, donate_argnums=(0, 1, 2, 3))
    def accum_grads_inplace(loss_acc, grad_acc, lv, gr):
        return loss_acc + lv, jax.tree.map(jnp.add, grad_acc, gr)

    @functools.partial(jax.jit, donate_argnums=(0, 1))
    def scale_grads_inplace(loss_acc, grad_acc, inv_acc):
        return loss_acc * inv_acc, jax.tree.map(lambda g: g * inv_acc, grad_acc)

    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "metrics.jsonl")
    rng = np.random.default_rng(seed + start_step)

    history: dict[str, Any] = {
        "n_params": n_params,
        "loss": [],
        "step": [],
        "eval_loss": [],
        "eval_step": [],
        "tokens_per_sec": None,
    }
    last_kfac_stats: dict[str, float] = {}
    t_start = time.perf_counter()
    t_window = t_start
    window_steps = 0

    for step in range(start_step + 1, steps + 1):
        cur_lr = cosine_lr(step - 1, base_lr=lr, warmup=warmup, total_steps=steps)
        capture_this_step = use_kfac and (step == 1 or step % kfac_cfg.cov_freq == 0)

        loss_acc = None
        grad_acc = None

        for micro in range(grad_accum):
            xb_np, yb_np = train_data.sample_batch(batch_size, seq_len, rng)
            if is_dllm:
                xt_np, t_np, m_np = _corrupt_dllm_train(xb_np, rng, mask_id)
                x0 = jax.device_put(xb_np, data_sharding)
                xt = jax.device_put(xt_np, data_sharding)
                tb = jax.device_put(t_np, t_sharding)
                mb = jax.device_put(m_np, data_sharding)
                if capture_this_step and micro == 0:
                    lv, gr, new_a, new_g, new_ac, new_gc = microbatch_with_cov_dllm(
                        params, opt_state.a_ema, opt_state.g_ema, opt_state.a_count, opt_state.g_count, x0, xt, tb, mb
                    )
                    opt_state = opt_state._replace(a_ema=new_a, g_ema=new_g, a_count=new_ac, g_count=new_gc)
                else:
                    lv, gr = microbatch_no_cov_dllm(params, x0, xt, tb, mb)
            else:
                xb = jax.device_put(xb_np, data_sharding)
                yb = jax.device_put(yb_np, data_sharding)
                if capture_this_step and micro == 0:
                    lv, gr, new_a, new_g, new_ac, new_gc = microbatch_with_cov_and_ema(
                        params, opt_state.a_ema, opt_state.g_ema, opt_state.a_count, opt_state.g_count, xb, yb
                    )
                    opt_state = opt_state._replace(a_ema=new_a, g_ema=new_g, a_count=new_ac, g_count=new_gc)
                else:
                    lv, gr = microbatch_no_cov(params, xb, yb)
            if grad_acc is None:
                loss_acc = lv
                grad_acc = gr
            else:
                loss_acc, grad_acc = accum_grads_inplace(loss_acc, grad_acc, lv, gr)

        if grad_accum > 1:
            inv_acc = jnp.asarray(1.0 / grad_accum, dtype=jnp.float32)
            loss_acc, grad_acc = scale_grads_inplace(loss_acc, grad_acc, inv_acc)

        if use_kfac:
            a_count_int = int(jax.device_get(opt_state.a_count))
            do_ref, warmup_refreshed = should_refresh_eigs(
                step, a_count_int, last_eig_step, warmup_refreshed, cur_lr, kfac_cfg
            )
            if do_ref:
                g_count_int = int(jax.device_get(opt_state.g_count))
                opt_state = opt_state._replace(p_a={}, p_g={})
                p_a, p_g, last_kfac_stats = refresh_preconditioners(
                    opt_state.a_ema,
                    opt_state.g_ema,
                    a_count_int,
                    g_count_int,
                    model_cfg,
                    kfac_cfg,
                    mesh=mesh,
                )
                opt_state = opt_state._replace(
                    p_a=jax.device_put(p_a, replicated),
                    p_g=jax.device_put(p_g, replicated),
                )
                del p_a, p_g
                last_eig_step = step

        if use_kfac:
            params, new_m, new_v, new_step, gnorm = apply_opt_step_kfac(
                params,
                grad_acc,
                opt_state.adam_m,
                opt_state.adam_v,
                opt_state.step,
                opt_state.p_a,
                opt_state.p_g,
                jnp.asarray(cur_lr, dtype=jnp.float32),
            )
            opt_state = opt_state._replace(step=new_step, adam_m=new_m, adam_v=new_v)
        else:
            params, opt_state, gnorm = apply_opt_step_adamw(
                params, grad_acc, opt_state, jnp.asarray(cur_lr, dtype=jnp.float32)
            )
        del grad_acc
        window_steps += 1

        if step % log_every == 0 or step == start_step + 1 or step == steps:
            lv_f = float(jax.device_get(loss_acc))
            gn_f = float(jax.device_get(gnorm))
            now = time.perf_counter()
            dt = max(now - t_window, 1e-6)
            tps = (window_steps * tokens_per_step) / dt
            t_window = now
            window_steps = 0

            history["loss"].append(lv_f)
            history["step"].append(step)
            rec = {
                "step": step,
                "tokens": step * tokens_per_step,
                "loss": lv_f,
                "gnorm": gn_f,
                "lr": cur_lr,
                "tok_per_sec": tps,
                **last_kfac_stats,
            }
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            extra = (
                f"  s={last_kfac_stats['s_mean']:.2f} ref={last_kfac_stats['refresh_sec']:.2f}s"
                if last_kfac_stats
                else ""
            )
            print(
                f"step {step:6d}/{steps}  tok={step*tokens_per_step/1e6:6.1f}M  "
                f"loss={lv_f:.4f}  gnorm={gn_f:.2f}  lr={cur_lr:.2e}  {tps:,.0f} tok/s{extra}",
                flush=True,
            )

        if val_data is not None and (step % eval_every == 0 or step == steps):
            vals = []
            if is_dllm:
                for x0_np, xt_np, t_np, m_np in fixed_val_dllm:
                    x0 = jax.device_put(x0_np, data_sharding)
                    xt = jax.device_put(xt_np, data_sharding)
                    tb = jax.device_put(t_np, t_sharding)
                    mb = jax.device_put(m_np, data_sharding)
                    vals.append(float(jax.device_get(eval_step_dllm(params, x0, xt, tb, mb))))
            else:
                for xb_np, yb_np in val_data.eval_batches(batch_size, seq_len, max_batches=eval_batches):
                    xb = jax.device_put(xb_np, data_sharding)
                    yb = jax.device_put(yb_np, data_sharding)
                    vals.append(float(jax.device_get(eval_step(params, xb, yb))))
            if vals:
                ev = float(np.mean(vals))
                history["eval_loss"].append(ev)
                history["eval_step"].append(step)
                print(
                    f"          eval_loss={ev:.4f}  ppl={math.exp(min(ev, 20.0)):.2f}",
                    flush=True,
                )
                with open(log_path, "a") as f:
                    f.write(json.dumps({"step": step, "eval_loss": ev, "eval_ppl": math.exp(min(ev, 20.0))}) + "\n")

            if sample_prompt and model_cfg.vocab_size >= 50257:
                try:
                    import tiktoken

                    enc = tiktoken.get_encoding("gpt2")
                    prompt_ids = enc.encode_ordinary(sample_prompt)
                    if is_dllm:
                        out_ids = sample_dllm_jax(
                            params, model_cfg, prompt_ids=prompt_ids, seq_len=64,
                            num_steps=32, temperature=0.8, top_k=40, seed=0
                        )
                        valid_ids = [t for t in out_ids if t < clean_v]
                        print(f"          sample: {enc.decode(valid_ids)!r}", flush=True)
                    else:
                        out_ids = generate(
                            params, model_cfg, prompt_ids, max_new_tokens=48, temperature=0.8, top_k=40
                        )
                        valid_ids = [t for t in out_ids if t < 50257]
                        print(f"          sample: {enc.decode(valid_ids)!r}", flush=True)
                except Exception as exc:
                    print(f"          sample skipped: {exc}", flush=True)

        if ckpt_every > 0 and (step % ckpt_every == 0 or step == steps):
            meta = {
                "model_cfg": asdict(model_cfg),
                "kfac_cfg": asdict(kfac_cfg),
                "optimizer": optimizer,
                "last_eig_step": last_eig_step,
                "warmup_refreshed": warmup_refreshed,
            }
            path = save_checkpoint(out_dir, step, params, opt_state, meta, gcs_dir=gcs_dir)
            print(f"          saved {path}", flush=True)

    total_dt = max(time.perf_counter() - t_start, 1e-6)
    done_steps = max(steps - start_step, 1)
    history["tokens_per_sec"] = (done_steps * tokens_per_step) / total_dt
    return history


def main():
    ap = argparse.ArgumentParser(description="Train a CausalLM with JAX/TPU K-FAC Spectral-Zeta or AdamW")
    ap.add_argument("--preset", default="gpt124m", choices=list(PRESETS.keys()))
    ap.add_argument("--objective", default="causal", choices=["causal", "dllm"])
    ap.add_argument("--crt_moduli", default="", help="Optional comma-separated CRT prime moduli, e.g. 503,509,521,523")
    ap.add_argument("--crt_ngram", type=int, default=3)
    ap.add_argument("--crt_inject_after", type=int, default=0)
    ap.add_argument("--data_dir", required=True, help="Directory containing train.bin (and optional val.bin)")
    ap.add_argument("--out_dir", default="results/jax_fsz_run")
    ap.add_argument("--gcs_dir", default=None, help="Optional gs://bucket/path to mirror checkpoints")
    ap.add_argument(
        "--optimizer",
        default="kfac_s050",
        choices=["adamw", "muon", "kfac_s050", "kfac_polar_s050", "kfac_s100", "kfac_adaptive", "input_white_s100"],
    )
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch_size", type=int, default=64, help="Global microbatch size across all TPU chips")
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--seq_len", type=int, default=None, help="Defaults to preset max_len")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--clip_norm", type=float, default=1.0)
    ap.add_argument("--damping", type=float, default=0.05)
    ap.add_argument("--damping_mode", default="relative", choices=["relative", "absolute"])
    ap.add_argument("--eig_freq", type=int, default=100)
    ap.add_argument("--cov_freq", type=int, default=1)
    ap.add_argument("--eig_device", default="device", choices=["cpu", "device"])
    ap.add_argument("--eig_dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--inv_mode", default="auto", choices=["auto", "eigh", "newton_schulz"])
    ap.add_argument("--compute_dtype", default=None, choices=["bfloat16", "float32"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--ckpt_every", type=int, default=1000)
    ap.add_argument("--no_remat", action="store_true", help="Disable per-block gradient checkpointing")
    ap.add_argument("--in_memory_data", action="store_true", help="Load train.bin/val.bin fully into host RAM")
    ap.add_argument("--sample_prompt", default="Once upon a time")
    args = ap.parse_args()

    base_cfg = PRESETS[args.preset]
    crt_moduli = tuple(int(x.strip()) for x in args.crt_moduli.split(",") if x.strip())
    model_cfg = ModelConfig(
        **{
            **asdict(base_cfg),
            **({"compute_dtype": args.compute_dtype} if args.compute_dtype else {}),
            "is_dllm": args.objective == "dllm",
            "crt_moduli": crt_moduli,
            "crt_ngram": args.crt_ngram,
            "crt_inject_after": args.crt_inject_after,
        }
    )
    seq_len = args.seq_len or model_cfg.max_len

    train_data = TokenMemmap(os.path.join(args.data_dir, "train.bin"), in_memory=args.in_memory_data)
    val_path = os.path.join(args.data_dir, "val.bin")
    val_data = TokenMemmap(val_path, in_memory=args.in_memory_data) if os.path.exists(val_path) else None

    kfac_cfg = KFACConfig(
        s=1.0 if args.optimizer in ("kfac_s100", "input_white_s100") else 0.5,
        adaptive=(args.optimizer == "kfac_adaptive"),
        input_only=(args.optimizer == "input_white_s100"),
        polar_orth=(args.optimizer == "kfac_polar_s050"),
        damping=args.damping,
        damping_mode=args.damping_mode,
        eig_freq=args.eig_freq,
        cov_freq=args.cov_freq,
        weight_decay=args.weight_decay,
        eig_device=args.eig_device,
        eig_dtype=args.eig_dtype,
        inv_mode=args.inv_mode,
    )

    train(
        model_cfg,
        train_data=train_data,
        val_data=val_data,
        optimizer=args.optimizer,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        seq_len=seq_len,
        lr=args.lr,
        warmup=args.warmup,
        weight_decay=args.weight_decay,
        clip_norm=args.clip_norm,
        seed=args.seed,
        kfac_cfg=kfac_cfg,
        out_dir=args.out_dir,
        gcs_dir=args.gcs_dir,
        resume=args.resume,
        log_every=args.log_every,
        eval_every=args.eval_every,
        ckpt_every=args.ckpt_every,
        remat=not args.no_remat,
        sample_prompt=args.sample_prompt,
    )


if __name__ == "__main__":
    main()
