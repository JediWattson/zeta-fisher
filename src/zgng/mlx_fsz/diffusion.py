"""Tiny diffusion-transformer experiment for MLX K-FAC optimizer comparisons.

This is deliberately a small denoising benchmark rather than a stable-diffusion-scale
port: MNIST images are patchified into tokens, noised with a standard DDPM forward
process, and denoised by a transformer whose attention/MLP/head linear layers use the
same capture keys as ``FSZTransformerMLX``.  That lets ``KFACZetaMLX`` measure exact
per-step input and cotangent covariances with no changes to its covariance math.
"""

import math
import os
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils
import numpy as np

from .kfac import param_path
from .model import Block, _linear
from .train import _AdamW2D, kfac_step_update, make_lr_schedule

MNIST_CACHE = os.path.expanduser("~/.cache/zgng/mnist")


def normalize_images(images):
    """uint8/image arrays in [0, 255] -> float32 in [-1, 1]."""
    return images.astype(np.float32) / 127.5 - 1.0


def load_mnist(cache_dir=MNIST_CACHE):
    """Load MNIST as uint8 numpy arrays, caching the Hugging Face decode locally."""
    os.makedirs(cache_dir, exist_ok=True)
    paths = {name: os.path.join(cache_dir, f"{name}.npy")
             for name in ("train_images", "train_labels", "test_images", "test_labels")}
    if all(os.path.exists(p) for p in paths.values()):
        return {name: np.load(path) for name, path in paths.items()}

    from datasets import load_dataset

    print("downloading/decoding ylecun/mnist...", flush=True)
    ds = load_dataset("ylecun/mnist")
    arrays = {}
    for split, prefix in (("train", "train"), ("test", "test")):
        images = np.stack([np.asarray(im, dtype=np.uint8) for im in ds[split]["image"]])
        labels = np.asarray(ds[split]["label"], dtype=np.int64)
        arrays[f"{prefix}_images"] = images
        arrays[f"{prefix}_labels"] = labels
    for name, arr in arrays.items():
        tmp = paths[name] + ".tmp.npy"
        np.save(tmp, arr)
        os.replace(tmp, paths[name])
    return arrays


def make_ddpm_schedule(num_timesteps=1000, beta_start=1e-4, beta_end=0.02):
    """Standard linear-beta DDPM schedule as MLX float32 arrays."""
    betas = np.linspace(beta_start, beta_end, num_timesteps, dtype=np.float32)
    alphas = 1.0 - betas
    alpha_bar = np.cumprod(alphas, dtype=np.float64).astype(np.float32)
    return {
        "betas": mx.array(betas),
        "alphas": mx.array(alphas),
        "alphas_cumprod": mx.array(alpha_bar),
        "sqrt_alphas_cumprod": mx.array(np.sqrt(alpha_bar)),
        "sqrt_one_minus_alphas_cumprod": mx.array(np.sqrt(1.0 - alpha_bar)),
        "num_timesteps": int(num_timesteps),
    }


def _extract(values, timesteps, ndim):
    out = values[timesteps]
    return out.reshape((out.shape[0],) + (1,) * (ndim - 1))


def q_sample(x0, timesteps, noise, schedule):
    """Diffuse clean images: q(x_t | x_0) for integer ``timesteps``."""
    sqrt_ab = _extract(schedule["sqrt_alphas_cumprod"], timesteps, x0.ndim)
    sqrt_omb = _extract(schedule["sqrt_one_minus_alphas_cumprod"], timesteps, x0.ndim)
    return sqrt_ab * x0 + sqrt_omb * noise


def patchify(images, patch_size):
    """(B,H,W) -> (B,(H/p)*(W/p),p*p), row-major patch order."""
    B, H, W = images.shape
    hp, wp = H // patch_size, W // patch_size
    if H % patch_size or W % patch_size:
        raise ValueError("image dimensions must be divisible by patch_size")
    return images.reshape(B, hp, patch_size, wp, patch_size).transpose(
        0, 1, 3, 2, 4).reshape(B, hp * wp, patch_size * patch_size)


def unpatchify(tokens, patch_size, image_size):
    """Inverse of ``patchify`` for square images."""
    B, N, pp = tokens.shape
    grid = image_size // patch_size
    if N != grid * grid or pp != patch_size * patch_size:
        raise ValueError("token shape inconsistent with patch_size/image_size")
    return tokens.reshape(B, grid, grid, patch_size, patch_size).transpose(
        0, 1, 3, 2, 4).reshape(B, image_size, image_size)


def timestep_embedding(timesteps, dim, max_period=10000.0):
    """Standard sinusoidal diffusion timestep embedding."""
    half = dim // 2
    freqs = mx.exp(-math.log(max_period) * mx.arange(half, dtype=mx.float32) / half)
    args = timesteps.astype(mx.float32)[:, None] * freqs[None, :]
    emb = mx.concatenate([mx.sin(args), mx.cos(args)], axis=-1)
    if dim % 2:
        emb = mx.concatenate([emb, mx.zeros_like(emb[:, :1])], axis=-1)
    return emb


class DiffusionTransformerMLX(nn.Module):
    """Tiny DiT-style epsilon-prediction transformer for grayscale images.

    K-FAC-tracked keys intentionally extend ``param_path`` in ``mlx_fsz.kfac``:
    transformer blocks are ``b{l}.attn.{q,k,v,o}`` and ``b{l}.mlp.{fc1,fc2}``;
    patch/time input projections and the output projection use their attribute
    names through ``linear_path``. Only the positional embedding remains on the
    Adam-grafted fallback path, analogous to token/position embeddings in the
    LM experiments.
    """

    def __init__(self, image_size=28, patch_size=4, d_model=128, n_heads=4,
                 n_layers=4, d_ff=512, num_timesteps=1000):
        super().__init__()
        if image_size % patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.patch_dim = patch_size * patch_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.num_timesteps = num_timesteps

        self.patch_in = nn.Linear(self.patch_dim, d_model)
        self.pos_emb = nn.Embedding(self.num_patches, d_model)
        self.time_fc1 = nn.Linear(d_model, d_model)
        self.time_fc2 = nn.Linear(d_model, d_model)
        self.blocks = [Block(d_model, n_heads, d_ff) for _ in range(n_layers)]
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, self.patch_dim)

    def __call__(self, images, timesteps, cap=None, inj=None):
        B, H, W = images.shape
        if H != self.image_size or W != self.image_size:
            raise ValueError(f"expected square {self.image_size}px images")
        tok = patchify(images, self.patch_size)
        pos = mx.arange(self.num_patches)
        x = _linear(self.patch_in, tok, "patch_in", cap, inj)
        x = x + self.pos_emb(pos)[None, :, :]
        t_emb = timestep_embedding(timesteps, self.d_model)
        t_emb = _linear(self.time_fc1, t_emb, "time_fc1", cap, inj)
        t_emb = _linear(self.time_fc2, nn.gelu(t_emb), "time_fc2", cap, inj)
        x = x + t_emb[:, None, :]
        zero_mask = mx.zeros((self.num_patches, self.num_patches), dtype=x.dtype)
        for l, blk in enumerate(self.blocks):
            x = blk(x, zero_mask, cap=cap, inj=inj, prefix=f"b{l}")
        out_tokens = _linear(self.head, self.ln_f(x), "head", cap, inj)
        return unpatchify(out_tokens, self.patch_size, self.image_size)

    def linear_keys(self):
        keys = []
        for l in range(self.n_layers):
            keys += [f"b{l}.attn.q", f"b{l}.attn.k", f"b{l}.attn.v",
                     f"b{l}.attn.o", f"b{l}.mlp.fc1", f"b{l}.mlp.fc2"]
        keys += ["patch_in", "time_fc1", "time_fc2", "head"]
        return keys

    def linear_path(self, key):
        if key.startswith("b"):
            return param_path(key)
        return (key,)

    def count_params(self):
        leaves = [v for _, v in mlx.utils.tree_flatten(self.parameters())
                  if isinstance(v, mx.array)]
        return sum(int(v.size) for v in leaves)


def epsilon_prediction_loss(model, x0, timesteps, noise, schedule, cap=None):
    xt = q_sample(x0, timesteps, noise, schedule)
    pred = model(xt, timesteps, cap=cap)
    return mx.mean((pred - noise) ** 2)


def sample_training_batch(images_u8, batch_size, num_timesteps, rng):
    idx = rng.integers(0, len(images_u8), size=batch_size)
    x0 = normalize_images(images_u8[idx])
    t = rng.integers(0, num_timesteps, size=batch_size).astype(np.int32)
    noise = rng.standard_normal(x0.shape, dtype=np.float32)
    return mx.array(x0), mx.array(t), mx.array(noise)


def fixed_eval_batch(images_u8, num_timesteps, n_examples=256, seed=12345):
    """Fixed images/timesteps/noise so validation MSE is comparable across arms."""
    rng = np.random.default_rng(seed)
    n = min(n_examples, len(images_u8))
    idx = rng.choice(len(images_u8), size=n, replace=False)
    x0 = normalize_images(images_u8[idx])
    t = rng.integers(0, num_timesteps, size=n).astype(np.int32)
    noise = rng.standard_normal(x0.shape, dtype=np.float32)
    return mx.array(x0), mx.array(t), mx.array(noise)


def evaluate_diffusion(model, images_u8, schedule, n_examples=256, batch_size=64,
                       seed=12345):
    x0, t, noise = fixed_eval_batch(images_u8, schedule["num_timesteps"],
                                    n_examples=n_examples, seed=seed)
    total, count = 0.0, 0
    for i in range(0, x0.shape[0], batch_size):
        sl = slice(i, min(i + batch_size, x0.shape[0]))
        loss = epsilon_prediction_loss(model, x0[sl], t[sl], noise[sl], schedule)
        mx.eval(loss)
        total += float(loss) * (sl.stop - sl.start)
        count += sl.stop - sl.start
    return total / max(count, 1)


def evaluate_diffusion_binned(model, images_u8, schedule, n_examples=256,
                              batch_size=64, seed=12345, n_bins=5):
    """Fixed-noise eval MSE split into uniform timestep-interval bins."""
    x0, t, noise = fixed_eval_batch(images_u8, schedule["num_timesteps"],
                                    n_examples=n_examples, seed=seed)
    errs = []
    for i in range(0, x0.shape[0], batch_size):
        sl = slice(i, min(i + batch_size, x0.shape[0]))
        xt = q_sample(x0[sl], t[sl], noise[sl], schedule)
        pred = model(xt, t[sl])
        err = mx.mean((pred - noise[sl]) ** 2, axis=(1, 2))
        mx.eval(err)
        errs.append(np.asarray(err))
    err = np.concatenate(errs)
    tt = np.asarray(t)
    edges = np.linspace(0, schedule["num_timesteps"], n_bins + 1)
    out = {}
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        mask = (tt >= lo) & (tt < hi)
        if bi == n_bins - 1:
            mask |= tt == hi
        out[f"t{int(lo)}-{int(hi)}"] = float(err[mask].mean()) if mask.any() else None
    return out


def train_diffusion(model, train_images_u8, *, steps, batch_size, lr=1e-3,
                    weight_decay=0.01, warmup=100, clip_norm=1.0, seed=0,
                    optimizer_name="adamw", log_every=100, eval_images_u8=None,
                    eval_every=500, eval_examples=256, kfac=None,
                    num_timesteps=1000):
    """Train epsilon-prediction diffusion with AdamW or K-FAC/Adam grafting."""
    rng = np.random.default_rng(seed)
    schedule = make_ddpm_schedule(num_timesteps)
    lr_sched = make_lr_schedule(lr, warmup, steps)
    use_kfac = optimizer_name == "kfac_zeta"
    optimizer = None if use_kfac else _AdamW2D(learning_rate=lr_sched,
                                               weight_decay=weight_decay,
                                               bias_correction=True)

    cap = {}
    def loss_fn_cap(m, x0, t, noise):
        cap.clear()
        return epsilon_prediction_loss(m, x0, t, noise, schedule, cap=cap)

    def loss_fn_plain(m, x0, t, noise):
        return epsilon_prediction_loss(m, x0, t, noise, schedule, cap=None)

    lag_cap = nn.value_and_grad(model, loss_fn_cap)
    lag_plain = nn.value_and_grad(model, loss_fn_plain)
    history = {"loss": [], "step": [], "eval_mse": [], "eval_step": [],
               "sec_per_step": None}
    t0 = time.time()
    for step in range(1, steps + 1):
        xb, tb, nb = sample_training_batch(train_images_u8, batch_size,
                                           num_timesteps, rng)
        cur_lr = float(lr_sched(step - 1))
        do_cap = use_kfac and kfac.should_update_cov(step)
        loss, grads = (lag_cap if do_cap else lag_plain)(model, xb, tb, nb)
        if clip_norm is not None:
            grads, _ = optim.clip_grad_norm(grads, clip_norm)
        if use_kfac:
            kfac_step_update(model, kfac, loss, grads, cap, step, cur_lr,
                             weight_decay)
        else:
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)
        if step % log_every == 0 or step == 1:
            lv = float(loss)
            history["loss"].append(lv)
            history["step"].append(step)
            print(f"step {step:5d}  mse {lv:.5f}  lr {cur_lr:.2e}", flush=True)
        if eval_images_u8 is not None and step % eval_every == 0:
            ev = evaluate_diffusion(model, eval_images_u8, schedule,
                                    n_examples=eval_examples)
            history["eval_mse"].append(ev)
            history["eval_step"].append(step)
            print(f"          fixed eval mse {ev:.5f}", flush=True)
    history["sec_per_step"] = (time.time() - t0) / steps
    return history
