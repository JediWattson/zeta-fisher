"""MLX trainer: AdamW baseline + optional in-loop head gates + hooks for K-FAC.

The trainer is deliberately explicit (no frameworks) so every piece of the
repo's research machinery can interpose: per-step activations capture for
K-FAC, spectral gate cache refresh, gradient clipping, cosine LR.
"""

import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils
import numpy as np

from .data import sample_batch, sequential_batches
from .model import cross_entropy_loss


def make_lr_schedule(base_lr, warmup, total_steps):
    warm = optim.linear_schedule(0.0, base_lr, warmup)
    cos = optim.cosine_decay(base_lr, max(total_steps - warmup, 1))
    return optim.join_schedules([warm, cos], [warmup])


def apply_directions(model, dirs, lr, weight_decay):
    def upd(p, d):
        if weight_decay and p.ndim >= 2:
            p = p * (1.0 - lr * weight_decay)
        return p - lr * d
    new = mlx.utils.tree_map(upd, model.trainable_parameters(), dirs)
    model.update(new)


def train_lm(model, train_data, *, steps, batch_size, seq_len, lr=3e-3,
             weight_decay=0.1, warmup=100, clip_norm=1.0, seed=0,
             optimizer_name="adamw", log_every=100, eval_data=None,
             eval_every=500, kfac=None):
    """Train ``model`` on byte-level LM data.

    ``optimizer_name``: 'adamw' or 'kfac_zeta'. For 'kfac_zeta', pass a
    configured ``KFACZetaMLX`` instance; updates are applied manually with
    decoupled weight decay (directions are already Adam-grafted).
    """
    rng = np.random.default_rng(seed)
    lr_sched = make_lr_schedule(lr, warmup, steps)
    use_kfac = optimizer_name == "kfac_zeta"
    optimizer = None if use_kfac else optim.AdamW(learning_rate=lr_sched,
                                                  weight_decay=weight_decay)

    cap = {}
    def loss_fn(m, x, y):
        cap.clear()
        return cross_entropy_loss(m(x, cap=cap), y)

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    history = {"loss": [], "step": [], "eval_loss": [], "eval_step": [],
               "sec_per_step": None}
    t0 = time.time()
    for step in range(1, steps + 1):
        xb, yb = sample_batch(train_data, batch_size, seq_len, rng)
        loss, grads = loss_and_grad(model, xb, yb)
        if clip_norm is not None:
            grads, _ = optim.clip_grad_norm(grads, clip_norm)
        if use_kfac:
            mx.eval(loss, grads)  # realize capture arrays
            kfac.process_step(model, cap, xb, yb, step)
            cur_lr = float(lr_sched(step))
            grads = kfac.precondition(model, grads, cur_lr, step)
            apply_directions(model, grads, cur_lr, weight_decay)
            mx.eval(model.parameters())
        else:
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)
        if step % log_every == 0 or step == 1:
            lv = float(loss)
            history["loss"].append(lv)
            history["step"].append(step)
            print(f"step {step:5d}  loss {lv:.4f}  lr {float(lr_sched(step)):.2e}",
                  flush=True)
        if eval_data is not None and step % eval_every == 0:
            ev = evaluate_quick(model, eval_data, seq_len)
            history["eval_loss"].append(ev)
            history["eval_step"].append(step)
            print(f"          eval loss {ev:.4f}  ppl {np.exp(min(ev,20)):.2f}",
                  flush=True)
    history["sec_per_step"] = (time.time() - t0) / steps
    return history


def evaluate_quick(model, data, seq_len, max_batches=16, batch_size=16,
                   scales=None):
    if scales is not None:
        scales = mx.array(np.asarray(scales, dtype=np.float32).reshape(
            model.n_layers, model.n_heads))
    tot, cnt = 0.0, 0
    for i, (xb, yb) in enumerate(sequential_batches(data, batch_size, seq_len)):
        if i >= max_batches:
            break
        loss = cross_entropy_loss(model(xb, head_scales=scales), yb)
        mx.eval(loss)
        tot += float(loss) * xb.shape[0]
        cnt += xb.shape[0]
    return tot / max(cnt, 1)
