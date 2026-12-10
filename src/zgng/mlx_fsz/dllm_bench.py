"""Controlled AdamW vs K-FAC comparison on byte-level masked-diffusion LM training.

Usage:
    .venv/bin/python -m zgng.mlx_fsz.dllm_bench --steps 1500 --seeds 2 \
      --lr 1e-3 --eval_examples 256
"""

import argparse
import json
import os

import mlx.core as mx

from .data import load_fineweb_bpe4k, load_wikitext2
from .dllm import (MaskedDiffusionLMMLX, effective_rank_summary,
                   evaluate_dllm_binned, sample_dllm, train_dllm,
                   unigram_baseline)
from .kfac import KFACZetaMLX
from .optimizers import MuonMLX, ShampooMLX

OUT = "results/mlx_fsz_dllm"


def make_model(seed=0, vocab_size=256, d_model=128, n_heads=4, n_layers=4,
               d_ff=512, max_len=128, use_rope=True, tie_embeddings=False,
               mlp_type="gelu", use_adaln=False, n_experts=1, top_k=2):
    mx.random.seed(seed)
    return MaskedDiffusionLMMLX(vocab_size=vocab_size, d_model=d_model,
                                n_heads=n_heads, n_layers=n_layers, d_ff=d_ff,
                                max_len=max_len, use_rope=use_rope,
                                tie_embeddings=tie_embeddings,
                                mlp_type=mlp_type, use_adaln=use_adaln,
                                n_experts=n_experts, top_k=top_k)


def _load_dataset(cfg):
    if cfg.dataset == "wikitext2":
        data = load_wikitext2()
        vocab_size = 256
        if cfg.eval_split == "heldout":
            heldout_n = min(cfg.heldout_bytes, len(data["train"]) // 5)
            return data["train"][:-heldout_n], data["train"][-heldout_n:], vocab_size, None, None
        return data["train"], data[cfg.eval_split], vocab_size, None, None
    if cfg.dataset == "fineweb_bpe":
        import tiktoken
        from .moe import load_fineweb_tokens
        tr_all, va = load_fineweb_tokens()
        enc = tiktoken.get_encoding("gpt2")
        vocab_size = 50257
        enc_fn = lambda s: enc.encode_ordinary(s)
        dec_fn = lambda ids: enc.decode([int(i) for i in ids])
        if cfg.eval_split == "heldout":
            heldout_n = min(cfg.heldout_bytes, len(tr_all) // 5)
            return tr_all[:-heldout_n], tr_all[-heldout_n:], vocab_size, enc_fn, dec_fn
        return tr_all, va, vocab_size, enc_fn, dec_fn
    if cfg.dataset == "fineweb_bpe4k":
        tr_all, va, vocab_size, enc_fn, dec_fn = load_fineweb_bpe4k(4096)
        if cfg.eval_split == "heldout":
            heldout_n = min(cfg.heldout_bytes, len(tr_all) // 5)
            return tr_all[:-heldout_n], tr_all[-heldout_n:], vocab_size, enc_fn, dec_fn
        return tr_all, va, vocab_size, enc_fn, dec_fn
    raise ValueError(f"unknown dataset: {cfg.dataset}")


def _generate_demo_samples(model, enc_fn, dec_fn):
    if enc_fn is None or dec_fn is None:
        return None
    mask_id = model.mask_token_id
    out = {}
    prompt = "The history of science shows that"
    p_ids = list(enc_fn(prompt))
    gen_ids = sample_dllm(model, prompt_tokens=p_ids, seq_len=64,
                          num_steps=32, temperature=0.8, top_k=50, seed=0)
    out["continuation"] = dec_fn(gen_ids.tolist())

    left = list(enc_fn("In modern mathematics, the concept of symmetry"))
    right = list(enc_fn("which allows researchers to classify geometric structures."))
    infill_init = left + [mask_id] * 16 + right
    infill_ids = sample_dllm(model, init_tokens=infill_init,
                             num_steps=16, temperature=0.8, top_k=50, seed=1)
    out["infill"] = dec_fn(infill_ids.tolist())
    return out


def run_optimizer_comparison(cfg):
    train_data, eval_data, vocab_size, enc_fn, dec_fn = _load_dataset(cfg)
    use_rope = not cfg.no_rope
    baseline = unigram_baseline(train_data, eval_data, cfg.seq_len,
                                vocab_size=vocab_size,
                                n_examples=cfg.eval_examples,
                                mask_token_id=vocab_size,
                                t_min=cfg.t_min, t_max=cfg.t_max)
    print(f"fixed-eval ({cfg.dataset}/{cfg.eval_split}, V={vocab_size}) "
          f"unigram baseline: {baseline:.4f} nats", flush=True)
    rows = []
    optimizers = cfg.optimizers.split(",") if cfg.optimizers else (
        "adamw", "input_white_s100", "kfac_s050", "kfac_s100", "kfac_adaptive")
    for seed in range(cfg.seed_offset, cfg.seed_offset + cfg.seeds):
        for opt in optimizers:
            model = make_model(seed=seed, vocab_size=vocab_size,
                               d_model=cfg.d_model, n_heads=cfg.n_heads,
                               n_layers=cfg.n_layers, d_ff=cfg.d_ff,
                               max_len=cfg.seq_len, use_rope=use_rope,
                               tie_embeddings=cfg.tie_embeddings,
                               mlp_type=cfg.mlp_type, use_adaln=cfg.use_adaln,
                               n_experts=cfg.n_experts, top_k=cfg.top_k)
            kw = dict(steps=cfg.steps, batch_size=cfg.batch_size,
                      seq_len=cfg.seq_len, lr=cfg.lr,
                      weight_decay=cfg.weight_decay, warmup=cfg.warmup,
                      log_every=max(cfg.steps // 5, 1),
                      eval_data=eval_data, eval_every=cfg.steps,
                      eval_examples=cfg.eval_examples, t_min=cfg.t_min,
                      t_max=cfg.t_max, gram_reg_coef=cfg.gram_reg_coef,
                      moe_mode=cfg.moe_mode, fisher_freq=cfg.fisher_freq)
            if opt == "adamw":
                kfac = None
                hist = train_dllm(model, train_data, optimizer_name="adamw",
                                  seed=seed, **kw)
                s_mean = None
            elif opt == "muon":
                kfac = None
                muon = MuonMLX(model, max_out_dim=cfg.max_out_dim)
                hist = train_dllm(model, train_data, optimizer_name="muon",
                                  precond_opt=muon, seed=seed, **kw)
                s_mean = None
            elif opt == "shampoo":
                kfac = None
                shamp = ShampooMLX(model, eig_freq=cfg.eig_freq,
                                   cov_freq=cfg.cov_freq,
                                   ema_decay=cfg.ema_decay,
                                   max_out_dim=cfg.max_out_dim)
                hist = train_dllm(model, train_data, optimizer_name="shampoo",
                                  precond_opt=shamp, seed=seed, **kw)
                s_mean = None
            else:
                input_only = opt == "input_white_s100"
                polar_orth = opt == "kfac_polar_s050"
                sval = 1.0 if opt in ("input_white_s100", "kfac_s100") else 0.5
                kfac = KFACZetaMLX(model, adaptive=(opt == "kfac_adaptive"),
                                   s=sval, eig_freq=cfg.eig_freq,
                                   cov_freq=cfg.cov_freq,
                                   ema_decay=cfg.ema_decay,
                                   max_out_dim=cfg.max_out_dim,
                                   cov_device=cfg.cov_device,
                                   inv_mode=cfg.inv_mode,
                                   input_only=input_only,
                                   polar_orth=polar_orth)
                hist = train_dllm(model, train_data,
                                  optimizer_name="kfac_zeta", kfac=kfac,
                                  seed=seed, **kw)
                s_mean = kfac.last_stats.get("s_mean")
            bins = evaluate_dllm_binned(model, eval_data, cfg.seq_len,
                                        n_examples=cfg.eval_examples,
                                        mask_token_id=vocab_size,
                                        t_min=cfg.t_min, t_max=cfg.t_max,
                                        router_biases=hist.get("router_biases"))
            rank_stats = effective_rank_summary(model, kfac=kfac)
            samples = (_generate_demo_samples(model, enc_fn, dec_fn)
                       if cfg.generate_samples and seed == cfg.seed_offset else None)
            rows.append({
                "seed": seed, "optimizer": opt,
                "dataset": cfg.dataset, "vocab_size": vocab_size,
                "tie_embeddings": cfg.tie_embeddings,
                "mlp_type": cfg.mlp_type, "use_adaln": cfg.use_adaln,
                "n_experts": cfg.n_experts, "top_k": cfg.top_k,
                "moe_mode": cfg.moe_mode if cfg.n_experts > 1 else None,
                "gram_reg_coef": cfg.gram_reg_coef,
                "lr": cfg.lr, "steps": cfg.steps,
                "use_rope": use_rope, "eval_split": cfg.eval_split,
                "final_train_loss": hist["loss"][-1],
                "final_eval_loss": hist["eval_loss"][-1],
                "eval_loss_bins": bins,
                "unigram_baseline": baseline,
                "sec_per_step": hist["sec_per_step"],
                "wall_time": hist["sec_per_step"] * cfg.steps,
                "params": model.count_params(),
                "s_mean": s_mean,
                "rank_stats": rank_stats,
                "moe_fisher_stats": hist.get("moe_fisher_stats"),
                "samples": samples,
            })
            print(f"[seed {seed}] {opt}: eval {rows[-1]['final_eval_loss']:.4f} "
                  f"({rows[-1]['sec_per_step']:.3f}s/step) "
                  f"w_rank={rank_stats['weight_rank_frac']:.3f}", flush=True)
            if samples:
                print(f"  sample continuation: {samples['continuation']!r}", flush=True)
                print(f"  sample infill:       {samples['infill']!r}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, cfg.out_json)
    with open(path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"wrote {path}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="wikitext2",
                    choices=["wikitext2", "fineweb_bpe", "fineweb_bpe4k"])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--t_min", type=float, default=0.01)
    ap.add_argument("--t_max", type=float, default=1.0)
    ap.add_argument("--eval_examples", type=int, default=256)
    ap.add_argument("--eval_split", type=str, default="valid",
                    choices=["valid", "heldout", "test"])
    ap.add_argument("--heldout_bytes", type=int, default=200000)
    ap.add_argument("--no_rope", action="store_true")
    ap.add_argument("--tie_embeddings", action="store_true")
    ap.add_argument("--mlp_type", type=str, default="gelu",
                    choices=["gelu", "swiglu"])
    ap.add_argument("--use_adaln", action="store_true")
    ap.add_argument("--n_experts", type=int, default=1)
    ap.add_argument("--top_k", type=int, default=2)
    ap.add_argument("--moe_mode", type=str, default="fisher_schur",
                    choices=["switch", "fisher_decorr", "fisher_schur"])
    ap.add_argument("--fisher_freq", type=int, default=50)
    ap.add_argument("--gram_reg_coef", type=float, default=0.0)
    ap.add_argument("--generate_samples", action="store_true")
    ap.add_argument("--eig_freq", type=int, default=25)
    ap.add_argument("--cov_freq", type=int, default=1)
    ap.add_argument("--ema_decay", type=float, default=0.95)
    ap.add_argument("--max_out_dim", type=int, default=4096)
    ap.add_argument("--cov_device", type=str, default="gpu", choices=["cpu", "gpu"])
    ap.add_argument("--inv_mode", type=str, default="auto",
                    choices=["auto", "eigh", "fast"])
    ap.add_argument("--out_json", type=str, default="optimizer_comparison.json")
    ap.add_argument("--optimizers", type=str, default=None,
                    help="comma-separated subset of "
                         "adamw,input_white_s100,kfac_s050,kfac_s100,kfac_adaptive")
    cfg = ap.parse_args()
    run_optimizer_comparison(cfg)


if __name__ == "__main__":
    main()
