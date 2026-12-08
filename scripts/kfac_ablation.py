"""K-FAC spectral-zeta ablations: exponent s and tokenization.

Job byte:  byte-level, kfac s=0.75 and input_white s=0.5, 2 seeds
           (adamw / input_white_s100 / kfac_s050 / kfac_s100 / kfac_adaptive
           are produced by zgng.mlx_fsz.bench)
Job word:  word-level 16k vocab: adamw, input_white_s100, kfac_s050,
           kfac_s100, kfac_adaptive
"""
import argparse
import json
import os

import mlx.core as mx
import numpy as np

from zgng.mlx_fsz.data import load_wikitext2, load_wikitext2_words
from zgng.mlx_fsz.kfac import KFACZetaMLX
from zgng.mlx_fsz.model import FSZTransformerMLX
from zgng.mlx_fsz.train import train_lm

OUT = "results/mlx_fsz"


def one_run(data, vocab, opt, seed, steps=1500):
    mx.random.seed(seed)
    model = FSZTransformerMLX(vocab_size=vocab, d_model=256, n_heads=8,
                              n_layers=6, d_ff=1024)
    kw = dict(steps=steps, batch_size=16, seq_len=128, lr=3e-3, warmup=100,
              log_every=steps, eval_data=data["valid"], eval_every=steps)
    if opt == "adamw":
        hist = train_lm(model, data["train"], optimizer_name="adamw", seed=seed, **kw)
        sinfo = None
    else:
        adaptive = opt == "kfac_adaptive"
        sval = {"kfac_s100": 1.0, "kfac_s075": 0.75,
                "input_white_s100": 1.0, "input_white_s050": 0.5}.get(opt, 0.5)
        kfac = KFACZetaMLX(model, adaptive=adaptive, s=sval, eig_freq=25, cov_freq=1,
                           input_only=opt.startswith("input_white"))
        hist = train_lm(model, data["train"], optimizer_name="kfac_zeta",
                        kfac=kfac, seed=seed, **kw)
        sinfo = kfac.last_stats.get("s_mean")
    el = hist["eval_loss"][-1]
    return {"optimizer": opt, "seed": seed, "eval_loss": el,
            "eval_ppl": float(np.exp(min(el, 20))),
            "sec_per_step": hist["sec_per_step"], "s_mean": sinfo}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["byte", "word"])
    ap.add_argument("--seeds", type=int, default=2)
    cfg = ap.parse_args()

    if cfg.job == "byte":
        bdata = load_wikitext2()
        data = {"train": bdata["train"], "valid": bdata["valid"]}
        vocab = 256
        opts = ["kfac_s075", "input_white_s050"]
        fname = "ablation_byte_s.json"
    else:
        tr, va, te, vocab = load_wikitext2_words()
        data = {"train": tr, "valid": va}
        opts = ["adamw", "input_white_s100", "kfac_s050", "kfac_s100", "kfac_adaptive"]
        fname = "ablation_word.json"

    rows = []
    for seed in range(cfg.seeds):
        for opt in opts:
            r = one_run(data, vocab, opt, seed)
            rows.append(r)
            print(f"[{cfg.job} seed {seed}] {opt}: eval {r['eval_loss']:.4f} "
                  f"ppl {r['eval_ppl']:.2f} s_mean {r['s_mean']} "
                  f"({r['sec_per_step']:.3f}s/step)", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, fname), "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
