"""Plot K-FAC ablation results once JSON outputs exist."""
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "results/mlx_fsz"


def load(fname):
    with open(os.path.join(OUT, fname)) as f:
        return json.load(f)


def summarize(rows):
    out = {}
    for r in rows:
        el = r.get("eval_loss", r.get("final_eval_loss"))
        out.setdefault(r["optimizer"], []).append(el)
    return {k: (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0)
            for k, v in out.items()}


fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

# byte-level panel: merge main bench + ablation
byte_rows = load("optimizer_comparison.json")
if os.path.exists(os.path.join(OUT, "ablation_byte_s.json")):
    byte_rows = byte_rows + load("ablation_byte_s.json")
bs = summarize(byte_rows)
order = ["adamw", "input_white_s050", "input_white_s100",
         "kfac_s050", "kfac_s075", "kfac_s100", "kfac_adaptive"]
labels = [o for o in order if o in bs]
means = [bs[o][0] for o in labels]
errs = [bs[o][1] for o in labels]
color_map = {"adamw": "#888888", "input_white_s050": "#c5b0d5",
             "input_white_s100": "#9467bd",
             "kfac_s050": "#d62728", "kfac_s075": "#ff7f0e",
             "kfac_s100": "#1f77b4", "kfac_adaptive": "#2ca02c"}
colors = [color_map[o] for o in labels]
axes[0].bar(range(len(labels)), means, yerr=errs, color=colors, capsize=4)
axes[0].set_xticks(range(len(labels)))
axes[0].set_xticklabels([l.replace("kfac_", "") for l in labels], rotation=30)
axes[0].set_title("byte-level WikiText-2 (eval CE, lower=better)")
axes[0].axhline(bs["adamw"][0], color="#888888", ls="--", alpha=0.5)
for i, m in enumerate(means):
    axes[0].text(i, m + 0.02, f"{m:.3f}", ha="center", fontsize=8)

# word-level panel
wp = os.path.join(OUT, "ablation_word.json")
if os.path.exists(wp):
    ws = summarize(load("ablation_word.json"))
    labels2 = [o for o in order if o in ws]
    means2 = [ws[o][0] for o in labels2]
    errs2 = [ws[o][1] for o in labels2]
    axes[1].bar(range(len(labels2)), means2, yerr=errs2,
                color=[color_map[o] for o in labels2], capsize=4)
    axes[1].set_xticks(range(len(labels2)))
    axes[1].set_xticklabels([l.replace("kfac_", "") for l in labels2], rotation=30)
    for i, m in enumerate(means2):
        axes[1].text(i, m + 0.02, f"{m:.3f}", ha="center", fontsize=8)
axes[1].set_title("word-level WikiText-2 16k (eval CE, lower=better)")

plt.tight_layout()
plt.savefig(os.path.join(OUT, "kfac_ablation.png"), dpi=150)
print("saved", os.path.join(OUT, "kfac_ablation.png"))
