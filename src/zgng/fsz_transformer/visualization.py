"""Visualizations and interactive offline HTML dashboard for FSZ-Transformer experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_fsz_runs(results_dir: str | Path) -> list[dict[str, Any]]:
    root = Path(results_dir)
    runs = []
    for path in sorted(root.glob("*_seed*.json")):
        runs.append(json.loads(path.read_text(encoding="utf-8")))
    return runs


def write_fsz_static_figures(results_dir: str | Path, output_dir: str | Path | None = None) -> list[str]:
    runs = load_fsz_runs(results_dir)
    if not runs:
        raise ValueError(f"no *_seed*.json run files found in {results_dir}")
    out = Path(output_dir) if output_dir is not None else Path(results_dir) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    # Pick seed 1 (or first available) per config for clean visual panels
    by_cfg: dict[str, dict[str, Any]] = {}
    for r in runs:
        by_cfg.setdefault(r["config_name"], r)

    # 1. Head Fisher heatmaps + Gate vs Ablation Importance for spectral_zeta_mode_a & beurling
    for name in ["spectral_zeta_mode_a", "spectral_zeta_mode_b", "spectral_zeta_beurling"]:
        if name not in by_cfg:
            continue
        run = by_cfg[name]
        layers = run["diagnostics"]["layers"]
        n_l = len(layers)
        fig, axes = plt.subplots(2, n_l + 1, figsize=(4.2 * (n_l + 1), 7.5))
        for li, linfo in enumerate(layers):
            fmat = np.asarray(linfo["fisher_matrix"])
            im = axes[0, li].imshow(fmat, cmap="viridis")
            axes[0, li].set_title(f"{name} L{li} Head Fisher")
            axes[0, li].set_xlabel("head j")
            axes[0, li].set_ylabel("head i")
            fig.colorbar(im, ax=axes[0, li], fraction=0.046)

            # Eigenvalue trajectory over training time
            epochs = [h["epoch"] for h in run["history"]]
            eigs = np.asarray([h["layer_eigenvalues"][li] for h in run["history"]])
            for k in range(eigs.shape[1]):
                axes[1, li].semilogy(epochs, np.maximum(eigs[:, k], 1e-8), alpha=0.85, label=f"ev{k}")
            axes[1, li].set_title(f"L{li} Fisher Eigenvalues vs Epoch")
            axes[1, li].set_xlabel("epoch")
            axes[1, li].set_ylabel("eigenvalue")

        # Spectral-zeta curve Z_F(s)
        s_grid = run["s_curve_grid"]
        for li, curve in enumerate(run["layer_zeta_curves"]):
            axes[0, n_l].semilogy(s_grid, np.maximum(curve, 1e-12), marker="o", label=f"L{li}")
        axes[0, n_l].set_title("Regularized Spectral Zeta Z_F(s)")
        axes[0, n_l].set_xlabel("s")
        axes[0, n_l].legend()

        # Gate strength vs ablation importance scatter
        abl = run["ablation"]
        axes[1, n_l].scatter(abl["all_gates"], abl["all_ablation_deltas"], c="#0072B2", s=50)
        axes[1, n_l].set_title(f"Gate vs Ablation ΔL (r={abl['gate_vs_ablation_corr']:+.2f})")
        axes[1, n_l].set_xlabel("mean gate strength")
        axes[1, n_l].set_ylabel("ablation loss increase ΔL")
        fig.tight_layout()
        p = out / f"{name}_geometry.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(str(p))

    # 2. Beurling spectral generator fit panel if present
    if "spectral_zeta_beurling" in by_cfg:
        run = by_cfg["spectral_zeta_beurling"]
        layers = run["diagnostics"]["layers"]
        fig, axes = plt.subplots(1, len(layers), figsize=(5 * len(layers), 4), squeeze=False)
        for li, linfo in enumerate(layers):
            b = linfo.get("beurling")
            if not b:
                continue
            sg = b["s_grid"]
            axes[0, li].plot(sg, b["log_z_empirical"], "o-", label="empirical log Z_F_norm(s)")
            axes[0, li].plot(sg, b["log_z_beurling_truncated"], "s--", label="Beurling trunc log Z_P(s)")
            gens = ", ".join(f"{g:.2f}" for g in b["generators"])
            axes[0, li].set_title(f"L{li} Beurling P=[{gens}]\nMSE={b['fit_mse']:.4f}")
            axes[0, li].set_xlabel("s")
            axes[0, li].legend()
        fig.tight_layout()
        p = out / "beurling_spectral_fit.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(str(p))

    return written


def build_fsz_dashboard(results_dir: str | Path, output_html: str | Path) -> Path:
    runs = load_fsz_runs(results_dir)
    if not runs:
        raise ValueError(f"no *_seed*.json run files found in {results_dir}")
    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(runs).replace("</", "<\\/")
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Fisher Spectral-Zeta Gated Transformer Dashboard</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 20px; background: #0e1318; color: #e8eef4; }}
select {{ background: #1a2430; color: #e8eef4; border: 1px solid #4d5d6e; padding: 6px; border-radius: 4px; margin-right: 12px; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 16px; margin-top: 14px; }}
.card {{ background: #16202b; padding: 14px; border-radius: 8px; }}
canvas {{ background: #ffffff; border-radius: 6px; width: 100%; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.9em; }}
th, td {{ padding: 4px 8px; border-bottom: 1px solid #304050; text-align: right; }}
th {{ text-align: left; color: #9ec5ef; }}
</style>
</head>
<body>
<h1>Fisher Spectral-Zeta Gated Transformer Dashboard</h1>
<div>
  <label>Run: <select id="runSel"></select></label>
  <label>Layer: <select id="layerSel"></select></label>
</div>
<div class="grid">
  <div class="card"><h3>Training &amp; Validation Loss</h3><canvas id="lossChart" width="600" height="340"></canvas></div>
  <div class="card"><h3>Head-to-Head Fisher Matrix</h3><canvas id="fisherMap" width="600" height="360"></canvas></div>
  <div class="card"><h3>Eigenvalues Over Training Time</h3><canvas id="eigChart" width="600" height="340"></canvas></div>
  <div class="card"><h3>Spectral-Zeta Curve Z_F(s) &amp; Beurling Fit</h3><canvas id="zetaChart" width="600" height="340"></canvas></div>
  <div class="card"><h3>Attention-Head Gates &amp; Utilization</h3><canvas id="gateChart" width="600" height="340"></canvas></div>
  <div class="card"><h3>Gate Strength vs. Ablation Importance (ΔL)</h3><canvas id="ablationChart" width="600" height="340"></canvas></div>
  <div class="card"><h3>Run Metrics &amp; Beurling Generators</h3><div id="statsBox"></div></div>
</div>
<script>
const RUNS = {payload};
const runSel = document.getElementById('runSel');
const layerSel = document.getElementById('layerSel');
RUNS.forEach((r, i) => {{
  const o = document.createElement('option');
  o.value = i; o.textContent = `${{r.task}} | ${{r.config_name}} | seed ${{r.seed}}`;
  runSel.appendChild(o);
}});
runSel.addEventListener('change', initLayers);
layerSel.addEventListener('change', render);

function initLayers() {{
  const r = RUNS[Number(runSel.value)];
  layerSel.innerHTML = '';
  r.diagnostics.layers.forEach((_, idx) => {{
    const o = document.createElement('option'); o.value = idx; o.textContent = `Layer ${{idx}}`;
    layerSel.appendChild(o);
  }});
  render();
}}

function drawLines(id, series) {{
  const c = document.getElementById(id), ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  const m = 44;
  let xs = [], ys = [];
  series.forEach(s => {{ xs.push(...s.x); ys.push(...s.y.filter(isFinite)); }});
  if (!xs.length || !ys.length) return;
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const pad = (y1 - y0) * 0.08 + 1e-9;
  const X = x => m + (x - x0) / (x1 - x0 + 1e-12) * (c.width - 2 * m);
  const Y = y => c.height - m - (y - y0 + pad) / (y1 - y0 + 2 * pad) * (c.height - 2 * m);
  ctx.strokeStyle = '#333'; ctx.beginPath(); ctx.moveTo(m, m); ctx.lineTo(m, c.height - m); ctx.lineTo(c.width - m, c.height - m); ctx.stroke();
  const pal = ['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#7f3c8d','#11a579'];
  series.forEach((s, idx) => {{
    ctx.strokeStyle = pal[idx % pal.length]; ctx.lineWidth = 2; ctx.beginPath();
    s.x.forEach((x, i) => {{ if (i === 0) ctx.moveTo(X(x), Y(s.y[i])); else ctx.lineTo(X(x), Y(s.y[i])); }});
    ctx.stroke();
    ctx.fillStyle = pal[idx % pal.length]; ctx.fillText(s.name, m + 10, m + 14 * (idx + 1));
  }});
  ctx.fillStyle = '#000'; ctx.fillText(`y=[${{y0.toExponential(2)}}, ${{y1.toExponential(2)}}]`, m, c.height - 10);
}}

function drawHeatmap(id, mat) {{
  const c = document.getElementById(id), ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  const n = mat.length, m = 28;
  const cw = (c.width - 2 * m) / n, ch = (c.height - 2 * m) / n;
  let mn = Infinity, mx = -Infinity;
  mat.forEach(row => row.forEach(v => {{ mn = Math.min(mn, v); mx = Math.max(mx, v); }}));
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {{
    const t = (mat[i][j] - mn) / (mx - mn + 1e-12);
    ctx.fillStyle = `rgb(${{Math.round(255 * t)}},${{Math.round(210 * t + 30)}},${{Math.round(140 * (1 - t) + 20)}})`;
    ctx.fillRect(m + j * cw, m + i * ch, Math.ceil(cw), Math.ceil(ch));
  }}
  ctx.fillStyle = '#000'; ctx.fillText(`min ${{mn.toExponential(2)}} max ${{mx.toExponential(2)}}`, m, c.height - 8);
}}

function drawBars(id, vals) {{
  const c = document.getElementById(id), ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  const m = 40, bw = (c.width - 2 * m) / vals.length;
  vals.forEach((v, i) => {{
    const h = Math.max(0, Math.min(1, v)) * (c.height - 2 * m);
    ctx.fillStyle = '#0072B2';
    ctx.fillRect(m + i * bw + 4, c.height - m - h, Math.max(4, bw - 8), h);
    ctx.fillStyle = '#000';
    ctx.fillText(`H${{i}}`, m + i * bw + 6, c.height - 18);
    ctx.fillText(v.toFixed(2), m + i * bw + 4, c.height - m - h - 4);
  }});
}}

function drawScatter(id, xs, ys) {{
  const c = document.getElementById(id), ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  const m = 44;
  const x0 = Math.min(...xs) - 0.05, x1 = Math.max(...xs) + 0.05;
  const y0 = Math.min(...ys), y1 = Math.max(...ys);
  const pad = (y1 - y0) * 0.1 + 1e-6;
  const X = x => m + (x - x0) / (x1 - x0 + 1e-12) * (c.width - 2 * m);
  const Y = y => c.height - m - (y - y0 + pad) / (y1 - y0 + 2 * pad) * (c.height - 2 * m);
  ctx.strokeStyle = '#333'; ctx.beginPath(); ctx.moveTo(m, m); ctx.lineTo(m, c.height - m); ctx.lineTo(c.width - m, c.height - m); ctx.stroke();
  xs.forEach((x, i) => {{
    ctx.fillStyle = '#D55E00';
    ctx.beginPath(); ctx.arc(X(x), Y(ys[i]), 5, 0, 2 * Math.PI); ctx.fill();
  }});
  ctx.fillStyle = '#000'; ctx.fillText(`x=gate, y=ablation ΔL [${{y0.toExponential(2)}}, ${{y1.toExponential(2)}}]`, m, c.height - 10);
}}

function render() {{
  const r = RUNS[Number(runSel.value)];
  const li = Number(layerSel.value || 0);
  const L = r.diagnostics.layers[li];
  const ep = r.history.map(h => h.epoch);
  drawLines('lossChart', [
    {{ x: ep, y: r.history.map(h => h.train_loss), name: 'train loss' }},
    {{ x: ep, y: r.history.map(h => h.val_loss), name: 'val loss' }},
  ]);
  drawHeatmap('fisherMap', L.fisher_matrix);
  const nEv = r.history[0].layer_eigenvalues[li].length;
  const eigSeries = [];
  for (let k = 0; k < nEv; k++) {{
    eigSeries.push({{ x: ep, y: r.history.map(h => Math.log10(Math.max(h.layer_eigenvalues[li][k], 1e-9))), name: `log10 ev${{k}}` }});
  }}
  drawLines('eigChart', eigSeries);
  if (L.beurling) {{
    drawLines('zetaChart', [
      {{ x: L.beurling.s_grid, y: L.beurling.log_z_empirical, name: 'empirical log Z_F_norm(s)' }},
      {{ x: L.beurling.s_grid, y: L.beurling.log_z_beurling_truncated, name: 'Beurling trunc log Z_P(s)' }},
    ]);
  }} else {{
    drawLines('zetaChart', [{{ x: r.s_curve_grid, y: r.layer_zeta_curves[li].map(v => Math.log10(Math.max(v, 1e-12))), name: 'log10 Z_F(s)' }}]);
  }}
  drawBars('gateChart', L.gate_per_head);
  drawScatter('ablationChart', r.ablation.all_gates, r.ablation.all_ablation_deltas);
  let rows = {{
    'test loss': r.final_test.loss,
    'test accuracy': r.final_test.accuracy,
    'test perplexity': r.final_test.perplexity,
    'effective spectral rank': r.diagnostics.mean_effective_spectral_rank,
    'gate entropy': r.diagnostics.mean_gate_entropy,
    'head redundancy': r.diagnostics.mean_head_redundancy,
    'offdiag Fisher ratio': r.diagnostics.mean_offdiag_fisher_ratio,
    'gate vs ablation corr': r.ablation.gate_vs_ablation_corr,
    'Fisher diag vs ablation corr': r.ablation.fisher_diag_vs_ablation_corr,
    'sparse exec head frac': r.sparse_inference.executed_head_fraction,
    'sparse loss delta': r.sparse_inference.loss_delta_vs_dense,
    'layer s / tau': `${{L.s.toFixed(3)}} / ${{L.tau.toFixed(4)}}`,
    'params / mem KB': `${{r.parameter_count}} / ${{r.memory_kb.toFixed(1)}}`,
  }};
  if (L.beurling) {{
    rows['Beurling generators P'] = L.beurling.generators.map(v => v.toFixed(2)).join(', ');
    rows['Beurling fit MSE'] = L.beurling.fit_mse;
  }}
  let html = '<table>';
  for (const [k, v] of Object.entries(rows)) {{
    html += `<tr><th>${{k}}</th><td>${{typeof v === 'number' ? v.toPrecision(4) : v}}</td></tr>`;
  }}
  html += '</table>';
  document.getElementById('statsBox').innerHTML = html;
}}
initLayers();
</script>
</body>
</html>"""
    out.write_text(html, encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FSZ-Transformer visualizations and dashboard")
    parser.add_argument("results_dir")
    parser.add_argument("output_html")
    args = parser.parse_args()
    write_fsz_static_figures(args.results_dir)
    path = build_fsz_dashboard(args.results_dir, args.output_html)
    print(path)


if __name__ == "__main__":
    main()
