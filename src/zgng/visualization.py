"""Static and interactive visualization for ZGNG experiments."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_results(results_dir: str | Path) -> list[dict[str, Any]]:
    root = Path(results_dir)
    rows = []
    for path in sorted(root.glob("*/result.json")):
        with path.open(encoding="utf-8") as handle:
            rows.append(json.load(handle))
    return rows


def _history(run: dict[str, Any], key: str) -> tuple[list[float], list[float]]:
    xs = [row["epoch"] for row in run["history"] if key in row]
    ys = [row[key] for row in run["history"] if key in row]
    return xs, ys


def write_static_figures(run: dict[str, Any], output_dir: str | Path) -> list[str]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    prefix = run["run_id"]
    written: list[str] = []

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key, label in [("train_loss", "train"), ("test_loss", "test")]:
        xs, ys = _history(run, key)
        axes[0].plot(xs, ys, label=label)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross entropy")
    axes[0].legend()
    for key, label in [("train_accuracy", "train"), ("test_accuracy", "test")]:
        xs, ys = _history(run, key)
        axes[1].plot(xs, ys, label=label)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend()
    fig.tight_layout()
    path = out / f"{prefix}_training.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(str(path))

    analysis = run.get("analysis", {})
    gates = analysis.get("gates") or []
    if gates:
        count = len(gates)
        fig, axes = plt.subplots(1, count, figsize=(4 * count, 4), squeeze=False)
        for index, gate in enumerate(gates):
            im = axes[0, index].imshow(np.asarray(gate), vmin=0, vmax=1, cmap="viridis")
            axes[0, index].set_title(f"gate layer {index}")
            axes[0, index].set_xlabel("pre-neuron")
            axes[0, index].set_ylabel("post-neuron")
            fig.colorbar(im, ax=axes[0, index], fraction=0.046)
        fig.tight_layout()
        path = out / f"{prefix}_gates.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(str(path))

    coefficients = analysis.get("prime_coefficients") or []
    if coefficients:
        count = len(coefficients)
        fig, axes = plt.subplots(1, count, figsize=(4 * count, 4), squeeze=False)
        for index, matrix in enumerate(coefficients):
            im = axes[0, index].imshow(np.asarray(matrix), vmin=0, vmax=1, cmap="magma")
            axes[0, index].set_title(f"prime coefficients layer {index}")
            axes[0, index].set_xlabel("prime index")
            axes[0, index].set_ylabel("neuron")
            fig.colorbar(im, ax=axes[0, index], fraction=0.046)
        fig.tight_layout()
        path = out / f"{prefix}_prime_coefficients.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(str(path))

    fisher = analysis.get("fisher_matrix") or []
    if fisher:
        matrix = np.asarray(fisher)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        limit = np.quantile(np.abs(matrix), 0.98) if matrix.size else 1.0
        im = axes[0].imshow(matrix, vmin=-limit, vmax=limit, cmap="coolwarm")
        axes[0].set_title("neural-network Fisher matrix")
        fig.colorbar(im, ax=axes[0], fraction=0.046)
        eigenvalues = np.asarray(analysis.get("fisher_eigenvalues", []))
        if eigenvalues.size:
            axes[1].semilogy(np.maximum(eigenvalues, 1e-16), marker="o")
        axes[1].set_title("Fisher eigenvalue spectrum")
        axes[1].set_xlabel("ascending index")
        fig.tight_layout()
        path = out / f"{prefix}_fisher.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(str(path))
    return written


def write_all_static_figures(results_dir: str | Path, output_dir: str | Path | None = None) -> list[str]:
    root = Path(results_dir)
    out = Path(output_dir) if output_dir is not None else root / "figures"
    written = []
    for run in load_results(root):
        written.extend(write_static_figures(run, out))
    return written


def _json_for_html(runs: list[dict[str, Any]]) -> str:
    return json.dumps(runs).replace("</", "<\\/")


def generate_dashboard(results_dir: str | Path, output_path: str | Path) -> Path:
    """Generate a self-contained interactive HTML dashboard.

    The dashboard uses vanilla JavaScript and canvas elements, so it works
    offline and does not transmit experiment data anywhere.  It includes run
    selection, training curves, zeta/gate evolution, connectivity, prime-code
    heatmaps, shared-overlap heatmaps, Fisher heatmaps/spectra, and Fisher-space
    optimization trajectories when available.
    """
    runs = load_results(results_dir)
    if not runs:
        raise ValueError(f"no run result.json files found under {results_dir}")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    data = _json_for_html(runs)
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ZGNG research dashboard</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px; background: #101418; color: #e7edf3; }}
select, button {{ background: #1d2630; color: #e7edf3; border: 1px solid #526171; padding: 6px; border-radius: 4px; }}
canvas {{ background: #ffffff; border-radius: 6px; margin: 8px; max-width: 100%; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(390px, 1fr)); gap: 18px; }}
.panel {{ background: #17202a; padding: 14px; border-radius: 8px; box-shadow: 0 1px 8px #0008; }}
.metric-table td, .metric-table th {{ padding: 3px 8px; border-bottom: 1px solid #344252; text-align: right; }}
.metric-table th {{ text-align: left; color: #a9c7e8; }}
.small {{ color: #aab5c2; font-size: 0.9em; }}
</style>
</head>
<body>
<h1>ZGNG research dashboard</h1>
<div class="small">Data are embedded locally in this file. Select a run; every view updates. Heatmap colors are blue low / yellow high except Fisher entries, which use a signed red-blue scale.</div>
<p><label>Run <select id="runSelect"></select></label>
<label> Layer <select id="layerSelect"></select></label></p>
<div class="grid">
<div class="panel"><h2>Training and generalization</h2><canvas id="curves" width="720" height="420"></canvas></div>
<div class="panel"><h2>Zeta and gate evolution</h2><canvas id="zetaCurves" width="720" height="420"></canvas></div>
<div class="panel"><h2>Neural connectivity / active gates</h2><canvas id="connectivity" width="720" height="460"></canvas></div>
<div class="panel"><h2>Prime-factor representation</h2><canvas id="coefficients" width="720" height="420"></canvas></div>
<div class="panel"><h2>Prime-code neuron clusters</h2><canvas id="codeclusters" width="720" height="420"></canvas></div>
<div class="panel"><h2>Shared prime overlap</h2><canvas id="overlap" width="720" height="420"></canvas></div>
<div class="panel"><h2>Fisher information heatmap</h2><canvas id="fisher" width="720" height="520"></canvas></div>
<div class="panel"><h2>Fisher eigenvalue spectrum</h2><canvas id="eigenspectrum" width="720" height="420"></canvas></div>
<div class="panel"><h2>Optimization trajectory in Fisher coordinates</h2><canvas id="trajectory" width="720" height="420"></canvas></div>
<div class="panel"><h2>Final metrics and falsification probes</h2><div id="metrics"></div></div>
</div>
<script>
const RUNS = {data};
const runSelect = document.getElementById('runSelect');
const layerSelect = document.getElementById('layerSelect');
for (const [i, run] of RUNS.entries()) {{
  const opt = document.createElement('option');
  opt.value = i; opt.textContent = run.run_id;
  runSelect.appendChild(opt);
}}
runSelect.addEventListener('change', updateLayers);
layerSelect.addEventListener('change', update);

function color(value, min, max, signed=false) {{
  if (!isFinite(value)) return '#eeeeee';
  if (signed) {{
    const scale = Math.max(Math.abs(min), Math.abs(max), 1e-12);
    const v = value / scale;
    if (v >= 0) return `rgb(${{Math.round(255*v)}},0,${{Math.round(255*(1-v))}})`;
    return `rgb(0,${{Math.round(255*-v)}},${{Math.round(255*(1+v))}})`;
  }}
  const t = Math.max(0, Math.min(1, (value-min)/(max-min+1e-12)));
  return `rgb(${{Math.round(255*t)}},${{Math.round(220*t+20)}},${{Math.round(100*(1-t)+20)}})`;
}}
function drawHeatmap(id, matrix, signed=false) {{
  const canvas = document.getElementById(id); const ctx = canvas.getContext('2d');
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if (!matrix || !matrix.length) {{ ctx.fillStyle='#000'; ctx.fillText('No data',20,30); return; }}
  const rows = matrix.length, cols = matrix[0].length;
  const margin = 24;
  const w = (canvas.width-margin*2)/cols, h = (canvas.height-margin*2)/rows;
  let mn=Infinity, mx=-Infinity;
  for (const row of matrix) for (const v of row) {{ mn=Math.min(mn,v); mx=Math.max(mx,v); }}
  for (let i=0;i<rows;i++) for (let j=0;j<cols;j++) {{
    ctx.fillStyle=color(matrix[i][j],mn,mx,signed);
    ctx.fillRect(margin+j*w, margin+i*h, Math.ceil(w), Math.ceil(h));
  }}
  ctx.fillStyle='#000'; ctx.fillText(`min ${{mn.toExponential(2)}}  max ${{mx.toExponential(2)}}`,margin,canvas.height-6);
}}
function drawLines(id, series) {{
  const canvas=document.getElementById(id); const ctx=canvas.getContext('2d');
  ctx.clearRect(0,0,canvas.width,canvas.height);
  const margin=44;
  let xs=[], ys=[];
  for (const s of series) {{ xs.push(...s.x); ys.push(...s.y.filter(isFinite)); }}
  if (!xs.length || !ys.length) {{ ctx.fillStyle='#000'; ctx.fillText('No data',20,30); return; }}
  const xmin=Math.min(...xs), xmax=Math.max(...xs), ymin=Math.min(...ys), ymax=Math.max(...ys);
  const pad=(ymax-ymin)*0.08+1e-12;
  function X(x){{return margin+(x-xmin)/(xmax-xmin+1e-12)*(canvas.width-2*margin)}}
  function Y(y){{return canvas.height-margin-(y-ymin+pad)/(ymax-ymin+2*pad)*(canvas.height-2*margin)}}
  ctx.strokeStyle='#333'; ctx.beginPath(); ctx.moveTo(margin,margin); ctx.lineTo(margin,canvas.height-margin); ctx.lineTo(canvas.width-margin,canvas.height-margin); ctx.stroke();
  const colors=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9'];
  series.forEach((s,idx)=>{{
    ctx.strokeStyle=colors[idx%colors.length]; ctx.lineWidth=2; ctx.beginPath();
    s.x.forEach((x,i)=>{{ const y=s.y[i]; if (!isFinite(y)) return; if(i===0) ctx.moveTo(X(x),Y(y)); else ctx.lineTo(X(x),Y(y)); }}); ctx.stroke();
    ctx.fillStyle=colors[idx%colors.length]; ctx.fillText(s.name, margin+10, margin+16*idx);
  }});
  ctx.fillStyle='#000'; ctx.fillText(`y [${{ymin.toExponential(2)}}, ${{ymax.toExponential(2)}}]`, margin, canvas.height-8);
}}
function hist(run, key) {{
  return {{x: run.history.filter(r=>key in r).map(r=>r.epoch), y: run.history.filter(r=>key in r).map(r=>r[key])}};
}}
function drawConnectivity(id, gates) {{
  const canvas=document.getElementById(id); const ctx=canvas.getContext('2d');
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if (!gates || !gates.length) {{ ctx.fillStyle='#000'; ctx.fillText('No gate data',20,30); return; }}
  const layerCount=gates.length+1;
  const positions=[];
  for (let l=0;l<layerCount;l++) {{
    const rows = l===0 ? gates[0][0].length : gates[l-1].length;
    const x=50+l*(canvas.width-100)/Math.max(1,layerCount-1);
    const arr=[];
    for (let i=0;i<rows;i++) arr.push([x, 35+i*(canvas.height-70)/Math.max(1,rows-1)]);
    positions.push(arr);
  }}
  for (let l=0;l<gates.length;l++) {{
    const gate=gates[l];
    for (let post=0;post<gate.length;post++) for (let pre=0;pre<gate[post].length;pre++) {{
      const a=positions[l][pre], b=positions[l+1][post], v=gate[post][pre];
      ctx.strokeStyle=`rgba(20,80,180,${{0.04+0.75*v}})`; ctx.lineWidth=0.5+4*v;
      ctx.beginPath(); ctx.moveTo(a[0],a[1]); ctx.lineTo(b[0],b[1]); ctx.stroke();
    }}
  }}
  for (const layer of positions) for (const [x,y] of layer) {{ ctx.fillStyle='#d99000'; ctx.beginPath(); ctx.arc(x,y,7,0,2*Math.PI); ctx.fill(); }}
}}
function updateLayers() {{
  const run=RUNS[Number(runSelect.value)];
  const gates=(run.analysis && run.analysis.gates) || [];
  layerSelect.innerHTML='';
  const count=Math.max(1,gates.length);
  for (let i=0;i<count;i++) {{ const opt=document.createElement('option'); opt.value=i; opt.textContent=String(i); layerSelect.appendChild(opt); }}
  update();
}}
function update() {{
  const run=RUNS[Number(runSelect.value)];
  const layer=Number(layerSelect.value || 0);
  drawLines('curves',[{{...hist(run,'train_loss'),name:'train loss'}},{{...hist(run,'test_loss'),name:'test loss'}},{{...hist(run,'train_accuracy'),name:'train acc'}},{{...hist(run,'test_accuracy'),name:'test acc'}}]);
  drawLines('zetaCurves',[{{...hist(run,'mean_zeta_s'),name:'zeta s'}},{{...hist(run,'mean_tau'),name:'tau'}},{{...hist(run,'mean_gate'),name:'mean gate'}},{{...hist(run,'prime_density'),name:'prime density'}},{{...hist(run,'representation_cosine_stability'),name:'repr stability'}}]);
  drawConnectivity('connectivity',(run.analysis||{{}}).gates);
  drawHeatmap('coefficients',((run.analysis||{{}}).prime_coefficients||[])[layer]);
  drawHeatmap('overlap',((run.analysis||{{}}).prime_overlaps||[])[layer]);
  drawHeatmap('fisher',(run.analysis||{{}}).fisher_matrix,true);
  const ev=((run.analysis||{{}}).fisher_eigenvalues||[]).map(Math.max);
  drawLines('eigenspectrum',[{{x:ev.map((_,i)=>i), y:ev.map(v=>Math.log10(Math.max(v,1e-16))), name:'log10 eigenvalue'}}]);
  const traj=(run.analysis||{{}}).optimization_trajectory_fisher_projection||[];
  drawLines('trajectory',[{{x:traj.map(p=>p[0]||0), y:traj.map(p=>p[1]||0), name:'trajectory path (x=PC1, y=PC2)'}}]);
  const final=run.final_metrics||{{}};
  const assoc=(run.analysis||{{}}).gate_activation_association||{{}};
  const gi=(run.analysis||{{}}).gradient_interference||{{}};
  let html='<table class="metric-table">';
  const rows={{'train accuracy':final.train_accuracy,'test accuracy':final.test_accuracy,'train loss':final.train_loss,'test loss':final.test_loss,'time/epoch (s)':run.seconds_per_epoch,'parameters':run.parameter_count,'active parameters':run.active_parameter_count,'best test accuracy':run.best_test_accuracy,'mean grad cosine':gi.mean_cosine,'negative grad fraction':gi.negative_fraction,...assoc}};
  for (const [k,v] of Object.entries(rows)) html+=`<tr><th>${{k}}</th><td>${{(typeof v==='number')?Number(v).toPrecision(5):v}}</td></tr>`;
  html+='</table><p class="small">Null percentiles above 0.95 would be suggestive but not proof of meaningful prime/activation associations; inspect multiple seeds before interpreting.</p>';
  document.getElementById('metrics').innerHTML=html;
}}
updateLayers();
</script>
</body>
</html>"""
    output.write_text(html, encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ZGNG dashboard and static figures")
    parser.add_argument("results_dir")
    parser.add_argument("output_html")
    parser.add_argument("--figures", default=None)
    args = parser.parse_args()
    write_all_static_figures(args.results_dir, args.figures)
    path = generate_dashboard(args.results_dir, args.output_html)
    print(path)


if __name__ == "__main__":
    main()
