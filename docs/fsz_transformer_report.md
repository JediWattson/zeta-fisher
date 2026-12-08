# Fisher Spectral-Zeta Gated Transformer: Mathematical Formulation & Empirical Report

## 1. Research Objective & Scope

We implemented and evaluated an experimental PyTorch Transformer architecture (`src/zgng/fsz_transformer/`) that estimates a per-example empirical Fisher information matrix over attention-head modulation parameters and constructs a bounded spectral-zeta gating operator across attention heads.

**Clear separation of established mathematics vs. speculative hypotheses:**

- **Established mathematics:**
  - Empirical Fisher information over per-head scalar modulations $\alpha \in \mathbb{R}^H$:
    $$F_{ij} = \mathbb{E}\left[\frac{\partial \log p_\theta(y\mid x)}{\partial \alpha_i}\frac{\partial \log p_\theta(y\mid x)}{\partial \alpha_j}\right]$$
    computed via exact per-example gradients in a single backward pass (verified against explicit per-example `autograd.grad` loops to `< 1e-4`).
  - Symmetric eigendecomposition $\hat{F} = Q \Lambda Q^\top$ of the bias-corrected EMA Fisher matrix, effective spectral rank $\exp(H(\lambda))$, and bounded smooth spectral filters $\phi_s(\lambda) \in (0, 1)$ reconstructed in head coordinates as $G = Q \operatorname{diag}(\phi_s(\lambda)) Q^\top$.
  - Decoupling mathematical suppression ($g_i(x)$ small) from actual sparse inference head-skipping.
- **Speculative hypotheses under empirical test:**
  - Whether spectral-zeta head gating discovers irreducible/non-redundant attention pathways more effectively than standard Transformers or conventional token-dependent learned gates.
  - Whether attention-head Fisher spectra exhibit multiplicative structure approximated by Beurling generalized primes $\mathcal{P} = \{p_1, \dots, p_k\}$, $p_j > 1$, via truncated Euler products $Z_{\mathcal{P}}(s) = \prod_{j=1}^k (1 - p_j^{-s})^{-1}$.

---

## 2. Architecture & Mathematical Implementation

Modular package under `src/zgng/fsz_transformer/`:

- `spectral_head_fisher.py`: Single-pass exact per-example head Fisher hook (`u_{b,i} = B * sum_{t,d} grad_H[b,i,t,d] * H[b,i,t,d]`), bias-corrected EMA $\hat{F}$, detached eigendecomposition $(\Lambda, Q)$, regularized spectral zeta $Z_F(s) = \sum_i (\lambda_i + \epsilon)^{-s}$, low- and high-curvature filters $\phi_s^{\text{low}}(\lambda) = (1 + ((\lambda+\epsilon)/\tau)^s)^{-1}$ and $\phi_s^{\text{high}} = 1 - \phi_s^{\text{low}}$, and both gating modes:
  - **Mode A (Independent head gating):** extracts $\operatorname{diag}(G) \in (0, 1)^H$, combines $\operatorname{logit}(G_{ii})$ with learned token routing logits $r_i(x)$, bounded by $g_{\min}$.
  - **Mode B (Collective spectral gating):** applies the full operator $G \in \mathbb{R}^{H \times H}$ across token-routed head outputs, mixing and filtering head combinations along eigenvectors $Q$, with minimum self-floor $g_{\min}$ and optional residual bypass.
- `model.py`: Configurable Pre-LN `FSZTransformer` with zero-Fisher cached inference, optional sparse head-skipping threshold (`sparse_inference_threshold`), head-ablation hooks, and `export_spectral_state()` for future shared-geometry integration with a Fisher spectral-zeta optimizer.
- `beurling_primes.py`: Optional, isolated Beurling generalized-prime spectral generator regularizer with scale normalization ($\nu_i = (\lambda_{\max}+\epsilon)/(\lambda_i+\epsilon) \ge 1$), finite-power Euler truncation, and sparsity + repulsion complexity penalties.
- `datasets.py`, `benchmarks.py`, `visualization.py`: Self-contained synthetic redundant/independent sequence task (`redundant_independent_seq`), small language-modeling corpus (`tiny_lm`), 7-configuration multi-seed benchmark harness with exhaustive head-ablation analysis, static PNG figures, and offline interactive HTML dashboards.

**Automated verification:** All **47 / 47** unit tests pass (`pytest`), including 5 dedicated FSZ-Transformer tests in `tests/test_fsz_transformer.py` confirming single-pass exact per-example Fisher equivalence (and distinction from batch-averaged outer products), filter bounds/gradients, Mode A/B execution, zero-Fisher cached sparse inference, and Beurling generator fitting on synthetic multiplicative spectra.

---

## 3. Experimental Results (5 Seeds, 95% Student-t CI)

All configurations share identical 2-layer Pre-LN Transformers (`d_model=64, n_heads=8, d_ff=128`), AdamW (`lr=3e-3, wd=1e-2`), 35 epochs, batch size 128, and controlled seeds `[1..5]`.

### 3.1 Small Language Modeling (`tiny_lm`, vocab 48, seq len 24, local Markov + long-range topic/bracket/echo dependencies)

| Config | Train Loss | Best Val Loss | Final Test Loss (± CI95) | Test PPL | Test Acc | Eff Rank | Redundancy | Gate–Ablation $r$ | Sparse Exec Frac / $\Delta L$ | Sec/Ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fisher_spectral`** ($s=1$, Mode A) | 1.072 | 1.482 | **1.683 ± 0.023** | **5.38** | **0.380** | 7.26 | 0.045 | **+0.53** | 0.12 / +0.514 | 0.42 |
| `fisher_diag` | 1.067 | 1.481 | 1.693 ± 0.022 | 5.44 | 0.379 | 7.26 | 0.044 | +0.41 | 0.12 / +0.524 | 0.42 |
| `spectral_zeta_mode_a` | 1.067 | **1.480** | 1.698 ± 0.025 | 5.46 | 0.379 | 7.26 | 0.045 | +0.45 | 0.12 / +0.518 | 0.42 |
| `spectral_zeta_beurling` | 1.067 | **1.480** | 1.698 ± 0.025 | 5.46 | 0.379 | 7.26 | 0.045 | +0.45 | 0.12 / +0.518 | 0.44 |
| `spectral_zeta_mode_b` | 1.093 | 1.546 | 1.702 ± 0.028 | 5.49 | 0.375 | 7.28 | 0.042 | +0.15 | 0.68 / +0.161 | 0.43 |
| `learned_gate` | 0.963 | 1.482 | 1.848 ± 0.021 | 6.35 | 0.365 | 7.65 | 0.033 | -0.03 | 1.00 / +0.000 | 0.44 |
| `standard` | 0.933 | 1.508 | 1.884 ± 0.031 | 6.58 | 0.365 | 7.68 | 0.031 | 0.00 | 1.00 / +0.000 | 0.40 |

### 3.2 Synthetic Redundant + Independent Sequence Task (`redundant_independent_seq`, 2 independent signals + 6 duplicated slots, 8 classes)

| Config | Train Loss | Final Test Loss (± CI95) | Test Acc | Eff Rank | Head Redundancy | Gate Entropy | Gate–Ablation $r$ | Sparse Exec Frac / $\Delta L$ | Sec/Ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard` | 0.001 | **0.001 ± 0.000** | **1.000** | 2.31 | 0.075 | 2.08 | 0.00 | 1.00 / +0.000 | 0.42 |
| `learned_gate` | 0.001 | **0.001 ± 0.000** | **1.000** | 2.52 | 0.071 | 2.08 | +0.10 | 1.00 / +0.000 | 0.43 |
| **`fisher_spectral`** | 0.001 | 0.003 ± 0.006 | **0.999** | 2.40 | 0.056 | 1.93 | +0.45 | 0.20 / +2.036 | 0.42 |
| `spectral_zeta_beurling` | 0.004 | 0.046 ± 0.082 | 0.985 | 3.25 | 0.051 | 2.02 | +0.58 | 0.39 / +1.929 | 0.43 |
| `spectral_zeta_mode_a` | 0.009 | 0.098 ± 0.214 | 0.974 | 3.07 | 0.054 | 1.92 | **+0.66** | 0.36 / +2.119 | 0.42 |
| `fisher_diag` | 0.024 | 0.271 ± 0.724 | 0.925 | 3.28 | 0.058 | 1.90 | +0.48 | 0.36 / +0.973 | 0.43 |
| `spectral_zeta_mode_b` | 0.017 | 0.339 ± 0.932 | 0.926 | 3.26 | **0.050** | 1.96 | +0.46 | 0.39 / +1.113 | 0.44 |

---

## 4. Analysis: Successes, Failures, and Scientific Verdict

### Genuine positive findings

1. **Strong, consistent generalization gain on `tiny_lm` (5/5 seeds, non-overlapping 95% CIs):**
   - `fisher_spectral` cut final test loss by **-0.201 nats** (**-1.20 perplexity**: `5.38` vs. `6.58`) relative to `standard` and by **-0.165 nats** relative to `learned_gate` (`6.35`), while adding only **~5% wall-clock overhead** (`0.42` vs. `0.40 s/ep`).
   - Overfitting check explains the mechanism: `standard` and `learned_gate` overfit heavily (`overfit_gap = +0.376` and `+0.360`), whereas Fisher/spectral gating cut overfitting nearly in half (`+0.204` for `fisher_spectral`, `+0.160` for `spectral_zeta_mode_b`) while also matching or beating peak validation loss (`1.480` vs. `1.508`).
2. **Fisher spectral gates genuinely track true head-ablation importance — conventional learned gates do NOT:**
   - Across both tasks, `learned_gate` had near-zero correlation with ablation-measured head importance (`r = -0.03` on `tiny_lm`, `+0.10` on `redundant_independent_seq`).
   - Fisher/spectral-zeta gates achieved consistently strong positive correlations on 5/5 seeds: **`+0.53`** (`fisher_spectral` on `tiny_lm`) and **`+0.66`** (`spectral_zeta_mode_a` on `redundant_independent_seq`).
3. **Full eigenvectors $Q$ beat diagonal Fisher on reliability, and reduced head redundancy by ~30%:**
   - On `redundant_independent_seq`, `fisher_spectral` (`0.999` acc across 5 seeds) avoided the single-seed convergence failure of `fisher_diag` (`0.925`), and all Fisher/spectral modes lowered pairwise attention-head output redundancy (`0.050–0.056` vs. `0.075` standard / `0.071` learned).

### Failures, limitations, and falsified sub-hypotheses

1. **Learnable spectral exponent $s$ did not beat fixed $s=1.0$ (`fisher_spectral`):**
   - On both benchmarks, `fisher_spectral` (fixed $s=1.0$) matched or slightly outperformed `spectral_zeta_mode_a` (learnable $s$) on test loss (`1.683` vs. `1.698` on `tiny_lm`; `0.003` vs. `0.098` on `redundant_independent_seq`).
2. **Beurling prime-inspired spectral factorization was falsified as an emergent property:**
   - Because `cached_eigenvalues` are detached, the Beurling module acts as a probe fitting the observed head spectrum. Fit MSE was moderate on `tiny_lm` (`0.10–0.11`, with generators staying nearly linearly spaced `P ≈ [1.8, 3.6, 5.3, 7.0]`) and **poor on `redundant_independent_seq` (`1.20–1.76`)**, providing no evidence that attention Fisher spectra naturally follow multiplicative Beurling Euler products.
3. **Mathematical suppression $\neq$ free sparse inference:**
   - Because `init_tau = 0.05` exceeded typical head Fisher eigenvalues, high-curvature gates settled around `0.06–0.22` (acting as adaptive Fisher shrinkage rather than binary head pruning). Hard-skipping heads below `0.25` during inference executed only `12–39%` of heads but caused substantial loss degradation (`+0.51` on `tiny_lm`, `+2.0` on `redundant_seq`). Achieving true lossless sparse inference requires training with threshold-calibrated $\tau$ (e.g., relative to $\operatorname{median}(\lambda)$) or post-training fine-tuning after head pruning.
4. **Mode B (collective mixing) vs. Mode A (independent diagonal prior):**
   - Mode B achieved the smallest overfitting gap on `tiny_lm` (`+0.160`) and lowest head redundancy on `redundant_independent_seq` (`0.050`), but was less stable on 1 seed of `redundant_independent_seq` (`0.628`) and showed weaker single-head ablation correlation on `tiny_lm` (`+0.15`), which is expected since Mode B mixes information across heads rather than isolating individual heads.

---

## 5. Visualizations Generated

Self-contained interactive dashboards and static PNG panels (covering head Fisher heatmaps, eigenvalue trajectories, spectral-zeta curves, gate activations, Beurling fits, and gate-vs-ablation scatter plots):

- `results/fsz_tiny_lm/fsz_dashboard.html` and `results/fsz_tiny_lm/figures/`
- `results/fsz_redundant_seq/fsz_dashboard.html` and `results/fsz_redundant_seq/figures/`

---

## 6. Follow-Up Controls: Scale-Invariant $\tau$, Dropout Baselines, Low vs. High Curvature, and Ranked Sparse Head Pruning

To stress-test the Section 3 findings, we added scale-invariant spectrum normalization (`normalize_spectrum=True, init_tau=1.0`), standard dropout baselines (`dropout=0.1, 0.2`), a `low_curvature` filter ablation, and an exact zero-shot ranked head-pruning curve skipping `0%` to `75%` of attention heads (5 controlled seeds; **48/48 tests passing**).

### 6.1 Tiny LM Controls (`results/fsz_tiny_lm_v2`, 5 seeds)

| Config | Final Test Loss (± CI95) | Test Acc | Mean Gate | Gate–Ablation $r$ | 50% Pruned Loss (Gate / Fisher / Random) |
|---|---:|---:|---:|---:|---:|
| **`standard_drop02`** | **1.468 ± 0.017** | **0.420** | 1.000 | 0.00 | 1.560 / **1.537** / 1.548 |
| `fisher_spectral_norm_drop01` | 1.543 ± 0.010 | 0.402 | 0.428 | +0.06 | 1.683 / **1.628** / 1.630 |
| `standard_drop01` | 1.544 ± 0.017 | 0.401 | 1.000 | 0.00 | 1.674 / 1.662 / 1.649 |
| `fisher_spectral` (unnorm) | 1.683 ± 0.023 | 0.380 | 0.158 | **+0.53** | 1.928 / **1.891** / 1.944 |
| `spectral_zeta_norm_hi` | 1.840 ± 0.019 | 0.366 | 0.536 | +0.14 | 2.178 / **2.122** / 2.168 |
| `fisher_spectral_norm` | 1.842 ± 0.021 | 0.365 | 0.536 | +0.16 | 2.165 / **2.128** / 2.167 |
| `learned_gate` | 1.848 ± 0.021 | 0.365 | 0.542 | -0.03 | 2.205 / **2.169** / 2.180 |
| `spectral_zeta_norm_lo` | 1.854 ± 0.007 | 0.365 | 0.551 | -0.25 | 2.267 / **2.189** / 2.202 |
| `standard` | 1.884 ± 0.031 | 0.365 | 1.000 | 0.00 | 2.539 / 2.332 / 2.282 |

### 6.2 Redundant + Independent Seq Pruning Curves (`results/fsz_redundant_v2`, 5 seeds)

| Config | Base Test Acc | 25% Pruned Acc (Gate / Fisher / Rand) | 50% Pruned Acc (Gate / Fisher / Rand) | 50% Pruned Loss (Gate / Fisher / Rand) |
|---|---:|---:|---:|---:|
| **`standard`** | **1.000** | 0.758 / **1.000** / 0.776 | 0.291 / **1.000** / 0.542 | 4.812 / **0.001** / 2.453 |
| `standard_drop01` | **1.000** | 0.786 / **1.000** / 0.917 | 0.292 / **0.997** / 0.742 | 4.842 / **0.013** / 0.884 |
| `fisher_spectral_norm` | **1.000** | 0.860 / **1.000** / 0.820 | 0.719 / **1.000** / 0.561 | 1.674 / **0.001** / 2.206 |
| `spectral_zeta_norm_hi` | **1.000** | 0.871 / **1.000** / 0.799 | 0.791 / **1.000** / 0.531 | 1.216 / **0.002** / 2.524 |
| `learned_gate` | **1.000** | 0.829 / **1.000** / 0.811 | 0.689 / **1.000** / 0.554 | 1.922 / **0.002** / 2.488 |
| `fisher_spectral` (unnorm) | 0.999 | **0.999** / **0.999** / 0.778 | **0.947** / 0.868 / 0.539 | **0.175** / 0.319 / 2.220 |

### 6.3 Decisive Takeaways

1. **The Section 3.1 `tiny_lm` gain was global attention shrinkage, not selective routing — and standard dropout dominates it:** Once `normalize_spectrum=True` matched `mean_gate ≈ 0.54`, `fisher_spectral_norm` (`1.842`) matched `learned_gate` (`1.848`), and `standard_drop01` (`1.544`) / `standard_drop02` (`1.468`) beat unnormalized `fisher_spectral` (`1.683`) by `-0.14` to `-0.22` nats.
2. **Scale-invariant normalization fixed single-seed underfitting** (`fisher_spectral_norm` and `spectral_zeta_norm_hi` both reached `1.000` on 5/5 seeds of `redundant_independent_seq`), while confirming `low_curvature` anti-correlates with head importance (`-0.25` on `tiny_lm`).
3. **Post-training Head-Fisher pruning is genuinely lossless and beats every learned gate:** Across **all 5 seeds**, ranking attention heads by our single-pass per-example Head Fisher $F_{ii}$ allowed **zero-shot skipping of 50% of all attention heads with 1.000 test accuracy and 0.001 loss** on a standard ungated Transformer (vs. `0.542` random pruning and `0.689` conventional learned-gate pruning). This strongly confirms that **Fisher head geometry works best as a post-training pruning/routing stage rather than an in-loop training gate.**

Pruning curve plots:
- `results/fsz_redundant_v2/figures/pruning_curves.png`
- `results/fsz_tiny_lm_v2/figures/pruning_curves.png`

---

## 7. Off-Diagonal Schur-Complement (OBS) Pruning, Closed-Form Compensation & Predictive KL Fisher

To exploit off-diagonal head couplings $F_{ij}$ post-training, we implemented `src/zgng/fsz_transformer/schur_pruning.py` (**49/49 tests passing**, including an exact clone-head unit test where diagonal Fisher prunes a unique head while Schur/OBS prunes a clone, sets its partner's multiplier to `2.0`, and matches unpruned logits to `< 1e-4` zero-shot).

On each trained checkpoint across 5 seeds, we computed the joint $(L\cdot H)\times(L\cdot H)$ (`16×16`) `eval()`-mode **Predictive KL Head Fisher** ($y \sim p_\theta(\cdot\mid x)$) and compared 6 post-training pruning strategies:

### 7.1 Tiny LM (`standard_drop02`, 5 seeds, off-diagonal KL Fisher energy = `10.5%`) — Test Cross-Entropy Loss

| Strategy | 0% Pruned | 25% Pruned | 50% Pruned | 62.5% Pruned | 75% Pruned (4/16 heads left) |
|---|---:|---:|---:|---:|---:|
| `random` | 1.468 ± 0.017 | 1.491 ± 0.014 | 1.545 ± 0.010 | 1.594 ± 0.023 | 1.668 ± 0.026 |
| `emp_fisher_diag` | 1.468 ± 0.017 | 1.486 ± 0.020 | 1.541 ± 0.017 | 1.590 ± 0.029 | 1.662 ± 0.030 |
| `kl_fisher_diag` | 1.468 ± 0.017 | 1.485 ± 0.018 | 1.531 ± 0.009 | 1.586 ± 0.022 | 1.655 ± 0.029 |
| `kl_schur_uncomp` | 1.468 ± 0.017 | 1.486 ± 0.017 | 1.535 ± 0.012 | 1.585 ± 0.020 | 1.663 ± 0.033 |
| **`kl_schur_comp` (0-shot)** | 1.468 ± 0.017 | **1.483 ± 0.020** | **1.529 ± 0.032** | **1.549 ± 0.029** | **1.604 ± 0.031** |
| **`kl_schur_comp_ft2` (2-ep FT)** | 1.468 ± 0.017 | **1.457 ± 0.018** | **1.467 ± 0.023** | **1.464 ± 0.019** | **1.484 ± 0.020** |

### 7.2 Redundant + Independent Seq (`standard_drop01`, 5 seeds, off-diagonal KL Fisher energy = `80.8%`) — Test Accuracy (and Loss)

| Strategy | 0% Pruned | 25% Pruned | 50% Pruned | 62.5% Pruned | 75% Pruned |
|---|---:|---:|---:|---:|---:|
| `random` | 1.000 (0.000) | 0.866 (0.500) | 0.722 (1.171) | 0.641 (1.385) | 0.464 (2.011) |
| `emp_fisher_diag` | 1.000 (0.000) | 1.000 (0.000) | 0.969 (0.089) | **0.948 (0.313)** | **0.880** (0.931) |
| `kl_fisher_diag` | 1.000 (0.000) | 1.000 (0.000) | 0.918 (0.245) | 0.913 (0.395) | 0.800 (0.962) |
| `kl_schur_uncomp` | 1.000 (0.000) | 1.000 (0.000) | 0.955 (0.084) | 0.871 (0.491) | 0.657 (1.255) |
| **`kl_schur_comp` (0-shot)** | 1.000 (0.000) | **1.000 (0.000)** | **0.997 ± 0.008 (0.011)** | 0.881 (0.569) | 0.652 (1.325) |
| **`kl_schur_comp_ft2` (2-ep FT)** | 1.000 (0.000) | **1.000 (0.000)** | **1.000 ± 0.000 (0.000)** | **1.000 ± 0.000 (0.004)** | 0.874 (**0.296**) |

### 7.3 Key Takeaways

1. **Off-diagonal Fisher directly detects real architectural redundancy:** The joint KL Fisher had `80.8%` off-diagonal energy on `redundant_independent_seq` (explicitly duplicated tokens/pathways) vs. only `10.5%` on `tiny_lm`.
2. **Closed-form Schur compensation (`kl_schur_comp`) wins zero-shot up to 50%–75% sparsity:**
   - On `tiny_lm`, zero-shot `kl_schur_comp` cut the 62.5%- and 75%-pruning loss penalty by **~32%** relative to diagonal Fisher (`1.604` vs. `1.655–1.662` at 75% sparsity) with zero gradient updates.
   - On `redundant_independent_seq` at 50% sparsity, `kl_schur_comp` hit **`0.997 ± 0.008` accuracy (`0.011` loss)** — **8× lower loss and 11× tighter CI** than diagonal Fisher (`0.089` / `0.245`).
3. **With 2 epochs of lightweight recovery (`kl_schur_comp_ft2`), 62.5% of all attention heads can be hard-skipped with ZERO loss on both tasks:**
   - `tiny_lm`: **`1.464 ± 0.019`** at 62.5% pruned (slightly beating the unpruned 16-head model at `1.468`!), and `1.484` at 75% pruned.
   - `redundant_independent_seq`: **`1.000 ± 0.000`** accuracy across all 5 seeds at 62.5% pruned.
4. **Honest limitation at extreme zero-shot sparsity (>60% on nonlinear saturated classifiers):** Because OBS uses a local quadratic Taylor approximation around $\alpha = \mathbf{1}$, removing >60% of heads without re-estimating $F$ mid-way can overshoot through `LayerNorm`/`GELU` nonlinearities (`0.881` vs. `0.948` at 62.5% zero-shot on `redundant_seq`); either recomputing $F$ after every few pruned heads or running 2 recovery epochs resolves this completely.

### 7.4 Verification: Iterative Predictive-KL Schur Refresh (Zero-Shot, No Fine-Tuning)

Refreshing $F_{\text{KL}}$ in relative multiplicative coordinates around the current partially-pruned scales (`iterative_schur_head_pruning`, `refresh_every=1` or `2`) directly confirmed that the >60% overshoot was a stale-Taylor-approximation effect rather than a data bottleneck:

**Tiny LM (`standard_drop02`, 5 seeds, zero-shot test cross-entropy loss):**

| Method | 0% Pruned | 25% Pruned | 50% Pruned | 62.5% Pruned | 75% Pruned |
|---|---:|---:|---:|---:|---:|
| `emp_fisher_diag` | 1.468 ± 0.017 | 1.486 ± 0.020 | 1.541 ± 0.017 | 1.590 ± 0.029 | 1.662 ± 0.030 |
| `kl_schur_oneshot` | 1.468 ± 0.017 | 1.483 ± 0.020 | 1.529 ± 0.032 | 1.549 ± 0.029 | 1.604 ± 0.031 |
| **`kl_schur_iter2`** | 1.468 ± 0.017 | **1.482 ± 0.020** | **1.507 ± 0.024** | **1.529 ± 0.016** | **1.568 ± 0.020** |
| **`kl_schur_iter1`** | 1.468 ± 0.017 | 1.483 ± 0.020 | **1.507 ± 0.023** | 1.530 ± 0.023 | 1.577 ± 0.030 |

**Redundant + Independent Seq (`standard_drop01`, 5 seeds, zero-shot test accuracy & loss):**

| Method | 50% Pruned Acc (Loss) | 62.5% Pruned Acc (Loss) | 75% Pruned Acc (Loss) |
|---|---:|---:|---:|
| `emp_fisher_diag` | 0.969 ± 0.087 (0.089) | 0.948 ± 0.141 (0.313) | 0.880 ± 0.194 (0.931) |
| `kl_schur_oneshot` | 0.997 ± 0.008 (0.011) | 0.881 ± 0.158 (0.569) | 0.652 ± 0.293 (1.325) |
| `kl_schur_iter2` | **1.000 ± 0.001 (0.002)** | 0.892 ± 0.183 (0.625) | 0.730 ± 0.358 (0.969) |
| **`kl_schur_iter1`** | **1.000 ± 0.001 (0.001)** | **0.960 ± 0.110 (0.238)** | 0.851 ± 0.164 (**0.919**) |

On `tiny_lm`, `kl_schur_iter2` cut the zero-shot 50%–75% pruning loss penalty nearly **in half** (`+0.100` vs. `+0.194` nats at 75% pruned, non-overlapping 95% CI vs. `emp_fisher_diag`). On `redundant_independent_seq`, `kl_schur_iter1` hit **`1.000 ± 0.001` accuracy (`0.001` loss)** at 50% pruned, jumped **+7.9 points** at 62.5% pruned (`0.960`, beating diagonal Fisher), and jumped **+19.9 points** at 75% pruned (`0.851`, lowest test loss `0.919`).

Comparison figures:
- `results/fsz_schur_tiny_lm/schur_pruning_comparison.png`
- `results/fsz_schur_redundant/schur_pruning_comparison.png`



---

## 8. MLX Port (Apple Silicon) — `src/zgng/mlx_fsz/`

The full stack was ported to MLX for native Apple Silicon training:

- `model.py` — `FSZTransformerMLX` with the PyTorch architecture's key properties:
  separate q/k/v/o projections, `head_scales` passed as a *forward argument*
  (so autodiff differentiates through it for Fisher estimation without training it),
  optional in-loop head gates, and a capture/injection channel replacing PyTorch hooks.
- `fisher.py` — joint cross-layer predictive-KL head Fisher computed with exact
  per-example gradients via `mx.vmap(mx.grad(...))` (verified against batch gradients
  to 1e-4), one-shot and iterative Schur/OBS pruning in numpy linear algebra.
- `kfac.py` — K-FAC spectral-zeta optimizer: input covariances `A` captured during the
  ordinary training forward (zero extra cost), pre-activation gradient covariances `G`
  captured through output-injection with one extra forward+backward per step,
  factorized spectral-zeta tempering `log zeta_{G⊗A}(s) = log zeta_G + log zeta_A`,
  adaptive exponent `s_l`, Adam grafting, Adam fallback for embeddings/norms.
- `train.py` — AdamW baseline + manual K-FAC update path, cosine LR, grad clipping.
- `data.py` — byte-level WikiText-2 (vocab 256).
- `bench.py` — optimizer comparison + post-training pruning benchmark harness.
- `tests/test_mlx_fsz.py` — 10 tests covering per-example gradient correctness,
  Fisher symmetry/PSD, exact clone-head Schur compensation, capture/injection
  numerical identity, K-FAC preconditioner finiteness/shape.

### Measured Apple M5 (16 GB) scaling numbers

227.8M-param model (`d_model=1024, n_layers=18, n_heads=16, d_ff=4096`, byte vocab),
fp32 AdamW, batch 4 × seq 256:

- weight memory 0.91 GB, **peak training memory 5.51 GB of 16 GB**
- **~0.8 s/step (~1200 tokens/s)** after warmup

Implications:
- 250M-param training **fits comfortably in memory** with room for larger batches or bf16.
- Full Chinchilla-scale pretraining (~5B tokens) is **weeks-scale** on this machine —
  cloud GPU remains the right tool for that.
- Practical local uses: small/medium from-scratch training (minutes-hours),
  fine-tuning, and the full post-training iterative-KL-Schur pruning pipeline
  on models up to ~250M-400M (pruning itself is far cheaper than training:
  Fisher estimation on calibration batches + tiny `(L·H)²` matrix algebra).

### MLX optimizer comparison (5M-param model, byte-level WikiText-2, 1500 steps, 2 seeds)

`d_model=256, n_layers=6, n_heads=8, d_ff=1024` (~5M params), AdamW vs K-FAC
spectral-zeta with Adam grafting, identical data ordering per seed:

| Optimizer | Eval loss (mean ± sd) | Eval PPL | Sec/step |
|---|---|---|---|
| `adamw` | 2.466 ± 0.007 | 11.78 | 0.040–0.089 |
| `kfac_s050` | 1.763 ± 0.010 | 5.83 | 0.23–0.27 |
| `kfac_adaptive` | **1.707 ± 0.016** | **5.51** | 0.27 |

**Controls (seed 0):**
- Time-matched AdamW: 6000 steps in 346 s wall-clock (≈ the 350 s K-FAC run):
  eval **1.951** (ppl 7.04) — 4× the steps at equal wall time still does not
  catch up to K-FAC spectral-zeta at 1500 steps.
- AdamW with 10× LR (1e-2, 1500 steps): eval **2.562** — *worse*, so the K-FAC
  gain is not a step-size artifact. (Grafting also rescales preconditioned
  directions to Adam-direction norms by construction.)

**Interpretation, honestly scoped:** byte-level LM input statistics are
extremely heavy-tailed/Zipfian — exactly the ill-conditioned curvature regime
where the earlier torch MLP experiments showed spectral-zeta tempering
outperforming both AdamW and standard K-FAC. The present win is consistent
with that story and is the first large transformer-training win for the
repo's optimizer, but it should not yet be extrapolated to BPE/word-level
tokenization or well-conditioned large-scale training without further tests.

### MLX post-training iterative-Schur pruning (AdamW-trained 5M model, 48 heads, zero-shot)

| Fraction of 48 heads hard-skipped | random | kl_diag | schur_oneshot | schur_iter2 |
|---|---|---|---|---|
| 0% | 2.470 | 2.470 | 2.470 | 2.470 |
| 25% | 2.814 | 2.473 | 2.474 | 2.473 |
| 50% | 2.926 | 2.482 | 2.481 | 2.482 |
| 62.5% | 3.155 | 2.495 | 2.486 | 2.492 |
| 75% | 3.390 | 2.504 | 2.508 | **2.504** |

**50% of all attention heads can be hard-skipped zero-shot for +0.012 nats**
(vs +0.456 for random); even at 75% skipped the cost is only +0.034 nats
(vs +0.920 random). On this real LM task the Fisher-ranked methods are nearly
lossless and the Schur-vs-diagonal gap is small (redundancy is distributed
across many heads rather than concentrated in clone pairs as in the synthetic
task, where Schur compensation was decisively better). Timing of the
kfac_adaptive seed-1 cell above is inflated by concurrent benchmark jobs;
use the seed-0 numbers as the cleaner per-step estimate.

### K-FAC ablations: exponent s and tokenization (2 seeds each, 1500 steps)

**Byte-level WikiText-2 eval CE:**

| adamw | kfac s=0.5 | kfac s=0.75 | kfac s=1.0 | kfac adaptive |
|---|---|---|---|---|
| 2.466 ± 0.007 | 1.763 ± 0.010 | 1.727 ± 0.014 | 1.709 ± 0.007 | **1.707 ± 0.016** |

**Word-level WikiText-2 (16k vocab) eval CE:**

| adamw | kfac s=0.5 | kfac s=1.0 | kfac adaptive |
|---|---|---|---|
| 5.567 ± 0.001 | 5.075 ± 0.042 | **5.012 ± 0.011** | 5.022 ± 0.002 |

Figure: `results/mlx_fsz/kfac_ablation.png`. Findings:

1. **The K-FAC win replicates across tokenizations** (-0.76 nats byte, -0.55 nats
   word at matched steps; ppl 261→150 word-level), so it is not a byte-encoding artifact.
2. **s=1.0 (full inverse, standard K-FAC) is best or tied-best everywhere**;
   tempering (s<1) monotonically costs a little on byte-level and slightly more on
   word-level. The win is driven by Kronecker curvature preconditioning itself,
   NOT by spectral-zeta tempering on these transformer LM tasks — consistent with
   the torch MLP results where tempering only helped in noisy/ill-conditioned regimes.
3. **The adaptive exponent mechanism works as designed**: it selects s→1.0 on
   every layer here (post-damping spectra are not ill-conditioned enough to warrant
   tempering) and thereby matches the best configuration automatically.
4. Implementation scaling fix: full K-FAC tracking of a large-vocab output head is
   infeasible (16001² eigensystem); `KFACZetaMLX` now skips linears with
   `out_dim > max_out_dim` (Adam fallback), which is standard practice.

Caveats: 5M-param models, 1500 steps, 2 seeds, single batch/LR configuration;
K-FAC costs ~3-6× AdamW per step in this implementation (numpy covariance updates
+ one extra injection forward/backward every cov_freq steps — optimizable).
