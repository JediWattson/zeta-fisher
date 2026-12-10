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
  ordinary training forward (zero extra cost), exact pre-activation cotangents
  captured by custom linear VJPs during the ordinary training backward (zero extra
  passes), scale-matched relative damping (`d_a = damping * mean(eig_A)`,
  `d_g = damping * mean(eig_G)`, default `0.05`), factorized spectral-zeta tempering
  `log zeta_{G⊗A}(s) = log zeta_G + log zeta_A`, adaptive exponent `s_l`, Adam
  grafting, Adam fallback for embeddings/norms, and GPU-precomputed preconditioner
  matrices `P_a, P_g` refreshed every `eig_freq` steps. Covariance outer products
  are accumulated with CPU float32 matmuls because the MLX GPU fp32 matmul path
  loses roughly 1e-3 relative accuracy on these shapes.
- `train.py` — 2D-only decoupled AdamW baseline (`bias_correction=True`) + manual
  K-FAC update path with matched zero-based cosine LR schedule and grad clipping.
- `data.py` — byte-level WikiText-2 (vocab 256) and 16k-vocab word-level WikiText-2.
- `bench.py` — optimizer comparison + post-training pruning benchmark harness.
- `tests/test_mlx_fsz.py` — 18 tests covering per-example gradient correctness,
  Fisher symmetry/PSD, exact clone-head Schur compensation, capture/injection
  numerical identity, exact custom-VJP parameter gradients and cotangents,
  covariance scaling/EMA initialization, relative damping and GPU preconditioner
  exactness, 2D-only AdamW parity, input-only whitening control behavior, and
  K-FAC preconditioner finiteness/shape.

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

### Corrected MLX optimizer comparison (5M-param model, byte-level WikiText-2, 1500 steps, 2 seeds)

The optimizer numbers originally reported here were **wrong** for two independent
reasons. First, output injection replaced all tracked linear outputs at once, so
downstream injections severed autodiff paths; in byte-level runs every non-head
`G` covariance was exactly zero. Second, the MLX AdamW baseline used MLX's
nonstandard `bias_correction=False` default (and decayed 1D LayerNorm/bias
parameters). Furthermore, an intermediate fix with fixed absolute damping
(`damping=3e-3`) suffered a 100×–1,000× effective-damping confound between full
K-FAC (`d_a/a_mean ≈ 5×–58×`, `d_g/g_mean ≈ 5×–332×` by step 250) and the
`G = I` input-whitening control (`d_a/a_mean ≈ 0.055`), artificially collapsing
upper layers of full K-FAC back toward Adam and forcing `s → 1.0`.

Corrected runs below use exact custom-VJP cotangent capture, mean-loss-rescaled
`G` covariances, proper covariance-EMA initialization/bias correction,
scale-matched relative damping (`damping=0.05`), GPU-precomputed `P_a, P_g`
preconditioners, 2D-only decoupled AdamW with `bias_correction=True`, matched
zero-based LR scheduler indexing, `cov_freq=1`, and strictly non-concurrent
execution for clean timings.

`d_model=256, n_layers=6, n_heads=8, d_ff=1024` (~5M params), identical data
ordering per seed:

| Optimizer | Eval loss (mean ± sd) | Eval PPL | Clean sec/step | Wall time (1500 steps) |
|---|---|---|---|---|
| `adamw` | 1.658 ± 0.009 | 5.25 | 0.042 | ~63 s |
| `input_white_s100` | 1.487 ± 0.010 | 4.43 | 0.095 | ~143 s |
| `kfac_s100` | 1.442 ± 0.005 | 4.23 | 0.155 | ~233 s |
| `kfac_adaptive` (`s_mean≈0.96`) | 1.431 ± 0.004 | 4.18 | 0.148 | ~222 s |
| `kfac_s050` | **1.430 ± 0.008** | **4.18** | 0.150 | ~225 s |

`input_white_s100` uses the same input-covariance machinery and relative damping
(`0.05`) but replaces the output-cotangent factor `G` by identity, isolating
input-covariance whitening from full Kronecker curvature.

**Controls (seed 0, non-concurrent):**
- Time-matched AdamW vs `input_white_s100` (3400 steps, 139.9 s vs 140.9 s):
  eval **1.475** (ppl 4.37) vs `1.494` — AdamW leads by 0.020 nats at equal wall time.
- Time-matched AdamW vs `kfac_adaptive`/`kfac_s050` (5300 steps, 218.2 s vs
  222–227 s): eval **1.408** (ppl 4.09) vs `1.434`/`1.435` — AdamW still leads
  byte-level wall-clock by 0.026 nats because byte-level AdamW steps are very
  cheap (`3.5×` per-step ratio).
- AdamW with MLX's original `bias_correction=False` behavior: eval **2.464**
  (ppl 11.75), reproducing the old 2.466 baseline and explaining most of the
  formerly reported gap.

**Interpretation, honestly scoped:** once damping is scale-matched, full K-FAC
genuinely beats both AdamW (−0.228 nats) and input-covariance whitening
(−0.058 nats) at matched steps, and tempered exponents (`s=0.5`/`0.75`/`adaptive`)
beat untempered `s=1.0` on both seeds. However, on small byte-level models AdamW
still wins narrowly on wall-clock time (~3.1× step-efficiency gain vs ~3.5×
per-step wall cost).

### MLX post-training iterative-Schur pruning (legacy AdamW-trained 5M model, 48 heads, zero-shot)

The pruning base checkpoint was trained before the AdamW bias-correction fix;
this does not affect the Fisher/Schur pruning mathematics, but the absolute
base loss below is the legacy 2.47 model rather than a corrected-AdamW model.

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
task, where Schur compensation was decisively better).

### Corrected K-FAC/input-whitening ablations (1500 steps, 2 seeds each)

**Byte-level WikiText-2 eval CE (relative damping `0.05`):**

| Method | Eval CE (mean ± sd) | Eval PPL | Clean sec/step |
|---|---|---|---|
| `adamw` | 1.658 ± 0.009 | 5.25 | 0.042 |
| `input_white_s050` | 1.542 ± 0.005 | 4.67 | 0.093 |
| `input_white_s100` | 1.487 ± 0.010 | 4.43 | 0.095 |
| `kfac_s100` | 1.442 ± 0.005 | 4.23 | 0.155 |
| `kfac_adaptive` (`s_mean≈0.96`) | 1.431 ± 0.004 | 4.18 | 0.148 |
| `kfac_s075` | **1.430 ± 0.000** | **4.18** | 0.148 |
| `kfac_s050` | **1.430 ± 0.008** | **4.18** | 0.150 |

**Word-level WikiText-2 (16k vocab) eval CE (relative damping `0.05`):**

| Method | Eval CE (mean ± sd) | Eval PPL | Clean sec/step |
|---|---|---|---|
| `adamw` | 4.977 ± 0.016 | 145.1 | 0.075 |
| `input_white_s100` | 4.673 ± 0.002 | 107.0 | 0.134 |
| `kfac_s100` | 4.570 ± 0.002 | 96.5 | 0.179 |
| `kfac_adaptive` (`s_mean≈0.99`) | 4.557 ± 0.004 | 95.3 | 0.179 |
| `kfac_s050` | **4.526 ± 0.005** | **92.3** | 0.181 |

**Word-level time-matched AdamW control (seed 0, non-concurrent):**
3600 steps in **273.1 s** (`0.076 s/step`, matching `kfac_s050`'s ~272 s):
eval **4.610** (ppl 100.5). All three full-K-FAC variants beat time-matched
AdamW in wall-clock time on 16k-vocab word-level, with `kfac_s050` ahead by
**−0.088 nats** (`4.522` vs `4.610`, ppl 92.0 vs 100.5).

Figure: `results/mlx_fsz/kfac_ablation.png`. Findings:

1. **Full K-FAC genuinely beats both AdamW and input-only whitening at matched
   steps across both tokenizations** once damping is scale-matched (−0.228 nats
   byte / −0.451 nats word vs AdamW; −0.058 nats byte / −0.147 nats word beyond
   `input_white_s100`).
2. **Spectral-zeta tempering (`s < 1`) helps full K-FAC on both byte and word
   LM tasks** when lightly damped (`damping=0.05` relative): `s=0.5`–`0.75`
   beats untempered `s=1.0` on every seed (−0.012 nats byte, −0.044 nats word),
   whereas input-only whitening remains monotone with `s=1.0` best. The current
   `adaptive` heuristic (`target_log_spread=1.5`) stays near `s≈0.96–0.99`,
   matching `s=0.5` on byte-level but under-tempering on word-level.
3. **Wall-clock competitiveness depends on the step-overhead ratio**: on
   byte-level (`3.5×` per-step cost), time-matched AdamW still wins narrowly
   (`1.408` vs `1.434`); on 16k-vocab word-level, where the LM head increases
   AdamW's own step cost (`2.4×` per-step ratio), full K-FAC wins on wall clock
   (`4.522` vs `4.610`).
4. **Remaining caveats**:
   - Single LR/WD/batch configuration (`lr=3e-3, wd=0.1, batch=16, seq=128`,
     1500 steps, 5M params); no post-fix hyperparameter sweep for either AdamW
     or K-FAC.
   - `G` is accumulated from ground-truth targets (Empirical Fisher), not
     predictive-distribution samples (True Fisher).
   - `evaluate_quick` evaluates on the first 16 validation batches (32,768 tokens).
   - On 16k-vocab word-level, the LM head exceeds `max_out_dim` (`4096`) and uses
     the Adam fallback.


### Width-scaling rung: 5M → 25.7M params (`d_model=512, n_layers=8, d_ff=2048`, byte WikiText-2)

**Scaling infrastructure & cost walls:**
- **Cubic eigendecomposition wall**: `np.linalg.eigh` runs on CPU/Accelerate
  (MLX has no eigensolver) and is dominated at width by `mlp.fc1`'s `G`
  (`d_ff × d_ff`) and `mlp.fc2`'s `A` (`(d_ff+1) × (d_ff+1)`): at `d_ff=2048`,
  sixteen `~2048×2048` decompositions take ~10 s per full refresh (~95% of
  refresh time). `--eig_freq 100` amortizes this, skips wasted refreshes on
  zero-LR warmup step 1, and performs one bootstrap refresh at `a_count = 20`
  (one `0.95`-EMA horizon) so warmup does not freeze a 1-batch random-init
  preconditioner.
- **GPU-resident covariance EMAs (`--cov_device gpu`)**: outer products and EMA
  accumulators stay on MLX GPU as `mx.array`s (eliminating ~286 MB/step of
  host copies at 25.7M) and transfer to NumPy only on `refresh_eigensystems()`.
  GPU fp32 outer products carry ~1e-3 relative error vs CPU fp32 but are
  outcome-neutral at 5M (`1.4391` vs `1.4354` CPU reference on `kfac_s050`
  seed 0).
- **Attention `q/k/v` sharing & symmetric `max_out_dim=4096`**: `q/k/v` share a
  single input-covariance EMA buffer, `eigh` decomposition, and (when `s`
  matches) `P_a` matrix; `max_out_dim=4096` checks both `in_dim` and `out_dim`
  so wider MLPs (e.g. `d_ff=2560..4096`) stay symmetrically tracked while
  large-vocabulary LM heads fall back to Adam.

**Unconfounding learning-rate instability at `d_model=512`:**
Under Standard Parameterization (no $\mu$P or $1/\sqrt{2L}$ residual scaling),
doubling width `256 → 512` and depth `6 → 8` lowers AdamW's maximum stable LR:
- Empirical validation byte entropies on `evaluate_quick`: unigram `3.239`
  (ppl `25.51`), **bigram `p(y_t | x_t)` `2.483` (ppl `11.97`)**.
- At unscaled `lr=3e-3`, 25.7M AdamW suffers attention collapse before step 300
  and sticks at bigram byte entropy (`2.495` at 1500 steps, `2.507` at 3000
  steps, `2.510` at 4200 steps).
- A 5-point 1500-step seed-0 AdamW LR sweep (`results/mlx_fsz/scale25m_controls.json`)
  gives a clean U-curve: `3e-3 → 2.495` (collapsed), `1.5e-3 → 1.832`,
  `1e-3 → 1.719`, **`6e-4 → 1.654`**, **`3e-4 → 1.647`**.

**25.7M 2-seed results (1500 steps, batch 16×128, `eig_freq=100, cov_freq=1, cov_device=gpu`, `results/mlx_fsz/scale25m_byte.json`):**

| Method | LR | 25.7M Eval CE (mean ± sd) | 25.7M PPL | 5M Eval CE | Clean sec/step |
|---|---:|---:|---:|---:|---:|
| `adamw` (unscaled) | `3e-3` | 2.491 ± 0.006 *(collapsed)* | 12.08 | 1.658 ± 0.009 | 0.128 |
| `adamw` (matched LR) | `1e-3` | 1.719 ± 0.001 | 5.58 | — | 0.130 |
| `adamw` (LR-tuned) | `6e-4` | 1.655 ± 0.001 | 5.23 | 1.658 ± 0.009 | 0.130 |
| `input_white_s100` | `1e-3` | 1.485 ± 0.006 | 4.42 | 1.487 ± 0.010 | 0.280 |
| `kfac_adaptive` (`s_mean≈0.95`) | `1e-3` | 1.408 ± 0.001 | 4.09 | 1.431 ± 0.004 | 0.392 |
| **`kfac_s050`** | **`1e-3`** | **1.407 ± 0.008** | **4.08** | 1.430 ± 0.008 | 0.400 |
| `input_white_s100` (unscaled) | `3e-3` | 1.931 ± 0.035 | 6.90 | — | 0.259 |
| `kfac_adaptive` (unscaled) | `3e-3` | 1.524 ± 0.017 | 4.59 | — | 0.364 |

**Time-matched 25.7M AdamW controls (4500 steps ≈ 603–632 s vs ~588–600 s for 1500 K-FAC steps, seed 0):**
- Shared `lr=1e-3`: AdamW reaches **1.475** (ppl `4.37`, `632 s`) — `kfac_adaptive`
  (`1.409`, `587 s`) and `kfac_s050` (`1.412`, `601 s`) win wall-clock by
  **−0.065 / −0.062 nats**.
- Independently LR-tuned `lr=6e-4`: AdamW reaches **1.390** (ppl `4.01`, `604 s`)
  — narrowly edging out `lr=1e-3` `kfac_adaptive` (`1.409`) by **0.020 nats**,
  closely matching the 5M byte-level wall-clock margin (`0.026` nats).

**Unconfounded scaling takeaways:**
1. **Step-efficiency persists cleanly at 5× scale**: against LR-tuned AdamW
   (`1.655`), full K-FAC (`1.407`) improves by **−0.248 nats** (vs −0.228 nats
   at 5M) and beats its own 5M counterpart (`1.430 → 1.407`) despite `eig_freq=100`
   amortization and only `0.12` tokens/param (`3.07M` tokens). Its margin over
   `input_white_s100` also grows modestly (`−0.058 → −0.079` nats).
2. **High-LR / zero-shot width-transfer stability is a genuine K-FAC strength**:
   even with Adam-norm grafting, rotating updates away from sharp curvature
   eigendirections prevents the early attention collapse that reduces unscaled
   `lr=3e-3` AdamW to a dead-attention bigram model (`1.524` vs `2.491`).
3. **Byte-level wall-clock parity hinges on LR tuning**: K-FAC wins wall-clock
   at shared `lr=1e-3` (−0.065 nats), whereas giving AdamW a dedicated LR sweep
   restores a narrow `0.020`-nat AdamW wall-clock edge (note K-FAC itself was
   not swept below `1e-3`).

### Diffusion-model probe: tiny unconditional MNIST DiT (0.84M params)

**Motivation and scope.** `src/zgng/mlx_fsz/diffusion.py` adds a minimal
diffusion-model testbed: unconditional MNIST images in `[-1,1]`, DDPM forward
noising (`T=1000`, linear beta `1e-4 → 0.02`), epsilon-prediction MSE, and a
tiny non-causal diffusion transformer (`patch_size=4` → 49 tokens of dimension
16, `d_model=128`, 4 heads, 4 layers, `d_ff=512`, sinusoidal time embedding).
This is a DiT-style linear/attention model, not a convolutional U-Net or a
pretrained latent-diffusion model. All linear projections are K-FAC-tracked:
patch input, both time-MLP layers, attention q/k/v/o, MLP fc1/fc2, and the
output head; only positional embeddings use the Adam fallback. The model has
**836,880 parameters**.

The benchmark uses paired seeds/initializations/data order, batch 64, cosine LR
with warmup 100, weight decay 0.01, `eig_freq=25`, `cov_freq=1`, relative
damping 0.05, and a fixed validation object: the same 256 MNIST test images,
timesteps, and noise realizations for every arm. Zero noise prediction has
MSE **1.00238** on this object. Reported timestep bins show that most remaining
error is at low noise levels; high-noise bins are nearly solved by all methods.

**Important Fisher caveat.** This is the same *empirical-loss* K-FAC used in
the LM experiments: `G` covariances are measured from cotangents of the actual
DDPM regression residuals. For epsilon prediction under an explicit unit-
Gaussian noise model, the true predictive-Fisher output covariance would be
isotropic and would require model/score-sample covariance estimation rather
than residual covariance. Thus this experiment tests K-FAC as a practical
curvature preconditioner for diffusion training, not an exact diffusion
natural-gradient method.

#### Fixed `lr=1e-3` comparison (500 steps, 2 seeds)

This first comparison uses the LR initially inherited from the small-LM setup;
it is **not** the independently tuned comparison below.

| Method | Fixed eval MSE (mean ± sd) | sec/step |
|---|---:|---:|
| `adamw` | 0.073027 ± 0.000405 | 0.0207 |
| `input_white_s100` | 0.066726 ± 0.000239 | 0.0333 |
| `kfac_s050` | 0.062403 ± 0.000109 | 0.0424 |
| `kfac_adaptive` (`s_mean≈0.781`) | **0.061006 ± 0.000068** | 0.0443 |

At this shared LR the result is a clear replicated step-wise K-FAC win.
However, a coarse seed-0 LR scan showed that `1e-3` is far from AdamW's optimum
in this short-horizon diffusion regime, so the fixed-LR table is not strong
evidence by itself.

#### Coarse independently tuned comparison (500 steps, 2 seeds)

Seed-0 scans of AdamW/full K-FAC over `3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1`
found broad U-shaped LR curves: AdamW was best at `3e-2` among scanned values,
while full K-FAC was best at `1e-2` and degraded sharply at `3e-2`. Input
whitening was compared at `1e-3, 1e-2, 3e-2` and was also best at `1e-2`.
Replicated runs at those coarse optima give:

| Method (500 steps) | LR | Fixed eval MSE (mean ± sd) | Mean train wall time |
|---|---:|---:|---:|
| `adamw` | `3e-2` | 0.056763 ± 0.002492 | 9.6 s |
| `input_white_s100` | `1e-2` | 0.053006 ± 0.001107 | 16.0 s |
| `kfac_s050` | `1e-2` | 0.047995 ± 0.000166 | 20.2 s |
| `kfac_s100` | `1e-2` | **0.047821 ± 0.000237** | 20.0 s |
| `kfac_adaptive` (`s_mean≈0.787`) | `1e-2` | 0.049757 ± 0.000581 | 19.9 s |

Seed-paired full-K-FAC improvements at matched steps are therefore real but
modest after tuning: `kfac_s100` beats tuned AdamW by **0.00735/0.01054 MSE**
on seeds 0/1 and beats input-only whitening by **0.00457/0.00580 MSE**. The
gains are concentrated in hard low-noise bins: mean `t0-200` MSE is 0.1595 for
tuned AdamW, 0.1501 for input whitening, and 0.1317 for `kfac_s100`.

**Time-matched controls.** Because this model is tiny, K-FAC costs about
**2.1×** AdamW per step. Giving tuned AdamW 1000 steps (mean 21.0 s, matching
or slightly exceeding the ~20 s used by 500 K-FAC steps) reaches **0.047383 ±
0.000138**, slightly better than `kfac_s100` at 500 steps (**0.047821**).
Input whitening at 625 steps (mean 19.2 s) reaches **0.049257 ± 0.000080**, so
full K-FAC retains a small wall-clock advantage over the input-only control,
but not over plain tuned AdamW.

Representative reproduction commands:

```bash
.venv/bin/python -m zgng.mlx_fsz.diffusion_bench --steps 500 --seeds 2 \
  --optimizers kfac_s050,kfac_s100,kfac_adaptive --lr 1e-2 \
  --out_json tuned_kfac_lr1e-2_s500.json
.venv/bin/python -m zgng.mlx_fsz.diffusion_bench --steps 1000 --seeds 2 \
  --optimizers adamw --lr 3e-2 --out_json tuned_adamw_lr3e-2_s1000.json
```

**Diffusion-specific interpretation, honestly scoped:**

1. **K-FAC does transfer mechanically to diffusion-transformer training**:
   covariance capture, exact cotangents, adaptive tempering, and Adam-grafted
   updates all work end-to-end on the denoising objective.
2. **There is a replicated step-efficiency gain even after coarse independent
   LR tuning** (−0.0090 mean MSE vs tuned AdamW for `kfac_s100`; −0.0052 mean
   MSE beyond input-only whitening).
3. **There is no wall-clock win over tuned AdamW at this tiny scale** because
   AdamW is unusually cheap here and can simply take ~2.1× as many steps.
4. **Spectral-zeta tempering is not yet supported on diffusion** in the way it
   is on LM training: at the tuned high-LR setting `s=1.0` and `s=0.5` are
   effectively tied (0.047821 vs 0.047995), while the current adaptive rule
   (`s≈0.787`) is worse (0.049757). The earlier adaptive win at `lr=1e-3` may
   therefore be regime/LR-dependent rather than a robust diffusion effect.
5. **A large part of the benefit is input covariance whitening**, but not all
   of it: at matched steps input whitening explains ~42% of the tuned AdamW→
   full-K-FAC gap; the output-cotangent `G` factors account for the remainder
   in this implementation.

Remaining diffusion-specific controls before making stronger claims:
predictive-score/true-Fisher covariance estimation rather than residual
empirical Fisher, sample-quality evaluation (DDPM/DDIM samples and FID rather
than denoising MSE alone), a train-heldout validation split rather than using
the MNIST test split as the validation object, longer-horizon and larger-DiT
scaling, and convolution-aware K-FAC for U-Net architectures.

### Masked-diffusion language-model probe: byte-level WikiText-2 dLLM (0.89M params)

**Architecture and objective.** `src/zgng/mlx_fsz/dllm.py` adds a small
masked-diffusion language model in the MDLM/LLaDA family rather than a
continuous-image DiT. Clean sequences are length-128 byte-level WikiText-2
chunks. The clean vocabulary is the 256 byte values; token id 256 is an
absorbing `[MASK]` state. During training each sequence draws a masking rate
`t` via MDLM-style per-batch stratified uniform sampling on `[0.01, 1.0]`, and
each position is independently replaced by `[MASK]` with probability `t`. For
the linear masking schedule the simplified masked-diffusion objective is

```text
L = mean_{batch,position} [ 1{z_i = MASK} / t * CE(p_theta(x0_i | x_t), x0_i) ].
```

The denoiser is a bidirectional RoPE transformer (`d_model=128`, 4 heads,
4 layers, `d_ff=512`, `mx.fast.rope` rotary attention, sinusoidal continuous-time
embedding plus a two-layer time MLP, output logits over the 256 clean bytes). It
has **892,288 parameters**. K-FAC tracks all transformer q/k/v/o and MLP
linears, both time-MLP layers, and the output head; token embeddings use the
Adam fallback.

**Why RoPE was critical (earlier `pos_emb` plateau falsified).** An initial
prototype used random learned absolute positional embeddings (`--no_rope`,
908,672 params) without rotary encoding. Because a masked slot receives only
`[MASK]` in its residual stream, bidirectional attention must locate relative
neighbors (`i-1`, `i+1`) immediately to beat unigram entropy. Without RoPE,
1000 steps of tuned AdamW (`lr=2e-3`) stalled at **3.1558 nats** on WikiText-2
`valid`—only 0.013 nats below the byte-unigram baseline (**3.1688 nats**)—making
any optimizer comparison on that backbone meaningless. Switching to RoPE (same
depth, width, data, and loss) drops 1000-step AdamW to **2.2443 ± 0.0110 nats**
(−0.925 nats below unigram, well past the ~2.64 center-trigram diagnostic).

**Validation & LR-tuning protocol.** Training uses the exact independent
Bernoulli forward process with per-batch stratified `t`. Validation uses a fixed
256-example object with stratified masking rates and fixed-count masks
(`k = max(1, round(128t))`) paired with the exact realized masking fraction
`t_eff = k / 128`, eliminating both zero-mask rows and small-`t` rounding bias.
To avoid validation-split leakage, per-optimizer LR scans (1000 steps, seed 0)
were run on a **train-heldout split** (the last 200k bytes of WikiText-2
`train`), reserving WikiText-2 `valid` strictly for the 3-seed evaluation below.

Held-out LR scans (1000 steps, seed 0; `heldout` unigram baseline 3.1325):
- `adamw`: `3e-4→2.380`, `6e-4→2.255`, `1e-3→2.246`, **`2e-3→2.237`**, `3e-3→2.270`, `6e-3→2.451`, `1e-2→2.810`
- `input_white_s100`: `3e-4→2.768`, `6e-4→2.564`, `1e-3→2.430`, `3e-3→2.309`, **`6e-3→2.245`**, `1e-2→2.334`, `2e-2→2.582`
- `kfac_s050`: `3e-4→2.356`, `6e-4→2.224`, `1e-3→2.147`, `3e-3→2.104`, **`6e-3→2.104`**, `1e-2→2.156`
- `kfac_s100`: `3e-4→3.116`, `6e-4→2.865`, `1e-3→2.380`, `3e-3→2.144`, **`6e-3→2.109`**, `1e-2→2.168`
- `kfac_adaptive`: `1e-3→2.264`, **`3e-3→2.078`**, `6e-3→2.107`, `1e-2→2.089`

#### Replicated comparison on WikiText-2 `valid` (1000 steps, 3 seeds, warm sequential timing)

All runs use batch 32, cosine LR with warmup 100, weight decay 0.1,
`eig_freq=25`, `cov_freq=1`, relative damping 0.05, and paired
seeds/initializations/data orders, run strictly sequentially after a 10-step
Metal warmup (giving flat per-seed timings).

| Method | LR | `valid` masked CE (mean ± sd) | Seeds (0 / 1 / 2) | Wall time | sec/step |
|---|---:|---:|---|---:|---:|
| `adamw` (`--no_rope`, 1 seed) | `2e-3` | 3.1558 | 3.1558 | 26.8 s | 0.0268 |
| `adamw` | `2e-3` | 2.2443 ± 0.0110 | 2.2540 / 2.2324 / 2.2464 | 27.2 s | 0.0272 |
| `input_white_s100` | `6e-3` | 2.2869 ± 0.0159 | 2.3053 / 2.2788 / 2.2767 | 41.5 s | 0.0415 |
| `kfac_s050` | `6e-3` | 2.1105 ± 0.0363 | 2.0968 / 2.0831 / 2.1516 | 54.9 s | 0.0549 |
| **`kfac_s100`** | **`6e-3`** | **2.1070 ± 0.0455** | **2.0668 / 2.0978 / 2.1565** | **54.4 s** | **0.0544** |
| `kfac_adaptive` (`s_mean≈0.840`) | `3e-3` | 2.1260 ± 0.0460 | 2.1018 / 2.0971 / 2.1790 | 51.9 s | 0.0519 |

**Matched-step findings:**
1. **Substantial replicated step-efficiency gain:** full K-FAC beats tuned AdamW
   on all 3 seeds by **−0.1373 nats** (`kfac_s100`: −0.1872 / −0.1346 / −0.0900)
   and **−0.1338 nats** (`kfac_s050`: −0.1572 / −0.1494 / −0.0948). Gains appear
   in every noise bin and are largest at low-noise infilling (`t0.0–0.2`: AdamW
   1.5763 → `kfac_s100` **1.3421**, −0.234 nats; `t0.8–1.0`: 2.9544 → 2.9253).
2. **Input-only whitening hurts; output-cotangent `G` carries the entire win:**
   `input_white_s100` (`2.2869`) is **worse than plain AdamW (`2.2443`) on all 3
   seeds** (+0.0426 nats), whereas adding output-side `G` preconditioning flips
   that into a −0.180-nat gain over input whitening. Unlike the earlier stalled
   `pos_emb` probe, whitening mixed `[MASK]`/content inputs without `G`
   curvature alignment does not help on a working dLLM.
3. **Spectral tempering is not a win at tuned LR, though `s=0.5` is more
   LR-robust:** at `lr=6e-3`, `kfac_s100` (`2.1070`) and `kfac_s050` (`2.1105`)
   are effectively tied, while `kfac_adaptive` (`2.1260`) slightly trails both.
   However, at low LRs untempered `kfac_s100` is brittle (`3.116` at `3e-4` vs
   `2.356` for `kfac_s050`).

**Clean time-matched controls (3 seeds, `valid`, ~55 s budget):**

| Method | Steps | LR | `valid` masked CE (mean ± sd) | Seeds (0 / 1 / 2) | Wall time |
|---|---:|---:|---:|---|---:|
| **`adamw` (time-matched)** | **2000** | **`2e-3`** | **2.0831 ± 0.0087** | **2.0914 / 2.0740 / 2.0839** | **55.2 s** |
| `kfac_s100` | 1000 | `6e-3` | 2.1070 ± 0.0455 | 2.0668 / 2.0978 / 2.1565 | 54.4 s |
| `kfac_s050` | 1000 | `6e-3` | 2.1105 ± 0.0363 | 2.0968 / 2.0831 / 2.1516 | 54.9 s |
| `input_white_s100` (time-matched) | 1320 | `6e-3` | 2.2199 ± 0.0374 | 2.1942 / 2.2628 / 2.2026 | 55.0 s |

Because CPU-covariance + `eigh` K-FAC costs **2.00×** AdamW per step at this
tiny 0.89M scale, 2000-step time-matched AdamW (`2.0831 ± 0.0087`, 55.2 s)
narrowly edges out 1000-step CPU-`eigh` `kfac_s100` (`2.1070 ± 0.0455`,
+0.0239 nats).

#### Wall-clock optimization: fused GPU covariances + Cholesky / Newton-Schulz (`2.00× → 1.34×` step cost)

Profiling `KFACZetaMLX` showed that ~85% of the `27.2 ms/step` overhead came
from three implementation bottlenecks rather than K-FAC math:
1. CPU covariance accumulation (`cov_device="cpu"`, ~17.6 ms/step);
2. four separate `mx.eval()` CPU–GPU sync barriers per step; and
3. calling float64 `np.linalg.eigh` (`~134 ms` per refresh) even when `s=1.0`
   only needs an SPD inverse and `s=0.5` only needs an inverse square root.

`KFACZetaMLX` (`inv_mode="auto"` with `cov_device="gpu"`) and the shared
`kfac_step_update` loop now:
- keep `A` and `G` EMAs on GPU via single PSD Gram matmuls (note: splitting
  bias-augmented `A` into separate Metal GEMM `X^T X` and `mean(X)` kernels was
  rejected after unit testing caught `-7e-4` indefinite Schur-complement
  eigenvalues from mixed precision paths);
- fuse `loss_and_grad → clip_grad_norm → update_A/G → precondition →
  apply_directions` into **one `mx.eval()` per step** on the 24/25 non-refresh
  steps (and skip capture VJPs on non-`cov_freq` steps);
- replace `np.linalg.eigh` on unit-trace-normalized damped factors with
  `mx.linalg.cholesky_inv` for `s=1.0` (~18.7× faster, `<2e-5` rel error vs
  `eigh` on CPU covariances) and 12-step GPU coupled Newton-Schulz for `s=0.5`
  (`<2e-2` GPU direction rel error, automatic fallback to `eigh` if non-finite).

Three dLLM-specific mathematical modifications were also tested on the
`heldout` split (1000 steps, seeds 0 and 2) and **rejected** because none
improved mean held-out loss over baseline fast K-FAC (`2.1444`):
restricting `A_head` to masked tokens (`2.1690`), analytic categorical
`G_head = diag(p̄) - P^T P / M` (`2.1563`), and rescaling captured cotangents by
the global grad-clip factor (`2.1531`). A two-seed `heldout` check of `s=0.5`
at `lr=4e-3` (center of the `[3e-3, 6e-3]` plateau) lowered seed-2 variance
(`2.1197` mean across seeds 0 and 2), so both `lr=6e-3` and `lr=4e-3` were
evaluated on `valid`.

**Fast K-FAC 3-seed wall-clock comparison on WikiText-2 `valid` (~37–40 s budget):**

| Method | Steps | LR | `valid` masked CE (mean ± sd) | Seeds (0 / 1 / 2) | Wall time | Ratio vs AdamW/step |
|---|---:|---:|---:|---|---:|---:|
| `adamw` (matched-step) | 1000 | `2e-3` | 2.2443 ± 0.0110 | 2.2540 / 2.2324 / 2.2464 | 27.2 s | 1.00× |
| `adamw` (time-matched) | 1400 | `2e-3` | 2.1534 ± 0.0194 | 2.1718 / 2.1331 / 2.1553 | 39.9 s | 1.00× |
| `input_white_s100` (fast, TM) | 1140 | `6e-3` | 2.2307 ± 0.0060 | 2.2374 / 2.2290 / 2.2257 | 39.5 s | 1.23× |
| `kfac_s100` (fast Cholesky) | 1000 | `6e-3` | 2.1142 ± 0.0335 | 2.0775 / 2.1222 / 2.1430 | 36.5 s | 1.34× |
| `kfac_s050` (fast NS) | 1000 | `6e-3` | 2.0993 ± 0.0151 | 2.1141 / 2.0839 / 2.0998 | 38.1 s | 1.40× |
| **`kfac_s050` (fast NS)** | **1000** | **`4e-3`** | **2.0855 ± 0.0264** | **2.0920 / 2.0565 / 2.1081** | **36.7 s** | **1.35×** |

Cutting step cost from `2.00×` to `1.34–1.40×` flips the wall-clock outcome
decisively: **every fast K-FAC arm beats generously time-matched 1400-step
AdamW (`39.9 s`, `2.1534`) on all 3 seeds**—by **−0.0392 nats** (`kfac_s100`
`6e-3`: −0.0944 / −0.0110 / −0.0123), **−0.0542 nats** (`kfac_s050` `6e-3`:
−0.0577 / −0.0493 / −0.0555), and **−0.0679 nats** (`kfac_s050` `4e-3`:
−0.0799 / −0.0766 / −0.0473). Notably, 1000-step fast `kfac_s050` (`4e-3`,
`36.7 s`, `2.0855`) matches 2000-step AdamW (`55.2 s`, `2.0831`) in **33% less
wall-clock time**, while mild tempering (`s=0.5`) also halves seed variance
relative to `s=1.0` at `lr=6e-3` (`0.0151` vs `0.0335`).

#### Scaling up: 14.1M subword FineWeb-Edu RoPE dLLM (blocks-only K-FAC, LM head skipped)

To stress-test whether the wall-clock win survives scaling up 16× in parameter
count, moving to a subword vocabulary, and skipping the output LM head (the
realistic subword regime where only transformer blocks + time MLP receive K-FAC
preconditioning), we built a lossless 4,096-token byte-fallback BPE vocabulary
over the cached 8M-token FineWeb-Edu GPT-2 BPE slice (`load_fineweb_bpe4k`:
ids `0..255` = raw UTF-8 bytes, ids `256..4095` = top 3,840 multi-byte GPT-2
BPE tokens; 17.28M train tokens, 430.7k val tokens). Note that a preliminary
test directly on the full 50,257-token GPT-2 vocab at 1,200 steps (2.4M tokens)
moved only 0.25 nats below unigram (`7.64 → 7.39`) because ~85% of parameters
and most early steps went into calibrating rare softmax entries; `V=4096` lets
a 14.1M backbone (`d_model=384`, 6 heads, 6 layers, `d_ff=1536`,
**14,093,440 params**) train cleanly within <25% of one epoch (4.1M tokens in
2,000 steps at `B=16, T=128`) while `max_out_dim=2048` skips the 4096-way LM
head.

Leak-free LR scans on the last 300k train tokens (`heldout`, 1,000 steps, seed
0; `heldout` unigram baseline 4.9815; K-FAC using `cov_freq=2, ema_decay=0.90,
eig_freq=100, cov_device=gpu, inv_mode=auto`):
- `adamw`: `1.5e-4→4.382`, **`3e-4→4.214`**, `6e-4→4.219`, `1e-3→4.250`, `1.5e-3→4.687`, `3e-3→4.746`
- `input_white_s100`: `1e-3→4.492`, `2e-3→4.712` (substantially worse than AdamW)
- `kfac_s100` (untempered): `6e-4→4.986`, **`1e-3→4.385`**, `1.5e-3→4.515`, `3e-3→4.623`, `5e-3→4.990`
- `kfac_s050` (tempered): `6e-4→4.101`, **`1e-3→4.019`**, `1.5e-3→4.097`, `3e-3→4.428`, `5e-3→4.597`

**Replicated 2-seed comparison on FineWeb-Edu BPE-4k `valid` (256 examples, unigram baseline `4.9261`):**

| Method | Steps | LR | `valid` masked CE (mean ± sd) | Seeds (0 / 1) | Wall time | Ratio vs AdamW/step |
|---|---:|---:|---:|---|---:|---:|
| `adamw` (matched-step) | 2000 | `3e-4` | 3.9064 ± 0.0096 | 3.8996 / 3.9132 | 167.3 s | 1.00× |
| `kfac_s100` (untempered) | 2000 | `1e-3` | 3.9810 ± 0.0640 | 3.9358 / 4.0263 | 235.2 s | 1.41× |
| **`kfac_s050` (tempered)** | **2000** | **`1e-3`** | **3.7470 ± 0.0096** | **3.7538 / 3.7402** | **242.3 s** | **1.45×** |
| `adamw` (time-matched) | 3100 | `3e-4` | 3.7712 ± 0.0104 | 3.7639 / 3.7786 | 258.6 s | 1.00× |

**Scaled-up findings:**
1. **Spectral-zeta tempering (`s=0.5`) becomes decisive at 14.1M width:** while
   `s=0.5` and `s=1.0` were close at 0.89M byte scale, at 14.1M subword scale
   untempered `kfac_s100` degrades badly (`3.9810 ± 0.0640`, losing to AdamW on
   both seeds by +0.075 nats), whereas tempered `kfac_s050` beats AdamW by
   **−0.1594 nats** (−0.1457 / −0.1730) and beats untempered `kfac_s100` by
   **−0.2340 nats** (−0.1819 / −0.2860) with razor-low seed variance (`sd=0.0096`).
2. **Wall-clock win holds at 14.1M even with the LM head skipped:** 2,000-step
   `kfac_s050` (`242.3 s`, `3.7470`) beats generously time-matched 3,100-step
   AdamW (`258.6 s`, `3.7712`) on both seeds (**−0.0101 / −0.0384 nats**, mean
   −0.0243 nats) and in all five noise bins (`t0.0–0.2`: `2.8901` vs `2.9169`)
   while using **6% less wall-clock time**.
3. **Iterative-unmasking sampling (`sample_dllm`):** confidence-based
   continuation and bidirectional infilling run cleanly end-to-end; at 4.1M
   tokens (`3.75` nats), samples show punctuation, function words, and
   English-like morphemes rather than fluent prose, confirming that readable
   generation requires longer multi-epoch/larger-token budgets (~40M–100M
   tokens).

**dLLM-specific caveats:**

1. This is empirical-loss K-FAC, not full-network predictive Fisher (an
   analytic predictive-Fisher replacement on `G_head` alone was neutral on
   `heldout`).
2. `A` averages over all positions while `G` receives nonzero cotangents only
   at masked positions; restricting `A_head` alone hurt conditioning on
   `heldout`, though deeper block-level effects remain unstudied.
3. No AdaLN-Zero conditioning, full-50k-vocab multi-100M-token training, or
   automated generation-quality scoring (e.g. generative perplexity) is
   included yet; validation measures fixed-mask denoising CE only.

Representative reproduction commands:

```bash
# 0.89M byte-level WikiText-2 (fast GPU + Newton-Schulz, 3 seeds)
.venv/bin/python -m zgng.mlx_fsz.dllm_bench --steps 1000 --seeds 3 \
  --eval_split valid --optimizers kfac_s050 --lr 4e-3 \
  --cov_device gpu --inv_mode auto --out_json fast_valid_s1000_kfac_s050_lr4e-3.json
.venv/bin/python -m zgng.mlx_fsz.dllm_bench --steps 1400 --seeds 3 \
  --eval_split valid --optimizers adamw --lr 2e-3 \
  --out_json fast_valid_tm_adamw_lr2e-3_s1400.json

# 14.1M FineWeb-Edu BPE-4k (blocks-only K-FAC, 2 seeds, with iterative unmasking samples)
.venv/bin/python -m zgng.mlx_fsz.dllm_bench --dataset fineweb_bpe4k \
  --d_model 384 --n_heads 6 --n_layers 6 --d_ff 1536 --batch_size 16 \
  --steps 2000 --warmup 100 --seeds 2 --eval_split valid --eval_examples 256 \
  --max_out_dim 2048 --optimizers kfac_s050 --lr 1e-3 --cov_freq 2 \
  --ema_decay 0.90 --eig_freq 100 --generate_samples \
  --out_json fw14m_valid_s2000_kfac_s050_lr1e-3.json
.venv/bin/python -m zgng.mlx_fsz.dllm_bench --dataset fineweb_bpe4k \
  --d_model 384 --n_heads 6 --n_layers 6 --d_ff 1536 --batch_size 16 \
  --steps 3100 --warmup 100 --seeds 2 --eval_split valid --eval_examples 256 \
  --optimizers adamw --lr 3e-4 --generate_samples \
  --out_json fw14m_valid_tm_adamw_lr3e-4_s3100.json
```

#### Capacity-packing ablations: effective manifold rank ($d_{\text{eff}}$), SwiGLU + AdaLN-Zero, and Fisher-Schur Sparse MoE

To test whether explicit architectural capacity-packing add-ons beat the plain
RoPE + GELU + `kfac_s050` dLLM under matched active FLOPs (and to measure the
Cauchy–Schwarz participation ratio $d_{\text{eff}}(W W^T) = \|W\|_F^4 /
\|W W^T\|_F^2$ across layers), we added `SwiGLUMLP`, `use_adaln=True`
(identity-centered AdaLN-Zero modulation), `SparseMoEMLP` (`switch` vs
predictive-KL `fisher_schur` routing with per-expert K-FAC), and
`effective_rank_summary` / `gram_collision_penalty` to `src/zgng/mlx_fsz/dllm.py`,
then ran a 6-arm 2-seed benchmark on FineWeb-Edu BPE-4k (`d_model=256`,
4 heads, 4 layers, `B=16, T=128`, `max_out_dim=2048`, `cov_freq=2, eig_freq=50`,
LRs tuned on `heldout`).

| Arm (`valid`, 2 seeds, matched active MLP FLOPs) | Steps | LR | Params | `valid` CE (mean ± sd) | Wall time | `w_rank` ($d_{\text{eff}}/d$) |
|---|---:|---:|---:|---:|---:|---:|
| `dense_gelu` + `adamw` | 1000 | `6e-4` | 5.4M | 4.1864 ± 0.0047 | 36.1 s | 0.402 |
| **`dense_gelu` + `kfac_s050`** | **1000** | **`2e-3`** | **5.4M** | **3.8937 ± 0.0104** | **49.0 s** | **0.343** |
| `dense_swiglu_adaln` + `kfac_s050` (`d_ff=672`) | 1000 | `2e-3` | 7.1M | 4.0192 ± 0.0414 | 51.3 s | 0.396 |
| `moe_switch` + `swiglu_adaln` (`4×336`, top-2) | 1000 | `1e-3` | 9.1M | 3.9211 ± 0.0015 | 74.2 s | 0.478 |
| `moe_fisher_schur` + `swiglu_adaln` (`4×336`, top-2) | 1000 | `1e-3` | 9.1M | 3.9366 ± 0.0292 | 76.7 s | 0.478 |
| **`dense_gelu` + `kfac_s050` (time-matched to MoE)** | **1550** | **`2e-3`** | **5.4M** | **3.7377 ± 0.0032** | **76.8 s** | **0.366** |

Key findings from the controlled ablation:
1. **`kfac_s050` prevents high-LR weight-rank collapse (#3):** on `heldout` at
   matched LRs (`1e-3` / `2e-3`), `adamw` suffers severe low-rank collapse
   (`w_rank = 0.253` / `0.145`), whereas `kfac_s050` preserves **1.8×–2.3×
   higher effective weight rank** (`0.447` / `0.333`) while beating tuned
   AdamW by **−0.293 nats** on `valid` (`3.8937` vs `4.1864`). Pushing `w_rank`
   even higher via an explicit `gram_collision_penalty` (`1e-3`) raised
   `w_rank` (`0.333 → 0.426`) without improving `dense_gelu` loss (`3.930 →
   3.961`), showing that helpful task anisotropy should not be over-flattened.
2. **SwiGLU + AdaLN-Zero regresses under K-FAC at iso-FLOP (#2 — negative):**
   isolated `heldout` checks showed both zero-init `ada_lin` (sitting on the
   unpreconditioned AdamW fallback, `+0.11` nats) and narrower `d_ff=672`
   multiplicative SwiGLU (`+0.095` nats) trail clean `dense_gelu + kfac_s050`
   at 1,000 steps.
3. **Sparse MoE rescues SwiGLU + AdaLN (`4.019 → 3.921`), but plain
   `dense_gelu + kfac_s050` still wins both matched-step (`3.894`) and
   time-matched (`3.738` in `76.8 s`) (#1 — negative vs dense K-FAC):**
   interestingly, per-expert K-FAC (`G_e` conditioned only on expert $e$'s
   routed tokens) already keeps expert Fisher collision low (`offdiag_ratio ≈
   0.104`, `eff_unique_experts ≈ 3.14` of 4 on `moe_switch`), making the extra
   predictive-KL `fisher_schur` penalty redundant here (`3.937` vs `3.921`).

#### Four-way optimizer showdown on 5.4M FineWeb-Edu BPE-4k RoPE dLLM: AdamW vs. Shampoo vs. K-FAC (`s=0.5`) vs. Muon

To test whether instantaneous polar orthogonalization (**Muon**: 5-step quintic
Newton-Schulz $\text{NS}_5(M) \approx U V^T$ with Moonlight RMS scaling
`0.2 * sqrt(max(m, n))`) or gradient-covariance **Shampoo** ($L^{-1/4} M
R^{-1/4}$ via GPU coupled Newton-Schulz + Adam grafting) beats per-token
`kfac_s050`, we implemented `MuonMLX` and `ShampooMLX` in
`src/zgng/mlx_fsz/optimizers.py` (tracking the exact same hidden transformer
2D weights with `max_out_dim=2048`, `head`/embeddings on 2D-WD AdamW) and ran
leak-free `heldout` LR scans followed by a strictly sequential 2-seed `valid`
comparison (`d_model=256, n_heads=4, n_layers=4, d_ff=1024`, `B=16, T=128`):

Held-out LR scans (1,000 steps, seed 0):
- `shampoo`: `6e-4→4.056`, **`1e-3→3.987`**, `2e-3→4.071`, `4e-3→4.693`
- `muon`: `6e-4→4.182`, `1e-3→3.999`, `2e-3→3.834`, **`4e-3→3.784`**, `6e-3→3.813`, `1e-2→3.883`

| Optimizer (`valid`, 2 seeds, ~47–49 s wall-clock) | Steps | LR | `valid` CE (mean ± sd) | Seeds (0 / 1) | Wall time | `w_rank` ($d_{\text{eff}}/d$) |
|---|---:|---:|---:|---|---:|---:|
| `adamw` (matched-step) | 1000 | `6e-4` | 4.1864 ± 0.0047 | 4.1897 / 4.1830 | 36.1 s | 0.402 |
| `adamw` (time-matched) | 1250 | `6e-4` | 4.0876 ± 0.0018 | 4.0863 / 4.0889 | 48.9 s | 0.372 |
| `shampoo` ($L^{-1/4} M R^{-1/4}$) | 1000 | `1e-3` | 4.0016 ± 0.0202 | 4.0159 / 3.9873 | 47.0 s | 0.346 |
| `kfac_s050` ($G^{-1/2} M A^{-1/2}$) | 1000 | `2e-3` | 3.8937 ± 0.0104 | 3.8863 / 3.9010 | 49.0 s | 0.343 |
| `muon` ($\text{NS}_5(M) \approx U V^T$) | 1000 | `4e-3` | 3.7760 ± 0.0027 | 3.7741 / 3.7779 | 47.4 s | 0.461 |
| **`kfac_polar_s050` ($\text{NS}_5(G^{-1/2} M A^{-1/2})$)** | **1000** | **`4e-3`** | **3.7290 ± 0.0069** | **3.7339 / 3.7241** | **~1.28× Muon** | **0.541** |
| **`muon` (time-matched to Polar-KFAC)** | **1280** | **`4e-3`** | **3.7040 ± 0.0063** | **3.7085 / 3.6996** | **1.28× Muon** | **0.456** |
| `kfac_s050` (1.55× budget ref) | 1550 | `2e-3` | 3.7377 ± 0.0032 | 3.7400 / 3.7355 | 76.8 s | 0.366 |

Key findings:
1. **Clean matched-step hierarchy across all 5 optimizers**:
   `adamw` (`4.186`) → `shampoo` (`4.002`) → `kfac_s050` (`3.894`) → `muon`
   (`3.776`) → **`kfac_polar_s050` (`3.729`)**. Adding 5-step polar
   orthogonalization (`polar_orth=True` in `KFACZetaMLX`) boosts K-FAC by
   **−0.165 nats** (beating 1,550-step `kfac_s050`'s `3.738` in 1,000 steps!)
   and beats matched-step Muon on both seeds by **−0.047 nats** (−0.040 /
   −0.054), with the highest organic weight effective rank of all optimizers
   (**`w_rank = 0.541`** vs `0.461` for Muon and `0.343` for `kfac_s050`).
   (Fisher-spectral-norm pullback $G^{-1/2}\text{NS}_5(G^{-1/2} M A^{-1/2})
   A^{-1/2}$ also beat Muon on `heldout`, `3.748` vs `3.784`, trailing direct
   Polar-KFAC `3.722`.)
2. **Wall-clock trade-off at tiny 5.4M scale**: because `kfac_polar_s050`
   costs ~1.28× Muon per step on Apple Silicon MLX (1.09× `kfac_s050`),
   1,280-step time-matched Muon (`3.704`) narrowly edges out 1,000-step
   `kfac_polar_s050` (`3.729`, +0.025 nats on both seeds) with zero covariance
   RAM. Under large-batch TPU gradient accumulation (where K-FAC captures only
   1 of 4–8 microbatches, cutting overhead toward ~1.10×), Polar-KFAC's ~1.17×
   step-efficiency edge over Muon is directly positioned to win wall-clock too.

Remaining dLLM controls before stronger claims: full multi-billion-token TPU
convergence (124M 500M-token pilot reached `4.2106` valid CE / `11.52` low-noise
PPL at `186.7k tok/s` with `0.58 s` sharded Newton-Schulz refreshes; 305.3M run
in progress at `~76.5k tok/s`, `3.9258` valid CE by 918M tokens), predictor-corrector
remasking inference, and verifiable RLVR reasoning.
