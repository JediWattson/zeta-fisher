# Mathematical formulation of Zeta-Gated Natural Gradient (ZGNG)

## 1. Scope and terminology

ZGNG is a proposed optimizer/architecture coupling.  It combines:

1. a neural-network Fisher information metric over trainable weights;
2. a separate one-parameter Fisher metric of the zeta distribution;
3. differentiable prime-exponent codes assigned to neurons;
4. pairwise multiplicative gates derived from prime-code overlap; and
5. a gate-conditioned Riemannian preconditioner.

The two Fisher metrics are not interchangeable:

- the **network Fisher** is a matrix in weight space,
  \(F_{\theta}\in\mathbb{R}^{|\theta|\times|\theta|}\), measuring sensitivity of
  the network's predictive distribution to weight perturbations;
- the **zeta Fisher** is a scalar \(g(s)\) measuring sensitivity of the zeta
  distribution over positive integers to its exponent \(s\).

The implementation keeps these objects in separate modules:
`fisher_geometry.py` for the former and `zeta_metric.py` for the latter.

## 2. Zeta-distribution geometry

For \(s>1\), define

\[
\zeta(s)=\sum_{n=1}^{\infty} n^{-s},
\qquad
p_s(n)=\frac{n^{-s}}{\zeta(s)}.
\]

The score for the parameter \(s\) is

\[
\partial_s \log p_s(n)
   = -\log n-\frac{\zeta'(s)}{\zeta(s)}.
\]

Therefore the Fisher information is

\[
g(s)
  =\operatorname{Var}_{n\sim p_s}[\log n]
  =\frac{d^2}{ds^2}\log\zeta(s).
\]

Using the Euler product,

\[
\log\zeta(s)=-\sum_{p\ \mathrm{prime}}\log(1-p^{-s}),
\]

so

\[
g(s)=\sum_{p\ \mathrm{prime}}
  \frac{p^s(\log p)^2}{(p^s-1)^2}.
\]

Numerically the implementation evaluates the variance form by a truncated zeta
series and the Euler form by the stable equivalent expression

\[
\frac{p^s(\log p)^2}{(p^s-1)^2}
=(\log p)^2\frac{q}{(1-q)^2},
\qquad q=p^{-s}.
\]

For a prime \(p\), the exponent \(V_p(n)\) under \(p_s\) is geometric.  If
\(q=p^{-s}\),

\[
\Pr(V_p=k)=(1-q)q^k.
\]

For independent integers \(n,m\),

\[
\mathbb{E}[\min(V_p(n),V_p(m))]
 =\frac{q^2}{1-q^2}.
\]

Because the differentiable neuron codes are capped at exponent one, the
prototype mainly uses the capped null

\[
\mathbb{E}[\min(V_p(n),V_p(m),1)]
 =\Pr(\min(V_p(n),V_p(m))\ge1)
 =q^2.
\]

This supplies a prime-resolved baseline for overlap expected under independent
zeta-distributed integers.

## 3. Differentiable prime codes

Let the first \(K\) primes be \(p_1,\ldots,p_K\).  Neuron \(i\) has a continuous
coefficient vector

\[
a_i=(a_{i,1},\ldots,a_{i,K})\in[0,1]^K,
\qquad
a_{i,r}=\operatorname{sigmoid}(z_{i,r})
\]

for trainable logits \(z_{i,r}\).  Its conceptual logarithmic integer encoding
is

\[
\log N_i=\sum_{r=1}^K a_{i,r}\log p_r.
\]

No integer is constructed and no factorization is differentiated.  Optional
annealing replaces the sigmoid input \(z\) by \(\beta(t)z\) with
\(\beta(t)\ge1\), pushing coefficients toward zero or one while remaining
continuous.

The prototype uses several regularizers:

- a two-sided density budget penalizing both empty and saturated codes;
- a small \(L_1\) sparsity penalty;
- within-layer cosine-similarity penalties discouraging every neuron from
  choosing the same code;
- prime-usage balance penalties discouraging one prime from dominating all
  neurons;
- optional binary-entropy penalties for annealing toward discrete codes.

These are anti-collapse devices, not evidence that prime codes are meaningful.

## 4. Prime-overlap gates

For neurons \(i\) and \(j\), define soft prime overlap

\[
C_{ij}=\sum_{r=1}^K
  \operatorname{softmin}(a_{i,r},a_{j,r})\,w_r,
\]

where the theoretical zeta weighting is \(w_r=\log p_r\).  The implementation
uses

\[
\operatorname{softmin}(x,y;\alpha)
 =-\alpha\log(e^{-x/\alpha}+e^{-y/\alpha}),
\]

with exact `torch.minimum` recovered at \(\alpha=0\).

The raw rarity rule in the proposal is implemented exactly as

\[
S_{ij}=2sC_{ij},
\qquad
M_{ij}=\sigma\left(\frac{S_{ij}-\tau}{T}\right),
\qquad
s=1+\operatorname{softplus}(\alpha_s).
\]

However, this raw rule has an obvious degeneracy: increasing all coefficients,
choosing large primes, lowering \(\tau\), or increasing \(s\) can open all gates
without identifying pair-specific statistical structure.  The implementation
therefore also provides falsifiable anti-exploit variants:

1. **zeta-corrected rarity**
   \[
   S^{\mathrm{zc}}_{ij}=2s\left(C_{ij}-B(s)\right),
   \qquad
   B(s)=\sum_r p_r^{-2s}\log p_r;
   \]

2. **independent-coefficient baseline**
   \[
   S^{\mathrm{ind}}_{ij}=2s\sum_r
   \bigl(\operatorname{softmin}(a_{i,r},a_{j,r})-a_{i,r}a_{j,r}\bigr)w_r;
   \]

3. **common-mode removal**
   \[
   \tilde S_{ij}=S_{ij}-\frac{1}{n_in_j}\sum_{u,v}S_{uv},
   \]
   after which uniform gate opening cannot be caused merely by a global scale
   increase; and

4. **empirical-frequency weighting**, replacing \(\log p_r\) by a normalized
   rarity weight derived from measured coefficient usage.

The gate matrix is oriented as \(M\in\mathbb{R}^{n_{\mathrm{out}}\times
n_{\mathrm{in}}}\) so that it can multiply `nn.Linear.weight` elementwise.

## 5. Network Fisher information

For inputs \(x\) and predictive class distribution \(p_\theta(y\mid x)\), the
predictive network Fisher matrix is

\[
F(\theta)=
 \mathbb{E}_{x\sim\mathcal D}
 \mathbb{E}_{y\sim p_\theta(\cdot\mid x)}
 \left[
   \nabla_\theta\log p_\theta(y\mid x)
   \nabla_\theta\log p_\theta(y\mid x)^\top
 \right].
\]

For small networks the prototype computes this matrix exactly by looping over
samples and classes.  For larger settings it supports:

- exact diagonal Fisher;
- empirical Fisher using observed labels;
- empirical diagonal Fisher; and
- a prototype Kronecker-factored approximation for linear layers.

The empirical Fisher is not the same object as the predictive Fisher; benchmark
outputs explicitly label which estimator was used.

## 6. Gate-conditioned natural gradient

Let \(D\) be a positive diagonal matrix aligned with the flattened weight
vector.  For a synaptic weight \(W_{ji}\), \(D\) is the gate \(M_{ji}\).  For a
bias, it is the mean incoming gate of its neuron.  The preconditioned direction
is defined by the linear solve

\[
\left(F+\lambda(D+\delta I)^{-1}+\epsilon I\right)v
   =\nabla_\theta L,
\qquad
\Delta\theta=-\eta v.
\]

The implementation uses `torch.linalg.solve`, never an explicit matrix inverse.
A small jitter \(\epsilon\) makes the system positive definite in practice, and
an optional maximum step norm prevents unstable large movements in small exact
Fisher systems.

A weak gate \(M_{ji}\approx0\) makes the corresponding diagonal penalty
\(\lambda/(M_{ji}+\delta)\) large.  Thus movement along weakly gated directions
is expensive under the instantiated geometry.

The implementation separates mechanisms that are often conflated:

1. **gradient masking**: the gradient is multiplied by a mean-normalized gate
   mask before an ordinary Fisher solve;
2. **forward gating**: effective weights are \(W\odot M\), so gates affect the
   function and receive first-order task gradients;
3. **preconditioning**: gates define \(D\) but need not affect the forward
   function;
4. **joint optimization**: forward gating and preconditioning are both active,
   while prime codes and zeta parameters are optimized by a meta-optimizer.

An important methodological point follows: in precondition-only variants, gates
do not influence the forward loss.  Consequently their parameters receive no
task-dependent first-order gradient and are frozen in the benchmark harness.
They test static prime-weighted geometry, not dynamic discovery.  Dynamic
claims must use forward or joint variants, or a future meta-learning objective
that accounts for optimization dynamics.

## 7. Manifold primality as a testable proposal

There is no standard theorem saying that the Fisher manifold of a neural
network is "prime."  The project treats primality as a proposed decomposition
concept: information directions might behave approximately as irreducible
components that combine multiplicatively or compositionally.

The prototype tests correlations among:

- prime-overlap matrices \(C_{ij}\) and gates \(M_{ij}\);
- cross-layer activation correlations;
- Fisher eigenvalues, eigenspaces, participation ratio, and entropy;
- per-example gradient cosine interference;
- binarized-activation mutual information with labels;
- representation stability across training;
- parameter-count-normalized convergence and generalization; and
- permutation controls preserving marginal prime usage but destroying
  neuron-specific assignments.

A positive result would require more than faster loss decrease.  At minimum:

1. prime-coded joint variants should outperform appropriately tuned controls on
   held-out data across multiple seeds;
2. the advantage should disappear or weaken under shuffled prime assignments,
   uniform weights, random dense gates, and learned dense gates if prime
   structure is truly causal;
3. stronger prime overlap should reliably correspond to statistical coupling
   between neurons above permutation-null levels; and
4. Fisher eigenspace or gradient-interference measurements should show reduced
   redundancy rather than merely slower optimization.

Failure of any one condition does not falsify every possible version of the
hypothesis, but the benchmark report is required to state such failures plainly.

## 8. Known limitations of the present prototype

- Exact Fisher computation scales poorly and is limited to tiny networks.
- The continuous coefficients are not literally integer exponents.
- The independent zeta baseline is only a crude null for bounded coefficient
  vectors.
- Prime labels have no inherent meaning to the network unless coupled to task
  statistics through training.  A shuffled-prime control is therefore essential.
- Soft gates rarely become exactly zero, so "active parameter count" must be
  interpreted through effective or thresholded activity measures.
- The first implementation does not include MNIST-scale evaluation, sequential
  catastrophic-forgetting benchmarks, transformer architectures, or unrolled
  meta-optimization of precondition-only gates.

## 9. Prime-shared additive pathways (architecture refinement)

Initial positive-control diagnostics exposed an identifiability problem with
purely multiplicative forward gates.  If an input feature is completely absent
during training, its first-layer synaptic weight receives no task gradient.  A
multiplicative gate can rescale that randomly initialized weight but cannot tie
it to the weights of related features.  Consequently, perfect prime-overlap
structure is not sufficient for systematic generalization to unseen one-hot
items.

To test whether prime-coded statistical decomposition can address this
limitation, the prototype includes an optional additive pathway controlled by
the `zgng_shared` method:

\[
W^{\mathrm{eff}}_{ji}
  = W_{ji}M_{ji}
    + \beta_\ell\sum_{r=1}^{K}a_{i,r}a_{j,r}U^{(\ell)}_{j,r}.
\]

Here \(U^{(\ell)}_{j,r}\) is a trainable prime-specific embedding for output
neuron \(j\) and \(\beta_\ell\) is a trainable pathway strength.  Unlike the
multiplicative term, the additive term can share statistical structure across
distinct input units that share prime coefficients.  This is an architectural
extension beyond the raw proposal and is reported separately.  Evidence for it
would not by itself establish that numerical prime weights are necessary:
uniform-frequency and shuffled-prime variants are required ablations.

## 10. Zeta-series extensions without prime labels

To test whether zeta-type series contribute when decoupled from arbitrary prime
channel labels, `src/zgng/spectral_zeta.py` implements two parameter-free
series mechanisms on top of `PlainMLP`:

1. **Spectral-zeta Fisher tempering:**
   Let \(F_\epsilon = F + \epsilon I = V\operatorname{diag}(\lambda_1,\dots,\lambda_m)V^\top\).
   The spectral zeta function of the damped Fisher operator is
   \[
   \zeta_F(s)=\sum_{i=1}^m \lambda_i^{-s},
   \qquad
   g_F(s)=\frac{d^2}{ds^2}\log\zeta_F(s)=\operatorname{Var}_{p_s}[\log\lambda_i],
   \]
   and the tempered natural-gradient direction is
   \[
   v = F_\epsilon^{-s}\nabla_\theta L = V\operatorname{diag}(\lambda_i^{-s})V^\top\nabla_\theta L.
   \]
   This smoothly interpolates between SGD (\(s=0\)), square-root Fisher
   (\(s=0.5\)), and exact NGD (\(s=1\)).  An adaptive variant sets
   \(s=\operatorname{clip}(c/\sqrt{g_F(0)}, s_{\min}, 1)\) so ill-conditioned
   Fisher spectra automatically temper below \(1\).

2. **Truncated-zeta (Zipf) ranked SVD gating:**
   For each adjacent layer pair, centered standardized activations
   \([H_\ell, H_{\ell+1}]\) are decomposed by SVD into mutually orthogonal
   sample-space modes \(u_1,\dots,u_K\) ordered by decreasing singular value
   \(\sigma_1\ge\dots\ge\sigma_K\).  A truncated zeta (Zipf) model
   \(q_n(s)=n^{-s}/\sum_{k=1}^K k^{-s}\) is fitted to the empirical mode
   energies \(e_n=\sigma_n^2/\sum_k\sigma_k^2\) by strictly convex Newton MLE,
   where the exact Hessian is the truncated zeta Fisher metric
   \(g_K(s)=\operatorname{Var}_{q_s}[\log n]\).  Neuron loadings
   \(a_{i,n}=|u_n^\top \hat h_{\ell,i}|\), \(b_{j,n}=|u_n^\top \hat h_{\ell+1,j}|\)
   produce Principle 3 overlap \(C_{ij}=\sum_n\operatorname{softmin}(a_{i,n},b_{j,n})\,r_n\)
   with Zipf rarity \(r_n=-\log q_n(\hat s)\) (ablated against raw empirical
   \(-\log e_n\) and uniform \(r_n=1\)), applied purely in the Riemannian
   preconditioner \(F+\lambda M^{-1}+\epsilon I\) without attenuating forward
   weights.

## 11. Scalable Kronecker Spectral-Zeta Optimizer

Exact Fisher matrices scale as \(O(|\theta|^3)\) and are infeasible beyond a
few hundred parameters.  `src/zgng/kfac_spectral_zeta.py` applies spectral-zeta
tempering to block-diagonal Kronecker-factored Fisher approximations
\(F_\ell = \hat G_\ell \otimes \hat A_\ell\) for linear layers.

Because Kronecker eigenvalues multiply (\(\lambda_{ij} = \tilde\gamma_i\tilde\alpha_j\)),
the spectral zeta function and its log-curvature factor **exactly** without
ever forming the \(d_{\mathrm{out}}(d_{\mathrm{in}}+1)\)-dimensional product:

\[
\log\zeta_{G_\ell\otimes A_\ell}(s)
  = \log\zeta_{G_\ell}(s) + \log\zeta_{A_\ell}(s),
\qquad
g_{G_\ell\otimes A_\ell}(s)
  = g_{G_\ell}(s) + g_{A_\ell}(s).
\]

The tempered natural-gradient direction for layer \(\ell\) is evaluated in
\(O(d_{\mathrm{in}}^3 + d_{\mathrm{out}}^3)\) time via factor
eigendecompositions \(\hat A_\ell = Q_A\operatorname{diag}(\alpha)Q_A^\top\),
\(\hat G_\ell = Q_G\operatorname{diag}(\gamma)Q_G^\top\):

\[
P_\ell = Q_G\Bigl(
  \operatorname{diag}(\tilde\gamma^{-s_\ell})
  \bigl(Q_G^\top \tilde\nabla W_\ell Q_A\bigr)
  \operatorname{diag}(\tilde\alpha^{-s_\ell})
\Bigr)Q_A^\top,
\]

with bias-corrected EMA covariances, Martens-Grosse factored damping and KL
trust-region clipping, heavy-ball momentum, and decoupled weight decay.  The
adaptive variant chooses \(s_\ell = \operatorname{clip}(c/\sqrt{g_{G_\ell}(0)+g_{A_\ell}(0)}, s_{\min}, 1)\).


