# One-Step Generative Modeling via Wasserstein Gradient Flows (W-Flow)

## 0. Source and scope

- Authors: Jiaqi Han, Puheng Li, Qiushan Guo, Renyuan Xu, Stefano Ermon, Emmanuel J. Candès.
- Source: arXiv:2605.11755v2, 26 May 2026, supplied 40-page PDF.
- Project page: https://hanjq17.github.io/W-Flow/
- Paper URL: https://arxiv.org/abs/2605.11755
- Purpose of this document: implementation-oriented reference for reproducing and extending W-Flow. Equation, algorithm, figure, and table numbers refer to the original paper. Proofs, extended derivations, and most related-work discussion are omitted. Figures are summarized in text. Results are author-reported, not independently reproduced.
- Sections labeled **Implementation notes** contain practical recommendations or algebraic reformulations, not additional claims about the authors' implementation. Unspecified experimental details must not be treated as reported settings.

## 1. Core idea

W-Flow trains a deterministic neural generator $f_\theta:\mathbb R^m\to\mathbb R^n$ to map samples from a reference distribution $p_{\mathrm{ref}}$ (e.g., Gaussian noise) directly to samples from a target distribution $p$. The model distribution is $q_\theta=(f_\theta)_\#p_{\mathrm{ref}}$, where $\#$ denotes pushforward.

The method separates the distribution-level dynamics from neural network parameter optimization:

1. Use a Wasserstein gradient flow (WGF) of the Sinkhorn divergence to define how generated samples should move toward the data distribution.
2. Approximate the flow by batch-level entropic optimal transport (OT) between generated and real samples, and between two independently generated batches.
3. Form detached regression targets by moving generated samples along the estimated velocity field.
4. Update the generator to predict those targets for the same latent inputs.
5. Repeat during training. At inference, generate with a single forward pass, without any OT computation, time integration, or iterative denoising.

Key distinction: this is not diffusion distillation, adversarial training, or direct backpropagation through a Sinkhorn divergence loss. The Sinkhorn divergence specifies the particle velocity; a squared regression loss trains the generator. The generator is trained from scratch, although the large-scale image experiments use pretrained feature encoders and autoencoders.

## 2. Notation

| Symbol | Meaning |
|---|---|
| $p_{\mathrm{ref}}$ | Input/reference distribution |
| $p$ | Target data distribution |
| $q_\theta$ | Current generator output distribution |
| $z_i,z'_\ell$ | Independently sampled generator inputs |
| $x_i=f_\theta(z_i)$ | Generated query particle, with gradient |
| $x'_\ell=f_\theta(z'_\ell)$ | Independently generated reference particle |
| $y_j$ | Real data particle |
| $N,N',M$ | Query, generated reference, and real batch sizes (Algorithm 1 uses $N'=N$) |
| $a,b$ | Source and destination probability weights in an OT solve |
| $\varepsilon>0$ | Entropic regularization parameter |
| $L$ | Number of Sinkhorn iterations |
| $\eta>0$ | Particle displacement step size, separate from optimizer learning rate |
| $\operatorname{sg}$ | Stop-gradient/detach operator |
| $c,w$ | Class condition and guidance strength |
| $\phi$ | Feature map used to compute particle velocities and loss |
| NFE | Number of generator function evaluations at inference |

## 3. Distribution-level training dynamics (Sections 3.1–3.2)

### 3.1. Incremental transport and Wasserstein gradient flow

Define a sequence of local maps $g^{(k)}$ and ideal generators $f^{(k)}$ (Eqs. 1–2):

$$
q^{(k+1)}=g^{(k)}_\#q^{(k)},\qquad f^{(k+1)}=g^{(k)}\circ f^{(k)},
$$

$$
g^{(k)}(x)=x+\eta V^{(k)}(x).
$$

The ideal distribution flow for an energy functional $\mathcal F(q)$ is (Eqs. 4–5):

$$
\partial_t q_t=\nabla\cdot\left(q_t\nabla\frac{\delta\mathcal F}{\delta q}(q_t)\right),\qquad
\partial_t q_t+\nabla\cdot(q_t V_t)=0,
$$

$$
V_t(x)=-\nabla_x\frac{\delta\mathcal F}{\delta q}(q_t)(x).
$$

Here $\delta\mathcal F/\delta q$ is the first variation with respect to the distribution. Choose $\mathcal F(q)=D(q\|p)$ with minimizer $p$. Explicit Euler discretization with time $t_k=k\eta$ gives $x^{(k+1)}=x^{(k)}+\eta V^{(k)}(x^{(k)})$ (Eq. 6).

Instead of explicitly composing an ever-growing chain of maps, fit a static neural generator to approximate the updated map (Eq. 3):

$$
\mathcal L^{(k)}(\theta)=\mathbb E_{z\sim p_{\mathrm{ref}}}
\left\|f_\theta(z)-g^{(k)}(\operatorname{sg}(f_{\theta^{(k)}}(z)))\right\|_2^2.
$$

The updated target is held fixed during a parameter step. The neural generator only approximates these ideal particle dynamics.

### 3.2. Entropic OT and Sinkhorn divergence

For two distributions $q,p$ with finite second moments, let $\Pi(q,p)$ be the set of joint distributions with marginals $q,p$. Entropic OT with quadratic cost (Eq. 7):

$$
\operatorname{OT}_\varepsilon(q,p)=\inf_{\pi\in\Pi(q,p)}
\left\{\int\frac12\|x-y\|_2^2\,\pi(dx,dy)+\varepsilon D_{\mathrm{KL}}(\pi\|q\otimes p)\right\}.
$$

Entropic OT is biased; its value on identical distributions is not generally zero. Debias with the Sinkhorn divergence (Eq. 8):

$$
S_\varepsilon(q,p)=\operatorname{OT}_\varepsilon(q,p)-\frac12\operatorname{OT}_\varepsilon(q,q)-\frac12\operatorname{OT}_\varepsilon(p,p).
$$

Let $\pi^\varepsilon_{q,p}$ and $\pi^\varepsilon_{q,q}$ be optimal entropic couplings. The barycentric projections are conditional means (Eq. 9):

$$
T^\varepsilon_{q,p}(x)=\int y\,\pi^\varepsilon_{q,p}(dy\mid x),\qquad
T^\varepsilon_{q,q}(x)=\int x'\,\pi^\varepsilon_{q,q}(dx'\mid x).
$$

For the quadratic cost, the negative Wasserstein gradient is (Eq. 10):

$$
\boxed{V^\varepsilon_{q,p}(x)=-\nabla_x\frac{\delta S_\varepsilon(\cdot,p)}{\delta q}(q)(x)=T^\varepsilon_{q,p}(x)-T^\varepsilon_{q,q}(x).}
$$

The first projection attracts particles toward real data. Subtracting the self-transport projection corrects for the current distribution and provides a repulsive effect. Both projections are globally coordinated by mass constraints, not just local similarity. No real-to-real OT solve is needed for this training velocity since $\operatorname{OT}_\varepsilon(p,p)$ is independent of $q$.

The paper states that the population field vanishes identically only at $q=p$. This is not a claim that every finite empirical batch or every finite neural model is free of spurious equilibria or mode collapse. See Section 9 below for the scope of the theory.

## 4. Finite-batch Sinkhorn projection (Section 3.3, Algorithm 2)

### 4.1. Discrete OT problem

Given arrays $X\in\mathbb R^{N\times d}$ and $Y\in\mathbb R^{M\times d}$ and weights $a_i,b_j>0$ with $\sum_i a_i=\sum_j b_j=1$, define empirical measures $\hat q=\sum_i a_i\delta_{x_i}$ and $\hat p=\sum_j b_j\delta_{y_j}$.

$$
C_{ij}=\tfrac12\|x_i-y_j\|_2^2,\qquad C\in\mathbb R^{N\times M}.
$$

The optimal coupling $P\in\mathbb R_+^{N\times M}$ solves (Eq. 11, equivalent up to constants for fixed marginals):

$$
\min_{P\ge0}\ \sum_{ij}C_{ij}P_{ij}+\varepsilon\sum_{ij}P_{ij}(\log P_{ij}-1),
\qquad P\mathbf1_M=a,\quad P^\top\mathbf1_N=b.
$$

Use $a=\mathbf1_N/N$, $b=\mathbf1_M/M$ for the paper's Algorithm 2. The Gibbs kernel is $K_{ij}=\exp(-C_{ij}/\varepsilon)$. Sinkhorn-Knopp alternately rescales rows and columns:

$$
v^{(0)}=\mathbf1_M,
$$
$$
u^{(\ell+1)}=a\oslash(Kv^{(\ell)}),\qquad
v^{(\ell+1)}=b\oslash(K^\top u^{(\ell+1)}),\quad \ell=0,\ldots,L-1,
$$

$$
P=\operatorname{diag}(u^{(L)})K\operatorname{diag}(v^{(L)}).
$$

$\oslash$ means elementwise division. The barycentric projection returned by Algorithm 2 is

$$
T_i=\frac{1}{a_i}\sum_{j=1}^M P_{ij}y_j,\qquad
T=\operatorname{diag}(a)^{-1}PY\in\mathbb R^{N\times d}.
$$

For uniform source weights, this is $T=NPY$, not merely $PY$.

### 4.2. Algorithm 2 pseudocode (literal scaling form)

```python
# All operations in this function are detached from autograd.
def sinkhorn_projection(X, Y, epsilon, L):
    N, M = len(X), len(Y)
    a = ones(N) / N
    b = ones(M) / M
    C = 0.5 * pairwise_squared_euclidean(X, Y)  # [N, M]
    K = exp(-C / epsilon)
    v = ones(M)
    for _ in range(L):
        u = a / (K @ v)
        v = b / (K.T @ u)
    P = u[:, None] * K * v[None, :]
    return (P @ Y) / a[:, None]  # [N, d]
```

### 4.3. Implementation notes: stable log-domain Sinkhorn

The paper specifies the scaling algorithm above, not a particular numerical stabilization implementation. In high-dimensional spaces or for small $\varepsilon$, directly computing $K$ can underflow. An algebraically equivalent log-domain formulation is:

$$
A=-C/\varepsilon,\qquad r^{(0)}=\mathbf0_M,
$$
$$
s_i^{(\ell+1)}=\log a_i-\operatorname{LSE}_j(A_{ij}+r_j^{(\ell)}),
$$
$$
r_j^{(\ell+1)}=\log b_j-\operatorname{LSE}_i(A_{ij}+s_i^{(\ell+1)}),
$$
$$
\log P_{ij}=s_i^{(L)}+A_{ij}+r_j^{(L)}.
$$

Here $\operatorname{LSE}$ denotes logsumexp, $s=\log u$ and $r=\log v$. Preserve the same update order and initialization when comparing to the paper.

```python
def sinkhorn_projection_log(X, Y, epsilon, L):
    N, M = len(X), len(Y)
    C = 0.5 * pairwise_squared_euclidean(X, Y)
    A = -C / epsilon
    log_a = full((N,), -log(N))
    log_b = full((M,), -log(M))
    r = zeros(M)
    for _ in range(L):
        s = log_a - logsumexp(A + r[None, :], dim=1)
        r = log_b - logsumexp(A + s[:, None], dim=0)
    log_P = s[:, None] + A + r[None, :]
    P_over_a = exp(log_P - log_a[:, None])
    return P_over_a @ Y
```

- Compute pairwise costs without materializing a `[N,M,d]` tensor when possible: use $\|x_i\|^2+\|y_j\|^2-2x_i^\top y_j$ and clamp small negative roundoff to zero.
- Use float32 or higher precision for the solver and monitor nonfinite values.
- Record row/column marginal residuals, e.g. $\|P\mathbf1-a\|_1$ and $\|P^\top\mathbf1-b\|_1$. After finite $L$ and a final column update, row marginals need not be exact. Dividing by the actual row sum rather than $a_i$ changes the finite-iteration method; document it if adopted.
- Dense costs require $O(NMd)$ arithmetic and $O(NM)$ storage; scaling requires $O(LNM)$ arithmetic. Solve cross-transport and self-transport separately. Feature-space grouping can change the total cost.
- The scale of feature distances determines effective regularization; $\varepsilon=0.05$ on one representation is not necessarily equivalent to $0.05$ on another. Do not silently change feature scaling or divide the cost by dimension.

### 4.4. Two-batch self-transport estimator (Eqs. 12–13)

Independently sample query latents $z_i$ and reference latents $z'_\ell$ from $p_{\mathrm{ref}}$. Define $X=f_\theta(Z)$, $X'=f_\theta(Z')$, and real data $Y$. Use the same current generator parameters for both generated batches.

$$
P^+=\operatorname{SinkhornPlan}(X,Y),\qquad P^-=\operatorname{SinkhornPlan}(X,X'),
$$
$$
T_i^+=\frac1{a_i}\sum_j P^+_{ij}y_j,\qquad
T_i^-=\frac1{a_i}\sum_\ell P^-_{i\ell}x'_\ell,
$$
$$
V_i=T_i^+-T_i^-.
$$

Self-transport variants:

| Variant | Computation | Paper's finding |
|---|---|---|
| One batch, no mask | $T(X,X)$ | Zero diagonal distances encourage self-matching; poor tail coverage and high FID |
| One batch, diagonal mask | $T(X,X)$ with $C_{ii}=+\infty$ | Removes exact self-match but introduces batch-size-dependent bias |
| Two independent batches (default) | $T(X,X')$ | Avoids forced self-match and diagonal exclusion; best ablation result |

The diagonal-masked one-batch reference distribution for query $i$ effectively excludes $x_i$, producing $(B-1)^{-1}\sum_{j\ne i}\delta_{x_j}$ (Appendix A.2). The authors describe the structural bias as $O(1/B)$. Figure 7 compares batch sizes 64, 128, 256 and shows better concentration around true modes with two-batch estimation, particularly for smaller batches.

## 5. Generator training and inference (Algorithm 1, Section 3.4)

### 5.1. Unconditional training

For each generated query, create a fixed regression target:

$$
\tilde x_i=\operatorname{sg}(x_i+\eta V_i).
$$

Minimize the regression loss (Eq. 14):

$$
\boxed{\mathcal L_{\mathrm{W\text{-}Flow}}(\theta)=\frac1N\sum_{i=1}^N\|f_\theta(z_i)-\operatorname{sg}(x_i+\eta V_i)\|_2^2.}
$$

```python
for step in range(training_steps):
    z = sample_reference(N)
    z_ref = sample_reference(N)  # independent latent draws
    y = sample_real(M)
    x = generator(z)             # retain gradient

    with no_grad():
        x_ref = generator(z_ref)
        t_pos = sinkhorn_projection(x.detach(), y, epsilon, L)
        t_self = sinkhorn_projection(x.detach(), x_ref, epsilon, L)
        velocity = t_pos - t_self
        target = x.detach() + eta * velocity

    loss = ((x - target)**2).flatten(1).sum(dim=1).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

Pseudocode assumes the particles are represented as vectors for the OT solver and as batched tensors for the generator. Reshape image tensors consistently. Any EMA or gradient clipping is additional optimizer machinery, configured separately in Section 8.

### 5.2. Stop-gradient and loss reduction (implementation notes)

- The query branch $f_\theta(z)$ must retain its gradient. The entire target, including the query copy, both projections, and second generated batch, must be detached.
- Never replace the loss with $\|\eta V\|^2$ computed on a detached velocity: that has no generator gradient. The numeric loss at the current parameters equals $\eta^2N^{-1}\sum_i\|V_i\|^2$, but its gradient is obtained through the non-detached prediction.
- For the exact reduction in Eq. 14, sum the squared differences across all coordinates, then average across particles. An elementwise mean divides additionally by the feature dimension; if used, record that choice since it changes gradient scale.
- At the current parameters, the gradient is $-2\eta N^{-1}\sum_i J_\theta f_\theta(z_i)^\top V_i$; this identity explains why detaching the target preserves the intended direction.
- The paper uses fresh latent batches rather than explicitly maintaining a fixed population of particles across neural training steps.
- $\eta$ is a particle-space step size, not the optimizer learning rate. The paper commonly sets $\eta=1$.
- The training loss is an update magnitude, not a direct measurement of generation quality. Finite solver error and sampling noise can affect it. Use independent evaluation metrics.

### 5.3. Feature-space W-Flow

For high-dimensional images, the paper computes the velocity and regression objective in a feature representation. A feature map $\phi:\mathbb R^n\to\mathbb R^d$ is applied to queries, generated references, and real samples. Define

$$
H=\phi(f_\theta(Z)),\qquad H'=\phi(f_\theta(Z')),\qquad R=\phi(Y),
$$
$$
V_\phi=T^\varepsilon(H,R)-T^\varepsilon(H,H'),
$$
$$
\mathcal L_\phi=\frac1N\sum_i\left\|h_i-\operatorname{sg}(h_i+\eta V_{\phi,i})\right\|_2^2.
$$

With multiple feature maps $\phi_k$, sum their losses, $\mathcal L=\sum_k\mathcal L_{\phi_k}$. Section 3.4 specifies this idea but does not enumerate the feature layers, feature normalization, spatial grouping, or exact loss scaling inherited from Drifting Model [14].

**Implementation notes:** if using a fixed pretrained encoder, freeze its weights but keep its query forward pass differentiable with respect to generator outputs. Only the reference branches and regression targets should be computed without gradients. Directly adding a feature-space velocity to an image tensor is incorrect. If using pixel space as a smaller experiment, set $\phi$ to the identity and label this as an adaptation.

### 5.4. Inference

```python
with no_grad():
    z = sample_reference(num_samples)
    samples = generator(z)
    # If the generator outputs autoencoder latents:
    # samples = decoder(samples)
```

Conditional generation uses $f_\theta(z,c,w)$ instead. NFE = 1 for the generator; decoding, when applicable, is additional computation included in the paper's wall-clock throughput benchmarks.

## 6. Conditional generation and classifier-free guidance (CFG)

Let $p_c=p(\cdot\mid c)$, $q_c=q_\theta(\cdot\mid c)$, and $p_u=p(\cdot\mid\varnothing)$ (unconditional marginal data). The paper contrasts two mechanisms.

### 6.1. Velocity guidance (default; Eq. 16)

$$
\boxed{\tilde V^{\varepsilon,w}(x)=
\underbrace{T^\varepsilon_{q_c,p_c}(x)-T^\varepsilon_{q_c,q_c}(x)}_{\text{conditional W-Flow}}
+w\underbrace{\left(T^\varepsilon_{q_c,p_c}(x)-T^\varepsilon_{q_c,p_u}(x)\right)}_{\text{guidance correction}}.}
$$

For class $c$, compute three separate Sinkhorn projections from the same query batch: to real class-$c$ data, independently generated class-$c$ data, and unconditional real data. Then use the same detached target regression as before. For $w=0$, the unconditional projection can be omitted because its coefficient is zero.

```python
# conceptual per-class computation; z_ref independently sampled
x = generator(z, c, w)
with no_grad():
    x_ref = generator(z_ref, c, w)
    t_cond = sinkhorn_projection(x.detach(), y_cond, epsilon, L)
    t_self = sinkhorn_projection(x.detach(), x_ref, epsilon, L)
    t_uncond = sinkhorn_projection(x.detach(), y_uncond, epsilon, L)
    V = (t_cond - t_self) + w * (t_cond - t_uncond)
    target = x.detach() + eta * V
loss = squared_regression(x, target)
```

The pseudocode expresses a per-condition batch interpretation of Eq. 16; exact grouping of guidance scales and feature positions in the authors' large-scale implementation is not specified. The generator is conditioned on $w$ during training, with random guidance scales, and uses one forward pass with the chosen $w$ at inference. Do not apply an additional diffusion-style two-forward-pass CFG formula at inference.

### 6.2. Distribution guidance (comparison; Eq. 15)

Instead of adding a velocity correction, change the repulsive distribution:

$$
\tilde q_\theta^w(\cdot\mid c)=\frac{q_c+w p_u}{1+w}.
$$

Use an additional unconditional real reference batch with total importance weight $w$ relative to the generated reference batch. For uniform weights within each group, the normalized self/reference weights are $1/((1+w)N')$ per generated reference and $w/((1+w)N_u)$ per unconditional reference. For $w=0$, omit the latter group. The authors describe its implied target as the linear extrapolation $p_c+w(p_c-p_u)$, which is not necessarily a valid probability density.

Velocity guidance instead has a link to standard CFG: with KL energy, the effective target is

$$
p_w(x\mid c)=\frac1{Z_w(c)}p(x\mid c)\left(\frac{p(x\mid c)}{p(x\mid\varnothing)}\right)^w.
$$

The corresponding KL energy is $(1+w)D_{\mathrm{KL}}(q_c\|p_c)-wD_{\mathrm{KL}}(q_c\|p_u)$ (Appendix A.3). For Sinkhorn energy, the authors do not provide a closed-form guided target. Figure 8 demonstrates that velocity guidance concentrates samples near the conditional Gaussian mode as $w$ increases, whereas distribution guidance can scatter particles away from it.

For unconditional imbalanced generation, omit class conditioning and CFG. This allows the generator itself to learn the imbalanced mixture rather than enforcing class proportions externally through conditional label sampling.

## 7. Alternative velocity fields and comparison with Drifting Model (Appendix A)

The W-Flow regression procedure is independent of the selected velocity field. For ablations, keep the generator and detached regression structure fixed and replace the velocity estimator.

### 7.1. Squared maximum mean discrepancy (MMD)

For a differentiable positive-definite kernel $k$, choose

$$
\mathcal F_{\mathrm{MMD}}(q)=\tfrac12\operatorname{MMD}^2(q,p),
$$

$$
\operatorname{MMD}^2(q,p)=\mathbb E_{x,x'\sim q}k(x,x')-2\mathbb E_{x\sim q,y\sim p}k(x,y)+\mathbb E_{y,y'\sim p}k(y,y'),
$$

where the paired draws are independent. The population field and its two-batch estimator are

$$
V_{q,p}^{\mathrm{MMD}}(x)=\int\nabla_x k(x,y)\,p(dy)-\int\nabla_x k(x,y)\,q(dy),
$$

$$
\hat V^{\mathrm{MMD}}(x_i)=\sum_j b_j\nabla_x k(x_i,y_j)-\sum_\ell a'_\ell\nabla_x k(x_i,x'_\ell).
$$

For the Gaussian kernel $k_\sigma(x,y)=\exp(-\|x-y\|_2^2/(2\sigma^2))$ with uniform batch weights:

$$
\hat V^{\mathrm{MMD}}(x_i)=\frac{1}{M\sigma^2}\sum_j (y_j-x_i)k_\sigma(x_i,y_j)
-\frac{1}{N'\sigma^2}\sum_\ell(x'_\ell-x_i)k_\sigma(x_i,x'_\ell).
$$

Failure mechanism: distant modes can have very small kernel weights and therefore very small attraction gradients. The paper does not specify exact bandwidths for the reported ImageNet MMD ablation.

### 7.2. KL divergence via kernel density estimation (KDE)

For smooth positive densities, $\mathcal F_{\mathrm{KL}}(q)=D_{\mathrm{KL}}(q\|p)$ induces

$$
V^{\mathrm{KL}}_{q,p}(x)=\nabla_x\log p(x)-\nabla_x\log q(x).
$$

Approximate both densities using the same Gaussian kernel $k_\sigma$ and weighted empirical batches:

$$
\hat p_\sigma(x)=\sum_j b_j k_\sigma(x,y_j),\qquad
\hat q_\sigma(x)=\sum_\ell a'_\ell k_\sigma(x,x'_\ell).
$$

The KDE score is $\nabla_x\log\hat p_\sigma(x)=\frac{\sum_j b_j\nabla_x k_\sigma(x,y_j)}{\sum_j b_j k_\sigma(x,y_j)}$, and similarly for $q$. The resulting velocity simplifies to

$$
\hat V^{\mathrm{KL}}(x_i)=\frac1{\sigma^2}\left[
\frac{\sum_j b_j k_\sigma(x_i,y_j)y_j}{\sum_j b_j k_\sigma(x_i,y_j)}-
\frac{\sum_\ell a'_\ell k_\sigma(x_i,x'_\ell)x'_\ell}{\sum_\ell a'_\ell k_\sigma(x_i,x'_\ell)}\right].
$$

Implementation note: normalized kernel weights can be computed using softmax over $\log b_j-\|x_i-y_j\|^2/(2\sigma^2)$ and the analogous self-reference logits. This estimator is local, unlike the Sinkhorn projections, which additionally enforce column marginals. KDE is difficult in high dimensions. Exact bandwidths used for the paper's KL ablation are not specified.

### 7.3. Drifting Model comparison

Reference [14]: Mingyang Deng, He Li, Tianhong Li, Yilun Du, Kaiming He, *Generative Modeling via Drifting*, arXiv:2602.04770.

Both methods train static generators by detached regression against particle displacements, but their velocity estimators differ. Figure 9 (p. 24) illustrates Drifting Model using a combined kernel matrix of query-to-real and query-to-generated similarities, with diagonal masking on generated self-matches. Row and column softmax normalizations are computed separately, and their elementwise geometric mean is used to form positive and negative interaction weights. W-Flow instead solves two separate balanced OT problems using Sinkhorn iteration, with independent generated references.

The following structural description is not a complete official Drifting Model specification: if $K_{\mathrm{row}}$ and $K_{\mathrm{col}}$ are the two normalizations shown in Fig. 9, their combination is $\widetilde K=\sqrt{K_{\mathrm{row}}\odot K_{\mathrm{col}}}$. The positive and negative blocks give weighted particle interactions. Consult Algorithm 2 of [14] for the complete baseline, including any subsequent weighting, temperature, and normalization conventions. Do not use the KDE-KL baseline as a substitute for Drifting Model and do not claim that reproducing Figure 9 alone exactly reproduces [14].

## 8. Experiments and reported configurations

### 8.1. ImageNet 256x256 (Sections 4.1–4.2, Appendix C)

- Class-conditional generation; generators are trained from scratch.
- Use SD-VAE latent space (32x32x4 latent per 256x256 image), a DiT-style generator inherited from Drifting Model [14], and pretrained latent masked-autoencoder (latent-MAE) feature extractors from [14].
- FID is evaluated using 50,000 generated images. Main comparisons also report Inception Score (IS) and NFE.
- Ablations train for 100 epochs; main models for 1,280 epochs.
- Paper reports training on eight Nvidia H100 GPU nodes, 80 GB per GPU. L/2 training takes approximately three days. This is not a hardware requirement for the basic algorithm; the large-scale configurations should not be assumed feasible on a laptop.

#### Generator and feature encoder (Table 5, p. 34)

| Setting | Ablation | B/2 | L/2 | XL/2 |
|---|---:|---:|---:|---:|
| Architecture | DiT-B/2 | DiT-B/2 | DiT-L/2 | DiT-XL/2 |
| Input size | 32x32x4 | 32x32x4 | 32x32x4 | 32x32x4 |
| Patch size | 2x2 | 2x2 | 2x2 | 2x2 |
| Hidden dimension | 768 | 768 | 1024 | 1152 |
| Depth | 12 | 12 | 24 | 28 |
| Register tokens | 16 | 16 | 16 | 16 |
| Style embedding tokens | 32 | 32 | 32 | 32 |
| Feature encoder | ResNet | ResNet | ResNet | ResNet |
| Encoder pretraining | latent-MAE | latent-MAE | latent-MAE | latent-MAE |
| ResNet base width | 256 | 640 | 640 | 640 |
| MAE pretraining epochs | 192 | 1280 | 1280 | 1280 |
| Classification fine-tune | none | 3000 steps | 3000 steps | 3000 steps |

Shared ResNet settings: input size 32x32x4; first convolution stride 1; bottleneck blocks; blocks per stage `[3,4,6,3]`; spatial sizes `[32x32,16x16,8x8,4x4]`; MAE masking ratio 50%.

#### Optimization and transport (Table 5)

AdamW for all configurations, $\beta_1=0.9$, $\beta_2=0.95$.

| Setting | Ablation | B/2 | L/2 | XL/2 |
|---|---:|---:|---:|---:|
| Learning rate | 2e-4 | 4e-4 | 4e-4 | 3e-4 |
| Weight decay | 0.01 | 0.0 | 0.01 | 0.01 |
| Warmup steps | 5000 | 10000 | 10000 | 10000 |
| Gradient clip | 2.0 | 2.0 | 2.0 | 2.0 |
| Training steps | 30000 | 200000 | 200000 | 200000 |
| Training epochs | 100 | 1280 | 1280 | 1280 |
| EMA decay | 0.999 | 0.999 | 0.999 | 0.999 |
| Class labels $N_c$ | 64 | 128 | 128 | 128 |
| Real positives $N_{\mathrm{pos}}$ | 64 | 64 | 64 | 128 |
| Generated samples $N_{\mathrm{neg}}$ | 64 | 64 | 64 | 64 |
| Effective batch $N_c N_{\mathrm{neg}}$ | 4096 | 8192 | 8192 | 8192 |
| Sinkhorn iterations $L$ | 10 | 10 | 1 | 1 |
| Regularization $\varepsilon$ | 0.05 | 0.05 | 0.05 | 0.01 |
| Particle step size $\eta$ | 1.0 | 1.0 | 1.0 | 1.0 |
| Unconditional real samples $N_{\mathrm{uncond}}$ | 16 | 32 | 32 | 32 |

Table 5 defines effective batch by query count, not total generated forwards or all reference particles. Algorithm 1 additionally requires an independent generated reference batch. Exact large-scale batching/reuse details are not given in the PDF. The learning-rate schedule beyond warmup and exact EMA evaluation procedure are not fully specified.

#### CFG (Table 5)

All configurations draw $w\in[0,3]$ during training. Search over $w\in[0,2.5]$ at inference.

| Configuration | Training distribution of $w$ |
|---|---|
| Ablation | density proportional to $(w+1)^{-3}$ |
| B/2 | density proportional to $(w+1)^{-5}$ |
| L/2 | 50% $w=0$; 50% density proportional to $(w+1)^{-3}$ |
| XL/2 | 20% $w=0$; 80% density proportional to $(w+1)^{-4}$ |

#### Ablation results (Tables 2, 7–9)

All FIDs below use 50,000 images and the 100-epoch ablation setup unless stated otherwise. Lower is better.

Energy functional comparison (distribution guidance):

| Method | FID |
|---|---:|
| Drifting Model | 8.46 |
| MMD | 10.40 |
| KL | 10.17 |
| Sinkhorn | 7.29 |

Quadratic-cost Sinkhorn: guidance and regularization:

| $\varepsilon$ | Guidance | FID |
|---:|---|---:|
| 0.05 | distribution | 7.29 |
| 0.05 | velocity | 7.08 |
| 0.025 | velocity | 7.11 |
| 0.075 | velocity | 7.26 |

Cost and self-transport estimator (Table 2c):

| Cost | Diagonal mask | Two batches | FID |
|---|---|---|---:|
| $\|x-y\|_2$ | no | yes | 7.16 |
| $\tfrac12\|x-y\|_2^2$ | no | yes | 7.08 |
| $\tfrac12\|x-y\|_2^2$ | no | no | 17.57 |
| $\tfrac12\|x-y\|_2^2$ | yes | no | 7.45 |

The quadratic cost is the default. The alternative Euclidean cost is an empirical ablation, not the quadratic-cost derivation in Eq. 10.

Sinkhorn iterations (Table 7, distribution guidance):

| $L$ | FID |
|---:|---:|
| 1 | 7.92 |
| 5 | 7.45 |
| 10 | 7.29 |
| 20 | 7.33 |

Performance plateaus around 10 iterations in this ablation; note that main L/2 and XL/2 models use only one iteration.

KL guidance (Table 8): distribution guidance FID 10.17; velocity guidance FID 7.68.

Euclidean-cost regularization (Table 9, velocity guidance):

| $\varepsilon$ | FID |
|---:|---:|
| 0.025 | 7.19 |
| 0.05 | 7.16 |
| 0.075 | 7.40 |

#### Main generation results (Table 3)

Selected comparison methods on ImageNet 256x256. `Parameters` counts generator plus decoder (where listed). All applicable methods use CFG; generators are trained from scratch without distillation from a teacher.

| Method | Parameters | NFE | FID | IS |
|---|---|---:|---:|---:|
| BigGAN | 112M | 1 | 6.95 | 152.8 |
| StyleGAN-XL | 166M | 1 | 2.30 | 265.1 |
| MeanFlow-XL/2 | 676M+49M | 1 | 3.43 | not reported |
| iMeanFlow-XL/2 | 610M+49M | 1 | 1.72 | 282.0 |
| Drifting B/2 | 133M+49M | 1 | 1.75 | 263.2 |
| Drifting L/2 | 463M+49M | 1 | 1.54 | 258.9 |
| W-Flow B/2 | 133M+49M | 1 | 1.52 | 271.8 |
| W-Flow L/2 | 463M+49M | 1 | 1.35 | 272.5 |
| W-Flow XL/2 | 679M+49M | 1 | 1.29 | 265.4 |
| DiT-XL/2 | 675M+49M | 250x2 | 2.27 | 278.2 |
| SiT-XL/2 | 675M+49M | 250x2 | 2.06 | 270.3 |
| SiT-XL/2+REPA | 675M+49M | 250x2 | 1.42 | 305.7 |
| LightningDiT-XL/2 | 675M+70M | 250x2 | 1.35 | 295.3 |
| RAE+DiTDH-XL/2 | 839M+415M | 50x2 | 1.13 | 262.6 |

W-Flow achieves the best one-step FID in the authors' comparison, not the best FID over every multi-step model. Figure 4 shows the FID/IS tradeoff as guidance increases; generated samples become more class-specific. Appendix F includes uncurated sample grids at $w=0.15$ (L/2, XL/2, B/2) and $w=2.0$ (XL/2).

#### Training convergence (Table 4)

| Method | Epochs | B/2 FID | L/2 FID |
|---|---:|---:|---:|
| Drifting | 1280 | 1.75 | 1.54 |
| W-Flow | 384 | 1.75 | 1.55 |
| W-Flow | 640 | 1.63 | 1.46 |
| W-Flow | 1280 | 1.52 | 1.35 |

This is a convergence comparison by training epochs, not a measured wall-clock training speed comparison.

#### Sampling throughput (Appendix D, Table 6)

Measured using a single H100, batch size 4; includes latent preparation and VAE decoding. Multi-step models use 250 sampling steps with CFG. Speedup is relative to SiT-XL/2.

| Method | FID | Images/sec | Speedup |
|---|---:|---:|---:|
| W-Flow B/2 | 1.52 | 107.76 | 115.87x |
| W-Flow L/2 | 1.35 | 84.88 | 91.27x |
| W-Flow XL/2 | 1.29 | 77.88 | 83.74x |
| LightningDiT-XL/2 | 1.35 | 1.14 | 1.22x |
| SiT-XL/2 | 2.06 | 0.93 | reference |

These are hardware- and implementation-specific measurements, not universal expected speedups.

### 8.2. FFHQ latent-space experiments (Section 4.3, Appendix C)

Use 60,000 training images in the 512-dimensional latent space of a pretrained Adversarial Latent Autoencoder (ALAE; ref. [50]). The generator is a 4-layer MLP with hidden dimension 1024, LayerNorm and SiLU activations in hidden blocks.

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | constant 2e-4 |
| Adam betas | (0.9, 0.95) |
| Weight decay | 0 |
| Gradient clip | 5.0 |
| EMA | 0.999 |
| Generated query batch $N$ | 64 |
| Real target batch $M$ | 64 |
| Generated reference batch | independent; Algorithm 1 uses $N$ |
| Particle step size $\eta$ | 1 |
| Cost | half squared Euclidean distance |
| Regularization $\varepsilon$ | 0.02 |
| Sinkhorn iterations $L$ | 10 |
| Self-transport | two batches, no diagonal mask |

Number of optimization steps, exact latent scaling, age-annotation source and split construction details are not reported in the supplied text.

#### Mode coverage experiment (Fig. 6b, Figs. 13–14)

- Task: unconditional generation from a standard Gaussian prior; standard generator initialization, no residual connection.
- Imbalanced target: 95% senior faces (ages 55–100) and 5% child faces (ages 0–12).
- Figure 6b: PCA scatter of generated and target latent codes. Drifting nearly drops the minority mode; W-Flow preserves visibly more of it.
- Figure 13: 100 randomly generated samples from Drifting Model, 0 child faces.
- Figure 14: 100 randomly generated samples from W-Flow, 4 child faces, near the 5% target ratio.
- These are reported sample-grid observations, not multi-seed quantitative evidence or a guarantee of exact minority proportion. The PDF does not specify how fractional class counts (e.g. 5% of 64) are realized within individual training batches.

#### Domain transfer experiment (Fig. 5b–c)

- Reference distribution is the source data distribution rather than noise.
- Source: senior faces, ages 55–100. Target: young-adult faces, ages 18–30.
- Use a residual generator $f_\theta(z)=z+\mathcal N_\theta(z)$, zero-initializing the final layer of the residual MLP so that $f_{\theta_0}(z)=z$.
- Evaluate latent $\ell_2$ displacement $\|f_\theta(z)-z\|_2$ on 2,000 source images and inspect paired decoded samples.
- Figure 5 shows shorter latent transport distances and visually better identity preservation than Drifting Model. No quantitative identity metric is provided.

### 8.3. Synthetic experiments (Figures 2, 3, 5, 6, 7, 8)

| Figure | Experiment | Observation |
|---|---|---|
| 2b | Eight-mode Gaussian mixture; visualize Sinkhorn divergence along generator training trajectory | Training approaches the target along a decreasing energy landscape |
| 3 | Learn a 2D Gaussian with one-batch vs. two-batch self-transport | One batch misses tails; two batches recover contours more faithfully |
| 5a | Oval-to-circle transfer; parametric curves sampled with uniform angles and Gaussian noise | W-Flow particle paths are shorter and more coordinated than Drifting paths; plotted at epochs 2000 and 5000 |
| 6a | Imbalanced 2D Gaussian mixture: six tightly concentrated dominant modes, two distant minority modes | Drifting collapses on dominant modes, while W-Flow covers all eight |
| 7 | Same imbalanced mixture; compare masked one-batch and two-batch estimators at batch sizes 64, 128, 256 | Two-batch estimation remains more robust at small batch sizes |
| 8 | Conditional three-mode Gaussian mixture, one class per mode; guidance $w=0,0.5,1,1.5$ | Velocity guidance concentrates on conditional modes; distribution guidance can scatter samples |

The exact means, covariance matrices, component probabilities, curve parameters, noise variance, and full toy training configurations are not specified in the supplied PDF. Recreating these qualitative experiments with independently chosen parameters is an adaptation, not an exact reproduction.

#### Optional energy landscape visualization (Fig. 2b, Appendix C)

The authors train for 20,000 iterations and save a checkpoint every 400 iterations, including the initial checkpoint (51 total, indexed $k=0,\ldots,50$). Define $d_k=\theta_{k+1}-\theta_k$ for $k=0,\ldots,49$. Sample a random parameter-space direction $v$, project it onto the orthogonal complement of $\operatorname{span}\{d_k\}$, and normalize it.

For a horizontal coordinate $s\in[k,k+1]$ and transverse coordinate $r$:

$$
\theta_{s,r}=\theta_k+(s-k)d_k+rv.
$$

For $s<0$ extend as $\theta_0+sd_0+rv$; for $s>50$ extend as $\theta_{50}+(s-50)d_{49}+rv$. Plot $S_\varepsilon(q_{\theta_{s,r}},p)$ on a logarithmic scale, with saved checkpoints along $r=0$. Implementation note: for reproducible comparisons, keep the evaluation latents and target sample set fixed across grid points; this is a recommendation, not a reported paper setting.

## 9. Theoretical guarantee and limits (Theorem 3.1, Appendix B, Appendix G)

Theorem 3.1 / Theorem B.4 establishes convergence of explicit Euler particle dynamics to the population continuity equation on any fixed finite time interval $[0,T]$, under suitable velocity regularity conditions. For initial particles sampled i.i.d. from $q_0$, empirical target $\hat p_M$, particle update $x_i^{(k+1)}=x_i^{(k)}+\eta V_{\hat q_k^N,\hat p_M}(x_i^{(k)})$, and the associated piecewise-linear interpolation $\hat q_t^{N,M,\eta}$:

$$
\sup_{t\in[0,T]}W_2(\hat q_t^{N,M,\eta},q_t)\longrightarrow0\quad\text{almost surely as }N,M\to\infty,\ \eta\to0.
$$

The assumptions include linear growth and Lipschitz dependence of the field on positions and distributions. Proposition B.7 verifies the relevant assumptions for Sinkhorn velocity with fixed $\varepsilon>0$ and bounded supports of $q_0,p$, by localization over finite time intervals. The theorem as formally written uses an empirical distribution-dependent particle field; it does not explicitly analyze independent neural reference-batch resampling or finite Sinkhorn iteration error in Algorithm 1.

Important distinctions:

- The result controls finite-time particle approximation, not convergence of finite neural-network optimization to the global optimum.
- It is not an unconditional proof that $q_t\to p$ as $t\to\infty$ for every distribution. The paper references a global convergence result for Gaussian distributions [25].
- The theorem does not guarantee that finite $N$, finite $M$, finite $L$, or practical $\eta=1$ reproduces the ideal dynamics exactly.
- The bounded-support Sinkhorn verification does not automatically extend to unbounded Gaussian initial distributions.
- The paper empirically evaluates only ImageNet 256x256, FFHQ, and toy examples. Other datasets and modalities remain unverified by the paper.
- Large-scale experiments rely on pretrained feature encoders/autoencoders; feature selection is heuristic. The method avoids adversarial optimization and differentiation through Sinkhorn iterations, but it still incurs OT and extra reference forwards during training.

## 10. Implementation and evaluation checklist (additional recommendations, not reported paper settings)

This section translates the paper into engineering checks suitable for small-scale reproduction or extensions.

### 10.1. Minimum implementation

- `pairwise_cost(X, Y)`: half squared Euclidean distances, nonnegative, handles rectangular batches.
- `sinkhorn_plan(X, Y, epsilon, L, a=None, b=None)`: balanced plan with optional nonuniform weights for distribution guidance.
- `sinkhorn_projection(X, Y, ...)`: conditional mean using prescribed source marginal.
- `wflow_velocity(X, X_ref, Y, ...)`: difference of cross- and self-transport barycenters.
- `wflow_loss(generator, Z, Z_ref, Y, ...)`: differentiable predictions against fully detached targets.
- Optional features, conditional labels, guidance, one-batch variants, MMD and KDE-KL velocities.
- Inference path: one generator forward, plus optional decoder; no training-only machinery.

### 10.2. Unit and numerical tests

1. Check shapes for $N\ne M$; check finite nonnegative couplings and marginal residuals.
2. Compare literal scaling and log-domain scaling on moderate costs with identical initialization and iteration count.
3. Check one-particle destination: with $M=1$ and converged marginals, all projections equal the sole destination particle.
4. Check identical target and reference arrays: with the same solver settings, velocity must be zero. Do not expect exact zero for independent finite batches sampled from the same distribution.
5. Check a simple translation with equal population means shifted by a known vector; for exact balanced couplings the source-weighted mean velocity is $\sum_j b_jy_j-\sum_\ell a'_\ell x'_\ell$.
6. Ensure reference particles are independently generated, target tensors have no autograd history, query predictions have gradients, and no backpropagation occurs through the OT solver.
7. Test $w=0$ equivalence to ordinary conditional W-Flow; verify each conditional projection has the intended destination distribution.
8. Check extreme costs / small epsilon for underflow or nonfinite values. Monitor convergence as $L$ grows.
9. For feature-space training, confirm gradients flow from the feature regression loss into the generator.

### 10.3. Experimental extensions for mode coverage and image generation

For a new dataset (e.g. CIFAR-10), treat architecture, feature encoder, image normalization, epsilon, training budget, and metric configuration as new experimental choices. The source paper does not report CIFAR-10 experiments or laptop-specific hyperparameters.

- First validate on 2D synthetic data with known minority-mode probabilities; evaluate on a fixed independent generated set with known component assignment rules.
- Compare standard two-batch W-Flow, one-batch unmasked, one-batch masked, and appropriate baselines. Hold generator architecture, representation, dataset distribution, optimizer, and training budget fixed for velocity-only ablations where practical.
- For imbalance, use unconditional generation or clearly distinguish conditional generation with externally selected labels. Evaluate frequency recovery, not merely the ability to produce an image when its label is supplied.
- Record the target distribution, the generated mode proportions, rare-mode recall/coverage, and distance between distributions. For known mixture labels, total variation of the mode-frequency estimates is $\tfrac12\sum_c|\hat p_{\mathrm{gen},c}-p_{\mathrm{target},c}|$. Define an assignment method and report uncertainty, especially for rare modes. For image class-frequency estimates, report classifier accuracy and limitations; off-manifold images can be misclassified.
- Report FID (specify sample count and real reference distribution), IS if used, inference NFE, measured wall-clock throughput, and training time. Compare FID only under matched feature extractors and evaluation protocols. If evaluating against both the imbalanced target and a balanced reference, label each separately.
- Sweep batch size, epsilon, or Sinkhorn iteration count one at a time if compute is limited. Compare both equal optimizer-step budgets and wall-clock costs when possible; W-Flow has extra training computation.
- Use several independent seeds when affordable; preserve configurations, checkpoints, and raw metric outputs. Distinguish claimed reproductions from independent experiments and negative results.

## 11. Selected source references

- [8] Carlier, Chizat, Laborde. Displacement smoothness of entropic optimal transport (2024).
- [14] Deng et al. Generative modeling via drifting. arXiv:2602.04770 (2026). Source of the DiT architecture, latent-MAE encoders, and Drifting baseline.
- [17] Feydy et al. Interpolating between optimal transport and MMD using Sinkhorn divergences (2019).
- [20] Genevay, Peyre, Cuturi. Learning generative models with Sinkhorn divergences (2018).
- [25] Hardion and Lacombe. The Wasserstein gradient flow of the Sinkhorn divergence between Gaussian distributions. arXiv:2602.10726 (2026).
- [27] He et al. Sinkhorn-drifting generative models. arXiv:2603.12366 (2026).
- [28] Heusel et al. GANs trained by a two time-scale update rule converge to a local Nash equilibrium (2017). FID.
- [34] Karras, Laine, Aila. A style-based generator architecture for generative adversarial networks (2019). FFHQ.
- [47] Peebles and Xie. Scalable diffusion models with transformers (2023). DiT.
- [48] Peyre and Cuturi. Computational optimal transport (2019).
- [50] Pidhorskyi, Adjeroh, Doretto. Adversarial latent autoencoders (2020). ALAE.
- [52] Rombach et al. High-resolution image synthesis with latent diffusion models (2022). SD-VAE.
- [56] Sinkhorn and Knopp. Concerning nonnegative matrices and doubly stochastic matrices (1967).
