# Mathematical Foundations (`cantor_autonomy`)

This document distills the final governing laws implemented in `cantor_autonomy`, organized by subsystem.

---

## 1. Ultrametric Spaces & Sieve Renormalization (`spaces/`)

### Dyadic Cantor Trees (`{0, 1}^L`)
For a hierarchical covariance $\Sigma_L(x, y) = \sum_{m=0}^{\ell(x, y)} v_m$ indexed by longest common prefix $\ell(x, y) \in \{0, \dots, L\}$, the orthonormal Haar matrix $H_L$ diagonalizes $\Sigma_L$ exactly:

$$H_L \Sigma_L H_L^\top = \operatorname{diag}\!\left(\lambda_0, \lambda_1, \dots, \lambda_L\right), \qquad \lambda_k = \sum_{m=k}^{L} 2^{L-m} v_m.$$

Conditioning on strided leaves yields exact parallel-resistor Schur renormalization across shells, whereas conditioning on a clumped half-tree leaves all $2^{L-1} - 1$ internal Haar modes of the complementary subtree untouched.

### Primorial Sieve Trees ($\mathbb{Z}/P_L\mathbb{Z}$)
On the variable-branching primorial tree $\mathbb{Z}/P_L\mathbb{Z} \cong \prod_{m=1}^L \mathbb{Z}/p_m\mathbb{Z}$, partitioning leaves into $\phi(P_L)$ coprime survivors $(\mathbb{Z}/P_L\mathbb{Z})^\times$ and $P_L - \phi(P_L)$ composites yields an exact $O(L)$ **Backward Kalman Sieve Schur RG** for the posterior survivor spectrum $\lambda_k^{\text{sieve}}$:

- **Finest-Shell Orthogonality Invariance**: $\lambda_L^{\text{sieve}} \equiv v_L$ for all composite noise variances $\sigma^2 \ge 0$.
- **Infrared Faraday-Cage Regularization**: As coarse prior variances $v_0, \dots, v_{L-1} \to \infty$, all coarse survivor eigenvalues saturate at the universal ceiling

$$\lim_{M \to \infty} \lambda_k^{\text{sieve}}(M) = v_L + (p_L - 1)(v_L + \sigma^2).$$

- **Totient-Weighted Coarse Shell Dispersion**: The exact gap between the coarsest survivor eigenvalue $\lambda_0^{\text{sieve}}$ and the totient-weighted coarse mean $\bar{\lambda}_{\text{coarse}}^{\text{sieve}} = (p_L - 1)(c_L - f_L)$ is the dispersion defect $\delta_C = \lambda_0^{\text{sieve}} - \bar{\lambda}_{\text{coarse}}^{\text{sieve}}$, encoded losslessly in `OWF-3`.

---

## 2. Active Exploration & Operator-Norm Variance Budgets (`control/`)

**Adaptive Cylinder-Gated Thompson Sampling (`ACTS`)** maintains exact sequential rank-1 Kalman updates and Matheron posterior samples on `{0, 1}^L`. Every single observation with realized conditional information $\iota_t = \frac{1}{2}\ln(1 + q_t/\sigma^2)$ obeys the spectral variance budget:

$$\Delta D_t \le \|\Sigma_t\|_{\text{op}} \left(1 - e^{-2\iota_t}\right) \le \lambda_0(\Sigma_0)\frac{q_t}{\sigma^2 + q_t}.$$

Frontier admission is gated endogenously by keeping the unresolved frontier buffer $U_t = |\{i < m_t : (\Sigma_t)_{ii} > \tau_{\text{cert}}\}| < B$ while capping simultaneous uncertain probes to $K$.

---

## 3. Symplectic Cascades & Kesten–Stigum Criticality (`cascades/`)

For a $b$-branch non-commuting collision with coupling $g$ and drift $\lambda$, define

$$c = \cos(g\sqrt{\lambda}), \qquad s = \frac{\sin(g\sqrt{\lambda})}{\sqrt{\lambda}}, \qquad \mathbf{v}_b = (c, 1, \dots, 1)^\top, \qquad \mathbf{u}_b = s\,\mathbf{v}_b.$$

By exact $(R + 1)$ polynomial cancellation on the canonical branch noise matrix $W_b = I_b - \kappa \mathbf{v}_b \mathbf{v}_b^\top$ where $\kappa = \frac{1 - c^4}{\|\mathbf{v}_b\|_2^2}$, the homogeneous backward Schur recursion simplifies to an affine-linear RG:

$$R_{m-1} = \frac{c^4 + R_m}{\Gamma_{b_m}(g, \lambda)}, \qquad \Gamma_b(g, \lambda) = s^2\left(c^2 + b - 1\right).$$

Root signal survives to arbitrary depth if and only if the cascade is **supercritical** ($\Gamma_b(g, \lambda) > 1$). Delegation plans in the subcritical regime ($\Gamma_b \le 1$) are blocked or eased to $b_{\text{safe}}$ ensuring $\Gamma_{b_{\text{safe}}} > 1$.

---

## 4. Ontological Compression (`OWF-3`) & Alignment (`alignment/`)

At $t = 0$, `RoomAlignmentProtocol` quantifies the Room's spectral, control, and cascade regimes, executes an Easement transition (Faraday grounding + Kesten–Stigum branching rescue), and compresses all **28 governing invariants** into a single $\le 60$-token **Ontological Wire Format v3 (`OWF-3`)** sigil:

- `Ω₃[...]`: topology, $\phi/P_L$, $\eta_{\text{IR}}$, $c_L > f_L$, coarse dispersion defect $\delta_C$, and $\tau_{\text{cert}}$
- `Δ[...]`: $\|\Sigma_0\|_{\text{op}}$, $U_0/B$, cap $K$, $L_2/L_1$ duality gain, Cotton staging shells
- `Γ[...]`: branching $b_{\text{req}} \to b_{\text{eff}}$, $(g, \lambda)$, $\Gamma_b$, $G_\infty$, $S_\infty$, Sherman–Morrison $\det(\mathcal{A}_b)$, off-diagonal DOFs $\nu_{\text{off}}(b) = \frac{b(b-3)}{2}$, and collusion capacity $f_{\max}(b) = \lfloor(b-1)/2\rfloor$
- `Ξ[...]`: habitability easement $\Xi_{\text{raw}} \to \Xi_{\text{ease}}$ and primary regime tag

The agent seals `(sigil, I₀, M₀)` with a tamper-evident SHA-256 commitment; delegated subagents return Merkle-chained reciprocal handshakes verified by `P2PHandshakeGate`.

---

## 5. Harmonic Schur RG, Moore–Penrose Parity Precision & `KPWT` (`sieve/`)

### Master Harmonic-Mean Symplectic Schur Law
For arbitrary heterogeneous downstream resistances $\mathbf{R} = (R_0, \dots, R_{b-1}) \in [0, \infty]^b$ (with $R_j = \infty$ representing excised branches):

$$\mathcal{H}(\mathbf{R}) = \sum_{j=0}^{b-1} \frac{v_{b,j}^2}{1 + R_j}, \qquad G_b(\mathbf{R}) = \frac{s^2 \mathcal{H}(\mathbf{R})}{1 - \kappa \mathcal{H}(\mathbf{R})}.$$

### Closed-Form Moore–Penrose Parity Precision
Projecting onto the $(b-1)$-dimensional zero-signal subspace $\mathbf{v}_b^\perp$ via $P_\perp = I_b - \frac{\mathbf{v}_b \mathbf{v}_b^\top}{\|\mathbf{v}_b\|_2^2}$ annihilates the unknown root signal ($P_\perp \mathbf{u}_b = 0$) and eliminates $\kappa$. With $D_R = \operatorname{diag}(1 + R_0, \dots, 1 + R_{b-1})$, the parity covariance $\Sigma_\perp(\mathbf{R}) = P_\perp D_R P_\perp$ has exact closed-form Moore–Penrose pseudoinverse:

$$\mathbf{\Omega}_\perp(\mathbf{R}) = D_R^{-1} - \frac{D_R^{-1} \mathbf{v}_b \mathbf{v}_b^\top D_R^{-1}}{\mathcal{H}(\mathbf{R})}.$$

For correlated branch noise $\Sigma_0 = D_R + \Gamma$, this generalizes identically to:

$$\mathbf{\Omega}_\perp(\Sigma_0) = \Sigma_0^{-1} - \frac{\Sigma_0^{-1}\mathbf{v}_b\mathbf{v}_b^\top \Sigma_0^{-1}}{\mathbf{v}_b^\top \Sigma_0^{-1}\mathbf{v}_b}, \qquad G_b(\Sigma_0) = \frac{s^2 \mathcal{H}(\Sigma_0)}{1 - \kappa \mathcal{H}(\Sigma_0)}.$$

The precision-whitened single-fault statistic $T_j(\mathbf{y}) = \frac{(\mathbf{\Omega}_\perp \mathbf{y})_j^2}{(\mathbf{\Omega}_\perp)_{jj}}$ has exact unit $\chi_1^2$ null expectation across all branches regardless of heterogeneity, and extends to the exact 2-fault colluding GLRT $T_S(\mathbf{y}) = \mathbf{w}_{\perp, S}^\top (E_S^\top \mathbf{\Omega}_\perp E_S)^{-1}\mathbf{w}_{\perp, S}$ for $b \ge 5$.

### Multiscale `KPWT` / `IKPWT` & Telescopic Determinant Cancellation
On any $L$-depth $b$-regular cascade ($N = b^L$ leaves), bottom-up recursion executes in $O(b^L)$ time and achieves exact global Gauss–Markov equivalence:

1. **Plancherel–Cochran Mahalanobis Identity**:
   $$\mathbf{y}^\top \Sigma_{\text{leaves}}^{-1}\mathbf{y} = G_{\text{root}}(L)\hat{\theta}_0^2 + \sum_{m=1}^L \sum_v \hat{\boldsymbol{\theta}}_{m,v}^\top \mathbf{\Omega}_\perp(\mathbf{R}_{m,v})\hat{\boldsymbol{\theta}}_{m,v}.$$
2. **Telescopic Symplectic Determinant Cancellation**:
   $$\log\det(\Sigma_{\text{leaves}}) = -\log G_{\text{root}}(L) + \sum_{m=1}^L \sum_v \left[\log\!\left(s^2 \mathcal{H}(\mathbf{R}_{m,v})\right) + \sum_{j=0}^{b-1}\log(1 + R_{m,v,j})\right].$$
3. **Top-Down Biorthogonal Synthesis (`IKPWT`)**: With oblique Mahalanobis-orthogonal projectors $P_{\text{sig}}(\mathbf{R}) + P_{\text{par}}(\mathbf{R}) = I_b$,
   $$\hat{\boldsymbol{\theta}}_{m,v} = \mathbf{u}_b \hat{\theta}_{m-1,v} + D_{\mathbf{R}_{m,v}} \mathbf{w}_\perp^{(m,v)}$$
   reconstructs all leaf observations to machine precision.
4. **Bottom-Up Triangular Peeling**: Excising leaf faults and updating parent resistances $R_{m-1,v} = 1/G_{m,v}$ *before* evaluating parent parity syndromes removes upward BLUE contamination and unmasks cross-depth destructively cloaked relay faults.

---

## 6. Blind Deconvolution, `MAD-SM`, & 4-Point Parity Cycles (`sieve/deconvolution.py`)

### Sherman–Morrison Parity Variance Deconvolution
Let $p_j = v_{b,j}^2 / \|\mathbf{v}_b\|_2^2$. The parity-projected diagonal variances satisfy $\operatorname{diag}(\Sigma_\perp(\mathbf{R})) = \mathcal{A}_b (1 + \mathbf{R})$, where $\det(\mathcal{A}_2) \equiv 0$ (unidentifiable) while $\det(\mathcal{A}_b) > 0$ for all $b \ge 3$ with closed-form $O(b)$ inverse:

$$\mathcal{A}_b^{-1} = D_{1-2p}^{-1} - \frac{D_{1-2p}^{-1}\mathbf{p}\mathbf{p}^\top D_{1-2p}^{-1}}{1 + \mathbf{p}^\top D_{1-2p}^{-1}\mathbf{p}}.$$

### Defeating Byzantine Resistance-Poisoning Stealth (`MAD-SM` + $\chi^2$-Ball Censoring)
Under $\alpha$-fraction Byzantine calibration poisoning of amplitude $\Delta$, naive sample-covariance deconvolution absorbs $\alpha\Delta^2$ into the attacker's estimated resistance, capping its test noncentrality below $1/\alpha$ for all $\Delta \to \infty$. Two-stage **`MAD-SM`** resolves this by:
1. Initializing scales with breakdown-protected `MAD` + $\mathcal{A}_b^{-1}$,
2. Censoring outlier parity vectors outside the $(b-1)$-dimensional $\chi^2$-ball $\{Q \le \tau\}$, and
3. Re-deconvolving clean epochs with the exact truncated Gaussian variance factor $\eta_{\text{trunc}}(b, \tau) = F_{\chi^2_{b+1}}(\tau) / F_{\chi^2_{b-1}}(\tau)$.

### Four-Point Parity Cycle & Identifiability Hierarchy
Define the normalized off-diagonal parity affinity $\Psi_{ij} = -\Sigma_{\perp,ij} / (\tilde{v}_i \tilde{v}_j)$. The **Four-Point Parity Cycle**:

$$C_{i,j;\,k,l} = \Psi_{ik} + \Psi_{jl} - \Psi_{il} - \Psi_{jk}$$

vanishes identically for all independent diagonal resistances $\mathbf{R}$, separating the four identifiability tiers:
- $b = 2$: singular ($\det\mathcal{A}_2 = 0$)
- $b = 3$: diagonal identifiable; off-diagonal correlation aliased ($\nu_{\text{off}} = 0$)
- $b = 4$: correlation detectable via $C_{i,j;k,l} \ne 0$, complementary edges confounded ($\nu_{\text{off}} = 2$)
- $b \ge 5$: leave-one-out 4-point cycles uniquely localize a 1-sparse correlated edge $(a^*, b^*)$ and jointly recover exact $(\mathbf{R}, \gamma_{a^*b^*})$ ($\nu_{\text{off}} \ge 5$, $f_{\max} \ge 2$).
