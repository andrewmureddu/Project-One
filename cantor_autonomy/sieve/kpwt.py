"""Multiscale Kalman-Parity Wavelet Transform (KPWT), Biorthogonal IKPWT, and Triangular Peeling.

Provides exact O(b^L) multiscale analysis, synthesis, log-likelihood evaluation, and
bottom-up Byzantine fault peeling on arbitrary-depth L >= 1 b-regular cascades:
- Forward KPWT: global Gauss-Markov GLS root estimate + Plancherel-Cochran Mahalanobis
  decomposition + Telescopic Symplectic Determinant Cancellation.
- Top-Down Biorthogonal IKPWT: exact reconstruction of leaf observations from root and
  multiscale parity wavelets (P_sig(R) + P_par(R) == I_b).
- Bottom-Up Triangular Peeling: excises leaf faults before evaluating parent syndromes,
  eliminating upward BLUE contamination and unmasking cross-depth cloaked relay faults.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
from ..core.linalg import Matrix, Vector, dot, invert_spd, matmul, matvec, transpose, zeros
from .harmonic_rg import HarmonicCascadeRG, branch_geometry
from .parity import HeterogeneousParityPrecision


@dataclass(frozen=True)
class KPWTAnalysis:
    """Complete O(b^L) Forward KPWT decomposition of a b-regular cascade."""

    b: int
    depth_L: int
    g: float
    lam: float
    theta_root_hat: float
    G_root: float
    level_resistances: Tuple[Tuple[Tuple[float, ...], ...], ...]  # index 0 = depth 1 .. L-1 = depth L
    level_wavelets: Tuple[Tuple[Tuple[float, ...], ...], ...]     # w_perp^{(m, v)} per level m=1..L
    level_parity_energies: Tuple[float, ...]
    plancherel_quad_form: float
    telescopic_logdet: float
    gaussian_log_likelihood: float


@dataclass(frozen=True)
class PeelingFault:
    """Single fault localized and excised during bottom-up triangular peeling."""

    depth_m: int
    group_index: int
    local_branch: int
    score: float


@dataclass(frozen=True)
class PeelingResult:
    """Result of bottom-up triangular peeling across an L-depth cascade."""

    theta_root_hat: float
    G_root: float
    faults: Tuple[PeelingFault, ...]
    level_excised_counts: Tuple[int, ...]


class KalmanParityWaveletTransform:
    """Arbitrary-depth b-regular Kalman-Parity Wavelet Transform (KPWT / IKPWT) and Peeling Sieve."""

    def __init__(self, b: int = 3, g: float = 0.80, lam: float = 0.60) -> None:
        self.b = int(b)
        self.g = float(g)
        self.lam = float(lam)
        self._geom = branch_geometry(b=self.b, g=self.g, lam=self.lam, R=0.0)
        self.v_b: Vector = self._geom["v_b"]
        self.u_b: Vector = self._geom["u_b"]
        self.s: float = self._geom["s"]
        self.kappa: float = self._geom["kappa"]
        self.W_b: Matrix = self._geom["W_R"]

    def _infer_depth(self, n_leaves: int) -> int:
        depth = 0
        val = 1
        while val < n_leaves:
            val *= self.b
            depth += 1
        if val != n_leaves or depth < 1:
            raise ValueError(f"Expected b^L leaves (b={self.b}, L>=1), got {n_leaves}")
        return depth

    def biorthogonal_projectors(self, R_vec: Sequence[float]) -> Dict[str, Any]:
        """Compute oblique biorthogonal projectors P_sig(R) = u_b w_BLUE^T and P_par(R) = D_R Omega_perp(R)."""
        if len(R_vec) != self.b:
            raise ValueError(f"Expected {self.b} resistances, got {len(R_vec)}")
        d = HeterogeneousParityPrecision.construct_omega_perp(R_vec, g=self.g, lam=self.lam)
        Om_perp = d["Omega_perp"]
        w_blue = d["w_blue"]
        W_R = d["W_R"]

        P_sig = [[self.u_b[i] * w_blue[j] for j in range(self.b)] for i in range(self.b)]
        P_par = [[(1.0 + R_vec[i]) * Om_perp[i][j] for j in range(self.b)] for i in range(self.b)]

        completeness_err = max(
            abs((P_sig[i][j] + P_par[i][j]) - (1.0 if i == j else 0.0))
            for i in range(self.b)
            for j in range(self.b)
        )
        W_R_inv = invert_spd(W_R)
        maha_cross = matmul(matmul(transpose(P_sig), W_R_inv), P_par)
        maha_err = max(abs(maha_cross[i][j]) for i in range(self.b) for j in range(self.b))
        return {
            "P_sig": P_sig,
            "P_par": P_par,
            "completeness_error": completeness_err,
            "mahalanobis_orthogonality_error": maha_err,
        }

    def build_dense_covariance(self, leaf_resistances: Sequence[float]) -> Matrix:
        """Build exact b^L x b^L leaf covariance matrix Sigma_leaves for arbitrary depth L >= 1."""
        depth_L = self._infer_depth(len(leaf_resistances))
        M: Matrix = [row[:] for row in self.W_b]
        for _ in range(2, depth_L + 1):
            m_prev = len(M)
            m_new = self.b * m_prev
            M_next = zeros(m_new, m_new)
            for v1 in range(m_prev):
                for v2 in range(m_prev):
                    mv = M[v1][v2]
                    for k1 in range(self.b):
                        u1 = self.u_b[k1]
                        r_idx = self.b * v1 + k1
                        for k2 in range(self.b):
                            c_idx = self.b * v2 + k2
                            local = self.W_b[k1][k2] if v1 == v2 else 0.0
                            M_next[r_idx][c_idx] = u1 * mv * self.u_b[k2] + local
            M = M_next
        for i, r_val in enumerate(leaf_resistances):
            M[i][i] += float(r_val)
        return M

    def signal_path_vector(self, depth_L: int) -> Vector:
        """Construct the root-to-leaf signal gain vector a_{b^L} = u_b^{otimes L}."""
        a: Vector = [1.0]
        for _ in range(depth_L):
            a = [x * u_j for x in a for u_j in self.u_b]
        return a

    def analyze(
        self,
        leaf_observations: Sequence[float],
        leaf_resistances: Optional[Sequence[float]] = None,
    ) -> KPWTAnalysis:
        """Execute exact O(b^L) Bottom-Up Forward KPWT analysis."""
        n_leaves = len(leaf_observations)
        depth_L = self._infer_depth(n_leaves)
        curr_y = [float(x) for x in leaf_observations]
        curr_R = [0.0] * n_leaves if leaf_resistances is None else [float(r) for r in leaf_resistances]
        if len(curr_R) != n_leaves:
            raise ValueError("leaf_resistances must match leaf_observations length")

        rev_resistances: List[Tuple[Tuple[float, ...], ...]] = []
        rev_wavelets: List[Tuple[Tuple[float, ...], ...]] = []
        rev_energies: List[float] = []
        logdet_acc = 0.0

        for _ in range(depth_L, 0, -1):
            n_groups = len(curr_y) // self.b
            next_y: List[float] = []
            next_R: List[float] = []
            groups_R: List[Tuple[float, ...]] = []
            groups_w: List[Tuple[float, ...]] = []
            level_quad = 0.0

            for v in range(n_groups):
                start = v * self.b
                y_grp = curr_y[start : start + self.b]
                R_grp = curr_R[start : start + self.b]
                d = HeterogeneousParityPrecision.construct_omega_perp(R_grp, g=self.g, lam=self.lam)
                H_mv = d["H_R"]
                Om_mv = d["Omega_perp"]
                w_blue = d["w_blue"]

                G_mv = (self.s * self.s * H_mv) / (1.0 - self.kappa * H_mv)
                next_y.append(dot(w_blue, y_grp))
                next_R.append(1.0 / G_mv)

                w_perp = matvec(Om_mv, y_grp)
                level_quad += dot(y_grp, w_perp)
                logdet_acc += math.log(self.s * self.s * H_mv) + math.fsum(
                    math.log(1.0 + r_j) for r_j in R_grp
                )
                groups_R.append(tuple(R_grp))
                groups_w.append(tuple(w_perp))

            rev_resistances.append(tuple(groups_R))
            rev_wavelets.append(tuple(groups_w))
            rev_energies.append(level_quad)
            curr_y, curr_R = next_y, next_R

        theta_root_hat = curr_y[0]
        G_root = 1.0 / curr_R[0]
        telescopic_logdet = -math.log(G_root) + logdet_acc
        plancherel_quad = G_root * (theta_root_hat ** 2) + math.fsum(rev_energies)
        log_lik = -0.5 * (n_leaves * math.log(2.0 * math.pi) + telescopic_logdet + plancherel_quad)

        return KPWTAnalysis(
            b=self.b,
            depth_L=depth_L,
            g=self.g,
            lam=self.lam,
            theta_root_hat=theta_root_hat,
            G_root=G_root,
            level_resistances=tuple(reversed(rev_resistances)),
            level_wavelets=tuple(reversed(rev_wavelets)),
            level_parity_energies=tuple(reversed(rev_energies)),
            plancherel_quad_form=plancherel_quad,
            telescopic_logdet=telescopic_logdet,
            gaussian_log_likelihood=log_lik,
        )

    def synthesize(self, analysis: KPWTAnalysis) -> Vector:
        """Execute exact O(b^L) Top-Down Biorthogonal Inverse KPWT (IKPWT) synthesis."""
        curr = [analysis.theta_root_hat]
        for level_idx in range(analysis.depth_L):
            R_groups = analysis.level_resistances[level_idx]
            w_groups = analysis.level_wavelets[level_idx]
            nxt: Vector = []
            for v, theta_parent in enumerate(curr):
                R_grp = R_groups[v]
                w_grp = w_groups[v]
                for j in range(self.b):
                    nxt.append(self.u_b[j] * theta_parent + (1.0 + R_grp[j]) * w_grp[j])
            curr = nxt
        return curr

    def peel(
        self,
        leaf_observations: Sequence[float],
        leaf_resistances: Optional[Sequence[float]] = None,
        chi2_threshold: float = 9.0,
    ) -> PeelingResult:
        """Bottom-Up Triangular Peeling across simultaneous multi-depth Byzantine faults."""
        n_leaves = len(leaf_observations)
        depth_L = self._infer_depth(n_leaves)
        curr_y = [float(x) for x in leaf_observations]
        curr_R = [0.0] * n_leaves if leaf_resistances is None else [float(r) for r in leaf_resistances]

        faults: List[PeelingFault] = []
        level_counts: List[int] = []

        for m in range(depth_L, 0, -1):
            n_groups = len(curr_y) // self.b
            next_y: List[float] = []
            next_R: List[float] = []
            excised_here = 0

            for v in range(n_groups):
                start = v * self.b
                y_grp = curr_y[start : start + self.b]
                R_grp = list(curr_R[start : start + self.b])

                loc = HeterogeneousParityPrecision.localize_single_fault(
                    y_grp, R_grp, g=self.g, lam=self.lam, chi2_threshold=chi2_threshold
                )
                if loc["fault_detected"] and loc["suspected_branch"] is not None:
                    j_star = int(loc["suspected_branch"])
                    R_grp[j_star] = float("inf")
                    faults.append(PeelingFault(depth_m=m, group_index=v, local_branch=j_star, score=loc["max_score"]))
                    excised_here += 1

                H_eff = HarmonicCascadeRG.harmonic_functional(self.v_b, R_grp)
                if H_eff <= 1e-15:
                    next_y.append(0.0)
                    next_R.append(float("inf"))
                else:
                    hat_theta = math.fsum(
                        (self.v_b[j] / (1.0 + R_grp[j])) * y_grp[j]
                        for j in range(self.b)
                        if not math.isinf(R_grp[j])
                    ) / (self.s * H_eff)
                    G_eff = (self.s * self.s * H_eff) / (1.0 - self.kappa * H_eff)
                    next_y.append(hat_theta)
                    next_R.append(1.0 / G_eff)

            level_counts.append(excised_here)
            curr_y, curr_R = next_y, next_R

        G_root = 0.0 if math.isinf(curr_R[0]) else 1.0 / curr_R[0]
        return PeelingResult(
            theta_root_hat=curr_y[0],
            G_root=G_root,
            faults=tuple(faults),
            level_excised_counts=tuple(reversed(level_counts)),
        )
