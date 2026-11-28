"""Moore-Penrose parity precision matrices, precision-whitened Byzantine GLRT, and correlated sieving.

Implements:
- Closed-form Moore-Penrose parity precision matrix on v_b^perp:
      Omega_perp(R) = D_R^{-1} - (D_R^{-1} v_b v_b^T D_R^{-1}) / H(R)
- Generalized Correlated Moore-Penrose parity precision for arbitrary SPD Sigma_0 = D_R + Gamma:
      Omega_perp(Sigma_0) = Sigma_0^{-1} - (Sigma_0^{-1} v_b v_b^T Sigma_0^{-1}) / H(Sigma_0)
- Precision-whitened 1-fault and 2-fault colluding GLRT fault localization
- Normalized off-diagonal parity affinity Psi_{ij} and Four-Point Parity Cycle witness C_{i,j;k,l}
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from ..core.linalg import Matrix, Vector, dot, invert_spd, matmul, matvec, zeros
from .harmonic_rg import HarmonicCascadeRG, branch_geometry


class HeterogeneousParityPrecision:
    """Exact closed-form Moore-Penrose parity precision Omega_perp(R) under heterogeneous resistances."""

    @classmethod
    def construct_omega_perp(
        cls,
        R_vec: Sequence[float],
        g: float = 0.80,
        lam: float = 0.60,
    ) -> Dict[str, Any]:
        """Construct Sigma_perp(R) = P_perp (W_b + R) P_perp and its exact pseudoinverse Omega_perp(R)."""
        b = len(R_vec)
        geom = branch_geometry(b=b, g=g, lam=lam, R=0.0)
        v_b = geom["v_b"]
        u_b = geom["u_b"]
        s = geom["s"]
        kappa = geom["kappa"]
        P_perp = geom["P_perp"]
        W_0 = geom["W_R"]

        W_R = [
            [W_0[i][j] + (R_vec[i] if i == j else 0.0) for j in range(b)]
            for i in range(b)
        ]
        Sigma_perp = matmul(matmul(P_perp, W_R), P_perp)

        inv_d = [0.0 if math.isinf(r_j) else 1.0 / (1.0 + r_j) for r_j in R_vec]
        H_R = HarmonicCascadeRG.harmonic_functional(v_b, R_vec)
        d_inv_v = [inv_d[j] * v_b[j] for j in range(b)]

        Omega_perp = [
            [
                (inv_d[i] if i == j else 0.0) - ((d_inv_v[i] * d_inv_v[j]) / H_R if H_R > 1e-15 else 0.0)
                for j in range(b)
            ]
            for i in range(b)
        ]
        w_blue = [d_inv_v[j] / (s * H_R) if H_R > 1e-15 else 0.0 for j in range(b)]

        return {
            "b": b,
            "R_vec": list(R_vec),
            "v_b": v_b,
            "u_b": u_b,
            "s": s,
            "kappa": kappa,
            "H_R": H_R,
            "P_perp": P_perp,
            "W_R": W_R,
            "Sigma_perp": Sigma_perp,
            "Omega_perp": Omega_perp,
            "w_blue": w_blue,
        }

    @classmethod
    def verify_moore_penrose_identities(
        cls,
        R_vec: Sequence[float] = (0.15, 0.85, 2.40, 4.10),
        g: float = 0.80,
        lam: float = 0.60,
    ) -> Dict[str, Any]:
        """Verify signal annihilation, kappa independence, pseudoinverse, and reflexive covariance laws."""
        data = cls.construct_omega_perp(R_vec, g=g, lam=lam)
        b = data["b"]
        u_b = data["u_b"]
        P_perp = data["P_perp"]
        W_R = data["W_R"]
        Sigma_perp = data["Sigma_perp"]
        Omega_perp = data["Omega_perp"]

        signal_err = max(abs(x) for x in matvec(Omega_perp, u_b))

        D_R = zeros(b, b)
        for i in range(b):
            D_R[i][i] = 1.0 + R_vec[i]
        P_DR_P = matmul(matmul(P_perp, D_R), P_perp)
        kappa_err = max(abs(Sigma_perp[i][j] - P_DR_P[i][j]) for i in range(b) for j in range(b))

        om_sig = matmul(Omega_perp, Sigma_perp)
        sig_om = matmul(Sigma_perp, Omega_perp)
        left_err = max(abs(om_sig[i][j] - P_perp[i][j]) for i in range(b) for j in range(b))
        right_err = max(abs(sig_om[i][j] - P_perp[i][j]) for i in range(b) for j in range(b))

        om_w_om = matmul(matmul(Omega_perp, W_R), Omega_perp)
        refl_err = max(abs(om_w_om[i][j] - Omega_perp[i][j]) for i in range(b) for j in range(b))
        null_exp_err = max(abs(om_w_om[j][j] / Omega_perp[j][j] - 1.0) for j in range(b))

        return {
            "signal_annihilation_error": signal_err,
            "kappa_independence_error": kappa_err,
            "left_pseudoinverse_error": left_err,
            "right_pseudoinverse_error": right_err,
            "reflexive_covariance_error": refl_err,
            "max_null_score_expectation_error": null_exp_err,
        }

    @classmethod
    def localize_single_fault(
        cls,
        y: Sequence[float],
        R_vec: Sequence[float],
        g: float = 0.80,
        lam: float = 0.60,
        chi2_threshold: float = 9.0,
    ) -> Dict[str, Any]:
        """Localize a single Byzantine branch fault via T_j^(R)(y) = (Omega_perp y)_j^2 / Omega_{jj}."""
        data = cls.construct_omega_perp(R_vec, g=g, lam=lam)
        b = data["b"]
        Omega_perp = data["Omega_perp"]
        w_perp = matvec(Omega_perp, y)
        scores = [(w_perp[j] ** 2) / max(1e-15, Omega_perp[j][j]) for j in range(b)]
        max_score = max(scores)
        suspected: Optional[int] = int(scores.index(max_score)) if max_score >= chi2_threshold else None
        return {
            "w_perp": w_perp,
            "whitened_syndrome_energy": dot(y, w_perp),
            "branch_scores": scores,
            "max_score": max_score,
            "fault_detected": max_score >= chi2_threshold,
            "suspected_branch": suspected,
        }


class CorrelatedParitySieve:
    """Generalized Correlated Moore-Penrose parity precision, 2-fault GLRT, and 4-point cycle witnesses."""

    @staticmethod
    def construct_correlated_omega_and_gls(
        R_vec: Sequence[float],
        Gamma: Optional[Sequence[Sequence[float]]] = None,
        g: float = 0.80,
        lam: float = 0.60,
    ) -> Dict[str, Any]:
        """Compute Omega_perp(Sigma_0), H(Sigma_0), G_b(Sigma_0), and w_GLS for Sigma_0 = D_R + Gamma."""
        b = len(R_vec)
        G_mat = zeros(b, b) if Gamma is None else Gamma
        d0 = HeterogeneousParityPrecision.construct_omega_perp(R_vec, g=g, lam=lam)
        v_b, u_b, s, kappa = d0["v_b"], d0["u_b"], d0["s"], d0["kappa"]
        P_perp = d0["P_perp"]

        Sigma_0 = [
            [(1.0 + R_vec[i] if i == j else 0.0) + G_mat[i][j] for j in range(b)]
            for i in range(b)
        ]
        Sig0_inv = invert_spd(Sigma_0)
        Sig0_inv_v = matvec(Sig0_inv, v_b)
        H_corr = dot(v_b, Sig0_inv_v)
        Omega_corr = [
            [Sig0_inv[i][j] - (Sig0_inv_v[i] * Sig0_inv_v[j]) / H_corr for j in range(b)]
            for i in range(b)
        ]
        w_gls = [Sig0_inv_v[j] / (s * H_corr) for j in range(b)]
        G_corr = (s * s * H_corr) / (1.0 - kappa * H_corr)
        W_corr = [[d0["W_R"][i][j] + G_mat[i][j] for j in range(b)] for i in range(b)]
        Sig_perp = matmul(matmul(P_perp, W_corr), P_perp)

        return {
            "b": b,
            "v_b": v_b,
            "u_b": u_b,
            "s": s,
            "kappa": kappa,
            "P_perp": P_perp,
            "Sigma_0": Sigma_0,
            "W_corr": W_corr,
            "Sigma_perp": Sig_perp,
            "H_corr": H_corr,
            "G_corr": G_corr,
            "w_gls": w_gls,
            "Omega_perp": Omega_corr,
        }

    @staticmethod
    def excise_subset_correlated_gls(
        R_vec: Sequence[float],
        Gamma: Optional[Sequence[Sequence[float]]],
        excise_set: Set[int],
        g: float = 0.80,
        lam: float = 0.60,
    ) -> Tuple[List[float], float]:
        """Return exact Correlated-GLS weight vector and conductance after excising `excise_set`."""
        b = len(R_vec)
        G_mat = zeros(b, b) if Gamma is None else Gamma
        keep = [j for j in range(b) if j not in excise_set]
        if not keep:
            return [0.0] * b, 0.0

        geom = branch_geometry(b=b, g=g, lam=lam, R=0.0)
        v_b, s, kappa = geom["v_b"], geom["s"], geom["kappa"]

        Sig_sub = [
            [
                (1.0 + R_vec[keep[a]] if a == c else 0.0) + G_mat[keep[a]][keep[c]]
                for c in range(len(keep))
            ]
            for a in range(len(keep))
        ]
        v_sub = [v_b[j] for j in keep]
        Sinv = invert_spd(Sig_sub)
        Sinv_v = matvec(Sinv, v_sub)
        H_sub = dot(v_sub, Sinv_v)
        G_sub = (s * s * H_sub) / (1.0 - kappa * H_sub)
        w_full = [0.0] * b
        for idx, j in enumerate(keep):
            w_full[j] = Sinv_v[idx] / (s * H_sub)
        return w_full, G_sub

    @staticmethod
    def glrt_2fault(
        y: Sequence[float],
        Omega_perp: Sequence[Sequence[float]],
    ) -> Tuple[Tuple[int, int], float, Dict[Tuple[int, int], float]]:
        """Exact 2-fault precision-whitened GLRT across all C(b, 2) branch pairs."""
        b = len(Omega_perp)
        w = matvec(Omega_perp, y)
        best_pair = (0, 1)
        best_t = -1.0
        all_scores: Dict[Tuple[int, int], float] = {}
        for i in range(b):
            for j in range(i + 1, b):
                a, d_, c_ = Omega_perp[i][i], Omega_perp[j][j], Omega_perp[i][j]
                det = a * d_ - c_ * c_
                if det <= 1e-14:
                    continue
                t_val = (d_ * w[i] * w[i] - 2.0 * c_ * w[i] * w[j] + a * w[j] * w[j]) / det
                all_scores[(i, j)] = t_val
                if t_val > best_t:
                    best_t = t_val
                    best_pair = (i, j)
        return best_pair, best_t, all_scores

    @staticmethod
    def psi_affinity_matrix(
        Sigma_perp: Sequence[Sequence[float]],
        v_b: Sequence[float],
    ) -> Matrix:
        """Normalized off-diagonal parity affinity Psi_{ij} = -Sigma_perp[i][j] / (v_tilde_i v_tilde_j)."""
        b = len(v_b)
        vn = math.sqrt(dot(v_b, v_b))
        vt = [x / vn for x in v_b]
        return [
            [0.0 if i == j else -Sigma_perp[i][j] / (vt[i] * vt[j]) for j in range(b)]
            for i in range(b)
        ]

    @staticmethod
    def four_point_parity_cycle(
        Psi: Sequence[Sequence[float]], i: int, j: int, k: int, l: int
    ) -> float:
        """Model-free 4-Point Parity Cycle witness C_{i,j;k,l} = Psi_{ik} + Psi_{jl} - Psi_{il} - Psi_{jk}.

        Vanishes identically for all independent diagonal resistances R; strictly non-zero under
        off-diagonal cross-branch noise correlation.
        """
        return Psi[i][k] + Psi[j][l] - Psi[i][l] - Psi[j][k]
