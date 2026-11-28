"""Sherman-Morrison parity variance deconvolution and robust two-stage MAD-SM calibration.

Implements:
- Exact O(b) Sherman-Morrison inverse A_b^{-1} recovering unknown heterogeneous resistances R
  directly from parity-projected variances diag(Sigma_perp(R)) for all b >= 3 (det(A_2) == 0).
- Two-stage MAD-SM + self-normalized chi_{b-1}^2-ball censored re-deconvolution with exact
  truncation factor eta_trunc(b, tau) = F_{chi^2_{b+1}}(tau) / F_{chi^2_{b-1}}(tau),
  defeating the Byzantine Resistance-Poisoning Stealth Trap.
- Joint 1-sparse correlation edge localization and resistance deconvolution on b >= 5 via
  leave-one-out Four-Point Parity Cycles.
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Sequence, Tuple
from ..core.linalg import dot, matmul, matvec
from ..core.rng import chi2_cdf, chi2_ppf, median, norm_ppf
from .parity import CorrelatedParitySieve, HeterogeneousParityPrecision


class ShermanMorrisonDeconvolution:
    """Blind parity variance deconvolution and outlier-robust resistance/correlation calibration."""

    @staticmethod
    def sherman_morrison_det_a(v_b: Sequence[float]) -> float:
        """Compute det(A_b) for the parity diagonal-variance coupling operator A_b."""
        b = len(v_b)
        vn_sq = dot(v_b, v_b)
        p = [(x * x) / vn_sq for x in v_b]
        if b <= 2:
            return (
                (1.0 - 2.0 * p[0]) * (1.0 - 2.0 * p[1])
                + (p[0] ** 2) * (1.0 - 2.0 * p[1])
                + (p[1] ** 2) * (1.0 - 2.0 * p[0])
            )
        prod_diag = 1.0
        sm_sum = 1.0
        for pj in p:
            d_j = 1.0 - 2.0 * pj
            prod_diag *= d_j
            sm_sum += (pj * pj) / d_j
        return prod_diag * sm_sum

    @staticmethod
    def eta_trunc_chi2_ball(b: int, tau_trim: float) -> float:
        """Exact Gaussian variance factor on the (b-1)-dim chi^2-ball: F_{b+1}(tau) / F_{b-1}(tau)."""
        return chi2_cdf(tau_trim, b + 1) / chi2_cdf(tau_trim, b - 1)

    @staticmethod
    def rho_mad_sq_asymptotic(alpha: float) -> float:
        """Exact asymptotic MAD-squared multiplicative inflation under alpha-fraction poisoning."""
        q_contam = (3.0 - 2.0 * alpha) / (4.0 * (1.0 - alpha))
        return (norm_ppf(q_contam) / norm_ppf(0.75)) ** 2

    @classmethod
    def deconvolve_resistances(
        cls,
        diag_sigma_perp: Sequence[float],
        v_b: Sequence[float],
    ) -> Dict[str, Any]:
        """Apply exact O(b) Sherman-Morrison A_b^{-1} to recover R from diag(Sigma_perp(R))."""
        b = len(diag_sigma_perp)
        vn_sq = dot(v_b, v_b)
        p = [(x * x) / vn_sq for x in v_b]
        r_naive = [(diag_sigma_perp[j] / (1.0 - p[j])) - 1.0 for j in range(b)]
        det_a = cls.sherman_morrison_det_a(v_b)

        if b <= 2:
            return {
                "b": b,
                "p": p,
                "det_A_b": det_a,
                "is_identifiable": False,
                "R_naive": r_naive,
                "R_sherman_morrison": None,
            }

        inv_d = [1.0 / (1.0 - 2.0 * p[j]) for j in range(b)]
        gamma_sm = 1.0 + math.fsum((p[j] ** 2) * inv_d[j] for j in range(b))
        u = [p[j] * inv_d[j] for j in range(b)]
        p_dot_d = math.fsum(u[j] * diag_sigma_perp[j] for j in range(b)) / gamma_sm
        r_sm = [inv_d[j] * diag_sigma_perp[j] - u[j] * p_dot_d - 1.0 for j in range(b)]

        return {
            "b": b,
            "p": p,
            "gamma_sm": gamma_sm,
            "det_A_b": det_a,
            "is_identifiable": True,
            "R_naive": r_naive,
            "R_sherman_morrison": r_sm,
        }

    @classmethod
    def calibrate_robust_two_stage(
        cls,
        Z_samples: Sequence[Sequence[float]],
        v_b: Sequence[float],
        g: float = 0.80,
        lam: float = 0.60,
        chi2_quantile: float = 0.99,
        n_refine_passes: int = 2,
    ) -> Dict[str, Any]:
        """Stage-1 MAD-SM + Stage-2 self-normalized chi_{b-1}^2-ball censored re-deconvolution."""
        b = len(v_b)
        if b < 3:
            raise ValueError(f"Blind parity deconvolution requires b >= 3, got b={b}")
        n_tot = len(Z_samples)
        c_mad = 1.0 / norm_ppf(0.75)
        tau_trim = chi2_ppf(chi2_quantile, b - 1)
        eta_trunc = cls.eta_trunc_chi2_ball(b, tau_trim)

        # Stage 1: Breakdown-protected MAD-SM
        diag_mad = [(c_mad * median([abs(z[j]) for z in Z_samples])) ** 2 for j in range(b)]
        dec_mad = cls.deconvolve_resistances(diag_mad, v_b)
        d_mad = [x + 1.0 for x in dec_mad["R_sherman_morrison"]]
        R_mad_safe = [max(0.05, x) - 1.0 for x in d_mad]

        Om_s1 = HeterogeneousParityPrecision.construct_omega_perp(R_mad_safe, g=g, lam=lam)["Omega_perp"]
        Q_vals = [dot(z, matvec(Om_s1, z)) for z in Z_samples]
        med_Q = max(1e-12, median(Q_vals))
        chi2_med = chi2_ppf(0.5, b - 1)
        clean_idx = [t for t, q in enumerate(Q_vals) if (q * (chi2_med / med_Q)) <= tau_trim]

        # Stage 2: Exact truncated chi^2-ball censored re-deconvolution
        R_rob = list(R_mad_safe)
        for _ in range(n_refine_passes):
            if len(clean_idx) < b + 2:
                break
            n_c = float(len(clean_idx))
            diag_c = [
                math.fsum(Z_samples[t][j] ** 2 for t in clean_idx) / (n_c * eta_trunc)
                for j in range(b)
            ]
            R_rob = cls.deconvolve_resistances(diag_c, v_b)["R_sherman_morrison"]
            R_safe = [max(0.0, x) for x in R_rob]
            Om_curr = HeterogeneousParityPrecision.construct_omega_perp(R_safe, g=g, lam=lam)["Omega_perp"]
            clean_idx = [t for t, z in enumerate(Z_samples) if dot(z, matvec(Om_curr, z)) <= tau_trim]

        n_c = float(max(1, len(clean_idx)))
        diag_final = [
            math.fsum(Z_samples[t][j] ** 2 for t in clean_idx) / (n_c * eta_trunc)
            for j in range(b)
        ]
        R_final = cls.deconvolve_resistances(diag_final, v_b)["R_sherman_morrison"]
        return {
            "R_mad_stage1": [x - 1.0 for x in d_mad],
            "R_robust_stage2": R_final,
            "tau_trim": tau_trim,
            "eta_trunc": eta_trunc,
            "clean_indices": clean_idx,
            "clean_epochs_kept": len(clean_idx),
            "total_epochs": n_tot,
        }

    @classmethod
    def localize_and_deconvolve_b5_joint(
        cls,
        Sigma_perp: Sequence[Sequence[float]],
        v_b: Sequence[float],
    ) -> Dict[str, Any]:
        """On b >= 5, localize a 1-sparse correlated edge (a*, b*) via leave-one-out Four-Point
        Parity Cycles, recover gamma_{a*b*}, subtract P_perp Gamma P_perp, and deconvolve R via A_b^{-1}.
        """
        b = len(v_b)
        if b < 5:
            raise ValueError(f"Unique 1-pair cycle localization requires b >= 5, got b={b}")
        vn = math.sqrt(dot(v_b, v_b))
        vt = [x / vn for x in v_b]
        Psi = CorrelatedParitySieve.psi_affinity_matrix(Sigma_perp, v_b)

        subset_scores: List[Tuple[int, float]] = []
        for r in range(b):
            S = [x for x in range(b) if x != r]
            a, b_, c_, d_ = S[0], S[1], S[2], S[3]
            sc = max(
                abs(CorrelatedParitySieve.four_point_parity_cycle(Psi, a, c_, b_, d_)),
                abs(CorrelatedParitySieve.four_point_parity_cycle(Psi, a, d_, b_, c_)),
                abs(CorrelatedParitySieve.four_point_parity_cycle(Psi, a, b_, c_, d_)),
            )
            subset_scores.append((r, sc))

        sorted_r = sorted(subset_scores, key=lambda t: t[1])
        a_hat, b_hat = sorted([sorted_r[0][0], sorted_r[1][0]])
        other = [x for x in range(b) if x not in (a_hat, b_hat)]

        cycle_estimates: List[float] = []
        for idx1 in range(len(other)):
            for idx2 in range(idx1 + 1, len(other)):
                k, l = other[idx1], other[idx2]
                c_val = CorrelatedParitySieve.four_point_parity_cycle(Psi, a_hat, k, b_hat, l)
                cycle_estimates.append(-vt[a_hat] * vt[b_hat] * c_val)
        gamma_hat = sum(cycle_estimates) / float(len(cycle_estimates))

        Gamma_hat = [[0.0] * b for _ in range(b)]
        Gamma_hat[a_hat][b_hat] = gamma_hat
        Gamma_hat[b_hat][a_hat] = gamma_hat

        P_perp = [[(1.0 if i == j else 0.0) - vt[i] * vt[j] for j in range(b)] for i in range(b)]
        PGP = matmul(matmul(P_perp, Gamma_hat), P_perp)
        Sig_diag_only = [[Sigma_perp[i][j] - PGP[i][j] for j in range(b)] for i in range(b)]
        dec = cls.deconvolve_resistances([Sig_diag_only[j][j] for j in range(b)], v_b)

        return {
            "localized_edge": (a_hat, b_hat),
            "gamma_hat": gamma_hat,
            "R_hat": dec["R_sherman_morrison"],
            "Gamma_hat": Gamma_hat,
            "leave_one_out_cycle_scores": subset_scores,
        }
