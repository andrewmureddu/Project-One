"""Symplectic QND and non-commuting cascades on binary and variable-branching primorial trees.

Unifies:
- Commuting QND cascades (CantorQNDCascade): series-resistance readout bottleneck G_eff(L),
  emergent Cotton Schur damping, and horizontal-cut symplectic entropy floors S_infty(g_0^2).
- Binary non-commuting cascades (MixedQuantumCascade): exact (R + 1) polynomial cancellation
  to affine-linear RG and Kesten-Stigum criticality Gamma_2(g, lambda) = 1.
- Variable b-ary / Primorial non-commuting cascades (PrimorialMixedCascade): generalized gain
  Gamma_b(g, lambda) = s^2 (c^2 + b - 1) and affine backward RG across arbitrary branching profiles.
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Sequence, Tuple
from ..core.linalg import (
    Matrix,
    Vector,
    bosonic_entropy_f,
    eye,
    gaussian_vn_entropy_xp,
    max_abs_diff,
    schur_complement,
    submatrix,
    zeros,
)


class CantorQNDCascade:
    """Commuting x-to-x QND cascade on a binary Cantor tree of depth L."""

    def __init__(
        self,
        r_squeeze: float = 0.5,
        g_couplings: Sequence[float] = (0.8, 0.8, 0.8, 0.8, 0.8),
    ) -> None:
        self.r = float(r_squeeze)
        self.c = math.cosh(2.0 * self.r)
        self.s = math.sinh(2.0 * self.r)
        self.g = [float(x) for x in g_couplings]
        self.L = len(self.g) - 1

    def series_resistance_g_eff(self, depth_L: int | None = None) -> float:
        """Compute exact series-resistance effective record strength G_eff(L)."""
        L = self.L if depth_L is None else int(depth_L)
        inv_g = 0.0
        prod_g_sq = 1.0
        for m in range(L + 1):
            prod_g_sq *= self.g[m] ** 2
            inv_g += 1.0 / ((1 << m) * prod_g_sq)
        return 1.0 / inv_g

    def cotton_damping_parameters(self, depth_L: int | None = None) -> Dict[str, float]:
        """Compute emergent tree-induced readout noise eta_tree(L) and Cotton damping gamma_tree(L)."""
        L = self.L if depth_L is None else int(depth_L)
        g0_sq = self.g[0] ** 2
        g_eff = self.series_resistance_g_eff(L)
        eta_tree = (g0_sq / g_eff) - 1.0
        gamma_tree = (1.0 + self.c * g0_sq) / (1.0 + self.c * g0_sq + eta_tree)
        return {
            "G_root": g0_sq,
            "G_eff": g_eff,
            "eta_tree": eta_tree,
            "gamma_tree": gamma_tree,
        }

    def propagate_full_tree_xp(
        self, depth_L: int | None = None
    ) -> Tuple[Matrix, Matrix, List[int]]:
        """Propagate exact (X, P) quadrature covariance matrices across Q, S, and 2^{L+1}-1 env modes."""
        L = self.L if depth_L is None else int(depth_L)
        n_modes = 2 + (1 << (L + 1)) - 1
        X = eye(n_modes, 1.0)
        P = eye(n_modes, 1.0)

        X[0][0] = self.c
        X[1][1] = self.c
        X[0][1] = self.s
        X[1][0] = self.s

        P[0][0] = self.c
        P[1][1] = self.c
        P[0][1] = -self.s
        P[1][0] = -self.s

        def apply_qnd_gate(parent_idx: int, child_idx: int, g_val: float) -> None:
            for k in range(n_modes):
                X[child_idx][k] += g_val * X[parent_idx][k]
            for k in range(n_modes):
                X[k][child_idx] += g_val * X[k][parent_idx]
            for k in range(n_modes):
                P[parent_idx][k] -= g_val * P[child_idx][k]
            for k in range(n_modes):
                P[k][parent_idx] -= g_val * P[k][child_idx]

        apply_qnd_gate(1, 2, self.g[0])
        for m in range(1, L + 1):
            gm = self.g[m]
            parent_base = 2 + (1 << (m - 1)) - 1
            child_base = 2 + (1 << m) - 1
            for w in range(1 << (m - 1)):
                p_idx = parent_base + w
                apply_qnd_gate(p_idx, child_base + 2 * w, gm)
                apply_qnd_gate(p_idx, child_base + 2 * w + 1, gm)

        leaf_base = 2 + (1 << L) - 1
        return X, P, [leaf_base + w for w in range(1 << L)]

    def verify_cotton_root_isomorphism(self, depth_L: int) -> Dict[str, float]:
        """Verify algebraic isomorphism between 2^L-leaf readout and Cotton-damped noisy root readout."""
        X, P, leaf_indices = self.propagate_full_tree_xp(depth_L)
        qs_idx, root_idx = [0, 1], [2]
        X_QS = submatrix(X, qs_idx, qs_idx)
        P_QS = submatrix(P, qs_idx, qs_idx)

        X_QS_leaves = schur_complement(
            X_QS,
            submatrix(X, qs_idx, leaf_indices),
            submatrix(X, leaf_indices, leaf_indices),
            noise_variance=0.0,
        )
        params = self.cotton_damping_parameters(depth_L)
        g_eff = params["G_eff"]
        eta_tree = params["eta_tree"]

        X_QS_noisy_root = schur_complement(
            X_QS,
            submatrix(X, qs_idx, root_idx),
            submatrix(X, root_idx, root_idx),
            noise_variance=eta_tree,
        )
        factor = g_eff / (1.0 + self.c * g_eff)
        X_QS_formula = [
            [self.c - factor * (self.s ** 2), self.s - factor * self.s * self.c],
            [self.s - factor * self.s * self.c, self.c - factor * (self.c ** 2)],
        ]

        def qs_mutual_info(X_cond: Matrix, P_cond: Matrix) -> float:
            s_q = gaussian_vn_entropy_xp([[X_cond[0][0]]], [[P_cond[0][0]]])
            s_s = gaussian_vn_entropy_xp([[X_cond[1][1]]], [[P_cond[1][1]]])
            return s_q + s_s - gaussian_vn_entropy_xp(X_cond, P_cond)

        cotton_err = max(
            max_abs_diff(X_QS_leaves, X_QS_noisy_root),
            max_abs_diff(X_QS_leaves, X_QS_formula),
        )
        return {
            "L": float(depth_L),
            "G_root": params["G_root"],
            "G_eff": g_eff,
            "eta_tree": eta_tree,
            "gamma_tree": params["gamma_tree"],
            "T_leaves_bits": qs_mutual_info(X_QS_leaves, P_QS),
            "cotton_model_error": cotton_err,
        }

    def horizontal_cut_entropies(self, g0: float, g1: float) -> Dict[str, float]:
        """Compute two-layer horizontal-cut conditional entropies vs. S_infty(g_0^2)."""
        cascade = CantorQNDCascade(self.r, [g0, g1])
        X, P, _ = cascade.propagate_full_tree_xp(1)

        s_root = gaussian_vn_entropy_xp(submatrix(X, [2], [2]), submatrix(P, [2], [2]))
        s_q_root = gaussian_vn_entropy_xp(submatrix(X, [0, 2], [0, 2]), submatrix(P, [0, 2], [0, 2]))
        s_leaves = gaussian_vn_entropy_xp(submatrix(X, [3, 4], [3, 4]), submatrix(P, [3, 4], [3, 4]))
        s_q_leaves = gaussian_vn_entropy_xp(
            submatrix(X, [0, 3, 4], [0, 3, 4]), submatrix(P, [0, 3, 4], [0, 3, 4])
        )

        g0_sq = g0 * g0
        s_infty = bosonic_entropy_f(math.sqrt(self.c * (self.c + g0_sq) / (1.0 + self.c * g0_sq)))
        return {
            "S_Q_given_root": s_q_root - s_root,
            "S_Q_given_leaves": s_q_leaves - s_leaves,
            "two_sided_defect_delta": (s_q_root - s_root) + (s_q_leaves - s_leaves),
            "S_infty": s_infty,
            "two_S_infty_floor": 2.0 * s_infty,
        }


class MixedQuantumCascade:
    """Non-commuting mixed cascade H_m = (g_m / 2)(x_A p_B - lambda p_A x_B) on {0, 1}^L."""

    def __init__(self, g: float = 0.8, lam: float = 0.25, r_squeeze: float = 0.5) -> None:
        self.g = float(g)
        self.lam = float(lam)
        self.r = float(r_squeeze)
        self.c_step, self.s_step = self.step_trig(self.g, self.lam)

    @staticmethod
    def step_trig(g: float, lam: float) -> Tuple[float, float]:
        """Return (c, s) = (cos(g sqrt(lambda)), sin(g sqrt(lambda)) / sqrt(lambda))."""
        if abs(lam) <= 1e-15:
            return 1.0, float(g)
        rt = math.sqrt(lam)
        return math.cos(g * rt), math.sin(g * rt) / rt

    @staticmethod
    def kesten_stigum_gain(g: float, lam: float) -> float:
        """Two-branch Kesten-Stigum gain Gamma_2(g, lambda) = s^2 (1 + c^2)."""
        c, s = MixedQuantumCascade.step_trig(g, lam)
        return (s * s) * (1.0 + c * c)

    @staticmethod
    def critical_lambda_kesten_stigum(g: float, tol: float = 1e-13) -> float:
        """Solve Gamma_2(g, lambda_c) = 1 via bisection."""
        return PrimorialMixedCascade.critical_lambda_for_branching(2, g, tol=tol)

    def affine_rg_recursion(self, L: int) -> Dict[str, Any]:
        """Compute exact G_eff(L; lambda) via affine backward RG R_{m-1} = (c^4 + R_m) / Gamma_2."""
        c, s = self.c_step, self.s_step
        c4 = c ** 4
        gamma2 = self.kesten_stigum_gain(self.g, self.lam)
        R = 0.0
        for _ in range(L):
            R = (c4 + R) / gamma2
        g_eff_L = (s * s) / (c * c + R)

        if abs(gamma2 - 1.0) <= 1e-12:
            r0_closed = float(L) * c4
        else:
            r0_closed = (c4 / (gamma2 - 1.0)) * (1.0 - (gamma2 ** (-L)))
        g_eff_closed = (s * s) / (c * c + r0_closed)

        if gamma2 > 1.0 + 1e-12:
            r_inf = c4 / (gamma2 - 1.0)
            g_inf = (s * s) / (c * c + r_inf)
            regime = "Supercritical Survival"
        elif abs(gamma2 - 1.0) <= 1e-12:
            r_inf, g_inf, regime = float("inf"), 0.0, "Critical Kesten-Stigum"
        else:
            r_inf, g_inf, regime = float("inf"), 0.0, "Subcritical Extinction"

        return {
            "L": float(L),
            "g": self.g,
            "lambda": self.lam,
            "Gamma_2": gamma2,
            "R_0": R,
            "G_eff_affine_rg": g_eff_L,
            "G_eff_closed_form": g_eff_closed,
            "R_star_inf": r_inf,
            "G_eff_inf": g_inf,
            "regime": regime,
        }


class PrimorialMixedCascade:
    """Generalized variable-branching (b_1, ..., b_L) non-commuting cascade.

    Exact (R + 1) polynomial cancellation yields:
        Gamma_b(g, lambda) = s^2 (c^2 + b - 1),
        R_{m-1} = (c^4 + R_m) / Gamma_{b_m}(g, lambda).
    """

    def __init__(self, branching_factors: Sequence[int], g: float = 0.8, lam: float = 0.25) -> None:
        self.branching = [int(b) for b in branching_factors]
        self.L = len(self.branching)
        self.g = float(g)
        self.lam = float(lam)
        self.c, self.s = MixedQuantumCascade.step_trig(self.g, self.lam)

    @staticmethod
    def branch_gain(b: int, g: float, lam: float) -> float:
        """Generalized b-branch Kesten-Stigum gain Gamma_b(g, lambda) = s^2 (c^2 + b - 1)."""
        c, s = MixedQuantumCascade.step_trig(g, lam)
        return (s * s) * (c * c + float(b - 1))

    @staticmethod
    def critical_lambda_for_branching(b: int, g: float, tol: float = 1e-13) -> float:
        """Solve Gamma_b(g, lambda_c) = 1 via bisection."""
        if PrimorialMixedCascade.branch_gain(b, g, 0.0) <= 1.0:
            return 0.0
        lo, hi = 1e-12, 8.0
        while PrimorialMixedCascade.branch_gain(b, g, hi) > 1.0:
            hi *= 2.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if PrimorialMixedCascade.branch_gain(b, g, mid) > 1.0:
                lo = mid
            else:
                hi = mid
            if hi - lo <= tol:
                break
        return 0.5 * (lo + hi)

    @staticmethod
    def minimum_supercritical_branching(
        g: float, lam: float, min_b: int = 2, margin: float = 1.05, max_b: int = 19
    ) -> int:
        """Return smallest branching factor b >= min_b satisfying Gamma_b(g, lam) > margin."""
        b = int(min_b)
        while PrimorialMixedCascade.branch_gain(b, g, lam) <= margin and b < max_b:
            b += 1
        return b

    def affine_rg_recursion(self) -> Dict[str, Any]:
        """Evaluate backward affine RG across variable branching factors (b_1, ..., b_L)."""
        c4 = self.c ** 4
        R = 0.0
        gains: List[float] = []
        for m in range(self.L - 1, -1, -1):
            gamma_b = self.branch_gain(self.branching[m], self.g, self.lam)
            gains.append(gamma_b)
            R = (c4 + R) / gamma_b
        gains.reverse()
        return {
            "branching": self.branching,
            "gains_per_level": gains,
            "R_0": R,
            "G_eff_affine": (self.s ** 2) / (self.c ** 2 + R),
        }

    def dense_leaf_schur_verification(self) -> Dict[str, Any]:
        """Verify affine RG against dense prod(b_m) x prod(b_m) Cholesky Schur inversion."""
        c, s = self.c, self.s
        Cov_k: Matrix = [[1.0]]
        a_k: Vector = [1.0]

        for m in range(self.L - 1, -1, -1):
            b = self.branching[m]
            v_b = [c] + [1.0] * (b - 1)
            kappa = (1.0 - (c ** 4)) / (c * c + float(b - 1))
            w_b = [
                [(1.0 if i == j else 0.0) - kappa * v_b[i] * v_b[j] for j in range(b)]
                for i in range(b)
            ]
            u_b = [s * x for x in v_b]

            if len(a_k) == 1 and m == self.L - 1:
                Cov_k, a_k = w_b, u_b
            else:
                m_prev = len(a_k)
                m_new = b * m_prev
                Cov_new = zeros(m_new, m_new)
                for r1 in range(b):
                    for r2 in range(b):
                        wb_val = w_b[r1][r2]
                        for i in range(m_prev):
                            ai = a_k[i]
                            for j in range(m_prev):
                                base_cov = Cov_k[i][j] if r1 == r2 else 0.0
                                Cov_new[r1 * m_prev + i][r2 * m_prev + j] = (
                                    base_cov + wb_val * ai * a_k[j]
                                )
                a_new: Vector = []
                for r1 in range(b):
                    a_new.extend([u_b[r1] * x for x in a_k])
                Cov_k, a_k = Cov_new, a_new

        schur_1x1 = schur_complement([[1.0]], [a_k], Cov_k, noise_variance=0.0)
        r_0_dense = 1.0 / (1.0 - schur_1x1[0][0])
        g_eff_dense = (s * s) / (c * c + r_0_dense)
        rg = self.affine_rg_recursion()
        return {
            "total_leaves": len(a_k),
            "G_eff_dense": g_eff_dense,
            "G_eff_affine": rg["G_eff_affine"],
            "abs_error": abs(g_eff_dense - rg["G_eff_affine"]),
        }
