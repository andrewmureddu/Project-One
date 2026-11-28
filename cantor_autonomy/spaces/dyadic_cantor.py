"""Dyadic Cantor tree {0, 1}^L spectral theory, Haar wavelets, and Schur renormalization.

Implements Theorems 2.1, 2.2, 2.3 and Proposition 2.4 of Paper I (Prefixes in a Noisy World).
"""

from __future__ import annotations
import itertools
import math
from typing import Dict, List, Sequence, Tuple, Any
from ..core.linalg import (
    Matrix,
    Vector,
    zeros,
    eye,
    transpose,
    matmul,
    trace,
    max_abs_diff,
    off_diag_max_abs,
    submatrix,
    schur_complement,
    logdet_spd,
)


def longest_common_prefix(x: int, y: int, L: int) -> int:
    """Compute longest common binary prefix length ell(x, y) in {0, ..., L} (Paper I Eq. 1)."""
    if x == y:
        return L
    xor = x ^ y
    return L - xor.bit_length()


def power_law_variances(L: int, beta: float) -> Vector:
    """Generate scale variances v_m = 2^{-beta * m} for m = 0, ..., L (Paper I §2.3 & Table 1)."""
    return [2.0 ** (-beta * m) for m in range(L + 1)]


def tree_correlated_variances(L: int, rho_tree: float = 0.6) -> Vector:
    """Generate unit-marginal leaf variance profile for Batch B/E Cantor tree bandits (Paper I §3.2):
    v_0 = 0, v_1 = ... = v_{L-1} = rho_tree / (L - 1), v_L = 1 - rho_tree.
    """
    if rho_tree <= 0.0 or L <= 1:
        return [0.0] * L + [1.0]
    v_internal = rho_tree / float(L - 1)
    return [0.0] + [v_internal] * (L - 1) + [1.0 - rho_tree]


class DyadicCantorSpace:
    """Binary Cantor tree {0, 1}^L equipped with ultrametric covariance Sigma_L and Haar basis H_L."""

    def __init__(self, L: int, v: Sequence[float]) -> None:
        if len(v) != L + 1:
            raise ValueError(f"Expected {L + 1} scale variances v_0..v_L, got {len(v)}")
        self.L = int(L)
        self.N = 1 << self.L
        self.v = [float(x) for x in v]

    def covariance_matrix(self) -> Matrix:
        """Construct the 2^L x 2^L ultrametric covariance matrix Sigma_L (Paper I Eq. 1)."""
        prefix_sums = [0.0] * (self.L + 1)
        s = 0.0
        for m in range(self.L + 1):
            s += self.v[m]
            prefix_sums[m] = s
        N = self.N
        Sigma = zeros(N, N)
        for x in range(N):
            Sigma[x][x] = prefix_sums[self.L]
            for y in range(x + 1, N):
                ell = longest_common_prefix(x, y, self.L)
                val = prefix_sums[ell]
                Sigma[x][y] = val
                Sigma[y][x] = val
        return Sigma

    def haar_eigenvalues(self) -> Vector:
        """Compute exact Haar shell eigenvalues lambda_0, lambda_1, ..., lambda_L (Paper I Theorem 2.1 Eq. 3)."""
        lambdas = [0.0] * (self.L + 1)
        for k in range(self.L + 1):
            lambdas[k] = math.fsum(
                (1 << (self.L - m)) * self.v[m] for m in range(k, self.L + 1)
            )
        return lambdas

    def haar_eigenvalues_full(self) -> Vector:
        """Return full length-2^L diagonal vector matching rows of haar_matrix()."""
        shells = self.haar_eigenvalues()
        full = [shells[0]]
        for k in range(1, self.L + 1):
            full.extend([shells[k]] * (1 << (k - 1)))
        return full

    @staticmethod
    def invert_haar_spectrum(lambdas: Sequence[float]) -> Vector:
        """Recover scale injections v_0, ..., v_L via finite-difference inversion (Paper I Eq. 4)."""
        L = len(lambdas) - 1
        v = [0.0] * (L + 1)
        v[L] = float(lambdas[L])
        for k in range(1, L):
            v[k] = (lambdas[k] - lambdas[k + 1]) / float(1 << (L - k))
        if L >= 1:
            v[0] = (lambdas[0] - lambdas[1]) / float(1 << L)
        return v

    @staticmethod
    def haar_matrix(L: int) -> Matrix:
        """Construct the orthonormal Haar wavelet matrix H_L in R^{2^L x 2^L} (Paper I §2.1)."""
        N = 1 << L
        H: Matrix = []
        # Shell k = 0: global mean mode
        inv_sqrt_n = 1.0 / math.sqrt(N)
        H.append([inv_sqrt_n] * N)
        # Shells k = 1 .. L
        for k in range(1, L + 1):
            num_blocks = 1 << (k - 1)
            block_size = 1 << (L - k + 1)
            half_block = block_size >> 1
            amp = 1.0 / math.sqrt(block_size)
            for w in range(num_blocks):
                row = [0.0] * N
                start = w * block_size
                for i in range(start, start + half_block):
                    row[i] = amp
                for i in range(start + half_block, start + block_size):
                    row[i] = -amp
                H.append(row)
        return H

    def verify_spectral_decomposition(self) -> Dict[str, float]:
        """Verify Paper I Theorem 2.1 (Prediction A1): H_L Sigma_L H_L^T is diagonal with closed-form eigenvalues."""
        Sigma = self.covariance_matrix()
        H = self.haar_matrix(self.L)
        HT = transpose(H)
        spec_mat = matmul(matmul(H, Sigma), HT)
        off_diag_err = off_diag_max_abs(spec_mat)
        expected_diag = self.haar_eigenvalues_full()
        diag_err = max(abs(spec_mat[i][i] - expected_diag[i]) for i in range(self.N))
        v_rec = self.invert_haar_spectrum(self.haar_eigenvalues())
        inv_err = max(abs(v_rec[m] - self.v[m]) for m in range(self.L + 1))
        return {
            "off_diag_error": off_diag_err,
            "eigenvalue_error": diag_err,
            "inversion_error": inv_err,
        }

    def verify_clumped_vs_strided_schur(self, sigma_sq: float) -> Dict[str, Any]:
        """Verify Paper I Theorem 2.2 (Predictions A2 and A3):
        1. Clumped half-tree S = [0], U = [1]: all 2^{L-1} - 1 internal Haar modes of [1] unchanged.
        2. Strided conditioning S = {x0}, U = {x1}: exact parallel-resistor renormalization Eq. (8).
        """
        Sigma = self.covariance_matrix()
        half = self.N >> 1
        H_sub = self.haar_matrix(self.L - 1)
        H_sub_T = transpose(H_sub)
        lambdas = self.haar_eigenvalues()

        # Part 1: Clumped conditioning S = [0], U = [1]
        S_clumped = list(range(0, half))
        U_clumped = list(range(half, self.N))
        post_clumped = schur_complement(
            submatrix(Sigma, U_clumped, U_clumped),
            submatrix(Sigma, U_clumped, S_clumped),
            submatrix(Sigma, S_clumped, S_clumped),
            noise_variance=sigma_sq,
        )
        spec_clumped = matmul(matmul(H_sub, post_clumped), H_sub_T)
        clumped_off_diag = off_diag_max_abs(spec_clumped)

        # Prior eigenvalues on [1] in H_{L-1} basis:
        # Mode 0 (mean of [1]) has prior eigenvalue 2^{L-1}*v_0 + lambda_1
        # Detail shells k_sub = 1..L-1 correspond to full-tree shells k = k_sub + 1 in {2, ..., L}
        prior_sub_full = [float(half) * self.v[0] + lambdas[1]]
        for k in range(2, self.L + 1):
            prior_sub_full.extend([lambdas[k]] * (1 << (k - 2)))

        internal_shifts = [
            abs(spec_clumped[i][i] - prior_sub_full[i]) for i in range(1, half)
        ]
        max_internal_shift = max(internal_shifts) if internal_shifts else 0.0

        expected_mean_reduction = ((half * self.v[0]) ** 2) / (
            sigma_sq + half * self.v[0] + lambdas[1]
        )
        mean_mode_err = abs(
            (prior_sub_full[0] - spec_clumped[0][0]) - expected_mean_reduction
        )

        # Part 2: Strided conditioning S = {2*j}, U = {2*j + 1}
        S_strided = [2 * j for j in range(half)]
        U_strided = [2 * j + 1 for j in range(half)]
        post_strided = schur_complement(
            submatrix(Sigma, U_strided, U_strided),
            submatrix(Sigma, U_strided, S_strided),
            submatrix(Sigma, S_strided, S_strided),
            noise_variance=sigma_sq,
        )
        spec_strided = matmul(matmul(H_sub, post_strided), H_sub_T)
        strided_off_diag = off_diag_max_abs(spec_strided)

        v_L = self.v[self.L]
        expected_strided_shells = []
        for k in range(self.L):
            lam_tilde_k = 0.5 * (lambdas[k] - v_L)
            # Parallel-resistor law Eq. (8)
            lam_schur = v_L + (lam_tilde_k * (sigma_sq + v_L)) / (
                lam_tilde_k + sigma_sq + v_L
            )
            expected_strided_shells.append(lam_schur)

        expected_strided_full = [expected_strided_shells[0]]
        for k in range(1, self.L):
            expected_strided_full.extend([expected_strided_shells[k]] * (1 << (k - 1)))

        strided_eigen_err = max(
            abs(spec_strided[i][i] - expected_strided_full[i]) for i in range(half)
        )

        return {
            "clumped_off_diag_error": clumped_off_diag,
            "clumped_max_internal_shift": max_internal_shift,
            "clumped_mean_mode_error": mean_mode_err,
            "strided_off_diag_error": strided_off_diag,
            "strided_parallel_resistor_error": strided_eigen_err,
            "strided_shell_eigenvalues": expected_strided_shells,
        }

    def evaluate_sensor_placement_majorization(
        self, k: int, sigma_sq: float
    ) -> Dict[str, Any]:
        """Verify Paper I Theorem 2.3 (Prediction A4):
        Exhaustively evaluate all C(2^L, 2^k) sensor subsets of size m = 2^k.
        Confirm strided depth-k cylinder placements uniquely maximize mutual information I(X; Y_S)
        and resolved field variance D(S), while clumped placements uniquely minimize both.
        """
        m = 1 << k
        Sigma = self.covariance_matrix()
        all_leaves = list(range(self.N))
        cyl_size = 1 << (self.L - k)

        max_I = -1e30
        min_I = 1e30
        max_D = -1e30
        min_D = 1e30
        records: List[Tuple[Tuple[int, ...], float, float, bool, bool]] = []

        for S_tuple in itertools.combinations(all_leaves, m):
            S = list(S_tuple)
            Sigma_SS = submatrix(Sigma, S, S)
            # Mutual information I(X; Y_S) = 0.5 * log2 det(I_m + Sigma_SS / sigma^2)
            mat_I = [
                [
                    (1.0 if i == j else 0.0) + Sigma_SS[i][j] / sigma_sq
                    for j in range(m)
                ]
                for i in range(m)
            ]
            mi_bits = 0.5 * logdet_spd(mat_I) / math.log(2.0)

            # Resolved variance D(S) = Tr(Sigma_L - Sigma_{L|S})
            post_all = schur_complement(
                Sigma,
                submatrix(Sigma, all_leaves, S),
                Sigma_SS,
                noise_variance=sigma_sq,
            )
            resolved_D = trace(Sigma) - trace(post_all)

            # Check if strided (1 sensor per depth-k cylinder) or clumped (all m in single cylinder of size m)
            cyl_counts = [0] * m
            for x in S:
                cyl_counts[x // cyl_size] += 1
            is_strided = all(c == 1 for c in cyl_counts)
            # Clumped inside a single cylinder of depth L - k (size 2^k = m)
            clump_block_size = m
            is_clumped = (S[0] // clump_block_size) == (S[-1] // clump_block_size)

            if mi_bits > max_I:
                max_I = mi_bits
            if mi_bits < min_I:
                min_I = mi_bits
            if resolved_D > max_D:
                max_D = resolved_D
            if resolved_D < min_D:
                min_D = resolved_D
            records.append((S_tuple, mi_bits, resolved_D, is_strided, is_clumped))

        tol = 1e-10
        max_subsets = [r for r in records if abs(r[1] - max_I) <= tol and abs(r[2] - max_D) <= tol]
        min_subsets = [r for r in records if abs(r[1] - min_I) <= tol and abs(r[2] - min_D) <= tol]

        return {
            "total_subsets": len(records),
            "max_I_bits": max_I,
            "min_I_bits": min_I,
            "max_D": max_D,
            "min_D": min_D,
            "num_maximizers": len(max_subsets),
            "expected_strided_count": (cyl_size ** m),
            "all_maximizers_are_strided": all(r[3] for r in max_subsets),
            "num_minimizers": len(min_subsets),
            "expected_clumped_count": self.N // m,
            "all_minimizers_are_clumped": all(r[4] for r in min_subsets),
        }

    def block_vs_point_resolved_variance(
        self, sigma_sq_fixed: float = 0.25, total_precision_budget: float = 4.0
    ) -> Dict[str, Any]:
        """Verify Paper I Proposition 2.4 & Prediction A5 (Table 1):
        Compare 2^k coarse cylinder-block sensors vs. 2^k point-leaf sensors across k = 0..L
        under (a) fixed sensor noise sigma^2 and (b) fixed total precision budget T_0 = 4.0.
        """
        Sigma = self.covariance_matrix()
        lambdas = self.haar_eigenvalues()
        all_leaves = list(range(self.N))

        rows = []
        for k in range(self.L + 1):
            num_sensors = 1 << k
            cyl_size = 1 << (self.L - k)

            # 1. Closed-form block sensor resolved variance via Haar shells (Proposition 2.4 Eq. 9):
            # For per-sensor noise variance sigma_k^2, effective leaf-normalized noise on shell m <= k
            # is cyl_size * sigma_k^2 = 2^{L-k} * sigma_k^2.
            eff_noise_fix = float(cyl_size) * sigma_sq_fixed
            d_blk_fix = (lambdas[0] ** 2) / (lambdas[0] + eff_noise_fix) + math.fsum(
                (1 << (m - 1)) * (lambdas[m] ** 2) / (lambdas[m] + eff_noise_fix)
                for m in range(1, k + 1)
            )

            # Under fixed total precision budget T_0, sigma_k^2 = 2^k / T_0, so 2^{L-k} * sigma_k^2 = 2^L / T_0!
            eff_noise_bud = float(self.N) / total_precision_budget
            d_blk_bud = (lambdas[0] ** 2) / (lambdas[0] + eff_noise_bud) + math.fsum(
                (1 << (m - 1)) * (lambdas[m] ** 2) / (lambdas[m] + eff_noise_bud)
                for m in range(1, k + 1)
            )

            # 2. Point-leaf sensors Y_w^{pt} = X_{w 0...0} + eta_w
            S_pt = [w * cyl_size for w in range(num_sensors)]
            post_pt = schur_complement(
                Sigma,
                submatrix(Sigma, all_leaves, S_pt),
                submatrix(Sigma, S_pt, S_pt),
                noise_variance=sigma_sq_fixed,
            )
            d_pt_fix = trace(Sigma) - trace(post_pt)

            rows.append(
                {
                    "k": k,
                    "num_sensors": num_sensors,
                    "lambda_k": lambdas[k],
                    "D_blk_fix": d_blk_fix,
                    "D_pt_fix": d_pt_fix,
                    "D_blk_bud": d_blk_bud,
                }
            )

        a5a_holds = all(r["D_blk_fix"] > r["D_pt_fix"] + 1e-9 for r in rows[:-1])
        bud_diffs = [
            rows[k + 1]["D_blk_bud"] - rows[k]["D_blk_bud"] for k in range(self.L)
        ]
        monotone_increasing_budget = all(d > 0.0 for d in bud_diffs)

        return {
            "rows": rows,
            "A5a_block_beats_point_for_k_lt_L": a5a_holds,
            "A5b_turns_over": not monotone_increasing_budget,
            "haar_conservation_monotone_increasing": monotone_increasing_budget,
            "budget_increments": bud_diffs,
        }
