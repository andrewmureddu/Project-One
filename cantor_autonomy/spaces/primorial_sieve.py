"""Primorial Cantor Tree Z/P_L Z, Chrestenson-Haar Wavelets, and Exact O(L) Sieve Kalman RG.

Implements Theorems 2.1, 2.2, 2.3, and 2.4 of Paper II (Primorial Sieves, Adaptive Prefix Gating,
and Non-Commuting Quantum Cascades).
"""

from __future__ import annotations
import math
from typing import Dict, List, Sequence, Tuple, Any
from ..core.linalg import (
    Matrix,
    Vector,
    zeros,
    submatrix,
    schur_complement,
    eigh_symmetric,
)

FIRST_PRIMES: Tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23)


class PrimorialSieveSpace:
    """Variable-branching primorial tree Z/P_L Z ~= prod_{m=1}^L Z/p_m Z equipped with the
    Sieve of Eratosthenes partition into phi(P_L) coprime survivors and P_L - phi(P_L) composites.
    """

    def __init__(self, primes: Sequence[int], v: Sequence[float]) -> None:
        self.primes = [int(p) for p in primes]
        self.L = len(self.primes)
        if len(v) != self.L + 1:
            raise ValueError(f"Expected {self.L + 1} scale variances v_0..v_L, got {len(v)}")
        self.v = [float(x) for x in v]

        # Primorials P_0 = 1, P_1 = p_1, ..., P_L = prod_{m=1}^L p_m
        self.primorials: List[int] = [1]
        for p in self.primes:
            self.primorials.append(self.primorials[-1] * p)
        self.P_L = self.primorials[-1]

        # Euler totients phi(P_m) = prod_{j=1}^m (p_j - 1)
        self.totients: List[int] = [1]
        for p in self.primes:
            self.totients.append(self.totients[-1] * (p - 1))
        self.phi_L = self.totients[-1]
        self.n_comp = self.P_L - self.phi_L

        # Partition leaves x in {0, ..., P_L - 1} into coprime survivors S_L and composites C_L
        self.survivors: List[int] = []
        self.composites: List[int] = []
        for x in range(self.P_L):
            if all((x % p) != 0 for p in self.primes):
                self.survivors.append(x)
            else:
                self.composites.append(x)

    def valuation(self, x: int, y: int) -> int:
        """Compute primorial cylinder valuation ell(x, y) = max{m in 0..L : P_m | (x - y)} (Paper II Eq. 2)."""
        if x == y:
            return self.L
        diff = abs(x - y)
        ell = 0
        for m in range(1, self.L + 1):
            if diff % self.primorials[m] == 0:
                ell = m
            else:
                break
        return ell

    def prior_covariance_matrix(self) -> Matrix:
        """Construct the full P_L x P_L hierarchical primorial covariance matrix Sigma_{P_L} (Paper II Eq. 3)."""
        prefix_sums = [0.0] * (self.L + 1)
        s = 0.0
        for m in range(self.L + 1):
            s += self.v[m]
            prefix_sums[m] = s
        N = self.P_L
        Sigma = zeros(N, N)
        for x in range(N):
            Sigma[x][x] = prefix_sums[self.L]
            for y in range(x + 1, N):
                ell = self.valuation(x, y)
                val = prefix_sums[ell]
                Sigma[x][y] = val
                Sigma[y][x] = val
        return Sigma

    def chrestenson_haar_spectrum(self) -> List[Dict[str, float | int]]:
        """Compute exact Chrestenson-Haar prior eigenvalues and multiplicities (Paper II Theorem 2.1 Eqs. 4-5)."""
        shells = []
        for k in range(self.L + 1):
            lam_k = math.fsum(
                (self.P_L // self.primorials[m]) * self.v[m]
                for m in range(k, self.L + 1)
            )
            mult = 1 if k == 0 else (self.primes[k - 1] - 1) * self.primorials[k - 1]
            shells.append(
                {
                    "shell_k": k,
                    "prime": 1 if k == 0 else self.primes[k - 1],
                    "eigenvalue": lam_k,
                    "multiplicity": mult,
                }
            )
        return shells

    def backward_kalman_sieve_rg(self, sigma_sq: float) -> Dict[str, Any]:
        """Execute the exact O(L) backward Kalman tree recursion for the Sieve Schur Complement
        (Paper II Theorem 2.2 Eqs. 9-13).

        Returns the backward triplets (tau_m, alpha_m, V_m) and the exact survivor shell spectrum.
        """
        prior_shells = self.chrestenson_haar_spectrum()
        prior_lambdas = [float(s["eigenvalue"]) for s in prior_shells]

        tau = [0.0] * (self.L + 1)
        alpha = [0.0] * (self.L + 1)
        V = [0.0] * (self.L + 1)

        # Boundary initialization at m = L
        tau[self.L] = 0.0
        alpha[self.L] = 1.0
        V[self.L] = 0.0

        # Backward recursion from m = L - 1 down to 0
        for m in range(self.L - 1, -1, -1):
            p_next = self.primes[m]  # prime p_{m+1} (1-indexed in paper)
            P_next = self.primorials[m + 1]
            subtree_leaves = self.P_L // P_next
            lam_next = prior_lambdas[m + 1]

            denom = 1.0 + self.v[m + 1] * tau[m + 1]
            tau[m] = (p_next - 1) * (tau[m + 1] / denom) + (
                float(subtree_leaves) / (lam_next + sigma_sq)
            )
            alpha[m] = alpha[m + 1] / denom
            V[m] = (
                V[m + 1] + (alpha[m + 1] ** 2) * self.v[m + 1] / denom
            ) / float(p_next - 1)

        # Compute survivor shells k in {0} U {m in 1..L : p_m > 2}
        survivor_shells: List[Dict[str, Any]] = []
        for k in range(self.L + 1):
            if k == 0:
                mult = 1
                prime_k = 1
            else:
                prime_k = self.primes[k - 1]
                mult = (prime_k - 2) * self.totients[k - 1]
            if mult == 0:
                continue

            # Product prod_{j=k+1}^L (p_j - 1) = phi(P_L) / phi(P_k)
            branch_factor = self.phi_L // self.totients[k]
            lam_sieve = float(branch_factor) * (
                V[k] + (alpha[k] ** 2) * self.v[k] / (1.0 + self.v[k] * tau[k])
            )
            survivor_shells.append(
                {
                    "shell_k": k,
                    "prime": prime_k,
                    "multiplicity": mult,
                    "prior_lambda": prior_lambdas[k],
                    "kalman_sieve_lambda": lam_sieve,
                }
            )

        return {
            "tau": tau,
            "alpha": alpha,
            "V": V,
            "survivor_shells": survivor_shells,
        }

    def exact_survivor_covariance_via_composite_cylinders(
        self, sigma_sq: float
    ) -> Matrix:
        """Compute the exact phi(P_L) x phi(P_L) survivor posterior covariance S_surv(sigma^2).
        For P_L <= 210, directly performs dense N_comp x N_comp Cholesky Schur complement.
        For larger P_L (e.g., P_5 = 2310 where N_comp = 1830), exploits the exact sufficient-statistic
        cylinder block-average representation of newly sieved composite subtrees u_0 = (u, 0 mod p_{m+1}),
        reducing the composite dimension from 1830 to sum_{m=0}^{L-1} phi(P_m) = 1+1+2+8+48 = 60 with zero error!
        """
        if self.P_L <= 250:
            Sigma = self.prior_covariance_matrix()
            Sigma_SS = submatrix(Sigma, self.survivors, self.survivors)
            Sigma_SC = submatrix(Sigma, self.survivors, self.composites)
            Sigma_CC = submatrix(Sigma, self.composites, self.composites)
            return schur_complement(Sigma_SS, Sigma_SC, Sigma_CC, noise_variance=sigma_sq)

        # Exact sufficient-statistic composite cylinder reduction for arbitrary P_L (e.g. P_5 = 2310):
        # Every newly sieved composite subtree at depth m+1 is indexed by a survivor prefix u in S_m
        # (of size phi(P_m)). Its P_L / P_{m+1} composite leaves are exchangeable with respect to all
        # outside leaves, so only their uniform average Y_bar_{m+1, u} couples to S_L!
        prefix_sums = [0.0] * (self.L + 1)
        s = 0.0
        for m in range(self.L + 1):
            s += self.v[m]
            prefix_sums[m] = s

        prior_shells = self.chrestenson_haar_spectrum()
        prior_lambdas = [float(sh["eigenvalue"]) for sh in prior_shells]

        # Enumerate all composite sufficient-statistic cylinders (depth m in 0..L-1, survivor prefix u in Z/P_m Z)
        comp_nodes: List[Tuple[int, int, float]] = []  # (depth_m, prefix_u_mod_Pm, eff_variance)
        for m in range(self.L):
            P_m = self.primorials[m]
            P_next = self.primorials[m + 1]
            subtree_size = self.P_L // P_next
            # Variance of uniform average of subtree_size leaves around ancestor state s_m(u):
            # Var(bar{X}_{u_0} - s_m(u) + bar{eps}) = (lambda_{m+1}(Sigma_{P_L}) + sigma^2) / subtree_size
            eff_noise_var = (prior_lambdas[m + 1] + sigma_sq) / float(subtree_size)
            for u in range(P_m):
                if all((u % self.primes[j]) != 0 for j in range(m)):
                    # Representative leaf inside u_0 = (u mod P_m, 0 mod p_{m+1})
                    # Find x in Z/P_{m+1}Z such that x == u (mod P_m) and x == 0 (mod p_{m+1})
                    p_next = self.primes[m]
                    rep = u
                    while (rep % p_next) != 0:
                        rep += P_m
                    comp_nodes.append((m + 1, rep, eff_noise_var))

        n_surv = self.phi_L
        n_c = len(comp_nodes)
        Sigma_SS = zeros(n_surv, n_surv)
        for i, x in enumerate(self.survivors):
            Sigma_SS[i][i] = prefix_sums[self.L]
            for j in range(i + 1, n_surv):
                y = self.survivors[j]
                val = prefix_sums[self.valuation(x, y)]
                Sigma_SS[i][j] = val
                Sigma_SS[j][i] = val

        Sigma_SC = zeros(n_surv, n_c)
        for i, x in enumerate(self.survivors):
            for c_idx, (depth_c, rep_c, _) in enumerate(comp_nodes):
                # Valuation between survivor x and composite subtree at depth_c is at most depth_c - 1
                ell = min(depth_c - 1, self.valuation(x, rep_c))
                Sigma_SC[i][c_idx] = prefix_sums[ell]

        Sigma_CC = zeros(n_c, n_c)
        for i, (d_i, rep_i, eff_var_i) in enumerate(comp_nodes):
            Sigma_CC[i][i] = prefix_sums[d_i - 1] + eff_var_i
            for j in range(i + 1, n_c):
                d_j, rep_j, _ = comp_nodes[j]
                ell = min(d_i - 1, d_j - 1, self.valuation(rep_i, rep_j))
                val = prefix_sums[ell]
                Sigma_CC[i][j] = val
                Sigma_CC[j][i] = val

        return schur_complement(Sigma_SS, Sigma_SC, Sigma_CC, noise_variance=0.0)

    def verify_sieve_schur_and_ultrametricity(self, sigma_sq: float = 0.4) -> Dict[str, Any]:
        """Verify Paper II Theorems 2.1, 2.2, and 2.3 (Predictions D1, D2, D3, Table 1)."""
        rg = self.backward_kalman_sieve_rg(sigma_sq)
        S_surv = self.exact_survivor_covariance_via_composite_cylinders(sigma_sq)

        # 1. Verify Ultrametric Orbit Spread on S_L x S_L:
        # Group entries (S_surv)_{i, j} by shared valuation ell(x_i, x_j) in {0, ..., L}
        orbit_buckets: Dict[int, List[float]] = {m: [] for m in range(self.L + 1)}
        for i in range(self.phi_L):
            xi = self.survivors[i]
            orbit_buckets[self.L].append(S_surv[i][i])
            for j in range(i + 1, self.phi_L):
                xj = self.survivors[j]
                ell = self.valuation(xi, xj)
                orbit_buckets[ell].append(S_surv[i][j])

        orbit_spreads = {
            ell: (max(vals) - min(vals) if vals else 0.0)
            for ell, vals in orbit_buckets.items()
        }
        max_orbit_spread = max(orbit_spreads.values())

        # 2. Compute exact eigenvalues of S_surv:
        # Since S_surv is ultrametric with orbit values c_ell = mean(orbit_buckets[ell]),
        # for phi_L <= 64 we also run full Jacobi eigensolver on S_surv to measure dense eigenvalue spread!
        orbit_means = {
            ell: (math.fsum(vals) / len(vals) if vals else 0.0)
            for ell, vals in orbit_buckets.items()
        }

        if self.phi_L <= 64:
            dense_evals, _ = eigh_symmetric(S_surv)
        else:
            dense_evals = []

        # From ultrametric orbit values c_0, c_1, ..., c_L on (Z/P_L Z)^x, compute matrix eigenvalues
        # by applying S_surv to an explicit orthogonal basis vector of each survivor Chrestenson-Haar shell!
        shell_reports = []
        max_rg_error = 0.0
        finest_shell_shift = 0.0

        for sh in rg["survivor_shells"]:
            k = int(sh["shell_k"])
            kalman_lam = float(sh["kalman_sieve_lambda"])

            # Construct an exact test eigenvector w in R^{phi(P_L)} for survivor shell k:
            w = [0.0] * self.phi_L
            if k == 0:
                w = [1.0] * self.phi_L
            else:
                # Pick first survivor with residue 1 at prime p_k (+1) and residue 2 at prime p_k (-1),
                # and identical residues at all primes j != k:
                P_prev = self.primorials[k - 1]
                p_k = self.primes[k - 1]
                for idx, x in enumerate(self.survivors):
                    if all((x % self.primes[j]) == 1 for j in range(k - 1)):
                        r_k = x % p_k
                        if r_k == 1:
                            w[idx] = 1.0
                        elif r_k == 2:
                            w[idx] = -1.0

            # Compute Rayleigh quotient / exact eigenvalue (S_surv @ w)_i / w_i on support
            supp_idx = next(i for i, val in enumerate(w) if abs(val) > 0.5)
            sw_supp = math.fsum(S_surv[supp_idx][j] * w[j] for j in range(self.phi_L))
            dense_lam = sw_supp / w[supp_idx]

            # If full Jacobi eigenvalues were computed, also measure cluster spread
            if dense_evals:
                mult = int(sh["multiplicity"])
                cluster = sorted(dense_evals, key=lambda ev: abs(ev - dense_lam))[:mult]
                cluster_spread = max(cluster) - min(cluster)
                dense_lam = math.fsum(cluster) / len(cluster)
            else:
                cluster_spread = orbit_spreads[self.L]

            rg_err = abs(dense_lam - kalman_lam)
            if rg_err > max_rg_error:
                max_rg_error = rg_err
            if k == self.L:
                finest_shell_shift = abs(dense_lam - self.v[self.L])

            shell_reports.append(
                {
                    "shell_k": k,
                    "prime": sh["prime"],
                    "multiplicity": sh["multiplicity"],
                    "prior_lambda": sh["prior_lambda"],
                    "dense_sieve_lambda": dense_lam,
                    "kalman_sieve_lambda": kalman_lam,
                    "abs_rg_error": rg_err,
                    "orbit_or_cluster_spread": cluster_spread,
                }
            )

        return {
            "P_L": self.P_L,
            "phi_L": self.phi_L,
            "n_comp": self.n_comp,
            "max_orbit_spread": max_orbit_spread,
            "max_rg_error": max_rg_error,
            "finest_shell_shift": finest_shell_shift,
            "orbit_means": orbit_means,
            "shells": list(reversed(shell_reports)),
        }

    @staticmethod
    def verify_faraday_cage_infrared_regularization(
        primes: Sequence[int] = (2, 3, 5, 7),
        base_v: Sequence[float] = (5.0, 3.0, 2.0, 1.5, 1.0),
        sigma_sq: float = 0.5,
        M_values: Sequence[float] = (1.0, 1e2, 1e4, 1e6, 1e8),
    ) -> Dict[str, Any]:
        """Verify Paper II Theorem 2.4 (Prediction D4 & Faraday-Cage Resolution):
        As coarse variances v_0..v_{L-1} scale by M -> infinity while v_L and sigma^2 stay fixed,
        all coarse Sieve Schur eigenvalues converge to the universal Faraday-cage ceiling
        v_L + (p_L - 1)(v_L + sigma^2).
        """
        p_L = primes[-1]
        v_L = float(base_v[-1])
        universal_ceiling = v_L + (p_L - 1) * (v_L + sigma_sq)

        trajectory = []
        for M in M_values:
            scaled_v = [float(M) * float(x) for x in base_v[:-1]] + [v_L]
            space = PrimorialSieveSpace(primes, scaled_v)
            rg = space.backward_kalman_sieve_rg(sigma_sq)
            shells = {int(s["shell_k"]): float(s["kalman_sieve_lambda"]) for s in rg["survivor_shells"]}
            prior_0 = float(rg["survivor_shells"][0]["prior_lambda"])
            coarse_vals = [val for k, val in shells.items() if k < len(primes)]
            max_coarse_dev = max(abs(val - universal_ceiling) for val in coarse_vals)
            trajectory.append(
                {
                    "M": M,
                    "prior_ratio_lambda0_over_vL": prior_0 / v_L,
                    "coarse_shells": {k: shells[k] for k in shells if k < len(primes)},
                    "finest_shell_vL": shells[len(primes)],
                    "sieve_condition_ratio": shells[0] / shells[len(primes)],
                    "max_deviation_from_faraday_ceiling": max_coarse_dev,
                }
            )

        return {
            "universal_faraday_ceiling": universal_ceiling,
            "ceiling_condition_ratio": universal_ceiling / v_L,
            "d4_naive_bound_2_0_snapped": (universal_ceiling / v_L) > 2.0,
            "asymptotic_deviation_at_max_M": trajectory[-1]["max_deviation_from_faraday_ceiling"],
            "trajectory": trajectory,
        }
