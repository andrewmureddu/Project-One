"""Adaptive Cylinder-Gated Thompson Sampling (ACTS) and operator-norm variance budgeting.

Implements exact O(T^2 N) sequential Kalman + Matheron conditional simulation on
hierarchical binary Cantor trees {0, 1}^L, auditing the single-step spectral variance
budget Delta D_t <= ||Sigma_t||_op (1 - e^{-2 iota_t}).
"""

from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
from ..core.linalg import Vector, dot
from ..core.rng import SeededRNG
from ..spaces.dyadic_cantor import DyadicCantorSpace, tree_correlated_variances


@dataclass
class ACTSConfig:
    """Configuration for Adaptive Cylinder-Gated Thompson Sampling (ACTS) and baseline schedules."""

    L: int = 9
    T: int = 256
    sigma: float = 1.0
    rho_tree: float = 0.6
    policy: str = "acts"  # "acts", "linear_leaf", "linear_depth", "var_paced"
    m0: int = 16
    buffer_B: int = 16
    tau_cert: float = 0.50
    delta_m: int = 4
    staking_cap_K: Optional[int] = 4
    unit_l1_budget: bool = False
    prior_mean: float = -1.0
    alpha: float = 2.0
    beta: float = 0.05
    kappa: float = 2.0


class CantorBanditEnv:
    """Hierarchical Gaussian environment on the binary Cantor tree {0, 1}^L (N = 2^L leaves)."""

    def __init__(self, L: int, rho_tree: float, prior_mean: float = -1.0) -> None:
        self.L = int(L)
        self.N = 1 << self.L
        self.rho_tree = float(rho_tree)
        self.prior_mean = float(prior_mean)
        self.v = tree_correlated_variances(self.L, self.rho_tree)
        self.space = DyadicCantorSpace(self.L, self.v)
        self.haar_shells = self.space.haar_eigenvalues()
        self.lambda_max_prior = self.haar_shells[0]

    def sample_prior_zero_mean(self, rng: SeededRNG) -> Vector:
        """Sample theta^(0) ~ N(0, Sigma_0) in O(N) time by summing cylinder innovations."""
        if self.rho_tree <= 0.0:
            return rng.normal_vec(self.N, 0.0, 1.0)
        leaf_vals = [0.0] * self.N
        for m in range(self.L + 1):
            vm = self.v[m]
            if vm <= 0.0:
                continue
            sd = math.sqrt(vm)
            num_cyl = 1 << m
            cyl_size = 1 << (self.L - m)
            for u in range(num_cyl):
                z = rng.normal(0.0, sd)
                start = u * cyl_size
                for x in range(start, start + cyl_size):
                    leaf_vals[x] += z
        return leaf_vals

    def multiply_sigma0_sparse(
        self, supp_indices: Sequence[int], supp_vals: Sequence[float]
    ) -> Vector:
        """Compute Sigma_0 @ A in O(N + L * |supp|) time via tree-prefix aggregation."""
        if self.rho_tree <= 0.0:
            out = [0.0] * self.N
            for idx, val in zip(supp_indices, supp_vals):
                out[idx] += val
            return out

        out = [0.0] * self.N
        for m in range(self.L + 1):
            vm = self.v[m]
            if vm <= 0.0:
                continue
            shift = self.L - m
            cyl_sums: Dict[int, float] = {}
            for idx, val in zip(supp_indices, supp_vals):
                c_id = idx >> shift
                cyl_sums[c_id] = cyl_sums.get(c_id, 0.0) + val
            for c_id, c_sum in cyl_sums.items():
                contrib = vm * c_sum
                start = c_id << shift
                end = start + (1 << shift)
                for x in range(start, end):
                    out[x] += contrib
        return out


class ACTSController:
    """Exact Bayesian Kalman + Matheron Thompson Sampling controller."""

    def __init__(self, config: ACTSConfig, env: CantorBanditEnv) -> None:
        self.cfg = config
        self.env = env
        self.N = env.N
        self.sigma_sq = config.sigma ** 2

        self.mu: Vector = [config.prior_mean] * self.N
        self.diag_var: Vector = [1.0] * self.N
        self.D_t: float = 0.0
        self.m_t: int = config.m0

        self.history_supp_idx: List[List[int]] = []
        self.history_supp_val: List[List[float]] = []
        self.history_u: List[Vector] = []
        self.history_k: List[Vector] = []
        self.history_denom: List[float] = []

    def count_uncertified(self, m_active: int) -> int:
        """Count unresolved coordinates U_t = |{i < m_active : (Sigma_t)_{ii} > tau_cert}|."""
        tau = self.cfg.tau_cert
        return sum(1 for i in range(m_active) if self.diag_var[i] > tau)

    def update_frontier_size(self, step_t: int) -> int:
        """Advance active prefix frontier m_t under the configured gating policy."""
        pol = self.cfg.policy
        if pol == "acts":
            if step_t == 0:
                self.m_t = min(self.N, self.cfg.m0)
            else:
                if self.count_uncertified(self.m_t) < self.cfg.buffer_B and self.m_t < self.N:
                    self.m_t = min(self.N, self.m_t + self.cfg.delta_m)
        elif pol == "linear_leaf":
            self.m_t = max(2, min(self.N, int(math.floor(self.cfg.alpha * (step_t + 1)))))
        elif pol == "linear_depth":
            k_t = min(self.env.L, 1 + int(math.floor(self.cfg.beta * (step_t + 1))))
            self.m_t = min(self.N, 1 << k_t)
        elif pol == "var_paced":
            self.m_t = max(2, min(self.N, self.cfg.m0 + int(math.floor(self.cfg.kappa * self.D_t))))
        else:
            raise ValueError(f"Unknown policy: {pol!r}")
        return self.m_t

    def sample_thompson_active(self, m_active: int, rng: SeededRNG) -> Vector:
        """Draw exact posterior sample tilde{theta}_t ~ N(mu_t, Sigma_t) on {0..m_active-1}."""
        d = self.env.sample_prior_zero_mean(rng)
        sigma = self.cfg.sigma
        for s in range(len(self.history_k)):
            s_idx = self.history_supp_idx[s]
            s_val = self.history_supp_val[s]
            ks = self.history_k[s]
            dot_ad = math.fsum(val * d[idx] for idx, val in zip(s_idx, s_val))
            r_s = dot_ad + rng.normal(0.0, sigma)
            for i in range(self.N):
                d[i] -= r_s * ks[i]
        return [self.mu[i] + d[i] for i in range(m_active)]

    def select_action(
        self, m_active: int, theta_sample: Sequence[float]
    ) -> Tuple[List[int], List[float]]:
        """Select sparse action (supp_indices, supp_values) on the active frontier."""
        if self.cfg.unit_l1_budget:
            K = self.cfg.staking_cap_K or 4
            if self.cfg.prior_mean < 0.0:
                pos = [i for i in range(m_active) if theta_sample[i] > 0.0]
                pos.sort(key=lambda i: theta_sample[i], reverse=True)
                chosen = pos[:K]
                if not chosen:
                    best = max(range(m_active), key=lambda i: theta_sample[i])
                    return [best], [1.0 / K]
                return chosen, [1.0 / K] * len(chosen)
            ranked = sorted(range(m_active), key=lambda i: abs(theta_sample[i]), reverse=True)
            chosen = ranked[:K]
            vals = [(1.0 / K) if theta_sample[i] >= 0.0 else (-1.0 / K) for i in chosen]
            return chosen, vals

        pos_coords = [i for i in range(m_active) if theta_sample[i] > 0.0]
        if self.cfg.staking_cap_K is None:
            return pos_coords, [1.0] * len(pos_coords)

        tau = self.cfg.tau_cert
        K = self.cfg.staking_cap_K
        certified_pos = [i for i in pos_coords if self.diag_var[i] <= tau]
        uncertain_pos = [i for i in pos_coords if self.diag_var[i] > tau]
        uncertain_pos.sort(key=lambda i: theta_sample[i], reverse=True)
        chosen = sorted(certified_pos + uncertain_pos[:K])
        return chosen, [1.0] * len(chosen)

    def step_kalman_update(
        self, supp_idx: List[int], supp_val: List[float], reward_obs: float
    ) -> Dict[str, float]:
        """Apply exact rank-1 Kalman update and audit the operator-norm variance budget."""
        if not supp_idx:
            return {
                "delta_D": 0.0,
                "iota_nats": 0.0,
                "spectral_bound": 0.0,
                "bound_violated": 0.0,
            }

        u_t = self.env.multiply_sigma0_sparse(supp_idx, supp_val)
        for s in range(len(self.history_k)):
            us = self.history_u[s]
            ks = self.history_k[s]
            dot_ua = math.fsum(us[idx] * val for idx, val in zip(supp_idx, supp_val))
            if dot_ua != 0.0:
                for i in range(self.N):
                    u_t[i] -= dot_ua * ks[i]

        q_t = max(0.0, math.fsum(u_t[idx] * val for idx, val in zip(supp_idx, supp_val)))
        denom = self.sigma_sq + q_t
        k_t = [u_t[i] / denom for i in range(self.N)]

        pred_reward = math.fsum(self.mu[idx] * val for idx, val in zip(supp_idx, supp_val))
        innov = reward_obs - pred_reward
        for i in range(self.N):
            self.mu[i] += innov * k_t[i]
            self.diag_var[i] = max(1e-15, self.diag_var[i] - k_t[i] * u_t[i])

        delta_D = dot(k_t, u_t)
        self.D_t += delta_D
        iota_nats = 0.5 * math.log(1.0 + q_t / self.sigma_sq)
        spectral_bound = self.env.lambda_max_prior * (q_t / denom)
        violated = 1.0 if (delta_D > spectral_bound + 1e-10) else 0.0

        self.history_supp_idx.append(supp_idx)
        self.history_supp_val.append(supp_val)
        self.history_u.append(u_t)
        self.history_k.append(k_t)
        self.history_denom.append(denom)

        return {
            "delta_D": delta_D,
            "iota_nats": iota_nats,
            "spectral_bound": spectral_bound,
            "bound_violated": violated,
        }


def run_bandit_trajectory(cfg: ACTSConfig, seed: int) -> Dict[str, Any]:
    """Run a single T-step bandit trajectory with Common Random Numbers (CRN) separation."""
    env = CantorBanditEnv(cfg.L, cfg.rho_tree, prior_mean=cfg.prior_mean)
    rng_env = SeededRNG(seed * 10007 + 1)
    rng_noise = SeededRNG(seed * 10007 + 2)
    rng_agent = SeededRNG(seed * 10007 + 3)

    theta_true = [cfg.prior_mean + x for x in env.sample_prior_zero_mean(rng_env)]
    controller = ACTSController(cfg, env)
    T = cfg.T
    expected_rewards: List[float] = []
    active_vars: List[float] = []
    frontier_sizes: List[int] = []
    max_delta_D = 0.0
    violations = 0

    for t in range(T):
        m_t = controller.update_frontier_size(t)
        frontier_sizes.append(m_t)
        theta_tilde = controller.sample_thompson_active(m_t, rng_agent)
        supp_idx, supp_val = controller.select_action(m_t, theta_tilde)

        exp_r = math.fsum(theta_true[idx] * val for idx, val in zip(supp_idx, supp_val))
        obs_r = exp_r + rng_noise.normal(0.0, cfg.sigma)

        step_info = controller.step_kalman_update(supp_idx, supp_val, obs_r)
        if step_info["delta_D"] > max_delta_D:
            max_delta_D = step_info["delta_D"]
        violations += int(step_info["bound_violated"])

        expected_rewards.append(exp_r)
        active_vars.append(math.fsum(controller.diag_var[:m_t]) / float(m_t))

    q_len = max(1, T // 4)
    first_q = math.fsum(expected_rewards[:q_len]) / float(q_len)
    last_q = math.fsum(expected_rewards[T - q_len :]) / float(q_len)
    return {
        "first_q_reward": first_q,
        "last_q_reward": last_q,
        "trend_q4_minus_q1": last_q - first_q,
        "resolved_D_T": controller.D_t,
        "last_q_active_var": math.fsum(active_vars[T - q_len :]) / float(q_len),
        "max_delta_D": max_delta_D,
        "violations": violations,
        "final_m_T": float(frontier_sizes[-1]),
        "expansion_rate_alpha_hat": float(frontier_sizes[-1]) / float(T),
    }
