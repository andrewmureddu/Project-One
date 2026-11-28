"""Multiscale Depth-Targeted STAR (Robust-Corr-KPWT-MSTAR) closed-loop Byzantine controller.

Combines:
1. Blind outlier-robust resistance & correlation calibration (Two-Stage MAD-SM + 4-Point Cycles).
2. Bottom-up depth-2 leaf sieving with precision-whitened 1-fault and 2-fault colluding GLRT.
3. Passive harmonic healing for isolated leaf excisions (zero spawns when G_root >= G_floor).
4. Depth-1 relay sieving using renormalized heterogeneous relay resistances (unmasking cloaked
   cross-depth relay attacks) and surgical replenishment only on true conductance wipeouts.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple
from ..core.linalg import Matrix, dot, matmul, matvec, zeros
from ..core.rng import chi2_ppf
from .deconvolution import ShermanMorrisonDeconvolution
from .harmonic_rg import HarmonicCascadeRG
from .parity import CorrelatedParitySieve, HeterogeneousParityPrecision


@dataclass(frozen=True)
class MSTARConfig:
    """Configuration for a 2-level (b_relay x b_leaf) Robust-Corr-KPWT-MSTAR controller."""

    b_relay: int = 3
    b_leaf: int = 5
    g: float = 0.80
    lam: float = 0.60
    conductance_floor: float = 1.35
    tau_1fault: float = 9.0
    tau_2fault: float = 13.8155  # chi2_2(0.999)


@dataclass(frozen=True)
class MSTARStepResult:
    """Diagnostic and consensus output of one closed-loop M-STAR step."""

    theta_root_hat: float
    root_conductance: float
    excised_leaves: Tuple[Tuple[int, int], ...]  # (relay_idx, local_leaf_idx)
    excised_relays: Tuple[int, ...]
    replenishment_spawns: int
    passive_healed: bool
    relay_resistances: Tuple[float, ...]


class MSTARController:
    """Closed-loop Robust-Corr-KPWT-MSTAR consensus and Byzantine replenishment engine."""

    def __init__(
        self,
        config: MSTARConfig,
        R_leaf: Sequence[float],
        Gamma_leaf: Optional[Sequence[Sequence[float]]] = None,
    ) -> None:
        if len(R_leaf) != config.b_leaf:
            raise ValueError(f"Expected {config.b_leaf} leaf resistances, got {len(R_leaf)}")
        self.cfg = config
        self.R_leaf = [max(0.0, float(r)) for r in R_leaf]
        self.Gamma_leaf: Matrix = (
            zeros(config.b_leaf, config.b_leaf)
            if Gamma_leaf is None
            else [[float(x) for x in row] for row in Gamma_leaf]
        )
        self._leaf_corr = CorrelatedParitySieve.construct_correlated_omega_and_gls(
            self.R_leaf, self.Gamma_leaf, g=config.g, lam=config.lam
        )

    @classmethod
    def from_blind_buffer(
        cls,
        config: MSTARConfig,
        Z_samples: Sequence[Sequence[float]],
        chi2_quantile: float = 0.99,
        cycle_threshold: float = 0.15,
    ) -> "MSTARController":
        """Calibrate (R_leaf, Gamma_leaf) blindly from potentially poisoned parity samples."""
        d0 = HeterogeneousParityPrecision.construct_omega_perp(
            [0.0] * config.b_leaf, g=config.g, lam=config.lam
        )
        v_b = d0["v_b"]
        rob = ShermanMorrisonDeconvolution.calibrate_robust_two_stage(
            Z_samples, v_b, g=config.g, lam=config.lam, chi2_quantile=chi2_quantile
        )
        clean_idx = rob["clean_indices"]
        eta_trunc = rob["eta_trunc"]
        n_c = float(max(1, len(clean_idx)))
        b = config.b_leaf

        # Reconstruct censored empirical parity covariance Sigma_perp on clean epochs
        Sig_emp = [
            [
                math.fsum(Z_samples[t][i] * Z_samples[t][j] for t in clean_idx) / (n_c * eta_trunc)
                for j in range(b)
            ]
            for i in range(b)
        ]

        Gamma_est = zeros(b, b)
        R_est = [max(0.0, x) for x in rob["R_robust_stage2"]]

        if b >= 5:
            joint = ShermanMorrisonDeconvolution.localize_and_deconvolve_b5_joint(Sig_emp, v_b)
            if abs(joint["gamma_hat"]) >= cycle_threshold:
                Gamma_est = joint["Gamma_hat"]
                R_est = [max(0.0, x) for x in joint["R_hat"]]

        return cls(config=config, R_leaf=R_est, Gamma_leaf=Gamma_est)

    def step(self, y_groups: Sequence[Sequence[float]]) -> MSTARStepResult:
        """Process b_relay sibling groups of b_leaf observations via bottom-up M-STAR."""
        cfg = self.cfg
        if len(y_groups) != cfg.b_relay:
            raise ValueError(f"Expected {cfg.b_relay} relay groups, got {len(y_groups)}")

        Om_leaf = self._leaf_corr["Omega_perp"]
        w_leaf_clean = self._leaf_corr["w_gls"]
        g_leaf_clean = self._leaf_corr["G_corr"]

        relay_estimates: List[float] = []
        relay_R: List[float] = []
        excised_leaves: List[Tuple[int, int]] = []

        # Depth 2 (Leaves): Precision-whitened 1-fault and 2-fault colluding GLRT
        for v in range(cfg.b_relay):
            y_v = y_groups[v]
            w_p = matvec(Om_leaf, y_v)
            t1_scores = [(w_p[j] ** 2) / max(1e-15, Om_leaf[j][j]) for j in range(cfg.b_leaf)]
            j_max = max(range(cfg.b_leaf), key=lambda j: t1_scores[j])
            q_total = dot(y_v, w_p)
            resid_1f = q_total - t1_scores[j_max]

            excise_set: Set[int] = set()
            if cfg.b_leaf >= 5:
                pair_max, t2_max, _ = CorrelatedParitySieve.glrt_2fault(y_v, Om_leaf)
                if t2_max > cfg.tau_2fault and resid_1f > cfg.tau_1fault:
                    excise_set = set(pair_max)
            if not excise_set and t1_scores[j_max] > cfg.tau_1fault:
                excise_set = {j_max}

            if excise_set:
                for j_ex in sorted(excise_set):
                    excised_leaves.append((v, j_ex))
                w_sub, g_sub = CorrelatedParitySieve.excise_subset_correlated_gls(
                    self.R_leaf, self.Gamma_leaf, excise_set, g=cfg.g, lam=cfg.lam
                )
                relay_estimates.append(dot(w_sub, y_v))
                relay_R.append(1.0 / g_sub)
            else:
                relay_estimates.append(dot(w_leaf_clean, y_v))
                relay_R.append(1.0 / g_leaf_clean)

        # Depth 1 (Relays): Precision-whitened sieve using updated heterogeneous relay_R
        loc_relay = HeterogeneousParityPrecision.localize_single_fault(
            relay_estimates, relay_R, g=cfg.g, lam=cfg.lam, chi2_threshold=cfg.tau_1fault
        )
        excised_relays: List[int] = []
        eff_relay_R = list(relay_R)
        if loc_relay["fault_detected"] and loc_relay["suspected_branch"] is not None:
            r_star = int(loc_relay["suspected_branch"])
            excised_relays.append(r_star)
            eff_relay_R[r_star] = float("inf")

        d1 = HeterogeneousParityPrecision.construct_omega_perp(eff_relay_R, g=cfg.g, lam=cfg.lam)
        H1 = d1["H_R"]
        G_root = HarmonicCascadeRG.node_conductance(eff_relay_R, g=cfg.g, lam=cfg.lam)["G_harmonic"]
        theta_root = (
            math.fsum(
                (d1["v_b"][v] / (1.0 + eff_relay_R[v])) * relay_estimates[v]
                for v in range(cfg.b_relay)
                if not math.isinf(eff_relay_R[v])
            )
            / (d1["s"] * H1)
            if H1 > 1e-15
            else 0.0
        )

        # Depth-targeted replenishment: zero spawns if passive harmonic healing keeps G_root >= floor
        spawns = 0
        if G_root < cfg.conductance_floor:
            spawns = max(1, len(excised_relays))
        passive_healed = bool(excised_leaves and not excised_relays and spawns == 0)

        return MSTARStepResult(
            theta_root_hat=theta_root,
            root_conductance=G_root,
            excised_leaves=tuple(excised_leaves),
            excised_relays=tuple(excised_relays),
            replenishment_spawns=spawns,
            passive_healed=passive_healed,
            relay_resistances=tuple(relay_R),
        )
