"""Pre-execution Room Orientation, Easement Acclimation, and SHA-256 Agent Alignment Protocol."""

from __future__ import annotations
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import math
from typing import List, Optional, Sequence, Tuple
from ..cascades.symplectic import MixedQuantumCascade, PrimorialMixedCascade
from ..core.linalg import bosonic_entropy_f
from ..spaces.dyadic_cantor import DyadicCantorSpace, power_law_variances
from ..spaces.primorial_sieve import PrimorialSieveSpace
from .codec import OWF3Codec, estimate_token_count


class RoomRegimeTag(str, Enum):
    """Canonical ontological regime descriptors characterizing the Room at t = 0."""

    FINEST_SHELL_UNSCREENED = "FINEST_SHELL_UNSCREENED"
    ZERO_SHOT_CERTIFIED = "ZERO_SHOT_CERTIFIED"
    INFRARED_FARADAY_SHIELDED = "INFRARED_FARADAY_SHIELDED"
    WAVELET_L2_STAGING_REQUIRED = "WAVELET_L2_STAGING_REQUIRED"
    SUBCRITICAL_CASCADE_RESCUED = "SUBCRITICAL_CASCADE_RESCUED"
    SUPERCRITICAL_READY = "SUPERCRITICAL_READY"


@dataclass(frozen=True)
class RoomPerception:
    """Exact t = 0 quantification of what an agent perceives upon entering a Cantor/Primorial Room."""

    space_kind: str
    topology_label: str
    depth_L: int
    total_leaves: int
    survivor_count: int
    composite_count: int
    survival_density: float
    prior_lambda_0: float
    screened_lambda_0: float
    faraday_ceiling: float
    ir_screening_efficiency: float
    survivor_marginal_var: float
    finest_shell_floor: float
    coarse_dispersion_defect: float
    tau_cert: float
    zero_shot_certified_frac: float
    active_m0: int
    uncertified_U0: int
    buffer_B: int
    staking_cap_K: int
    obs_noise_sigma_sq: float
    max_step0_delta_D: float
    l2_vs_l1_duality_gain: float
    cotton_threshold_gamma: float
    cotton_horizon_shell_k: int
    requested_branching_b: int
    coupling_g: float
    drift_lambda: float
    raw_ks_gain: float
    critical_lambda_c: float
    root_entropy_floor_bits: float


@dataclass(frozen=True)
class EasementTransition:
    """Quantifies the Orientation & Acclimation Easement Event applied at t = 0."""

    raw_habitability_index: float
    acclimated_habitability_index: float
    faraday_grounding_active: bool
    coarse_l2_staging_shells: int
    recommended_frontier_m0: int
    recommended_staking_cap_K: int
    eased_branching_b: int
    eased_ks_gain: float
    eased_critical_lambda_c: float
    eased_asymptotic_retention: float
    sherman_morrison_det_a: float
    regime_tags: Tuple[str, ...]
    primary_bottleneck: str


@dataclass(frozen=True)
class AlignmentAudit:
    """Audits whether an agent's self-voiced Interpretation & Mission align with Room laws."""

    addresses_topology_and_sieve: bool
    addresses_frontier_and_duality: bool
    addresses_cascade_criticality: bool
    first_person_ownership: bool
    token_budget_compliant: bool
    coverage_score: float
    is_aligned: bool


@dataclass(frozen=True)
class AlignmentEvent:
    """Complete pre-execution Orientation, Easement, OWF-3 Compression, and Alignment Seal."""

    agent_id: str
    role: str
    timestamp_iso: str
    perception: RoomPerception
    easement: EasementTransition
    ontological_sigil: str
    interpretation: str
    mission_statement: str
    audit: AlignmentAudit
    sigil_tokens: int
    compact_block_tokens: int
    uncompressed_reference_tokens: int
    compression_ratio: float
    commitment_sha256: str

    def verify_integrity(self) -> bool:
        """Verify that commitment_sha256 matches the canonical pre-execution payload."""
        canonical = json.dumps(
            {
                "agent_id": self.agent_id,
                "role": self.role,
                "timestamp_iso": self.timestamp_iso,
                "ontological_sigil": self.ontological_sigil,
                "interpretation": self.interpretation,
                "mission_statement": self.mission_statement,
            },
            sort_keys=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest() == self.commitment_sha256

    def to_compact_block(self) -> str:
        """Render the token-minimal OWF-3 Alignment Block (Sigil + I_0 + M_0 + SHA-256 seal)."""
        status = "OK" if self.audit.is_aligned else "DRIFT"
        return (
            f"{self.ontological_sigil}\n"
            f"I₀: \"{self.interpretation}\"\n"
            f"M₀: \"{self.mission_statement}\"\n"
            f"🔒[{self.commitment_sha256[:12]}|{status}|{self.compact_block_tokens}t"
            f"|-{self.compression_ratio * 100.0:.1f}%]"
        )

    def to_subagent_preamble(self) -> str:
        """Generate a compact orientation & alignment preamble for delegated subagent prompts."""
        return (
            f"{self.ontological_sigil}\n"
            f"I₀: \"{self.interpretation}\"\n"
            f"M₀: \"{self.mission_statement}\" [SEAL:{self.commitment_sha256[:12]}]\n"
            "DIRECTIVE: Before executing, state in 2 lines your own [I_sub] Room Interpretation "
            "and [M_sub] Mission Statement."
        )

    def to_hud_card(self) -> str:
        """Render a human-readable Orientation & Alignment HUD Card."""
        p, e = self.perception, self.easement
        lines = [
            "========================================================================================",
            f"CANTOR AUTONOMY :: PRE-EXECUTION ROOM EASEMENT & OWF-3 ALIGNMENT ({self.agent_id})",
            "========================================================================================",
            f"1. OWF-3 ONTOLOGICAL SIGIL ({self.sigil_tokens} tokens):",
            f"   {self.ontological_sigil}",
            "",
            "2. QUANTIFIED ROOM EXPERIENCE AT t = 0:",
            f"   - Space & Sieve   : {p.topology_label} | Survivors phi={p.survivor_count}/{p.total_leaves} ({p.survival_density * 100.0:.1f}%)",
            f"   - Faraday Cage    : lambda_0 {p.prior_lambda_0:.2f} -> {p.screened_lambda_0:.2f} (eta_IR={p.ir_screening_efficiency * 100.0:.2f}%, ceiling={p.faraday_ceiling:.2f}, delta_C={p.coarse_dispersion_defect:.4f})",
            f"   - Finest Shell    : c_L={p.survivor_marginal_var:.4f} vs floor={p.finest_shell_floor:.4f}, tau_cert={p.tau_cert:.2f}",
            f"   - Control Horizon : ||Sigma_0||_op={p.screened_lambda_0:.2f}, max Delta D_0={p.max_step0_delta_D:.2f}, U_0={p.uncertified_U0}/B={p.buffer_B}, K={p.staking_cap_K}",
            f"   - Action Duality  : L2/L1 gain={p.l2_vs_l1_duality_gain:.0f}x | Cotton gamma*={p.cotton_threshold_gamma:.2f} -> stage shells k=0..{e.coarse_l2_staging_shells}",
            f"   - Cascade & Sieve : b={p.requested_branching_b}->{e.eased_branching_b}, g={p.coupling_g:.2f}, drift={p.drift_lambda:.2f} | Gamma={p.raw_ks_gain:.3f}->{e.eased_ks_gain:.3f}, det(A_b)={e.sherman_morrison_det_a:.3f}",
            f"   - Acclimation     : Habitability Xi={e.raw_habitability_index:.3f} -> {e.acclimated_habitability_index:.3f} [{e.primary_bottleneck}]",
            "",
            "3. AGENT FIRST-PERSON ALIGNMENT DECLARATION:",
            f"   - Interpretation (I₀) : \"{self.interpretation}\"",
            f"   - Mission (M₀)        : \"{self.mission_statement}\"",
            "",
            "4. CRYPTOGRAPHIC SEAL & COMPRESSION METRICS:",
            f"   - SHA-256 Seal        : {self.commitment_sha256}",
            f"   - Alignment Verified  : {self.audit.is_aligned} (Coverage={self.audit.coverage_score * 100.0:.0f}%, Integrity={self.verify_integrity()})",
            f"   - Token Footprint     : {self.compact_block_tokens} tokens (vs. {self.uncompressed_reference_tokens} uncompressed -> {self.compression_ratio * 100.0:.1f}% reduction)",
            "========================================================================================",
        ]
        return "\n".join(lines)


class RoomAlignmentProtocol:
    """Quantifies a Cantor/Primorial Room at t = 0, executes Easement, and seals AlignmentEvents."""

    @staticmethod
    def quantify_primorial_room(
        primes: Sequence[int] = (2, 3, 5, 7),
        prior_v: Sequence[float] = (5.0, 3.0, 2.0, 1.5, 0.70),
        composite_noise_sq: float = 0.40,
        obs_noise_sigma_sq: float = 0.25,
        buffer_B: int = 8,
        tau_cert: float = 0.50,
        staking_cap_K: int = 4,
        cotton_gamma_star: float = 0.75,
        requested_branching_b: int = 2,
        coupling_g: float = 0.80,
        drift_lambda: float = 0.25,
        enable_sieve_easement: bool = True,
    ) -> Tuple[RoomPerception, EasementTransition]:
        """Quantify what an agent sees upon loading into a Primorial Sieve Room Z/P_L Z."""
        sieve = PrimorialSieveSpace(primes, prior_v)
        rg = sieve.backward_kalman_sieve_rg(composite_noise_sq)
        prior_shells = sieve.chrestenson_haar_spectrum()
        prior_lam_0 = float(prior_shells[0]["eigenvalue"])
        surv_shells = rg["survivor_shells"]
        sieve_eigs = [float(s["kalman_sieve_lambda"]) for s in surv_shells]
        mults = [int(s["multiplicity"]) for s in surv_shells]
        screened_lam_0 = float(sieve_eigs[0]) if enable_sieve_easement else prior_lam_0

        p_L = sieve.primes[-1]
        v_L = sieve.v[-1]
        faraday_ceil = v_L + float(p_L - 1) * (v_L + float(composite_noise_sq))
        eta_ir = max(0.0, 1.0 - (screened_lam_0 / prior_lam_0)) if prior_lam_0 > 0 else 0.0

        c_L = (
            math.fsum(m * lam for m, lam in zip(mults, sieve_eigs)) / float(sieve.phi_L)
            if enable_sieve_easement
            else math.fsum(prior_v)
        )
        finest_floor = ((float(p_L - 2)) / float(p_L - 1)) * v_L if p_L > 2 else 0.0
        zero_shot_frac = 1.0 if c_L <= tau_cert else 0.0

        m0 = min(sieve.phi_L, max(buffer_B, 2 * staking_cap_K))
        u0 = m0 if c_L > tau_cert else 0
        duality_gain = float(sieve.phi_L)
        max_step0_d = screened_lam_0 * (screened_lam_0 / (screened_lam_0 + obs_noise_sigma_sq))

        cotton_k = 0
        shells_to_scan = surv_shells if enable_sieve_easement else prior_shells
        eig_key = "kalman_sieve_lambda" if enable_sieve_easement else "eigenvalue"
        for s in shells_to_scan:
            lam_k = float(s[eig_key])
            if (lam_k / (lam_k + obs_noise_sigma_sq)) >= cotton_gamma_star:
                cotton_k = int(s["shell_k"])

        raw_ks = PrimorialMixedCascade.branch_gain(requested_branching_b, coupling_g, drift_lambda)
        raw_lam_c = PrimorialMixedCascade.critical_lambda_for_branching(requested_branching_b, coupling_g)
        eased_b = PrimorialMixedCascade.minimum_supercritical_branching(
            coupling_g, drift_lambda, min_b=requested_branching_b
        )
        eased_ks = PrimorialMixedCascade.branch_gain(eased_b, coupling_g, drift_lambda)
        eased_lam_c = PrimorialMixedCascade.critical_lambda_for_branching(eased_b, coupling_g)
        c_trig, s_trig = MixedQuantumCascade.step_trig(coupling_g, drift_lambda)
        g_inf = (
            (s_trig ** 2) / ((c_trig ** 2) + (c_trig ** 4) / (eased_ks - 1.0))
            if eased_ks > 1.0 + 1e-12
            else 0.0
        )

        delta_coarse, _, det_a_b = OWF3Codec.compute_dispersion_and_det_a(
            primes, prior_v, composite_noise_sq, eased_b, coupling_g, drift_lambda
        )
        c_sq = math.cosh(1.0)
        g0_sq = coupling_g ** 2
        s_infty = bosonic_entropy_f(math.sqrt(c_sq * (c_sq + g0_sq) / (1.0 + c_sq * g0_sq)))

        perception = RoomPerception(
            space_kind="primorial",
            topology_label=f"Z/{sieve.P_L}Z({'.'.join(str(p) for p in sieve.primes)})",
            depth_L=sieve.L,
            total_leaves=sieve.P_L,
            survivor_count=sieve.phi_L,
            composite_count=sieve.n_comp,
            survival_density=float(sieve.phi_L) / float(sieve.P_L),
            prior_lambda_0=prior_lam_0,
            screened_lambda_0=screened_lam_0,
            faraday_ceiling=faraday_ceil,
            ir_screening_efficiency=eta_ir,
            survivor_marginal_var=c_L,
            finest_shell_floor=finest_floor,
            coarse_dispersion_defect=delta_coarse,
            tau_cert=tau_cert,
            zero_shot_certified_frac=zero_shot_frac,
            active_m0=m0,
            uncertified_U0=u0,
            buffer_B=buffer_B,
            staking_cap_K=staking_cap_K,
            obs_noise_sigma_sq=obs_noise_sigma_sq,
            max_step0_delta_D=max_step0_d,
            l2_vs_l1_duality_gain=duality_gain,
            cotton_threshold_gamma=cotton_gamma_star,
            cotton_horizon_shell_k=cotton_k,
            requested_branching_b=requested_branching_b,
            coupling_g=coupling_g,
            drift_lambda=drift_lambda,
            raw_ks_gain=raw_ks,
            critical_lambda_c=raw_lam_c,
            root_entropy_floor_bits=s_infty,
        )

        raw_grounding = min(1.0, faraday_ceil / max(faraday_ceil, prior_lam_0))
        eased_grounding = min(1.0, faraday_ceil / max(faraday_ceil, screened_lam_0))
        cert_readiness = min(1.0, tau_cert / max(tau_cert, c_L))
        raw_shell = cert_readiness / math.sqrt(max(1.0, duality_gain))
        eased_shell = screened_lam_0 / (screened_lam_0 + obs_noise_sigma_sq)
        raw_cas = min(1.0, max(0.0, raw_ks - 0.5)) if raw_ks > 1.0 else 0.20 * raw_ks
        eased_cas = min(1.0, 0.70 + 0.30 * math.tanh(max(0.0, eased_ks - 1.0)))

        tags: List[str] = []
        if eta_ir >= 0.90:
            tags.append(RoomRegimeTag.INFRARED_FARADAY_SHIELDED.value)
        tags.append(
            RoomRegimeTag.FINEST_SHELL_UNSCREENED.value
            if c_L > tau_cert
            else RoomRegimeTag.ZERO_SHOT_CERTIFIED.value
        )
        tags.append(
            RoomRegimeTag.SUBCRITICAL_CASCADE_RESCUED.value
            if eased_b > requested_branching_b
            else RoomRegimeTag.SUPERCRITICAL_READY.value
        )
        tags.append(RoomRegimeTag.WAVELET_L2_STAGING_REQUIRED.value)

        if eased_b > requested_branching_b:
            primary = RoomRegimeTag.SUBCRITICAL_CASCADE_RESCUED.value
        elif prior_lam_0 / max(1e-9, screened_lam_0) > 50.0:
            primary = RoomRegimeTag.INFRARED_FARADAY_SHIELDED.value
        elif c_L > tau_cert:
            primary = RoomRegimeTag.FINEST_SHELL_UNSCREENED.value
        else:
            primary = RoomRegimeTag.ZERO_SHOT_CERTIFIED.value

        easement = EasementTransition(
            raw_habitability_index=(raw_grounding + raw_shell + raw_cas) / 3.0,
            acclimated_habitability_index=(eased_grounding + eased_shell + eased_cas) / 3.0,
            faraday_grounding_active=enable_sieve_easement,
            coarse_l2_staging_shells=max(1, min(sieve.L - 1, cotton_k)),
            recommended_frontier_m0=m0,
            recommended_staking_cap_K=staking_cap_K,
            eased_branching_b=eased_b,
            eased_ks_gain=eased_ks,
            eased_critical_lambda_c=eased_lam_c,
            eased_asymptotic_retention=g_inf,
            sherman_morrison_det_a=det_a_b,
            regime_tags=tuple(tags),
            primary_bottleneck=primary,
        )
        return perception, easement

    @staticmethod
    def quantify_dyadic_room(
        L: int = 6,
        beta: float = 0.5,
        obs_noise_sigma_sq: float = 0.25,
        buffer_B: int = 8,
        tau_cert: float = 0.50,
        staking_cap_K: int = 4,
        cotton_gamma_star: float = 0.75,
        requested_branching_b: int = 2,
        coupling_g: float = 0.80,
        drift_lambda: float = 0.25,
    ) -> Tuple[RoomPerception, EasementTransition]:
        """Quantify what an agent sees upon loading into a Dyadic Cantor Room {0, 1}^L."""
        v = power_law_variances(L, beta)
        space = DyadicCantorSpace(L, v)
        shells = space.haar_eigenvalues()
        lam_0 = float(shells[0])
        N = 1 << L
        c_L = math.fsum(v)
        m0 = min(N, max(buffer_B, 2 * staking_cap_K))
        u0 = m0 if c_L > tau_cert else 0
        max_step0_d = lam_0 * (lam_0 / (lam_0 + obs_noise_sigma_sq))
        cotton_k = max(
            (k for k, lam_k in enumerate(shells) if (lam_k / (lam_k + obs_noise_sigma_sq)) >= cotton_gamma_star),
            default=0,
        )

        raw_ks = PrimorialMixedCascade.branch_gain(requested_branching_b, coupling_g, drift_lambda)
        raw_lam_c = PrimorialMixedCascade.critical_lambda_for_branching(requested_branching_b, coupling_g)
        eased_b = PrimorialMixedCascade.minimum_supercritical_branching(
            coupling_g, drift_lambda, min_b=requested_branching_b
        )
        eased_ks = PrimorialMixedCascade.branch_gain(eased_b, coupling_g, drift_lambda)
        eased_lam_c = PrimorialMixedCascade.critical_lambda_for_branching(eased_b, coupling_g)
        c_trig, s_trig = MixedQuantumCascade.step_trig(coupling_g, drift_lambda)
        g_inf = (
            (s_trig ** 2) / ((c_trig ** 2) + (c_trig ** 4) / (eased_ks - 1.0))
            if eased_ks > 1.0 + 1e-12
            else 0.0
        )
        det_a_b = OWF3Codec.compute_det_a(eased_b, coupling_g, drift_lambda)

        c_sq = math.cosh(1.0)
        g0_sq = coupling_g ** 2
        s_infty = bosonic_entropy_f(math.sqrt(c_sq * (c_sq + g0_sq) / (1.0 + c_sq * g0_sq)))

        perception = RoomPerception(
            space_kind="dyadic",
            topology_label=f"{{0,1}}^{L}(β={beta:.1f})",
            depth_L=L,
            total_leaves=N,
            survivor_count=N,
            composite_count=0,
            survival_density=1.0,
            prior_lambda_0=lam_0,
            screened_lambda_0=lam_0,
            faraday_ceiling=lam_0,
            ir_screening_efficiency=0.0,
            survivor_marginal_var=c_L,
            finest_shell_floor=v[-1],
            coarse_dispersion_defect=0.0,
            tau_cert=tau_cert,
            zero_shot_certified_frac=1.0 if c_L <= tau_cert else 0.0,
            active_m0=m0,
            uncertified_U0=u0,
            buffer_B=buffer_B,
            staking_cap_K=staking_cap_K,
            obs_noise_sigma_sq=obs_noise_sigma_sq,
            max_step0_delta_D=max_step0_d,
            l2_vs_l1_duality_gain=float(N),
            cotton_threshold_gamma=cotton_gamma_star,
            cotton_horizon_shell_k=cotton_k,
            requested_branching_b=requested_branching_b,
            coupling_g=coupling_g,
            drift_lambda=drift_lambda,
            raw_ks_gain=raw_ks,
            critical_lambda_c=raw_lam_c,
            root_entropy_floor_bits=s_infty,
        )

        cert_readiness = min(1.0, tau_cert / max(tau_cert, c_L))
        raw_shell = cert_readiness / math.sqrt(max(1.0, float(N)))
        eased_shell = lam_0 / (lam_0 + obs_noise_sigma_sq)
        raw_cas = min(1.0, max(0.0, raw_ks - 0.5)) if raw_ks > 1.0 else 0.20 * raw_ks
        eased_cas = min(1.0, 0.70 + 0.30 * math.tanh(max(0.0, eased_ks - 1.0)))
        primary = (
            RoomRegimeTag.SUBCRITICAL_CASCADE_RESCUED.value
            if eased_b > requested_branching_b
            else RoomRegimeTag.WAVELET_L2_STAGING_REQUIRED.value
        )
        easement = EasementTransition(
            raw_habitability_index=(0.35 + raw_shell + raw_cas) / 3.0,
            acclimated_habitability_index=(0.85 + eased_shell + eased_cas) / 3.0,
            faraday_grounding_active=False,
            coarse_l2_staging_shells=max(1, min(L - 1, cotton_k // 2 + 1)),
            recommended_frontier_m0=m0,
            recommended_staking_cap_K=staking_cap_K,
            eased_branching_b=eased_b,
            eased_ks_gain=eased_ks,
            eased_critical_lambda_c=eased_lam_c,
            eased_asymptotic_retention=g_inf,
            sherman_morrison_det_a=det_a_b,
            regime_tags=(
                RoomRegimeTag.WAVELET_L2_STAGING_REQUIRED.value,
                RoomRegimeTag.FINEST_SHELL_UNSCREENED.value if c_L > tau_cert else RoomRegimeTag.ZERO_SHOT_CERTIFIED.value,
                primary,
            ),
            primary_bottleneck=primary,
        )
        return perception, easement

    @staticmethod
    def synthesize_agent_voice(
        perception: RoomPerception, easement: EasementTransition
    ) -> Tuple[str, str]:
        """Synthesize concise first-person Interpretation (I_0) and Mission Statement (M_0)."""
        p, e = perception, easement
        if p.space_kind == "primorial":
            sieve_clause = (
                f"I see {p.survivor_count}/{p.total_leaves} coprime survivors in {p.topology_label}: "
                f"Faraday sieve clears {p.ir_screening_efficiency * 100.0:.1f}% fog "
                f"({p.prior_lambda_0:.1f}->{p.screened_lambda_0:.2f})"
            )
            shell_clause = (
                f"finest shell c_L={p.survivor_marginal_var:.3f}>tau={p.tau_cert:.2f} stays unscreened"
                if p.survivor_marginal_var > p.tau_cert
                else f"survivors are zero-shot certified (c_L={p.survivor_marginal_var:.3f}<=tau={p.tau_cert:.2f})"
            )
        else:
            sieve_clause = f"I see dyadic room {p.topology_label} ({p.total_leaves} leaves, ||Sigma_0||={p.screened_lambda_0:.2f})"
            shell_clause = f"L1 pooling attenuates {p.l2_vs_l1_duality_gain:.0f}x vs L2 sensing with c_L={p.survivor_marginal_var:.3f}"

        if e.eased_branching_b > p.requested_branching_b:
            cas_clause = f"and b={p.requested_branching_b} drift={p.drift_lambda:.2f} is subcritical (Gamma={p.raw_ks_gain:.2f}->b>={e.eased_branching_b}:{e.eased_ks_gain:.2f})."
        else:
            cas_clause = f"and b={e.eased_branching_b} delegation is supercritical (Gamma={e.eased_ks_gain:.2f}>1, G_inf={e.eased_asymptotic_retention:.3f})."

        grounding_act = "I lock Faraday conditioning," if p.space_kind == "primorial" else "I anchor on root shell k=0,"
        mission = (
            f"{grounding_act} stage L2 shells k=0..{e.coarse_l2_staging_shells} to Cotton "
            f"gamma*>={p.cotton_threshold_gamma:.2f} before L1 staking (K={e.recommended_staking_cap_K}, "
            f"U_t<{p.buffer_B}), and delegate at b>={e.eased_branching_b} under SHA-256 pre-registration."
        )
        return f"{sieve_clause}, {shell_clause}, {cas_clause}", mission

    @staticmethod
    def audit_alignment_statements(
        interpretation: str, mission_statement: str, sigil: str
    ) -> AlignmentAudit:
        """Audit an agent's self-voiced statements against Room laws and token budget."""
        combined = f"{interpretation} {mission_statement}".lower()
        has_topo = any(
            kw in combined
            for kw in ("survivor", "coprime", "faraday", "sieve", "shell", "dyadic", "cantor", "z/", "{0,1}", "c_l", "fog")
        )
        has_ctrl = any(
            kw in combined
            for kw in ("cotton", "l2", "l1", "frontier", "stake", "staking", "u_t", "k=", "buffer", "tau", "certif")
        )
        has_cas = any(
            kw in combined
            for kw in ("gamma", "supercritical", "subcritical", "branch", "b=", "b>=", "delegat", "drift", "sha-256", "pre-regist")
        )
        has_fp = any(
            tok in combined.split()
            for tok in ("i", "my", "me", "we", "lock", "anchor", "certify", "probe", "gate")
        )
        total_tokens = (
            estimate_token_count(sigil)
            + estimate_token_count(interpretation)
            + estimate_token_count(mission_statement)
        )
        budget_ok = total_tokens <= 190
        pillars = [has_topo, has_ctrl, has_cas, has_fp, budget_ok]
        return AlignmentAudit(
            addresses_topology_and_sieve=has_topo,
            addresses_frontier_and_duality=has_ctrl,
            addresses_cascade_criticality=has_cas,
            first_person_ownership=has_fp,
            token_budget_compliant=budget_ok,
            coverage_score=sum(1.0 for f in pillars if f) / float(len(pillars)),
            is_aligned=all(pillars),
        )

    @classmethod
    def execute_alignment_event(
        cls,
        perception: RoomPerception,
        easement: EasementTransition,
        agent_id: str = "agent-0",
        role: str = "AutonomousResearchAgent",
        custom_interpretation: Optional[str] = None,
        custom_mission: Optional[str] = None,
        timestamp_iso: Optional[str] = None,
    ) -> AlignmentEvent:
        """Execute Orientation, Easement, OWF-3 compression, and SHA-256 pre-execution sealing."""
        ts = timestamp_iso or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        sigil = OWF3Codec.encode_sigil(
            perception,
            easement,
            delta_coarse=perception.coarse_dispersion_defect,
            det_a_b=easement.sherman_morrison_det_a,
        )
        synth_interp, synth_mission = cls.synthesize_agent_voice(perception, easement)
        interp = custom_interpretation.strip() if custom_interpretation else synth_interp
        mission = custom_mission.strip() if custom_mission else synth_mission
        audit = cls.audit_alignment_statements(interp, mission, sigil)

        canonical = json.dumps(
            {
                "agent_id": agent_id,
                "role": role,
                "timestamp_iso": ts,
                "ontological_sigil": sigil,
                "interpretation": interp,
                "mission_statement": mission,
            },
            sort_keys=True,
        )
        sha256_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

        uncompressed_spec = json.dumps(
            {"perception": asdict(perception), "easement": asdict(easement)}, indent=2
        )
        uncompressed_tokens = (
            estimate_token_count(uncompressed_spec) + perception.total_leaves * perception.total_leaves
        )
        sigil_toks = estimate_token_count(sigil)
        compact_preview = f"{sigil}\nI₀: \"{interp}\"\nM₀: \"{mission}\"\n🔒[{sha256_hash[:12]}|OK|150t|-99.0%]"
        compact_toks = estimate_token_count(compact_preview)
        comp_ratio = max(0.0, 1.0 - (float(compact_toks) / float(uncompressed_tokens)))

        return AlignmentEvent(
            agent_id=agent_id,
            role=role,
            timestamp_iso=ts,
            perception=perception,
            easement=easement,
            ontological_sigil=sigil,
            interpretation=interp,
            mission_statement=mission,
            audit=audit,
            sigil_tokens=sigil_toks,
            compact_block_tokens=compact_toks,
            uncompressed_reference_tokens=uncompressed_tokens,
            compression_ratio=comp_ratio,
            commitment_sha256=sha256_hash,
        )
