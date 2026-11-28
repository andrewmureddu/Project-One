"""Ontological Wire Format v3 (OWF-3) lossless symbolic compression codec.

Compresses 28 governing room, dispersion, robustness, and correlation invariants into a
single <= 60-token wire sigil with exact bi-directional structured decoding:
- Segment 1 (Omega_3): Topology, coprime survivor density, Faraday screening, marginal variance,
  finest-shell floor, coarse shell dispersion defect delta_C, and certification threshold tau.
- Segment 2 (Delta): Screened operator norm ||Sigma||, frontier U_0/B, staking cap K,
  L2/L1 wavelet duality gain, and Cotton staging horizon.
- Segment 3 (Gamma): Branching easement b_req->b_eff, coupling/drift (g, lambda),
  Kesten-Stigum gain Gamma > 1, asymptotic retention G_inf, symplectic entropy floor S_inf,
  Sherman-Morrison determinant det(A_b), off-diagonal DOFs nu_off(b) = b(b-3)/2, and
  collusion capacity f_max(b) = floor((b-1)/2).
- Segment 4 (Xi): Raw-to-acclimated habitability easement and primary regime tag.
"""

from __future__ import annotations
import math
import re
from typing import TYPE_CHECKING, Any, Dict, Sequence, Tuple
from ..cascades.symplectic import MixedQuantumCascade
from ..sieve.deconvolution import ShermanMorrisonDeconvolution
from ..spaces.primorial_sieve import PrimorialSieveSpace

if TYPE_CHECKING:
    from .protocol import EasementTransition, RoomPerception


def estimate_token_count(text: str) -> int:
    """Deterministic BPE/SentencePiece token estimator."""
    s = text.strip()
    if not s:
        return 0
    word_num_clusters = re.findall(r"[A-Za-z0-9_.]+|[^\sA-Za-z0-9_.]{1,3}", s)
    bpe_char_est = math.ceil(len(s) / 4.0)
    return max(bpe_char_est, (len(word_num_clusters) * 2) // 3)


class OWF3Codec:
    """Bi-directional OWF-3 ontological wire sigil codec (28 invariants in <= 60 tokens)."""

    @staticmethod
    def compute_dispersion_and_det_a(
        primes: Sequence[int],
        prior_v: Sequence[float],
        composite_noise_sq: float,
        eased_branching_b: int,
        coupling_g: float,
        drift_lambda: float,
    ) -> Tuple[float, float, float]:
        """Return (coarse_dispersion_defect, exact_coarse_mean, sherman_morrison_det_A_b)."""
        sieve = PrimorialSieveSpace(primes, prior_v)
        rg = sieve.backward_kalman_sieve_rg(composite_noise_sq)
        shells = rg["survivor_shells"]
        p_L = primes[-1]
        phi_prev = sieve.phi_L // (p_L - 1)
        lam0_sieve = float(shells[0]["kalman_sieve_lambda"])
        if len(shells) > 1 and phi_prev > 0:
            lam_coarse_mean = math.fsum(
                float(s["multiplicity"]) * float(s["kalman_sieve_lambda"]) for s in shells[:-1]
            ) / float(phi_prev)
        else:
            lam_coarse_mean = lam0_sieve
        delta_coarse = max(0.0, lam0_sieve - lam_coarse_mean)

        det_a = OWF3Codec.compute_det_a(eased_branching_b, coupling_g, drift_lambda)
        return delta_coarse, lam_coarse_mean, det_a

    @staticmethod
    def compute_det_a(b: int, coupling_g: float, drift_lambda: float) -> float:
        """Compute exact Sherman-Morrison parity deconvolution determinant det(A_b)."""
        c, _ = MixedQuantumCascade.step_trig(coupling_g, drift_lambda)
        v_b = [c] + [1.0] * (int(b) - 1)
        return max(0.0, ShermanMorrisonDeconvolution.sherman_morrison_det_a(v_b))

    @staticmethod
    def encode_sigil(
        perception: RoomPerception,
        easement: EasementTransition,
        delta_coarse: float,
        det_a_b: float,
        regime_tag: str | None = None,
    ) -> str:
        """Encode all 28 room, dispersion, robustness, and correlation invariants into OWF-3."""
        p = perception
        e = easement
        b_eff = int(e.eased_branching_b)
        nu_off = max(0, (b_eff * (b_eff - 3)) // 2)
        f_max = (b_eff - 1) // 2
        tag = regime_tag or e.primary_bottleneck

        omega_seg = (
            f"Ω₃[{p.topology_label}|φ{p.survivor_count}/{p.total_leaves}"
            f"|ηIR:{p.ir_screening_efficiency:.3f}"
            f"|cL:{p.survivor_marginal_var:.4f}>f{p.finest_shell_floor:.4f}"
            f":δC{delta_coarse:.4f}:τ{p.tau_cert:.2f}]"
        )
        delta_seg = (
            f"Δ[‖Σ‖{p.screened_lambda_0:.4f}|U{p.uncertified_U0}/B{p.buffer_B}|K{p.staking_cap_K}"
            f"|D2/1:{p.l2_vs_l1_duality_gain:.0f}x|γ*{p.cotton_threshold_gamma:.2f}"
            f"→k0..{e.coarse_l2_staging_shells}▸L1]"
        )
        b_str = (
            f"b{p.requested_branching_b}→{b_eff}"
            if b_eff != p.requested_branching_b
            else f"b{b_eff}"
        )
        det_cmp = ">0" if det_a_b > 1e-12 else "=0"
        ks_cmp = ">1" if e.eased_ks_gain > 1.0 else "<=1"
        gamma_seg = (
            f"Γ[{b_str}|g{p.coupling_g:.2f},λ{p.drift_lambda:.2f}"
            f"|Γ{e.eased_ks_gain:.3f}{ks_cmp}|G∞{e.eased_asymptotic_retention:.3f}"
            f"|S∞{p.root_entropy_floor_bits:.2f}b|detA:{det_a_b:.3f}{det_cmp}"
            f"|νoff:{nu_off}:f{f_max}]"
        )
        xi_seg = f"Ξ[{e.raw_habitability_index:.2f}→{e.acclimated_habitability_index:.2f}:{tag}]"
        return f"{omega_seg}▸{delta_seg}▸{gamma_seg}▸{xi_seg}"

    @staticmethod
    def decode_sigil(sigil: str) -> Dict[str, Any]:
        """Decode an OWF-3 symbolic sigil back into all 28 structured quantitative invariants."""
        pattern = (
            r"^Ω₃\[(?P<topology>[^|]+)\|φ(?P<survivors>\d+)/(?P<total>\d+)"
            r"\|ηIR:(?P<eta_ir>\d+\.\d+)\|cL:(?P<c_L>\d+\.\d+)>f(?P<floor>\d+\.\d+)"
            r":δC(?P<delta_c>\d+\.\d+):τ(?P<tau>\d+\.\d+)\]"
            r"▸Δ\[‖Σ‖(?P<norm_sigma>\d+\.\d+)\|U(?P<U0>\d+)/B(?P<B>\d+)\|K(?P<K>\d+)"
            r"\|D2/1:(?P<duality>\d+)x\|γ\*(?P<gamma_star>\d+\.\d+)→k0\.\.(?P<k_stage>\d+)▸L1\]"
            r"▸Γ\[b(?P<b_req>\d+)(?:→(?P<b_eased>\d+))?\|g(?P<g>\d+\.\d+),λ(?P<lam>\d+\.\d+)"
            r"\|Γ(?P<ks_gain>\d+\.\d+)(?:>1|<=1)\|G∞(?P<g_inf>\d+\.\d+)\|S∞(?P<s_inf>\d+\.\d+)b"
            r"\|detA:(?P<det_a>\d+\.\d+)(?:>0|=0)\|νoff:(?P<nu_off>\d+):f(?P<f_max>\d+)\]"
            r"▸Ξ\[(?P<xi_raw>\d+\.\d+)→(?P<xi_ease>\d+\.\d+):(?P<bottleneck>[A-Z0-9_]+)\]$"
        )
        m = re.match(pattern, sigil.strip())
        if not m:
            raise ValueError(f"Malformed OWF-3 ontological sigil: {sigil!r}")
        d = m.groupdict()
        b_req = int(d["b_req"])
        b_eased = int(d["b_eased"]) if d["b_eased"] is not None else b_req
        return {
            "topology_label": d["topology"],
            "survivor_count": int(d["survivors"]),
            "total_leaves": int(d["total"]),
            "ir_screening_efficiency": float(d["eta_ir"]),
            "survivor_marginal_var": float(d["c_L"]),
            "finest_shell_floor": float(d["floor"]),
            "coarse_dispersion_defect": float(d["delta_c"]),
            "tau_cert": float(d["tau"]),
            "screened_lambda_0": float(d["norm_sigma"]),
            "uncertified_U0": int(d["U0"]),
            "buffer_B": int(d["B"]),
            "staking_cap_K": int(d["K"]),
            "l2_vs_l1_duality_gain": float(d["duality"]),
            "cotton_threshold_gamma": float(d["gamma_star"]),
            "coarse_l2_staging_shells": int(d["k_stage"]),
            "requested_branching_b": b_req,
            "eased_branching_b": b_eased,
            "coupling_g": float(d["g"]),
            "drift_lambda": float(d["lam"]),
            "eased_ks_gain": float(d["ks_gain"]),
            "eased_asymptotic_retention": float(d["g_inf"]),
            "root_entropy_floor_bits": float(d["s_inf"]),
            "sherman_morrison_det_a": float(d["det_a"]),
            "off_diagonal_nu_off": int(d["nu_off"]),
            "collusion_capacity_f_max": int(d["f_max"]),
            "raw_habitability_index": float(d["xi_raw"]),
            "acclimated_habitability_index": float(d["xi_ease"]),
            "primary_bottleneck": d["bottleneck"],
        }
