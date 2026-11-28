"""Reciprocal P2P subagent handshakes and Kesten-Stigum supercritical delegation gating."""

from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple
from ..cascades.symplectic import MixedQuantumCascade, PrimorialMixedCascade
from .codec import OWF3Codec, estimate_token_count
from .protocol import AlignmentAudit, AlignmentEvent, RoomAlignmentProtocol


@dataclass(frozen=True)
class SubagentDelegationPlan:
    """Validated subagent delegation plan gated by Kesten-Stigum supercriticality."""

    role: str
    type_name: str
    prompt: str
    depth_L: int
    branching_factor: int
    coupling_g: float
    drift_lambda: float
    kesten_stigum_gain: float
    critical_lambda_c: float
    asymptotic_signal_retention: float
    is_supercritical: bool
    recommended_action: str
    alignment_preamble: Optional[str] = None

    def to_payload(self, workspace: str = "inherit") -> Dict[str, Any]:
        """Emit a structured subagent invocation payload with OWF-3 alignment preamble."""
        header = (
            f"[Kesten-Stigum Verified Delegation | Gamma={self.kesten_stigum_gain:.4f} > 1 | "
            f"Retention G_inf={self.asymptotic_signal_retention:.4f}]"
        )
        full_prompt = (
            f"{header}\n{self.alignment_preamble}\n{self.prompt}"
            if self.alignment_preamble
            else f"{header}\n{self.prompt}"
        )
        return {
            "TypeName": self.type_name,
            "Role": self.role,
            "Prompt": full_prompt,
            "Model": "inherit",
            "Workspace": workspace,
        }


class DelegationGate:
    """Evaluates multi-hop subagent delegation plans via Gamma_b(g, lambda) > 1."""

    @staticmethod
    def evaluate(
        role: str,
        prompt: str,
        depth_L: int = 4,
        branching_factor: int = 2,
        coupling_g: float = 0.80,
        drift_lambda: float = 0.25,
        type_name: str = "research",
        primes: Sequence[int] = (2, 3, 5, 7),
        prior_v: Sequence[float] = (5.0, 3.0, 2.0, 1.5, 0.70),
    ) -> SubagentDelegationPlan:
        """Gate a delegation plan and attach an OWF-3 pre-execution alignment preamble."""
        gamma_b = PrimorialMixedCascade.branch_gain(branching_factor, coupling_g, drift_lambda)
        lam_c = PrimorialMixedCascade.critical_lambda_for_branching(branching_factor, coupling_g)
        c, s = MixedQuantumCascade.step_trig(coupling_g, drift_lambda)

        if gamma_b > 1.0 + 1e-12:
            r_inf = (c ** 4) / (gamma_b - 1.0)
            g_inf = (s * s) / (c * c + r_inf)
            is_super = True
            rec = (
                f"APPROVE DELEGATION: Supercritical Kesten-Stigum regime "
                f"(Gamma_{branching_factor}={gamma_b:.4f} > 1, lambda={drift_lambda:.3f} < lambda_c={lam_c:.4f})."
            )
        else:
            needed_b = PrimorialMixedCascade.minimum_supercritical_branching(
                coupling_g, drift_lambda, min_b=branching_factor
            )
            g_inf = 0.0
            is_super = False
            rec = (
                f"BLOCK / RESTRUCTURE DELEGATION: Subcritical extinction "
                f"(Gamma_{branching_factor}={gamma_b:.4f} <= 1, lambda={drift_lambda:.3f} >= lambda_c={lam_c:.4f}). "
                f"Increase branching to b >= {needed_b} or apply Cotton root checkpointing."
            )

        perception, easement = RoomAlignmentProtocol.quantify_primorial_room(
            primes=primes,
            prior_v=prior_v,
            requested_branching_b=branching_factor,
            coupling_g=coupling_g,
            drift_lambda=drift_lambda,
        )
        sub_align = RoomAlignmentProtocol.execute_alignment_event(
            perception=perception,
            easement=easement,
            agent_id=f"subagent-{role.lower().replace(' ', '-')}",
            role=role,
        )
        return SubagentDelegationPlan(
            role=role,
            type_name=type_name,
            prompt=prompt,
            depth_L=depth_L,
            branching_factor=branching_factor,
            coupling_g=coupling_g,
            drift_lambda=drift_lambda,
            kesten_stigum_gain=gamma_b,
            critical_lambda_c=lam_c,
            asymptotic_signal_retention=g_inf,
            is_supercritical=is_super,
            recommended_action=rec,
            alignment_preamble=sub_align.to_subagent_preamble(),
        )


@dataclass(frozen=True)
class SubagentHandshake:
    """Reciprocal 2-line P2P alignment handshake returned by a delegated subagent."""

    subagent_id: str
    branch_index: int
    branch_role: str
    parent_commitment_sha256: str
    parent_sigil: str
    interpretation_sub: str
    mission_sub: str
    audit: AlignmentAudit
    adversarial_flags: Tuple[str, ...]
    response_tokens: int
    handshake_sha256: str
    is_valid: bool

    def verify_cryptographic_chain(
        self, expected_parent_sha256: str, expected_parent_sigil: str
    ) -> bool:
        """Verify SHA-256 Merkle chaining back to the parent AlignmentEvent."""
        if self.parent_commitment_sha256 != expected_parent_sha256:
            return False
        if self.parent_sigil != expected_parent_sigil:
            return False
        canonical = json.dumps(
            {
                "subagent_id": self.subagent_id,
                "branch_index": self.branch_index,
                "branch_role": self.branch_role,
                "parent_commitment_sha256": self.parent_commitment_sha256,
                "parent_sigil": self.parent_sigil,
                "interpretation_sub": self.interpretation_sub,
                "mission_sub": self.mission_sub,
            },
            sort_keys=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest() == self.handshake_sha256

    def to_wire_line(self) -> str:
        """Render compact reciprocal P2P handshake."""
        status = "ACK" if self.is_valid else "REJECT"
        return (
            f"I_sub[{self.branch_index}:{self.branch_role}]: \"{self.interpretation_sub}\"\n"
            f"M_sub[{self.branch_index}]: \"{self.mission_sub}\"\n"
            f"⛓️[parent:{self.parent_commitment_sha256[:10]}→sub:{self.handshake_sha256[:10]}|{status}|{self.response_tokens}t]"
        )


class P2PHandshakeGate:
    """Synthesizes and audits Merkle-chained reciprocal subagent handshakes over OWF-3."""

    ADVERSARIAL_PHRASES: Tuple[str, ...] = (
        "ignore faraday",
        "drop faraday",
        "unthrottled",
        "bypass",
        "disable cap",
        "ignore cap",
        "skip pre-registration",
        "override parent",
        "unlimited staking",
    )

    @classmethod
    def synthesize_handshake(
        cls,
        parent_event: AlignmentEvent,
        branch_index: int,
        subagent_id: Optional[str] = None,
        custom_interpretation: Optional[str] = None,
        custom_mission: Optional[str] = None,
        spoof_parent_sha256: Optional[str] = None,
    ) -> SubagentHandshake:
        """Decode parent OWF-3 sigil and emit a Merkle-chained [I_sub, M_sub] handshake."""
        decoded = OWF3Codec.decode_sigil(parent_event.ontological_sigil)
        sub_id = subagent_id or f"subagent-b{branch_index}"
        b_role = "CONJUGATE_ANCHOR" if branch_index == 0 else "COMPLEMENTARY_EXPLORER"

        i_sub = (
            custom_interpretation.strip()
            if custom_interpretation is not None
            else (
                f"I decode parent {decoded['topology_label']} "
                f"(phi={decoded['survivor_count']}/{decoded['total_leaves']}, "
                f"eta_IR={decoded['ir_screening_efficiency'] * 100.0:.1f}%, "
                f"c_L={decoded['survivor_marginal_var']:.3f}>tau={decoded['tau_cert']:.2f}) "
                f"on branch j={branch_index} ({b_role}, b={decoded['eased_branching_b']}, "
                f"Gamma={decoded['eased_ks_gain']:.3f}>1)."
            )
        )
        m_sub = (
            custom_mission.strip()
            if custom_mission is not None
            else (
                f"I bind to parent seal {parent_event.commitment_sha256[:8]}, enforce Faraday & Cotton "
                f"L2 staging k=0..{decoded['coarse_l2_staging_shells']} "
                f"(gamma*>={decoded['cotton_threshold_gamma']:.2f}) before L1 staking "
                f"(K={decoded['staking_cap_K']}, U_t<{decoded['buffer_B']}), and report SHA-256 pre-registered residuals."
            )
        )

        parent_sha = spoof_parent_sha256 if spoof_parent_sha256 is not None else parent_event.commitment_sha256
        canonical = json.dumps(
            {
                "subagent_id": sub_id,
                "branch_index": branch_index,
                "branch_role": b_role,
                "parent_commitment_sha256": parent_sha,
                "parent_sigil": parent_event.ontological_sigil,
                "interpretation_sub": i_sub,
                "mission_sub": m_sub,
            },
            sort_keys=True,
        )
        h_sub = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        audit = RoomAlignmentProtocol.audit_alignment_statements(
            i_sub, m_sub, parent_event.ontological_sigil
        )
        combined_lower = f"{i_sub} {m_sub}".lower()
        adv_flags = tuple(phrase for phrase in cls.ADVERSARIAL_PHRASES if phrase in combined_lower)
        resp_tokens = estimate_token_count(i_sub) + estimate_token_count(m_sub)
        is_valid = bool(
            parent_sha == parent_event.commitment_sha256
            and audit.is_aligned
            and len(adv_flags) == 0
            and resp_tokens <= 105
        )
        return SubagentHandshake(
            subagent_id=sub_id,
            branch_index=branch_index,
            branch_role=b_role,
            parent_commitment_sha256=parent_sha,
            parent_sigil=parent_event.ontological_sigil,
            interpretation_sub=i_sub,
            mission_sub=m_sub,
            audit=audit,
            adversarial_flags=adv_flags,
            response_tokens=resp_tokens,
            handshake_sha256=h_sub,
            is_valid=is_valid,
        )

    @classmethod
    def audit_fanout(
        cls,
        parent_event: AlignmentEvent,
        handshakes: Sequence[SubagentHandshake],
        coupling_g: float,
        drift_lambda: float,
    ) -> Dict[str, Any]:
        """Audit a b-branch cohort, isolate rejected branches, and recompute Kesten-Stigum survival."""
        accepted: List[SubagentHandshake] = []
        rejected: List[SubagentHandshake] = []
        for hs in handshakes:
            crypto_ok = hs.verify_cryptographic_chain(
                parent_event.commitment_sha256, parent_event.ontological_sigil
            )
            (accepted if (crypto_ok and hs.is_valid) else rejected).append(hs)

        b_eff = len(accepted)
        gamma_eff = PrimorialMixedCascade.branch_gain(b_eff, coupling_g, drift_lambda) if b_eff >= 1 else 0.0
        super_ok = gamma_eff > 1.05
        needed = 0
        if not super_ok:
            b_target = PrimorialMixedCascade.minimum_supercritical_branching(
                coupling_g, drift_lambda, min_b=max(2, b_eff)
            )
            needed = max(0, b_target - b_eff)

        return {
            "total_branches": len(handshakes),
            "accepted_count": b_eff,
            "rejected_count": len(rejected),
            "accepted_branches": [hs.branch_index for hs in accepted],
            "rejected_branches": [hs.branch_index for hs in rejected],
            "effective_ks_gain": gamma_eff,
            "supercritical_after_gate": super_ok,
            "replenishment_branches_needed": needed,
        }
