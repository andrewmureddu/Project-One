"""Command-Line Interface for `cantor_autonomy`.

Examples:
  python3 -m cantor_autonomy.cli align --blowup 100.0 --branching 2 --drift 0.60
  python3 -m cantor_autonomy.cli align --compact
  python3 -m cantor_autonomy.cli delegate --role "Verifier" --prompt "Audit shell" --branching 3 --drift 0.60
  python3 -m cantor_autonomy.cli sieve --b 3 --depth 2 --fault-leaf 4 --fault-relay 1
  python3 -m cantor_autonomy.cli selftest
"""

from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import math
import sys
from typing import Any, Dict, Sequence
from .alignment import DelegationGate, OWF3Codec, RoomAlignmentProtocol
from .cascades import PrimorialMixedCascade
from .core.linalg import dot, invert_spd, logdet_spd, matvec
from .core.rng import SeededRNG
from .sieve import (
    CorrelatedParitySieve,
    HarmonicCascadeRG,
    HeterogeneousParityPrecision,
    KalmanParityWaveletTransform,
    ShermanMorrisonDeconvolution,
)
from .spaces import DyadicCantorSpace, PrimorialSieveSpace, power_law_variances


def _run_selftest() -> Dict[str, Any]:
    """Run fast exact mathematical invariant self-checks across all subsystems."""
    checks: Dict[str, Dict[str, Any]] = {}

    # 1. Dyadic Haar diagonalization
    dyadic = DyadicCantorSpace(4, power_law_variances(4, 0.5))
    d_spec = dyadic.verify_spectral_decomposition()
    checks["dyadic_haar_spectral"] = {
        "pass": max(d_spec.values()) < 1e-13,
        "max_error": max(d_spec.values()),
    }

    # 2. Primorial O(L) Backward Kalman Sieve RG
    sieve = PrimorialSieveSpace((2, 3, 5, 7), (5.0, 3.0, 2.0, 1.5, 0.7))
    p_res = sieve.verify_sieve_schur_and_ultrametricity(sigma_sq=0.4)
    checks["primorial_kalman_sieve_rg"] = {
        "pass": p_res["max_rg_error"] < 1e-12 and p_res["finest_shell_shift"] < 1e-12,
        "max_rg_error": p_res["max_rg_error"],
        "finest_shell_shift": p_res["finest_shell_shift"],
    }

    # 3. Generalized b-branch Kesten-Stigum RG vs dense Schur
    pmc = PrimorialMixedCascade((2, 3, 5), g=0.80, lam=0.35)
    pmc_res = pmc.dense_leaf_schur_verification()
    checks["primorial_kesten_stigum_rg"] = {
        "pass": pmc_res["abs_error"] < 1e-13,
        "abs_error": pmc_res["abs_error"],
    }

    # 4. Master Harmonic-Mean Symplectic Schur Law
    h_res = HarmonicCascadeRG.node_conductance((0.10, 0.25, 0.60, 1.20, 2.50), verify_dense=True)
    checks["harmonic_schur_law"] = {
        "pass": h_res["abs_error"] < 1e-14,
        "abs_error": h_res["abs_error"],
    }

    # 5. Moore-Penrose Parity Precision Matrix
    mp = HeterogeneousParityPrecision.verify_moore_penrose_identities()
    checks["moore_penrose_parity_precision"] = {
        "pass": max(mp.values()) < 1e-13,
        "max_error": max(mp.values()),
    }

    # 6. Depth-3 KPWT / IKPWT + Telescopic Determinant + Exact Log-Likelihood
    kpwt = KalmanParityWaveletTransform(b=3, g=0.80, lam=0.60)
    rng = SeededRNG(42)
    R_leaf = [0.08 + 2.4 * ((3 * (i // 3) + (i % 3)) % 5) / 4.0 for i in range(27)]
    y_leaf = rng.normal_vec(27, 0.0, 3.0)
    analysis = kpwt.analyze(y_leaf, R_leaf)
    y_rec = kpwt.synthesize(analysis)
    Sigma_27 = kpwt.build_dense_covariance(R_leaf)
    logdet_dense = logdet_spd(Sigma_27)
    quad_dense = dot(y_leaf, matvec(invert_spd(Sigma_27), y_leaf))
    ll_dense = -0.5 * (27 * math.log(2.0 * math.pi) + logdet_dense + quad_dense)
    kpwt_err = max(
        max(abs(a - b) for a, b in zip(y_leaf, y_rec)),
        abs(logdet_dense - analysis.telescopic_logdet),
        abs(ll_dense - analysis.gaussian_log_likelihood),
    )
    checks["kpwt_ikpwt_depth3_telescopic"] = {
        "pass": kpwt_err < 1e-11,
        "max_error": kpwt_err,
    }

    # 7. Sherman-Morrison Deconvolution + b=5 Joint Edge & Resistance Recovery
    R5 = (0.10, 0.25, 0.60, 1.80, 3.50)
    G5 = [[0.0] * 5 for _ in range(5)]
    G5[3][4] = G5[4][3] = 0.85
    c5 = CorrelatedParitySieve.construct_correlated_omega_and_gls(R5, G5)
    joint = ShermanMorrisonDeconvolution.localize_and_deconvolve_b5_joint(c5["Sigma_perp"], c5["v_b"])
    b5_err = max(
        abs(joint["gamma_hat"] - 0.85),
        max(abs(a - b) for a, b in zip(joint["R_hat"], R5)),
    )
    checks["sherman_morrison_b5_joint_recovery"] = {
        "pass": joint["localized_edge"] == (3, 4) and b5_err < 1e-12,
        "localized_edge": list(joint["localized_edge"]),
        "max_error": b5_err,
    }

    # 8. OWF-3 Roundtrip Compression & SHA-256 Integrity
    perc, ease = RoomAlignmentProtocol.quantify_primorial_room(
        prior_v=(500.0, 300.0, 200.0, 150.0, 0.70),
        requested_branching_b=2,
        drift_lambda=0.60,
    )
    evt = RoomAlignmentProtocol.execute_alignment_event(perc, ease)
    dec = OWF3Codec.decode_sigil(evt.ontological_sigil)
    checks["owf3_alignment_roundtrip"] = {
        "pass": (
            evt.verify_integrity()
            and evt.audit.is_aligned
            and dec["eased_branching_b"] == ease.eased_branching_b
            and evt.sigil_tokens <= 65
        ),
        "sigil_tokens": evt.sigil_tokens,
        "eased_branching_b": dec["eased_branching_b"],
    }

    all_passed = all(c["pass"] for c in checks.values())
    return {"all_passed": all_passed, "checks": checks}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cantor-autonomy",
        description="Ultrametric inference, OWF-3 alignment, Kesten-Stigum delegation, and KPWT Byzantine sieving.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. align
    p_aln = sub.add_parser("align", help="Run Room Orientation, Easement, and OWF-3 Alignment.")
    p_aln.add_argument("--space", choices=["primorial", "dyadic"], default="primorial")
    p_aln.add_argument("--agent-id", type=str, default="agent-0")
    p_aln.add_argument("--role", type=str, default="AutonomousResearchAgent")
    p_aln.add_argument("--blowup", type=float, default=1.0, help="Coarse variance blowup M.")
    p_aln.add_argument("--branching", type=int, default=2)
    p_aln.add_argument("--g", type=float, default=0.80)
    p_aln.add_argument("--drift", type=float, default=0.25)
    p_aln.add_argument("--compact", action="store_true", help="Print token-minimal OWF-3 block.")
    p_aln.add_argument("--json", action="store_true", help="Output structured JSON.")

    # 2. delegate
    p_del = sub.add_parser("delegate", help="Gate a subagent delegation plan via Kesten-Stigum criticality.")
    p_del.add_argument("--role", type=str, default="Autonomous Research Subagent")
    p_del.add_argument("--type-name", type=str, default="research")
    p_del.add_argument("--prompt", type=str, required=True)
    p_del.add_argument("--depth", type=int, default=4)
    p_del.add_argument("--branching", type=int, default=2)
    p_del.add_argument("--g", type=float, default=0.80)
    p_del.add_argument("--drift", type=float, default=0.25)

    # 3. sieve
    p_sv = sub.add_parser("sieve", help="Run bottom-up KPWT triangular peeling on a synthetic faulted tree.")
    p_sv.add_argument("--b", type=int, default=3, help="Branching factor (>= 3).")
    p_sv.add_argument("--depth", type=int, default=2, help="Cascade depth L (>= 1).")
    p_sv.add_argument("--theta", type=float, default=4.0, help="True root state.")
    p_sv.add_argument("--fault-leaf", type=int, default=None, help="Optional leaf index to inject +20 fault.")
    p_sv.add_argument("--fault-relay", type=int, default=None, help="Optional depth-1 relay index to inject +12 fault.")
    p_sv.add_argument("--seed", type=int, default=7)

    # 4. selftest
    sub.add_parser("selftest", help="Verify core mathematical invariants across all modules.")

    args = parser.parse_args(argv)

    if args.command == "align":
        if args.space == "primorial":
            M = float(args.blowup)
            perc, ease = RoomAlignmentProtocol.quantify_primorial_room(
                prior_v=(5.0 * M, 3.0 * M, 2.0 * M, 1.5 * M, 0.70),
                requested_branching_b=args.branching,
                coupling_g=args.g,
                drift_lambda=args.drift,
            )
        else:
            perc, ease = RoomAlignmentProtocol.quantify_dyadic_room(
                requested_branching_b=args.branching,
                coupling_g=args.g,
                drift_lambda=args.drift,
            )
        evt = RoomAlignmentProtocol.execute_alignment_event(
            perception=perc, easement=ease, agent_id=args.agent_id, role=args.role
        )
        if args.json:
            print(json.dumps(asdict(evt), indent=2))
        elif args.compact:
            print(evt.to_compact_block())
        else:
            print(evt.to_hud_card())
        return 0 if evt.audit.is_aligned and evt.verify_integrity() else 1

    if args.command == "delegate":
        plan = DelegationGate.evaluate(
            role=args.role,
            prompt=args.prompt,
            depth_L=args.depth,
            branching_factor=args.branching,
            coupling_g=args.g,
            drift_lambda=args.drift,
            type_name=args.type_name,
        )
        out = {
            "is_supercritical": plan.is_supercritical,
            "kesten_stigum_gain": plan.kesten_stigum_gain,
            "critical_lambda_c": plan.critical_lambda_c,
            "asymptotic_signal_retention": plan.asymptotic_signal_retention,
            "recommended_action": plan.recommended_action,
            "payload": plan.to_payload() if plan.is_supercritical else None,
        }
        print(json.dumps(out, indent=2))
        return 0 if plan.is_supercritical else 2

    if args.command == "sieve":
        kpwt = KalmanParityWaveletTransform(b=args.b, g=0.80, lam=0.60)
        rng = SeededRNG(args.seed)
        state = [args.theta]
        for m in range(1, args.depth + 1):
            nxt = []
            for idx_parent, val in enumerate(state):
                for j in range(args.b):
                    y_child = kpwt.u_b[j] * val + rng.normal(0.0, 0.15)
                    if m == 1 and args.fault_relay is not None and j == args.fault_relay:
                        y_child += 12.0
                    nxt.append(y_child)
            state = nxt
        if args.fault_leaf is not None and 0 <= args.fault_leaf < len(state):
            state[args.fault_leaf] += 20.0

        raw_analysis = kpwt.analyze(state)
        peeled = kpwt.peel(state, chi2_threshold=9.0)
        print(
            json.dumps(
                {
                    "true_theta": args.theta,
                    "raw_kpwt_theta": raw_analysis.theta_root_hat,
                    "peeled_theta": peeled.theta_root_hat,
                    "raw_abs_error": abs(raw_analysis.theta_root_hat - args.theta),
                    "peeled_abs_error": abs(peeled.theta_root_hat - args.theta),
                    "G_root_peeled": peeled.G_root,
                    "faults_excised": [asdict(f) for f in peeled.faults],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "selftest":
        report = _run_selftest()
        print(json.dumps(report, indent=2))
        return 0 if report["all_passed"] else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
