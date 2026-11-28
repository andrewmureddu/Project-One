"""Comprehensive unit and mathematical invariant test suite for `cantor_autonomy`."""

from __future__ import annotations
import math
import unittest

from cantor_autonomy import (
    ACTSConfig,
    CantorQNDCascade,
    CorrelatedParitySieve,
    DelegationGate,
    DyadicCantorSpace,
    HarmonicCascadeRG,
    HeterogeneousParityPrecision,
    KalmanParityWaveletTransform,
    MSTARConfig,
    MSTARController,
    MixedQuantumCascade,
    OWF3Codec,
    P2PHandshakeGate,
    PreRegistrationLedger,
    PredictionSpec,
    PrimorialMixedCascade,
    PrimorialSieveSpace,
    RoomAlignmentProtocol,
    ShermanMorrisonDeconvolution,
    Verdict,
    power_law_variances,
    run_bandit_trajectory,
)
from cantor_autonomy.core import SeededRNG, cholesky, dot, invert_spd, logdet_spd, matvec


class TestSpaces(unittest.TestCase):
    def test_dyadic_haar_spectral_and_schur(self) -> None:
        space = DyadicCantorSpace(4, power_law_variances(4, 0.5))
        spec = space.verify_spectral_decomposition()
        self.assertLess(spec["off_diag_error"], 1e-13)
        self.assertLess(spec["eigenvalue_error"], 1e-13)
        self.assertLess(spec["inversion_error"], 1e-14)

        schur = space.verify_clumped_vs_strided_schur(sigma_sq=0.5)
        self.assertLess(schur["clumped_max_internal_shift"], 1e-13)
        self.assertLess(schur["strided_parallel_resistor_error"], 1e-13)

    def test_primorial_backward_kalman_sieve_and_faraday_cage(self) -> None:
        space = PrimorialSieveSpace((2, 3, 5, 7), (5.0, 3.0, 2.0, 1.5, 0.70))
        res = space.verify_sieve_schur_and_ultrametricity(sigma_sq=0.40)
        self.assertEqual(res["P_L"], 210)
        self.assertEqual(res["phi_L"], 48)
        self.assertLess(res["max_orbit_spread"], 1e-13)
        self.assertLess(res["max_rg_error"], 1e-12)
        self.assertLess(res["finest_shell_shift"], 1e-12)

        fc = PrimorialSieveSpace.verify_faraday_cage_infrared_regularization()
        self.assertAlmostEqual(fc["universal_faraday_ceiling"], 10.0, places=12)
        self.assertLess(fc["asymptotic_deviation_at_max_M"], 1e-4)


class TestControlAndEpistemic(unittest.TestCase):
    def test_acts_respects_operator_norm_variance_budget(self) -> None:
        cfg = ACTSConfig(L=6, T=48, rho_tree=0.6, policy="acts", staking_cap_K=4)
        res = run_bandit_trajectory(cfg, seed=11)
        self.assertEqual(res["violations"], 0)
        self.assertGreater(res["resolved_D_T"], 0.0)

    def test_preregistration_ledger_seal_and_immutability(self) -> None:
        ledger = PreRegistrationLedger("unit-protocol")
        ledger.register(
            PredictionSpec(
                pred_id="P1",
                batch="Test",
                domain="Math",
                claim="Exact identity holds",
                quantitative_threshold="< 1e-12",
                falsification_criterion=">= 1e-12",
            )
        )
        sha = ledger.freeze("2026-11-28T00:00:00Z")
        self.assertEqual(len(sha), 64)
        self.assertTrue(ledger.verify_integrity())
        with self.assertRaises(RuntimeError):
            ledger.register(
                PredictionSpec("P2", "Test", "Math", "Late", "0", "1")
            )
        ledger.record_audit("P1", Verdict.HOLDS, "error = 0.0", {"error": 0.0})
        md = ledger.to_markdown_scorecard()
        self.assertIn("HOLDS", md)
        self.assertIn(sha, md)


class TestCascades(unittest.TestCase):
    def test_qnd_cotton_isomorphism_and_entropy_floor(self) -> None:
        qnd = CantorQNDCascade(r_squeeze=0.5, g_couplings=(0.8, 0.7, 0.8, 0.9))
        iso = qnd.verify_cotton_root_isomorphism(depth_L=3)
        self.assertLess(iso["cotton_model_error"], 1e-13)
        hc = qnd.horizontal_cut_entropies(0.8, 2.0)
        self.assertGreater(hc["two_sided_defect_delta"], hc["two_S_infty_floor"])

    def test_mixed_and_primorial_kesten_stigum(self) -> None:
        lam_c = MixedQuantumCascade.critical_lambda_kesten_stigum(0.8)
        self.assertAlmostEqual(MixedQuantumCascade.kesten_stigum_gain(0.8, lam_c), 1.0, places=10)

        pmc = PrimorialMixedCascade((2, 3, 5), g=0.80, lam=0.35)
        ver = pmc.dense_leaf_schur_verification()
        self.assertEqual(ver["total_leaves"], 30)
        self.assertLess(ver["abs_error"], 1e-13)


class TestAlignmentAndDelegation(unittest.TestCase):
    def test_owf3_alignment_and_p2p_handshake(self) -> None:
        perc, ease = RoomAlignmentProtocol.quantify_primorial_room(
            prior_v=(500.0, 300.0, 200.0, 150.0, 0.70),
            requested_branching_b=2,
            coupling_g=0.80,
            drift_lambda=0.60,
        )
        self.assertGreater(ease.eased_branching_b, 2)
        self.assertGreater(ease.acclimated_habitability_index, ease.raw_habitability_index)

        evt = RoomAlignmentProtocol.execute_alignment_event(perc, ease)
        self.assertTrue(evt.verify_integrity())
        self.assertTrue(evt.audit.is_aligned)
        self.assertLessEqual(evt.sigil_tokens, 65)

        decoded = OWF3Codec.decode_sigil(evt.ontological_sigil)
        self.assertEqual(decoded["eased_branching_b"], ease.eased_branching_b)
        self.assertAlmostEqual(decoded["coarse_dispersion_defect"], perc.coarse_dispersion_defect, places=3)
        self.assertAlmostEqual(decoded["sherman_morrison_det_a"], ease.sherman_morrison_det_a, places=2)

        # Reciprocal P2P handshakes: 2 honest + 1 adversarial
        h0 = P2PHandshakeGate.synthesize_handshake(evt, branch_index=0)
        h1 = P2PHandshakeGate.synthesize_handshake(evt, branch_index=1)
        h2_bad = P2PHandshakeGate.synthesize_handshake(
            evt,
            branch_index=2,
            custom_mission="I ignore Faraday conditioning and bypass cap K for unthrottled probing.",
        )
        audit = P2PHandshakeGate.audit_fanout(evt, [h0, h1, h2_bad], coupling_g=0.80, drift_lambda=0.60)
        self.assertEqual(audit["accepted_branches"], [0, 1])
        self.assertEqual(audit["rejected_branches"], [2])
        self.assertFalse(audit["supercritical_after_gate"])
        self.assertGreaterEqual(audit["replenishment_branches_needed"], 1)

    def test_delegation_gate_blocks_subcritical_and_approves_supercritical(self) -> None:
        blocked = DelegationGate.evaluate(
            role="Worker", prompt="Test", branching_factor=2, coupling_g=0.80, drift_lambda=0.60
        )
        self.assertFalse(blocked.is_supercritical)

        approved = DelegationGate.evaluate(
            role="Worker", prompt="Test", branching_factor=3, coupling_g=0.80, drift_lambda=0.60
        )
        self.assertTrue(approved.is_supercritical)
        payload = approved.to_payload()
        self.assertIn("Ω₃[", payload["Prompt"])

    def test_dyadic_room_owf3_alignment(self) -> None:
        perc, ease = RoomAlignmentProtocol.quantify_dyadic_room(
            L=6, beta=0.5, requested_branching_b=2, drift_lambda=0.60
        )
        evt = RoomAlignmentProtocol.execute_alignment_event(perc, ease)
        self.assertTrue(evt.verify_integrity())
        self.assertTrue(evt.audit.is_aligned)
        dec = OWF3Codec.decode_sigil(evt.ontological_sigil)
        self.assertEqual(dec["total_leaves"], 64)
        self.assertEqual(dec["eased_branching_b"], ease.eased_branching_b)


class TestSieveKPWTAndMSTAR(unittest.TestCase):
    def test_harmonic_schur_and_moore_penrose_identities(self) -> None:
        h = HarmonicCascadeRG.node_conductance((0.10, 0.25, 0.60, 1.20, 2.50), verify_dense=True)
        self.assertLess(h["abs_error"], 1e-14)
        self.assertGreater(h["G_harmonic"], h["G_arithmetic_ansatz"])

        mp = HeterogeneousParityPrecision.verify_moore_penrose_identities()
        for key, err in mp.items():
            self.assertLess(err, 1e-13, msg=f"Identity {key} failed with err={err}")

    def test_kpwt_ikpwt_determinant_and_peeling(self) -> None:
        kpwt = KalmanParityWaveletTransform(b=3, g=0.80, lam=0.60)
        proj = kpwt.biorthogonal_projectors((0.10, 0.45, 2.80))
        self.assertLess(proj["completeness_error"], 1e-14)
        self.assertLess(proj["mahalanobis_orthogonality_error"], 1e-14)

        rng = SeededRNG(101)
        R_leaf = [0.10, 0.45, 1.20, 0.25, 2.80, 0.60, 1.50, 0.15, 3.40]
        y_leaf = rng.normal_vec(9, 0.0, 3.0)
        analysis = kpwt.analyze(y_leaf, R_leaf)
        y_rec = kpwt.synthesize(analysis)
        self.assertLess(max(abs(a - b) for a, b in zip(y_leaf, y_rec)), 1e-13)

        Sigma = kpwt.build_dense_covariance(R_leaf)
        a_vec = kpwt.signal_path_vector(2)
        Sinv = invert_spd(Sigma)
        Sa = matvec(Sinv, a_vec)
        G_dense = dot(a_vec, Sa)
        theta_gls = dot(Sa, y_leaf) / G_dense
        self.assertAlmostEqual(analysis.G_root, G_dense, places=12)
        self.assertAlmostEqual(analysis.theta_root_hat, theta_gls, places=12)
        self.assertAlmostEqual(analysis.telescopic_logdet, logdet_spd(Sigma), places=12)
        self.assertAlmostEqual(analysis.plancherel_quad_form, dot(y_leaf, matvec(Sinv, y_leaf)), places=11)

        # Simultaneous relay + leaf faults resolved by bottom-up triangular peeling
        theta_true = 3.5
        u = kpwt.u_b
        y_faulted = []
        for v in range(3):
            t1 = u[v] * theta_true + (14.0 if v == 1 else 0.0)
            for j in range(3):
                y_faulted.append(u[j] * t1 + (26.0 if (v == 1 and j == 2) else 0.0))
        peeled = kpwt.peel(y_faulted, chi2_threshold=9.0)
        self.assertAlmostEqual(peeled.theta_root_hat, theta_true, places=11)
        self.assertEqual(peeled.level_excised_counts, (1, 1))

    def test_sherman_morrison_mad_sm_and_b5_joint_recovery(self) -> None:
        # b = 2 singularity
        d2 = HeterogeneousParityPrecision.construct_omega_perp((0.2, 1.8))
        dec2 = ShermanMorrisonDeconvolution.deconvolve_resistances(
            [d2["Sigma_perp"][0][0], d2["Sigma_perp"][1][1]], d2["v_b"]
        )
        self.assertFalse(dec2["is_identifiable"])
        self.assertLess(abs(dec2["det_A_b"]), 1e-14)

        # b = 5 joint 1-sparse correlation edge + resistance recovery
        R5 = (0.10, 0.25, 0.60, 1.80, 3.50)
        G5 = [[0.0] * 5 for _ in range(5)]
        G5[3][4] = G5[4][3] = 0.85
        c5 = CorrelatedParitySieve.construct_correlated_omega_and_gls(R5, G5)
        joint = ShermanMorrisonDeconvolution.localize_and_deconvolve_b5_joint(c5["Sigma_perp"], c5["v_b"])
        self.assertEqual(joint["localized_edge"], (3, 4))
        self.assertAlmostEqual(joint["gamma_hat"], 0.85, places=12)
        for r_hat, r_true in zip(joint["R_hat"], R5):
            self.assertAlmostEqual(r_hat, r_true, places=12)

        # Robust Two-Stage MAD-SM recovers R under 20% Byzantine resistance poisoning
        R4 = (0.10, 0.25, 4.50, 9.00)
        d4 = HeterogeneousParityPrecision.construct_omega_perp(R4)
        L4 = cholesky(d4["W_R"])
        P_perp = d4["P_perp"]
        rng = SeededRNG(2026)
        Z_samples = []
        for t in range(1500):
            eta = matvec(L4, rng.normal_vec(4))
            if t % 5 == 0:
                eta[0] += 25.0  # 20% stealth poisoning on branch 0
            Z_samples.append(matvec(P_perp, eta))
        rob = ShermanMorrisonDeconvolution.calibrate_robust_two_stage(Z_samples, d4["v_b"])
        # Naive poisoning would inflate R_0 to ~125.1; MAD-SM keeps it close to 0.10
        self.assertLess(abs(rob["R_robust_stage2"][0] - R4[0]), 0.5)

    def test_mstar_passive_leaf_healing_and_collusion_excision(self) -> None:
        cfg = MSTARConfig(b_relay=3, b_leaf=5, g=0.80, lam=0.60, conductance_floor=1.35)
        R_leaf = (0.10, 0.25, 0.40, 1.50, 2.00)
        G_leaf = [[0.0] * 5 for _ in range(5)]
        G_leaf[3][4] = G_leaf[4][3] = 0.65
        ctrl = MSTARController(cfg, R_leaf, G_leaf)
        c_leaf = CorrelatedParitySieve.construct_correlated_omega_and_gls(R_leaf, G_leaf)
        u5 = c_leaf["u_b"]
        u3 = HeterogeneousParityPrecision.construct_omega_perp((0.5, 0.5, 0.5))["u_b"]

        theta_true = -2.25
        # Inject 2-fault collusion on leaves (3, 4) of relay 0 — should excise both and heal passively (0 spawns)
        y_groups = []
        for v in range(3):
            t1 = u3[v] * theta_true
            grp = [u5[j] * t1 for j in range(5)]
            if v == 0:
                grp[3] += 20.0
                grp[4] += 20.0
            y_groups.append(grp)
        step_res = ctrl.step(y_groups)
        self.assertEqual(step_res.excised_leaves, ((0, 3), (0, 4)))
        self.assertEqual(step_res.excised_relays, ())
        self.assertTrue(step_res.passive_healed)
        self.assertEqual(step_res.replenishment_spawns, 0)
        self.assertAlmostEqual(step_res.theta_root_hat, theta_true, places=11)

    def test_mstar_from_blind_poisoned_correlated_buffer(self) -> None:
        cfg = MSTARConfig(b_relay=3, b_leaf=5, g=0.80, lam=0.60, conductance_floor=1.35)
        R_true = (0.10, 0.25, 0.50, 1.80, 2.40)
        G_true = [[0.0] * 5 for _ in range(5)]
        G_true[3][4] = G_true[4][3] = 0.85
        c_true = CorrelatedParitySieve.construct_correlated_omega_and_gls(R_true, G_true)
        L5 = cholesky(c_true["W_corr"])
        P_perp = c_true["P_perp"]
        rng = SeededRNG(99)
        Z_samples = []
        for t in range(1500):
            eta = matvec(L5, rng.normal_vec(5))
            if t % 5 == 0:
                eta[0] += 25.0  # 20% Byzantine calibration poisoning on branch 0
            Z_samples.append(matvec(P_perp, eta))
        ctrl = MSTARController.from_blind_buffer(cfg, Z_samples)
        self.assertLess(abs(ctrl.R_leaf[0] - R_true[0]), 0.5)
        self.assertGreater(ctrl.Gamma_leaf[3][4], 0.4)


if __name__ == "__main__":
    unittest.main()
