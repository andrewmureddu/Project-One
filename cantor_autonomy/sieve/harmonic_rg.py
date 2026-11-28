"""Master Harmonic-Mean Symplectic Schur Renormalization for heterogeneous multi-depth cascades.

For any b-branch non-commuting node with downstream branch resistances R = (R_0, ..., R_{b-1}):
    H(R) = sum_{j=0}^{b-1} v_{b,j}^2 / (1 + R_j),
    G_b(R) = s^2 H(R) / (1 - kappa H(R)),
where v_b = [c, 1, ..., 1]^T, u_b = s * v_b, and kappa = (1 - c^4) / ||v_b||_2^2.
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Sequence
from ..cascades.symplectic import MixedQuantumCascade
from ..core.linalg import Matrix, Vector, schur_complement, zeros


def branch_geometry(b: int, g: float = 0.80, lam: float = 0.60, R: float = 0.0) -> Dict[str, Any]:
    """Construct canonical b-branch vectors (v_b, u_b), W_b + R I_b, and projectors (P_v, P_perp)."""
    if b < 2:
        raise ValueError(f"Branching factor b must be >= 2, got {b}")
    c, s = MixedQuantumCascade.step_trig(g, lam)
    v_b: Vector = [c] + [1.0] * (b - 1)
    u_b: Vector = [s * x for x in v_b]
    norm_sq = c * c + float(b - 1)
    kappa = (1.0 - (c ** 4)) / norm_sq

    P_v: Matrix = zeros(b, b)
    P_perp: Matrix = zeros(b, b)
    W_R: Matrix = zeros(b, b)
    for i in range(b):
        for j in range(b):
            pv_ij = (v_b[i] * v_b[j]) / norm_sq
            P_v[i][j] = pv_ij
            P_perp[i][j] = (1.0 if i == j else 0.0) - pv_ij
            W_R[i][j] = ((1.0 + R) if i == j else 0.0) - kappa * v_b[i] * v_b[j]

    return {
        "b": b,
        "c": c,
        "s": s,
        "v_b": v_b,
        "u_b": u_b,
        "norm_sq": norm_sq,
        "kappa": kappa,
        "P_v": P_v,
        "P_perp": P_perp,
        "W_R": W_R,
    }


class HarmonicCascadeRG:
    """Exact Harmonic-Mean Symplectic Schur Renormalization across heterogeneous resistances."""

    @staticmethod
    def harmonic_functional(v_b: Sequence[float], R_vec: Sequence[float]) -> float:
        """Compute H(R) = sum_j v_{b,j}^2 / (1 + R_j), where R_j = inf contributes 0."""
        total = 0.0
        for v_j, r_j in zip(v_b, R_vec):
            if not math.isinf(r_j):
                total += (v_j * v_j) / (1.0 + r_j)
        return total

    @classmethod
    def node_conductance(
        cls,
        R_vec: Sequence[float],
        g: float = 0.80,
        lam: float = 0.60,
        verify_dense: bool = False,
    ) -> Dict[str, Any]:
        """Compute exact heterogeneous Schur conductance G_b(R) = s^2 H(R) / (1 - kappa H(R))."""
        b = len(R_vec)
        geom = branch_geometry(b=b, g=g, lam=lam, R=0.0)
        c, s = geom["c"], geom["s"]
        v_b, u_b = geom["v_b"], geom["u_b"]
        norm_sq, kappa = geom["norm_sq"], geom["kappa"]

        H_R = cls.harmonic_functional(v_b, R_vec)
        g_harmonic = 0.0 if H_R <= 1e-15 else (s * s * H_R) / (1.0 - kappa * H_R)

        out: Dict[str, Any] = {
            "b": b,
            "R_vec": list(R_vec),
            "H_R": H_R,
            "G_harmonic": g_harmonic,
            "R_parent": float("inf") if g_harmonic <= 1e-15 else 1.0 / g_harmonic,
        }

        if verify_dense:
            finite_idx = [j for j, r_j in enumerate(R_vec) if not math.isinf(r_j)]
            if not finite_idx:
                g_dense = 0.0
            else:
                m = len(finite_idx)
                W_sub = zeros(m, m)
                u_sub = [u_b[j] for j in finite_idx]
                for a_idx, i in enumerate(finite_idx):
                    for b_idx, j in enumerate(finite_idx):
                        diag_term = (1.0 + R_vec[i]) if i == j else 0.0
                        W_sub[a_idx][b_idx] = diag_term - kappa * v_b[i] * v_b[j]
                schur_1x1 = schur_complement([[1.0]], [u_sub], W_sub, noise_variance=0.0)
                g_dense = 1.0 - schur_1x1[0][0]
            out["G_dense"] = g_dense
            out["abs_error"] = abs(g_harmonic - g_dense)

        if any(math.isinf(r_j) for r_j in R_vec):
            out["G_arithmetic_ansatz"] = 0.0
        else:
            r_arith = math.fsum((v_b[j] ** 2) * R_vec[j] for j in range(b)) / norm_sq
            out["G_arithmetic_ansatz"] = (s * s * norm_sq) / (r_arith + (c ** 4))

        return out

    @classmethod
    def tree_conductance(
        cls,
        leaf_resistances: Sequence[float],
        b: int,
        g: float = 0.80,
        lam: float = 0.60,
    ) -> float:
        """Recursively compute root conductance G_root of a b-regular tree from leaf resistances."""
        curr = [float(r) for r in leaf_resistances]
        while len(curr) > 1:
            if len(curr) % b != 0:
                raise ValueError(f"Level size {len(curr)} is not divisible by branching factor b={b}")
            nxt: List[float] = []
            for start in range(0, len(curr), b):
                res = cls.node_conductance(curr[start : start + b], g=g, lam=lam)
                nxt.append(res["R_parent"])
            curr = nxt
        return 0.0 if math.isinf(curr[0]) else 1.0 / curr[0]
