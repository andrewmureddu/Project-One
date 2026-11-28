"""High-precision symmetric positive-definite, Schur complement, and symplectic linear algebra.

Uses Cholesky factorizations and cyclic Jacobi rotations to achieve machine precision
(~1e-14 to 1e-16) without requiring external C/Fortran libraries.
"""

from __future__ import annotations
import math
from typing import List, Sequence, Tuple, Optional

Vector = List[float]
Matrix = List[List[float]]


def zeros(rows: int, cols: int) -> Matrix:
    return [[0.0] * cols for _ in range(rows)]


def eye(n: int, scale: float = 1.0) -> Matrix:
    mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        mat[i][i] = float(scale)
    return mat


def diag(values: Sequence[float]) -> Matrix:
    n = len(values)
    mat = [[0.0] * n for _ in range(n)]
    for i, v in enumerate(values):
        mat[i][i] = float(v)
    return mat


def copy_matrix(A: Matrix) -> Matrix:
    return [row[:] for row in A]


def transpose(A: Matrix) -> Matrix:
    if not A:
        return []
    rows, cols = len(A), len(A[0])
    return [[A[r][c] for r in range(rows)] for c in range(cols)]


def dot(u: Sequence[float], v: Sequence[float]) -> float:
    return math.fsum(a * b for a, b in zip(u, v))


def matvec(A: Matrix, x: Sequence[float]) -> Vector:
    return [math.fsum(row[j] * x[j] for j in range(len(x))) for row in A]


def matmul(A: Matrix, B: Matrix) -> Matrix:
    rows_a, cols_a = len(A), len(A[0])
    cols_b = len(B[0])
    BT = transpose(B)
    out = [[0.0] * cols_b for _ in range(rows_a)]
    for i in range(rows_a):
        row_a = A[i]
        out_row = out[i]
        for j in range(cols_b):
            col_b = BT[j]
            out_row[j] = math.fsum(row_a[k] * col_b[k] for k in range(cols_a))
    return out


def add_matrices(A: Matrix, B: Matrix, scale_b: float = 1.0) -> Matrix:
    rows, cols = len(A), len(A[0])
    return [
        [A[i][j] + scale_b * B[i][j] for j in range(cols)]
        for i in range(rows)
    ]


def trace(A: Matrix) -> float:
    return math.fsum(A[i][i] for i in range(len(A)))


def max_abs_diff(A: Matrix, B: Matrix) -> float:
    rows, cols = len(A), len(A[0])
    mx = 0.0
    for i in range(rows):
        for j in range(cols):
            d = abs(A[i][j] - B[i][j])
            if d > mx:
                mx = d
    return mx


def off_diag_max_abs(A: Matrix) -> float:
    n = len(A)
    mx = 0.0
    for i in range(n):
        for j in range(n):
            if i != j:
                val = abs(A[i][j])
                if val > mx:
                    mx = val
    return mx


def submatrix(A: Matrix, row_idx: Sequence[int], col_idx: Sequence[int]) -> Matrix:
    return [[A[r][c] for c in col_idx] for r in row_idx]


def cholesky(A: Matrix, jitter: float = 0.0) -> Matrix:
    """Compute lower-triangular Cholesky factor L such that A = L @ L^T."""
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = math.fsum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                val = A[i][i] + jitter - s
                if val <= 0.0:
                    if val > -1e-13:
                        val = 1e-16
                    else:
                        raise ValueError(f"Matrix is not positive definite at index {i}: {val}")
                L[i][j] = math.sqrt(val)
            else:
                L[i][j] = (A[i][j] - s) / L[j][j]
    return L


def cholesky_solve_vec(L: Matrix, b: Sequence[float]) -> Vector:
    """Solve (L @ L^T) x = b given lower-triangular Cholesky factor L."""
    n = len(L)
    y = [0.0] * n
    for i in range(n):
        s = math.fsum(L[i][k] * y[k] for k in range(i))
        y[i] = (b[i] - s) / L[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = math.fsum(L[k][i] * x[k] for k in range(i + 1, n))
        x[i] = (y[i] - s) / L[i][i]
    return x


def cholesky_solve(A: Matrix, B: Matrix, jitter: float = 0.0) -> Matrix:
    """Solve A @ X = B for symmetric positive-definite A and matrix B."""
    L = cholesky(A, jitter=jitter)
    BT = transpose(B)
    XT = [cholesky_solve_vec(L, col) for col in BT]
    return transpose(XT)


def invert_spd(A: Matrix, jitter: float = 0.0) -> Matrix:
    """Invert symmetric positive-definite matrix A via Cholesky factorization."""
    return cholesky_solve(A, eye(len(A)), jitter=jitter)


def logdet_spd(A: Matrix) -> float:
    """Compute natural log-determinant ln det(A) for symmetric positive-definite A."""
    L = cholesky(A)
    return 2.0 * math.fsum(math.log(L[i][i]) for i in range(len(L)))


def schur_complement(
    Sigma_UU: Matrix,
    Sigma_US: Matrix,
    Sigma_SS: Matrix,
    noise_variance: float = 0.0,
    noise_matrix: Optional[Matrix] = None,
) -> Matrix:
    """Compute posterior Schur complement:
    Sigma_{U|S} = Sigma_{UU} - Sigma_{US} (Sigma_{SS} + R)^{-1} Sigma_{SU}
    using Cholesky triangular solves for numerical stability.
    """
    n_s = len(Sigma_SS)
    if n_s == 0:
        return copy_matrix(Sigma_UU)
    cov_s = copy_matrix(Sigma_SS)
    if noise_matrix is not None:
        for i in range(n_s):
            for j in range(n_s):
                cov_s[i][j] += noise_matrix[i][j]
    elif noise_variance != 0.0:
        for i in range(n_s):
            cov_s[i][i] += noise_variance

    L = cholesky(cov_s)
    # Note: Sigma_{US} (Sigma_{SS} + R)^{-1} Sigma_{SU} = (Sigma_{US} L^{-T}) (Sigma_{US} L^{-T})^T
    # Solve L @ W_row^T = Sigma_{US}[u]^T for each u in U
    n_u = len(Sigma_UU)
    W = [[0.0] * n_s for _ in range(n_u)]
    for u in range(n_u):
        row_us = Sigma_US[u]
        w_u = W[u]
        for i in range(n_s):
            s = math.fsum(L[i][k] * w_u[k] for k in range(i))
            w_u[i] = (row_us[i] - s) / L[i][i]

    out = [[0.0] * n_u for _ in range(n_u)]
    for i in range(n_u):
        wi = W[i]
        for j in range(i, n_u):
            wj = W[j]
            corr = math.fsum(wi[k] * wj[k] for k in range(n_s))
            val = Sigma_UU[i][j] - corr
            out[i][j] = val
            out[j][i] = val
    return out


def cotton_damped_schur(
    Sigma_UU: Matrix,
    Sigma_US: Matrix,
    Sigma_SS: Matrix,
    gamma: float,
    noise_variance: float = 0.0,
) -> Matrix:
    """Cotton / James-Stein damped Schur complement (Paper I Eq. in §1 & §4.2):
    S(gamma) = (1 - gamma) Sigma_{UU} + gamma * Sigma_{U|S}.
    """
    undamped = schur_complement(Sigma_UU, Sigma_US, Sigma_SS, noise_variance=noise_variance)
    n_u = len(Sigma_UU)
    return [
        [(1.0 - gamma) * Sigma_UU[i][j] + gamma * undamped[i][j] for j in range(n_u)]
        for i in range(n_u)
    ]


def eigh_symmetric(
    A: Matrix, tol: float = 1e-15, max_sweeps: int = 80
) -> Tuple[Vector, Matrix]:
    """Cyclic Jacobi eigenvalue solver for real symmetric matrices.
    Returns (eigenvalues_descending, eigenvectors_columns_as_matrix).
    """
    n = len(A)
    D = copy_matrix(A)
    V = eye(n)
    if n <= 1:
        return ([D[0][0]] if n == 1 else []), V

    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n - 1):
            row_p = D[p]
            for q in range(p + 1, n):
                val = abs(row_p[q])
                if val > max_off:
                    max_off = val
        if max_off <= tol:
            break

        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = D[p][q]
                if abs(apq) <= tol:
                    D[p][q] = 0.0
                    D[q][p] = 0.0
                    continue
                app = D[p][p]
                aqq = D[q][q]
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.hypot(1.0, tau))
                else:
                    t = -1.0 / (-tau + math.hypot(1.0, tau))
                c = 1.0 / math.hypot(1.0, t)
                s = t * c

                D[p][p] = app - t * apq
                D[q][q] = aqq + t * apq
                D[p][q] = 0.0
                D[q][p] = 0.0

                for r in range(n):
                    if r != p and r != q:
                        arp = D[r][p]
                        arq = D[r][q]
                        new_rp = c * arp - s * arq
                        new_rq = s * arp + c * arq
                        D[r][p] = new_rp
                        D[p][r] = new_rp
                        D[r][q] = new_rq
                        D[q][r] = new_rq

                for r in range(n):
                    vrp = V[r][p]
                    vrq = V[r][q]
                    V[r][p] = c * vrp - s * vrq
                    V[r][q] = s * vrp + c * vrq

    evals = [D[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda idx: evals[idx], reverse=True)
    sorted_evals = [evals[idx] for idx in order]
    sorted_V = [[V[r][idx] for idx in order] for r in range(n)]
    return sorted_evals, sorted_V


def operator_norm_spd(A: Matrix, tol: float = 1e-11, max_iter: int = 80) -> float:
    """Compute spectral operator norm ||A||_op = lambda_max(A) for symmetric positive semidefinite A.
    Uses exact Jacobi for n <= 64 and Warm-Started Power Iteration + Rayleigh Quotient for larger n.
    """
    n = len(A)
    if n == 0:
        return 0.0
    if n <= 64:
        evals, _ = eigh_symmetric(A)
        return evals[0]

    # Initialize with row-sum vector (which equals the exact top eigenvector for nonnegative ultrametric matrices)
    v = [math.fsum(row) for row in A]
    norm_v = math.sqrt(dot(v, v))
    if norm_v <= 1e-15:
        v = [1.0 / math.sqrt(n)] * n
    else:
        v = [x / norm_v for x in v]

    prev_rq = 0.0
    for _ in range(max_iter):
        w = matvec(A, v)
        rq = dot(v, w)
        norm_w = math.sqrt(dot(w, w))
        if norm_w <= 1e-15:
            return 0.0
        v = [x / norm_w for x in w]
        if abs(rq - prev_rq) <= tol * max(1.0, abs(rq)):
            return rq
        prev_rq = rq
    return prev_rq


def symplectic_eigenvalues_xp(X: Matrix, P: Matrix) -> Vector:
    """Compute the symplectic eigenvalues nu_1 <= nu_2 <= ... <= nu_m of a Gaussian state
    whose quadrature covariance matrix is block-diagonal (X, P) with zero X-P cross-terms.

    Uses the Cholesky similarity transform:
    eig(X @ P) == eig(L_X^T @ P @ L_X), where X = L_X @ L_X^T.
    Since L_X^T @ P @ L_X is strictly symmetric positive-definite, its eigenvalues are
    guaranteed positive real and solved to ~1e-16 accuracy via Jacobi rotations.
    """
    L_X = cholesky(X)
    L_XT = transpose(L_X)
    sym_M = matmul(matmul(L_XT, P), L_X)
    # Symmetrize numerical rounding
    n = len(sym_M)
    for i in range(n):
        for j in range(i + 1, n):
            avg = 0.5 * (sym_M[i][j] + sym_M[j][i])
            sym_M[i][j] = avg
            sym_M[j][i] = avg
    evals, _ = eigh_symmetric(sym_M)
    nus = [math.sqrt(max(0.0, lam)) for lam in reversed(evals)]
    return nus


def bosonic_entropy_f(nu: float) -> float:
    """Single-mode bosonic entropy function in bits (Paper I Eq. 16):
    f(nu) = ((nu + 1)/2) log2((nu + 1)/2) - ((nu - 1)/2) log2((nu - 1)/2).
    """
    if nu <= 1.0 + 1e-15:
        return 0.0
    p = 0.5 * (nu + 1.0)
    m = 0.5 * (nu - 1.0)
    return p * math.log2(p) - m * math.log2(m)


def gaussian_vn_entropy_xp(X: Matrix, P: Matrix) -> float:
    """Compute the von Neumann entropy S(rho) in bits for an X-P decoupled Gaussian state."""
    nus = symplectic_eigenvalues_xp(X, P)
    return math.fsum(bosonic_entropy_f(nu) for nu in nus)
