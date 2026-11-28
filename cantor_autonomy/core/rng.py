"""Deterministic seeded RNG, exact Gaussian/chi-square distributions, and paired statistics."""

from __future__ import annotations
import math
import random
from typing import Dict, Sequence, Tuple
from .linalg import Matrix, Vector, cholesky, matvec


class SeededRNG:
    """Deterministic pseudo-random generator supporting Gaussian vectors and Common Random Numbers."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = int(seed)
        self._rng = random.Random(self.seed)

    def normal(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        return self._rng.gauss(mu, sigma)

    def uniform(self, a: float = 0.0, b: float = 1.0) -> float:
        return self._rng.uniform(a, b)

    def normal_vec(self, n: int, mu: float = 0.0, sigma: float = 1.0) -> Vector:
        return [self._rng.gauss(mu, sigma) for _ in range(n)]

    def multivariate_normal(self, mean: Sequence[float], cov: Matrix) -> Vector:
        L = cholesky(cov, jitter=1e-14)
        z = self.normal_vec(len(mean), 0.0, 1.0)
        Lz = matvec(L, z)
        return [mean[i] + Lz[i] for i in range(len(mean))]


def median(vals: Sequence[float]) -> float:
    """Return the exact sample median."""
    s = sorted(vals)
    m = len(s)
    if m == 0:
        return 0.0
    return 0.5 * (s[m // 2 - 1] + s[m // 2]) if (m % 2 == 0) else float(s[m // 2])


def norm_cdf(x: float) -> float:
    """Standard normal CDF Phi(x)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """High-precision inverse standard normal CDF for p in (0, 1)."""
    if p <= 0.0 or p >= 1.0:
        raise ValueError(f"Probability p must be in (0, 1), got {p}")
    if p < 0.5:
        return -norm_ppf(1.0 - p)
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def chi2_cdf(x: float, df: int) -> float:
    """Exact chi-square CDF via closed-form base (df=1, 2) and gamma recurrence."""
    if x <= 0.0:
        return 0.0
    if df == 1:
        return math.erf(math.sqrt(x / 2.0))
    if df == 2:
        return 1.0 - math.exp(-x / 2.0)
    k0 = 1 if (df % 2 == 1) else 2
    val = chi2_cdf(x, k0)
    z = x / 2.0
    for d in range(k0, df, 2):
        a = d / 2.0
        val -= (z ** a) * math.exp(-z) / math.gamma(a + 1.0)
    return val


def chi2_ppf(p: float, df: int) -> float:
    """High-precision inverse chi-square CDF for integer df >= 1."""
    if p <= 0.0 or p >= 1.0:
        raise ValueError(f"Probability p must be in (0, 1), got {p}")
    lo, hi = 0.0, max(120.0, float(df) * 10.0)
    while chi2_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if chi2_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mean_and_se(samples: Sequence[float]) -> Tuple[float, float]:
    """Compute sample mean and standard error of the mean."""
    n = len(samples)
    if n == 0:
        return 0.0, 0.0
    m = math.fsum(samples) / n
    if n == 1:
        return m, 0.0
    var = math.fsum((x - m) ** 2 for x in samples) / (n - 1)
    se = math.sqrt(var / n)
    return m, se


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - ln_beta)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _student_t_two_sided_pvalue(t_stat: float, df: int) -> float:
    if df <= 0:
        return 1.0
    t_abs = abs(t_stat)
    if t_abs == 0.0:
        return 1.0
    x = df / (df + t_abs * t_abs)
    return _regularized_incomplete_beta(x, 0.5 * df, 0.5)


def paired_t_test(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, float]:
    """Compute paired difference statistics (x_i - y_i), t-statistic, and two-sided p-value."""
    diffs = [x - y for x, y in zip(xs, ys)]
    mean_d, se_d = mean_and_se(diffs)
    n = len(diffs)
    if se_d <= 1e-16 or n <= 1:
        t_stat = 0.0 if abs(mean_d) <= 1e-16 else math.copysign(1e12, mean_d)
        p_val = 1.0 if t_stat == 0.0 else 0.0
    else:
        t_stat = mean_d / se_d
        p_val = _student_t_two_sided_pvalue(t_stat, n - 1)
    return {
        "mean_diff": mean_d,
        "se_diff": se_d,
        "t_stat": t_stat,
        "p_value": p_val,
        "n": float(n),
    }
