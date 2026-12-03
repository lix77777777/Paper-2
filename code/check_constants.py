#!/usr/bin/env python3
"""Numerical sanity checks of the explicit constants in the paper.

Covers the estimates collected in latex/package/ (Appendix C) and the constants
quoted in Remark "Constants" of the main text. Requires numpy and mpmath.
These are checks of arithmetic, not proofs. A failed check raises AssertionError.
Run with plain `python3` (not `python3 -O`), so that assertions stay active.
"""
if not __debug__:
    raise SystemExit("assertions are disabled; run without -O")
import math
import mpmath as mp
import numpy as np

mp.mp.dps = 40
passed = []


def check(name, cond):
    assert cond, "FAILED: " + name
    passed.append(name)


# --- Remark "Constants" (main text) -----------------------------------------
c_upper = mp.sqrt(12) * mp.sqrt(4 * mp.log(22) + 4)
m_min = mp.e ** (2 * mp.log(22) + 2)
c_lower = 1 / (8 * mp.sqrt(3 * mp.e))
check("upper coefficient ~ 14.0", abs(c_upper - mp.mpf("14.0")) < mp.mpf("0.05"))
check("threshold m >= e^(2 log 22 + 2) ~ 3.6e3", 3.5e3 < m_min < 3.7e3)
check("lower coefficient ~ 0.044", abs(c_lower - mp.mpf("0.044")) < mp.mpf("0.001"))
check("ratio of coefficients ~ 320", 315 < c_upper / c_lower < 325)

# --- quantizer_constants.tex -------------------------------------------------
check("e^2/2 + 4 sqrt(e) <= 11", mp.e ** 2 / 2 + 4 * mp.sqrt(mp.e) <= 11)
check("2e/(e-1) < 3.2", 2 * mp.e / (mp.e - 1) < 3.2)


def quantizer_stats(K):
    """Range size and a numerical (Gauss-Legendre quadrature) mean-square error of the odd midpoint quantizer q_K for Z ~ N(0,1)."""
    J = math.ceil(2 * math.log(K + 1))
    n = [math.ceil(K * math.exp(-j)) for j in range(J)]
    size = 1 + 2 * sum(n)
    # E|Z - q_K(Z)|^2 = 2 * integral over z > 0 of (z - q_K(z))^2 phi(z) dz
    phi = lambda z: math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    mse = 0.0
    for j in range(J):
        for b in range(n[j]):
            lo, hi = j + b / n[j], j + (b + 1) / n[j]
            mid = (lo + hi) / 2
            x, w = np.polynomial.legendre.leggauss(8)
            zz = (hi - lo) / 2 * x + (hi + lo) / 2
            mse += (hi - lo) / 2 * sum(wi * (z - mid) ** 2 * phi(z) for wi, z in zip(w, zz))
    tail = float(2 * (mp.quad(lambda z: z * z * phi(float(z)), [J, mp.inf])))
    return size, 2 * mse + tail


for K in [1, 2, 3, 5, 10, 30, 100, 300, 1000]:
    size, mse = quantizer_stats(K)
    check(f"quantizer K={K}: range size {size} <= 11K", size <= 11 * K)
    check(f"quantizer K={K}: MSE {mse:.3e} <= 11/K^2", mse <= 11 / K ** 2)

# --- rank_weights_counting.tex ----------------------------------------------
for tau in [1.2, 1.5, 2.0, 3.0, 5.0]:
    C2 = 1 + math.log(2) + tau + 2 ** (tau - 1) / (tau - 1)
    for T in [2.0, 3.5, 10.0, 100.0, 1000.0]:
        # log of prod_i (1 + (T/i)^tau): partial sum up to i < M, plus the rigorous tail bound
        # sum_{i>=M} log(1+(T/i)^tau) <= sum_{i>=M} (T/i)^tau <= T^tau (M-1)^(1-tau)/(tau-1)
        M = 2_000_000
        i = np.arange(1, M, dtype=float)
        logprod = float(np.sum(np.log1p((T / i) ** tau))) + T ** tau * (M - 1) ** (1 - tau) / (tau - 1)
        check(f"rank counting tau={tau} T={T}: log|I_T| <= C2 T", T + logprod <= C2 * T)
    # weights w_i = i^-tau log(1+(i/T)^tau): nonincreasing, w_i <= T^-tau, and sum bounded by C1 T^-tau min(N,T)
    for T in [2.0, 10.0, 100.0, 1000.0]:
        i = np.arange(1, 4_000_000, dtype=float)
        w = i ** (-tau) * np.log1p((i / T) ** tau)
        check(f"weights tau={tau} T={T}: nonincreasing", bool(np.all(np.diff(w) <= 1e-18)))
        check(f"weights tau={tau} T={T}: w_i <= T^-tau", bool(np.all(w <= T ** (-tau) * (1 + 1e-12))))
        for N in [1, int(T), 10 * int(T), 1_000_000]:
            ratio = w[:N].sum() / (T ** (-tau) * min(N, T))
            check(f"weights tau={tau} T={T} N={N}: sum/(T^-tau min(N,T)) = {ratio:.2f} <= 1 + log(2)/(tau-1) + tau/(tau-1)^2 (explicit C1)", ratio <= 1 + math.log(2) / (tau - 1) + tau / (tau - 1) ** 2)

# --- Gaussian moments and product bound (quantizer_constants.tex, feature_map_derivatives.tex) ---
# quantizer_constants.tex: Gaussian moments
check("E exp(2Z) = e^2", abs(mp.quad(lambda z: mp.e ** (2 * z) * mp.e ** (-z * z / 2) / mp.sqrt(2 * mp.pi), [-mp.inf, mp.inf]) - mp.e ** 2) < 1e-20)
check("E Z^2 e^Z = 2 sqrt(e)", abs(mp.quad(lambda z: z * z * mp.e ** z * mp.e ** (-z * z / 2) / mp.sqrt(2 * mp.pi), [-mp.inf, mp.inf]) - 2 * mp.sqrt(mp.e)) < 1e-20)
# feature_map_derivatives.tex: sixth Gaussian moment and the product bound
check("E G^6 = 15 (E G^2)^3", abs(mp.quad(lambda z: z ** 6 * mp.e ** (-z * z / 2) / mp.sqrt(2 * mp.pi), [-mp.inf, mp.inf]) - 15) < 1e-20)
rng = np.random.default_rng(0)
for _ in range(5):
    s2 = rng.uniform(0.01, 1.0)
    lam = rng.uniform(1.0, 2.0 ** 3, size=20) * s2
    prod = np.prod((1 + 4 * lam / s2) ** -0.5)
    check("random spectrum product <= 5^(-n/2)", prod <= 5 ** (-len(lam) / 2))

# --- endpoints_counting.tex --------------------------------------------------
for tau in [1.1, 1.5, 2.0, 3.0, 6.0]:
    for T in [math.e, 3.0, 10.0, 1e3, 1e6, 1e9]:
        n = math.ceil(T ** (1 / (tau - 1)))
        H = math.sqrt(2 * n * T)
        M = math.ceil(2 * H * math.sqrt(T))
        tag = f"tau={tau} T={T:.3g}"
        check(f"counting {tag}: n <= 2 T^(1/(tau-1))", n <= 2 * T ** (1 / (tau - 1)))
        check(f"counting {tag}: H <= 2 T^(tau/(2(tau-1)))", H <= 2 * T ** (tau / (2 * (tau - 1))) * (1 + 1e-12))
        check(f"counting {tag}: M <= 5 T^((2tau-1)/(2(tau-1)))", M <= 5 * T ** ((2 * tau - 1) / (2 * (tau - 1))) * (1 + 1e-12))
        check(f"counting {tag}: nM <= 10 T^((2tau+1)/(2(tau-1)))", n * M <= 10 * T ** ((2 * tau + 1) / (2 * (tau - 1))) * (1 + 1e-12))

print("PASSED %d checks" % len(passed))
