"""Checks of the constants printed in the paper and of the geometry on pairs of pants.

Prints PASS or FAIL for each check and exits with status 1 if any fails.  Needs NumPy;
the two flow checks use the functions of figs.py.
"""
import ast
import math
import os
import sys

import numpy as np

GAMMA = 0.5772156649015329
failed = []


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    if not ok:
        failed.append(name)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got:.9f} (expected {want}, tolerance {tol:g})")


def f(l):
    """f(l) = -2 sum_m log(1 - exp(-m l)); Dedekind's transformation is used below l = 1."""
    out = np.empty_like(l)
    small = l < 1
    s = l[small]
    out[small] = np.pi ** 2 / (3 * s) - np.log(2 * np.pi / s) - s / 12
    big = l[~small]
    out[~small] = -2 * sum(np.log1p(-np.exp(-m * big)) for m in range(1, 60))
    return out


def quadrature(top=40.0, order=60):
    """Gauss-Legendre points on geometric panels up to 1 and unit panels after it."""
    x, w = np.polynomial.legendre.leggauss(order)
    edges = np.concatenate(([0.0], 2.0 ** np.arange(-12, 1), np.arange(2.0, top + 1)))
    pts = np.concatenate([(a + b) / 2 + (b - a) / 2 * x for a, b in zip(edges[:-1], edges[1:])])
    wts = np.concatenate([(b - a) / 2 * w for a, b in zip(edges[:-1], edges[1:])])
    return pts, wts


L, W = quadrature()
NU = 2 * np.sinh(L / 2) ** 2 / L

# the constant E of (1.1), with zeta'(-1) from the hyperfactorial limit
n = 1000
k = np.arange(1, n + 1, dtype=float)
log_glaisher = np.sum(k * np.log(k)) - (n * n / 2 + n / 2 + 1 / 12) * np.log(n) + n * n / 4
E = (4 * (1 / 12 - log_glaisher) - 0.5 + np.log(2 * np.pi)) / (4 * np.pi)
check("E of (1.1)", E, 0.0538097, 1e-6)

# the mean of the limit law: series (1.5) and the defining limit
M = 200000
m = np.arange(2, M + 1, dtype=float)
series = np.sum(np.log(m / np.pi * np.sin(np.pi / m)) / m) - np.pi ** 2 / (12 * M ** 2)
integral = GAMMA + np.log(40.0) - np.sum(W * f(L) * NU)
check("mean, series (1.5)", series, -0.355814, 1e-6)
check("mean, limit of log a - int f dnu", integral, -0.355814, 1e-6)

# Phi(beta): integral (1.6), product (1.7) and the values printed in the paper
N = 4000
sigma = np.zeros(N + 1)
for d in range(1, N + 1):
    sigma[d::d] += d
printed = {0.5: 1.257370, 1.0: 2.007797, 1.5: 3.544301, 2.0: 6.665557}
for beta, value in printed.items():
    g = np.expm1(-beta * f(L)) + 2 * beta * np.exp(-L)
    phi = 2 ** beta * np.exp(np.sum(W * g * NU))
    check(f"Phi({beta}) from the integral", phi, value, 2e-6)
    c = np.zeros(N + 1)
    c[0] = 1
    for j in range(1, N + 1):
        c[j] = -2 * beta * np.dot(sigma[1:j + 1], c[j - 1::-1]) / j
    j = np.arange(2, N + 1, dtype=float)
    product = 2 ** beta * np.exp(-np.sum(c[2:] / 2 * np.log1p(-j ** -2)))
    check(f"log Phi({beta}), product to n = {N} against integral", np.log(product), np.log(phi), 1e-4)

# Phi(1/2) over the pentagonal numbers
total = 0.0
for k in range(-3000, 3001):
    if k not in (0, 1):
        p = k * (3 * k - 1) // 2
        total += -(-1) ** (k % 2) / 2 * np.log1p(-1.0 / p ** 2)
check("Phi(1/2) over pentagonal numbers", np.sqrt(2) * np.exp(total), 1.25737, 1e-5)

# geometry on pairs of pants: functions taken from figs.py, without running its figures
source = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs.py"), encoding="utf-8").read()
defs = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)]
g = {"np": np}
exec(compile(ast.Module(body=defs, type_ignores=[]), "figs.py", "exec"), g)


def self_arc(li, lj, lk):
    """The arc from boundary k to itself, from the two right-angled pentagons."""
    lo, hi = 1e-12, 1e12
    for _ in range(200):
        s = np.sqrt(lo * hi)
        gap = np.arcsinh(np.cosh(li / 2) / s) + np.arcsinh(np.cosh(lj / 2) / s) - lk / 2
        lo, hi = (s, hi) if gap > 0 else (lo, s)
    return 2 * np.arcsinh(s)


rng = np.random.default_rng(1)
worst_formula, worst_lemma = 0.0, -np.inf
for _ in range(2000):
    c = rng.uniform(0.5, 20.0, 3)
    arcs = g["arcs"](c)
    worst_formula = max(worst_formula, abs(arcs[2, 2] - self_arc(c[0], c[1], c[2])))
    worst_lemma = max(worst_lemma, np.sinh(min(arcs.values()) / 2) - 2 * np.pi / c.sum())
check("orthogeodesic formula against the pentagon relation (largest gap)", worst_formula, 0.0, 1e-6)
check("Lemma 2.1, sinh(l_a/2) - 2 pi/u (largest excess, at most 0)", max(worst_lemma, 0.0), 0.0, 0.0)

words = ["aB", "aaB", "aBB", "aabb", "abAB", "aaaB"]
slack, count = np.inf, 0
while count < 60:
    c = rng.uniform(1.0, 20.0, 3)
    if c.sum() <= 4 * np.pi + 0.5:
        continue
    end = g["flow"](c, 4 * np.pi, h=0.1)[-1]
    for w in words:
        slack = min(slack, g["length"](w, c) - g["length"](w, end) - (c.sum() / 2 - 2 * np.pi * 2))
    count += 1
check("Theorem 1.5, drop minus (u/2 - 4 pi) (smallest, at least 0)", min(slack, 0.0), 0.0, 0.0)
print(f"      smallest slack over {count} pairs of pants and {len(words)} geodesics: {slack:.4f}")

# massive determinants: E log Z(s) is minus the integral of f_s against nu, Theorem 1.4(c)
def f_massive(l, s):
    """f_s(l) = -2 sum_k log(1 - exp(-(s + k) l)), with its expansion for l near 0."""
    if l < 1e-3:
        return np.pi ** 2 / (3 * l) + (2 * s - 1) * math.log(l) + 2 * math.lgamma(s) - math.log(2 * np.pi)
    k = np.arange(int(40 / l) + 2)
    return float(-2 * np.sum(np.log1p(-np.exp(-(s + k) * l))))


S0 = 1.5
x, w = quadrature(top=60.0, order=40)
integral = sum(wi * f_massive(xi, S0) * (math.cosh(xi) - 1) / xi for xi, wi in zip(x, w))
N = 4000
series = sum((math.lgamma(S0 - 1 / n) + math.lgamma(S0 + 1 / n) - 2 * math.lgamma(S0)) / n
             for n in range(1, N + 1))
series += float(np.sum(1 / (S0 + np.arange(10 ** 6)) ** 2)) / (2 * N ** 2)
check("integral of f_s against nu at s = 3/2, Theorem 1.4(c)", integral, series, 1e-6)
check("the same integral", series, 1.292111, 2e-6)


def zeta(j, N=1000):
    """Riemann zeta at an integer j >= 2."""
    n = np.arange(1, N, dtype=float)
    return float(np.sum(n ** -j)) + N ** (1 - j) / (j - 1) + N ** -j / 2


def S(z, terms=200):
    return sum(z ** j / j * (zeta(j + 1) * zeta(j) - 1) for j in range(2, terms))


# the closed expression of Hou and Wu, Theorem 1.1, at z = 1 - s = -1/2
z = 1 - S0
other = math.log((z - 1) ** 2 / (z * (z - 2))) + 2 * S(z) - S(z + 1) - S(z - 1)
check("closed expression of Hou and Wu at s = 3/2", other, -0.189424, 1e-5)
signs = math.log((z - 1) ** 2 / (z * (z - 2))) - 2 * S(z) + S(z + 1) + S(z - 1)
check("the same with the signs of their derivation", signs, 1.364997, 1e-5)

print("all checks passed" if not failed else f"FAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
