"""Figures and the table of Phi values for the paper on determinants of Laplacians.

Writes fig_*.pdf and tab_phi.tex next to this file.  Needs numpy and matplotlib.
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20261225)
GAMMA = 0.5772156649015329
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "legend.fontsize": 8,
                     "figure.figsize": (3.2, 2.4), "savefig.bbox": "tight", "legend.frameon": False})


def dump(name):
    """Write the points plotted in each panel to data/<name>.csv."""
    os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
    with open(os.path.join(OUT, "data", name + ".csv"), "w", encoding="utf-8") as fh:
        fh.write("panel,series,x,y" + chr(10))
        for i, ax in enumerate(plt.gcf().axes):
            for j, line in enumerate(ax.lines):
                for x, y in line.get_xydata():
                    fh.write(f"{i},line{j},{float(x):.10g},{float(y):.10g}" + chr(10))
            for bar in ax.patches:
                x, y = bar.get_x() + bar.get_width() / 2, bar.get_height()
                fh.write(f"{i},bar,{float(x):.10g},{float(y):.10g}" + chr(10))


def save(name):
    dump(name)
    plt.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close()


# ---------------------------------------------------------------- pairs of pants
def holonomy(l1, l2, l3):
    """A, B with traces -2cosh(l1/2), -2cosh(l2/2), tr AB = -2cosh(l3/2)."""
    x, y, z = (-2 * np.cosh(v / 2) for v in (l1, l2, l3))
    zeta = (z - np.sqrt(z * z - 4)) / 2
    A = np.array([[x, -1.0], [1.0, 0.0]])
    B = np.array([[0.0, zeta], [-1.0 / zeta, y]])
    return A, B


def inv(M):
    return np.array([[M[1, 1], -M[0, 1]], [-M[1, 0], M[0, 0]]])


def length(word, c):
    A, B = holonomy(*c)
    mats = {"a": A, "b": B, "A": inv(A), "B": inv(B)}
    M = np.eye(2)
    for ch in word:
        M = M @ mats[ch]
    return 2 * np.arccosh(abs(np.trace(M)) / 2)


def arcs(c):
    """Lengths of the six simple orthogeodesics, keyed by the pair of boundary curves."""
    out = {}
    d = {}
    for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        ci, cj, ck = c[i] / 2, c[j] / 2, c[k] / 2
        d[i, j] = d[j, i] = np.arccosh((np.cosh(ck) + np.cosh(ci) * np.cosh(cj)) / (np.sinh(ci) * np.sinh(cj)))
        out[i, j] = d[i, j]
    for i in range(3):
        j = (i + 1) % 3
        out[i, i] = 2 * np.arccosh(max(1.0, np.sinh(c[j] / 2) * np.sinh(d[i, j])))
    return out


def flow(c, stop, h=0.005):
    """Lower the total boundary length along the shortest orthogeodesic until it is stop."""
    c = np.array(c, float)
    path = [c.copy()]
    while c.sum() - stop > 1e-9:
        step = min(h, c.sum() - stop)
        ar = arcs(c)
        i, j = min(ar, key=ar.get)
        # midpoint step: choose the arc again at the half step
        mid = c.copy()
        mid[i] -= step / 4
        mid[j] -= step / 4
        ar = arcs(mid)
        i, j = min(ar, key=ar.get)
        c[i] -= step / 2
        c[j] -= step / 2
        path.append(c.copy())
    return np.array(path)


R = 4 * np.pi
words = ["aB", "aaB", "aBB", "aabb", "abAB", "aaaB"]
labels = [r"$ab^{-1}$", r"$a^2b^{-1}$", r"$ab^{-2}$", r"$a^2b^2$", r"$[a,b]$", r"$a^3b^{-1}$"]
path = flow((15.0, 11.0, 8.0), R, h=0.05)
u = path.sum(axis=1)
for w, lab in zip(words, labels):
    plt.plot(u, [length(w, c) for c in path], label=lab, lw=1.3)
ref = length(words[0], path[-1])
plt.plot(u, ref + (u - R) / 2, "k--", lw=1, label="slope 1/2")
plt.xlabel(r"total boundary length $u$")
plt.ylabel(r"length of the closed geodesic")
plt.legend(fontsize=8, ncol=2)
plt.gca().invert_xaxis()
save("fig_flow")

us, drops = [], []
worst = np.inf
while len(us) < 250:
    c = rng.uniform(1.0, 20.0, 3)
    if c.sum() <= R + 0.5:
        continue
    w = words[rng.integers(len(words))]
    end = flow(c, R, h=0.1)[-1]
    drop = length(w, c) - length(w, end)
    us.append(c.sum())
    drops.append(drop)
    worst = min(worst, drop - (c.sum() / 2 - 4 * np.pi))
us = np.array(us)
plt.plot(us, drops, ".", ms=4, label=r"drop $\ell_\gamma(Y)-\ell_\gamma(Y')$")
grid = np.linspace(us.min(), us.max(), 50)
plt.plot(grid, grid / 2 - 4 * np.pi, "k--", lw=1, label=r"$u/2-4\pi$")
plt.xlabel(r"$u$")
plt.legend(fontsize=9)
save("fig_drop")
print("smallest drop minus bound:", worst)


def primitive_classes(maxlen):
    """Cyclically reduced words up to inversion and rotation, primitive and non-peripheral."""
    inverse = {0: 2, 2: 0, 1: 3, 3: 1}
    peripheral = {(0,), (2,), (1,), (3,), (0, 1), (1, 0), (2, 3), (3, 2)}
    level = [(x,) for x in range(4)]
    for n in range(1, maxlen + 1):
        if n > 1:
            level = [w + (x,) for w in level for x in range(4) if x != inverse[w[-1]] and x >= w[0]]
        for w in level:
            if n > 1 and w[-1] == inverse[w[0]]:
                continue
            rots = [w[i:] + w[:i] for i in range(n)]
            if w != min(rots) or len(set(rots)) != n:
                continue
            iw = tuple(inverse[x] for x in reversed(w))
            if min(iw[i:] + iw[:i] for i in range(n)) < w:
                continue
            if w in peripheral:
                continue
            yield w


MAXLEN = 13
classes = {}
for w in primitive_classes(MAXLEN):
    classes.setdefault(len(w), []).append(w)
classes = {n: np.array(v) for n, v in classes.items()}
print("classes:", sum(len(v) for v in classes.values()))
for b, mark in ((4.0, "o"), (6.0, "s"), (8.0, "^"), (10.0, "d")):
    A, B = holonomy(b, b, b)
    gens = np.stack([A, B, inv(A), inv(B)])
    lens, per_n = [], {}
    for n, arr in classes.items():
        M = gens[arr[:, 0]]
        for k in range(1, n):
            M = M @ gens[arr[:, k]]
        tr = np.abs(M[:, 0, 0] + M[:, 1, 1])
        ln = 2 * np.arccosh(np.maximum(tr / 2, 1.0))
        lens.append(ln)
        per_n[n] = ln.min()
    lens = np.sort(np.concatenate(lens))
    safe = per_n[MAXLEN]  # longer words only give longer geodesics (checked: minima increase with n)
    mins = [per_n[n] for n in sorted(per_n) if n >= 4]
    print("b", b, "shortest of word length", MAXLEN, safe, "minima increasing over two steps:",
          all(mins[i + 2] > mins[i] for i in range(len(mins) - 2)))
    Ls = np.linspace(lens[0] + 0.01, safe, 1500)
    N = np.searchsorted(lens, Ls, side="right")
    plt.plot(Ls - 1.5 * b, N / np.exp(Ls - 1.5 * b), label=r"$b=%d$" % b, lw=1.2)
plt.yscale("log")
plt.xlabel(r"$L-u/2$")
plt.ylabel(r"$N(L)\,e^{-(L-u/2)}$")
plt.legend(fontsize=9)
save("fig_count")


# ---------------------------------------------------------------- the Poisson process
def fweight(x):
    """f(l) = -2 sum_m log(1 - e^{-ml}), using the modular relation for small l."""
    x = np.asarray(x, float)
    out = np.empty_like(x)
    small = x < 2.0
    xs = x[small]
    corr = sum(np.log1p(-np.exp(-4 * np.pi**2 * m / xs)) for m in (1, 2))
    out[small] = np.pi**2 / (3 * xs) + np.log(xs / (2 * np.pi)) - xs / 12 - 2 * corr
    xl = x[~small]
    out[~small] = -2 * sum(np.log1p(-np.exp(-m * xl)) for m in range(1, 20))
    return out


def dnu(x):
    return (np.cosh(x) - 1) / x


def table(a, n=200001):
    x = np.linspace(1e-9, a, n)
    d = dnu(x)
    d[0] = 0.0
    cdf = np.concatenate([[0.0], np.cumsum((d[1:] + d[:-1]) / 2 * np.diff(x))])
    return x, cdf


def sample(a, nsamp, chunk=4000):
    x, cdf = table(a)
    mass = cdf[-1]
    out = np.empty(nsamp)
    for s in range(0, nsamp, chunk):
        k = min(chunk, nsamp - s)
        counts = rng.poisson(mass, k)
        pts = np.interp(rng.random(counts.sum()) * mass, cdf, x)
        owner = np.repeat(np.arange(k), counts)
        out[s:s + k] = GAMMA + np.log(a) - np.bincount(owner, weights=fweight(pts), minlength=k)
    return out


# sample paths
x, cdf = table(12.0)
for _ in range(8):
    n = rng.poisson(cdf[-1])
    pts = np.sort(np.interp(rng.random(n) * cdf[-1], cdf, x))
    jumps = np.concatenate([[0.0], np.cumsum(fweight(pts))])
    a = np.linspace(0.3, 12, 800)
    plt.plot(a, GAMMA + np.log(a) - jumps[np.searchsorted(pts, a, side="right")], lw=0.9)
plt.xlabel(r"$a$")
plt.ylabel(r"$\Lambda_a$")
plt.ylim(-6, 3)
save("fig_paths")

MEAN = -0.355814606
A0 = 9.0
S = sample(A0, 1_000_000)
print("sample mean", S.mean(), "median", np.median(S), "n", len(S))
plt.hist(S, bins=np.linspace(-6, 3, 181), density=True, color="0.7")
plt.axvline(MEAN, color="k", lw=1, ls="--", label=r"$\mathbb{E}\,\Lambda=-0.3558$")
plt.xlabel(r"$\Lambda$")
plt.ylabel("density")
plt.legend(fontsize=9)
save("fig_density")

srt = np.sort(S)
xs = np.logspace(0, 1.9, 40)
p = np.searchsorted(srt, -xs) / len(S)
se = np.sqrt(p * (1 - p) / len(S))
plt.errorbar(xs[p > 0], p[p > 0], yerr=2 * se[p > 0], fmt=".", label="samples")
plt.plot(xs, np.pi**4 / (36 * xs**2), "k--", lw=1, label=r"$\pi^4/36x^2$")
plt.xscale("log")
plt.yscale("log")
plt.ylim(1e-4, 1.5)
plt.xlabel(r"$x$")
plt.ylabel(r"$\mathbb{P}(\Lambda<-x)$")
plt.legend(fontsize=9)
save("fig_lefttail")

xs = np.linspace(-1, 3, 81)
p = 1 - np.searchsorted(srt, xs, side="right") / len(S)
se = np.sqrt(p * (1 - p) / len(S))
plt.plot(xs[p > 0], p[p > 0], lw=1.3)
plt.fill_between(xs[p > 0], np.maximum(p - 2 * se, 1e-7)[p > 0], (p + 2 * se)[p > 0], alpha=0.3)
plt.yscale("log")
plt.xlabel(r"$x$")
plt.ylabel(r"$\mathbb{P}(\Lambda>x)$")
save("fig_righttail")


# ---------------------------------------------------------------- Phi
def coefficients(beta, N):
    """Coefficients up to x^N of prod_m (1-x^m)^{2 beta}, exact: n c_n = -2 beta sum_k sigma(k) c_{n-k}."""
    two = int(round(2 * beta))
    sigma = [0] * (N + 1)
    for d in range(1, N + 1):
        for n in range(d, N + 1, d):
            sigma[n] += d
    c = [1] + [0] * N
    for n in range(1, N + 1):
        total = sum(s_k * c_k for s_k, c_k in zip(sigma[1:n + 1], c[n - 1::-1]))
        q, r = divmod(-two * total, n)
        assert r == 0
        c[n] = q
    return np.array([float(v) for v in c])


def phi_integral(beta, M=None):
    """2^beta exp int (H(e^-l) - 1 + 2 beta e^-l) dnu, by Gauss-Legendre in log l; H stops at m = M."""
    nodes, weights = np.polynomial.legendre.leggauss(600)
    lo, hi = np.log(1e-6), np.log(45.0)
    t = (hi - lo) / 2 * nodes + (hi + lo) / 2
    l = np.exp(t)
    f = fweight(l) if M is None else -2 * sum(np.log1p(-np.exp(-m * l)) for m in range(1, M + 1))
    G = np.expm1(-beta * f) + 2 * beta * np.exp(-l)
    integrand = G * (np.cosh(l) - 1)  # dnu = (cosh l - 1) dl / l and dl = l dt
    return 2**beta * np.exp((hi - lo) / 2 * np.dot(weights, integrand))


def phi_partial(c):
    n = np.arange(2, len(c))
    return np.exp(np.cumsum(-c[2:] / 2 * np.log1p(-1.0 / n**2)))


betas = np.linspace(0.05, 2.5, 50)
plt.plot(betas, [phi_integral(b) for b in betas], lw=1.4, label=r"integral formula")
S2 = sample(A0, 400_000)
bs = np.arange(0.25, 2.51, 0.25)
est = [np.mean(np.exp(b * S2)) for b in bs]
ses = [np.std(np.exp(b * S2)) / np.sqrt(len(S2)) for b in bs]
plt.errorbar(bs, est, yerr=2 * np.array(ses), fmt="ko", ms=3, label="samples")
plt.yscale("log")
plt.xlabel(r"$\beta$")
plt.ylabel(r"$\Phi(\beta)$")
plt.legend(fontsize=9)
save("fig_phi")

Ms = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
limit = phi_integral(2.0)
vals = [phi_integral(2.0, M) for M in Ms]
plt.plot(Ms, vals, "o-", ms=4, label=r"$\Phi_M(2)$")
plt.axhline(limit, color="k", lw=1, ls="--", label=r"$\Phi(2)$")
plt.xscale("log")
plt.xlabel(r"$M$")
plt.legend(fontsize=9)
save("fig_PhiM")
print("Phi_M(2):", [round(float(v), 5) for v in vals])

NP = 4000
rows = []
partials = {}
for b in (0.5, 1.0, 1.5, 2.0):
    partials[b] = 2**b * phi_partial(coefficients(b, NP))
for b, lab in ((2.0, r"$\beta=2$"), (3.5, r"$\beta=7/2$"), (6.0, r"$\beta=6$")):
    c = coefficients(b, NP)
    n = np.arange(2, NP + 1)
    logp = b * np.log(2) + np.cumsum(-c[2:] / 2 * np.log1p(-1.0 / n**2))
    err = np.abs(logp - np.log(phi_integral(b)))
    plt.plot(n, err, lw=0.8, label=lab)
    for lo in (10, 100, 1000):
        print("partial", b, lo, err[(n >= lo) & (n < 4 * lo)].max())
plt.xscale("log")
plt.yscale("log")
plt.xlabel(r"$N$")
plt.ylabel(r"$|\log P_N-\log\Phi(\beta)|$")
plt.legend()
save("fig_partial")

a = np.linspace(0.2, 14, 200)
g = np.linspace(1e-6, 14, 400001)
integrand = fweight(g) * dnu(g)
integrand[0] = 0.0
cum = np.concatenate([[0.0], np.cumsum((integrand[1:] + integrand[:-1]) / 2 * np.diff(g))])
means = GAMMA + np.log(a) - np.interp(a, g, cum)
plt.plot(a, means, lw=1.4, label=r"$\mathbb{E}\,\Lambda_a$")
plt.axhline(MEAN, color="k", lw=1, ls="--", label="the series for the mean")
plt.ylim(-0.8, 0.4)
plt.xlabel(r"$a$")
plt.legend(fontsize=9)
save("fig_mean")
series = sum(np.log(m / np.pi * np.sin(np.pi / m)) / m for m in range(2, 2_000_000))
print("mean series (truncated)", series, "E Lambda_14", means[-1])

lines = [r"\begin{table}[ht]", r"\centering", r"\begin{tabular}{cccc}", r"\toprule",
         r"$\beta$ & integral \eqref{eq:phiint} & product \eqref{eq:phiprod}, $n\le4000$ & samples (standard error)\\",
         r"\midrule"]
for b in (0.5, 1.0, 1.5, 2.0):
    e = np.exp(b * S2)
    lines.append(r"$%g$ & $%.6f$ & $%.6f$ & $%.4f\ (%.4f)$\\" % (b, phi_integral(b), partials[b][-1], e.mean(),
                                                               e.std() / np.sqrt(len(e))))
    print("beta", b, phi_integral(b), partials[b][-1], e.mean())
lines += [r"\bottomrule", r"\end{tabular}",
          r"\caption{$\Phi(\beta)$ computed in three ways: the integral formula, the product formula, and the average of "
          r"$e^{\beta\Lambda_9}$ over $400\,000$ independent samples of the Poisson process.}\label{tab:phi}",
          r"\end{table}", ""]
with open(os.path.join(OUT, "tab_phi.tex"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines))
print("done")

import resource, time
print("cpu seconds", time.process_time(), "maxrss", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
