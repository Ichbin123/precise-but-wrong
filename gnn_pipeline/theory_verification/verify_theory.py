#!/usr/bin/env python3
"""Executable certification of the Gaussian local-constant bias--precision mechanism.

The checks cover the smoothing identity, finite-grid monotonicity, localization
approximations, tail variance order, coverage collapse, and kernel-window overlap."""
import math
import sys
import numpy as np
from scipy.stats import norm

results = []


def record(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  |  {detail}" if detail else ""))


phi = lambda x, m, v: norm.pdf(x, loc=m, scale=np.sqrt(v))
Phi = lambda x: 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x) / np.sqrt(2.0)))


def thm5_var(h, mu, sg, a, b, se=1.0):
    """Exact Gaussian local-constant conditional contrast variance (unit residual by default)."""
    v, v2 = sg ** 2 + h ** 2, sg ** 2 + h ** 2 / 2
    Ma, Mb = phi(a, mu, v), phi(b, mu, v)
    Sa = phi(a, mu, v2) / (2 * h * np.sqrt(np.pi))
    Sb = phi(b, mu, v2) / (2 * h * np.sqrt(np.pi))
    mD, D = (a + b) / 2, a - b
    Sab = np.exp(-D ** 2 / (4 * h ** 2)) * phi(mD, mu, v2) / (2 * h * np.sqrt(np.pi))
    return se ** 2 * (Sa / Ma ** 2 + Sb / Mb ** 2 - 2 * Sab / (Ma * Mb))


def eqk_var(h, Delta):
    """Small-bandwidth equivalent-kernel leading term (up to constant)."""
    a = Delta ** 2 / 4.0
    return (1 - np.exp(-a / h ** 2)) / h


# realized per-graph exposure geometry (graph_geometry.json)
SG = {"BA": 0.2336, "ER-sparse": 0.2272, "ER-dense": 0.0858}
MU_EXPOSURE = 0.5                          # Bernoulli(0.5) treatment -> mean exposure ~0.5
ENDPTS_SYM = (0.0571, -0.0571)             # centred DATE-style pair (for c7/c8)
ANALYZED = (0.02, 0.30)                    # the paper's analyzed bandwidth range


def policy_endpoint_pairs():
    """Endpoint pairs (hi, lo) covering the locations and gaps the paper's targets
    induce. Gaps span ~0.13-0.73 (local-shift policies through wider quantile pairs);
    centres range across the exposure support. Endpoints kept inside [0.02,0.98]."""
    gaps = [0.13, 0.20, 0.30, 0.45, 0.60, 0.73]
    centres = [0.30, 0.40, 0.50, 0.60, 0.70]
    pairs = []
    for D in gaps:
        for c in centres:
            hi, lo = c + D / 2, c - D / 2
            if 0.02 <= lo and hi <= 0.98:
                pairs.append((round(hi, 4), round(lo, 4)))
    return pairs


def c1_lemma():
    t = np.linspace(1e-7, 80.0, 500_000)
    f = np.exp(-t) * (1 - 2 * t)
    record("1. lemma  f(t)=e^{-t}(1-2t) < 1 for all t>0", np.all(f < 1), f"max f = {f.max():.7f}")


def c2_smallh_proxy_monotone():
    H = np.linspace(1e-3, 3.0, 200_000)
    ok = all(np.all(np.diff((1 - np.exp(-(D ** 2 / 4) / H ** 2)) / H) < 0)
             for D in (0.05, 0.1142857, 0.2, 0.5, 1.0))
    record("2. small-bandwidth proxy g(h) strictly decreasing on (0,3]", ok,
           "leading term only; not extrapolated to h->inf")


def c3_bias_increasing():
    H = np.linspace(1e-3, 3.0, 200_000)
    rho = H / 0.2336
    bias = abs(0.03) * rho ** 2 / (1 + rho ** 2)
    record("3. |bias(h)| strictly increasing (exact, all h)", np.all(np.diff(bias) > 0), "-> |c0|=0.03")


def c4_exact_monotone_policy_targets():
    """Sweep the ACTUAL policy-induced endpoint locations/gaps for each design and
    verify the exact Thm-5 SD is strictly decreasing over the analyzed range."""
    H = np.linspace(ANALYZED[0], ANALYZED[1], 2000)
    pairs = policy_endpoint_pairs()
    gaps = sorted({round(a - b, 4) for a, b in pairs})
    fails = []
    n_checks = 0
    for g, sg in SG.items():
        for a, b in pairs:
            sd = np.sqrt(np.clip(thm5_var(H, MU_EXPOSURE, sg, a, b), 1e-300, None))
            n_checks += 1
            if not np.all(np.diff(sd) < 0):
                fails.append(f"{g}:({a},{b})")
    record(f"4. exact LC SD decreasing on analyzed range {ANALYZED}, over "
           f"{len(SG)} designs x {len(pairs)} policy-induced endpoint pairs",
           len(fails) == 0,
           f"{n_checks} (design,endpoint) checks; gaps {min(gaps)}-{max(gaps)}; "
           f"fails={fails[:4] if fails else 0}")


def c5_formulas_agree_localization():
    diffs = []
    for g, sg in SG.items():
        rho = np.geomspace(0.05, 0.5, 40)
        hs = rho * sg
        a, b = ENDPTS_SYM
        se = np.polyfit(np.log(hs), np.log(thm5_var(hs, 0.0, sg, a, b)), 1)[0]
        sk = np.polyfit(np.log(hs), np.log(eqk_var(hs, a - b)), 1)[0]
        diffs.append(abs(se - sk))
    record("5. exact & small-bandwidth log-log slopes agree in localization regime (rho<=0.5)",
           max(diffs) < 0.15, f"max |slope diff| = {max(diffs):.3f}  (NOT claimed over all analyzed h)")


def c6_tail_order():
    hs = np.geomspace(20.0, 200.0, 60)
    a, b = ENDPTS_SYM
    se = np.polyfit(np.log(hs), np.log(thm5_var(hs, 0.0, 0.2336, a, b)), 1)[0]
    sk = np.polyfit(np.log(hs), np.log(eqk_var(hs, a - b)), 1)[0]
    ok = abs(se - (-4.0)) < 0.1 and abs(sk - (-3.0)) < 0.1
    record("6. large-h tail: EXACT Var=O(h^-4), small-bandwidth proxy=O(h^-3) [not used]",
           ok, f"exact slope={se:.3f}, proxy slope={sk:.3f}")


def c7_coverage_to_zero():
    sg, sig_eps, z = 0.2336, 1.0, 1.96
    c0 = 0.30                                  # true contrast magnitude (moderately large)
    a, b = ENDPTS_SYM
    hs = np.geomspace(0.05, 8.0, 80)
    rho = hs / sg
    bias = abs(c0) * rho ** 2 / (1 + rho ** 2)
    s = sig_eps * np.sqrt(thm5_var(hs, 0.0, sg, a, b))   # additive-noise SD; NO slope factor
    r = bias / s
    cov = Phi(z - r) - Phi(-z - r)
    ok = np.all(np.diff(r) > 0) and np.all(np.diff(cov) < 1e-9) and cov[-1] < 0.02
    record("7. coverage monotonically -> 0 (via exact variance; sigma_eps*sqrt(Var))",
           ok, f"coverage {cov[0]:.3f} -> {cov[-1]:.3f}; r {r[0]:.2f} -> {r[-1]:.1f}")


def c8_correlation_sim():
    # For shared iid unit-variance residuals, Corr(wa.eps, wb.eps) is EXACTLY the
    # cosine <wa,wb>/(||wa|| ||wb||) -- computed deterministically here (no MC noise);
    # the only gap to exp(-kappa^2/4) is discretization, which vanishes as n grows.
    rng = np.random.default_rng(0)
    n, sg = 120_000, 0.2336
    a, b = ENDPTS_SYM
    g = rng.normal(0.0, sg, n)
    rows, all_ok = [], True
    for h in (0.05, 0.10, 0.20, 0.30):
        wa = np.exp(-0.5 * ((g - a) / h) ** 2); wa = wa / wa.sum()
        wb = np.exp(-0.5 * ((g - b) / h) ** 2); wb = wb / wb.sum()
        corr = float((wa @ wb) / (np.linalg.norm(wa) * np.linalg.norm(wb)))
        pred = float(np.exp(-((a - b) / h) ** 2 / 4))
        all_ok &= abs(corr - pred) < (0.03 if h >= 0.10 else 0.06)
        rows.append(f"h={h}: exact={corr:+.3f} pred={pred:+.3f}")
    record("8. overlap correlation <wa,wb>/(||wa|| ||wb||) matches exp(-kappa^2/4)",
           all_ok, " | ".join(rows))


def main():
    print("=" * 74)
    print("verify_theory.py -- bias-precision inversion certification")
    print("=" * 74)
    for fn in (c1_lemma, c2_smallh_proxy_monotone, c3_bias_increasing,
               c4_exact_monotone_policy_targets, c5_formulas_agree_localization,
               c6_tail_order, c7_coverage_to_zero, c8_correlation_sim):
        fn()
    print("-" * 74)
    print(f"{sum(results)}/{len(results)} checks passed.")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
