"""Non-invasive patches for the supplementary rebuttal experiments (twitch_pipeline/src/rebuttal_patches.py).

Import with twitch_pipeline/src on PYTHONPATH. Nothing is edited on disk; each enable_* call swaps one function in
the already-imported modules, so the original estimators, folds and selection rules stay exactly as archived.

    (TA-HT is built into bns.anchoring.estimate_all via include_ta_ht=True / --include-ta-ht; its weight_sum_lo/hi
     columns are the outcome-free weight mass M(g) = mean_i omega_i(g).)
    enable_taylor()      adds taylor_k1..k3 = sum_i |l_i(g_hi)||G_i-g_hi|^k + sum_i |l_i(g_lo)||G_i-g_lo|^k to every row
                         that reports design errors; with |m^(p+1)| <= M_{p+1}, the worst-case smoothing bias of an
                         order-p contrast is M_{p+1}/(p+1)! * taylor_k{p+1} (outcome-free).
    enable_cubic(a3)     adds a3 * (G - 0.5)^3 to the semi-synthetic response (data and truth), a curvature component
                         that is odd about the midpoint and therefore reaches the contrast (stress test of Thm. 1(d)).
    InfluenceCapture     context manager that records the per-unit influence vector of every row of estimate_all.
"""
from __future__ import annotations

import numpy as np

from bns import anchoring as A
from bns import dgp as D
from bns import phase_diagram as PD

_DONE: set[str] = set()
_ORIG = {"monomial_errors": A.monomial_errors, "potential_mu": D.potential_mu}


def restore_all() -> None:
    """Undo enable_taylor / enable_cubic (used by the tests)."""
    A.monomial_errors = _ORIG["monomial_errors"]
    D.potential_mu = _ORIG["potential_mu"]
    PD.potential_mu = _ORIG["potential_mu"]
    _DONE.clear()


def enable_taylor(max_k: int = 3) -> None:
    if "taylor" in _DONE:
        return
    orig = A.monomial_errors

    def monomial_errors(ell_hi, ell_lo, G, g_lo, g_hi, max_degree: int = 3):
        out = orig(ell_hi, ell_lo, G, g_lo, g_hi, max_degree)
        a_hi, a_lo = np.abs(ell_hi), np.abs(ell_lo)
        for k in range(1, max_k + 1):
            out[f"taylor_k{k}"] = float(np.sum(a_hi * np.abs(G - g_hi) ** k) + np.sum(a_lo * np.abs(G - g_lo) ** k))
        out["abs_weight_sum"] = float(np.sum(a_hi) + np.sum(a_lo))
        return out

    A.monomial_errors = monomial_errors
    _DONE.add("taylor")


def enable_cubic(a3: float, center: float = 0.5) -> None:
    if "cubic" in _DONE or not a3:
        return
    orig = D.potential_mu

    def potential_mu(Xs, Z, A_, Gexp, **kw):
        return orig(Xs, Z, A_, Gexp, **kw) + float(a3) * (np.asarray(Gexp, dtype=float) - center) ** 3

    D.potential_mu = potential_mu
    PD.potential_mu = potential_mu
    _DONE.add("cubic")


class InfluenceCapture:
    """Record the influence vector z passed to cluster_se by each row of estimate_all, in row order."""

    def __enter__(self):
        self.z: list[np.ndarray] = []
        self._orig = A.cluster_se

        def capture(z, labels):
            self.z.append(np.asarray(z, dtype=float).copy())
            return self._orig(z, labels)

        A.cluster_se = capture
        return self

    def __exit__(self, *exc):
        A.cluster_se = self._orig
        return False
