"""
Statistical tooling added after review: exact binomial CIs, group tables with a minimum-n rule,
paired bootstrap for policy comparisons, and stage-aware (Mondrian-by-#bundles) conformal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta

MIN_N = 30  # groups below this are reported but excluded from 'worst-group' claims


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a, k + 1, n - k)
    return float(lo), float(hi)


def coverage_by_group(groups, covered, size=None, cost=None, confident_err=None, min_n: int = MIN_N) -> pd.DataFrame:
    df = pd.DataFrame({"group": np.asarray(groups), "covered": np.asarray(covered, dtype=int)})
    if size is not None: df["size"] = size
    if cost is not None: df["cost"] = cost
    if confident_err is not None: df["cerr"] = np.asarray(confident_err, dtype=int)
    rows = []
    for g, d in df.groupby("group"):
        k, n = int(d["covered"].sum()), len(d)
        lo, hi = clopper_pearson(k, n)
        r = {"group": g, "n": n, "coverage": k / n, "ci_lo": lo, "ci_hi": hi,
             "below_target": hi < 0.90, "reportable": n >= min_n}
        if "size" in d: r["mean_set_size"] = d["size"].mean()
        if "cerr" in d: r["confident_error_rate"] = d["cerr"].mean()
        if "cost" in d: r["mean_cost"] = d["cost"].mean()
        rows.append(r)
    return pd.DataFrame(rows).sort_values("n", ascending=False).set_index("group")


def paired_bootstrap(metrics_a: dict, metrics_b: dict, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> pd.DataFrame:
    """
    metrics_* : {name: per-patient array} on the SAME patients. Returns mean(A), mean(B), mean(A-B) and a
    percentile CI for the difference, resampling patients jointly across all metrics.
    """
    rng = np.random.default_rng(seed)
    n = len(next(iter(metrics_a.values())))
    idx = rng.integers(0, n, size=(n_boot, n))
    lo_q, hi_q = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    rows = []
    for name in metrics_a:
        a, b = np.asarray(metrics_a[name], float), np.asarray(metrics_b[name], float)
        d = a - b
        boots = d[idx].mean(axis=1)
        rows.append({"metric": name, "A": a.mean(), "B": b.mean(), "A_minus_B": d.mean(),
                     "ci_lo": np.percentile(boots, lo_q), "ci_hi": np.percentile(boots, hi_q),
                     "significant": not (np.percentile(boots, lo_q) <= 0 <= np.percentile(boots, hi_q))})
    return pd.DataFrame(rows).set_index("metric")


class StageConformalDDx:
    """
    Mondrian conformal with one threshold per workup stage (number of bundles acquired, 0..4).
    Calibrated on states with varied bundle counts; at test time the end state's stage picks the threshold.
    Addresses the part of policy-induced shift that comes from the composition of acquired bundles.
    """

    def __init__(self, alpha: float = 0.10, min_n: int = 50):
        self.alpha, self.min_n = alpha, min_n
        self.tau: dict[int, float] = {}

    @staticmethod
    def _q(scores, alpha):
        s = np.sort(scores); n = len(s)
        return float(s[min(int(np.ceil((n + 1) * (1 - alpha))), n) - 1])

    def calibrate(self, probs, y, n_bundles):
        scores = 1.0 - probs[np.arange(len(y)), y]
        self.tau["global"] = self._q(scores, self.alpha)
        for k in range(5):
            m = n_bundles == k
            self.tau[k] = self._q(scores[m], self.alpha) if m.sum() >= self.min_n else self.tau["global"]
        return self

    def predict_set_stage(self, p, k: int):
        tau = self.tau.get(k, self.tau["global"])
        s = np.where(1.0 - p <= tau)[0].tolist()
        return s or [int(np.argmax(p))]

    def predict_set(self, p):
        return self.predict_set_stage(p, -1)
